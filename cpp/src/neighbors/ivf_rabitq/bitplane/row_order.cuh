/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"
#include "rotation.cuh"
#include "row_file.hpp"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/util/file_io.hpp>

#include <raft/core/copy.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cub/device/device_radix_sort.cuh>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

/** out[i] = i. */
RAFT_KERNEL index_iota_kernel(int64_t* __restrict__ out, int64_t n)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n;
       i += int64_t{gridDim.x} * blockDim.x) {
    out[i] = i;
  }
}

/**
 * positions[order[j]] = p for every position p whose dataset id `ids[p]` is `sorted[j]` (the ids
 * asked for, sorted; `order` maps them back to the caller's order). Duplicate ids get the same
 * position.
 */
RAFT_KERNEL row_positions_kernel(const id_map_t* __restrict__ ids,
                                 int64_t n_rows,
                                 const int64_t* __restrict__ sorted,
                                 const int64_t* __restrict__ order,
                                 int64_t k,
                                 int64_t* __restrict__ positions)
{
  for (int64_t p = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; p < n_rows;
       p += int64_t{gridDim.x} * blockDim.x) {
    const int64_t id = ids[p];
    int64_t lo = 0, hi = k;  // the first sorted id >= id
    while (lo < hi) {
      const int64_t mid = (lo + hi) / 2;
      if (sorted[mid] < id) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    for (int64_t j = lo; j < k && sorted[j] == id; j++) {
      positions[order[j]] = p;
    }
  }
}

/**
 * The positions of the dataset ids `ids` [k] (device), into `positions` [k] (device): one pass over
 * the id map.
 */
template <typename T>
void row_positions(raft::resources const& res,
                   const bitplane_index<T, int64_t>& index,
                   const int64_t* ids,
                   int64_t k,
                   int64_t* positions)
{
  if (k == 0) { return; }
  auto stream = raft::resource::get_cuda_stream(res);
  auto mr     = raft::resource::get_workspace_resource_ref(res);
  rmm::device_uvector<int64_t> order_in(k, stream, mr);
  rmm::device_uvector<int64_t> order(k, stream, mr);
  rmm::device_uvector<int64_t> sorted(k, stream, mr);
  index_iota_kernel<<<grid_for(k, 256), 256, 0, stream.get()>>>(order_in.data(), k);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  size_t temp_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                temp_bytes,
                                                ids,
                                                sorted.data(),
                                                order_in.data(),
                                                order.data(),
                                                k,
                                                0,
                                                64,
                                                stream.get()));
  rmm::device_uvector<char> temp(temp_bytes, stream, mr);
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(temp.data(),
                                                temp_bytes,
                                                ids,
                                                sorted.data(),
                                                order_in.data(),
                                                order.data(),
                                                k,
                                                0,
                                                64,
                                                stream.get()));
  RAFT_CUDA_TRY(cudaMemsetAsync(positions, 0xff, sizeof(int64_t) * k, stream.get()));  // -1
  row_positions_kernel<<<grid_for(index.size(), 256), 256, 0, stream.get()>>>(
    index.indices().data_handle(), index.size(), sorted.data(), order.data(), k, positions);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** The positions of a few dataset ids, on the host. */
template <typename T>
auto row_positions_host(raft::resources const& res,
                        const bitplane_index<T, int64_t>& index,
                        const std::vector<int64_t>& ids) -> std::vector<int64_t>
{
  auto stream  = raft::resource::get_cuda_stream(res);
  auto mr      = raft::resource::get_workspace_resource_ref(res);
  const auto k = static_cast<int64_t>(ids.size());
  rmm::device_uvector<int64_t> d_ids(k, stream, mr);
  rmm::device_uvector<int64_t> d_pos(k, stream, mr);
  raft::copy(d_ids.data(), ids.data(), k, stream);
  row_positions(res, index, d_ids.data(), k, d_pos.data());
  std::vector<int64_t> pos(k);
  raft::copy(pos.data(), d_pos.data(), k, stream);
  raft::resource::sync_stream(res);
  for (int64_t i = 0; i < k; i++) {
    RAFT_EXPECTS(pos[i] >= 0,
                 "ivf_rabitq bit-plane index: dataset id %lld is not in the index",
                 static_cast<long long>(ids[i]));
  }
  return pos;
}

/** rows[i] = src[ids[i]] (rows of `row_elems` elements; `ids` an id map). */
template <typename T>
RAFT_KERNEL gather_rows_kernel(const T* __restrict__ src,
                               const id_map_t* __restrict__ ids,
                               int64_t n,
                               uint32_t row_elems,
                               T* __restrict__ rows)
{
  const int64_t total = n * row_elems;
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < total;
       i += int64_t{gridDim.x} * blockDim.x) {
    const int64_t r = i / row_elems;
    rows[i]         = src[int64_t{ids[r]} * row_elems + (i - r * row_elems)];
  }
}

/** The record of each sample in `order`: its id in dataset order, its position in the index's. */
inline auto sample_records(const std::vector<row_sample>& samples, row_order order)
  -> std::vector<int64_t>
{
  std::vector<int64_t> records(samples.size());
  for (size_t i = 0; i < samples.size(); i++) {
    records[i] = order == row_order::index ? samples[i].position : samples[i].id;
  }
  return records;
}

/** Throws unless `row` (the record of `sample` in `order`) hashes to the sample's hash. */
inline void expect_sampled_row(const row_sample& sample,
                               int64_t record,
                               const uint8_t* row,
                               uint64_t row_bytes,
                               row_order order,
                               const std::string& what,
                               const char* who)
{
  RAFT_EXPECTS(hash_row(row, row_bytes) == sample.hash,
               "%s: %s does not hold the rows the index was built from in %s order (record %lld "
               "is not dataset row %lld; check the element type, the offset and the order)",
               who,
               what.c_str(),
               order == row_order::index ? "the index's" : "dataset",
               static_cast<long long>(record),
               static_cast<long long>(sample.id));
}

/**
 * Check rows against the build's samples: the record of each sample (its id in dataset order, its
 * position in the index's order) must hash to its hash. The records are read through `reader`
 * (sorted, unique), or from `memory` (the file's rows in host memory). Throws on the first sample
 * that differs.
 */
inline void check_row_samples(const std::vector<row_sample>& samples,
                              row_order order,
                              uint64_t row_bytes,
                              const cuvs::util::file_record_reader* reader,
                              const uint8_t* memory,
                              const std::string& path,
                              const char* who)
{
  if (samples.empty()) { return; }
  const auto records = sample_records(samples, order);
  std::vector<int64_t> sorted(records);
  std::vector<uint8_t> read;
  if (reader != nullptr) {
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    read.resize(sorted.size() * row_bytes);
    reader->read_records(sorted.data(), sorted.size(), read.data());
  }
  for (size_t i = 0; i < samples.size(); i++) {
    const uint8_t* row = nullptr;
    if (reader != nullptr) {
      const auto j = std::lower_bound(sorted.begin(), sorted.end(), records[i]) - sorted.begin();
      row          = read.data() + j * row_bytes;
    } else {
      row = memory + static_cast<uint64_t>(records[i]) * row_bytes;
    }
    expect_sampled_row(samples[i], records[i], row, row_bytes, order, path, who);
  }
}

/**
 * check_row_samples for rows the device reads (`rows`: a device pointer, also of host memory the
 * device can access): each sample's record is copied to the host on the stream of `res` (one small
 * copy per sample), which is then synchronized.
 */
inline void check_row_samples(raft::resources const& res,
                              const std::vector<row_sample>& samples,
                              row_order order,
                              uint64_t row_bytes,
                              const uint8_t* rows,
                              const std::string& what,
                              const char* who)
{
  if (samples.empty()) { return; }
  const auto records = sample_records(samples, order);
  auto stream        = raft::resource::get_cuda_stream(res);
  std::vector<uint8_t> read(samples.size() * row_bytes);
  for (size_t i = 0; i < samples.size(); i++) {
    RAFT_CUDA_TRY(cudaMemcpyAsync(read.data() + i * row_bytes,
                                  rows + static_cast<uint64_t>(records[i]) * row_bytes,
                                  row_bytes,
                                  cudaMemcpyDefault,
                                  stream.get()));
  }
  raft::resource::sync_stream(res);
  for (size_t i = 0; i < samples.size(); i++) {
    expect_sampled_row(
      samples[i], records[i], read.data() + i * row_bytes, row_bytes, order, what, who);
  }
}

/** first = the smallest position p in [0, n) with ids[p] != p whose rows p and ids[p] differ. */
RAFT_KERNEL order_witness_kernel(const uint8_t* __restrict__ rows,
                                 uint64_t row_bytes,
                                 const id_map_t* __restrict__ ids,
                                 int64_t n,
                                 unsigned long long* first)
{
  for (int64_t p = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; p < n;
       p += int64_t{gridDim.x} * blockDim.x) {
    // a thread's positions increase: past a witness found, none of them can be the first
    if (static_cast<unsigned long long>(p) >= *static_cast<volatile unsigned long long*>(first)) {
      return;
    }
    const int64_t id = ids[p];
    if (id == p) { continue; }
    const uint8_t* a = rows + static_cast<uint64_t>(p) * row_bytes;
    const uint8_t* b = rows + static_cast<uint64_t>(id) * row_bytes;
    bool differ      = false;
    for (uint64_t j = 0; j < row_bytes && !differ; j++) {
      differ = a[j] != b[j];
    }
    if (differ) { atomicMin(first, static_cast<unsigned long long>(p)); }
  }
}

/**
 * The first position q whose row in the index's order (dataset row `indices()[q]`) has other
 * bytes than dataset row q, or -1 if there is none (then both orders are the same file).
 */
template <typename T>
auto find_order_witness(raft::resources const& res,
                        const bitplane_index<T, int64_t>& index,
                        const T* dataset,
                        bool on_host) -> int64_t
{
  auto stream          = raft::resource::get_cuda_stream(res);
  const int64_t n      = index.size();
  const uint64_t row_b = uint64_t{index.dim()} * sizeof(T);
  const auto* ids_map  = index.indices().data_handle();
  if (on_host) {
    const auto* rows        = reinterpret_cast<const uint8_t*>(dataset);
    const int64_t ids_chunk = int64_t{1} << 20;
    std::vector<id_map_t> ids(std::min(ids_chunk, n));
    for (int64_t p0 = 0; p0 < n; p0 += ids_chunk) {
      const int64_t m = std::min(ids_chunk, n - p0);
      raft::copy(ids.data(), ids_map + p0, m, stream);
      raft::resource::sync_stream(res);
      for (int64_t i = 0; i < m; i++) {
        const int64_t p = p0 + i;
        if (ids[i] != p &&
            std::memcmp(rows + uint64_t(p) * row_b, rows + uint64_t(ids[i]) * row_b, row_b) != 0) {
          return p;
        }
      }
    }
    return -1;
  }
  constexpr auto kNone = std::numeric_limits<unsigned long long>::max();
  rmm::device_uvector<unsigned long long> first(
    1, stream, raft::resource::get_workspace_resource_ref(res));
  unsigned long long h = kNone;
  raft::copy(first.data(), &h, 1, stream);
  order_witness_kernel<<<grid_for(n, 256), 256, 0, stream.get()>>>(
    reinterpret_cast<const uint8_t*>(dataset), row_b, ids_map, n, first.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  raft::copy(&h, first.data(), 1, stream);
  raft::resource::sync_stream(res);
  return h == kNone ? -1 : static_cast<int64_t>(h);
}

/**
 * The build's row fingerprint (see `bitplane_index::row_fingerprint`): 16 evenly spaced dataset
 * rows, then the two order witnesses of the first position whose rows differ between the orders.
 */
template <typename T>
auto make_row_fingerprint(raft::resources const& res,
                          const bitplane_index<T, int64_t>& index,
                          const T* dataset,
                          bool on_host) -> std::vector<row_sample>
{
  auto stream          = raft::resource::get_cuda_stream(res);
  const uint32_t dim   = index.dim();
  const uint64_t row_b = uint64_t{dim} * sizeof(T);
  auto ids             = fingerprint_row_ids(index.size());
  const int64_t q      = find_order_witness(res, index, dataset, on_host);
  if (q >= 0) {
    id_map_t at_q = 0;  // the dataset id at position q
    raft::copy(&at_q, index.indices().data_handle() + q, 1, stream);
    raft::resource::sync_stream(res);
    ids.push_back(at_q);  // record q in the index's order
    ids.push_back(q);     // record q in dataset order
  }
  const auto positions = row_positions_host(res, index, ids);
  std::vector<row_sample> samples;
  std::vector<T> row(dim);
  for (size_t i = 0; i < ids.size(); i++) {
    if (on_host) {
      std::memcpy(row.data(), dataset + ids[i] * dim, row_b);
    } else {
      raft::copy(row.data(), dataset + ids[i] * dim, dim, stream);
      raft::resource::sync_stream(res);
    }
    samples.push_back(row_sample{ids[i], positions[i], hash_row(row.data(), row_b)});
  }
  return samples;
}

/** The device and inode of a file. */
struct file_identity {
  uint64_t device = 0;
  uint64_t inode  = 0;
  [[nodiscard]] auto operator==(const file_identity& o) const noexcept -> bool
  {
    return device == o.device && inode == o.inode;
  }
};

/** The identity of the file `path` names (following symbolic links), if it exists. */
inline auto identity_of_path(const std::string& path) -> std::optional<file_identity>
{
  struct stat st{};
  if (::stat(path.c_str(), &st) != 0) { return std::nullopt; }
  return file_identity{static_cast<uint64_t>(st.st_dev), static_cast<uint64_t>(st.st_ino)};
}

/**
 * The identity of the file mapped at `p` (from `/proc/self/maps`), if `p` is in a mapping of a
 * file. Best effort: none where the maps cannot be read, or where a file system reports other
 * device numbers there than `stat` does.
 */
inline auto identity_of_mapping(const void* p) -> std::optional<file_identity>
{
  std::ifstream maps("/proc/self/maps");
  const auto a = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(p));
  std::string line;
  while (std::getline(maps, line)) {
    unsigned long long lo = 0, hi = 0, offset = 0, inode = 0;
    unsigned major = 0, minor = 0;
    char perms[8] = {};
    if (std::sscanf(line.c_str(),
                    "%llx-%llx %7s %llx %x:%x %llu",
                    &lo,
                    &hi,
                    perms,
                    &offset,
                    &major,
                    &minor,
                    &inode) != 7) {
      continue;
    }
    if (a < lo || a >= hi) { continue; }
    if (inode == 0) { return std::nullopt; }
    return file_identity{static_cast<uint64_t>(makedev(major, minor)), inode};
  }
  return std::nullopt;
}

/**
 * Throws if writing `out_path` (through `out_path + ".tmp"`, see `staged_output_file`) would
 * replace or truncate the input file `in` (`what` names it in the message).
 */
inline void refuse_output_over_input(const file_identity& in,
                                     const std::string& what,
                                     const std::string& out_path,
                                     const char* who)
{
  for (const auto& path : {out_path, out_path + ".tmp"}) {
    const auto out = identity_of_path(path);
    RAFT_EXPECTS(!out.has_value() || !(*out == in),
                 "%s: %s is %s; write the index-ordered rows to another file",
                 who,
                 path.c_str(),
                 what.c_str());
  }
}

/** A file written as `path + ".tmp"` and renamed to `path` when complete (removed on failure). */
class staged_output_file {
 public:
  explicit staged_output_file(std::string path) : path_(std::move(path)), tmp_(path_ + ".tmp")
  {
    fd_ = ::open(tmp_.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    RAFT_EXPECTS(fd_ >= 0, "cannot create %s: %s", tmp_.c_str(), std::strerror(errno));
  }
  staged_output_file(const staged_output_file&)            = delete;
  staged_output_file& operator=(const staged_output_file&) = delete;
  ~staged_output_file()
  {
    if (fd_ >= 0) {
      ::close(fd_);
      ::unlink(tmp_.c_str());
    }
  }
  /** Write `bytes` at `offset` (all of them, or fail). */
  void write(const void* data, uint64_t bytes, uint64_t offset)
  {
    const auto* p = static_cast<const char*>(data);
    while (bytes > 0) {
      const ssize_t w = ::pwrite(fd_, p, std::min<uint64_t>(bytes, uint64_t{1} << 30), offset);
      if (w < 0 && errno == EINTR) { continue; }
      RAFT_EXPECTS(w > 0,
                   "cannot write %s at offset %llu: %s",
                   tmp_.c_str(),
                   static_cast<unsigned long long>(offset),
                   w < 0 ? std::strerror(errno) : "no progress");
      p += w;
      offset += static_cast<uint64_t>(w);
      bytes -= static_cast<uint64_t>(w);
    }
  }
  /** Sync, close and rename to the final path. */
  void commit()
  {
    RAFT_EXPECTS(::fsync(fd_) == 0, "cannot sync %s: %s", tmp_.c_str(), std::strerror(errno));
    RAFT_EXPECTS(::close(fd_) == 0, "cannot close %s: %s", tmp_.c_str(), std::strerror(errno));
    fd_ = -1;
    RAFT_EXPECTS(::rename(tmp_.c_str(), path_.c_str()) == 0,
                 "cannot rename %s to %s: %s",
                 tmp_.c_str(),
                 path_.c_str(),
                 std::strerror(errno));
  }

 private:
  std::string path_, tmp_;
  int fd_ = -1;
};

/** The cuvs-bench binary header of an index-ordered row file: rows and dim as uint32. */
inline void write_row_file_header(staged_output_file& out, int64_t n_rows, uint32_t dim)
{
  RAFT_EXPECTS(n_rows <= int64_t{0xffffffff},
               "ivf_rabitq bit-plane index: a row file holds at most 2^32 - 1 rows");
  const uint32_t header[2] = {static_cast<uint32_t>(n_rows), dim};
  out.write(header, sizeof(header), 0);
}

/** Rows per chunk of a row-file writer: 64 MiB of rows (at least one). */
inline auto writer_chunk_rows(uint64_t row_bytes) -> int64_t
{
  return std::max<int64_t>(1, static_cast<int64_t>((uint64_t{64} << 20) / row_bytes));
}

/**
 * Write the rows of a device dataset to `path` in the order of the id map `ids` [n] (the dataset id
 * at each position, in device memory): gathered on the device, a chunk of positions at a time, and
 * written in order through a pinned buffer.
 */
template <typename T>
void write_index_ordered_rows(raft::resources const& res,
                              const id_map_t* ids,
                              int64_t n,
                              uint32_t dim,
                              const T* dataset,
                              const std::string& path)
{
  auto stream          = raft::resource::get_cuda_stream(res);
  auto mr              = raft::resource::get_workspace_resource_ref(res);
  const uint64_t row_b = uint64_t{dim} * sizeof(T);
  const int64_t chunk  = std::min<int64_t>(writer_chunk_rows(row_b), std::max<int64_t>(n, 1));
  staged_output_file out(path);
  write_row_file_header(out, n, dim);
  auto host = raft::make_pinned_vector<T, int64_t>(res, chunk * int64_t{dim});
  rmm::device_uvector<T> rows(static_cast<size_t>(chunk) * dim, stream, mr);
  for (int64_t p0 = 0; p0 < n; p0 += chunk) {
    const int64_t m = std::min(chunk, n - p0);
    gather_rows_kernel<T>
      <<<grid_for(m * dim, 256), 256, 0, stream.get()>>>(dataset, ids + p0, m, dim, rows.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    raft::copy(host.data_handle(), rows.data(), static_cast<size_t>(m) * dim, stream);
    raft::resource::sync_stream(res);
    out.write(host.data_handle(), uint64_t(m) * row_b, 8 + uint64_t(p0) * row_b);
  }
  out.commit();
}

/** Host memory available now (MemAvailable, else the free pages) and in all, in bytes. */
inline auto host_memory_bytes() -> std::pair<uint64_t, uint64_t>
{
  const long page    = ::sysconf(_SC_PAGESIZE);
  const long pages   = ::sysconf(_SC_PHYS_PAGES);
  const uint64_t ram = pages > 0 && page > 0 ? uint64_t(pages) * uint64_t(page) : 0;
  uint64_t available = 0;
  {
    std::ifstream f("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (f >> key >> kb >> unit) {
      if (key == "MemAvailable:") {
        available = kb * 1024;
        break;
      }
    }
  }
  if (available == 0) {
    const long free_pages = ::sysconf(_SC_AVPHYS_PAGES);
    available             = free_pages > 0 && page > 0 ? uint64_t(free_pages) * uint64_t(page) : 0;
  }
  return {available, ram};
}

/**
 * The default host buffer of an index-ordered row file written from rows in dataset order: a
 * quarter of the available host memory, at least 256 MiB, at most a quarter of the host's memory
 * and at most the whole output (`total` bytes).
 */
inline auto default_reorder_buffer_bytes(uint64_t total, uint64_t available, uint64_t ram)
  -> uint64_t
{
  const uint64_t quarter = std::max<uint64_t>(available / 4, uint64_t{256} << 20);
  return std::min({total, quarter, std::max<uint64_t>(ram / 4, uint64_t{256} << 20)});
}
inline auto default_reorder_buffer_bytes(uint64_t total) -> uint64_t
{
  const auto [available, ram] = host_memory_bytes();
  return default_reorder_buffer_bytes(total, available, ram);
}

/**
 * Write rows that `read` serves in dataset order to `path` in the index's order. `read(r0, m)`
 * returns rows [r0, r0 + m) (m at most `writer_chunk_rows`), valid until the next call. The output
 * is assembled in a host buffer of `buffer_bytes` (0: `default_reorder_buffer_bytes`), one range of
 * positions at a time; for each range the source is read in order and each row is copied to its
 * position if it falls in the range. So the source is read `ceil(rows' bytes / buffer)` times, in
 * order, and never at random. The position of every dataset id comes from the id map `ids` [n] (the
 * dataset id at each position, in device or host memory; 4 bytes per row on the host).
 */
template <typename T, typename Read>
void scatter_index_ordered_rows(raft::resources const& res,
                                const id_map_t* ids_map,
                                int64_t n,
                                uint32_t dim,
                                Read&& read,
                                uint64_t buffer_bytes,
                                const std::string& path)
{
  auto stream          = raft::resource::get_cuda_stream(res);
  const uint64_t row_b = uint64_t{dim} * sizeof(T);
  const int64_t block  = writer_chunk_rows(row_b);
  // the position of every dataset id. The id map must be a permutation of [0, n): every id in
  // range and none twice (n distinct ids in [0, n) leave no id without a position). The map may
  // come from a file (reorder_rows of a serialized index), so this is checked, before anything is
  // written.
  std::vector<int64_t> pos_of_id(n, -1);
  {
    const int64_t ids_chunk = int64_t{1} << 23;
    std::vector<id_map_t> ids(std::min(ids_chunk, n));
    for (int64_t p0 = 0; p0 < n; p0 += ids_chunk) {
      const int64_t m = std::min(ids_chunk, n - p0);
      raft::copy(ids.data(), ids_map + p0, m, stream);
      raft::resource::sync_stream(res);
      for (int64_t i = 0; i < m; i++) {
        const int64_t id = ids[i];
        RAFT_EXPECTS(id >= 0 && id < n, "ivf_rabitq bit-plane index: invalid id map");
        RAFT_EXPECTS(pos_of_id[id] < 0,
                     "ivf_rabitq bit-plane index: invalid id map (dataset id %lld at positions "
                     "%lld and %lld)",
                     static_cast<long long>(id),
                     static_cast<long long>(pos_of_id[id]),
                     static_cast<long long>(p0 + i));
        pos_of_id[id] = p0 + i;
      }
    }
  }
  if (buffer_bytes == 0) { buffer_bytes = default_reorder_buffer_bytes(uint64_t(n) * row_b); }
  const int64_t range = std::max<int64_t>(1, static_cast<int64_t>(buffer_bytes / row_b));
  std::vector<uint8_t> out_rows(static_cast<size_t>(std::min(range, n)) * row_b);
  staged_output_file out(path);
  write_row_file_header(out, n, dim);
  for (int64_t p0 = 0; p0 < n; p0 += range) {
    const int64_t p1 = std::min(n, p0 + range);
    for (int64_t r0 = 0; r0 < n; r0 += block) {
      const int64_t m     = std::min(block, n - r0);
      const uint8_t* rows = read(r0, m);
#pragma omp parallel for schedule(static)
      for (int64_t i = 0; i < m; i++) {
        const int64_t p = pos_of_id[r0 + i];
        if (p >= p0 && p < p1) {
          std::memcpy(out_rows.data() + (p - p0) * row_b, rows + i * row_b, row_b);
        }
      }
    }
    out.write(out_rows.data(), uint64_t(p1 - p0) * row_b, 8 + uint64_t(p0) * row_b);
  }
  out.commit();
}

/**
 * Write the rows of a host dataset to `path` in the order of the id map `ids` [n] (read in order,
 * see `scatter_index_ordered_rows`: an mmap larger than RAM is read sequentially).
 */
template <typename T>
void write_index_ordered_rows_from_host(raft::resources const& res,
                                        const id_map_t* ids,
                                        int64_t n,
                                        uint32_t dim,
                                        const T* dataset,
                                        const std::string& path)
{
  const uint64_t row_b = uint64_t{dim} * sizeof(T);
  const auto* bytes    = reinterpret_cast<const uint8_t*>(dataset);
  scatter_index_ordered_rows<T>(
    res, ids, n, dim, [&](int64_t r0, int64_t) { return bytes + uint64_t(r0) * row_b; }, 0, path);
}

/**
 * Write a dataset-order row file `in` of `n` rows of `dim` elements to `out_path` in the order of
 * the id map `ids` [n] (device or host memory), after checking `in` against the build's
 * `fingerprint` (see `reorder_rows`).
 */
template <typename T>
void reorder_rows(raft::resources const& res,
                  int64_t n,
                  uint32_t dim,
                  const std::vector<row_sample>& fingerprint,
                  const id_map_t* ids,
                  const row_file& in,
                  const std::string& out_path,
                  uint64_t buffer_bytes)
{
  using reader_t = cuvs::util::file_record_reader;
  RAFT_EXPECTS(in.order == row_order::dataset,
               "ivf_rabitq reorder_rows: the input file must be in dataset order");
  RAFT_EXPECTS(in.io_mode == io_mode::pinned || in.io_mode == io_mode::buffered ||
                 in.io_mode == io_mode::direct,
               "ivf_rabitq reorder_rows: invalid io_mode");
  RAFT_EXPECTS(in.offset % sizeof(T) == 0,
               "ivf_rabitq reorder_rows: the input offset must be a multiple of the element size");
  // the output must not replace the input (it is read until the output is complete)
  const auto in_id = identity_of_path(in.path);
  RAFT_EXPECTS(in_id.has_value(),
               "ivf_rabitq reorder_rows: cannot stat %s: %s",
               in.path.c_str(),
               std::strerror(errno));
  refuse_output_over_input(
    *in_id, "the input file " + in.path, out_path, "ivf_rabitq reorder_rows");
  constexpr uint64_t A = reader_t::kAlignment;
  const uint64_t row_b = uint64_t{dim} * sizeof(T);
  reader_t reader(in.path,
                  in.offset,
                  row_b,
                  static_cast<uint64_t>(n),
                  in.io_mode != io_mode::buffered,
                  in.io_threads);
  check_row_samples(
    fingerprint, row_order::dataset, row_b, &reader, nullptr, in.path, "ivf_rabitq reorder_rows");
  // a block of input rows: one aligned extent, read into an aligned buffer
  const uint64_t in_bytes =
    raft::round_up_safe<uint64_t>(uint64_t(writer_chunk_rows(row_b)) * row_b, A) + 2 * A;
  std::unique_ptr<uint8_t, void (*)(void*)> in_buf(
    static_cast<uint8_t*>(std::aligned_alloc(A, in_bytes)), std::free);
  RAFT_EXPECTS(in_buf != nullptr,
               "ivf_rabitq reorder_rows: cannot allocate %llu bytes",
               static_cast<unsigned long long>(in_bytes));
  auto read = [&](int64_t r0, int64_t m) -> const uint8_t* {
    const uint64_t start = in.offset + uint64_t(r0) * row_b;
    const uint64_t lo    = start / A * A;
    reader_t::plan plan;
    plan.extents.push_back(
      reader_t::extent{lo, raft::round_up_safe<uint64_t>(start + uint64_t(m) * row_b, A) - lo, 0});
    plan.staging_bytes = plan.extents[0].bytes;
    reader.read(plan, in_buf.get());
    return in_buf.get() + (start - lo);
  };
  scatter_index_ordered_rows<T>(res, ids, n, dim, read, buffer_bytes, out_path);
}

/** Write a dataset-order row file `in` to `out_path` in the index's order (see `reorder_rows`). */
template <typename T>
void reorder_rows(raft::resources const& res,
                  const bitplane_index<T, int64_t>& index,
                  const row_file& in,
                  const std::string& out_path,
                  uint64_t buffer_bytes)
{
  reorder_rows<T>(res,
                  index.size(),
                  index.dim(),
                  index.row_fingerprint(),
                  index.indices().data_handle(),
                  in,
                  out_path,
                  buffer_bytes);
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
