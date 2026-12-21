/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "../../detail/range/calibration.cuh"
#include "../../detail/range/owning.cuh"
#include "../../detail/range/pair_sink.cuh"
#include "../../detail/range/probe_plan.cuh"
#include "../../detail/range/range_common.cuh"
#include "../../detail/range/sample_filter.cuh"
#include "common.cuh"
#include "launch.cuh"
#include "prep_kernels.cuh"
#include "rotation.cuh"
#include "row_file.hpp"
#include "search_kernels.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/error.hpp>

#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

namespace rd = cuvs::neighbors::detail::range;

/** Queries per internal batch on the current device (see plan_batch in scan_planner.hpp). */
inline auto batch_queries(const range_search_params& params,
                          int64_t n_rows,
                          uint32_t n_lists,
                          uint32_t padded_dim,
                          uint32_t per_query,
                          int64_t budget) -> int64_t
{
  return plan_batch(params, n_rows, n_lists, padded_dim, per_query, budget, current_scan_device());
}

template <typename T>
void check_search_inputs(const range_search_params& params,
                         const bitplane_index<T, int64_t>& index,
                         raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                         raft::device_vector_view<const float, int64_t> radii,
                         std::optional<raft::device_vector_view<const float, int64_t>> margins)
{
  const int64_t b = queries.extent(0);
  // query indices are 32-bit in the pair sink and the pair keys
  RAFT_EXPECTS(b <= std::numeric_limits<uint32_t>::max(),
               "ivf_rabitq range_search: at most 2^32 - 1 queries per call");
  RAFT_EXPECTS(index.size() > 0, "ivf_rabitq range_search: the index is empty");
  RAFT_EXPECTS(index.rows().has_value() || index.row_file_data() != nullptr,
               "ivf_rabitq range_search: attach the rows first (bitplane_index::update_rows)");
  RAFT_EXPECTS(queries.extent(1) == index.dim(),
               "ivf_rabitq range_search: the queries must have the index's dimension");
  RAFT_EXPECTS(radii.extent(0) == 1 || radii.extent(0) == b,
               "ivf_rabitq range_search: radii must hold one radius per query, or a single radius");
  RAFT_EXPECTS(!margins.has_value() || margins->extent(0) == 1 || margins->extent(0) == b,
               "ivf_rabitq range_search: probe margins must hold one margin per query, or one");
  RAFT_EXPECTS(params.failure_probability > 0 && params.failure_probability < 0.5,
               "ivf_rabitq range_search: failure_probability must be in (0, 0.5)");
  RAFT_EXPECTS(params.band_capacity >= 0 && params.max_batch >= 0,
               "ivf_rabitq range_search: band_capacity and max_batch must be >= 0");
  RAFT_EXPECTS(params.max_k >= 0, "ivf_rabitq range_search: max_k must not be negative");
  RAFT_EXPECTS(params.select == cuvs::neighbors::range_select::any ||
                 params.select == cuvs::neighbors::range_select::best,
               "ivf_rabitq range_search: select must be range_select::any or range_select::best");
  RAFT_EXPECTS(params.total_neighbors.extent(0) == 0 || params.total_neighbors.extent(0) == b,
               "ivf_rabitq range_search: total_neighbors must hold one count per query, or be "
               "empty");
}

/**
 * The bits of a supported sample filter (none, or a bitset whose `original_nbits` is 0 or a power
 * of two: the scan tests 32-bit words, see rd::filter_bitset::keep), or throws.
 */
inline auto filter_bits(const cuvs::neighbors::filtering::base_filter& f) -> rd::filter_bitset
{
  const auto b = rd::filter_bits(f, "IVF-RaBitQ");
  RAFT_EXPECTS(b.native_bit_order(),
               "ivf_rabitq range_search: the bitset filter's original_nbits must be 0 or a power "
               "of two (got %lld)",
               static_cast<long long>(b.nbits));
  return b;
}

/** The dataset id (as unsigned) and the query of every pair of a key buffer. */
RAFT_KERNEL pair_rows_kernel(key_source in,
                             int64_t m,
                             const int64_t* __restrict__ ids,
                             uint64_t* __restrict__ rows,
                             uint32_t* __restrict__ queries)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < m;
       i += int64_t{gridDim.x} * blockDim.x) {
    uint32_t q = 0;
    rows[i]    = static_cast<uint64_t>(ids[key_position(key_at(in, i, q))]);
    queries[i] = q;
  }
}

/** 1 where the sorted rows start a new row, else 0. */
RAFT_KERNEL row_heads_kernel(const uint64_t* __restrict__ sorted,
                             int64_t m,
                             int64_t* __restrict__ heads)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < m;
       i += int64_t{gridDim.x} * blockDim.x) {
    heads[i] = (i == 0 || sorted[i] != sorted[i - 1]) ? 1 : 0;
  }
}

/** The distinct rows of the sorted rows, by their slots (1 + the row's index among them). */
RAFT_KERNEL distinct_rows_kernel(const uint64_t* __restrict__ sorted,
                                 const int64_t* __restrict__ slots,
                                 int64_t m,
                                 int64_t* __restrict__ distinct)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < m;
       i += int64_t{gridDim.x} * blockDim.x) {
    if (i == 0 || sorted[i] != sorted[i - 1]) {
      distinct[slots[i] - 1] = static_cast<int64_t>(sorted[i]);
    }
  }
}

/**
 * bounds[c] = the first sorted pair whose row is in chunk c (the distinct rows
 * [c * rows_per_chunk, (c + 1) * rows_per_chunk)), for c = 0 .. n_chunks (bounds[n_chunks] = m).
 */
RAFT_KERNEL chunk_bounds_kernel(const int64_t* __restrict__ slots,
                                int64_t m,
                                int64_t rows_per_chunk,
                                int64_t n_chunks,
                                int64_t* __restrict__ bounds)
{
  const int64_t c = blockIdx.x * int64_t{blockDim.x} + threadIdx.x;
  if (c > n_chunks) { return; }
  const int64_t first = c * rows_per_chunk + 1;  // the chunk's first slot
  int64_t lo = 0, hi = m;                        // the first pair with slots >= first
  while (lo < hi) {
    const int64_t mid = (lo + hi) / 2;
    if (slots[mid] < first) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  bounds[c] = c == n_chunks ? m : lo;
}

/**
 * Optional device-side counters of a search, for the unit tests (see trace_range_search; not part
 * of the public API): `level_counts` receives the number of pairs each code level passed on (index
 * l for level l; the last level's count is the pairs the exact level received, with the accepted
 * pairs in exact mode), copied asynchronously by every batch (so the last batch's, when there are
 * several). `file_rows` (host) is increased by the rows the exact level reads from a row file.
 */
struct search_trace {
  int64_t* level_counts = nullptr;  ///< [n_levels]
  int64_t* file_rows    = nullptr;  ///< host, [1]
};

/** One block: offsets[i] = sum of min(counts[j], per_query) for j < i, for i = 0..n. */
constexpr int kBandScanThreads = 256;

RAFT_KERNEL __launch_bounds__(kBandScanThreads)
  band_offsets_kernel(const unsigned long long* __restrict__ counts,
                      uint32_t n,
                      uint32_t per_query,
                      int64_t* __restrict__ offsets)
{
  using scan_t = cub::BlockScan<int64_t, kBandScanThreads>;
  __shared__ typename scan_t::TempStorage tmp;
  __shared__ int64_t carry;
  if (threadIdx.x == 0) { carry = 0; }
  __syncthreads();
  for (uint32_t base = 0; base < n; base += kBandScanThreads) {
    const uint32_t i = base + threadIdx.x;
    const int64_t v  = i < n ? static_cast<int64_t>(min(counts[i], 1ull * per_query)) : 0;
    int64_t excl = 0, total = 0;
    scan_t(tmp).ExclusiveSum(v, excl, total);
    if (i < n) { offsets[i] = carry + excl; }
    __syncthreads();
    if (threadIdx.x == 0) { carry += total; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { offsets[n] = carry; }
}

/**
 * Sub-arrays of one workspace allocation: `add` reserves an aligned range of `n` elements and
 * returns its byte offset; `at` gives its address once the allocation exists. A search takes its
 * per-batch arrays from one allocation (one workspace call instead of one per array).
 */
struct carve_layout {
  static constexpr size_t kAlign = 256;
  size_t bytes                   = 0;
  template <typename T>
  auto add(size_t n) -> size_t
  {
    const size_t off = bytes;
    bytes            = (bytes + n * sizeof(T) + kAlign - 1) / kAlign * kAlign;
    return off;
  }
  template <typename T>
  static auto at(uint8_t* base, size_t off) -> T*
  {
    return reinterpret_cast<T*>(base + off);
  }
};

/** One per-query buffer of pair keys between levels (see key_sink / key_source). */
struct band {
  key_t* keys                = nullptr;
  unsigned long long* counts = nullptr;
  int64_t* offsets           = nullptr;
  uint32_t n                 = 0;
  uint32_t pq                = 0;
  size_t keys_off = 0, counts_off = 0, offsets_off = 0;

  /** Reserve the buffers of `n_queries` queries in a workspace layout. */
  band(carve_layout& layout, int64_t n_queries, uint32_t per_query)
    : n(static_cast<uint32_t>(n_queries)), pq(per_query)
  {
    keys_off    = layout.add<key_t>(static_cast<size_t>(n_queries) * per_query);
    counts_off  = layout.add<unsigned long long>(n_queries);
    offsets_off = layout.add<int64_t>(n_queries + 1);
  }
  void attach(uint8_t* base)
  {
    keys    = carve_layout::at<key_t>(base, keys_off);
    counts  = carve_layout::at<unsigned long long>(base, counts_off);
    offsets = carve_layout::at<int64_t>(base, offsets_off);
  }
  void reset(cudaStream_t stream)
  {
    RAFT_CUDA_TRY(cudaMemsetAsync(counts, 0, sizeof(unsigned long long) * n, stream));
  }
  /** The flat view, after the level writing it has run. */
  void finish(cudaStream_t stream)
  {
    band_offsets_kernel<<<1, kBandScanThreads, 0, stream>>>(counts, n, pq, offsets);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  [[nodiscard]] auto sink() const -> key_sink { return key_sink{keys, counts, pq}; }
  [[nodiscard]] auto source() const -> key_source { return key_source{keys, offsets, pq, n}; }
};

/**
 * Under a cap with lower-bound counts: a query that already holds max_k decided pairs leaves a
 * level's buffer of undecided pairs (its count becomes 0, so the flat view built from the buffer
 * holds none of its pairs, and no later level, nor the file gather, reads them), and is marked
 * stopped (its count is then a lower bound).
 */
RAFT_KERNEL stop_full_kernel(unsigned long long* __restrict__ counts,
                             uint32_t n,
                             const unsigned long long* __restrict__ decided,
                             unsigned long long max_k,
                             unsigned int* __restrict__ stopped)
{
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && decided[i] >= max_k && counts[i] > 0) {
    counts[i]  = 0;
    stopped[i] = 1u;
  }
}

/** stop_full_kernel over the buffer `keys` of the queries of `out` (a no-op without the cap). */
inline void stop_full_queries(const key_sink& keys,
                              uint32_t n,
                              const accept_sink& out,
                              cudaStream_t stream)
{
  if (out.v.max_k == 0 || !out.v.lower_bound_totals || n == 0) { return; }
  stop_full_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
    keys.counts, n, out.v.query_counts + out.q0, out.v.max_k, out.v.stopped + out.q0);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** Two CUDA events (no timing), destroyed with the object. */
struct event_pair {
  cudaEvent_t e[2] = {nullptr, nullptr};
  event_pair()
  {
    for (auto& x : e) {
      RAFT_CUDA_TRY(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    }
  }
  event_pair(const event_pair&)                    = delete;
  auto operator=(const event_pair&) -> event_pair& = delete;
  ~event_pair()
  {
    for (auto x : e) {
      if (x != nullptr) { cudaEventDestroy(x); }
    }
  }
};

/**
 * The exact level of a batch whose rows are read from a file. The pairs are sorted by row on the
 * device (the id map is read once per pair) and their distinct rows read in chunks of consecutive
 * rows. Each chunk takes at most an eighth of the free workspace on the device (at least 1 MiB),
 * and at most the row file's chunk limit of pinned staging. Two chunks are in flight: while one is
 * copied to the device and decided, the next is read. A pair is decided once, in its row's chunk;
 * the answer does not depend on the chunks. The stream is synchronized to plan the reads, before a
 * staging buffer is reused, and at the end.
 */
template <typename T, typename Launch>
void gather_and_decide(raft::resources const& res,
                       const bitplane_index<T, int64_t>& index,
                       row_file_source& file,
                       key_source pairs,
                       exact_args<T>& ea,
                       Launch&& launch_exact,
                       int64_t* rows_read = nullptr)
{
  auto stream = raft::resource::get_cuda_stream(res);
  auto mr     = raft::resource::get_workspace_resource_ref(res);
  int64_t m   = 0;
  raft::copy(&m, pairs.offsets + pairs.n_queries, 1, stream);
  raft::resource::sync_stream(res);
  if (m == 0) { return; }
  // the pairs' rows and queries, sorted by row
  int end_bit = 1;
  while (end_bit < 64 && (uint64_t{1} << end_bit) < static_cast<uint64_t>(index.size())) {
    end_bit++;
  }
  rmm::device_uvector<uint64_t> rows(m, stream, mr);
  rmm::device_uvector<uint32_t> queries(m, stream, mr);
  {
    rmm::device_uvector<uint64_t> rows_in(m, stream, mr);
    rmm::device_uvector<uint32_t> queries_in(m, stream, mr);
    pair_rows_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(
      pairs, m, index.indices().data_handle(), rows_in.data(), queries_in.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    size_t temp_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                  temp_bytes,
                                                  rows_in.data(),
                                                  rows.data(),
                                                  queries_in.data(),
                                                  queries.data(),
                                                  m,
                                                  0,
                                                  end_bit,
                                                  stream.get()));
    rmm::device_buffer temp(temp_bytes, stream, mr);
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(temp.data(),
                                                  temp_bytes,
                                                  rows_in.data(),
                                                  rows.data(),
                                                  queries_in.data(),
                                                  queries.data(),
                                                  m,
                                                  0,
                                                  end_bit,
                                                  stream.get()));
  }
  // the slot of every pair's row: 1 + its index among the distinct rows
  rmm::device_uvector<int64_t> slots(m, stream, mr);
  {
    rmm::device_uvector<int64_t> heads(m, stream, mr);
    row_heads_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(rows.data(), m, heads.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    size_t temp_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
      nullptr, temp_bytes, heads.data(), slots.data(), m, stream.get()));
    rmm::device_buffer temp(temp_bytes, stream, mr);
    RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
      temp.data(), temp_bytes, heads.data(), slots.data(), m, stream.get()));
  }
  int64_t n_ids = 0;
  raft::copy(&n_ids, slots.data() + m - 1, 1, stream);
  raft::resource::sync_stream(res);
  if (rows_read != nullptr) { *rows_read += n_ids; }
  // the distinct rows, on the host for the read plans (pinned when the pool takes them)
  const uint64_t id_bytes = sizeof(int64_t) * static_cast<uint64_t>(n_ids);
  row_file_source::lease id_lease;
  std::vector<int64_t> id_vector;
  int64_t* ids = nullptr;
  if (id_bytes <= row_file_source::kMaxPooledBuffer) {
    id_lease = file.acquire(id_bytes);
    ids      = reinterpret_cast<int64_t*>(id_lease.data());
  } else {
    id_vector.resize(n_ids);
    ids = id_vector.data();
  }
  {
    rmm::device_uvector<int64_t> distinct(n_ids, stream, mr);
    distinct_rows_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(
      rows.data(), slots.data(), m, distinct.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    raft::copy(ids, distinct.data(), n_ids, stream);
  }
  // the chunks: their pairs' bounds
  constexpr uint64_t kAlign = 256;
  constexpr uint64_t kPage  = cuvs::util::file_record_reader::kAlignment;
  const uint64_t row_bytes  = file.reader.record_bytes();
  // an upper bound of a row's staging (its aligned extent) and offset
  const uint64_t per_row = (row_bytes + kPage - 1) / kPage * kPage + kPage + sizeof(uint64_t);
  const uint64_t budget  = std::min<uint64_t>(
    file.chunk_bytes_limit(),
    std::max<uint64_t>(uint64_t{1} << 20, raft::resource::get_workspace_free_bytes(res) / 8));
  const int64_t chunk_rows =
    budget > kAlign + per_row ? static_cast<int64_t>((budget - kAlign) / per_row) : 1;
  const int64_t n_chunks = (n_ids + chunk_rows - 1) / chunk_rows;
  rmm::device_uvector<int64_t> bounds(n_chunks + 1, stream, mr);
  chunk_bounds_kernel<<<grid_for(n_chunks + 1, 256), 256, 0, stream.get()>>>(
    slots.data(), m, chunk_rows, n_chunks, bounds.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  raft::resource::sync_stream(res);
  ea.pair_bounds  = bounds.data();
  ea.pair_rows    = rows.data();
  ea.pair_queries = queries.data();
  ea.pair_slots   = slots.data();
  // two chunks in flight: chunk c uses staging[c % 2] and device[c % 2] until done[c % 2]
  row_file_source::lease staging[2];
  rmm::device_uvector<uint8_t> device[2] = {rmm::device_uvector<uint8_t>(0, stream, mr),
                                            rmm::device_uvector<uint8_t>(0, stream, mr)};
  event_pair done;
  try {
    for (int64_t c = 0; c < n_chunks; c++) {
      const int k = static_cast<int>(c & 1);
      if (c >= 2) { RAFT_CUDA_TRY(cudaEventSynchronize(done.e[k])); }
      const int64_t c0        = c * chunk_rows;
      const auto n            = static_cast<uint64_t>(std::min(chunk_rows, n_ids - c0));
      const auto gather       = file.reader.make_plan(ids + c0, n);
      const uint64_t offs_off = (gather.staging_bytes + kAlign - 1) / kAlign * kAlign;
      const uint64_t bytes    = offs_off + sizeof(uint64_t) * n;
      if (staging[k].size() < bytes) { staging[k] = file.acquire(bytes); }
      file.reader.read(gather, staging[k].data());
      auto* offsets = reinterpret_cast<uint64_t*>(staging[k].data() + offs_off);
      for (uint64_t i = 0; i < n; i++) {
        offsets[i] = gather.record_offsets[i] / sizeof(T);
      }
      if (device[k].size() < bytes) { device[k].resize(bytes, stream); }
      raft::copy(device[k].data(), staging[k].data(), bytes, stream);
      ea.rows        = reinterpret_cast<const T*>(device[k].data());
      ea.row_offsets = reinterpret_cast<const uint64_t*>(device[k].data() + offs_off);
      ea.pair_bounds = bounds.data() + c;
      ea.slot0       = c0 + 1;
      launch_exact();
      RAFT_CUDA_TRY(cudaEventRecord(done.e[k], stream.get()));
    }
  } catch (...) {
    cudaStreamSynchronize(stream.get());  // the copies out of the staging buffers
    throw;
  }
  raft::resource::sync_stream(res);  // before the staging buffers return to the pool
}

template <typename T>
void search_into_sink(raft::resources const& res,
                      const range_search_params& params,
                      const bitplane_index<T, int64_t>& index,
                      const std::shared_ptr<row_file_source>& row_file,
                      raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                      raft::device_vector_view<const float, int64_t> radii,
                      std::optional<raft::device_vector_view<const float, int64_t>> margins,
                      uint32_t per_query,
                      const accept_sink& out,
                      rd::filter_bitset bitset  = {},
                      const search_trace& trace = {},
                      bool* scanning            = nullptr)
{
  const int64_t b = queries.extent(0);
  if (b == 0) { return; }
  auto stream             = raft::resource::get_cuda_stream(res);
  auto mr                 = raft::resource::get_workspace_resource_ref(res);
  const auto metric       = index.metric();
  const bool cosine       = metric == cuvs::distance::DistanceType::CosineExpanded;
  const bool l2           = is_l2_score(metric);
  const uint32_t dim      = index.dim();
  const uint32_t pd       = index.padded_dim();
  const uint32_t nl       = index.n_lists();
  const uint32_t n_levels = index.n_levels();
  const auto layout       = make_level_layout(index.level_bits());
  // eps0 of a level, rounded up to a float
  const double eps0_d = cached_error_multiplier(params.failure_probability / n_levels, pd);
  float eps0          = static_cast<float>(eps0_d);
  if (static_cast<double>(eps0) < eps0_d) { eps0 = std::nextafter(eps0, INFINITY); }
  const double gamma_dim    = fp32_gamma(dim) + 0x1p-23;
  const double gamma_padded = fp32_gamma(pd) + 0x1p-23;
  const float kappa         = index.rotation_error();

  // the per-batch arrays, from one workspace allocation: prepared queries, then the per-query
  // buffers of undecided pairs (two for the refine levels, ping-pong, one for the exact level,
  // which also gets every code-accepted pair in exact mode)
  const uint32_t n_refine = n_levels - 1;
  const int n_bands       = n_refine == 0 ? 0 : (n_refine == 1 ? 1 : 2);
  carve_layout cl;
  const size_t qs_off  = cl.add<float>(b * pd);
  const size_t u_off   = cl.add<float>(b * pd);
  const size_t q8_off  = cl.add<int8_t>(b * pd);
  const size_t qn2_off = cl.add<double>(b);
  const size_t qp_off  = cl.add<query_params>(b);
  const size_t qc_off  = cl.add<float>(cosine ? b * dim : 0);
  band bands[3]        = {band(cl, b, per_query),
                          band(cl, n_bands >= 1 ? b : 0, per_query),
                          band(cl, n_bands >= 2 ? b : 0, per_query)};
  rmm::device_uvector<uint8_t> work(cl.bytes, stream, mr);
  for (int i = 0; i <= n_bands; i++) {
    bands[i].attach(work.data());
    bands[i].reset(stream.get());
  }
  auto* qs  = carve_layout::at<float>(work.data(), qs_off);
  auto* u   = carve_layout::at<float>(work.data(), u_off);
  auto* q8  = carve_layout::at<int8_t>(work.data(), q8_off);
  auto* qn2 = carve_layout::at<double>(work.data(), qn2_off);
  auto* qp  = carve_layout::at<query_params>(work.data(), qp_off);
  auto* qc  = carve_layout::at<float>(work.data(), qc_off);

  // 1. prep: the queries the scores use, rotated, quantized
  prepare_queries_kernel<<<grid_for(b * 32, 256), 256, 0, stream.get()>>>(
    queries.data_handle(), b, dim, pd, cosine, qs, qn2);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  rotate_rows(res, index, qs, u, b);
  quantize_queries_kernel<256><<<static_cast<unsigned>(b), 256, 0, stream.get()>>>(
    u, qn2, radii.data_handle(), radii.extent(0), pd, layout.bits[0], l2, cosine, q8, qp);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  // the queries of the centroid scores: as given, or normalized (compact [b, dim])
  if (cosine) {
    RAFT_CUDA_TRY(cudaMemcpy2DAsync(qc,
                                    sizeof(float) * dim,
                                    qs,
                                    sizeof(float) * pd,
                                    sizeof(float) * dim,
                                    b,
                                    cudaMemcpyDeviceToDevice,
                                    stream.get()));
  }
  const auto qview = raft::make_device_matrix_view<const float, int64_t>(
    cosine ? qc : queries.data_handle(), b, dim);

  // 2. plan
  const scan_choice choice       = choose_scan(params, b, pd);
  const rd::probe_plan_params pp = plan_params(choice);
  rd::probe_plan plan(res, b, nl, index.size(), pp, mr);
  if (margins.has_value()) {
    rd::make_probe_plan(res,
                        metric,
                        qview,
                        index.centers(),
                        index.center_norms(),
                        index.list_sizes(),
                        radii,
                        margins,
                        plan);
  } else {
    rd::compute_centroid_scores(res, qview, index.centers(), plan.centroid_scores.data());
    RAFT_CUDA_TRY(
      cudaMemsetAsync(plan.list_query_counts.data(), 0, sizeof(int32_t) * nl, stream.get()));
    dim3 block(32, 8);
    dim3 grid((nl + 31) / 32, static_cast<unsigned>((b + 7) / 8));
    certified_probe_kernel<<<grid, block, 0, stream.get()>>>(
      plan.centroid_scores.data(),
      qn2,
      qp,
      index.center_norms().data_handle(),
      index.max_residual_norms().data_handle(),
      index.list_sizes().data_handle(),
      kappa,
      gamma_dim,
      l2,
      static_cast<int>(b),
      static_cast<int>(nl),
      plan.probe_mask.data(),
      plan.list_query_counts.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    rd::make_plan_units(res, index.list_sizes(), b, plan);
  }

  // 3. the buffers of undecided pairs (reserved above)
  band& check = bands[n_bands];
  // level l writes its undecided pairs to the exact level's buffer after the last level, else to
  // band (l % 2)
  auto level_out = [&](uint32_t l) -> band& {
    return l == n_refine ? check : bands[static_cast<int>(l % 2)];
  };
  auto record = [&](uint32_t l, band& bd) {
    if (trace.level_counts != nullptr) {
      raft::copy(trace.level_counts + l, bd.offsets + b, 1, stream);
    }
  };

  // 4. level-0 scan
  scan_args sa{};
  sa.level0        = index.level_data(0);
  sa.factors       = reinterpret_cast<const float4*>(index.level_factor_data(0));
  sa.factors_half  = index.level0_factors_half().data_handle();
  sa.factor_scales = sa.factors == nullptr ? index.level0_factor_scales().data_handle() : nullptr;
  sa.bitset        = bitset;
  sa.list_offsets  = index.list_offsets().data_handle();
  sa.list_sizes    = index.list_sizes().data_handle();
  sa.ids           = index.indices().data_handle();
  sa.unit_list     = plan.unit_list.data();
  sa.unit_row0     = plan.unit_row0.data();
  sa.unit_q0       = plan.unit_query0.data();
  sa.list_query_offsets = plan.list_query_offsets.data();
  sa.list_queries       = plan.list_queries.data();
  sa.n_units            = plan.n_units.data();
  sa.unit_capacity      = plan.unit_capacity;
  sa.q8                 = q8;
  sa.qp                 = qp;
  sa.cq                 = plan.centroid_scores.data();
  sa.qn2                = qn2;
  sa.center_norms       = index.center_norms().data_handle();
  sa.max_residual_norms = index.max_residual_norms().data_handle();
  sa.n_lists            = nl;
  sa.padded_dim         = pd;
  sa.eps0               = eps0;
  sa.kappa              = kappa;
  sa.gamma_dim          = gamma_dim;
  sa.l2                 = l2;
  sa.cosine             = cosine;
  sa.exact              = params.exact;
  sa.accept             = out;
  sa.undecided          = level_out(0).sink();
  sa.check              = check.sink();
  if (scanning != nullptr) { *scanning = true; }  // pairs go to `out` from here on
  launch_scan(res, sa, choice, layout.bits[0]);

  // 5. refine levels: level l reads levels 0..l
  level_ptrs<const uint8_t*> levels{};
  for (uint32_t k = 0; k < n_levels; k++) {
    levels.p[k] = index.level_data(k);
  }
  for (uint32_t l = 1; l <= n_refine; l++) {
    band& in = level_out(l - 1);
    stop_full_queries(in.sink(), in.n, out, stream.get());
    in.finish(stream.get());
    record(l - 1, in);
    band& next = level_out(l);
    if (l >= 2 && &next != &check) { next.reset(stream.get()); }  // band (l % 2) was level l-2's
    refine_args ra{};
    ra.in                 = in.source();
    ra.levels             = levels;
    ra.layout             = layout;
    ra.level              = l;
    ra.factors            = reinterpret_cast<const float4*>(index.level_factor_data(l));
    ra.ids                = index.indices().data_handle();
    ra.u                  = u;
    ra.qp                 = qp;
    ra.cq                 = plan.centroid_scores.data();
    ra.qn2                = qn2;
    ra.center_norms       = index.center_norms().data_handle();
    ra.max_residual_norms = index.max_residual_norms().data_handle();
    ra.n_lists            = nl;
    ra.padded_dim         = pd;
    ra.eps0               = eps0;
    ra.kappa              = kappa;
    ra.gamma_dim          = gamma_dim;
    ra.gamma_padded       = gamma_padded;
    ra.l2                 = l2;
    ra.cosine             = cosine;
    ra.exact              = params.exact;
    ra.accept             = out;
    ra.undecided          = next.sink();
    ra.check              = check.sink();
    launch_refine(res, ra);
  }

  // 6. exact level
  stop_full_queries(check.sink(), check.n, out, stream.get());
  check.finish(stream.get());
  record(n_refine, check);
  exact_args<T> ea{};
  ea.in                       = check.source();
  ea.ids                      = index.indices().data_handle();
  ea.queries                  = queries.data_handle();
  ea.qs                       = qs;
  ea.qp                       = qp;
  ea.dim                      = dim;
  ea.padded_dim               = pd;
  ea.gamma_dim                = gamma_dim;
  ea.metric                   = cosine ? 1 : (l2 ? 2 : 0);
  ea.accept                   = out;
  constexpr int kExactThreads = 256;
  auto launch_exact           = [&]() {
    const int grid =
      persistent_grid(reinterpret_cast<const void*>(exact_kernel<T>), kExactThreads, 0);
    exact_kernel<T><<<grid, kExactThreads, 0, stream.get()>>>(ea);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  };
  if (row_file == nullptr) {
    ea.rows = index.rows()->data_handle();
    launch_exact();
  } else {
    gather_and_decide(res, index, *row_file, check.source(), ea, launch_exact, trace.file_rows);
  }
}

/** A sub-range of a per-query (or broadcast) device vector. */
inline auto batch_slice(raft::device_vector_view<const float, int64_t> v, int64_t first, int64_t m)
  -> raft::device_vector_view<const float, int64_t>
{
  if (v.extent(0) == 1) { return v; }
  return raft::make_device_vector_view<const float, int64_t>(v.data_handle() + first, m);
}

/**
 * The caller-owned range search (see ivf_rabitq_bitplane.hpp), in internal query batches.
 * `band_need` (optional, [n_queries]) receives, per query, the capacity of the undecided-pair
 * buffers that keeps all of its pairs if it is `incomplete`, else 0 (for the owning form).
 */
template <typename T>
void range_search(
  raft::resources const& res,
  const range_search_params& params,
  const bitplane_index<T, int64_t>& index,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_vector_view<const float, int64_t> radii,
  std::optional<raft::device_vector_view<const float, int64_t>> margins,
  raft::device_vector_view<int64_t, int64_t> row_offsets,
  raft::device_vector_view<int64_t, int64_t> indices,
  std::optional<raft::device_vector_view<float, int64_t>> distances,
  raft::device_scalar_view<int64_t> n_neighbors,
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> status,
  const cuvs::neighbors::filtering::base_filter& sample_filter,
  int64_t* band_need = nullptr)
{
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_rabitq::range_search(n_queries = %zu, dim = %u)", size_t(queries.extent(0)), index.dim());
  check_search_inputs(params, index, queries, radii, margins);
  RAFT_EXPECTS(row_offsets.extent(0) == queries.extent(0) + 1,
               "ivf_rabitq range_search: row_offsets must have n_queries + 1 elements");
  RAFT_EXPECTS(params.query_status.extent(0) == 0,
               "ivf_rabitq range_search: query_status is an output of the owning form; the "
               "caller-owned form takes its statuses as an argument");
  RAFT_EXPECTS(!distances.has_value() || distances->extent(0) == indices.extent(0),
               "ivf_rabitq range_search: indices and distances must have the same extent");
  RAFT_EXPECTS(!status.has_value() || status->extent(0) == queries.extent(0),
               "ivf_rabitq range_search: status must have one element per query");
  const auto bits         = filter_bits(sample_filter);
  const int64_t n_queries = queries.extent(0);
  auto mr                 = raft::resource::get_workspace_resource_ref(res);
  // the row file of the whole call (and of its staging leases), even if the index's is replaced
  const auto row_file = index.row_file_data();
  // the best pairs are ranked by exact distances: every accepted pair is compared with its row,
  // and every pair is staged, with its distance
  const bool best = params.select == cuvs::neighbors::range_select::best;
  auto sp         = params;
  sp.exact        = params.exact || best;
  rd::pair_sink sink(res,
                     n_queries,
                     best ? rd::best_staging_capacity(res, indices.extent(0))
                          : rd::staging_capacity(res, indices.extent(0)),
                     distances.has_value() || best,
                     mr);
  sink.reset(res);
  // the cap (see "Result cap" in range_search.hpp)
  sink.max_k               = static_cast<uint64_t>(params.max_k);
  sink.lower_bound_totals  = !best && params.max_k > 0 && !params.exact_totals;
  sink.best                = best;
  sink.similarity          = rd::is_similarity(index.metric());
  const uint64_t free_ws   = raft::resource::get_workspace_free_bytes(res);
  int64_t budget           = band_budget(raft::resource::get_workspace_free_bytes(res));
  uint32_t pq              = band_per_query(params, n_queries, budget);
  const uint64_t one_query = kBandBytesPerPair * uint64_t{pq} + 48;
  RAFT_EXPECTS(n_queries == 0 || one_query <= free_ws,
               "ivf_rabitq range_search: the undecided-pair buffers of one query (%u pairs per "
               "buffer, %llu bytes) do not fit in the free workspace (%llu bytes); probe fewer "
               "lists, use a smaller radius or a larger workspace",
               pq,
               static_cast<unsigned long long>(one_query),
               static_cast<unsigned long long>(free_ws));
  int64_t bq = batch_queries(params, index.size(), index.n_lists(), index.padded_dim(), pq, budget);
  for (int64_t q0 = 0; q0 < n_queries;) {
    const int64_t m = std::min(bq, n_queries - q0);
    std::optional<raft::device_vector_view<const float, int64_t>> g;
    if (margins.has_value()) { g = batch_slice(*margins, q0, m); }
    bool scanning = false;
    try {
      search_into_sink(res,
                       sp,
                       index,
                       row_file,
                       raft::make_device_matrix_view<const float, int64_t>(
                         queries.data_handle() + q0 * index.dim(), m, index.dim()),
                       batch_slice(radii, q0, m),
                       g,
                       pq,
                       accept_sink{sink.view(), static_cast<uint32_t>(q0)},
                       bits,
                       {},
                       &scanning);
    } catch (const rmm::out_of_memory&) {
      // the batch's buffers could not be allocated before it pushed a pair (the device has less
      // memory than the workspace limit allows, e.g. it holds a large index): halve their budget,
      // down to the default share's floor and to single queries, and search the batch again
      if (scanning || (bq == 1 && pq == band_per_query(params, n_queries, 0))) { throw; }
      budget /= 2;
      pq = band_per_query(params, n_queries, budget);
      bq = batch_queries(params, index.size(), index.n_lists(), index.padded_dim(), pq, budget);
      continue;
    }
    q0 += m;
  }
  rd::finalize_range_output(
    res,
    sink,
    row_offsets,
    indices,
    distances,
    n_neighbors,
    status,
    params.total_neighbors.extent(0) > 0 ? params.total_neighbors.data_handle() : nullptr);
  if (band_need != nullptr && n_queries > 0) {
    static_assert(sizeof(unsigned long long) == sizeof(int64_t));
    raft::copy(band_need,
               reinterpret_cast<const int64_t*>(sink.incomplete.data()),
               n_queries,
               raft::resource::get_cuda_stream(res));
  }
}

/** Gathers the queries, radii and margins of a subset (one block per query). */
RAFT_KERNEL gather_subset_kernel(const float* __restrict__ queries,
                                 const float* __restrict__ radii,
                                 int64_t n_radii,
                                 const float* __restrict__ margins,
                                 int64_t n_margins,
                                 const int64_t* __restrict__ subset,
                                 int64_t m,
                                 uint32_t dim,
                                 float* __restrict__ q_out,
                                 float* __restrict__ r_out,
                                 float* __restrict__ g_out)
{
  const int64_t i = blockIdx.x;
  if (i >= m) { return; }
  const int64_t src = subset[i];
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    q_out[i * dim + d] = queries[src * dim + d];
  }
  if (threadIdx.x == 0) {
    r_out[i] = radii[n_radii == 1 ? 0 : src];
    if (margins != nullptr) { g_out[i] = margins[n_margins == 1 ? 0 : src]; }
  }
}

RAFT_KERNEL fill_radius_kernel(float* __restrict__ out, float radius) { *out = radius; }

/** A one-element device radius written by a kernel (stream-ordered and graph-capturable). */
inline auto device_radius(raft::resources const& res, float radius) -> rmm::device_uvector<float>
{
  auto stream = raft::resource::get_cuda_stream(res);
  rmm::device_uvector<float> r(1, stream, raft::resource::get_workspace_resource_ref(res));
  fill_radius_kernel<<<1, 1, 0, stream.get()>>>(r.data(), radius);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  return r;
}

/**
 * Default first-round capacity of the owning form: 65536 pairs per query (rows that overflow it are
 * searched again with their exact counts), at most what one call can stage.
 */
inline auto default_capacity(raft::resources const& res, int64_t n_queries) -> int64_t
{
  constexpr int64_t kPairsPerQuery = int64_t{1} << 16;
  const auto stage                 = static_cast<int64_t>(
    std::min<uint64_t>(rd::staging_capacity(res, std::numeric_limits<int64_t>::max()), 1ull << 62));
  return std::max<int64_t>(1, std::min(n_queries * kPairsPerQuery, stage));
}

/** The owning range search (see ivf_rabitq_bitplane.hpp). */
template <typename T>
void range_search(raft::resources const& res,
                  const range_search_params& params,
                  const bitplane_index<T, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  raft::device_vector_view<const float, int64_t> radii,
                  std::optional<raft::device_vector_view<const float, int64_t>> margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  check_search_inputs(params, index, queries, radii, margins);
  const int64_t n_queries = queries.extent(0);
  const uint32_t dim      = index.dim();
  auto stream             = raft::resource::get_cuda_stream(res);
  auto ws                 = raft::resource::get_workspace_resource_ref(res);
  const int64_t capacity =
    params.capacity_hint > 0 ? params.capacity_hint : default_capacity(res, n_queries);
  // a re-run of incomplete queries searches with the band capacity they need
  auto search = [&](const int64_t* subset, int64_t m, const rd::range_outputs& out) {
    auto p            = params;
    p.total_neighbors = out.total_neighbors_view();
    p.query_status    = {};
    if (out.band_capacity > 0) { p.band_capacity = out.band_capacity; }
    if (subset == nullptr) {
      range_search<T>(res,
                      p,
                      index,
                      queries,
                      radii,
                      margins,
                      out.row_offsets_view(),
                      out.indices_view(),
                      out.distances_view(),
                      out.n_neighbors_view(),
                      out.status_view(),
                      sample_filter,
                      out.band_need);
      return;
    }
    rmm::device_uvector<float> q(m * dim, stream, ws);
    rmm::device_uvector<float> r(m, stream, ws);
    rmm::device_uvector<float> g(margins.has_value() ? m : 0, stream, ws);
    if (m > 0) {
      gather_subset_kernel<<<static_cast<unsigned>(m), 128, 0, stream.get()>>>(
        queries.data_handle(),
        radii.data_handle(),
        radii.extent(0),
        margins.has_value() ? margins->data_handle() : nullptr,
        margins.has_value() ? margins->extent(0) : 0,
        subset,
        m,
        dim,
        q.data(),
        r.data(),
        g.data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    std::optional<raft::device_vector_view<const float, int64_t>> gm;
    if (margins.has_value()) {
      gm = raft::make_device_vector_view<const float, int64_t>(g.data(), m);
    }
    range_search<T>(res,
                    p,
                    index,
                    raft::make_device_matrix_view<const float, int64_t>(q.data(), m, dim),
                    raft::make_device_vector_view<const float, int64_t>(r.data(), m),
                    gm,
                    out.row_offsets_view(),
                    out.indices_view(),
                    out.distances_view(),
                    out.n_neighbors_view(),
                    out.status_view(),
                    sample_filter,
                    out.band_need);
  };
  RAFT_EXPECTS(params.query_status.extent(0) == 0 || params.query_status.extent(0) == n_queries,
               "ivf_rabitq range_search: query_status must hold one status per query, or be empty");
  rd::range_search_owning(
    res,
    n_queries,
    capacity,
    search,
    result,
    params.max_k,
    params.total_neighbors.extent(0) > 0 ? params.total_neighbors.data_handle() : nullptr,
    params.query_status.extent(0) > 0 ? params.query_status.data_handle() : nullptr,
    params.select == cuvs::neighbors::range_select::best);
}

/** What a traced search did (see trace_range_search). */
struct range_trace {
  std::vector<int64_t> level_counts;  ///< pairs every code level passed on (see search_trace)
  int64_t file_rows = 0;              ///< rows the exact level read from a row file
};

/**
 * A caller-owned search of `queries` in one batch that only records what its levels did (see
 * search_trace), with the counts and cap of `params`; nothing is written. Exported from libcuvs
 * only for its unit tests (the float instance); not public API.
 */
template <typename T>
auto trace_range_search_impl(
  raft::resources const& res,
  const range_search_params& params,
  const bitplane_index<T, int64_t>& index,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_vector_view<const float, int64_t> radii) -> range_trace
{
  check_search_inputs(params, index, queries, radii, std::nullopt);
  const int64_t n_queries = queries.extent(0);
  auto stream             = raft::resource::get_cuda_stream(res);
  auto mr                 = raft::resource::get_workspace_resource_ref(res);
  const bool best         = params.select == cuvs::neighbors::range_select::best;
  auto sp                 = params;
  sp.exact                = params.exact || best;
  rd::pair_sink sink(res,
                     n_queries,
                     best ? rd::best_staging_capacity(res, int64_t{1} << 30)
                          : rd::staging_capacity(res, int64_t{1} << 30, n_queries, params.max_k),
                     false,
                     mr);
  sink.max_k              = static_cast<uint64_t>(params.max_k);
  sink.lower_bound_totals = !best && params.max_k > 0 && !params.exact_totals;
  sink.best               = best;
  sink.reset(res);
  const int64_t budget = band_budget(raft::resource::get_workspace_free_bytes(res));
  const uint32_t pq    = band_per_query(params, n_queries, budget);
  RAFT_EXPECTS(
    n_queries <=
      batch_queries(params, index.size(), index.n_lists(), index.padded_dim(), pq, budget),
    "trace_range_search: the queries must fit in one batch");
  range_trace out;
  rmm::device_uvector<int64_t> counts(index.n_levels(), stream, mr);
  RAFT_CUDA_TRY(cudaMemsetAsync(counts.data(), 0, counts.size() * sizeof(int64_t), stream.get()));
  search_trace trace;
  trace.level_counts = counts.data();
  trace.file_rows    = &out.file_rows;
  search_into_sink(res,
                   sp,
                   index,
                   index.row_file_data(),
                   queries,
                   radii,
                   std::nullopt,
                   pq,
                   accept_sink{sink.view(), 0},
                   rd::filter_bitset{},
                   trace);
  out.level_counts.resize(counts.size());
  raft::update_host(out.level_counts.data(), counts.data(), counts.size(), stream);
  raft::resource::sync_stream(res);
  return out;
}

/** trace_range_search_impl for float rows, exported for the unit tests. */
CUVS_EXPORT auto trace_range_search(
  raft::resources const& res,
  const range_search_params& params,
  const bitplane_index<float, int64_t>& index,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_vector_view<const float, int64_t> radii) -> range_trace;

/** Whether `cal` was computed for `index`, or applies to any index. */
template <typename T>
auto is_calibration_of(raft::resources const& res,
                       const cuvs::neighbors::range_calibration& cal,
                       const bitplane_index<T, int64_t>& index) -> bool
{
  if (cal.metric != index.metric()) { return false; }
  if (cal.n_lists == 0 && cal.dim == 0 && cal.centroid_checksum == 0) { return true; }
  if (cal.n_lists != index.n_lists() || cal.dim != index.dim()) { return false; }
  return cal.centroid_checksum == rd::centers_checksum(res, index.centers());
}

/** Maps every ground-truth index to its list (-1 when the index has no such row). */
RAFT_KERNEL gt_lists_kernel(const int64_t* __restrict__ gt_indices,
                            int64_t n,
                            const int32_t* __restrict__ list_of_id,
                            int64_t n_rows,
                            int32_t* __restrict__ out)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n;
       i += int64_t{gridDim.x} * blockDim.x) {
    const int64_t id = gt_indices[i];
    out[i]           = (id >= 0 && id < n_rows) ? list_of_id[id] : -1;
  }
}

/** list_of_id[indices[pos]] = list of pos. */
RAFT_KERNEL list_of_id_kernel(const int64_t* __restrict__ offsets,
                              uint32_t n_lists,
                              const int64_t* __restrict__ ids,
                              int64_t n_rows,
                              int32_t* __restrict__ out)
{
  for (int64_t pos = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; pos < n_rows;
       pos += int64_t{gridDim.x} * blockDim.x) {
    out[ids[pos]] = static_cast<int32_t>(find_list(offsets, n_lists, pos));
  }
}

/** Calibration of the probe margins (see ivf_rabitq_bitplane.hpp). */
template <typename T>
auto calibrate_range(raft::resources const& res,
                     const cuvs::neighbors::range_calibration_params& params,
                     const bitplane_index<T, int64_t>& index,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                     raft::device_vector_view<const int64_t, int64_t> gt_offsets,
                     raft::device_vector_view<const int64_t, int64_t> gt_indices,
                     raft::device_vector_view<const float, int64_t> gt_distances)
  -> cuvs::neighbors::range_calibration
{
  RAFT_EXPECTS(queries.extent(1) == index.dim(),
               "ivf_rabitq calibrate_range: the queries must have the index's dimension");
  RAFT_EXPECTS(gt_indices.extent(0) == gt_distances.extent(0),
               "ivf_rabitq calibrate_range: gt_indices and gt_distances must have the same size");
  auto stream       = raft::resource::get_cuda_stream(res);
  auto mr           = raft::resource::get_workspace_resource_ref(res);
  const int64_t b   = queries.extent(0);
  const int64_t n   = index.size();
  const bool cosine = index.metric() == cuvs::distance::DistanceType::CosineExpanded;
  rmm::device_uvector<int32_t> list_of_id(n, stream, mr);
  list_of_id_kernel<<<grid_for(n, 256), 256, 0, stream.get()>>>(index.list_offsets().data_handle(),
                                                                index.n_lists(),
                                                                index.indices().data_handle(),
                                                                n,
                                                                list_of_id.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  // the lists of the ground-truth entries, chunk by chunk (the ground truth may be in host memory)
  rd::gt_list_map map_lists;
  map_lists.map = [&](int64_t first, int64_t m, int32_t* lists) {
    gt_lists_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(
      gt_indices.data_handle() + first, m, list_of_id.data(), n, lists);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  };
  // the probe plan's queries: normalized for the cosine metric
  rmm::device_uvector<float> qc(cosine ? b * index.dim() : 0, stream, mr);
  rmm::device_uvector<double> qn2(cosine ? b : 0, stream, mr);
  if (cosine) {
    prepare_queries_kernel<<<grid_for(b * 32, 256), 256, 0, stream.get()>>>(
      queries.data_handle(), b, index.dim(), index.dim(), true, qc.data(), qn2.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  auto cal = rd::calibrate_margins(res,
                                   params,
                                   index.metric(),
                                   raft::make_device_matrix_view<const float, int64_t>(
                                     cosine ? qc.data() : queries.data_handle(), b, index.dim()),
                                   index.centers(),
                                   index.center_norms(),
                                   gt_offsets,
                                   map_lists,
                                   gt_distances);
  // the fingerprint of the index
  cal.n_lists           = index.n_lists();
  cal.dim               = index.dim();
  cal.centroid_checksum = rd::centers_checksum(res, index.centers());
  return cal;
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
