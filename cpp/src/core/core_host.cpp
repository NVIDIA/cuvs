/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../stats/detail/batched/silhouette_score.cuh"
#include "../stats/detail/silhouette_score.cuh"
#include "../stats/trustworthiness_score_kernels.hpp"
#include "../util/host_memory.hpp"
#include "../util/kvikio_io.hpp"
#include "detail/shared_primitives.hpp"
#include "detail/shared_primitives_kernels.hpp"
#include "nvtx.hpp"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/stats/silhouette_score.hpp>
#include <cuvs/stats/trustworthiness_score.hpp>
#include <cuvs/util/file_io.hpp>
#include <cuvs/util/host_memory.hpp>

#include <kvikio/file_handle.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuvs::core::detail {

void row_l2_norm(cudaStream_t stream,
                 const float* input,
                 float* out,
                 int64_t n_rows,
                 int64_t n_cols,
                 bool take_sqrt,
                 bool dry_run)
{
  if (dry_run) { return; }
  launch_row_l2_norm(stream, input, out, n_rows, n_cols, take_sqrt);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void row_l2_norm(cudaStream_t stream,
                 const double* input,
                 double* out,
                 int64_t n_rows,
                 int64_t n_cols,
                 bool take_sqrt,
                 bool dry_run)
{
  if (dry_run) { return; }
  launch_row_l2_norm(stream, input, out, n_rows, n_cols, take_sqrt);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void row_l2_norm(cudaStream_t stream,
                 const half* input,
                 float* out,
                 int64_t n_rows,
                 int64_t n_cols,
                 bool take_sqrt,
                 bool dry_run)
{
  if (dry_run) { return; }
  launch_row_l2_norm(stream, input, out, n_rows, n_cols, take_sqrt);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void row_l2_norm(cudaStream_t stream,
                 const int8_t* input,
                 float* out,
                 int64_t n_rows,
                 int64_t n_cols,
                 bool take_sqrt,
                 bool dry_run)
{
  if (dry_run) { return; }
  launch_row_l2_norm(stream, input, out, n_rows, n_cols, take_sqrt);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void row_l2_norm(cudaStream_t stream,
                 const uint8_t* input,
                 float* out,
                 int64_t n_rows,
                 int64_t n_cols,
                 bool take_sqrt,
                 bool dry_run)
{
  if (dry_run) { return; }
  launch_row_l2_norm(stream, input, out, n_rows, n_cols, take_sqrt);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void row_sum(
  cudaStream_t stream, const float* input, float* out, int64_t n_rows, int64_t n_cols, bool dry_run)
{
  if (dry_run) { return; }
  launch_row_sum(stream, input, out, n_rows, n_cols);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void row_sum(cudaStream_t stream,
             const double* input,
             double* out,
             int64_t n_rows,
             int64_t n_cols,
             bool dry_run)
{
  if (dry_run) { return; }
  launch_row_sum(stream, input, out, n_rows, n_cols);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename T>
void column_mean(raft::resources const& handle,
                 raft::device_matrix_view<const T, int64_t> input,
                 T* out)
{
  if (raft::resource::get_dry_run_flag(handle)) { return; }
  launch_column_mean(raft::resource::get_cuda_stream(handle).get(),
                     input.data_handle(),
                     out,
                     input.extent(0),
                     input.extent(1));
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template void column_mean(raft::resources const&,
                          raft::device_matrix_view<const float, int64_t>,
                          float*);
template void column_mean(raft::resources const&,
                          raft::device_matrix_view<const double, int64_t>,
                          double*);

void histogram_auto_u32(cudaStream_t stream,
                        int32_t* bins,
                        int64_t n_bins,
                        const uint32_t* data,
                        int64_t n_rows,
                        int64_t n_cols)
{
  launch_histogram_auto_u32(stream, bins, n_bins, data, n_rows, n_cols);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void gather_rows_device_bytes(raft::resources const& handle,
                              const void* input,
                              int64_t ld,
                              int64_t /*n_rows_input*/,
                              int64_t n_cols,
                              int elem_bytes,
                              const int64_t* indices,
                              int64_t n_samples,
                              void* output)
{
  RAFT_EXPECTS(elem_bytes == 1 || elem_bytes == 2 || elem_bytes == 4 || elem_bytes == 8,
               "gather_rows_device_bytes: unsupported elem_bytes=%d",
               elem_bytes);
  if (raft::resource::get_dry_run_flag(handle)) { return; }
  launch_gather_rows_device_bytes(raft::resource::get_cuda_stream(handle).get(),
                                  input,
                                  ld,
                                  n_cols,
                                  elem_bytes,
                                  indices,
                                  n_samples,
                                  output);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::core::detail

namespace cuvs {
namespace stats {
namespace {
template <typename value_t, typename label_t, typename idx_t>
value_t _silhouette_score(
  raft::resources const& handle,
  raft::device_matrix_view<const value_t, idx_t, raft::row_major> X_in,
  raft::device_vector_view<const label_t, idx_t> labels,
  std::optional<raft::device_vector_view<value_t, idx_t>> silhouette_score_per_sample,
  idx_t n_unique_labels,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded)
{
  RAFT_EXPECTS(labels.extent(0) == X_in.extent(0), "Size mismatch between labels and data");

  value_t* silhouette_score_per_sample_ptr = nullptr;
  if (silhouette_score_per_sample.has_value()) {
    silhouette_score_per_sample_ptr = silhouette_score_per_sample.value().data_handle();
    RAFT_EXPECTS(silhouette_score_per_sample.value().extent(0) == X_in.extent(0),
                 "Size mismatch between silhouette_score_per_sample and data");
  }
  return detail::silhouette_score(handle,
                                  X_in.data_handle(),
                                  X_in.extent(0),
                                  X_in.extent(1),
                                  labels.data_handle(),
                                  n_unique_labels,
                                  silhouette_score_per_sample_ptr,
                                  raft::resource::get_cuda_stream(handle).get(),
                                  metric);
}

template <typename value_t, typename label_t, typename idx_t>
value_t _silhouette_score_batched(
  raft::resources const& handle,
  raft::device_matrix_view<const value_t, idx_t, raft::row_major> X,
  raft::device_vector_view<const label_t, idx_t> labels,
  std::optional<raft::device_vector_view<value_t, idx_t>> silhouette_score_per_sample,
  idx_t n_unique_labels,
  idx_t batch_size,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded)
{
  static_assert(std::is_integral_v<idx_t>,
                "silhouette_score_batched: The index type "
                "of each mdspan argument must be an integral type.");
  static_assert(std::is_integral_v<label_t>,
                "silhouette_score_batched: The label type must be an integral type.");
  RAFT_EXPECTS(labels.extent(0) == X.extent(0), "Size mismatch between labels and data");

  value_t* scores_ptr = nullptr;
  if (silhouette_score_per_sample.has_value()) {
    scores_ptr = silhouette_score_per_sample.value().data_handle();
    RAFT_EXPECTS(silhouette_score_per_sample.value().extent(0) == X.extent(0),
                 "Size mismatch between silhouette_score_per_sample and data");
  }
  return cuvs::stats::batched::detail::silhouette_score<value_t, int, label_t>(handle,
                                                                               X.data_handle(),
                                                                               X.extent(0),
                                                                               X.extent(1),
                                                                               labels.data_handle(),
                                                                               n_unique_labels,
                                                                               scores_ptr,
                                                                               batch_size,
                                                                               metric);
}
}  // namespace

float silhouette_score(
  raft::resources const& handle,
  raft::device_matrix_view<const float, int64_t, raft::row_major> X_in,
  raft::device_vector_view<const int, int64_t> labels,
  std::optional<raft::device_vector_view<float, int64_t>> silhouette_score_per_sample,
  int64_t n_unique_labels,
  cuvs::distance::DistanceType metric)
{
  return _silhouette_score(
    handle, X_in, labels, silhouette_score_per_sample, n_unique_labels, metric);
}

double silhouette_score(
  raft::resources const& handle,
  raft::device_matrix_view<const double, int64_t, raft::row_major> X_in,
  raft::device_vector_view<const int, int64_t> labels,
  std::optional<raft::device_vector_view<double, int64_t>> silhouette_score_per_sample,
  int64_t n_unique_labels,
  cuvs::distance::DistanceType metric)
{
  return _silhouette_score(
    handle, X_in, labels, silhouette_score_per_sample, n_unique_labels, metric);
}

float silhouette_score_batched(
  raft::resources const& handle,
  raft::device_matrix_view<const float, int64_t, raft::row_major> X,
  raft::device_vector_view<const int, int64_t> labels,
  std::optional<raft::device_vector_view<float, int64_t>> silhouette_score_per_sample,
  int64_t n_unique_labels,
  int64_t batch_size,
  cuvs::distance::DistanceType metric)
{
  return _silhouette_score_batched(
    handle, X, labels, silhouette_score_per_sample, n_unique_labels, batch_size, metric);
}

double silhouette_score_batched(
  raft::resources const& handle,
  raft::device_matrix_view<const double, int64_t, raft::row_major> X,
  raft::device_vector_view<const int, int64_t> labels,
  std::optional<raft::device_vector_view<double, int64_t>> silhouette_score_per_sample,
  int64_t n_unique_labels,
  int64_t batch_size,
  cuvs::distance::DistanceType metric)
{
  return _silhouette_score_batched(
    handle, X, labels, silhouette_score_per_sample, n_unique_labels, batch_size, metric);
}
};  // namespace stats
};  // namespace cuvs

namespace cuvs::stats {

double trustworthiness_score(
  raft::resources const& handle,
  raft::device_matrix_view<const float, int64_t, raft::row_major> X,
  raft::device_matrix_view<const float, int64_t, raft::row_major> X_embedded,
  int n_neighbors,
  cuvs::distance::DistanceType metric,
  int batch_size)
{
  RAFT_EXPECTS(X.extent(0) == X_embedded.extent(0), "Size mismatch between X and X_embedded");
  RAFT_EXPECTS(X.extent(0) <= std::numeric_limits<int>::max(), "Index type not supported");

  const int n         = static_cast<int>(X.extent(0));
  const int m         = static_cast<int>(X.extent(1));
  const int d         = static_cast<int>(X_embedded.extent(1));
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();

  const int knn_alloc = n * (n_neighbors + 1);
  rmm::device_uvector<int64_t> emb_ind(knn_alloc, stream);
  rmm::device_uvector<float> emb_dist(knn_alloc, stream);

  {
    auto input_view =
      raft::make_device_matrix_view<const float, int64_t>(X_embedded.data_handle(), n, d);
    auto index = cuvs::neighbors::brute_force::build(handle, input_view, metric);
    cuvs::neighbors::brute_force::search(
      handle,
      index,
      input_view,
      raft::make_device_matrix_view<int64_t, int64_t>(emb_ind.data(), n, n_neighbors + 1),
      raft::make_device_matrix_view<float, int64_t>(emb_dist.data(), n, n_neighbors + 1),
      cuvs::neighbors::filtering::none_sample_filter{});
  }

  const int pairwise_alloc = batch_size * n;
  rmm::device_uvector<int> X_ind(pairwise_alloc, stream);
  rmm::device_uvector<float> X_dist(pairwise_alloc, stream);
  rmm::device_uvector<int> lookup_table(pairwise_alloc, stream);

  double t = 0.0;
  rmm::device_scalar<double> t_dbuf(stream);

  int to_do = n;
  while (to_do > 0) {
    const int cur_batch_size = std::min(to_do, batch_size);

    cuvs::distance::pairwise_distance(
      handle,
      raft::make_device_matrix_view<const float, std::int64_t>(
        X.data_handle() + static_cast<size_t>(n - to_do) * m, cur_batch_size, m),
      raft::make_device_matrix_view<const float, std::int64_t>(X.data_handle(), n, m),
      raft::make_device_matrix_view<float, std::int64_t>(X_dist.data(), cur_batch_size, n),
      metric);

    size_t col_sort_ws_size = 0;
    bool alloc_workspace    = false;
    detail::sort_cols_per_row_f32(X_dist.data(),
                                  X_ind.data(),
                                  cur_batch_size,
                                  n,
                                  alloc_workspace,
                                  nullptr,
                                  col_sort_ws_size,
                                  stream);
    if (alloc_workspace) {
      rmm::device_uvector<char> sort_ws(col_sort_ws_size, stream);
      detail::sort_cols_per_row_f32(X_dist.data(),
                                    X_ind.data(),
                                    cur_batch_size,
                                    n,
                                    alloc_workspace,
                                    sort_ws.data(),
                                    col_sort_ws_size,
                                    stream);
    }

    const int lookup_work = cur_batch_size * n;
    detail::launch_build_lookup_table(lookup_table.data(), X_ind.data(), n, lookup_work, stream);

    RAFT_CUDA_TRY(cudaMemsetAsync(t_dbuf.data(), 0, sizeof(double), stream));

    const int k           = n_neighbors + 1;
    const auto* neighbors = emb_ind.data() + static_cast<size_t>(n - to_do) * k;
    detail::launch_compute_rank_i64(
      t_dbuf.data(), lookup_table.data(), neighbors, n, k, cur_batch_size * k, stream);
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    t += t_dbuf.value(stream);
    to_do -= cur_batch_size;
  }

  t = 1.0 - ((2.0 / ((n * n_neighbors) * ((2.0 * n) - (3.0 * n_neighbors) - 1.0))) * t);
  return t;
}

}  // namespace cuvs::stats

namespace cuvs::util {
namespace {

constexpr size_t kPosixTransferSize = size_t{1} << 30;

struct file_identity {
  dev_t device;
  ino_t inode;
};

file_identity get_file_identity(int fd, const char* description)
{
  struct stat status{};
  RAFT_EXPECTS(::fstat(fd, &status) == 0,
               "Failed to stat %s file descriptor: %s",
               description,
               std::strerror(errno));
  return {status.st_dev, status.st_ino};
}

void expect_matching_file_identity(file_identity expected,
                                   int actual_fd,
                                   const char* actual_description,
                                   const std::string& path)
{
  RAFT_EXPECTS(actual_fd >= 0, "kvikio did not open %s file descriptor", actual_description);

  const auto actual = get_file_identity(actual_fd, actual_description);
  RAFT_EXPECTS(actual.device == expected.device && actual.inode == expected.inode,
               "File path changed while opening %s for kvikio I/O",
               path.c_str());
}

void validate_kvikio_handle_matches_fd(const file_descriptor& fd,
                                       const kvikio::FileHandle& handle,
                                       const std::string& path)
{
  const auto expected = get_file_identity(fd.get(), "source");

  const int buffered_fd = handle.fd(false);
  expect_matching_file_identity(expected, buffered_fd, "kvikio buffered", path);

  const int direct_fd = handle.fd(true);
  if (direct_fd >= 0 && direct_fd != buffered_fd) {
    expect_matching_file_identity(expected, direct_fd, "kvikio direct", path);
  }
}

void validate_kvikio_handles_match(const kvikio::FileHandle& expected,
                                   const kvikio::FileHandle& actual,
                                   const std::string& path)
{
  const auto expected_identity = get_file_identity(expected.fd(false), "stream");

  const int buffered_fd = actual.fd(false);
  expect_matching_file_identity(expected_identity, buffered_fd, "kvikio buffered", path);

  const int direct_fd = actual.fd(true);
  if (direct_fd >= 0 && direct_fd != buffered_fd) {
    expect_matching_file_identity(expected_identity, direct_fd, "kvikio direct", path);
  }
}

off_t checked_posix_offset(uint64_t file_offset, size_t buffer_offset)
{
  RAFT_EXPECTS(buffer_offset <= std::numeric_limits<uint64_t>::max() - file_offset,
               "File offset overflow");
  const uint64_t position = file_offset + buffer_offset;
  RAFT_EXPECTS(position <= static_cast<uint64_t>(std::numeric_limits<off_t>::max()),
               "File offset exceeds the POSIX offset range");
  return static_cast<off_t>(position);
}

void read_large_file_posix(const file_descriptor& fd,
                           void* dest_ptr,
                           size_t total_bytes,
                           uint64_t file_offset)
{
  auto* destination = static_cast<char*>(dest_ptr);
  size_t bytes_read = 0;

  while (bytes_read < total_bytes) {
    const size_t chunk_size = std::min(kPosixTransferSize, total_bytes - bytes_read);
    const off_t position    = checked_posix_offset(file_offset, bytes_read);
    ssize_t result          = 0;
    do {
      result = ::pread(fd.get(), destination + bytes_read, chunk_size, position);
    } while (result < 0 && errno == EINTR);

    RAFT_EXPECTS(result >= 0,
                 "Failed to read from file descriptor at offset %llu: %s",
                 static_cast<unsigned long long>(position),
                 std::strerror(errno));
    RAFT_EXPECTS(result > 0,
                 "Incomplete read from file descriptor: expected %zu bytes, got %zu",
                 total_bytes,
                 bytes_read);
    bytes_read += static_cast<size_t>(result);
  }
}

void write_large_file_posix(const file_descriptor& fd,
                            const void* data_ptr,
                            size_t total_bytes,
                            uint64_t file_offset)
{
  const auto* source   = static_cast<const char*>(data_ptr);
  size_t bytes_written = 0;

  while (bytes_written < total_bytes) {
    const size_t chunk_size = std::min(kPosixTransferSize, total_bytes - bytes_written);
    const off_t position    = checked_posix_offset(file_offset, bytes_written);
    ssize_t result          = 0;
    do {
      result = ::pwrite(fd.get(), source + bytes_written, chunk_size, position);
    } while (result < 0 && errno == EINTR);

    RAFT_EXPECTS(result >= 0,
                 "Failed to write to file descriptor at offset %llu: %s",
                 static_cast<unsigned long long>(position),
                 std::strerror(errno));
    RAFT_EXPECTS(result > 0,
                 "Incomplete write to file descriptor: expected %zu bytes, wrote %zu",
                 total_bytes,
                 bytes_written);
    bytes_written += static_cast<size_t>(result);
  }
}

}  // namespace

void read_large_file(const file_descriptor& fd,
                     void* dest_ptr,
                     const size_t total_bytes,
                     const uint64_t file_offset)
{
  RAFT_EXPECTS(total_bytes > 0, "Total bytes must be greater than 0");
  RAFT_EXPECTS(dest_ptr != nullptr, "Destination pointer must not be nullptr");
  RAFT_EXPECTS(fd.is_valid(), "File descriptor must be valid");
  const std::string path = fd.get_path();
  if (path.empty()) {
    RAFT_EXPECTS(!detail::is_kvikio_device_memory(dest_ptr),
                 "Pathless POSIX I/O requires host memory");
    read_large_file_posix(fd, dest_ptr, total_bytes, file_offset);
    return;
  }

  // kvikio selects GPUDirect Storage (cuFile) for device destinations on a GDS-capable system, and
  // the POSIX + threadpool backend (with O_DIRECT when available) otherwise. The destination may be
  // host or device memory; kvikio detects which.
  auto handle = detail::open_kvikio_file_for_ace_io(path, "r", dest_ptr);
  validate_kvikio_handle_matches_fd(fd, handle, path);
  const size_t bytes_read = handle.pread(dest_ptr, total_bytes, file_offset).get();
  RAFT_EXPECTS(bytes_read == total_bytes,
               "Incomplete read from %s: expected %zu bytes, got %zu",
               path.c_str(),
               total_bytes,
               bytes_read);
}

void write_large_file(const file_descriptor& fd,
                      const void* data_ptr,
                      const size_t total_bytes,
                      const uint64_t file_offset)
{
  RAFT_EXPECTS(total_bytes > 0, "Total bytes must be greater than 0");
  RAFT_EXPECTS(data_ptr != nullptr, "Data pointer must not be nullptr");
  RAFT_EXPECTS(fd.is_valid(), "File descriptor must be valid");
  const std::string path = fd.get_path();
  if (path.empty()) {
    RAFT_EXPECTS(!detail::is_kvikio_device_memory(data_ptr),
                 "Pathless POSIX I/O requires host memory");
    write_large_file_posix(fd, data_ptr, total_bytes, file_offset);
    return;
  }

  // Open in read+write mode ("r+") so the existing numpy header and preallocation are preserved
  // (kvikio's "w" mode would truncate). The source may be host or device memory.
  auto handle = detail::open_kvikio_file_for_ace_io(path, "r+", data_ptr);
  validate_kvikio_handle_matches_fd(fd, handle, path);
  const size_t bytes_written = handle.pwrite(data_ptr, total_bytes, file_offset).get();
  RAFT_EXPECTS(bytes_written == total_bytes,
               "Incomplete write to %s: expected %zu bytes, wrote %zu",
               path.c_str(),
               total_bytes,
               bytes_written);
}

class kvikio_file_reader::impl {
 public:
  explicit impl(const std::string& path)
    : fd_(path, O_RDONLY),
      stream_(fd_.make_istream()),
      handle_(detail::open_kvikio_file_for_device_io(path, "r"))
  {
    validate_kvikio_handle_matches_fd(fd_, handle_, path);
  }

  std::istream& stream() { return stream_; }

  void read_device(void* data, size_t size)
  {
    RAFT_EXPECTS(data != nullptr || size == 0, "kvikio_file_reader: destination must not be null");
    if (size == 0) { return; }
    RAFT_EXPECTS(size <= static_cast<size_t>(std::numeric_limits<std::streamoff>::max()),
                 "kvikio_file_reader: read size exceeds stream offset range");

    const auto position = stream_.tellg();
    RAFT_EXPECTS(position != std::istream::pos_type(-1),
                 "kvikio_file_reader: failed to determine the current file position");
    const auto offset = static_cast<std::streamoff>(position);
    RAFT_EXPECTS(offset >= 0, "kvikio_file_reader: invalid negative file position");

    const size_t bytes_read = handle_.pread(data, size, static_cast<size_t>(offset)).get();
    RAFT_EXPECTS(bytes_read == size,
                 "kvikio_file_reader: short read (expected %llu, read %llu)",
                 static_cast<unsigned long long>(size),
                 static_cast<unsigned long long>(bytes_read));

    stream_.seekg(static_cast<std::streamoff>(size), std::ios_base::cur);
    RAFT_EXPECTS(stream_.good(), "kvikio_file_reader: failed to advance the file position");
  }

 private:
  file_descriptor fd_;
  fd_istream stream_;
  kvikio::FileHandle handle_;
};

kvikio_file_reader::kvikio_file_reader(const std::string& path)
  : impl_(std::make_unique<impl>(path))
{
}

kvikio_file_reader::~kvikio_file_reader() = default;

std::istream& kvikio_file_reader::stream() { return impl_->stream(); }

void kvikio_file_reader::read_device(void* data, size_t size) { impl_->read_device(data, size); }

// std::streambuf that stages output into a large buffer and writes full buffers to disk through
// kvikio at an increasing file offset. The trailing partial buffer is written on sync()/close().
class kvikio_ofstream::sbuf : public std::streambuf {
 public:
  sbuf(const std::string& path, size_t cap)
  try
    : path_(path),
      handle_(path, "w"),
      buffer_size_(std::max<size_t>(cap, kNumpyDataAlignment)),
      buffer_(std::make_unique_for_overwrite<char[]>(buffer_size_)) {
    RAFT_EXPECTS(buffer_size_ <= static_cast<size_t>(std::numeric_limits<int>::max()),
                 "kvikio_ofstream buffer size must fit in std::streambuf::pbump");
    setp(buffer_.get(), buffer_.get() + buffer_size_);
  } catch (const std::exception& e) {
    RAFT_FAIL("Cannot open file %s for writing: %s", path.c_str(), e.what());
  }

  ~sbuf() override
  {
    try {
      close();
    } catch (...) {
      // Swallow during destruction.
    }
  }

  void close()
  {
    if (closed_) { return; }
    flush_buffer();
    if (device_handle_) { device_handle_->close(); }
    handle_.close();
    closed_ = true;
  }

  void write_device(const void* data, size_t n)
  {
    RAFT_EXPECTS(!closed_, "kvikio_ofstream: write attempted after close");
    RAFT_EXPECTS(data != nullptr || n == 0, "kvikio_ofstream: device pointer must not be null");
    if (n == 0) { return; }

    flush_buffer();
    if (!detail::is_kvikio_device_memory(data)) {
      write_at_current_offset(handle_, data, n);
      return;
    }

    if (!device_handle_) {
      device_handle_ =
        std::make_unique<kvikio::FileHandle>(detail::open_kvikio_file_for_device_io(path_, "r+"));
      validate_kvikio_handles_match(handle_, *device_handle_, path_);
    }
    write_at_current_offset(*device_handle_, data, n);
  }

  // Total logical bytes accepted = already-written + currently-staged.
  [[nodiscard]] size_t bytes_written() const noexcept
  {
    return offset_ + static_cast<size_t>(pptr() - pbase());
  }

 protected:
  int_type overflow(int_type ch) override
  {
    RAFT_EXPECTS(!closed_, "kvikio_ofstream: write attempted after close");
    flush_buffer();
    if (!traits_type::eq_int_type(ch, traits_type::eof())) {
      *pptr() = traits_type::to_char_type(ch);
      pbump(1);
    }
    return traits_type::not_eof(ch);
  }

  std::streamsize xsputn(const char* input, std::streamsize count) override
  {
    RAFT_EXPECTS(!closed_, "kvikio_ofstream: write attempted after close");
    if (count <= 0) { return 0; }

    const auto requested = count;
    auto* current        = input;
    size_t remaining     = static_cast<size_t>(count);

    while (remaining > 0) {
      // If the caller hands us a large contiguous chunk, flush pending staged bytes and pass the
      // chunk straight to kvikio. This avoids std::streambuf's byte-at-a-time fallback path.
      if (remaining >= buffer_size_) {
        flush_buffer();
        write_at_current_offset(handle_, current, remaining);
        return requested;
      }

      size_t available = static_cast<size_t>(epptr() - pptr());
      if (available == 0) {
        flush_buffer();
        available = static_cast<size_t>(epptr() - pptr());
      }

      const size_t n = std::min(remaining, available);
      std::memcpy(pptr(), current, n);
      pbump(static_cast<int>(n));
      current += n;
      remaining -= n;
    }

    return requested;
  }

  int sync() override
  {
    try {
      flush_buffer();
      return 0;
    } catch (...) {
      return -1;
    }
  }

  // Support tellp(): report the current output position.
  pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override
  {
    if ((which & std::ios_base::out) && dir == std::ios_base::cur && off == 0) {
      return pos_type(static_cast<off_type>(bytes_written()));
    }
    return pos_type(off_type(-1));
  }

 private:
  void flush_buffer()
  {
    const size_t n = static_cast<size_t>(pptr() - pbase());
    if (n > 0) {
      write_at_current_offset(handle_, pbase(), n);
      setp(buffer_.get(), buffer_.get() + buffer_size_);
    }
  }

  void write_at_current_offset(kvikio::FileHandle& handle, const void* data, size_t n)
  {
    RAFT_EXPECTS(!closed_, "kvikio_ofstream: write attempted after close");
    const size_t w = handle.pwrite(data, n, offset_).get();
    RAFT_EXPECTS(w == n, "kvikio_ofstream: short write (expected %zu, wrote %zu)", n, w);
    offset_ += n;
  }

  std::string path_;
  kvikio::FileHandle handle_;
  std::unique_ptr<kvikio::FileHandle> device_handle_;
  // Staging buffer, deliberately left uninitialized: only [pbase(), pptr()) is ever passed to
  // kvikio, and those bytes are always written first. Value-initializing it would fault in and
  // zero every page of the (32 MiB by default) buffer on each open, even for tiny files.
  size_t buffer_size_;
  std::unique_ptr<char[]> buffer_;
  size_t offset_ = 0;
  bool closed_   = false;
};

kvikio_ofstream::kvikio_ofstream(const std::string& path, size_t buffer_size)
  : std::ostream(nullptr), buf_(std::make_unique<sbuf>(path, buffer_size))
{
  rdbuf(buf_.get());
}

kvikio_ofstream::~kvikio_ofstream()
{
  try {
    if (buf_) { buf_->close(); }
  } catch (...) {
    // Swallow during destruction.
  }
}

void kvikio_ofstream::close()
{
  if (buf_) { buf_->close(); }
}

kvikio_ofstream& kvikio_ofstream::write_device(const void* data, size_t size)
{
  buf_->write_device(data, size);
  return *this;
}

size_t kvikio_ofstream::bytes_written() const noexcept { return buf_ ? buf_->bytes_written() : 0; }

}  // namespace cuvs::util

namespace cuvs::util {
namespace {

struct cgroup_membership {
  detail::cgroup_version version;
  std::filesystem::path path;
};

struct cgroup_mount {
  detail::cgroup_version version;
  std::filesystem::path root;
  std::filesystem::path mount_point;
};

std::optional<size_t> parse_size(std::string_view text)
{
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
    text.remove_prefix(1);
  }
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
    text.remove_suffix(1);
  }
  if (text.empty()) { return std::nullopt; }

  size_t value            = 0;
  const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) { return std::nullopt; }
  return value;
}

std::optional<std::string> read_first_token(const std::filesystem::path& path)
{
  std::ifstream input(path);
  std::string token;
  if (!(input >> token)) { return std::nullopt; }
  return token;
}

bool contains_controller(std::string_view controllers, std::string_view expected)
{
  while (!controllers.empty()) {
    const auto separator  = controllers.find(',');
    const auto controller = controllers.substr(0, separator);
    if (controller == expected) { return true; }
    if (separator == std::string_view::npos) { break; }
    controllers.remove_prefix(separator + 1);
  }
  return false;
}

std::vector<std::string> split_whitespace(std::string_view text)
{
  std::istringstream stream{std::string{text}};
  std::vector<std::string> fields;
  for (std::string field; stream >> field;) {
    fields.push_back(std::move(field));
  }
  return fields;
}

std::string unescape_mount_path(std::string_view path)
{
  std::string result;
  result.reserve(path.size());
  for (size_t i = 0; i < path.size(); ++i) {
    if (path[i] == '\\' && i + 3 < path.size() && path[i + 1] >= '0' && path[i + 1] <= '7' &&
        path[i + 2] >= '0' && path[i + 2] <= '7' && path[i + 3] >= '0' && path[i + 3] <= '7') {
      const auto value =
        static_cast<char>((path[i + 1] - '0') * 64 + (path[i + 2] - '0') * 8 + (path[i + 3] - '0'));
      result.push_back(value);
      i += 3;
    } else {
      result.push_back(path[i]);
    }
  }
  return result;
}

std::vector<cgroup_membership> parse_cgroup_memberships(const std::filesystem::path& path)
{
  std::ifstream input(path);
  std::vector<cgroup_membership> memberships;
  for (std::string line; std::getline(input, line);) {
    const auto first_separator  = line.find(':');
    const auto second_separator = first_separator == std::string::npos
                                    ? std::string::npos
                                    : line.find(':', first_separator + 1);
    if (second_separator == std::string::npos) { continue; }

    const std::string_view hierarchy{line.data(), first_separator};
    const std::string_view controllers{line.data() + first_separator + 1,
                                       second_separator - first_separator - 1};
    const std::string_view cgroup_path{line.data() + second_separator + 1,
                                       line.size() - second_separator - 1};
    if (cgroup_path.empty() || cgroup_path.front() != '/') { continue; }

    if (hierarchy == "0" && controllers.empty()) {
      memberships.push_back({detail::cgroup_version::v2, std::filesystem::path{cgroup_path}});
    } else if (contains_controller(controllers, "memory")) {
      memberships.push_back({detail::cgroup_version::v1, std::filesystem::path{cgroup_path}});
    }
  }
  return memberships;
}

std::vector<cgroup_mount> parse_cgroup_mounts(const std::filesystem::path& path)
{
  std::ifstream input(path);
  std::vector<cgroup_mount> mounts;
  for (std::string line; std::getline(input, line);) {
    const auto separator = line.find(" - ");
    if (separator == std::string::npos) { continue; }

    const auto left  = split_whitespace(std::string_view{line}.substr(0, separator));
    const auto right = split_whitespace(std::string_view{line}.substr(separator + 3));
    if (left.size() < 6 || right.size() < 3) { continue; }

    std::optional<detail::cgroup_version> version;
    if (right[0] == "cgroup2") {
      version = detail::cgroup_version::v2;
    } else if (right[0] == "cgroup" && (contains_controller(left[5], "memory") ||
                                        contains_controller(right[2], "memory"))) {
      version = detail::cgroup_version::v1;
    }
    if (!version.has_value()) { continue; }

    mounts.push_back({*version,
                      std::filesystem::path{unescape_mount_path(left[3])}.lexically_normal(),
                      std::filesystem::path{unescape_mount_path(left[4])}.lexically_normal()});
  }
  return mounts;
}

bool is_path_prefix(const std::filesystem::path& prefix, const std::filesystem::path& path)
{
  return std::mismatch(prefix.begin(), prefix.end(), path.begin(), path.end()).first ==
         prefix.end();
}

std::optional<std::filesystem::path> resolve_cgroup_path(const cgroup_membership& membership,
                                                         const cgroup_mount& mount)
{
  if (membership.version != mount.version) { return std::nullopt; }

  const auto member_path = membership.path.lexically_normal();
  if (is_path_prefix(mount.root, member_path)) {
    const auto relative = member_path.lexically_relative(mount.root);
    if (relative.empty()) { return std::nullopt; }
    return relative == "." ? mount.mount_point : (mount.mount_point / relative).lexically_normal();
  }

  // In a cgroup namespace the membership path is relative to the namespace root, while mountinfo
  // can still expose the original cgroup as the mount root.
  return (mount.mount_point / member_path.relative_path()).lexically_normal();
}

bool is_v1_unlimited(size_t limit)
{
  // The v1 controller represents unlimited with a page-aligned value close to LONG_MAX.
  return limit >= static_cast<size_t>(std::numeric_limits<int64_t>::max() / 2);
}

size_t subtract_saturating(size_t value, size_t amount)
{
  return amount < value ? value - amount : 0;
}

size_t get_reclaimable_file_memory(const std::filesystem::path& path,
                                   detail::cgroup_version version)
{
  std::ifstream input(path / "memory.stat");
  std::optional<size_t> file;
  size_t shmem          = 0;
  size_t file_dirty     = 0;
  size_t file_writeback = 0;
  size_t unevictable    = 0;
  std::optional<size_t> inactive_file;
  std::optional<size_t> total_inactive_file;
  for (std::string key, value; input >> key >> value;) {
    const auto parsed_value = parse_size(value);
    if (!parsed_value.has_value()) { continue; }
    if (key == "file") {
      file = *parsed_value;
    } else if (key == "shmem") {
      shmem = *parsed_value;
    } else if (key == "file_dirty") {
      file_dirty = *parsed_value;
    } else if (key == "file_writeback") {
      file_writeback = *parsed_value;
    } else if (key == "unevictable") {
      unevictable = *parsed_value;
    } else if (key == "inactive_file") {
      inactive_file = *parsed_value;
    } else if (key == "total_inactive_file") {
      total_inactive_file = *parsed_value;
    }
  }

  // v1's total_ counter includes descendants and therefore matches hierarchical usage accounting.
  if (version == detail::cgroup_version::v1 && total_inactive_file.has_value()) {
    return *total_inactive_file;
  }

  if (version == detail::cgroup_version::v2 && file.has_value()) {
    size_t clean_file = *file;
    clean_file        = subtract_saturating(clean_file, shmem);
    clean_file        = subtract_saturating(clean_file, file_dirty);
    clean_file        = subtract_saturating(clean_file, file_writeback);
    clean_file        = subtract_saturating(clean_file, unevictable);
    return clean_file;
  }

  // Older or restricted cgroup interfaces may not expose the full v2 breakdown.
  return inactive_file.value_or(0);
}

std::optional<detail::cgroup_memory_info> inspect_cgroup_hierarchy(
  detail::cgroup_version version,
  std::filesystem::path current_path,
  const std::filesystem::path& mount_point)
{
  std::optional<detail::cgroup_memory_info> result;
  if (!is_path_prefix(mount_point, current_path)) { return result; }

  while (true) {
    const auto limit_file =
      current_path /
      (version == detail::cgroup_version::v2 ? "memory.max" : "memory.limit_in_bytes");
    const auto current_file =
      current_path /
      (version == detail::cgroup_version::v2 ? "memory.current" : "memory.usage_in_bytes");
    const auto limit_token   = read_first_token(limit_file);
    const auto current_token = read_first_token(current_file);

    if (limit_token.has_value() && *limit_token != "max" && current_token.has_value()) {
      const auto limit   = parse_size(*limit_token);
      const auto current = parse_size(*current_token);
      if (limit.has_value() && current.has_value() &&
          !(version == detail::cgroup_version::v1 && is_v1_unlimited(*limit))) {
        const size_t reclaimable_file =
          std::min(*current, get_reclaimable_file_memory(current_path, version));
        const size_t working_set = *current - reclaimable_file;
        const size_t available   = working_set < *limit ? *limit - working_set : 0;
        if (!result.has_value() || available < result->available) {
          result = detail::cgroup_memory_info{*limit,
                                              *current,
                                              reclaimable_file,
                                              working_set,
                                              available,
                                              version,
                                              current_path.string()};
        }
      }
    }

    if (current_path == mount_point) { break; }
    const auto parent = current_path.parent_path();
    if (parent == current_path || !is_path_prefix(mount_point, parent)) { break; }
    current_path = parent;
  }
  return result;
}

size_t get_system_available_memory()
{
  std::ifstream meminfo("/proc/meminfo");
  for (std::string line; std::getline(meminfo, line);) {
    constexpr std::string_view key = "MemAvailable:";
    if (line.rfind(key, 0) != 0) { continue; }

    std::istringstream value_stream{line.substr(key.size())};
    size_t kilobytes = 0;
    std::string unit;
    if (value_stream >> kilobytes >> unit && unit == "kB" &&
        kilobytes <= std::numeric_limits<size_t>::max() / 1024) {
      return kilobytes * 1024;
    }
  }
  RAFT_FAIL("Failed to get available memory from /proc/meminfo");
}

}  // namespace

namespace detail {

std::optional<cgroup_memory_info> get_cgroup_memory_info(
  const std::filesystem::path& proc_self_cgroup, const std::filesystem::path& proc_self_mountinfo)
{
  const auto memberships = parse_cgroup_memberships(proc_self_cgroup);
  const auto mounts      = parse_cgroup_mounts(proc_self_mountinfo);
  std::optional<cgroup_memory_info> result;

  for (const auto& membership : memberships) {
    for (const auto& mount : mounts) {
      const auto resolved_path = resolve_cgroup_path(membership, mount);
      if (!resolved_path.has_value()) { continue; }
      const auto candidate =
        inspect_cgroup_hierarchy(membership.version, *resolved_path, mount.mount_point);
      if (candidate.has_value() &&
          (!result.has_value() || candidate->available < result->available)) {
        result = candidate;
      }
    }
  }
  return result;
}

}  // namespace detail

host_memory_info get_host_memory_info()
{
  const size_t system_available = get_system_available_memory();
  host_memory_info result{
    system_available, system_available, std::nullopt, std::nullopt, std::nullopt, std::nullopt};
  if (const auto cgroup = detail::get_cgroup_memory_info(); cgroup.has_value()) {
    result.cgroup_limit            = cgroup->limit;
    result.cgroup_current          = cgroup->current;
    result.cgroup_reclaimable_file = cgroup->reclaimable_file;
    result.cgroup_working_set      = cgroup->working_set;
    result.available               = std::min(system_available, cgroup->available);
  }
  return result;
}

size_t get_free_host_memory()
{
  const auto memory = get_host_memory_info();
  RAFT_EXPECTS(memory.available > 0,
               "No host memory is available within the current system or cgroup limit");
  return memory.available;
}

}  // namespace cuvs::util

#include <omp.h>

#include <raft/core/logger.hpp>

#include "omp_wrapper.hpp"

namespace cuvs::core::omp {

constexpr bool is_omp_enabled()
{
#if defined(_OPENMP)
  return true;
#else
  return false;
#endif
}

int get_max_threads()
{
  if constexpr (is_omp_enabled()) { return omp_get_max_threads(); }
  return 1;
}

int get_num_procs()
{
  if constexpr (is_omp_enabled()) { return omp_get_num_procs(); }
  return 1;
}

int get_num_threads()
{
  if constexpr (is_omp_enabled()) { return omp_get_num_threads(); }
  return 1;
}

int get_thread_num()
{
  if constexpr (is_omp_enabled()) { return omp_get_thread_num(); }
  return 0;
}

int get_nested()
{
  if constexpr (is_omp_enabled()) { return omp_get_nested(); }
  return 0;
}

void set_nested(int v)
{
  (void)v;
  if constexpr (is_omp_enabled()) { omp_set_nested(v); }
}

void set_num_threads(int v)
{
  (void)v;
  if constexpr (is_omp_enabled()) { omp_set_num_threads(v); }
}

void check_threads(const int requirements)
{
  const int max_threads = get_max_threads();
  if (max_threads < requirements) {
    RAFT_LOG_WARN(
      "Insufficient OpenMP threads: only %d available but %d required for optimal parallel "
      "execution across GPUs. Please increase OMP_NUM_THREADS to at least %d to avoid potential "
      "performance degradation or synchronization issues.",
      max_threads,
      requirements,
      requirements);
  }
}

}  // namespace cuvs::core::omp

#include "../selection/select_k_detail.hpp"
#include <cuvs/selection/select_k.hpp>

namespace cuvs::selection {

void select_k(raft::resources const& handle,
              raft::device_matrix_view<const float, int64_t, raft::row_major> in_val,
              std::optional<raft::device_matrix_view<const int, int64_t, raft::row_major>> in_idx,
              raft::device_matrix_view<float, int64_t, raft::row_major> out_val,
              raft::device_matrix_view<int, int64_t, raft::row_major> out_idx,
              bool select_min,
              bool sorted,
              SelectAlgo algo,
              std::optional<raft::device_vector_view<const int, int64_t>> len_i)
{
  RAFT_EXPECTS(in_val.extent(1) <= static_cast<int64_t>(std::numeric_limits<int>::max()),
               "The `len` (%zd) does not fit the indexing type",
               in_val.extent(1));

  auto u32_out_idx = raft::make_device_matrix_view<uint32_t, int64_t, raft::row_major>(
    reinterpret_cast<uint32_t*>(out_idx.data_handle()), out_idx.extent(0), out_idx.extent(1));

  std::optional<raft::device_vector_view<const uint32_t, int64_t>> u32_len_i;
  if (len_i.has_value()) {
    u32_len_i = raft::make_device_vector_view<const uint32_t, int64_t>(
      reinterpret_cast<const uint32_t*>(len_i->data_handle()), len_i->extent(0));
  }

  // Non-stable algos treat payloads as opaque 32-bit values; stable tie-breaking compares
  // payloads, so XOR bit 31 to preserve signed int ordering in uint32_t.
  if (algo == SelectAlgo::kWarpDistributedShmStable && in_idx.has_value()) {
    RAFT_EXPECTS(in_val.extent(0) == in_idx->extent(0), "batch sizes must be equal");
    RAFT_EXPECTS(in_val.extent(1) == in_idx->extent(1),
                 "value and index input lengths must be equal");
    RAFT_EXPECTS(in_val.extent(0) == out_idx.extent(0), "batch sizes must be equal");
    RAFT_EXPECTS(out_val.extent(1) == out_idx.extent(1),
                 "value and index output lengths must be equal");

    auto stream = raft::resource::get_cuda_stream(handle);
    auto mr     = raft::resource::get_workspace_resource_ref(handle);
    rmm::device_uvector<uint32_t> tmp_in_idx(in_idx->size(), stream, mr);
    if (!raft::resource::get_dry_run_flag(handle)) {
      detail::xor_sign_bit_u32<float, uint32_t>(
        handle,
        reinterpret_cast<const uint32_t*>(in_idx->data_handle()),
        tmp_in_idx.data(),
        in_idx->size());
    }
    auto u32_in_idx = raft::make_device_matrix_view<const uint32_t, int64_t, raft::row_major>(
      tmp_in_idx.data(), in_idx->extent(0), in_idx->extent(1));
    select_k(handle, in_val, u32_in_idx, out_val, u32_out_idx, select_min, sorted, algo, u32_len_i);
    if (!raft::resource::get_dry_run_flag(handle)) {
      detail::xor_sign_bit_u32<float, uint32_t>(
        handle, u32_out_idx.data_handle(), u32_out_idx.data_handle(), u32_out_idx.size());
    }
    return;
  }

  std::optional<raft::device_matrix_view<const uint32_t, int64_t, raft::row_major>> u32_in_idx;
  if (in_idx.has_value()) {
    u32_in_idx = raft::make_device_matrix_view<const uint32_t, int64_t, raft::row_major>(
      reinterpret_cast<const uint32_t*>(in_idx->data_handle()),
      in_idx->extent(0),
      in_idx->extent(1));
  }
  select_k(handle, in_val, u32_in_idx, out_val, u32_out_idx, select_min, sorted, algo, u32_len_i);
}

}  // namespace cuvs::selection

#include "../detail/jit_lto/TileAlgorithmPlanner.cpp"
