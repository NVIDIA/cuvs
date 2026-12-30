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

#include "../preprocessing/quantize/detail/binary_kernels.hpp"
#include "../preprocessing/quantize/detail/pq_kernels.hpp"
#include "../preprocessing/quantize/detail/scalar.cuh"
#include "detail/shared_primitives.hpp"
#include "nvtx.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/preprocessing/quantize/binary.hpp>
#include <cuvs/preprocessing/quantize/pq.hpp>
#include <cuvs/preprocessing/quantize/scalar.hpp>
#include <limits>
#include <optional>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/memory_type.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <rmm/device_uvector.hpp>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace cuvs::spatial::knn::detail::utils {
template <typename T>
struct mapping {};
}  // namespace cuvs::spatial::knn::detail::utils

namespace cuvs::cluster::kmeans_balanced::helpers {
template <typename DataT,
          typename MathT,
          typename IndexT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
void build_clusters(const raft::resources& handle,
                    const cuvs::cluster::kmeans::balanced_params& params,
                    raft::device_matrix_view<const DataT, IndexT> X,
                    raft::device_matrix_view<MathT, IndexT> centroids,
                    raft::device_vector_view<LabelT, IndexT> labels,
                    raft::device_vector_view<CounterT, IndexT> cluster_sizes,
                    MappingOpT mapping_op                                       = MappingOpT{},
                    std::optional<raft::device_vector_view<const MathT>> X_norm = std::nullopt);

extern template void build_clusters<float,
                                    float,
                                    int64_t,
                                    uint32_t,
                                    uint32_t,
                                    cuvs::spatial::knn::detail::utils::mapping<float>>(
  const raft::resources&,
  const cuvs::cluster::kmeans::balanced_params&,
  raft::device_matrix_view<const float, int64_t>,
  raft::device_matrix_view<float, int64_t>,
  raft::device_vector_view<uint32_t, int64_t>,
  raft::device_vector_view<uint32_t, int64_t>,
  cuvs::spatial::knn::detail::utils::mapping<float>,
  std::optional<raft::device_vector_view<const float>>);
}  // namespace cuvs::cluster::kmeans_balanced::helpers

namespace cuvs::preprocessing::quantize::pq {
namespace detail {
namespace {

inline bool is_balanced_kmeans(const params& p)
{
  return std::holds_alternative<cuvs::cluster::kmeans::balanced_params>(p.kmeans_params);
}

inline uint32_t get_kmeans_n_iters(const params& p)
{
  return std::visit(
    [](const auto& kp) -> uint32_t {
      using KP = std::decay_t<decltype(kp)>;
      if constexpr (std::is_same_v<KP, cuvs::cluster::kmeans::balanced_params>) {
        return kp.n_iters;
      } else {
        return static_cast<uint32_t>(kp.max_iter);
      }
    },
    p.kmeans_params);
}

inline cuvs::distance::DistanceType get_kmeans_metric(const params& p)
{
  return std::visit([](const auto& kp) -> cuvs::distance::DistanceType { return kp.metric; },
                    p.kmeans_params);
}

inline void fill_missing_params_heuristics(params& p, size_t n_rows, size_t dim)
{
  if (p.pq_dim == 0) { p.pq_dim = raft::div_rounding_up_safe(dim, size_t{4}); }
  if (p.vq_n_centers == 0) { p.vq_n_centers = raft::round_up_safe<uint32_t>(std::sqrt(n_rows), 8); }
}

inline auto fill_missing_vpq_params(const cuvs::neighbors::vpq_params& in,
                                    int64_t n_rows,
                                    int64_t dim) -> cuvs::neighbors::vpq_params
{
  auto r = in;
  if (r.pq_dim == 0) { r.pq_dim = raft::div_rounding_up_safe(static_cast<size_t>(dim), size_t{4}); }
  if (r.pq_bits == 0) { r.pq_bits = 8; }
  if (r.vq_n_centers == 0) {
    r.vq_n_centers = raft::round_up_safe<uint32_t>(std::sqrt(static_cast<double>(n_rows)), 8);
  }
  if (r.vq_kmeans_trainset_fraction == 0) {
    const double vq_sz            = 100.0 * r.vq_n_centers;
    r.vq_kmeans_trainset_fraction = std::min(1.0, vq_sz / static_cast<double>(n_rows));
  }
  if (r.pq_kmeans_trainset_fraction == 0) {
    const double pq_sz            = 1000.0 * (1u << r.pq_bits);
    r.pq_kmeans_trainset_fraction = std::min(1.0, pq_sz / static_cast<double>(n_rows));
  }
  r.max_train_points_per_pq_code = in.max_train_points_per_pq_code;
  return r;
}

inline auto to_vpq_params(const params& p) -> cuvs::neighbors::vpq_params
{
  auto kt = is_balanced_kmeans(p) ? cuvs::cluster::kmeans::kmeans_type::KMeansBalanced
                                  : cuvs::cluster::kmeans::kmeans_type::KMeans;
  return cuvs::neighbors::vpq_params{
    .pq_bits                         = p.pq_bits,
    .pq_dim                          = p.pq_dim,
    .vq_n_centers                    = p.vq_n_centers,
    .kmeans_n_iters                  = get_kmeans_n_iters(p),
    .vq_kmeans_trainset_fraction     = 1.0,
    .pq_kmeans_trainset_fraction     = 1.0,
    .pq_kmeans_type                  = kt,
    .max_train_points_per_pq_code    = p.max_train_points_per_pq_code,
    .max_train_points_per_vq_cluster = p.max_train_points_per_vq_cluster};
}

inline auto make_pq_params_from_vpq(const cuvs::neighbors::vpq_params& in_params, uint64_t n_rows)
  -> params
{
  const uint32_t pq_n_centers              = 1u << in_params.pq_bits;
  uint32_t max_train_points_per_vq_cluster = in_params.max_train_points_per_vq_cluster;
  if (in_params.vq_n_centers > 0) {
    max_train_points_per_vq_cluster =
      std::min<uint32_t>(max_train_points_per_vq_cluster,
                         n_rows * in_params.vq_kmeans_trainset_fraction / in_params.vq_n_centers);
  }
  return params{in_params.pq_bits,
                in_params.pq_dim,
                true,
                true,
                in_params.vq_n_centers,
                in_params.kmeans_n_iters,
                in_params.pq_kmeans_type,
                std::min<uint32_t>(in_params.max_train_points_per_pq_code,
                                   n_rows * in_params.pq_kmeans_trainset_fraction / pq_n_centers),
                max_train_points_per_vq_cluster};
}

inline bool is_host_only(const void* ptr)
{
  return raft::get_pointer_memory_info(ptr).device_pointer == nullptr;
}

template <typename DataT>
void copy_strided_rows_to_device(DataT* dst,
                                 int64_t dst_stride,
                                 const DataT* src,
                                 int64_t src_stride,
                                 int64_t width_elems,
                                 int64_t height_rows,
                                 cudaStream_t stream)
{
  if (height_rows <= 0 || width_elems <= 0) { return; }
  RAFT_CUDA_TRY(cudaMemcpy2DAsync(dst,
                                  static_cast<size_t>(dst_stride) * sizeof(DataT),
                                  src,
                                  static_cast<size_t>(src_stride) * sizeof(DataT),
                                  static_cast<size_t>(width_elems) * sizeof(DataT),
                                  static_cast<size_t>(height_rows),
                                  cudaMemcpyDefault,
                                  stream));
}

template <typename DataT>
auto subsample_rows(raft::resources const& res,
                    const DataT* dataset_ptr,
                    int64_t n_rows,
                    int64_t dim,
                    int64_t n_samples) -> raft::device_matrix<DataT, int64_t>
{
  RAFT_EXPECTS(n_samples <= n_rows,
               "The number of samples must be smaller than the number of input rows in the current "
               "implementation.");
  const int64_t ratio = n_rows / n_samples;
  auto result         = raft::make_device_matrix<DataT, int64_t>(res, n_samples, dim);
  copy_strided_rows_to_device(result.data_handle(),
                              dim,
                              dataset_ptr,
                              dim * ratio,
                              dim,
                              n_samples,
                              raft::resource::get_cuda_stream(res).get());
  return result;
}

void train_pq_centers_float(
  const raft::resources& res,
  const kmeans_params_variant& kmeans_params,
  raft::device_matrix_view<const float, int64_t, raft::row_major> pq_trainset_view,
  raft::device_matrix_view<float, uint32_t, raft::row_major> pq_centers_view,
  raft::device_vector_view<uint32_t, int64_t> sub_labels_view,
  raft::device_vector_view<uint32_t, int64_t> pq_cluster_sizes_view)
{
  std::visit(
    [&](auto const& base_kmeans_params) {
      using KP = std::decay_t<decltype(base_kmeans_params)>;
      if constexpr (std::is_same_v<KP, cuvs::cluster::kmeans::balanced_params>) {
        auto bal_params   = base_kmeans_params;
        bal_params.metric = cuvs::distance::DistanceType::L2Expanded;
        auto centers_i64  = raft::make_device_matrix_view<float, int64_t, raft::row_major>(
          pq_centers_view.data_handle(),
          static_cast<int64_t>(pq_centers_view.extent(0)),
          static_cast<int64_t>(pq_centers_view.extent(1)));
        cuvs::cluster::kmeans_balanced::helpers::build_clusters<
          float,
          float,
          int64_t,
          uint32_t,
          uint32_t,
          cuvs::spatial::knn::detail::utils::mapping<float>>(
          res,
          bal_params,
          pq_trainset_view,
          centers_i64,
          sub_labels_view,
          pq_cluster_sizes_view,
          cuvs::spatial::knn::detail::utils::mapping<float>{});
      } else {
        auto classic_params       = base_kmeans_params;
        classic_params.n_clusters = pq_centers_view.extent(0);
        classic_params.metric     = cuvs::distance::DistanceType::L2Expanded;
        std::optional<raft::device_vector_view<const float, int64_t>> sample_weight = std::nullopt;
        float inertia                                                               = 0.0f;
        int64_t n_iter                                                              = 0;
        auto centers_i64 = raft::make_device_matrix_view<float, int64_t, raft::row_major>(
          pq_centers_view.data_handle(),
          static_cast<int64_t>(pq_centers_view.extent(0)),
          static_cast<int64_t>(pq_centers_view.extent(1)));
        cuvs::cluster::kmeans::fit(res,
                                   classic_params,
                                   pq_trainset_view,
                                   sample_weight,
                                   centers_i64,
                                   raft::make_host_scalar_view<float>(&inertia),
                                   raft::make_host_scalar_view<int64_t>(&n_iter));
      }
    },
    kmeans_params);
}

template <typename DataT>
void predict_vq_labels(const raft::resources& res,
                       const DataT* dataset_dev,
                       int64_t n_rows,
                       int64_t dim,
                       raft::device_matrix_view<const float, uint32_t, raft::row_major> vq_centers,
                       raft::device_vector_view<uint32_t, int64_t> vq_labels)
{
  cuvs::cluster::kmeans::balanced_params kp;
  kp.metric = cuvs::distance::DistanceType::L2Expanded;
  auto vq_centers_view =
    raft::make_device_matrix_view<const float, int64_t>(vq_centers.data_handle(),
                                                        static_cast<int64_t>(vq_centers.extent(0)),
                                                        static_cast<int64_t>(vq_centers.extent(1)));
  auto vq_dataset_view =
    raft::make_device_matrix_view<const DataT, int64_t>(dataset_dev, n_rows, dim);
  cuvs::cluster::kmeans::predict(res, kp, vq_dataset_view, vq_centers_view, vq_labels);
}

template <typename DataT>
auto train_vq_float(const raft::resources& res,
                    const cuvs::neighbors::vpq_params& vp,
                    const DataT* dataset_ptr,
                    int64_t n_rows,
                    int64_t dim) -> raft::device_matrix<float, uint32_t, raft::row_major>
{
  const int64_t vq_n_centers = vp.vq_n_centers;
  const int64_t n_rows_train =
    std::min<int64_t>(static_cast<int64_t>(n_rows * vp.vq_kmeans_trainset_fraction),
                      static_cast<int64_t>(vp.max_train_points_per_vq_cluster) * vq_n_centers);

  auto vq_trainset = subsample_rows<DataT>(res, dataset_ptr, n_rows, dim, n_rows_train);
  auto vq_centers =
    raft::make_device_matrix<float, uint32_t, raft::row_major>(res, vq_n_centers, dim);

  if (vq_n_centers == 1) {
    RAFT_CUDA_TRY(launch_col_mean_to_float<DataT>(vq_trainset.data_handle(),
                                                  n_rows_train,
                                                  dim,
                                                  vq_centers.data_handle(),
                                                  raft::resource::get_cuda_stream(res).get()));
  } else {
    auto vq_trainset_view = raft::make_device_matrix_view<const DataT, int64_t>(
      vq_trainset.data_handle(), n_rows_train, dim);
    auto vq_centers_view =
      raft::make_device_matrix_view<float, int64_t>(vq_centers.data_handle(), vq_n_centers, dim);
    cuvs::cluster::kmeans::balanced_params kp;
    kp.n_iters = vp.kmeans_n_iters;
    kp.metric  = cuvs::distance::DistanceType::L2Expanded;
    cuvs::cluster::kmeans::fit(res, kp, vq_trainset_view, vq_centers_view);
  }
  return vq_centers;
}

// Shared DataT-independent PQ codebook training on an already-subsampled float device matrix.
auto train_pq_from_float_trainset(
  const raft::resources& res,
  const params& p,
  raft::device_matrix<float, int64_t, raft::row_major>& pq_trainset,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> vq_centers)
  -> raft::device_matrix<float, uint32_t, raft::row_major>
{
  const int64_t n_rows_train = pq_trainset.extent(0);
  const int64_t dim          = pq_trainset.extent(1);
  const int64_t pq_dim       = p.pq_dim;
  const int64_t pq_n_centers = int64_t{1} << p.pq_bits;
  const int64_t pq_len       = raft::div_rounding_up_safe(dim, pq_dim);

  if (!vq_centers.empty()) {
    auto vq_labels = raft::make_device_vector<uint32_t, int64_t>(res, n_rows_train);
    predict_vq_labels<float>(
      res, pq_trainset.data_handle(), n_rows_train, dim, vq_centers, vq_labels.view());
    RAFT_CUDA_TRY(launch_subtract_vq_centers(pq_trainset.data_handle(),
                                             vq_labels.data_handle(),
                                             vq_centers.data_handle(),
                                             n_rows_train,
                                             dim,
                                             raft::resource::get_cuda_stream(res).get()));
  }

  auto pq_centers =
    raft::make_device_matrix<float, uint32_t, raft::row_major>(res, pq_n_centers, pq_len);
  auto pq_trainset_view = raft::make_device_matrix_view<const float, int64_t>(
    pq_trainset.data_handle(), n_rows_train * pq_dim, pq_len);
  auto sub_labels = raft::make_device_vector<uint32_t, int64_t>(res, pq_trainset_view.extent(0));
  auto pq_cluster_sizes = raft::make_device_vector<uint32_t, int64_t>(res, pq_centers.extent(0));
  train_pq_centers_float(res,
                         p.kmeans_params,
                         pq_trainset_view,
                         pq_centers.view(),
                         sub_labels.view(),
                         pq_cluster_sizes.view());
  return pq_centers;
}

template <typename DataT>
auto train_pq_float(const raft::resources& res,
                    const params& p,
                    const DataT* dataset_ptr,
                    int64_t n_rows,
                    int64_t dim,
                    raft::device_matrix_view<const float, uint32_t, raft::row_major> vq_centers)
  -> raft::device_matrix<float, uint32_t, raft::row_major>
{
  const int64_t pq_n_centers = int64_t{1} << p.pq_bits;
  const int64_t n_rows_train =
    std::min<int64_t>(n_rows, static_cast<int64_t>(p.max_train_points_per_pq_code) * pq_n_centers);
  RAFT_EXPECTS(
    n_rows_train >= pq_n_centers,
    "The number of training samples must be greater than or equal to the number of PQ centers");

  auto sub = subsample_rows<DataT>(res, dataset_ptr, n_rows, dim, n_rows_train);
  if constexpr (std::is_same_v<DataT, float>) {
    return train_pq_from_float_trainset(res, p, sub, vq_centers);
  } else {
    auto pq_trainset =
      raft::make_device_matrix<float, int64_t, raft::row_major>(res, n_rows_train, dim);
    RAFT_CUDA_TRY(launch_map_to_float<DataT>(sub.data_handle(),
                                             n_rows_train * dim,
                                             pq_trainset.data_handle(),
                                             raft::resource::get_cuda_stream(res).get()));
    return train_pq_from_float_trainset(res, p, pq_trainset, vq_centers);
  }
}

auto train_pq_subspaces_float(
  const raft::resources& res,
  const params& p,
  const float* dataset_ptr,
  int64_t n_rows,
  int64_t dim,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> vq_centers)
  -> raft::device_matrix<float, uint32_t, raft::row_major>
{
  const int64_t pq_dim       = p.pq_dim;
  const int64_t pq_n_centers = int64_t{1} << p.pq_bits;
  const int64_t pq_len       = raft::div_rounding_up_safe(dim, pq_dim);
  RAFT_EXPECTS((dim % pq_dim) == 0, "Dimension must be divisible by pq_dim");
  const int64_t n_rows_train =
    std::min<int64_t>(n_rows, static_cast<int64_t>(p.max_train_points_per_pq_code) * pq_n_centers);
  RAFT_EXPECTS(
    n_rows_train >= pq_n_centers,
    "The number of training samples must be equal to or greater than the number of PQ centers");

  auto stream      = raft::resource::get_cuda_stream(res).get();
  auto pq_trainset = raft::make_device_matrix<float, int64_t, raft::row_major>(res, 0, 0);
  if (!vq_centers.empty()) {
    pq_trainset    = subsample_rows<float>(res, dataset_ptr, n_rows, dim, n_rows_train);
    auto vq_labels = raft::make_device_vector<uint32_t, int64_t>(res, n_rows_train);
    predict_vq_labels<float>(
      res, pq_trainset.data_handle(), n_rows_train, dim, vq_centers, vq_labels.view());
    RAFT_CUDA_TRY(launch_subtract_vq_centers(pq_trainset.data_handle(),
                                             vq_labels.data_handle(),
                                             vq_centers.data_handle(),
                                             n_rows_train,
                                             dim,
                                             stream));
  }

  auto sub_dataset = raft::make_device_matrix<float, int64_t>(res, n_rows_train, pq_len);
  auto pq_centers =
    raft::make_device_matrix<float, uint32_t, raft::row_major>(res, pq_dim * pq_n_centers, pq_len);
  const float* trainset_ptr = !vq_centers.empty() ? pq_trainset.data_handle() : dataset_ptr;
  auto sub_labels           = raft::make_device_vector<uint32_t, int64_t>(res, 0);
  auto pq_cluster_sizes     = raft::make_device_vector<uint32_t, int64_t>(res, 0);
  auto device_memory        = raft::resource::get_workspace_resource_ref(res);
  if (is_balanced_kmeans(p)) {
    sub_labels = raft::make_device_mdarray<uint32_t>(
      res, device_memory, raft::make_extents<int64_t>(n_rows_train));
    pq_cluster_sizes = raft::make_device_mdarray<uint32_t>(
      res, device_memory, raft::make_extents<int64_t>(pq_n_centers));
  }

  for (int64_t m = 0; m < pq_dim; ++m) {
    copy_strided_rows_to_device(sub_dataset.data_handle(),
                                pq_len,
                                trainset_ptr + m * pq_len,
                                dim,
                                pq_len,
                                n_rows_train,
                                stream);
    auto pq_centers_subspace_view = raft::make_device_matrix_view<float, uint32_t, raft::row_major>(
      pq_centers.data_handle() + m * pq_n_centers * pq_len, pq_n_centers, pq_len);
    train_pq_centers_float(res,
                           p.kmeans_params,
                           raft::make_const_mdspan(sub_dataset.view()),
                           pq_centers_subspace_view,
                           sub_labels.view(),
                           pq_cluster_sizes.view());
  }
  return pq_centers;
}

template <typename DataT>
void process_and_fill_codes_host(
  const raft::resources& res,
  const cuvs::neighbors::vpq_params& vp,
  const DataT* dataset_ptr,
  int64_t n_rows,
  int64_t dim,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> pq_centers,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> vq_centers,
  raft::device_vector_view<uint32_t, int64_t> vq_labels,
  raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes,
  bool inline_vq_labels)
{
  const int64_t pq_dim   = vp.pq_dim;
  const uint32_t pq_bits = vp.pq_bits;
  RAFT_EXPECTS(pq_bits >= 4 && pq_bits <= 16,
               "Invalid pq_bits (%u), the value must be within [4, 16]",
               pq_bits);

  int64_t codes_rowlen = 0;
  if (!vq_centers.empty() && inline_vq_labels) {
    codes_rowlen = static_cast<int64_t>(sizeof(uint32_t)) *
                   (1 + raft::div_rounding_up_safe<int64_t>(
                          pq_dim * pq_bits, static_cast<int64_t>(8 * sizeof(uint32_t))));
  } else {
    codes_rowlen = raft::div_rounding_up_safe<int64_t>(pq_dim * pq_bits, 8);
  }
  RAFT_EXPECTS(codes.extent(0) == n_rows,
               "Codes matrix must have the same number of rows as the input dataset");
  RAFT_EXPECTS(codes.extent(1) == codes_rowlen,
               "Codes matrix must have the same number of columns as the input dataset");

  auto stream                          = raft::resource::get_cuda_stream(res);
  constexpr int64_t kMaxBatchSize      = 65536;
  constexpr int64_t kMaxSharedMemBytes = 16384;
  const uint32_t pq_book_size          = pq_centers.extent(0);
  const uint32_t pq_len                = pq_centers.extent(1);
  const uint32_t rows_in_smem          = static_cast<uint32_t>(std::min<int64_t>(
    pq_book_size, kMaxSharedMemBytes / (static_cast<int64_t>(sizeof(float)) * pq_len)));
  const float* vq_centers_ptr          = vq_centers.empty() ? nullptr : vq_centers.data_handle();
  const bool need_copy                 = is_host_only(dataset_ptr);
  const bool need_batch                = n_rows > kMaxBatchSize;

  auto launch_batch = [&](const DataT* batch_data,
                          int64_t batch_rows,
                          uint32_t* batch_labels_ptr,
                          uint8_t* batch_codes_ptr) {
    if (batch_labels_ptr != nullptr && !vq_centers.empty()) {
      predict_vq_labels<DataT>(
        res,
        batch_data,
        batch_rows,
        dim,
        vq_centers,
        raft::make_device_vector_view<uint32_t, int64_t>(batch_labels_ptr, batch_rows));
    }
    RAFT_CUDA_TRY(launch_process_and_fill_codes<DataT>(batch_codes_ptr,
                                                       batch_rows,
                                                       codes_rowlen,
                                                       batch_data,
                                                       dim,
                                                       pq_centers.data_handle(),
                                                       pq_book_size,
                                                       pq_len,
                                                       vq_centers_ptr,
                                                       batch_labels_ptr,
                                                       rows_in_smem,
                                                       pq_bits,
                                                       inline_vq_labels,
                                                       stream.get()));
  };

  if (!need_copy && !need_batch) {
    rmm::device_uvector<uint32_t> tmp_labels(inline_vq_labels ? static_cast<size_t>(n_rows) : 0,
                                             stream);
    uint32_t* labels_ptr = nullptr;
    if (inline_vq_labels) {
      labels_ptr = tmp_labels.data();
    } else if (!vq_labels.empty() && !vq_centers.empty()) {
      labels_ptr = vq_labels.data_handle();
    }
    launch_batch(dataset_ptr, n_rows, labels_ptr, codes.data_handle());
    return;
  }

  const int64_t max_batch = std::min<int64_t>(n_rows, kMaxBatchSize);
  rmm::device_uvector<DataT> d_batch(need_copy ? static_cast<size_t>(max_batch * dim) : 0, stream);
  rmm::device_uvector<uint32_t> tmp_labels(inline_vq_labels ? static_cast<size_t>(max_batch) : 0,
                                           stream);

  for (int64_t offset = 0; offset < n_rows; offset += max_batch) {
    const int64_t batch_rows = std::min<int64_t>(max_batch, n_rows - offset);
    const DataT* batch_data  = dataset_ptr + offset * dim;
    if (need_copy) {
      RAFT_CUDA_TRY(cudaMemcpyAsync(d_batch.data(),
                                    batch_data,
                                    static_cast<size_t>(batch_rows * dim) * sizeof(DataT),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      batch_data = d_batch.data();
    }
    uint32_t* labels_ptr = nullptr;
    if (inline_vq_labels) {
      labels_ptr = tmp_labels.data();
    } else if (!vq_labels.empty() && !vq_centers.empty()) {
      labels_ptr = vq_labels.data_handle() + offset;
    }
    launch_batch(batch_data, batch_rows, labels_ptr, codes.data_handle() + offset * codes_rowlen);
  }
}

void process_and_fill_codes_subspaces_host(
  const raft::resources& res,
  const cuvs::neighbors::vpq_params& vp,
  const float* dataset_ptr,
  int64_t n_rows,
  int64_t dim,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> pq_centers,
  raft::device_matrix_view<const float, uint32_t, raft::row_major> vq_centers,
  raft::device_vector_view<uint32_t, int64_t> vq_labels,
  raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes)
{
  const int64_t pq_dim   = vp.pq_dim;
  const uint32_t pq_bits = vp.pq_bits;
  RAFT_EXPECTS(pq_bits >= 4 && pq_bits <= 16,
               "Invalid pq_bits (%u), the value must be within [4, 16]",
               pq_bits);
  const int64_t codes_rowlen = raft::div_rounding_up_safe<int64_t>(pq_dim * pq_bits, 8);
  RAFT_EXPECTS(codes.extent(0) == n_rows,
               "Codes matrix must have the same number of rows as the input dataset");
  RAFT_EXPECTS(codes.extent(1) == codes_rowlen,
               "Codes matrix must have the same number of columns as the input dataset");

  auto stream                           = raft::resource::get_cuda_stream(res);
  constexpr uint32_t kBlockSize         = 512u;
  constexpr int64_t kMaxBatchSize       = 131072;
  constexpr uint32_t kMaxSharedMemBytes = 16384u;
  const uint32_t threads_per_vec        = (pq_bits == 4u) ? 16u : 32u;
  const uint32_t num_subwarps           = kBlockSize / threads_per_vec;
  const uint32_t pq_len                 = pq_centers.extent(1);
  uint32_t smem_bytes = (pq_len <= threads_per_vec) ? 0u : (num_subwarps * pq_len * sizeof(float));
  if (smem_bytes > kMaxSharedMemBytes) { smem_bytes = 0u; }

  const float* vq_centers_ptr = vq_centers.empty() ? nullptr : vq_centers.data_handle();
  const bool need_copy        = is_host_only(dataset_ptr);
  const bool need_batch       = n_rows > kMaxBatchSize;

  auto launch_batch = [&](const float* batch_data,
                          int64_t batch_rows,
                          uint32_t* batch_labels_ptr,
                          uint8_t* batch_codes_ptr) {
    if (batch_labels_ptr != nullptr && !vq_centers.empty()) {
      predict_vq_labels<float>(
        res,
        batch_data,
        batch_rows,
        dim,
        vq_centers,
        raft::make_device_vector_view<uint32_t, int64_t>(batch_labels_ptr, batch_rows));
    }
    RAFT_CUDA_TRY(launch_process_and_fill_codes_subspaces(batch_codes_ptr,
                                                          batch_rows,
                                                          codes_rowlen,
                                                          batch_data,
                                                          dim,
                                                          pq_centers.data_handle(),
                                                          pq_len,
                                                          vq_centers_ptr,
                                                          batch_labels_ptr,
                                                          pq_bits,
                                                          smem_bytes,
                                                          stream.get()));
  };

  if (!need_copy && !need_batch) {
    uint32_t* labels_ptr =
      (!vq_labels.empty() && !vq_centers.empty()) ? vq_labels.data_handle() : nullptr;
    launch_batch(dataset_ptr, n_rows, labels_ptr, codes.data_handle());
    return;
  }

  const int64_t max_batch = std::min<int64_t>(n_rows, kMaxBatchSize);
  auto ws_mr              = raft::resource::get_workspace_resource_ref(res);
  rmm::device_uvector<float> d_batch(
    need_copy ? static_cast<size_t>(max_batch * dim) : 0, stream, ws_mr);

  for (int64_t offset = 0; offset < n_rows; offset += max_batch) {
    const int64_t batch_rows = std::min<int64_t>(max_batch, n_rows - offset);
    const float* batch_data  = dataset_ptr + offset * dim;
    if (need_copy) {
      RAFT_CUDA_TRY(cudaMemcpyAsync(d_batch.data(),
                                    batch_data,
                                    static_cast<size_t>(batch_rows * dim) * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    stream.get()));
      batch_data = d_batch.data();
    }
    uint32_t* labels_ptr =
      (!vq_labels.empty() && !vq_centers.empty()) ? (vq_labels.data_handle() + offset) : nullptr;
    launch_batch(batch_data, batch_rows, labels_ptr, codes.data_handle() + offset * codes_rowlen);
  }
}

quantizer<float> build_float(
  raft::resources const& res, const params p, const float* dataset_ptr, int64_t n_rows, int64_t dim)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "preprocessing::quantize::pq::build(%zu, %u, %u, %u)",
    static_cast<size_t>(n_rows),
    static_cast<uint32_t>(dim),
    p.pq_bits,
    p.pq_dim);
  RAFT_EXPECTS(
    p.pq_bits >= 4 && p.pq_bits <= 16, "PQ bits must be within [4, 16], got %u", p.pq_bits);
  RAFT_EXPECTS(get_kmeans_metric(p) == cuvs::distance::DistanceType::L2Expanded,
               "KMeans metric must be L2Expanded");
  std::visit(
    [&](auto const& kp) {
      using KP = std::decay_t<decltype(kp)>;
      if constexpr (std::is_same_v<KP, cuvs::cluster::kmeans::params>) {
        RAFT_EXPECTS(kp.init != cuvs::cluster::kmeans::params::InitMethod::Array,
                     "Array initialization is not supported for PQ training");
      }
    },
    p.kmeans_params);

  auto filled = p;
  fill_missing_params_heuristics(filled, static_cast<size_t>(n_rows), static_cast<size_t>(dim));
  auto vp           = to_vpq_params(filled);
  auto vq_code_book = raft::make_device_matrix<float, uint32_t, raft::row_major>(res, 0, 0);
  if (filled.use_vq) { vq_code_book = train_vq_float<float>(res, vp, dataset_ptr, n_rows, dim); }
  auto empty_codes  = raft::make_device_matrix<uint8_t, int64_t, raft::row_major>(res, 0, 0);
  auto pq_code_book = raft::make_device_matrix<float, uint32_t, raft::row_major>(res, 0, 0);
  if (filled.use_subspaces) {
    pq_code_book = train_pq_subspaces_float(
      res, filled, dataset_ptr, n_rows, dim, raft::make_const_mdspan(vq_code_book.view()));
  } else {
    pq_code_book = train_pq_float<float>(
      res, filled, dataset_ptr, n_rows, dim, raft::make_const_mdspan(vq_code_book.view()));
  }
  return {filled,
          cuvs::neighbors::device_vpq_dataset<float, int64_t>{
            std::move(empty_codes), {std::move(vq_code_book), std::move(pq_code_book)}}};
}

void transform_float(raft::resources const& res,
                     const quantizer<float>& quant,
                     const float* dataset_ptr,
                     int64_t n_rows,
                     int64_t dim,
                     raft::device_matrix_view<uint8_t, int64_t> codes_out,
                     std::optional<raft::device_vector_view<uint32_t, int64_t>> vq_labels)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "preprocessing::quantize::pq::transform(%zu, %zu, %zu)",
    static_cast<size_t>(n_rows),
    static_cast<size_t>(dim),
    static_cast<size_t>(codes_out.extent(1)));
  RAFT_EXPECTS(codes_out.extent(0) == n_rows,
               "Output matrix must have the same number of rows as the input dataset");
  RAFT_EXPECTS(codes_out.extent(1) == get_quantized_dim(quant.params_quantizer),
               "Output matrix doesn't have the correct number of columns");
  RAFT_EXPECTS(quant.params_quantizer.pq_bits >= 4 && quant.params_quantizer.pq_bits <= 16,
               "PQ bits must be within [4, 16]");

  auto vq_centers = quant.vpq_codebooks.const_manifest_view().vq_code_book;
  auto pq_centers = quant.vpq_codebooks.const_manifest_view().pq_code_book;
  auto vq_labels_view =
    vq_labels.value_or(raft::make_device_vector_view<uint32_t, int64_t>(nullptr, 0));

  if (quant.params_quantizer.use_subspaces) {
    process_and_fill_codes_subspaces_host(res,
                                          to_vpq_params(quant.params_quantizer),
                                          dataset_ptr,
                                          n_rows,
                                          dim,
                                          pq_centers,
                                          vq_centers,
                                          vq_labels_view,
                                          codes_out);
  } else {
    process_and_fill_codes_host<float>(res,
                                       to_vpq_params(quant.params_quantizer),
                                       dataset_ptr,
                                       n_rows,
                                       dim,
                                       pq_centers,
                                       vq_centers,
                                       vq_labels_view,
                                       codes_out,
                                       false);
  }
}

template <typename DataT>
auto vpq_build_half_impl(const raft::resources& res,
                         const cuvs::neighbors::vpq_params& in_params,
                         const DataT* dataset_ptr,
                         int64_t n_rows,
                         int64_t dim) -> cuvs::neighbors::device_vpq_dataset<half, int64_t>
{
  auto ps        = fill_missing_vpq_params(in_params, n_rows, dim);
  auto pq_params = make_pq_params_from_vpq(ps, static_cast<uint64_t>(n_rows));

  auto vq_code_book = train_vq_float<DataT>(res, ps, dataset_ptr, n_rows, dim);
  auto pq_code_book = train_pq_float<DataT>(
    res, pq_params, dataset_ptr, n_rows, dim, raft::make_const_mdspan(vq_code_book.view()));

  const int64_t codes_rowlen =
    static_cast<int64_t>(sizeof(uint32_t)) *
    (1 + raft::div_rounding_up_safe<int64_t>(static_cast<int64_t>(ps.pq_dim) * ps.pq_bits,
                                             static_cast<int64_t>(8 * sizeof(uint32_t))));
  auto codes =
    raft::make_device_matrix<uint8_t, int64_t, raft::row_major>(res, n_rows, codes_rowlen);

  process_and_fill_codes_host<DataT>(res,
                                     ps,
                                     dataset_ptr,
                                     n_rows,
                                     dim,
                                     raft::make_const_mdspan(pq_code_book.view()),
                                     raft::make_const_mdspan(vq_code_book.view()),
                                     raft::make_device_vector_view<uint32_t, int64_t>(nullptr, 0),
                                     codes.view(),
                                     true);

  auto stream       = raft::resource::get_cuda_stream(res).get();
  auto to_half_book = [&](const raft::device_matrix<float, uint32_t, raft::row_major>& book) {
    auto stored = raft::make_device_matrix<half, uint32_t>(res, book.extent(0), book.extent(1));
    RAFT_CUDA_TRY(launch_float_to_half(
      book.data_handle(), static_cast<int64_t>(book.size()), stored.data_handle(), stream));
    return stored;
  };
  return cuvs::neighbors::device_vpq_dataset<half, int64_t>{
    std::move(codes), {to_half_book(vq_code_book), to_half_book(pq_code_book)}};
}

template <typename T>
auto train_from_rows(raft::resources const& res,
                     cuvs::neighbors::vpq_params const& params,
                     T const* src_ptr,
                     int64_t n_rows,
                     int64_t dim,
                     int64_t stride) -> cuvs::neighbors::device_vpq_dataset<half, int64_t>
{
  auto const* device_ptr = raft::get_pointer_memory_info(src_ptr).device_pointer;
  if (device_ptr == nullptr) {
    RAFT_EXPECTS(stride == dim, "make_vpq_dataset: host input must be tightly packed");
    return vpq_build_half_impl<T>(res, params, src_ptr, n_rows, dim);
  }
  if (stride != dim) {
    auto dense = raft::make_device_matrix<T, int64_t>(res, n_rows, dim);
    copy_strided_rows_to_device(dense.data_handle(),
                                dim,
                                device_ptr,
                                stride,
                                dim,
                                n_rows,
                                raft::resource::get_cuda_stream(res).get());
    return vpq_build_half_impl<T>(res, params, dense.data_handle(), n_rows, dim);
  }
  return vpq_build_half_impl<T>(res, params, device_ptr, n_rows, dim);
}

}  // namespace

auto vpq_train_from_rows(raft::resources const& res,
                         cuvs::neighbors::vpq_params const& params,
                         void const* src_ptr,
                         cudaDataType_t dtype,
                         int64_t n_rows,
                         int64_t dim,
                         int64_t stride) -> cuvs::neighbors::device_vpq_dataset<half, int64_t>
{
  switch (dtype) {
    case CUDA_R_32F:
      return train_from_rows(res, params, static_cast<float const*>(src_ptr), n_rows, dim, stride);
    case CUDA_R_16F:
      return train_from_rows(res, params, static_cast<half const*>(src_ptr), n_rows, dim, stride);
    case CUDA_R_8I:
      return train_from_rows(res, params, static_cast<int8_t const*>(src_ptr), n_rows, dim, stride);
    case CUDA_R_8U:
      return train_from_rows(
        res, params, static_cast<uint8_t const*>(src_ptr), n_rows, dim, stride);
    default:
      RAFT_FAIL("make_vpq_dataset: unsupported dataset element type %d", static_cast<int>(dtype));
  }
}

}  // namespace detail

quantizer<float> build(raft::resources const& res,
                       const params p,
                       raft::device_matrix_view<const float, int64_t> dataset)
{
  return detail::build_float(res, p, dataset.data_handle(), dataset.extent(0), dataset.extent(1));
}

quantizer<float> build(raft::resources const& res,
                       const params p,
                       raft::host_matrix_view<const float, int64_t> dataset)
{
  return detail::build_float(res, p, dataset.data_handle(), dataset.extent(0), dataset.extent(1));
}

void transform(raft::resources const& res,
               const quantizer<float>& quant,
               raft::device_matrix_view<const float, int64_t> dataset,
               raft::device_matrix_view<uint8_t, int64_t> codes_out,
               std::optional<raft::device_vector_view<uint32_t, int64_t>> vq_labels)
{
  detail::transform_float(
    res, quant, dataset.data_handle(), dataset.extent(0), dataset.extent(1), codes_out, vq_labels);
}

void transform(raft::resources const& res,
               const quantizer<float>& quant,
               raft::host_matrix_view<const float, int64_t> dataset,
               raft::device_matrix_view<uint8_t, int64_t> codes_out,
               std::optional<raft::device_vector_view<uint32_t, int64_t>> vq_labels)
{
  detail::transform_float(
    res, quant, dataset.data_handle(), dataset.extent(0), dataset.extent(1), codes_out, vq_labels);
}

void inverse_transform(raft::resources const& res,
                       const quantizer<float>& quant,
                       raft::device_matrix_view<const uint8_t, int64_t> pq_codes,
                       raft::device_matrix_view<float, int64_t> out,
                       std::optional<raft::device_vector_view<const uint32_t, int64_t>> vq_labels)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "preprocessing::quantize::pq::inverse_transform(%zu, %zu, %zu)",
    static_cast<size_t>(pq_codes.extent(0)),
    static_cast<size_t>(pq_codes.extent(1)),
    static_cast<size_t>(out.extent(1)));
  RAFT_EXPECTS(out.extent(0) == pq_codes.extent(0),
               "Output matrix must have the same number of rows as the input codes");
  RAFT_EXPECTS(pq_codes.extent(1) == get_quantized_dim(quant.params_quantizer),
               "Codes matrix doesn't have the correct number of columns");
  RAFT_EXPECTS(quant.params_quantizer.pq_bits >= 4 && quant.params_quantizer.pq_bits <= 16,
               "PQ bits must be within [4, 16]");

  auto pq_centers     = quant.vpq_codebooks.const_manifest_view().pq_code_book;
  auto vq_centers     = quant.vpq_codebooks.const_manifest_view().vq_code_book;
  const uint32_t* lbl = vq_labels.has_value() ? vq_labels->data_handle() : nullptr;
  RAFT_CUDA_TRY(
    detail::launch_reconstruct_vectors(pq_codes.data_handle(),
                                       out.extent(0),
                                       pq_codes.extent(1),
                                       out.data_handle(),
                                       out.extent(1),
                                       pq_centers.data_handle(),
                                       pq_centers.extent(1),
                                       vq_centers.empty() ? nullptr : vq_centers.data_handle(),
                                       lbl,
                                       quant.params_quantizer.pq_bits,
                                       quant.params_quantizer.use_subspaces,
                                       raft::resource::get_cuda_stream(res).get()));
}

#define CUVS_INST_VPQ_BUILD(T)                                                               \
  auto vpq_build(const raft::resources& res,                                                 \
                 const cuvs::neighbors::vpq_params& params,                                  \
                 const raft::host_matrix_view<const T, int64_t, raft::row_major>& dataset)   \
  {                                                                                          \
    return detail::vpq_build_half_impl<T>(                                                   \
      res, params, dataset.data_handle(), dataset.extent(0), dataset.extent(1));             \
  }                                                                                          \
  auto vpq_build(const raft::resources& res,                                                 \
                 const cuvs::neighbors::vpq_params& params,                                  \
                 const raft::device_matrix_view<const T, int64_t, raft::row_major>& dataset) \
  {                                                                                          \
    return detail::vpq_build_half_impl<T>(                                                   \
      res, params, dataset.data_handle(), dataset.extent(0), dataset.extent(1));             \
  }

CUVS_INST_VPQ_BUILD(float);
CUVS_INST_VPQ_BUILD(half);
CUVS_INST_VPQ_BUILD(int8_t);
CUVS_INST_VPQ_BUILD(uint8_t);

#undef CUVS_INST_VPQ_BUILD

}  // namespace cuvs::preprocessing::quantize::pq

namespace cuvs::preprocessing::quantize::binary {
namespace {

template <class T>
inline bool is_positive_host(const T& a)
{
  if constexpr (std::is_same_v<T, half>) {
    return static_cast<float>(a) > 0.0f;
  } else {
    return a > T{0};
  }
}

template <typename T>
auto train_device_impl(raft::resources const& res,
                       const params& p,
                       raft::device_matrix_view<const T, int64_t> dataset) -> quantizer<T>
{
  using quantizer_t          = quantizer<T>;
  const size_t dataset_size  = dataset.extent(0);
  const uint32_t dataset_dim = dataset.extent(1);
  if (p.threshold == bit_threshold::zero) { return quantizer_t(dataset_dim); }

  auto stream        = raft::resource::get_cuda_stream(res);
  auto mr            = raft::resource::get_workspace_resource_ref(res);
  auto threshold_vec = raft::make_device_vector<T, int64_t>(res, dataset_dim);
  auto threshold_ptr = threshold_vec.data_handle();

  if (p.threshold == bit_threshold::mean) {
    if constexpr (!std::is_same_v<T, half>) {
      cuvs::core::detail::column_mean(res, dataset, threshold_ptr);
    } else {
      auto f32_result_vec = raft::make_device_mdarray<float, int64_t>(
        res, mr, raft::make_extents<int64_t>(dataset_dim));
      RAFT_CUDA_TRY(cudaMemsetAsync(
        f32_result_vec.data_handle(), 0, sizeof(float) * dataset_dim, stream.get()));
      detail::launch_col_mean_f16_in_f32(threshold_ptr,
                                         f32_result_vec.data_handle(),
                                         dataset.data_handle(),
                                         dataset_dim,
                                         dataset_dim,
                                         dataset_size,
                                         stream.get());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  } else if (p.threshold == bit_threshold::sampling_median) {
    RAFT_EXPECTS(p.sampling_ratio > 0 && p.sampling_ratio <= 1,
                 "The sampling ratio must be within the range (0, 1].");
    const size_t num_samples =
      std::max(
        raft::div_rounding_up_safe(static_cast<size_t>(dataset_size * p.sampling_ratio), 2lu) * 2lu,
        2lu) -
      1;
    const size_t data_size_per_vector = sizeof(T) * dataset_dim * 2;
    const uint32_t max_dim_chunk =
      std::min(std::max(1lu, raft::resource::get_workspace_free_bytes(res) / data_size_per_vector),
               static_cast<std::size_t>(dataset_dim));

    raft::random::RngState rng(29837lu);
    auto sampled_dataset_chunk = raft::make_device_mdarray<T, int64_t>(
      res, mr, raft::make_extents<int64_t>(num_samples, max_dim_chunk));
    auto transposed_sampled_dataset_chunk = raft::make_device_mdarray<T, int64_t>(
      res, mr, raft::make_extents<int64_t>(max_dim_chunk > 1 ? max_dim_chunk : 0u, num_samples));
    for (uint32_t dim_offset = 0; dim_offset < dataset_dim; dim_offset += max_dim_chunk) {
      const auto dim_chunk = std::min(max_dim_chunk, dataset_dim - dim_offset);

      auto sampled_view =
        raft::make_device_matrix_view<T, int64_t>(sampled_dataset_chunk.data_handle(),
                                                  static_cast<int64_t>(num_samples),
                                                  static_cast<int64_t>(dim_chunk));
      cuvs::core::detail::sample_rows(
        res,
        rng,
        raft::make_device_strided_matrix_view<const T, int64_t>(
          dataset.data_handle() + dim_offset, dataset_size, dim_chunk, dataset_dim),
        sampled_view);

      detail::launch_column_medians<T>(sampled_dataset_chunk.data_handle(),
                                       transposed_sampled_dataset_chunk.data_handle(),
                                       threshold_ptr + dim_offset,
                                       num_samples,
                                       dim_chunk,
                                       stream.get());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  }
  return quantizer_t(std::move(threshold_vec));
}

template <typename T>
auto train_host_impl(raft::resources const& res,
                     const params& p,
                     raft::host_matrix_view<const T, int64_t> dataset) -> quantizer<T>
{
  using quantizer_t          = quantizer<T>;
  const uint32_t dataset_dim = dataset.extent(1);
  const size_t dataset_size  = dataset.extent(0);
  if (p.threshold == bit_threshold::zero) { return quantizer_t(dataset_dim); }

  auto stream           = raft::resource::get_cuda_stream(res);
  auto device_threshold = raft::make_device_vector<T, int64_t>(res, dataset_dim);

  using compute_t = std::conditional_t<std::is_same_v<half, T>, float, T>;
  std::vector<compute_t> host_threshold_vec(dataset_dim);
  auto threshold_ptr = host_threshold_vec.data();

  if (p.threshold == bit_threshold::mean) {
    for (uint32_t j = 0; j < dataset_dim; j++) {
      threshold_ptr[j] = 0;
    }
#pragma omp parallel for reduction(+ : threshold_ptr[ : dataset_dim])
    for (size_t i = 0; i < dataset_size; i++) {
      for (uint32_t j = 0; j < dataset_dim; j++) {
        threshold_ptr[j] += static_cast<compute_t>(dataset.data_handle()[i * dataset_dim + j]);
      }
    }
    for (uint32_t j = 0; j < dataset_dim; j++) {
      threshold_ptr[j] /= dataset_size;
    }
  } else if (p.threshold == bit_threshold::sampling_median) {
    RAFT_EXPECTS(p.sampling_ratio > 0 && p.sampling_ratio <= 1,
                 "The sampling ratio must be within the range (0, 1].");

    const size_t num_samples =
      std::max(
        raft::div_rounding_up_safe(static_cast<size_t>(dataset_size * p.sampling_ratio), 2lu) * 2lu,
        2lu) -
      1;

    size_t stride_prime_list[] = {611323lu, 611333lu, 611389lu, 611393};
    uint32_t prime_i           = 0;
    while (dataset_size % stride_prime_list[prime_i] == 0) {
      prime_i++;
    }
    const auto stride = stride_prime_list[prime_i];

    auto sampled_dataset = raft::make_host_matrix<compute_t, int64_t>(dataset_dim, num_samples);
#pragma omp parallel for
    for (size_t out_i = 0; out_i < num_samples; out_i++) {
      const auto in_i = (out_i * stride) % dataset_size;
      for (uint32_t j = 0; j < dataset_dim; j++) {
        sampled_dataset.data_handle()[j * num_samples + out_i] =
          static_cast<compute_t>(dataset.data_handle()[in_i * dataset_dim + j]);
      }
    }

#pragma omp parallel for
    for (uint32_t j = 0; j < dataset_dim; j++) {
      auto start_ptr = sampled_dataset.data_handle() + j * num_samples;
      std::sort(start_ptr, start_ptr + num_samples);
      threshold_ptr[j] = start_ptr[(num_samples - 1) / 2];
    }
  }

  if constexpr (std::is_same_v<T, compute_t>) {
    RAFT_CUDA_TRY(cudaMemcpyAsync(device_threshold.data_handle(),
                                  host_threshold_vec.data(),
                                  static_cast<size_t>(dataset_dim) * sizeof(T),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    raft::resource::sync_stream(res);
  } else {
    auto mr         = raft::resource::get_workspace_resource_ref(res);
    auto casted_vec = raft::make_device_mdarray<compute_t, int64_t>(
      res, mr, raft::make_extents<int64_t>(dataset_dim));
    RAFT_CUDA_TRY(cudaMemcpyAsync(casted_vec.data_handle(),
                                  host_threshold_vec.data(),
                                  static_cast<size_t>(dataset_dim) * sizeof(compute_t),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    detail::launch_cast_float_to_half(
      device_threshold.data_handle(), casted_vec.data_handle(), dataset_dim, stream.get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    raft::resource::sync_stream(res);
  }
  return quantizer_t(std::move(device_threshold));
}

template <typename T, typename QuantI>
void transform_device_impl(raft::resources const& res,
                           const quantizer<T>& q,
                           raft::device_matrix_view<const T, int64_t> dataset,
                           raft::device_matrix_view<QuantI, int64_t> out)
{
  const uint32_t bits_per_pack   = sizeof(QuantI) * 8;
  const uint32_t dataset_dim     = dataset.extent(1);
  const uint32_t out_dim         = out.extent(1);
  const size_t dataset_size      = dataset.extent(0);
  const size_t out_dataset_size  = out.extent(0);
  const uint32_t minimul_out_dim = raft::div_rounding_up_safe(dataset_dim, bits_per_pack);
  RAFT_EXPECTS(out_dim >= minimul_out_dim,
               "The quantized dataset dimension must be larger or equal to "
               "%u but is %u passed",
               minimul_out_dim,
               out_dim);
  RAFT_EXPECTS(out_dataset_size >= dataset_size,
               "The quantized dataset size must be larger or equal to "
               "the input dataset size (%lu) but is %lu passed",
               dataset_size,
               out_dataset_size);
  const T* threshold_ptr = nullptr;
  if (const auto* threshold = std::get_if<1>(&q.value)) {
    threshold_ptr = threshold->data_handle();
  }

  detail::launch_binary_quantization<T>(dataset.data_handle(),
                                        static_cast<uint32_t>(dataset.stride(0)),
                                        threshold_ptr,
                                        dataset_size,
                                        dataset_dim,
                                        out.data_handle(),
                                        static_cast<uint32_t>(out.stride(0)),
                                        raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename T, typename QuantI>
void transform_host_impl(raft::resources const& res,
                         const quantizer<T>& q,
                         raft::host_matrix_view<const T, int64_t> dataset,
                         raft::host_matrix_view<QuantI, int64_t> out)
{
  const uint32_t bits_per_pack   = sizeof(QuantI) * 8;
  const uint32_t dataset_dim     = dataset.extent(1);
  const uint32_t out_dim         = out.extent(1);
  const size_t dataset_size      = dataset.extent(0);
  const size_t out_dataset_size  = out.extent(0);
  const uint32_t minimul_out_dim = raft::div_rounding_up_safe(dataset_dim, bits_per_pack);
  RAFT_EXPECTS(out_dim >= minimul_out_dim,
               "The quantized dataset dimension must be larger or equal to "
               "%u but is %u passed",
               minimul_out_dim,
               out_dim);
  RAFT_EXPECTS(out_dataset_size >= dataset_size,
               "The quantized dataset size must be larger or equal to "
               "the input dataset size (%lu) but is %lu passed",
               dataset_size,
               out_dataset_size);

  using compute_t          = std::conditional_t<std::is_same_v<half, T>, float, T>;
  auto threshold_vec       = raft::make_host_vector<compute_t, int64_t>(0);
  compute_t* threshold_ptr = nullptr;

  if (const auto* device_threshold = std::get_if<1>(&q.value)) {
    auto stream   = raft::resource::get_cuda_stream(res);
    threshold_vec = raft::make_host_vector<compute_t, int64_t>(dataset_dim);
    threshold_ptr = threshold_vec.data_handle();

    if constexpr (std::is_same_v<compute_t, T>) {
      RAFT_CUDA_TRY(cudaMemcpyAsync(threshold_ptr,
                                    device_threshold->data_handle(),
                                    static_cast<size_t>(dataset_dim) * sizeof(T),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
    } else {
      auto mr         = raft::resource::get_workspace_resource_ref(res);
      auto casted_vec = raft::make_device_mdarray<float, int64_t>(
        res, mr, raft::make_extents<int64_t>(dataset_dim));
      detail::launch_cast_half_to_float(
        casted_vec.data_handle(), device_threshold->data_handle(), dataset_dim, stream.get());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      RAFT_CUDA_TRY(cudaMemcpyAsync(threshold_ptr,
                                    casted_vec.data_handle(),
                                    static_cast<size_t>(dataset_dim) * sizeof(float),
                                    cudaMemcpyDeviceToHost,
                                    stream.get()));
    }
    raft::resource::sync_stream(res);
  }

#pragma omp parallel for collapse(2)
  for (size_t i = 0; i < dataset_size; ++i) {
    for (uint32_t out_j = 0; out_j < out_dim; ++out_j) {
      if (out_j >= minimul_out_dim) {
        out(i, out_j) = 0;
        continue;
      }
      QuantI pack = 0;
      for (uint32_t pack_j = 0; pack_j < bits_per_pack; ++pack_j) {
        const uint32_t in_j = out_j * bits_per_pack + pack_j;
        if (in_j < dataset_dim) {
          if (threshold_ptr == nullptr) {
            if (is_positive_host(dataset(i, in_j))) { pack |= (1u << pack_j); }
          } else {
            if (is_positive_host(static_cast<compute_t>(dataset(i, in_j)) - threshold_ptr[in_j])) {
              pack |= (1u << pack_j);
            }
          }
        }
      }
      out(i, out_j) = pack;
    }
  }
}

}  // namespace

#define CUVS_INST_QUANTIZATION(T, QuantI)                                                \
  auto train(raft::resources const& res,                                                 \
             const params params,                                                        \
             raft::host_matrix_view<const T, int64_t> dataset) -> quantizer<T>           \
  {                                                                                      \
    return train_host_impl(res, params, dataset);                                        \
  }                                                                                      \
  auto train(raft::resources const& res,                                                 \
             const params params,                                                        \
             raft::device_matrix_view<const T, int64_t> dataset) -> quantizer<T>         \
  {                                                                                      \
    return train_device_impl(res, params, dataset);                                      \
  }                                                                                      \
  void transform(raft::resources const& res,                                             \
                 const cuvs::preprocessing::quantize::binary::quantizer<T>& quantizer,   \
                 raft::device_matrix_view<const T, int64_t> dataset,                     \
                 raft::device_matrix_view<QuantI, int64_t> out)                          \
  {                                                                                      \
    transform_device_impl(res, quantizer, dataset, out);                                 \
  }                                                                                      \
  void transform(raft::resources const& res,                                             \
                 const cuvs::preprocessing::quantize::binary::quantizer<T>& quantizer,   \
                 raft::host_matrix_view<const T, int64_t> dataset,                       \
                 raft::host_matrix_view<QuantI, int64_t> out)                            \
  {                                                                                      \
    transform_host_impl(res, quantizer, dataset, out);                                   \
  }                                                                                      \
  void transform(raft::resources const& res,                                             \
                 raft::device_matrix_view<const T, int64_t> dataset,                     \
                 raft::device_matrix_view<QuantI, int64_t> out)                          \
  {                                                                                      \
    cuvs::preprocessing::quantize::binary::params params{                                \
      .threshold = cuvs::preprocessing::quantize::binary::bit_threshold::zero};          \
    auto quantizer = cuvs::preprocessing::quantize::binary::train(res, params, dataset); \
    transform_device_impl(res, quantizer, dataset, out);                                 \
  }                                                                                      \
  void transform(raft::resources const& res,                                             \
                 raft::host_matrix_view<const T, int64_t> dataset,                       \
                 raft::host_matrix_view<QuantI, int64_t> out)                            \
  {                                                                                      \
    cuvs::preprocessing::quantize::binary::params params{                                \
      .threshold = cuvs::preprocessing::quantize::binary::bit_threshold::zero};          \
    auto quantizer = cuvs::preprocessing::quantize::binary::train(res, params, dataset); \
    transform_host_impl(res, quantizer, dataset, out);                                   \
  }

CUVS_INST_QUANTIZATION(double, uint8_t);
CUVS_INST_QUANTIZATION(float, uint8_t);
CUVS_INST_QUANTIZATION(half, uint8_t);

#undef CUVS_INST_QUANTIZATION

}  // namespace cuvs::preprocessing::quantize::binary

namespace cuvs::preprocessing::quantize::scalar {

#define CUVS_INST_QUANTIZATION(T, QuantI)                                         \
  auto train(raft::resources const& res,                                          \
             const params params,                                                 \
             raft::device_matrix_view<const T, int64_t> dataset) -> quantizer<T>  \
  {                                                                               \
    return detail::train(res, params, dataset);                                   \
  }                                                                               \
  auto train(raft::resources const& res,                                          \
             const params params,                                                 \
             raft::host_matrix_view<const T, int64_t> dataset) -> quantizer<T>    \
  {                                                                               \
    return detail::train(res, params, dataset);                                   \
  }                                                                               \
  void transform(raft::resources const& res,                                      \
                 const quantizer<T>& quantizer,                                   \
                 raft::device_matrix_view<const T, int64_t> dataset,              \
                 raft::device_matrix_view<QuantI, int64_t> out)                   \
  {                                                                               \
    detail::transform(res, quantizer, dataset, out);                              \
  }                                                                               \
  void transform(raft::resources const& res,                                      \
                 const quantizer<T>& quantizer,                                   \
                 raft::host_matrix_view<const T, int64_t> dataset,                \
                 raft::host_matrix_view<QuantI, int64_t> out)                     \
  {                                                                               \
    detail::transform(res, quantizer, dataset, out);                              \
  }                                                                               \
  void inverse_transform(raft::resources const& res,                              \
                         const quantizer<T>& quantizer,                           \
                         raft::device_matrix_view<const QuantI, int64_t> dataset, \
                         raft::device_matrix_view<T, int64_t> out)                \
  {                                                                               \
    detail::inverse_transform(res, quantizer, dataset, out);                      \
  }                                                                               \
  void inverse_transform(raft::resources const& res,                              \
                         const quantizer<T>& quantizer,                           \
                         raft::host_matrix_view<const QuantI, int64_t> dataset,   \
                         raft::host_matrix_view<T, int64_t> out)                  \
  {                                                                               \
    detail::inverse_transform(res, quantizer, dataset, out);                      \
  }                                                                               \
  template struct quantizer<T>;

CUVS_INST_QUANTIZATION(double, int8_t);
CUVS_INST_QUANTIZATION(float, int8_t);
CUVS_INST_QUANTIZATION(half, int8_t);

#undef CUVS_INST_QUANTIZATION

}  // namespace cuvs::preprocessing::quantize::scalar

#include "../detail/jit_lto/TileAlgorithmPlanner.cpp"
