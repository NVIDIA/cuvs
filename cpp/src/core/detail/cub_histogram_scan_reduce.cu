/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../cluster/detail/kmeans_balanced_kernels.hpp"
#include "../../cluster/detail/single_linkage_ops.hpp"
#include "../../neighbors/ball_cover/registers_eps_kernels.hpp"
#include "../../neighbors/detail/cagra/cagra_merge_scaffold_shared_kernels.hpp"

#ifndef __CUDA_ARCH__
#include "histogram_helpers.hpp"

#include <raft/core/error.hpp>
#include <raft/util/cudart_utils.hpp>
#endif

#include <cub/device/device_histogram.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda/functional>
#include <cuda/std/iterator>
#include <cuda_runtime_api.h>

#ifndef __CUDA_ARCH__
#include <algorithm>
#include <limits>
#endif

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuvs::neighbors::ivf_pq::detail {

cudaError_t cub_inclusive_sum_u32_to_i64_raw(void* temp_storage,
                                             size_t& temp_storage_bytes,
                                             const uint32_t* d_in,
                                             int64_t* d_out,
                                             int num_items,
                                             cudaStream_t stream)
{
  return cub::DeviceScan::InclusiveSum(
    temp_storage, temp_storage_bytes, d_in, d_out, num_items, stream);
}

cudaError_t cub_reduce_max_u32_raw(void* temp_storage,
                                   size_t& temp_storage_bytes,
                                   const uint32_t* d_in,
                                   uint32_t* d_out,
                                   int num_items,
                                   cudaStream_t stream)
{
  return cub::DeviceReduce::Max(temp_storage, temp_storage_bytes, d_in, d_out, num_items, stream);
}

cudaError_t cub_radix_sort_pairs_u32_i64_raw(void* temp_storage,
                                             size_t& temp_storage_bytes,
                                             const uint32_t* d_keys_in,
                                             uint32_t* d_keys_out,
                                             const int64_t* d_values_in,
                                             int64_t* d_values_out,
                                             int num_items,
                                             cudaStream_t stream)
{
  constexpr int kEndBit = static_cast<int>(sizeof(uint32_t) * 8);
  if (temp_storage == nullptr) {
    temp_storage_bytes = cuvs::cluster::kmeans::detail::radix_sort_pairs_u32_i64_workspace_bytes(
      static_cast<int64_t>(num_items), kEndBit, stream);
    return cudaPeekAtLastError();
  }
  cuvs::cluster::kmeans::detail::launch_radix_sort_pairs_u32_i64(temp_storage,
                                                                 temp_storage_bytes,
                                                                 d_keys_in,
                                                                 d_keys_out,
                                                                 d_values_in,
                                                                 d_values_out,
                                                                 static_cast<int64_t>(num_items),
                                                                 kEndBit,
                                                                 stream);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::ivf_pq::detail

namespace cuvs::cluster::agglomerative::detail {

cudaError_t cub_exclusive_sum_i64(void* temp_storage,
                                  size_t& temp_bytes,
                                  const int64_t* d_in,
                                  int64_t* d_out,
                                  size_t n,
                                  cudaStream_t s)
{
  return cub::DeviceScan::ExclusiveSum(
    temp_storage, temp_bytes, d_in, d_out, static_cast<int64_t>(n), s);
}

}  // namespace cuvs::cluster::agglomerative::detail

namespace cuvs::neighbors::ball_cover::detail {

cudaError_t reduce_degrees(void* workspace,
                           size_t& bytes,
                           const int64_t* in,
                           int64_t* out,
                           int items,
                           bool maximum,
                           cudaStream_t stream)
{
  if (maximum) {
    return cub::DeviceReduce::Reduce(
      workspace, bytes, in, out, items, cuda::maximum<int64_t>{}, int64_t{0}, stream);
  }
  return cub::DeviceReduce::Reduce(
    workspace, bytes, in, out, items, cuda::std::plus<int64_t>{}, int64_t{0}, stream);
}

cudaError_t scan_degrees(
  void* workspace, size_t& bytes, const int64_t* in, int64_t* out, int items, cudaStream_t stream)
{
  return cuvs::cluster::agglomerative::detail::cub_exclusive_sum_i64(
    workspace, bytes, in, out, static_cast<size_t>(items), stream);
}

}  // namespace cuvs::neighbors::ball_cover::detail

namespace cuvs::neighbors::vamana::detail {

cudaError_t cub_exclusive_sum_i32_raw(void* temp_storage,
                                      size_t& temp_storage_bytes,
                                      const int* d_in,
                                      int* d_out,
                                      int num_items,
                                      cudaStream_t stream)
{
  // Reuse the uint32_t ExclusiveSum instantiation (identical two's-complement 32-bit addition).
  return cub::DeviceScan::ExclusiveSum(temp_storage,
                                       temp_storage_bytes,
                                       reinterpret_cast<const uint32_t*>(d_in),
                                       reinterpret_cast<uint32_t*>(d_out),
                                       static_cast<int64_t>(num_items),
                                       stream);
}

}  // namespace cuvs::neighbors::vamana::detail

namespace cuvs::core::detail {
namespace {

template <typename T>
struct strided_sample_iterator {
  using value_type        = T;
  using difference_type   = std::ptrdiff_t;
  using pointer           = const T*;
  using reference         = T;
  using iterator_category = ::cuda::std::random_access_iterator_tag;

  const char* base            = nullptr;
  std::ptrdiff_t stride_bytes = 0;

  __host__ __device__ __forceinline__ T operator[](std::ptrdiff_t i) const
  {
    return *reinterpret_cast<const T*>(base + i * stride_bytes);
  }

  __host__ __device__ __forceinline__ T operator*() const
  {
    return *reinterpret_cast<const T*>(base);
  }

  __host__ __device__ __forceinline__ strided_sample_iterator operator+(std::ptrdiff_t n) const
  {
    return {base + n * stride_bytes, stride_bytes};
  }

  __host__ __device__ __forceinline__ strided_sample_iterator& operator+=(std::ptrdiff_t n)
  {
    base += n * stride_bytes;
    return *this;
  }

  __host__ __device__ __forceinline__ strided_sample_iterator& operator++()
  {
    base += stride_bytes;
    return *this;
  }

  __host__ __device__ __forceinline__ strided_sample_iterator operator++(int)
  {
    auto tmp = *this;
    base += stride_bytes;
    return tmp;
  }

  __host__ __device__ __forceinline__ std::ptrdiff_t operator-(
    const strided_sample_iterator& other) const
  {
    return (base - other.base) / stride_bytes;
  }

  __host__ __device__ __forceinline__ bool operator==(const strided_sample_iterator& other) const
  {
    return base == other.base;
  }

  __host__ __device__ __forceinline__ bool operator!=(const strided_sample_iterator& other) const
  {
    return base != other.base;
  }
};

template <typename OutT>
__global__ void cast_or_add_counts_kernel(OutT* out,
                                          const uint32_t* in,
                                          int n_bins,
                                          bool accumulate)
{
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n_bins) {
    OutT val = static_cast<OutT>(in[idx]);
    out[idx] = accumulate ? (out[idx] + val) : val;
  }
}

template <typename SampleT, typename IterT>
cudaError_t histogram_even_cub_raw(void* temp_storage,
                                   size_t& temp_storage_bytes,
                                   IterT samples,
                                   uint32_t* counts,
                                   int n_bins,
                                   int chunk_size,
                                   cudaStream_t stream)
{
  return cub::DeviceHistogram::HistogramEven(temp_storage,
                                             temp_storage_bytes,
                                             samples,
                                             counts,
                                             n_bins + 1,
                                             static_cast<SampleT>(0),
                                             static_cast<SampleT>(n_bins),
                                             chunk_size,
                                             stream);
}

template <typename OutT>
cudaError_t launch_cast_or_add_counts(
  OutT* out, const uint32_t* in, int n_bins, bool accumulate, cudaStream_t stream)
{
  constexpr int kThreads = 256;
  int blocks             = (n_bins + kThreads - 1) / kThreads;
  cast_or_add_counts_kernel<OutT><<<blocks, kThreads, 0, stream>>>(out, in, n_bins, accumulate);
  return cudaGetLastError();
}

// Explicit device-visible instantiations so RMM/RAFT host headers stay out of device passes.
template cudaError_t histogram_even_cub_raw<uint32_t, const uint32_t*>(
  void*, size_t&, const uint32_t*, uint32_t*, int, int, cudaStream_t);
template cudaError_t histogram_even_cub_raw<int64_t, const int64_t*>(
  void*, size_t&, const int64_t*, uint32_t*, int, int, cudaStream_t);
template cudaError_t histogram_even_cub_raw<uint32_t, strided_sample_iterator<uint32_t>>(
  void*, size_t&, strided_sample_iterator<uint32_t>, uint32_t*, int, int, cudaStream_t);
template cudaError_t histogram_even_cub_raw<int64_t, strided_sample_iterator<int64_t>>(
  void*, size_t&, strided_sample_iterator<int64_t>, uint32_t*, int, int, cudaStream_t);

template cudaError_t launch_cast_or_add_counts<uint32_t>(
  uint32_t*, const uint32_t*, int, bool, cudaStream_t);
template cudaError_t launch_cast_or_add_counts<unsigned long long>(
  unsigned long long*, const uint32_t*, int, bool, cudaStream_t);
template cudaError_t launch_cast_or_add_counts<float>(
  float*, const uint32_t*, int, bool, cudaStream_t);
template cudaError_t launch_cast_or_add_counts<double>(
  double*, const uint32_t*, int, bool, cudaStream_t);

#ifndef __CUDA_ARCH__

template <typename SampleT, typename IterT>
void run_histogram_chunk(cudaStream_t stream,
                         cuda::mr::device_resource_ref mr,
                         IterT samples,
                         uint32_t* counts,
                         int n_bins,
                         int chunk_size,
                         rmm::device_uvector<char>* workspace)
{
  size_t temp_storage_bytes = 0;
  RAFT_CUDA_TRY(histogram_even_cub_raw<SampleT>(
    nullptr, temp_storage_bytes, samples, counts, n_bins, chunk_size, stream));

  if (workspace != nullptr) {
    workspace->resize(temp_storage_bytes, stream);
    RAFT_CUDA_TRY(histogram_even_cub_raw<SampleT>(
      workspace->data(), temp_storage_bytes, samples, counts, n_bins, chunk_size, stream));
  } else {
    rmm::device_uvector<char> local_workspace(temp_storage_bytes, stream, mr);
    RAFT_CUDA_TRY(histogram_even_cub_raw<SampleT>(
      local_workspace.data(), temp_storage_bytes, samples, counts, n_bins, chunk_size, stream));
  }
}

template <typename SampleT, typename IterT, typename OutT>
void histogram_even_impl(cudaStream_t stream,
                         cuda::mr::device_resource_ref mr,
                         IterT samples,
                         OutT* counts,
                         int n_bins,
                         int64_t n_samples,
                         rmm::device_uvector<char>* workspace)
{
  RAFT_EXPECTS(n_bins >= 0 && n_bins < std::numeric_limits<int>::max(),
               "histogram_even: n_bins must be in [0, INT_MAX)");
  RAFT_EXPECTS(n_samples >= 0, "histogram_even: n_samples must be non-negative");

  if (n_bins == 0) { return; }
  if (n_samples == 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(counts, 0, static_cast<size_t>(n_bins) * sizeof(OutT), stream));
    return;
  }

  constexpr int64_t kMaxChunk = std::numeric_limits<int>::max();

  if constexpr (std::is_same_v<OutT, uint32_t>) {
    if (n_samples <= kMaxChunk) {
      run_histogram_chunk<SampleT>(
        stream, mr, samples, counts, n_bins, static_cast<int>(n_samples), workspace);
      return;
    }
  }

  rmm::device_uvector<uint32_t> chunk_counts(n_bins, stream, mr);
  for (int64_t offset = 0; offset < n_samples; offset += kMaxChunk) {
    int chunk = static_cast<int>(std::min(kMaxChunk, n_samples - offset));
    run_histogram_chunk<SampleT>(
      stream, mr, samples + offset, chunk_counts.data(), n_bins, chunk, workspace);
    RAFT_CUDA_TRY(
      launch_cast_or_add_counts<OutT>(counts, chunk_counts.data(), n_bins, offset > 0, stream));
  }
}

#endif  // !__CUDA_ARCH__

}  // namespace

#ifndef __CUDA_ARCH__

void histogram_even_u32(cudaStream_t stream,
                        cuda::mr::device_resource_ref mr,
                        const uint32_t* samples,
                        uint32_t* counts,
                        int n_bins,
                        int64_t n_samples,
                        rmm::device_uvector<char>* workspace)
{
  histogram_even_impl<uint32_t>(stream, mr, samples, counts, n_bins, n_samples, workspace);
}

void histogram_even_u32(cudaStream_t stream,
                        cuda::mr::device_resource_ref mr,
                        const uint32_t* samples,
                        unsigned long long* counts,
                        int n_bins,
                        int64_t n_samples,
                        rmm::device_uvector<char>* workspace)
{
  histogram_even_impl<uint32_t>(stream, mr, samples, counts, n_bins, n_samples, workspace);
}

void histogram_even_u32(cudaStream_t stream,
                        cuda::mr::device_resource_ref mr,
                        const uint32_t* samples,
                        float* counts,
                        int n_bins,
                        int64_t n_samples,
                        rmm::device_uvector<char>* workspace)
{
  histogram_even_impl<uint32_t>(stream, mr, samples, counts, n_bins, n_samples, workspace);
}

void histogram_even_u32(cudaStream_t stream,
                        cuda::mr::device_resource_ref mr,
                        const uint32_t* samples,
                        double* counts,
                        int n_bins,
                        int64_t n_samples,
                        rmm::device_uvector<char>* workspace)
{
  histogram_even_impl<uint32_t>(stream, mr, samples, counts, n_bins, n_samples, workspace);
}

void histogram_even_i64(cudaStream_t stream,
                        cuda::mr::device_resource_ref mr,
                        const int64_t* samples,
                        float* counts,
                        int n_bins,
                        int64_t n_samples,
                        rmm::device_uvector<char>* workspace)
{
  histogram_even_impl<int64_t>(stream, mr, samples, counts, n_bins, n_samples, workspace);
}

void histogram_even_i64(cudaStream_t stream,
                        cuda::mr::device_resource_ref mr,
                        const int64_t* samples,
                        double* counts,
                        int n_bins,
                        int64_t n_samples,
                        rmm::device_uvector<char>* workspace)
{
  histogram_even_impl<int64_t>(stream, mr, samples, counts, n_bins, n_samples, workspace);
}

void histogram_even_strided_u32(cudaStream_t stream,
                                cuda::mr::device_resource_ref mr,
                                const void* samples_base,
                                std::ptrdiff_t stride_bytes,
                                float* counts,
                                int n_bins,
                                int64_t n_samples,
                                rmm::device_uvector<char>* workspace)
{
  strided_sample_iterator<uint32_t> iter{static_cast<const char*>(samples_base), stride_bytes};
  histogram_even_impl<uint32_t>(stream, mr, iter, counts, n_bins, n_samples, workspace);
}

void histogram_even_strided_u32(cudaStream_t stream,
                                cuda::mr::device_resource_ref mr,
                                const void* samples_base,
                                std::ptrdiff_t stride_bytes,
                                double* counts,
                                int n_bins,
                                int64_t n_samples,
                                rmm::device_uvector<char>* workspace)
{
  strided_sample_iterator<uint32_t> iter{static_cast<const char*>(samples_base), stride_bytes};
  histogram_even_impl<uint32_t>(stream, mr, iter, counts, n_bins, n_samples, workspace);
}

void histogram_even_strided_i64(cudaStream_t stream,
                                cuda::mr::device_resource_ref mr,
                                const void* samples_base,
                                std::ptrdiff_t stride_bytes,
                                float* counts,
                                int n_bins,
                                int64_t n_samples,
                                rmm::device_uvector<char>* workspace)
{
  strided_sample_iterator<int64_t> iter{static_cast<const char*>(samples_base), stride_bytes};
  histogram_even_impl<int64_t>(stream, mr, iter, counts, n_bins, n_samples, workspace);
}

void histogram_even_strided_i64(cudaStream_t stream,
                                cuda::mr::device_resource_ref mr,
                                const void* samples_base,
                                std::ptrdiff_t stride_bytes,
                                double* counts,
                                int n_bins,
                                int64_t n_samples,
                                rmm::device_uvector<char>* workspace)
{
  strided_sample_iterator<int64_t> iter{static_cast<const char*>(samples_base), stride_bytes};
  histogram_even_impl<int64_t>(stream, mr, iter, counts, n_bins, n_samples, workspace);
}

#endif  // !__CUDA_ARCH__

}  // namespace cuvs::core::detail

namespace cuvs::neighbors::cagra::detail::merge_scaffold {

cudaError_t count_memberships(void* workspace,
                              size_t& bytes,
                              const uint32_t* keys,
                              int64_t count,
                              uint32_t* unique_keys,
                              uint32_t* counts,
                              int64_t* groups,
                              cudaStream_t stream)
{
  return cub::DeviceRunLengthEncode::Encode(
    workspace, bytes, keys, unique_keys, counts, groups, count, stream);
}

}  // namespace cuvs::neighbors::cagra::detail::merge_scaffold
