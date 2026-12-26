/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "histogram_helpers.hpp"

#include <raft/core/error.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cub/device/device_histogram.cuh>
#include <cuda/std/iterator>

#include <algorithm>
#include <limits>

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
void run_histogram_chunk(cudaStream_t stream,
                         cuda::mr::device_resource_ref mr,
                         IterT samples,
                         uint32_t* counts,
                         int n_bins,
                         int chunk_size,
                         rmm::device_uvector<char>* workspace)
{
  int num_levels            = n_bins + 1;
  SampleT lower_level       = static_cast<SampleT>(0);
  SampleT upper_level       = static_cast<SampleT>(n_bins);
  size_t temp_storage_bytes = 0;

  RAFT_CUDA_TRY(cub::DeviceHistogram::HistogramEven(nullptr,
                                                    temp_storage_bytes,
                                                    samples,
                                                    counts,
                                                    num_levels,
                                                    lower_level,
                                                    upper_level,
                                                    chunk_size,
                                                    stream));

  if (workspace != nullptr) {
    workspace->resize(temp_storage_bytes, stream);
    RAFT_CUDA_TRY(cub::DeviceHistogram::HistogramEven(workspace->data(),
                                                      temp_storage_bytes,
                                                      samples,
                                                      counts,
                                                      num_levels,
                                                      lower_level,
                                                      upper_level,
                                                      chunk_size,
                                                      stream));
  } else {
    rmm::device_uvector<char> local_workspace(temp_storage_bytes, stream, mr);
    RAFT_CUDA_TRY(cub::DeviceHistogram::HistogramEven(local_workspace.data(),
                                                      temp_storage_bytes,
                                                      samples,
                                                      counts,
                                                      num_levels,
                                                      lower_level,
                                                      upper_level,
                                                      chunk_size,
                                                      stream));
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
  constexpr int kThreads = 256;
  int blocks             = (n_bins + kThreads - 1) / kThreads;

  for (int64_t offset = 0; offset < n_samples; offset += kMaxChunk) {
    int chunk = static_cast<int>(std::min(kMaxChunk, n_samples - offset));
    run_histogram_chunk<SampleT>(
      stream, mr, samples + offset, chunk_counts.data(), n_bins, chunk, workspace);
    cast_or_add_counts_kernel<OutT>
      <<<blocks, kThreads, 0, stream>>>(counts, chunk_counts.data(), n_bins, offset > 0);
    RAFT_CUDA_TRY(cudaGetLastError());
  }
}

}  // namespace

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

}  // namespace cuvs::core::detail
