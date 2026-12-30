/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>
#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuvs::core::detail {

CUVS_EXPORT void histogram_even_u32(cudaStream_t stream,
                                    cuda::mr::device_resource_ref mr,
                                    const uint32_t* samples,
                                    uint32_t* counts,
                                    int n_bins,
                                    int64_t n_samples,
                                    rmm::device_uvector<char>* workspace = nullptr);

CUVS_EXPORT void histogram_even_u32(cudaStream_t stream,
                                    cuda::mr::device_resource_ref mr,
                                    const uint32_t* samples,
                                    unsigned long long* counts,
                                    int n_bins,
                                    int64_t n_samples,
                                    rmm::device_uvector<char>* workspace = nullptr);

CUVS_EXPORT void histogram_even_u32(cudaStream_t stream,
                                    cuda::mr::device_resource_ref mr,
                                    const uint32_t* samples,
                                    float* counts,
                                    int n_bins,
                                    int64_t n_samples,
                                    rmm::device_uvector<char>* workspace = nullptr);

CUVS_EXPORT void histogram_even_u32(cudaStream_t stream,
                                    cuda::mr::device_resource_ref mr,
                                    const uint32_t* samples,
                                    double* counts,
                                    int n_bins,
                                    int64_t n_samples,
                                    rmm::device_uvector<char>* workspace = nullptr);

CUVS_EXPORT void histogram_even_i64(cudaStream_t stream,
                                    cuda::mr::device_resource_ref mr,
                                    const int64_t* samples,
                                    float* counts,
                                    int n_bins,
                                    int64_t n_samples,
                                    rmm::device_uvector<char>* workspace = nullptr);

CUVS_EXPORT void histogram_even_i64(cudaStream_t stream,
                                    cuda::mr::device_resource_ref mr,
                                    const int64_t* samples,
                                    double* counts,
                                    int n_bins,
                                    int64_t n_samples,
                                    rmm::device_uvector<char>* workspace = nullptr);

CUVS_EXPORT void histogram_even_strided_u32(cudaStream_t stream,
                                            cuda::mr::device_resource_ref mr,
                                            const void* samples_base,
                                            std::ptrdiff_t stride_bytes,
                                            float* counts,
                                            int n_bins,
                                            int64_t n_samples,
                                            rmm::device_uvector<char>* workspace = nullptr);

CUVS_EXPORT void histogram_even_strided_u32(cudaStream_t stream,
                                            cuda::mr::device_resource_ref mr,
                                            const void* samples_base,
                                            std::ptrdiff_t stride_bytes,
                                            double* counts,
                                            int n_bins,
                                            int64_t n_samples,
                                            rmm::device_uvector<char>* workspace = nullptr);

CUVS_EXPORT void histogram_even_strided_i64(cudaStream_t stream,
                                            cuda::mr::device_resource_ref mr,
                                            const void* samples_base,
                                            std::ptrdiff_t stride_bytes,
                                            float* counts,
                                            int n_bins,
                                            int64_t n_samples,
                                            rmm::device_uvector<char>* workspace = nullptr);

CUVS_EXPORT void histogram_even_strided_i64(cudaStream_t stream,
                                            cuda::mr::device_resource_ref mr,
                                            const void* samples_base,
                                            std::ptrdiff_t stride_bytes,
                                            double* counts,
                                            int n_bins,
                                            int64_t n_samples,
                                            rmm::device_uvector<char>* workspace = nullptr);

template <typename SampleT, typename CounterT>
inline void histogram_even(cudaStream_t stream,
                           cuda::mr::device_resource_ref mr,
                           const SampleT* samples,
                           CounterT* counts,
                           int n_bins,
                           int64_t n_samples,
                           rmm::device_uvector<char>* workspace = nullptr)
{
  if constexpr (std::is_same_v<SampleT, uint32_t> || std::is_same_v<SampleT, int>) {
    // Negative int labels map to >= 2^31 > n_bins (since n_bins < INT_MAX), matching signed bounds.
    const auto* u32_samples = reinterpret_cast<const uint32_t*>(samples);
    if constexpr (std::is_same_v<CounterT, int> || std::is_same_v<CounterT, uint32_t>) {
      histogram_even_u32(
        stream, mr, u32_samples, reinterpret_cast<uint32_t*>(counts), n_bins, n_samples, workspace);
    } else if constexpr (std::is_same_v<CounterT, unsigned long long> ||
                         (std::is_integral_v<CounterT> && sizeof(CounterT) == 8)) {
      histogram_even_u32(stream,
                         mr,
                         u32_samples,
                         reinterpret_cast<unsigned long long*>(counts),
                         n_bins,
                         n_samples,
                         workspace);
    } else {
      histogram_even_u32(stream, mr, u32_samples, counts, n_bins, n_samples, workspace);
    }
  } else if constexpr (std::is_same_v<SampleT, int64_t>) {
    histogram_even_i64(stream, mr, samples, counts, n_bins, n_samples, workspace);
  } else {
    static_assert(std::is_same_v<SampleT, uint32_t>, "Unsupported SampleT for histogram_even");
  }
}

template <typename SampleT, typename CounterT>
inline void histogram_even_strided(cudaStream_t stream,
                                   cuda::mr::device_resource_ref mr,
                                   const void* samples_base,
                                   std::ptrdiff_t stride_bytes,
                                   CounterT* counts,
                                   int n_bins,
                                   int64_t n_samples,
                                   rmm::device_uvector<char>* workspace = nullptr)
{
  if constexpr (std::is_same_v<SampleT, uint32_t> || std::is_same_v<SampleT, int>) {
    histogram_even_strided_u32(
      stream, mr, samples_base, stride_bytes, counts, n_bins, n_samples, workspace);
  } else if constexpr (std::is_same_v<SampleT, int64_t>) {
    histogram_even_strided_i64(
      stream, mr, samples_base, stride_bytes, counts, n_bins, n_samples, workspace);
  } else {
    static_assert(std::is_same_v<SampleT, uint32_t>,
                  "Unsupported SampleT for histogram_even_strided");
  }
}

}  // namespace cuvs::core::detail
