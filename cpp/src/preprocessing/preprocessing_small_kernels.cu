/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "quantize/detail/binary_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuvs::preprocessing::quantize::binary::detail {
namespace {

constexpr uint32_t kWarpSize = 32;

template <class T>
__device__ __forceinline__ bool is_positive(const T& a)
{
  if constexpr (std::is_same_v<T, half>) {
    return __half2float(a) > 0.0f;
  } else {
    return a > T{0};
  }
}

template <class T>
__global__ void binary_quantization_kernel(const T* __restrict__ in_ptr,
                                           const uint32_t ldi,
                                           const T* __restrict__ threshold_ptr,
                                           const size_t dataset_size,
                                           const uint32_t dataset_dim,
                                           uint8_t* __restrict__ out_ptr,
                                           const uint32_t ldo)
{
  constexpr uint32_t bits_per_pack    = 8;
  constexpr uint32_t packs_per_ballot = kWarpSize / bits_per_pack;
  const uint32_t output_dim           = (dataset_dim + bits_per_pack - 1) / bits_per_pack;

  const size_t vector_id = size_t{blockIdx.x} * (blockDim.x / kWarpSize) + threadIdx.x / kWarpSize;
  if (vector_id >= dataset_size) { return; }

  const uint32_t lane_id = threadIdx.x % kWarpSize;
  for (uint32_t out_base = 0; out_base < output_dim; out_base += kWarpSize) {
    uint32_t lane_ballot = 0;
    for (uint32_t round = 0; round < bits_per_pack; ++round) {
      const uint32_t j = out_base * bits_per_pack + round * kWarpSize + lane_id;
      bool positive    = false;
      if (j < dataset_dim) {
        auto v = in_ptr[vector_id * ldi + j];
        if (threshold_ptr != nullptr) { v = v - threshold_ptr[j]; }
        positive = is_positive(v);
      }
      const uint32_t ballot = __ballot_sync(0xffffffffu, positive);
      if (round == lane_id / packs_per_ballot) { lane_ballot = ballot; }
    }
    const uint32_t out_j = out_base + lane_id;
    if (out_j < output_dim) {
      out_ptr[vector_id * ldo + out_j] =
        static_cast<uint8_t>(lane_ballot >> ((lane_id % packs_per_ballot) * bits_per_pack));
    }
  }
}

__global__ void mean_f16_in_f32_sum_kernel(float* __restrict__ result_ptr,
                                           const half* __restrict__ src_ptr,
                                           uint32_t ld,
                                           uint32_t dataset_dim,
                                           size_t dataset_size,
                                           size_t rows_per_cta)
{
  const uint32_t dim_i = threadIdx.x + blockIdx.x * blockDim.x;
  if (dim_i >= dataset_dim) { return; }

  const size_t start_row = static_cast<size_t>(blockIdx.y) * rows_per_cta;
  const size_t end_row   = std::min(start_row + rows_per_cta, dataset_size);
  if (start_row >= dataset_size) { return; }

  float sum = 0.0f;
  for (size_t r = start_row; r < end_row; ++r) {
    sum += __half2float(src_ptr[dim_i + r * ld]);
  }
  atomicAdd(result_ptr + dim_i, sum);
}

__global__ void mean_f16_in_f32_div_kernel(half* __restrict__ result_ptr,
                                           const float* __restrict__ src_ptr,
                                           uint32_t dataset_dim,
                                           size_t dataset_size)
{
  const uint32_t dim_i = threadIdx.x + blockIdx.x * blockDim.x;
  if (dim_i < dataset_dim) {
    result_ptr[dim_i] = __float2half(src_ptr[dim_i] / static_cast<float>(dataset_size));
  }
}

}  // namespace

template <typename T>
void launch_binary_quantization(const T* in_ptr,
                                uint32_t ldi,
                                const T* threshold_ptr,
                                size_t dataset_size,
                                uint32_t dataset_dim,
                                uint8_t* out_ptr,
                                uint32_t ldo,
                                cudaStream_t stream)
{
  if (dataset_size == 0 || dataset_dim == 0) { return; }
  constexpr uint32_t kBlockSize  = 256;
  constexpr uint32_t kVecsPerCta = kBlockSize / kWarpSize;
  const size_t grid              = (dataset_size + kVecsPerCta - 1) / kVecsPerCta;
  binary_quantization_kernel<T><<<static_cast<unsigned int>(grid), kBlockSize, 0, stream>>>(
    in_ptr, ldi, threshold_ptr, dataset_size, dataset_dim, out_ptr, ldo);
}

template void launch_binary_quantization<double>(
  const double*, uint32_t, const double*, size_t, uint32_t, uint8_t*, uint32_t, cudaStream_t);
template void launch_binary_quantization<float>(
  const float*, uint32_t, const float*, size_t, uint32_t, uint8_t*, uint32_t, cudaStream_t);
template void launch_binary_quantization<half>(
  const half*, uint32_t, const half*, size_t, uint32_t, uint8_t*, uint32_t, cudaStream_t);

void launch_col_mean_f16_in_f32(half* result_ptr,
                                float* accum_buf,
                                const half* src_ptr,
                                uint32_t ld,
                                uint32_t dataset_dim,
                                size_t dataset_size,
                                cudaStream_t stream)
{
  if (dataset_dim == 0 || dataset_size == 0) { return; }

  constexpr uint32_t kRowsPerCta = 2048;
  constexpr uint32_t kBlockSize  = 256;
  const dim3 grid(static_cast<unsigned int>((dataset_dim + kBlockSize - 1) / kBlockSize),
                  static_cast<unsigned int>((dataset_size + kRowsPerCta - 1) / kRowsPerCta));
  mean_f16_in_f32_sum_kernel<<<grid, kBlockSize, 0, stream>>>(
    accum_buf, src_ptr, ld, dataset_dim, dataset_size, kRowsPerCta);
  mean_f16_in_f32_div_kernel<<<grid.x, kBlockSize, 0, stream>>>(
    result_ptr, accum_buf, dataset_dim, dataset_size);
}

}  // namespace cuvs::preprocessing::quantize::binary::detail
