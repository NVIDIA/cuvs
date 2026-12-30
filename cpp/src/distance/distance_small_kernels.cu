/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <raft/core/kvp.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

// Pre-Ampere SIMT kernel headers are only parsed on host and compute_75 (skipped on SM80+).
#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ < 800)
namespace cuvs::distance::detail {

namespace {

template <typename OutT>
__global__ void set_self_distances_zero_kernel(OutT* __restrict__ out,
                                               int64_t diagonal_size,
                                               int64_t ld)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < diagonal_size) { out[static_cast<std::size_t>(idx) * ld + idx] = OutT(0); }
}

}  // namespace

template <typename OutT>
void set_self_distances_zero(OutT* out,
                             int64_t diagonal_size,
                             int64_t leading_dimension,
                             cudaStream_t stream)
{
  if (diagonal_size <= 0) { return; }
  constexpr int kTpb = 256;
  const unsigned blk = static_cast<unsigned>((diagonal_size + kTpb - 1) / kTpb);
  set_self_distances_zero_kernel<OutT>
    <<<blk, kTpb, 0, stream>>>(out, diagonal_size, leading_dimension);
}

template void set_self_distances_zero<float>(float*, int64_t, int64_t, cudaStream_t);
template void set_self_distances_zero<double>(double*, int64_t, int64_t, cudaStream_t);

}  // namespace cuvs::distance::detail

namespace cuvs::distance::kernels::detail {

namespace {

template <typename math_t>
__device__ __forceinline__ math_t pow_int_exponent(math_t base, int exponent)
{
  math_t r = pow(base, static_cast<math_t>(exponent));
  if ((exponent & 1) && signbit(base) && !signbit(r) && !isnan(r)) { r = -r; }
  return r;
}

template <typename math_t>
__global__ void polynomial_kernel_nopad(
  math_t* inout, std::size_t len, int exponent, math_t gain, math_t offset)
{
  for (std::size_t tid = threadIdx.x + static_cast<std::size_t>(blockIdx.x) * blockDim.x; tid < len;
       tid += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    inout[tid] = pow_int_exponent(gain * inout[tid] + offset, exponent);
  }
}

template <typename math_t>
__global__ void polynomial_kernel(
  math_t* inout, int ld, int rows, int cols, int exponent, math_t gain, math_t offset)
{
  for (std::size_t tidy = threadIdx.y + static_cast<std::size_t>(blockIdx.y) * blockDim.y;
       tidy < static_cast<std::size_t>(cols);
       tidy += static_cast<std::size_t>(blockDim.y) * gridDim.y) {
    for (std::size_t tidx = threadIdx.x + static_cast<std::size_t>(blockIdx.x) * blockDim.x;
         tidx < static_cast<std::size_t>(rows);
         tidx += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
      inout[tidx + tidy * ld] = pow_int_exponent(gain * inout[tidx + tidy * ld] + offset, exponent);
    }
  }
}

template <typename math_t>
__global__ void tanh_kernel_nopad(math_t* inout, std::size_t len, math_t gain, math_t offset)
{
  for (std::size_t tid = threadIdx.x + static_cast<std::size_t>(blockIdx.x) * blockDim.x; tid < len;
       tid += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    inout[tid] = tanh(gain * inout[tid] + offset);
  }
}

template <typename math_t>
__global__ void tanh_kernel(math_t* inout, int ld, int rows, int cols, math_t gain, math_t offset)
{
  for (std::size_t tidy = threadIdx.y + static_cast<std::size_t>(blockIdx.y) * blockDim.y;
       tidy < static_cast<std::size_t>(cols);
       tidy += static_cast<std::size_t>(blockDim.y) * gridDim.y) {
    for (std::size_t tidx = threadIdx.x + static_cast<std::size_t>(blockIdx.x) * blockDim.x;
         tidx < static_cast<std::size_t>(rows);
         tidx += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
      inout[tidx + tidy * ld] = tanh(gain * inout[tidx + tidy * ld] + offset);
    }
  }
}

template <typename math_t>
__global__ void rbf_kernel_expanded(math_t* inout,
                                    int ld,
                                    int rows,
                                    int cols,
                                    const math_t* norm_x,
                                    const math_t* norm_y,
                                    math_t gain)
{
  for (std::size_t tidy = threadIdx.y + static_cast<std::size_t>(blockIdx.y) * blockDim.y;
       tidy < static_cast<std::size_t>(cols);
       tidy += static_cast<std::size_t>(blockDim.y) * gridDim.y) {
    math_t norm_y_val = norm_y[tidy];
    for (std::size_t tidx = threadIdx.x + static_cast<std::size_t>(blockIdx.x) * blockDim.x;
         tidx < static_cast<std::size_t>(rows);
         tidx += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
      inout[tidx + tidy * ld] =
        exp(-gain * (norm_x[tidx] + norm_y_val - inout[tidx + tidy * ld] * 2));
    }
  }
}

inline void launch_config_2d(int n1, int n2, dim3& grid_shape, dim3& block_shape)
{
  block_shape            = dim3(32, 4);
  const int num_blocks_x = (n1 + 31) / 32;
  const int raw_y        = (n2 + 31) / 32;
  const int num_blocks_y = raw_y < ((1 << 16) - 1) ? raw_y : ((1 << 16) - 1);
  grid_shape             = dim3(num_blocks_x, num_blocks_y);
}

}  // namespace

template <typename math_t>
void apply_polynomial_kernel(math_t* inout,
                             int ld,
                             int rows,
                             int cols,
                             int exponent,
                             math_t gain,
                             math_t offset,
                             bool is_row_major,
                             cudaStream_t stream)
{
  if (rows <= 0 || cols <= 0) { return; }
  const int n_minor = is_row_major ? cols : rows;
  if (ld == n_minor) {
    const std::size_t len = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t blk = (len + 127) / 128;
    polynomial_kernel_nopad<math_t>
      <<<static_cast<unsigned>(blk), 128, 0, stream>>>(inout, len, exponent, gain, offset);
  } else {
    const int n1 = is_row_major ? cols : rows;
    const int n2 = is_row_major ? rows : cols;
    dim3 grid_shape, block_shape;
    launch_config_2d(n1, n2, grid_shape, block_shape);
    polynomial_kernel<math_t>
      <<<grid_shape, block_shape, 0, stream>>>(inout, ld, n1, n2, exponent, gain, offset);
  }
}

template <typename math_t>
void apply_tanh_kernel(math_t* inout,
                       int ld,
                       int rows,
                       int cols,
                       math_t gain,
                       math_t offset,
                       bool is_row_major,
                       cudaStream_t stream)
{
  if (rows <= 0 || cols <= 0) { return; }
  const int n_minor = is_row_major ? cols : rows;
  if (ld == n_minor) {
    const std::size_t len = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const std::size_t blk = (len + 127) / 128;
    tanh_kernel_nopad<math_t>
      <<<static_cast<unsigned>(blk), 128, 0, stream>>>(inout, len, gain, offset);
  } else {
    const int n1 = is_row_major ? cols : rows;
    const int n2 = is_row_major ? rows : cols;
    dim3 grid_shape, block_shape;
    launch_config_2d(n1, n2, grid_shape, block_shape);
    tanh_kernel<math_t><<<grid_shape, block_shape, 0, stream>>>(inout, ld, n1, n2, gain, offset);
  }
}

template <typename math_t>
void apply_rbf_kernel_expanded(math_t* inout,
                               int ld,
                               int rows,
                               int cols,
                               const math_t* norm_x1,
                               const math_t* norm_x2,
                               math_t gain,
                               bool is_row_major,
                               cudaStream_t stream)
{
  if (rows <= 0 || cols <= 0) { return; }
  const int n1          = is_row_major ? cols : rows;
  const int n2          = is_row_major ? rows : cols;
  const math_t* norm_n1 = is_row_major ? norm_x2 : norm_x1;
  const math_t* norm_n2 = is_row_major ? norm_x1 : norm_x2;
  dim3 grid_shape, block_shape;
  launch_config_2d(n1, n2, grid_shape, block_shape);
  rbf_kernel_expanded<math_t>
    <<<grid_shape, block_shape, 0, stream>>>(inout, ld, n1, n2, norm_n1, norm_n2, gain);
}

template void apply_polynomial_kernel<float>(
  float*, int, int, int, int, float, float, bool, cudaStream_t);
template void apply_polynomial_kernel<double>(
  double*, int, int, int, int, double, double, bool, cudaStream_t);

template void apply_tanh_kernel<float>(float*, int, int, int, float, float, bool, cudaStream_t);
template void apply_tanh_kernel<double>(double*, int, int, int, double, double, bool, cudaStream_t);

template void apply_rbf_kernel_expanded<float>(
  float*, int, int, int, const float*, const float*, float, bool, cudaStream_t);
template void apply_rbf_kernel_expanded<double>(
  double*, int, int, int, const double*, const double*, double, bool, cudaStream_t);

}  // namespace cuvs::distance::kernels::detail
