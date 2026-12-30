/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "top_1_nn_double_kernels.hpp"
#include "top_1_nn_float_internal.hpp"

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
#include "detail/fused_distance_nn/simt_kernel.cuh"
#endif
#if !defined(__CUDA_ARCH__)
#include "detail/fused_distance_nn/helper_structs.cuh"
#endif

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

namespace cuvs::distance::detail {

namespace {

__global__ void top_1_nn_double_arch_probe_kernel() {}

template <int Veclen, int TileSize>
__launch_bounds__((TileSize == 16 ? 256 : 64), 2) __global__
  void top_1_nn_double_simt_kernel(void* min,
                                   const double* x,
                                   const double* y,
                                   const double* xn,
                                   const double* yn,
                                   int64_t m,
                                   int64_t n,
                                   int64_t k,
                                   int* mutex,
                                   uint8_t out_kind,
                                   uint8_t mode)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
  using P       = raft::linalg::KernelPolicy<double, Veclen, TileSize, 4, 4, TileSize, TileSize>;
  using DistOpT = ops::l2_or_cosine_distance_op<double, double, int64_t>;
  using KVPair  = raft::KeyValuePair<int64_t, double>;

  const auto simt_kind = out_kind == 0   ? SimtMinOutKind::Scalar
                         : out_kind == 1 ? SimtMinOutKind::KvpI32
                                         : SimtMinOutKind::KvpI64;
  const auto op_mode   = mode == 0   ? ops::l2_or_cosine_mode::l2
                         : mode == 1 ? ops::l2_or_cosine_mode::l2_sqrt
                                     : ops::l2_or_cosine_mode::cosine;

  DistOpT distance_op{op_mode};
  SimtUnifiedMinReduceOp<double> red_op{simt_kind};
  KVPMinReduceImpl<int64_t, double> pair_op{};
  raft::identity_op fin_op{};

  extern __shared__ char smem[];
  KVPair val[P::AccRowsPerTh];
#pragma unroll
  for (int i = 0; i < P::AccRowsPerTh; ++i) {
    val[i] = {0, DBL_MAX};
  }

  auto epilog_lambda = [n, pair_op, &val] __device__(double acc[P::AccRowsPerTh][P::AccColsPerTh],
                                                     double*,
                                                     double*,
                                                     int64_t gridStrideX,
                                                     int64_t gridStrideY) {
    const auto acccolid = threadIdx.x % P::AccThCols;
    const auto accrowid = threadIdx.x / P::AccThCols;
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
#pragma unroll
      for (int j = 0; j < P::AccColsPerTh; ++j) {
        auto tmpkey = acccolid + j * P::AccThCols + gridStrideX;
        KVPair tmp  = {tmpkey, acc[i][j]};
        if (tmpkey < n) {
          val[i] = pair_op(accrowid + i * P::AccThRows + gridStrideY, tmp, val[i]);
        }
      }
    }
  };

  auto rowEpilog_lambda = [m, mutex, min, pair_op, red_op, &val] __device__(int64_t gridStrideY) {
    const auto accrowid = threadIdx.x / P::AccThCols;
    const auto lid      = raft::laneId();
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
#pragma unroll
      for (int j = P::AccThCols / 2; j > 0; j >>= 1) {
        auto tmpkey   = raft::shfl(val[i].key, lid + j, P::AccThCols);
        auto tmpvalue = raft::shfl(val[i].value, lid + j, P::AccThCols);
        KVPair tmp    = {tmpkey, tmpvalue};
        val[i]        = pair_op(accrowid + i * P::AccThRows + gridStrideY, tmp, val[i]);
      }
    }
    updateReducedVal<P, void, int64_t, KVPair, SimtUnifiedMinReduceOp<double>>(
      mutex, min, val, red_op, m, gridStrideY);
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
      val[i] = {0, DBL_MAX};
    }
  };

  constexpr bool rowMajor = true;
  constexpr bool writeOut = false;
  PairwiseDistances<double,
                    double,
                    int64_t,
                    P,
                    DistOpT,
                    decltype(epilog_lambda),
                    raft::identity_op,
                    decltype(rowEpilog_lambda),
                    rowMajor,
                    writeOut>
    obj(x, y, m, n, k, smem, nullptr, xn, yn, distance_op, epilog_lambda, fin_op, rowEpilog_lambda);
  obj.run();
#endif
}

}  // namespace

bool top_1_nn_double_is_sm80_plus()
{
  cudaFuncAttributes attr{};
  const auto err =
    cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(top_1_nn_double_arch_probe_kernel));
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return attr.ptxVersion >= 80;
}

#if !defined(__CUDA_ARCH__)
template <typename DataT, int VecLen>
void launchCutlassFusedDistanceNN(const DataT*,
                                  const DataT*,
                                  const DataT*,
                                  const DataT*,
                                  int64_t,
                                  int64_t,
                                  int64_t,
                                  int64_t,
                                  int64_t,
                                  int64_t,
                                  void*,
                                  FusedNNOutputMode,
                                  int*,
                                  ops::l2_or_cosine_mode,
                                  cudaStream_t);

extern template void launchCutlassFusedDistanceNN<double, 1>(const double*,
                                                             const double*,
                                                             const double*,
                                                             const double*,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             void*,
                                                             FusedNNOutputMode,
                                                             int*,
                                                             ops::l2_or_cosine_mode,
                                                             cudaStream_t);
#endif

void launch_top_1_nn_double_cutlass(const double* x,
                                    const double* y,
                                    const double* xn,
                                    const double* yn,
                                    int64_t m,
                                    int64_t n,
                                    int64_t k,
                                    void* output,
                                    uint8_t out_kind,
                                    int* workspace,
                                    uint8_t mode,
                                    cudaStream_t stream)
{
#if !defined(__CUDA_ARCH__)
  const auto cutlass_mode = out_kind == 0   ? FusedNNOutputMode::kScalar
                            : out_kind == 1 ? FusedNNOutputMode::kKvpInt32
                                            : FusedNNOutputMode::kKvpInt64;
  const auto op_mode      = mode == 0   ? ops::l2_or_cosine_mode::l2
                            : mode == 1 ? ops::l2_or_cosine_mode::l2_sqrt
                                        : ops::l2_or_cosine_mode::cosine;
  launchCutlassFusedDistanceNN<double, 1>(
    x, y, xn, yn, m, n, k, k, k, n, output, cutlass_mode, workspace, op_mode, stream);
#endif
}

cudaError_t launch_top_1_nn_double_simt(void* output,
                                        const double* x,
                                        const double* y,
                                        const double* xn,
                                        const double* yn,
                                        int64_t m,
                                        int64_t n,
                                        int64_t k,
                                        int* workspace,
                                        uint8_t out_kind,
                                        uint8_t mode,
                                        int veclen,
                                        bool is_skinny,
                                        cudaStream_t stream)
{
#if !defined(__CUDA_ARCH__)
  auto run = [&](auto veclen_tag, auto tile_tag) -> cudaError_t {
    constexpr int V     = decltype(veclen_tag)::value;
    constexpr int T     = decltype(tile_tag)::value;
    using P             = raft::linalg::KernelPolicy<double, V, T, 4, 4, T, T>;
    constexpr auto smem = P::SmemSize + ((P::Mblk + P::Nblk) * sizeof(double));
    auto kernel         = top_1_nn_double_simt_kernel<V, T>;
    dim3 grid           = launchConfigGenerator<P>(m, n, smem, kernel);
    dim3 blk(P::Nthreads);
    kernel<<<grid, blk, smem, stream>>>(output, x, y, xn, yn, m, n, k, workspace, out_kind, mode);
    return cudaGetLastError();
  };
  if (veclen == 2) {
    if (is_skinny) {
      return run(std::integral_constant<int, 2>{}, std::integral_constant<int, 8>{});
    }
    return run(std::integral_constant<int, 2>{}, std::integral_constant<int, 16>{});
  }
  if (is_skinny) { return run(std::integral_constant<int, 1>{}, std::integral_constant<int, 8>{}); }
  return run(std::integral_constant<int, 1>{}, std::integral_constant<int, 16>{});
#else
  return cudaErrorNotSupported;
#endif
}

}  // namespace cuvs::distance::detail

namespace cuvs::distance::detail {

namespace {

using FloatKvpI32 = raft::KeyValuePair<int, float>;
using FloatKvpI64 = raft::KeyValuePair<int64_t, float>;

__global__ void top_1_nn_float_arch_probe_kernel() {}

__global__ void refine_distance_unified_float_kernel(const float* x,
                                                     const float* y,
                                                     const void* nearest,
                                                     void* distance,
                                                     int64_t m,
                                                     int64_t k,
                                                     bool sqrt,
                                                     uint8_t nearest_kind,
                                                     uint8_t out_kind)
{
  constexpr int kWarpSize = 32;
  const auto row =
    static_cast<int64_t>(blockIdx.x) * (blockDim.x / kWarpSize) + threadIdx.x / kWarpSize;
  if (row >= m) { return; }
  const int lane = threadIdx.x & (kWarpSize - 1);
  int64_t nn_idx = 0;
  switch (nearest_kind) {
    case 0: nn_idx = static_cast<const int*>(nearest)[row]; break;
    case 1: nn_idx = static_cast<const int64_t*>(nearest)[row]; break;
    case 2: nn_idx = static_cast<const FloatKvpI32*>(nearest)[row].key; break;
    case 3: nn_idx = static_cast<const FloatKvpI64*>(nearest)[row].key; break;
  }
  const float* xr = x + row * k;
  const float* yr = y + nn_idx * k;
  float acc       = 0.0f;
  for (int64_t j = lane; j < k; j += kWarpSize) {
    const float diff = xr[j] - yr[j];
    acc              = fmaf(diff, diff, acc);
  }
#pragma unroll
  for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
    acc += __shfl_xor_sync(0xffffffffu, acc, offset, kWarpSize);
  }
  if (lane == 0) {
    const float d = sqrt ? sqrtf(acc) : acc;
    switch (out_kind) {
      case 0: static_cast<float*>(distance)[row] = d; break;
      case 1: static_cast<FloatKvpI32*>(distance)[row].value = d; break;
      case 2: static_cast<FloatKvpI64*>(distance)[row].value = d; break;
    }
  }
}

template <int Veclen, bool IsSkinny>
__launch_bounds__((IsSkinny ? 64 : 256), 2) __global__
  void top_1_nn_float_simt_kernel(void* min,
                                  const float* x,
                                  const float* y,
                                  const float* xn,
                                  const float* yn,
                                  int64_t m,
                                  int64_t n,
                                  int64_t k,
                                  int* mutex,
                                  uint8_t out_kind,
                                  uint8_t mode)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 800)
  using P       = std::conditional_t<IsSkinny,
                                     raft::linalg::KernelPolicy<float, Veclen, 8, 4, 4, 8, 8>,
                                     raft::linalg::KernelPolicy<float, Veclen, 32, 4, 4, 16, 16>>;
  using DistOpT = ops::l2_or_cosine_distance_op<float, float, int64_t>;
  using KVPair  = raft::KeyValuePair<int64_t, float>;

  const auto simt_kind = out_kind == 0   ? SimtMinOutKind::Scalar
                         : out_kind == 1 ? SimtMinOutKind::KvpI32
                                         : SimtMinOutKind::KvpI64;
  const auto op_mode   = mode == 0   ? ops::l2_or_cosine_mode::l2
                         : mode == 1 ? ops::l2_or_cosine_mode::l2_sqrt
                                     : ops::l2_or_cosine_mode::cosine;

  DistOpT distance_op{op_mode};
  SimtUnifiedMinReduceOp<float> red_op{simt_kind};
  KVPMinReduceImpl<int64_t, float> pair_op{};
  raft::identity_op fin_op{};

  extern __shared__ char smem[];
  KVPair val[P::AccRowsPerTh];
#pragma unroll
  for (int i = 0; i < P::AccRowsPerTh; ++i) {
    val[i] = {0, FLT_MAX};
  }

  auto epilog_lambda = [n, pair_op, &val] __device__(float acc[P::AccRowsPerTh][P::AccColsPerTh],
                                                     float*,
                                                     float*,
                                                     int64_t gridStrideX,
                                                     int64_t gridStrideY) {
    const auto acccolid = threadIdx.x % P::AccThCols;
    const auto accrowid = threadIdx.x / P::AccThCols;
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
#pragma unroll
      for (int j = 0; j < P::AccColsPerTh; ++j) {
        auto tmpkey = acccolid + j * P::AccThCols + gridStrideX;
        KVPair tmp  = {tmpkey, acc[i][j]};
        if (tmpkey < n) {
          val[i] = pair_op(accrowid + i * P::AccThRows + gridStrideY, tmp, val[i]);
        }
      }
    }
  };

  auto rowEpilog_lambda = [m, mutex, min, pair_op, red_op, &val] __device__(int64_t gridStrideY) {
    const auto accrowid = threadIdx.x / P::AccThCols;
    const auto lid      = raft::laneId();
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
#pragma unroll
      for (int j = P::AccThCols / 2; j > 0; j >>= 1) {
        auto tmpkey   = raft::shfl(val[i].key, lid + j, P::AccThCols);
        auto tmpvalue = raft::shfl(val[i].value, lid + j, P::AccThCols);
        KVPair tmp    = {tmpkey, tmpvalue};
        val[i]        = pair_op(accrowid + i * P::AccThRows + gridStrideY, tmp, val[i]);
      }
    }
    updateReducedVal<P, void, int64_t, KVPair, SimtUnifiedMinReduceOp<float>>(
      mutex, min, val, red_op, m, gridStrideY);
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
      val[i] = {0, FLT_MAX};
    }
  };

  constexpr bool rowMajor = true;
  constexpr bool writeOut = false;
  PairwiseDistances<float,
                    float,
                    int64_t,
                    P,
                    DistOpT,
                    decltype(epilog_lambda),
                    raft::identity_op,
                    decltype(rowEpilog_lambda),
                    rowMajor,
                    writeOut>
    obj(x, y, m, n, k, smem, nullptr, xn, yn, distance_op, epilog_lambda, fin_op, rowEpilog_lambda);
  obj.run();
#endif
}

}  // namespace

bool top_1_nn_float_is_sm80_plus()
{
  cudaFuncAttributes attr{};
  const auto err =
    cudaFuncGetAttributes(&attr, reinterpret_cast<const void*>(top_1_nn_float_arch_probe_kernel));
  if (err != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return attr.ptxVersion >= 80;
}

cudaError_t launch_top_1_nn_float_refine_kernel(const float* x,
                                                const float* y,
                                                const void* nearest,
                                                void* distance,
                                                int64_t m,
                                                int64_t k,
                                                bool sqrt,
                                                uint8_t nearest_kind,
                                                uint8_t out_kind,
                                                cudaStream_t stream)
{
  if (m <= 0) { return cudaSuccess; }
  constexpr int kRowsPerBlock = 8;
  const unsigned blk          = static_cast<unsigned>((m + kRowsPerBlock - 1) / kRowsPerBlock);
  refine_distance_unified_float_kernel<<<blk, 32 * kRowsPerBlock, 0, stream>>>(
    x, y, nearest, distance, m, k, sqrt, nearest_kind, out_kind);
  return cudaGetLastError();
}

#if !defined(__CUDA_ARCH__)
template <typename DataT, int VecLen>
void launchCutlassFusedDistanceNN(const DataT*,
                                  const DataT*,
                                  const DataT*,
                                  const DataT*,
                                  int64_t,
                                  int64_t,
                                  int64_t,
                                  int64_t,
                                  int64_t,
                                  int64_t,
                                  void*,
                                  FusedNNOutputMode,
                                  int*,
                                  ops::l2_or_cosine_mode,
                                  cudaStream_t);

#define CUVS_EXTERN_CUTLASS_FUSED_NN_FLOAT(VecLen)                                         \
  extern template void launchCutlassFusedDistanceNN<float, VecLen>(const float*,           \
                                                                   const float*,           \
                                                                   const float*,           \
                                                                   const float*,           \
                                                                   int64_t,                \
                                                                   int64_t,                \
                                                                   int64_t,                \
                                                                   int64_t,                \
                                                                   int64_t,                \
                                                                   int64_t,                \
                                                                   void*,                  \
                                                                   FusedNNOutputMode,      \
                                                                   int*,                   \
                                                                   ops::l2_or_cosine_mode, \
                                                                   cudaStream_t)

CUVS_EXTERN_CUTLASS_FUSED_NN_FLOAT(1);
CUVS_EXTERN_CUTLASS_FUSED_NN_FLOAT(2);
CUVS_EXTERN_CUTLASS_FUSED_NN_FLOAT(4);
#undef CUVS_EXTERN_CUTLASS_FUSED_NN_FLOAT
#endif

void launch_top_1_nn_float_cutlass(const float* x,
                                   const float* y,
                                   const float* xn,
                                   const float* yn,
                                   int64_t m,
                                   int64_t n,
                                   int64_t k,
                                   void* output,
                                   uint8_t out_kind,
                                   int* workspace,
                                   uint8_t mode,
                                   int veclen,
                                   cudaStream_t stream)
{
#if !defined(__CUDA_ARCH__)
  const auto cutlass_mode = out_kind == 0   ? FusedNNOutputMode::kScalar
                            : out_kind == 1 ? FusedNNOutputMode::kKvpInt32
                                            : FusedNNOutputMode::kKvpInt64;
  const auto op_mode      = mode == 0   ? ops::l2_or_cosine_mode::l2
                            : mode == 1 ? ops::l2_or_cosine_mode::l2_sqrt
                                        : ops::l2_or_cosine_mode::cosine;
  if (veclen == 4) {
    launchCutlassFusedDistanceNN<float, 4>(
      x, y, xn, yn, m, n, k, k, k, n, output, cutlass_mode, workspace, op_mode, stream);
  } else if (veclen == 2) {
    launchCutlassFusedDistanceNN<float, 2>(
      x, y, xn, yn, m, n, k, k, k, n, output, cutlass_mode, workspace, op_mode, stream);
  } else {
    launchCutlassFusedDistanceNN<float, 1>(
      x, y, xn, yn, m, n, k, k, k, n, output, cutlass_mode, workspace, op_mode, stream);
  }
#endif
}

cudaError_t launch_top_1_nn_float_simt(void* output,
                                       const float* x,
                                       const float* y,
                                       const float* xn,
                                       const float* yn,
                                       int64_t m,
                                       int64_t n,
                                       int64_t k,
                                       int* workspace,
                                       uint8_t out_kind,
                                       uint8_t mode,
                                       int veclen,
                                       bool is_skinny,
                                       cudaStream_t stream)
{
#if !defined(__CUDA_ARCH__)
  auto run = [&](auto veclen_tag, auto skinny_tag) -> cudaError_t {
    constexpr int V     = decltype(veclen_tag)::value;
    constexpr bool S    = decltype(skinny_tag)::value;
    using P             = std::conditional_t<S,
                                             raft::linalg::KernelPolicy<float, V, 8, 4, 4, 8, 8>,
                                             raft::linalg::KernelPolicy<float, V, 32, 4, 4, 16, 16>>;
    constexpr auto smem = P::SmemSize + ((P::Mblk + P::Nblk) * sizeof(float));
    auto kernel         = top_1_nn_float_simt_kernel<V, S>;
    dim3 grid           = launchConfigGenerator<P>(m, n, smem, kernel);
    dim3 blk(P::Nthreads);
    kernel<<<grid, blk, smem, stream>>>(output, x, y, xn, yn, m, n, k, workspace, out_kind, mode);
    return cudaGetLastError();
  };
  if (veclen == 4) {
    if (is_skinny) { return run(std::integral_constant<int, 4>{}, std::true_type{}); }
    return run(std::integral_constant<int, 4>{}, std::false_type{});
  }
  if (veclen == 2) {
    if (is_skinny) { return run(std::integral_constant<int, 2>{}, std::true_type{}); }
    return run(std::integral_constant<int, 2>{}, std::false_type{});
  }
  if (is_skinny) { return run(std::integral_constant<int, 1>{}, std::true_type{}); }
  return run(std::integral_constant<int, 1>{}, std::false_type{});
#else
  return cudaErrorNotSupported;
#endif
}

}  // namespace cuvs::distance::detail
