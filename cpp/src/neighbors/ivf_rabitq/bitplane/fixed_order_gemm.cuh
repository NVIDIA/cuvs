/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <cuda_pipeline.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

/**
 * One step k of an output of the fixed-order products: acc (+ comp) += a * b. Every kernel below
 * applies exactly this sequence of operations for k = 0, 1, ..., so they agree bit for bit.
 */
template <bool Compensated>
__device__ __forceinline__ void fixed_order_step(float& acc, float& comp, float a, float b)
{
  if constexpr (Compensated) {
    // explicit _rn intrinsics: the compiler must not contract these into FMAs
    const float p  = __fmul_rn(a, b);
    const float ep = __fmaf_rn(a, b, -p);  // TwoProduct: p + ep == a b exactly
    const float s  = __fadd_rn(acc, p);    // TwoSum(acc, p) = (s, es)
    const float bv = __fsub_rn(s, acc);
    const float es = __fadd_rn(__fsub_rn(acc, __fsub_rn(s, bv)), __fsub_rn(p, bv));
    acc            = s;
    comp           = __fadd_rn(comp, __fadd_rn(ep, es));
  } else {
    acc = fmaf(a, b, acc);
  }
}

/** An output of the fixed-order products after its last step (every kernel below ends with it). */
template <bool Compensated>
__device__ __forceinline__ auto fixed_order_result(float acc, float comp) -> float
{
  return Compensated ? __fadd_rn(acc, comp) : acc;
}

/**
 * out[i][j] = sum_k x[i][k] * w[j][k] in fp32, every output accumulated in increasing k.
 *
 * The reduction order of an output element depends only on k, never on the matrix shapes or on
 * where the element falls in the grid, so a row's result does not depend on the batch it is
 * computed in (unlike a cuBLAS GEMM, whose algorithm, and so rounding, can change with the shape).
 * Register-tiled: 64 x 64 outputs per block, 4 x 4 per thread, k in steps of 16.
 *
 * With `Compensated`, each output is the compensated dot product Dot2 of Ogita, Rump and Oishi
 * ("Accurate sum and dot product", SIAM J. Sci. Comput. 26(6), 2005): the error-free
 * transformations TwoProduct (by fma) and TwoSum carry the rounding error of every step, so the
 * result is as accurate as if computed in twice the working precision:
 * |out - exact| <= u |exact| + gamma_k^2 sum_k |x w|.
 */
template <bool Compensated, int BM = 64, int BN = 64, int BK = 16>
RAFT_KERNEL __launch_bounds__(256) fixed_order_xwt_kernel(const float* __restrict__ x,
                                                          int64_t ldx,
                                                          const float* __restrict__ w,
                                                          int64_t ldw,
                                                          float* __restrict__ out,
                                                          int64_t ldo,
                                                          int64_t m,
                                                          int64_t n,
                                                          int64_t k)
{
  __shared__ float xs[BK][BM + 4];
  __shared__ float ws[BK][BN + 4];
  const int tx     = threadIdx.x % 16;
  const int ty     = threadIdx.x / 16;
  const int64_t i0 = static_cast<int64_t>(blockIdx.y) * BM;
  const int64_t j0 = static_cast<int64_t>(blockIdx.x) * BN;
  float acc[4][4]  = {};
  float comp[4][4] = {};
  for (int64_t k0 = 0; k0 < k; k0 += BK) {
    for (int e = threadIdx.x; e < BM * BK; e += 256) {
      const int r      = e / BK;
      const int c      = e % BK;
      const int64_t gi = i0 + r;
      const int64_t gk = k0 + c;
      xs[c][r]         = (gi < m && gk < k) ? x[gi * ldx + gk] : 0.0f;
    }
    for (int e = threadIdx.x; e < BN * BK; e += 256) {
      const int r      = e / BK;
      const int c      = e % BK;
      const int64_t gj = j0 + r;
      const int64_t gk = k0 + c;
      ws[c][r]         = (gj < n && gk < k) ? w[gj * ldw + gk] : 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK; kk++) {
      float a[4], b[4];
#pragma unroll
      for (int t = 0; t < 4; t++) {
        a[t] = xs[kk][ty * 4 + t];
        b[t] = ws[kk][tx * 4 + t];
      }
#pragma unroll
      for (int ii = 0; ii < 4; ii++) {
#pragma unroll
        for (int jj = 0; jj < 4; jj++) {
          fixed_order_step<Compensated>(acc[ii][jj], comp[ii][jj], a[ii], b[jj]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int ii = 0; ii < 4; ii++) {
    const int64_t gi = i0 + ty * 4 + ii;
    if (gi >= m) { continue; }
#pragma unroll
    for (int jj = 0; jj < 4; jj++) {
      const int64_t gj = j0 + tx * 4 + jj;
      if (gj < n) {
        out[gi * ldo + gj] = fixed_order_result<Compensated>(acc[ii][jj], comp[ii][jj]);
      }
    }
  }
}

/** Threads per block of the skinny kernel: one output column each. */
constexpr int kSkinnyThreads = 64;
/** Rows of x per block of the skinny kernel (at most). */
constexpr int kSkinnyRows = 8;

/**
 * The same products for few rows of x (a batch of queries): one thread per (output column, group
 * of up to Q rows), the Q rows staged in shared memory, k in increasing order through
 * fixed_order_step, so every output equals fixed_order_xwt_kernel's bit for bit. The 64 x 64 tiles
 * of that kernel leave most of the GPU idle for a few rows (two blocks for one query at
 * k = n = 128); this kernel has ceil(n / 64) * ceil(m / Q) blocks of 64 threads, and each thread
 * reads its own row of w once per group of Q rows.
 */
template <bool Compensated, int Q>
RAFT_KERNEL __launch_bounds__(kSkinnyThreads)
  fixed_order_xwt_skinny_kernel(const float* __restrict__ x,
                                int64_t ldx,
                                const float* __restrict__ w,
                                int64_t ldw,
                                float* __restrict__ out,
                                int64_t ldo,
                                int64_t m,
                                int64_t n,
                                int64_t k)
{
  extern __shared__ float xs[];  // [Q][k]
  const int64_t i0 = static_cast<int64_t>(blockIdx.y) * Q;
  const int rows   = static_cast<int>(min(static_cast<int64_t>(Q), m - i0));
  for (int64_t e = threadIdx.x; e < Q * k; e += kSkinnyThreads) {
    const int64_t r = e / k;
    xs[e]           = r < rows ? x[(i0 + r) * ldx + (e - r * k)] : 0.0f;
  }
  __syncthreads();
  const int64_t j = static_cast<int64_t>(blockIdx.x) * kSkinnyThreads + threadIdx.x;
  if (j >= n) { return; }
  const float* wj = w + j * ldw;
  float acc[Q]    = {};
  float comp[Q]   = {};
#pragma unroll 4
  for (int64_t kk = 0; kk < k; kk++) {
    const float b = __ldg(wj + kk);
#pragma unroll
    for (int r = 0; r < Q; r++) {
      fixed_order_step<Compensated>(acc[r], comp[r], xs[r * k + kk], b);
    }
  }
#pragma unroll
  for (int r = 0; r < Q; r++) {
    if (r < rows) { out[(i0 + r) * ldo + j] = fixed_order_result<Compensated>(acc[r], comp[r]); }
  }
}

/**
 * Whether the skinny kernel is used for an [m, k] x [n, k]^T product: when the 64 x 64 tiles
 * would give fewer blocks than `min_tiles` (default: a small GPU's SM count), and the rows of a
 * block fit the default shared memory. Both kernels give the same result.
 */
inline auto use_skinny_xwt(int64_t m, int64_t n, int64_t k, int64_t min_tiles = 64) -> bool
{
  const int64_t tiles = ((n + 63) / 64) * ((m + 63) / 64);
  return tiles < min_tiles && k * kSkinnyRows * int64_t{sizeof(float)} <= 48 * 1024;
}

template <bool Compensated, int Q>
void launch_skinny_xwt(raft::resources const& res,
                       const float* x,
                       int64_t ldx,
                       const float* w,
                       int64_t ldw,
                       float* out,
                       int64_t ldo,
                       int64_t m,
                       int64_t n,
                       int64_t k)
{
  auto stream = raft::resource::get_cuda_stream(res);
  dim3 grid(static_cast<unsigned>((n + kSkinnyThreads - 1) / kSkinnyThreads),
            static_cast<unsigned>((m + Q - 1) / Q));
  RAFT_EXPECTS(grid.y <= 65535u, "fixed_order_xwt: too many rows for one launch");
  const size_t smem = static_cast<size_t>(Q) * k * sizeof(float);
  fixed_order_xwt_skinny_kernel<Compensated, Q>
    <<<grid, kSkinnyThreads, smem, stream.get()>>>(x, ldx, w, ldw, out, ldo, m, n, k);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/**
 * The skinny form of fixed_order_xwt (any m; meant for few rows): the same result as the tiled
 * kernel, bit for bit.
 */
template <bool Compensated>
void fixed_order_xwt_skinny(raft::resources const& res,
                            const float* x,
                            int64_t ldx,
                            const float* w,
                            int64_t ldw,
                            float* out,
                            int64_t ldo,
                            int64_t m,
                            int64_t n,
                            int64_t k)
{
  if (m == 0 || n == 0) { return; }
  RAFT_EXPECTS(k * kSkinnyRows * int64_t{sizeof(float)} <= 48 * 1024,
               "fixed_order_xwt: k too large for the skinny kernel");
  if (m == 1) {
    launch_skinny_xwt<Compensated, 1>(res, x, ldx, w, ldw, out, ldo, m, n, k);
  } else if (m <= 2) {
    launch_skinny_xwt<Compensated, 2>(res, x, ldx, w, ldw, out, ldo, m, n, k);
  } else if (m <= 4) {
    launch_skinny_xwt<Compensated, 4>(res, x, ldx, w, ldw, out, ldo, m, n, k);
  } else {
    launch_skinny_xwt<Compensated, kSkinnyRows>(res, x, ldx, w, ldw, out, ldo, m, n, k);
  }
}

/** Outputs per block of the one-row kernel (one warp computes them, a lane each). */
constexpr int kRowOutputs = 32;
/** Threads per block of the one-row kernel: every warp stages, the first one also computes. */
constexpr int kRowThreads = 128;
/** Columns of w (and x) per stage of the one-row kernel. */
constexpr int kRowChunk = 128;
/** Shared-memory floats of one stage: x's columns, then kRowOutputs rows of w (one pad float). */
constexpr int kRowStage = kRowChunk + kRowOutputs * (kRowChunk + 1);

/**
 * The same products for one row of x (one query): lane r of the first warp of block b computes
 * output j = b * kRowOutputs + r through fixed_order_step for k = 0, 1, ..., K - 1, in that order,
 * across the stages, and ends with fixed_order_result, so every output equals the skinny and tiled
 * kernels' bit for bit (the operands are the same floats, copied to shared memory unchanged).
 *
 * Only the loads differ: the skinny kernel at one row has a thread walk its own row of w (32 rows
 * per warp per step, few loads in flight; 4% occupancy for one query), while here all the block's
 * threads stage kRowChunk columns of the block's rows of w, coalesced and asynchronously (two
 * stages in flight), while the first warp runs the previous stage's steps.
 */
template <bool Compensated>
RAFT_KERNEL __launch_bounds__(kRowThreads) fixed_order_xwt_row_kernel(const float* __restrict__ x,
                                                                      const float* __restrict__ w,
                                                                      int64_t ldw,
                                                                      float* __restrict__ out,
                                                                      int64_t n,
                                                                      int64_t k)
{
  __shared__ float stage_buf[2][kRowStage];
  const int64_t j0  = static_cast<int64_t>(blockIdx.x) * kRowOutputs;
  const int rows    = static_cast<int>(min(static_cast<int64_t>(kRowOutputs), n - j0));
  const int64_t nch = (k + kRowChunk - 1) / kRowChunk;
  auto stage        = [&](int64_t c) {
    float* s         = stage_buf[c % 2];
    const int64_t k0 = c * kRowChunk;
    const int cols   = static_cast<int>(min(static_cast<int64_t>(kRowChunk), k - k0));
    for (int e = threadIdx.x; e < cols; e += kRowThreads) {
      __pipeline_memcpy_async(s + e, x + k0 + e, sizeof(float));
    }
    for (int e = threadIdx.x; e < rows * cols; e += kRowThreads) {
      const int r  = e / cols;
      const int c2 = e - r * cols;
      __pipeline_memcpy_async(
        s + kRowChunk + r * (kRowChunk + 1) + c2, w + (j0 + r) * ldw + k0 + c2, sizeof(float));
    }
    __pipeline_commit();
  };
  float acc  = 0.0f;
  float comp = 0.0f;
  if (nch > 0) { stage(0); }
  for (int64_t c = 0; c < nch; c++) {
    if (c + 1 < nch) {
      stage(c + 1);
      __pipeline_wait_prior(1);  // stage c has landed (c + 1 may be in flight)
    } else {
      __pipeline_wait_prior(0);
    }
    __syncthreads();
    if (threadIdx.x < rows) {
      const float* s     = stage_buf[c % 2];
      const float* wr    = s + kRowChunk + threadIdx.x * (kRowChunk + 1);  // banks: lane + kk
      const int64_t cols = min(static_cast<int64_t>(kRowChunk), k - c * kRowChunk);
#pragma unroll 8
      for (int64_t kk = 0; kk < cols; kk++) {
        fixed_order_step<Compensated>(acc, comp, s[kk], wr[kk]);
      }
    }
    __syncthreads();  // the next iteration stages into this buffer
  }
  if (threadIdx.x < rows) { out[j0 + threadIdx.x] = fixed_order_result<Compensated>(acc, comp); }
}

/**
 * The one-row form of fixed_order_xwt (x [1, k]): the same result as the skinny and tiled kernels,
 * bit for bit, for any k.
 */
template <bool Compensated>
void fixed_order_xwt_row(raft::resources const& res,
                         const float* x,
                         const float* w,
                         int64_t ldw,
                         float* out,
                         int64_t n,
                         int64_t k)
{
  if (n == 0) { return; }
  auto stream        = raft::resource::get_cuda_stream(res);
  const int64_t grid = (n + kRowOutputs - 1) / kRowOutputs;
  RAFT_EXPECTS(grid <= int64_t{std::numeric_limits<int32_t>::max()},
               "fixed_order_xwt: too many outputs for one launch");
  fixed_order_xwt_row_kernel<Compensated>
    <<<static_cast<unsigned>(grid), kRowThreads, 0, stream.get()>>>(x, w, ldw, out, n, k);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** The tiled form of fixed_order_xwt (64 x 64 outputs per block). */
template <bool Compensated>
void fixed_order_xwt_tiled(raft::resources const& res,
                           const float* x,
                           int64_t ldx,
                           const float* w,
                           int64_t ldw,
                           float* out,
                           int64_t ldo,
                           int64_t m,
                           int64_t n,
                           int64_t k)
{
  if (m == 0 || n == 0) { return; }
  auto stream = raft::resource::get_cuda_stream(res);
  dim3 grid(static_cast<unsigned>((n + 63) / 64), static_cast<unsigned>((m + 63) / 64));
  RAFT_EXPECTS(grid.y <= 65535u, "fixed_order_xwt: too many rows for one launch");
  fixed_order_xwt_kernel<Compensated>
    <<<grid, 256, 0, stream.get()>>>(x, ldx, w, ldw, out, ldo, m, n, k);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/**
 * out [m, n] = x [m, k] * w [n, k]^T, all row-major, with the fixed reduction order above: the
 * one-row kernel for a single row, the skinny kernel for few rows, the tiled one otherwise (the
 * same result in every case, so a row's output does not depend on the batch it is computed in).
 */
template <bool Compensated>
void fixed_order_xwt(raft::resources const& res,
                     const float* x,
                     int64_t ldx,
                     const float* w,
                     int64_t ldw,
                     float* out,
                     int64_t ldo,
                     int64_t m,
                     int64_t n,
                     int64_t k)
{
  if (m == 1) {
    fixed_order_xwt_row<Compensated>(res, x, w, ldw, out, n, k);
  } else if (use_skinny_xwt(m, n, k)) {
    fixed_order_xwt_skinny<Compensated>(res, x, ldx, w, ldw, out, ldo, m, n, k);
  } else {
    fixed_order_xwt_tiled<Compensated>(res, x, ldx, w, ldw, out, ldo, m, n, k);
  }
}

/** fixed_order_xwt in chunks of rows that fit a launch. */
template <bool Compensated>
void fixed_order_xwt_rows(raft::resources const& res,
                          const float* x,
                          int64_t ldx,
                          const float* w,
                          int64_t ldw,
                          float* out,
                          int64_t ldo,
                          int64_t m,
                          int64_t n,
                          int64_t k)
{
  constexpr int64_t kMaxRows = int64_t{65535} * 64;
  for (int64_t first = 0; first < m; first += kMaxRows) {
    const int64_t count = std::min(kMaxRows, m - first);
    fixed_order_xwt<Compensated>(
      res, x + first * ldx, ldx, w, ldw, out + first * ldo, ldo, count, n, k);
  }
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
