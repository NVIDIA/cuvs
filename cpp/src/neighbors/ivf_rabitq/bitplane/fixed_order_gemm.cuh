/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <algorithm>
#include <cstdint>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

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
          if constexpr (Compensated) {
            // explicit _rn intrinsics: the compiler must not contract these into FMAs
            const float p  = __fmul_rn(a[ii], b[jj]);
            const float ep = __fmaf_rn(a[ii], b[jj], -p);  // TwoProduct: p + ep == a b exactly
            const float s  = __fadd_rn(acc[ii][jj], p);    // TwoSum(acc, p) = (s, es)
            const float bv = __fsub_rn(s, acc[ii][jj]);
            const float es = __fadd_rn(__fsub_rn(acc[ii][jj], __fsub_rn(s, bv)), __fsub_rn(p, bv));
            acc[ii][jj]    = s;
            comp[ii][jj]   = __fadd_rn(comp[ii][jj], __fadd_rn(ep, es));
          } else {
            acc[ii][jj] = fmaf(a[ii], b[jj], acc[ii][jj]);
          }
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
        out[gi * ldo + gj] = Compensated ? __fadd_rn(acc[ii][jj], comp[ii][jj]) : acc[ii][jj];
      }
    }
  }
}

/** out [m, n] = x [m, k] * w [n, k]^T, all row-major, with the fixed reduction order above. */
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
  if (m == 0 || n == 0) { return; }
  auto stream = raft::resource::get_cuda_stream(res);
  dim3 grid(static_cast<unsigned>((n + 63) / 64), static_cast<unsigned>((m + 63) / 64));
  RAFT_EXPECTS(grid.y <= 65535u, "fixed_order_xwt: too many rows for one launch");
  fixed_order_xwt_kernel<Compensated>
    <<<grid, 256, 0, stream.get()>>>(x, ldx, w, ldw, out, ldo, m, n, k);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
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
