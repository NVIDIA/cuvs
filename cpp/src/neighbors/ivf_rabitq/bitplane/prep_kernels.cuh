/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"
#include "search_kernels.cuh"

#include <cub/block/block_reduce.cuh>

#include <cuda/std/limits>
#include <raft/core/detail/macros.hpp>

#include <cstdint>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

/**
 * The queries the scores use, zero-padded to the code dimension [n_queries, padded_dim]
 * (normalized for the cosine metric), and their squared norms in double precision. One warp per
 * query; every query on its own, so the result does not depend on the batch.
 */
RAFT_KERNEL prepare_queries_kernel(const float* __restrict__ queries,
                                   int64_t n_queries,
                                   uint32_t dim,
                                   uint32_t padded_dim,
                                   bool normalize,
                                   float* __restrict__ qs,
                                   double* __restrict__ qn2)
{
  const int lane        = threadIdx.x & 31;
  const int64_t warp0   = (blockIdx.x * int64_t{blockDim.x} + threadIdx.x) >> 5;
  const int64_t n_warps = (int64_t{gridDim.x} * blockDim.x) >> 5;
  for (int64_t q = warp0; q < n_queries; q += n_warps) {
    const float* x = queries + q * dim;
    float scale    = 1.0f;
    if (normalize) {
      double s = 0;
      for (uint32_t d = lane; d < dim; d += 32) {
        s += static_cast<double>(x[d]) * x[d];
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, o);
      }
      scale = s > 0 ? static_cast<float>(1.0 / sqrt(s)) : 0.0f;
    }
    double s2 = 0;
    float* y  = qs + q * padded_dim;
    for (uint32_t d = lane; d < padded_dim; d += 32) {
      const float v = d < dim ? x[d] * scale : 0.0f;
      y[d]          = v;
      s2 += static_cast<double>(v) * v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      s2 += __shfl_xor_sync(0xffffffffu, s2, o);
    }
    if (lane == 0) { qn2[q] = s2; }
  }
}

/**
 * Position of dimension `d` in the dim_perm order of an NB-bit level-0 scan (see unpack_level0):
 * a 32-bit word of level 0 holds 32 / NB dimensions; field k of its bytes j = 0..3 is dimension
 * (8 / NB) j + k, which the query holds at position 4 k + j of the word's positions.
 */
__device__ __forceinline__ auto dim_perm_position(uint32_t d, uint32_t nb) -> uint32_t
{
  const uint32_t dims   = 32 / nb;
  const uint32_t fields = 8 / nb;
  const uint32_t w0     = d / dims * dims;
  const uint32_t r      = d - w0;
  return w0 + 4 * (r % fields) + r / fields;
}

/**
 * Per query (one block): the int8 quantization q8 of the fp32 rotated query u in dim_perm order,
 * its scale sq = max|u| / 127 (rounded up), the exact bound qe >= |u - sq q8| (double precision,
 * rounded up), and the score thresholds of the radius.
 */
template <int BlockSize>
RAFT_KERNEL __launch_bounds__(BlockSize) quantize_queries_kernel(const float* __restrict__ u,
                                                                 const double* __restrict__ qn2,
                                                                 const float* __restrict__ radii,
                                                                 int64_t n_radii,
                                                                 uint32_t padded_dim,
                                                                 uint32_t level0_bits,
                                                                 bool l2,
                                                                 bool cosine,
                                                                 double eta,
                                                                 int8_t* __restrict__ q8,
                                                                 query_params* __restrict__ qp)
{
  using reduce_f = cub::BlockReduce<float, BlockSize>;
  using reduce_d = cub::BlockReduce<double, BlockSize>;
  __shared__ typename reduce_f::TempStorage tmp_f;
  __shared__ typename reduce_d::TempStorage tmp_d;
  __shared__ float s_sq;
  const int64_t q = blockIdx.x;
  const float* uq = u + q * padded_dim;
  float am        = 0.f;
  for (uint32_t d = threadIdx.x; d < padded_dim; d += BlockSize) {
    am = fmaxf(am, fabsf(uq[d]));
  }
  am = reduce_f(tmp_f).Reduce(am, [](float a, float b) { return fmaxf(a, b); });
  if (threadIdx.x == 0) { s_sq = am > 0.f ? __fmul_ru(am / 127.0f, 1.0f + 0x1p-20f) : 1.0f; }
  __syncthreads();
  const double sq = s_sq;
  double e2       = 0;
  for (uint32_t d = threadIdx.x; d < padded_dim; d += BlockSize) {
    const double v  = uq[d];
    const double qv = fmin(fmax(rint(v / sq), -127.0), 127.0);
    const double e  = v - sq * qv;
    e2 += e * e;
    q8[q * padded_dim + dim_perm_position(d, level0_bits)] = static_cast<int8_t>(qv);
  }
  e2 = reduce_d(tmp_d).Sum(e2);
  if (threadIdx.x == 0) {
    const float r = radii[n_radii == 1 ? 0 : q];
    // the score threshold t (score form, larger = closer): -r for squared L2, 1 - r for cosine, r
    // for the inner product. eta (range_search_params::eta, score units) moves the decision
    // thresholds outward, rounded inward (t_in up, t_reject down); the list probe stays at t.
    // With eta > 0, t - eta is also rounded up and t + eta down in binary64, from 1 - r rounded
    // the same way for cosine, so t_in >= t - eta and t_reject <= t + eta exactly (a nearest
    // rounding of t - eta onto a float below it would let in a lower bound below t - eta); at
    // eta = 0 they keep the nearest rounding, which gives t_strict and t_out
    const double t    = l2 ? -static_cast<double>(r) : cosine ? 1.0 - static_cast<double>(r) : r;
    const double t_up = cosine ? __dsub_ru(1.0, static_cast<double>(r)) : t;
    const double t_dn = cosine ? __dsub_rd(1.0, static_cast<double>(r)) : t;
    query_params p;
    p.t_strict = up(t);
    p.t_out    = down(t);
    p.t_in     = eta > 0 ? up(__dsub_ru(t_up, eta)) : up(t - eta);
    p.t_reject = eta > 0 ? down(__dadd_rd(t_dn, eta)) : down(t + eta);
    if (cosine && !(qn2[q] > 0)) {
      // a zero-norm query has no cosine: never in range, nothing probed
      p.t_in = p.t_out = p.t_strict = p.t_reject = cuda::std::numeric_limits<float>::infinity();
    }
    p.sq     = s_sq;
    p.qe     = up(sqrt(e2) * (1.0 + 1e-9) + 1e-30);
    p.qn     = up(sqrt(qn2[q]));
    p.radius = r;
    qp[q]    = p;
  }
}

/**
 * The certified probe rule: list L is probed for query q when an upper bound of the best score of
 * any row of L, from the centroid score and the list's largest residual norm R_L, reaches the
 * threshold (inner product / cosine: <c, q> + |q| R_L; squared L2: -(max(|q - c| - R_L, 0))^2).
 * No row within the radius is in a list it skips. Same mask layout as the shared probe plan.
 */
RAFT_KERNEL certified_probe_kernel(const float* __restrict__ cq,
                                   const double* __restrict__ qn2,
                                   const query_params* __restrict__ qp,
                                   const float* __restrict__ center_norms,
                                   const float* __restrict__ max_residual_norms,
                                   const uint32_t* __restrict__ list_sizes,
                                   float kappa,
                                   double gamma_dim,
                                   bool l2,
                                   int n_queries,
                                   int n_lists,
                                   uint32_t* __restrict__ probe_mask,
                                   int32_t* __restrict__ list_query_counts)
{
  const int list = blockIdx.x * 32 + threadIdx.x;
  const int q    = blockIdx.y * blockDim.y + threadIdx.y;
  bool probe     = false;
  if (q < n_queries && list < n_lists && list_sizes[list] > 0) {
    const query_params p = qp[q];
    const float rmax     = max_residual_norms[list];
    const pair_terms pt  = make_pair_terms(cq[static_cast<int64_t>(q) * n_lists + list],
                                          qn2[q],
                                          p.qn,
                                          center_norms[list],
                                          rmax,
                                          kappa,
                                          gamma_dim,
                                          l2);
    float reach;
    if (l2) {
      const float dist_lo = __fsqrt_rd(fmaxf(-pt.a_hi, 0.f));
      const float gap     = fmaxf(__fsub_rd(dist_lo, rmax), 0.f);
      reach               = -__fmul_rd(gap, gap);
    } else {
      reach = __fadd_ru(pt.a_hi, __fmul_ru(p.qn, rmax));
    }
    probe = __fadd_ru(reach, pt.slack) >= p.t_out;
    if (probe) { atomicAdd(list_query_counts + list, 1); }
  }
  const uint32_t bits = __ballot_sync(0xffffffffu, probe);
  if (threadIdx.x == 0 && q < n_queries) {
    probe_mask[static_cast<int64_t>(q) * ((n_lists + 31) / 32) + blockIdx.x] = bits;
  }
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
