/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../detail/range/pair_sink.cuh"
#include "../../detail/range/sample_filter.cuh"
#include "codes.cuh"
#include "common.cuh"

#include <cuda_fp16.h>
#include <raft/core/detail/macros.hpp>

#include <cuda/std/limits>

#include <cstdint>

/*
 * Kernels of the bit-plane range search (see common.cuh for the score form). Every code-level
 * decision uses directed rounding (__f*_ru / __f*_rd) so that the computed ends of a pair's
 * interval bound the exact ones, and integer dot products are exact, so every kernel that scores
 * a (row, query) pair at a given level makes the same decision (they share `decide`).
 *
 * Pair keys are (query << 32) | position, positions being list-major row ranks.
 */

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

using key_t = unsigned long long;

/** Per-query constants of a batch. */
struct query_params {
  float t_in;    ///< score threshold for "in" decisions (rounded up)
  float t_out;   ///< score threshold for "out" decisions (rounded down)
  float sq;      ///< scale of the int8 query
  float qe;      ///< bound on |P q - sq q8| (quantization, plus the rounding of the rotation)
  float qn;      ///< upper bound on |q| (the query the scores use)
  float radius;  ///< the query's radius (distance form)
};

/** Per-(query, list) terms of a code-level estimate. */
struct pair_terms {
  float a_hi, a_lo;  ///< bounds on A(q, c): <c, q>, or -|q - c|^2 for squared L2
  float uq;          ///< upper bound on |q - c|
  float slack;       ///< bound on the floating-point error of the rotation
};

/**
 * Per-query buffers of pair keys between two levels: query q's keys at
 * `keys[q * per_query, q * per_query + per_query)`, its count at `counts[q]`. Counts are 64-bit
 * (they never wrap) and count every key, kept or not; keys past `per_query` are dropped and mark
 * their query incomplete, with the capacity that keeps them (the key's slot + 1, so the largest
 * mark is the final count). One query's pairs never take another's room.
 */
struct key_sink {
  key_t* keys                = nullptr;
  unsigned long long* counts = nullptr;
  uint32_t per_query         = 0;
};

/**
 * The same buffers read as one flat list: `offsets` [n_queries + 1] is the exclusive scan of
 * min(count, per_query), so pair `w` in [0, offsets[n_queries]) is key `w - offsets[q]` of the
 * query q with offsets[q] <= w < offsets[q + 1].
 */
struct key_source {
  const key_t* keys      = nullptr;
  const int64_t* offsets = nullptr;
  uint32_t per_query     = 0;
  uint32_t n_queries     = 0;
};

__device__ inline auto key_count(const key_source& s) -> int64_t { return s.offsets[s.n_queries]; }

__device__ inline auto key_at(const key_source& s, int64_t w) -> key_t
{
  uint32_t lo = 0, hi = s.n_queries;  // the last q with offsets[q] <= w
  while (hi - lo > 1) {
    const uint32_t mid = (lo + hi) >> 1;
    if (s.offsets[mid] <= w) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return s.keys[static_cast<int64_t>(lo) * s.per_query + (w - s.offsets[lo])];
}

/**
 * The output pair sink of a batch: the range-search sink of the whole call, with the batch's
 * first query (pair keys and the batch's arrays use query indices within the batch).
 */
struct accept_sink {
  cuvs::neighbors::detail::range::pair_sink_view v;
  uint32_t q0 = 0;
  __device__ void push(uint32_t q, int64_t id, float d) const { v.push(q0 + q, id, d); }
  /** Query q lost keys; `need` is the per-query buffer capacity that keeps them. */
  __device__ void mark_incomplete(uint32_t q, unsigned long long need) const
  {
    v.mark_incomplete(q0 + q, need);
  }
};

__device__ inline auto up(double x) -> float { return __double2float_ru(x); }
__device__ inline auto down(double x) -> float { return __double2float_rd(x); }

/**
 * Bounds of the per-(query, list) terms from the fp32 centroid score cq = fl(<q, c>) (a fixed-order
 * fp32 dot product of length `dim`: |fl - exact| <= gamma_dim |q| |c|).
 */
__device__ inline auto make_pair_terms(
  float cq, double qn2, float qn, float cn, float rmax, float kappa, double gamma_dim, bool l2)
  -> pair_terms
{
  const double cnd   = cn;
  const double m     = gamma_dim * static_cast<double>(qn) * cnd * 1.0001 + 1e-30;
  const double c_hi  = static_cast<double>(cq) + m;
  const double c_lo  = static_cast<double>(cq) - m;
  const double cn_lo = cnd * (1.0 - 0x1p-23);
  const double d2_hi = (qn2 - 2.0 * c_lo + cnd * cnd) * (1.0 + 1e-12);
  const double d2_lo = fmax(qn2 - 2.0 * c_hi + cn_lo * cn_lo, 0.0) * (1.0 - 1e-12);
  pair_terms p;
  p.uq = up(sqrt(fmax(d2_hi, 0.0)));
  if (l2) {
    p.a_hi = up(-d2_lo);
    p.a_lo = down(-d2_hi);
    // |r|^2 and 2 <r, u> carry the rotation error: kappa (R^2 + 2 (R + |c|)(|q - c| + |q| + |c|))
    p.slack = up(static_cast<double>(kappa) *
                 (static_cast<double>(rmax) * rmax +
                  2.0 * (rmax + cnd) * (static_cast<double>(p.uq) + qn + cnd)));
  } else {
    p.a_hi = up(c_hi);
    p.a_lo = down(c_lo);
    // <r, P q> against <x - c, q>: kappa (R + |c|)(|q| + |q - c|)
    p.slack = up(static_cast<double>(kappa) * (rmax + cnd) * (static_cast<double>(qn) + p.uq));
  }
  return p;
}

/**
 * Three-way decision of a code level, shared by every kernel. `dhi` / `dlo` bound <y, q~> (the
 * level's signed code levels against the quantized or fp32 rotated query), `extra` is the level's
 * additional half-width (query quantization or fp32 rounding). Returns +1 (in), 0 (undecided) or
 * -1 (out) and the point estimate in score form.
 */
__device__ inline auto decide(const float4& f,
                              const pair_terms& pt,
                              float dhi,
                              float dlo,
                              float eps0,
                              float extra,
                              const query_params& qp,
                              float& estimate) -> int
{
  const float xh  = __fmul_ru(f.x, dhi);
  const float xl  = __fmul_rd(f.x, dlo);
  const float ehi = __fadd_ru(__fadd_ru(pt.a_hi, f.y), xh);
  const float elo = __fadd_rd(__fadd_rd(pt.a_lo, f.y), xl);
  // rounding of the stored fp32 factors (fp64 values rounded to nearest, see codes.cuh):
  // |d f.y| + |d f.x| |<y, q>| <= 2^-24 (|f.y| + |x|) (1 + 2^-23); fr adds 2^-22 (|f.y| + |x|)
  const float fr = __fmul_ru(0x1p-22f, __fadd_ru(fabsf(f.y), fmaxf(fabsf(xh), fabsf(xl))));
  const float hw =
    __fadd_ru(__fadd_ru(__fadd_ru(__fmul_ru(__fmul_ru(eps0, f.z), pt.uq), extra), pt.slack), fr);
  estimate = 0.5f * (ehi + elo);
  // no usable estimate (a degenerate or zero row): the next level decides, whatever the radius
  if (!(hw < cuda::std::numeric_limits<float>::infinity())) { return 0; }
  if (__fsub_rd(elo, hw) >= qp.t_in) { return 1; }
  if (__fadd_ru(ehi, hw) >= qp.t_out) { return 0; }
  return -1;
}

/**
 * The signed levels 2 v - (2^NB - 1) of the NB-bit fields `k` of a 32-bit word of a level-0 row,
 * one per byte: the dimensions (8 / NB) j + k, j = 0..3, of the word's 32 / NB dimensions. The int8
 * query is stored in the matching order (dim_perm_position).
 */
template <int NB>
__device__ __forceinline__ auto unpack_level0(uint32_t w, int k) -> uint32_t
{
  static_assert(NB == 1 || NB == 2 || NB == 4, "level 0 has 1, 2 or 4 bits");
  constexpr uint32_t mask = NB == 1 ? 0x01010101u : (NB == 2 ? 0x03030303u : 0x0f0f0f0fu);
  const uint32_t u        = (w >> (NB * k)) & mask;
  return __vsub4(u << 1, mask);
}

/** The list whose position range holds `pos` (binary search over the list offsets). */
__device__ inline auto find_list(const int64_t* __restrict__ offsets, uint32_t n_lists, int64_t pos)
  -> uint32_t
{
  uint32_t lo = 0, hi = n_lists;
  while (hi - lo > 1) {
    const uint32_t mid = (lo + hi) >> 1;
    if (offsets[mid] <= pos) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return lo;
}

/** Append one key to its query's buffer (or mark the query incomplete when it is full). */
__device__ inline void append_one(key_t key, const key_sink& sink, const accept_sink& out)
{
  const auto q    = static_cast<uint32_t>(key >> 32);
  const auto slot = atomicAdd(sink.counts + q, 1ull);
  if (slot < sink.per_query) {
    sink.keys[static_cast<int64_t>(q) * sink.per_query + slot] = key;
  } else {
    out.mark_incomplete(q, slot + 1);
  }
}

/** Append up to MaxPerLane keys per lane (the keys of a lane may belong to different queries). */
template <int MaxPerLane>
__device__ inline void warp_append(const key_t (&keys)[MaxPerLane],
                                   int c,
                                   const key_sink& sink,
                                   const accept_sink& out)
{
#pragma unroll
  for (int j = 0; j < MaxPerLane; j++) {
    if (j < c) { append_one(keys[j], sink, out); }
  }
}

/**
 * Warp-aggregated push of accepted pairs into the range-search pair sink: one atomic per warp for
 * the slots, one per pair for its query's count (the queries of a warp's pairs differ). Every lane
 * of the warp must call it. Under the sink's cap, pairs past a query's first max_k are counted and
 * not staged (slots are reserved for the staged pairs only).
 */
template <int MaxPerLane>
__device__ inline void warp_accept(const key_t (&keys)[MaxPerLane],
                                   const float (&dists)[MaxPerLane],
                                   int c,
                                   const int64_t* __restrict__ ids,
                                   const accept_sink& out)
{
  const auto& sink = out.v;
  const int lane   = threadIdx.x & 31;
  if (sink.max_k == 0) {  // no cap (uniform): every pair is staged, its count needs no reply
    int incl = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int v = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) { incl += v; }
    }
    const int tot = __shfl_sync(0xffffffffu, incl, 31);
    if (tot == 0) { return; }
    unsigned long long base = 0;
    if (lane == 31) { base = atomicAdd(sink.total, static_cast<unsigned long long>(tot)); }
    base                        = __shfl_sync(0xffffffffu, base, 31);
    const unsigned long long st = base + static_cast<unsigned long long>(incl - c);
#pragma unroll
    for (int j = 0; j < MaxPerLane; j++) {
      if (j < c) {
        const auto q = out.q0 + static_cast<uint32_t>(keys[j] >> 32);
        atomicAdd(sink.query_counts + q, 1ull);
        if (st + j < sink.capacity) {
          sink.queries[st + j] = q;
          sink.indices[st + j] = ids[static_cast<uint32_t>(keys[j])];
          if (sink.distances != nullptr) { sink.distances[st + j] = dists[j]; }
        }
      }
    }
    return;
  }
  bool keep[MaxPerLane];
  int kept = 0;
#pragma unroll
  for (int j = 0; j < MaxPerLane; j++) {
    keep[j] = false;
    if (j < c) {
      keep[j] = sink.stage_count(out.q0 + static_cast<uint32_t>(keys[j] >> 32), 1ull) != 0;
      kept += keep[j] ? 1 : 0;
    }
  }
  int incl = kept;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o) { incl += v; }
  }
  const int tot = __shfl_sync(0xffffffffu, incl, 31);
  if (tot == 0) { return; }
  unsigned long long base = 0;
  if (lane == 31) { base = atomicAdd(sink.total, static_cast<unsigned long long>(tot)); }
  base                  = __shfl_sync(0xffffffffu, base, 31);
  unsigned long long st = base + static_cast<unsigned long long>(incl - kept);
#pragma unroll
  for (int j = 0; j < MaxPerLane; j++) {
    if (keep[j]) {
      if (st < sink.capacity) {
        sink.queries[st] = out.q0 + static_cast<uint32_t>(keys[j] >> 32);
        sink.indices[st] = ids[static_cast<uint32_t>(keys[j])];
        if (sink.distances != nullptr) { sink.distances[st] = dists[j]; }
      }
      st++;
    }
  }
}

/** Everything a level-0 scan needs (passed by value). */
struct scan_args {
  const uint8_t* level0;       ///< level 0 [n_rows, padded_dim * NB / 8]
  const float4* factors;       ///< fp32 level-0 factors by position, or null (fp16 factors)
  const half* factors_half;    ///< fp16 level-0 factors [n_rows, 4]
  const float* factor_scales;  ///< their per-list scales [n_lists, 4]
  cuvs::neighbors::detail::range::filter_bitset bitset;  ///< sample filter (bits null: none)
  const int64_t* list_offsets;
  const uint32_t* list_sizes;
  const int64_t* ids;  ///< dataset index of every position
  const int* unit_list;
  const int* unit_row0;  ///< first row of the unit within its list
  const int* unit_q0;    ///< first index into list_queries of the unit's query group
  const int* list_query_offsets;
  const int* list_queries;
  const int* n_units;
  int64_t unit_capacity;
  const int8_t* q8;  ///< [n_queries, padded_dim], dim_perm order
  const query_params* qp;
  const float* cq;    ///< [n_queries, n_lists] fp32 <q, c>
  const double* qn2;  ///< [n_queries] |q|^2
  const float* center_norms;
  const float* max_residual_norms;
  uint32_t n_lists;
  uint32_t padded_dim;
  float eps0;
  float kappa;
  double gamma_dim;
  bool l2;
  bool cosine;
  bool exact;  ///< accepted pairs go to `check` instead of the sink
  accept_sink accept;
  key_sink undecided;  ///< the next level's input
  key_sink check;      ///< the exact level's input (may be the same buffer as `undecided`)
};

/**
 * A row's level-0 factors, and the bounds e_fr, e_fa of the storage rounding of f_rescale and
 * f_add (0 for fp32 factors). fp16 factors: stored h = fp16(f / s) with s the list's scale; the
 * decoded f_error and f_w are rounded up, and |decoded - f| <= (2^-10 |h| + 2^-24) s for the
 * others.
 */
__device__ inline auto load_factors0(const scan_args& a,
                                     int64_t pos,
                                     const float* __restrict__ scales,
                                     float& e_fr,
                                     float& e_fa) -> float4
{
  if (a.factors != nullptr) {
    e_fr = 0.f;
    e_fa = 0.f;
    return a.factors[pos];
  }
  const uint2 raw = *reinterpret_cast<const uint2*>(a.factors_half + pos * 4);
  const half2 h01 = *reinterpret_cast<const half2*>(&raw.x);
  const half2 h23 = *reinterpret_cast<const half2*>(&raw.y);
  const float h0 = __low2float(h01), h1 = __high2float(h01);
  const float h2 = __low2float(h23), h3 = __high2float(h23);
  float4 f;
  f.x  = h0 * scales[0];
  f.y  = h1 * scales[1];
  f.z  = __fmul_ru(h2, scales[2]);
  f.w  = __fmul_ru(h3, scales[3]);
  e_fr = __fmul_ru(__fmaf_ru(0x1p-10f, fabsf(h0), 0x1p-24f), scales[0]);
  e_fa = __fmul_ru(__fmaf_ru(0x1p-10f, fabsf(h1), 0x1p-24f), scales[1]);
  return f;
}

/** Stage the query group of a unit: ids, per-query constants and per-(query, list) terms. */
template <int G>
__device__ inline void stage_group(
  const scan_args& a, int L, int g0, int gq, int* sq, query_params* sqp, pair_terms* spt)
{
  for (int i = threadIdx.x; i < G; i += blockDim.x) {
    const int q = (i < gq) ? a.list_queries[g0 + i] : -1;
    sq[i]       = q;
    if (q >= 0) {
      sqp[i] = a.qp[q];
      spt[i] = make_pair_terms(a.cq[static_cast<int64_t>(q) * a.n_lists + L],
                               a.qn2[q],
                               sqp[i].qn,
                               a.center_norms[L],
                               a.max_residual_norms[L],
                               a.kappa,
                               a.gamma_dim,
                               a.l2);
    }
  }
}

/** The per-pair epilogue shared by every level-0 kernel: decide, then classify into the outputs. */
template <int MaxPerLane>
__device__ inline void scan_epilogue_one(const scan_args& a,
                                         int dot,
                                         const float4& f,
                                         float e_fr,
                                         float e_fa,
                                         const query_params& qpv,
                                         const pair_terms& pt,
                                         int q,
                                         int64_t pos,
                                         key_t (&kin)[MaxPerLane],
                                         float (&din)[MaxPerLane],
                                         int& nin,
                                         key_t (&kun)[MaxPerLane],
                                         int& nun,
                                         key_t (&kch)[MaxPerLane],
                                         int& nch)
{
  const float a1  = static_cast<float>(dot);
  const float dhi = 0.5f * __fmul_ru(qpv.sq, a1);
  const float dlo = 0.5f * __fmul_rd(qpv.sq, a1);
  // query quantization, plus the storage rounding of compact factors
  const float extra = __fadd_ru(
    __fadd_ru(__fmul_ru(f.w, qpv.qe), __fmul_ru(e_fr, fmaxf(fabsf(dhi), fabsf(dlo)))), e_fa);
  float est;
  const int dcs = decide(f, pt, dhi, dlo, a.eps0, extra, qpv, est);
  if (dcs < 0) { return; }
  if (a.bitset.bits != nullptr && !a.bitset.keep(a.ids[pos])) { return; }
  const key_t key = (static_cast<key_t>(q) << 32) | static_cast<key_t>(static_cast<uint32_t>(pos));
  if (dcs > 0) {
    if (a.exact) {
      kch[nch++] = key;
    } else {
      kin[nin] = key;
      din[nin] = score_to_distance(a.l2, a.cosine, est);
      nin++;
    }
  } else if (dcs == 0) {
    kun[nun++] = key;
  }
}

/**
 * Level-0 scan for small query groups (G = 1, 2, 4 or 8), on CUDA cores: two lanes per row, dp4a
 * dot products of the NB-bit level-0 codes against the group's int8 queries staged in shared
 * memory. Rows per unit: 16 per warp. Persistent: every block takes a contiguous range of the
 * device-side unit list, so consecutive units of one list reuse the staged queries.
 *
 * A row's level 0 is a whole number of 64-dimension chunks (8 NB bytes each), split between the
 * two lanes chunk by chunk: correct for every padded dimension, including 64 (one chunk, the second
 * lane idle).
 */
template <int G, int NB>
RAFT_KERNEL scan_dp4a_kernel(scan_args a)
{
  extern __shared__ __align__(16) int qw_smem[];  // [G][padded_dim / 4] int8x4 words
  __shared__ int sq[G];
  __shared__ query_params sqp[G];
  __shared__ pair_terms spt[G];
  __shared__ float s_scales[4];
  constexpr int kWords  = 2 * NB;  // 32-bit words of one row per 64-dimension chunk
  constexpr int kGroups = 8 / NB;  // 4-dimension groups per word
  const int64_t nu      = min(static_cast<int64_t>(*a.n_units), a.unit_capacity);
  const int warp        = threadIdx.x >> 5;
  const int lane        = threadIdx.x & 31;
  const int prr         = lane >> 1;
  const int half_lane   = lane & 1;
  const int n_chunks    = static_cast<int>(a.padded_dim / kChunkDim);
  const int qwords      = static_cast<int>(a.padded_dim / 4);
  const int64_t per     = (nu + gridDim.x - 1) / gridDim.x;
  const int64_t ubeg    = blockIdx.x * per;
  const int64_t uend    = min(nu, ubeg + per);
  const int64_t rb      = int64_t{a.padded_dim} * NB / 8;
  int prev_l = -1, prev_g0 = -1, lend = 0, gq = 0;
  int64_t lbeg = 0;
  for (int64_t u = ubeg; u < uend; u++) {
    const int L  = a.unit_list[u];
    const int g0 = a.unit_q0[u];
    if (L != prev_l || g0 != prev_g0) {
      __syncthreads();
      prev_l  = L;
      prev_g0 = g0;
      lbeg    = a.list_offsets[L];
      lend    = static_cast<int>(a.list_sizes[L]);
      gq      = min(G, a.list_query_offsets[L + 1] - g0);
      stage_group<G>(a, L, g0, gq, sq, sqp, spt);
      if (threadIdx.x < 4 && a.factor_scales != nullptr) {
        s_scales[threadIdx.x] = a.factor_scales[int64_t{L} * 4 + threadIdx.x];
      }
      __syncthreads();
      for (int i = threadIdx.x; i < G * (qwords / 4); i += blockDim.x) {
        const int qi = i / (qwords / 4);
        const int v  = i % (qwords / 4);
        const int q  = sq[qi];
        uint4 val    = make_uint4(0, 0, 0, 0);
        if (q >= 0) {
          val =
            *reinterpret_cast<const uint4*>(a.q8 + static_cast<int64_t>(q) * a.padded_dim + v * 16);
        }
        *reinterpret_cast<uint4*>(qw_smem + qi * qwords + v * 4) = val;
      }
      __syncthreads();
    }
    const int row_in_list = a.unit_row0[u] + warp * 16 + prr;
    const bool ok         = row_in_list < lend;
    const int64_t pos     = lbeg + row_in_list;
    int acc[G];
#pragma unroll
    for (int g = 0; g < G; g++) {
      acc[g] = 0;
    }
    float4 f   = make_float4(0.f, 0.f, 0.f, 0.f);
    float e_fr = 0.f, e_fa = 0.f;
    if (ok) {
      f               = load_factors0(a, pos, s_scales, e_fr, e_fa);
      const auto* row = reinterpret_cast<const uint2*>(a.level0 + pos * rb);
#pragma unroll 2
      for (int kc = half_lane; kc < n_chunks; kc += 2) {
        uint32_t w[kWords];
#pragma unroll
        for (int i = 0; i < NB; i++) {
          const uint2 v = row[kc * NB + i];
          w[2 * i]      = v.x;
          w[2 * i + 1]  = v.y;
        }
#pragma unroll
        for (int c = 0; c < kWords; c++) {
#pragma unroll
          for (int k = 0; k < kGroups; k++) {
            const int qwi = kc * 16 + c * kGroups + k;
            const int x   = static_cast<int>(unpack_level0<NB>(w[c], k));
#pragma unroll
            for (int g = 0; g < G; g++) {
              acc[g] = __dp4a(x, qw_smem[g * qwords + qwi], acc[g]);
            }
          }
        }
      }
    }
#pragma unroll
    for (int g = 0; g < G; g++) {
      acc[g] += __shfl_xor_sync(0xffffffffu, acc[g], 1);
    }
    constexpr int GL = (G + 1) / 2;  // queries per lane in the epilogue: the two lanes interleave
    key_t kin[GL], kun[GL], kch[GL];
    float din[GL];
    int nin = 0, nun = 0, nch = 0;
#pragma unroll
    for (int gg = 0; gg < GL; gg++) {
      const int qi = 2 * gg + half_lane;
      const int q  = (qi < G && qi < gq) ? sq[qi] : -1;
      if (!ok || q < 0) { continue; }
      int dot = acc[0];
#pragma unroll
      for (int g = 1; g < G; g++) {
        if (g == qi) { dot = acc[g]; }
      }
      scan_epilogue_one<GL>(
        a, dot, f, e_fr, e_fa, sqp[qi], spt[qi], q, pos, kin, din, nin, kun, nun, kch, nch);
    }
    warp_accept<GL>(kin, din, nin, a.ids, a.accept);
    warp_append<GL>(kun, nun, a.undecided, a.accept);
    warp_append<GL>(kch, nch, a.check, a.accept);
  }
}

/** Everything a refine level needs (passed by value). */
struct refine_args {
  key_source in;
  level_ptrs<const uint8_t*> levels;  ///< level pointers (device or device-accessible memory)
  level_layout layout;
  uint32_t level;         ///< this level; its code is the prefix of levels 0..level
  const float4* factors;  ///< factors of this level, by position
  const int64_t* list_offsets;
  const int64_t* ids;
  const float* u;  ///< fp32 rotated queries [n_queries, padded_dim], natural order
  const query_params* qp;
  const float* cq;
  const double* qn2;
  const float* center_norms;
  const float* max_residual_norms;
  uint32_t n_lists;
  uint32_t padded_dim;
  float eps0;
  float kappa;
  double gamma_dim;
  double gamma_padded;
  bool l2;
  bool cosine;
  bool exact;
  accept_sink accept;
  key_sink undecided;
  key_sink check;
};

/** Field `i` (b bits) of a little-endian bit stream of 32-bit words (b in 1..8). */
__device__ __forceinline__ auto stream_field(const uint32_t* w, uint32_t i, uint32_t b) -> uint32_t
{
  const uint32_t bit = i * b;
  uint64_t v         = w[bit >> 5];
  if ((bit & 31u) + b > 32) { v |= static_cast<uint64_t>(w[(bit >> 5) + 1]) << 32; }
  return static_cast<uint32_t>(v >> (bit & 31u)) & ((1u << b) - 1u);
}

/**
 * A refine level: one warp per undecided pair. Rebuilds the level's code (levels 0..level) for
 * the pair's row, takes its fp32 dot product with the fp32 rotated query (|fl - exact| <= gamma_D
 * |2y| |u|, folded into the half-width as gamma_D f.w |q|), and decides with the level's factors.
 * With 2 y_j the signed prefix of levels 0..j, 2 y_j = 2^{b_j} 2 y_{j-1} + (2 v_j - (2^{b_j} - 1)).
 */
RAFT_KERNEL refine_kernel(refine_args a)
{
  const int lane        = threadIdx.x & 31;
  const int64_t m       = key_count(a.in);
  const int64_t warp0   = (blockIdx.x * int64_t{blockDim.x} + threadIdx.x) >> 5;
  const int64_t n_warps = (int64_t{gridDim.x} * blockDim.x) >> 5;
  for (int64_t w = warp0; w < m; w += n_warps) {
    const key_t key   = key_at(a.in, w);
    const auto q      = static_cast<uint32_t>(key >> 32);
    const int64_t pos = static_cast<uint32_t>(key);
    const float* uq   = a.u + static_cast<int64_t>(q) * a.padded_dim;
    float s           = 0.f;
    for (uint32_t d0 = lane * 32; d0 < a.padded_dim; d0 += 32 * 32) {
      // 32 dimensions: b_j words of every level j
      int two_y[32];
#pragma unroll
      for (int i = 0; i < 32; i++) {
        two_y[i] = 0;
      }
      for (uint32_t j = 0; j <= a.level; j++) {
        const uint32_t b = a.layout.bits[j];
        const int64_t rb = int64_t{a.padded_dim} * b / 8;
        const auto* src = reinterpret_cast<const uint32_t*>(a.levels.p[j] + pos * rb) + d0 / 32 * b;
        uint32_t words[9] = {};
        for (uint32_t i = 0; i < b; i++) {
          words[i] = src[i];
        }
        const int off = static_cast<int>((1u << b) - 1u);
#pragma unroll
        for (int i = 0; i < 32; i++) {
          two_y[i] = (two_y[i] << b) + (2 * static_cast<int>(stream_field(words, i, b)) - off);
        }
      }
#pragma unroll
      for (int i = 0; i < 32; i++) {
        s = fmaf(static_cast<float>(two_y[i]), uq[d0 + i], s);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    if (lane != 0) { continue; }
    const uint32_t L       = find_list(a.list_offsets, a.n_lists, pos);
    const query_params qpv = a.qp[q];
    const pair_terms pt    = make_pair_terms(a.cq[static_cast<int64_t>(q) * a.n_lists + L],
                                          a.qn2[q],
                                          qpv.qn,
                                          a.center_norms[L],
                                          a.max_residual_norms[L],
                                          a.kappa,
                                          a.gamma_dim,
                                          a.l2);
    const float4 f         = a.factors[pos];
    const float d          = 0.5f * s;
    // the fp32 sum, and the rotated query against the exact rotation of q (covered by the slack)
    const float re = __fmul_ru(__fmul_ru(static_cast<float>(a.gamma_padded), f.w), qpv.qn);
    float est;
    const int dcs = decide(f, pt, d, d, a.eps0, re, qpv, est);
    if (dcs > 0) {
      if (a.exact) {
        append_one(key, a.check, a.accept);
      } else {
        a.accept.push(q, a.ids[pos], score_to_distance(a.l2, a.cosine, est));
      }
    } else if (dcs == 0) {
      append_one(key, a.undecided, a.accept);
    }
  }
}

__device__ inline auto row_value(const float* p, int64_t i) -> float { return p[i]; }
__device__ inline auto row_value(const half* p, int64_t i) -> float { return __half2float(p[i]); }

/** Everything the exact level needs (passed by value). */
template <typename T>
struct exact_args {
  key_source in;
  const T* rows;  ///< rows [n_rows, dim] in dataset order (device-accessible), or gathered rows
  /** Rows gathered from a row file: their dataset ids (sorted) and element offsets in `rows`. */
  const int64_t* row_ids      = nullptr;
  const uint64_t* row_offsets = nullptr;
  int64_t n_row_ids           = 0;
  const int64_t* ids;
  const float* queries;  ///< the caller's fp32 queries [n_queries, dim]
  const float* qs;  ///< the queries the scores use [n_queries, padded_dim] (cosine: normalized)
  const query_params* qp;
  uint32_t dim;
  uint32_t padded_dim;
  double gamma_dim;
  int metric;  ///< 0 inner product, 1 cosine, 2 squared L2
  accept_sink accept;
};

/**
 * The exact level: one warp per pair. An fp32 pass with an a-priori rounding margin decides most
 * pairs; inside the margin the warp recomputes in fp64 from the caller's fp32 query and the stored
 * row, and compares with double(radius). That is the reference the exact mode is defined against.
 * Cosine rows are normalized on the fly (the row's norm comes from the same pass); a zero-norm row
 * or query has no cosine and is never in range (range_search.hpp).
 */
template <typename T>
RAFT_KERNEL exact_kernel(exact_args<T> a)
{
  const int lane        = threadIdx.x & 31;
  const int64_t m       = key_count(a.in);
  const int64_t warp0   = (blockIdx.x * int64_t{blockDim.x} + threadIdx.x) >> 5;
  const int64_t n_warps = (int64_t{gridDim.x} * blockDim.x) >> 5;
  for (int64_t w = warp0; w < m; w += n_warps) {
    const key_t key   = key_at(a.in, w);
    const auto q      = static_cast<uint32_t>(key >> 32);
    const int64_t pos = static_cast<uint32_t>(key);
    const int64_t id  = a.ids[pos];
    const T* x        = a.rows + id * a.dim;
    if (a.row_ids != nullptr) {
      int64_t lo = 0, hi = a.n_row_ids;  // the gathered copy of the row
      while (lo < hi) {
        const int64_t mid = (lo + hi) / 2;
        if (a.row_ids[mid] < id) {
          lo = mid + 1;
        } else {
          hi = mid;
        }
      }
      x = a.rows + a.row_offsets[lo];
    }
    const query_params qpv = a.qp[q];
    const float* qv        = a.metric == 2 ? a.queries + static_cast<int64_t>(q) * a.dim
                                           : a.qs + static_cast<int64_t>(q) * a.padded_dim;
    float s = 0.f, sa = 0.f, xx = 0.f;
    for (uint32_t i = lane; i < a.dim; i += 32) {
      const float xi = row_value(x, i);
      const float qi = qv[i];
      if (a.metric == 2) {
        const float df = xi - qi;
        s              = fmaf(df, df, s);
      } else {
        s  = fmaf(qi, xi, s);
        sa = fmaf(fabsf(qi), fabsf(xi), sa);
        xx = fmaf(xi, xi, xx);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, o);
      sa += __shfl_xor_sync(0xffffffffu, sa, o);
      xx += __shfl_xor_sync(0xffffffffu, xx, o);
    }
    // in-range decision on the fp32 values, -1 out, 1 in, 0 undecided
    const double g  = a.gamma_dim + 0x1p-22;
    const double r  = static_cast<double>(qpv.radius);
    int dcs         = 0;
    double distance = 0;
    if (a.metric == 0) {
      const double mg = g * sa;
      if (s - mg >= r) {
        dcs = 1;
      } else if (s + mg < r) {
        dcs = -1;
      }
      distance = s;
    } else if (a.metric == 1) {
      // cos = <x, q^> / |x|; q^ = q / |q| in fp32 (3u per element), the sums in fp32
      const double mg  = (g + 3.0 * 0x1p-24) * sa;
      const double xlo = static_cast<double>(xx) * (1.0 - g);
      const double xhi = static_cast<double>(xx) * (1.0 + g);
      const double shi = s + mg, slo = s - mg;
      if (!(qpv.qn > 0.f)) {
        dcs = -1;  // a zero-norm query: never in range
      } else if (!(xx > 0.f)) {
        dcs = 0;  // a zero row (or one whose fp32 norm underflows): decided in fp64
      } else {
        const double chi = shi >= 0 ? shi / sqrt(xlo) : shi / sqrt(xhi);
        const double clo = slo >= 0 ? slo / sqrt(xhi) : slo / sqrt(xlo);
        const double t   = 1.0 - r;
        if (clo >= t) {
          dcs = 1;
        } else if (chi < t) {
          dcs = -1;
        }
        distance = 1.0 - s / sqrt(static_cast<double>(xx));
      }
    } else {
      const double mg = (g + 4.0 * 0x1p-24) * s;
      if (s + mg <= r) {
        dcs = 1;
      } else if (s - mg > r) {
        dcs = -1;
      }
      distance = s;
    }
    if (__any_sync(0xffffffffu, dcs == 0)) {
      if (dcs == 0) {
        // the warp's pair is in the margin: fp64 from the caller's query and the stored row
        const float* q0 = a.queries + static_cast<int64_t>(q) * a.dim;
        double d = 0, dx = 0, dq = 0;
        for (uint32_t i = lane; i < a.dim; i += 32) {
          const double xi = row_value(x, i);
          const double qi = q0[i];
          if (a.metric == 2) {
            d += (xi - qi) * (xi - qi);
          } else {
            d += xi * qi;
            dx += xi * xi;
            dq += qi * qi;
          }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          d += __shfl_xor_sync(0xffffffffu, d, o);
          dx += __shfl_xor_sync(0xffffffffu, dx, o);
          dq += __shfl_xor_sync(0xffffffffu, dq, o);
        }
        if (a.metric == 0) {
          dcs      = d >= r ? 1 : -1;
          distance = d;
        } else if (a.metric == 1) {
          if (dx > 0 && dq > 0) {
            distance = 1.0 - d / sqrt(dx * dq);
            dcs      = distance <= r ? 1 : -1;
          } else {
            dcs = -1;  // a zero-norm row or query: never in range
          }
        } else {
          dcs      = d <= r ? 1 : -1;
          distance = d;
        }
      }
    }
    if (lane == 0 && dcs > 0) { a.accept.push(q, id, static_cast<float>(distance)); }
  }
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
