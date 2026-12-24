/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../detail/range/pair_sink.cuh"
#include "../../detail/range/sample_filter.cuh"
#include "codes.cuh"
#include "common.cuh"
#include "scan_planner.hpp"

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
 * Pairs are (query, position) with positions the list-major row ranks. Within a kernel a pair is
 * the key (query << 32) | position; in the buffers between levels it is stored as
 * (list << 32) | position in its query's buffer (the buffer gives the query, and the list saves the
 * later levels a search over the list offsets).
 */

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

using key_t = unsigned long long;

/** Per-query constants of a batch. */
struct query_params {
  float t_in;      ///< score threshold for "in" decisions: t - eta, rounded up (t_strict at eta 0)
  float t_out;     ///< score threshold of the list probe: t, rounded down (eta does not move it)
  float t_strict;  ///< t, rounded up: the estimate's threshold for a pair in both bands, and the
                   ///< capped selection's acceptance (its pairs are checked by the exact rule)
  float t_reject;  ///< score threshold for "out" decisions: t + eta, rounded down (t_out at eta 0)
  float sq;        ///< scale of the int8 query
  float qe;        ///< bound on |P q - sq q8| (quantization, plus the rounding of the rotation)
  float qn;        ///< upper bound on |q| (the query the scores use)
  float radius;    ///< the query's radius (distance form)
};

/** Per-(query, list) terms of a code-level estimate. */
struct pair_terms {
  float a_hi, a_lo;  ///< bounds on A(q, c): <c, q>, or -|q - c|^2 for squared L2
  float uq;          ///< upper bound on |q - c|
  float slack;       ///< bound on the floating-point error of the rotation
};

/**
 * Per-query buffers of pair keys between two levels: query q's keys (list << 32 | position) at
 * `keys[q * per_query, q * per_query + per_query)`, its count at `counts[q]`. Counts are 64-bit
 * (they never wrap) and count every key, kept or not; keys past `per_query` are dropped and mark
 * their query incomplete, with the capacity that keeps them (the key's slot + 1, so the largest
 * mark is the final count). One query's pairs never take another's room.
 */
struct key_sink {
  key_t* keys                = nullptr;
  unsigned long long* counts = nullptr;
  uint32_t per_query         = 0;
  /**
   * Optional (null: none), with the layout of `keys`: the score interval (lower, upper) of every
   * kept pair at the level that appended it (range_select::best prunes by it, see prune_kernel).
   */
  float2* intervals = nullptr;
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

/**
 * The regroup's decision on the device (see exact_regroup_kernel): the exact level's pairs `in`
 * read at least `min_bytes` of rows (`row_bytes` each), so that their regroup by row pays off.
 * The regroup's kernel and the per-query exact level evaluate it from the same count, so the
 * call needs no host synchronization to choose.
 */
__device__ inline auto regroup_taken(const key_source& in, uint64_t row_bytes, uint64_t min_bytes)
  -> bool
{
  return static_cast<uint64_t>(key_count(in)) * row_bytes >= min_bytes;
}

/** Stored key `w` of the flat view (list << 32 | position), and its query `q`. */
__device__ inline auto key_at(const key_source& s, int64_t w, uint32_t& q) -> key_t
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
  q = lo;
  return s.keys[static_cast<int64_t>(lo) * s.per_query + (w - s.offsets[lo])];
}

/**
 * key_at for a thread whose pairs `w` only grow: `q` holds the query of the thread's previous
 * pair (0 at first) and moves forward, by a galloping search from there (one load when the pair
 * is in the same query, which is the common case).
 */
__device__ inline auto key_at_after(const key_source& s, int64_t w, uint32_t& q) -> key_t
{
  if (q + 1 < s.n_queries && s.offsets[q + 1] <= w) {
    uint32_t lo = q + 1, step = 1;  // offsets[lo] <= w
    while (lo + step < s.n_queries && s.offsets[lo + step] <= w) {
      lo += step;
      step *= 2;
    }
    uint32_t hi = min(lo + step, s.n_queries);  // offsets[hi] > w, or the end
    while (hi - lo > 1) {
      const uint32_t mid = (lo + hi) >> 1;
      if (s.offsets[mid] <= w) {
        lo = mid;
      } else {
        hi = mid;
      }
    }
    q = lo;
  }
  return s.keys[static_cast<int64_t>(q) * s.per_query + (w - s.offsets[q])];
}

/** The list of a stored key. */
__device__ inline auto key_list(key_t key) -> uint32_t { return static_cast<uint32_t>(key >> 32); }
/** The position of a key (stored or not). */
__device__ inline auto key_position(key_t key) -> int64_t { return static_cast<uint32_t>(key); }
/** The stored key of a pair of list `list`. */
__device__ inline auto stored_key(uint32_t list, int64_t pos) -> key_t
{
  return (static_cast<key_t>(list) << 32) | static_cast<key_t>(static_cast<uint32_t>(pos));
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
  /**
   * Whether the sink may refuse pairs (a cap, or a bound): then a pair's count needs a reply.
   * The level-0 scan and the exact level are compiled for both, so that a search that stages every
   * pair runs without the refusing paths.
   */
  [[nodiscard]] __host__ __device__ auto refusing() const -> bool
  {
    return v.max_k > 0 || v.bound != nullptr;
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
                              float& estimate,
                              float2& interval) -> int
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
  if (!(hw < cuda::std::numeric_limits<float>::infinity())) {
    interval = make_float2(-cuda::std::numeric_limits<float>::infinity(),
                           cuda::std::numeric_limits<float>::infinity());
    return 0;
  }
  interval = make_float2(__fsub_rd(elo, hw), __fadd_ru(ehi, hw));
  if (interval.x >= qp.t_in) {
    // with eta > 0 (t_reject > t_in), a pair whose interval is also below t + eta is in both bands:
    // either decision keeps the eta contract, and the estimate against t takes it; at eta 0
    // t_reject <= t_in, so every decision is as without eta
    if (qp.t_reject > qp.t_in && !(interval.y >= qp.t_reject)) {
      return estimate >= qp.t_strict ? 1 : -1;
    }
    return 1;
  }
  if (interval.y >= qp.t_reject) { return 0; }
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

/**
 * Append one stored key to query q's buffer (or mark the query incomplete when it is full).
 */
__device__ inline void append_one(
  uint32_t q, key_t key, const key_sink& sink, const accept_sink& out, float2 interval = {})
{
  const auto slot = atomicAdd(sink.counts + q, 1ull);
  if (slot < sink.per_query) {
    const int64_t i = static_cast<int64_t>(q) * sink.per_query + slot;
    sink.keys[i]    = key;
    if (sink.intervals != nullptr) { sink.intervals[i] = interval; }
  } else {
    out.mark_incomplete(q, slot + 1);
  }
}

/**
 * Append up to MaxPerLane pairs (query << 32 | position) of list `list` per lane (the pairs of a
 * lane may belong to different queries). Every lane of the warp must call it: in each round j, the
 * lanes whose pair j has the same query take their slots with one atomic.
 *
 * It writes no intervals: only the level-0 scan calls it, and a level-0 band never has them. The
 * undecided band carries none, and the check band carries them only when the search prunes, which
 * makes the level-0 scan send its accepted pairs to the refine levels instead of the check band
 * (see scan_epilogue_one: `kch` is filled only with `exact && !refine_accepted`).
 */
template <int MaxPerLane>
__device__ inline void warp_append(const key_t (&keys)[MaxPerLane],
                                   int c,
                                   uint32_t list,
                                   const key_sink& sink,
                                   const accept_sink& out)
{
  const int lane       = threadIdx.x & 31;
  const uint32_t below = (1u << lane) - 1u;
#pragma unroll
  for (int j = 0; j < MaxPerLane; j++) {
    const bool pred       = j < c;
    const uint32_t active = __ballot_sync(0xffffffffu, pred);
    if (active == 0) { return; }  // a lane's pairs come first: no later round has any
    const uint32_t q        = pred ? static_cast<uint32_t>(keys[j] >> 32) : 0xffffffffu;
    const uint32_t same     = __match_any_sync(0xffffffffu, q) & active;
    const int leader        = pred ? __ffs(same) - 1 : lane;
    unsigned long long base = 0;
    if (pred && leader == lane) {
      const auto n = static_cast<unsigned long long>(__popc(same));
      base         = atomicAdd(sink.counts + q, n);
      if (base + n > sink.per_query) { out.mark_incomplete(q, base + n); }
    }
    base = __shfl_sync(0xffffffffu, base, leader);
    if (pred) {
      const auto slot = base + __popc(same & below);
      if (slot < sink.per_query) {
        sink.keys[static_cast<int64_t>(q) * sink.per_query + slot] =
          stored_key(list, key_position(keys[j]));
      }
    }
  }
}

/**
 * Warp-aggregated push of accepted pairs into the range-search pair sink: one atomic per warp for
 * the slots and, in each round j, one per query for the counts of the lanes whose pair j has that
 * query (the queries of a warp's pairs differ). Every lane of the warp must call it. Under the
 * sink's cap, pairs past a query's first max_k are counted and not staged (slots are reserved for
 * the staged pairs only). `Refusing`: out.refusing().
 */
template <int MaxPerLane, bool Refusing>
__device__ inline void warp_accept(const key_t (&keys)[MaxPerLane],
                                   const float (&dists)[MaxPerLane],
                                   int c,
                                   const id_map_t* __restrict__ ids,
                                   const accept_sink& out)
{
  const auto& sink     = out.v;
  const int lane       = threadIdx.x & 31;
  const uint32_t below = (1u << lane) - 1u;
  // no cap and no bound: every pair is staged, its count needs no reply
  if constexpr (!Refusing) {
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
      const bool pred       = j < c;
      const uint32_t active = __ballot_sync(0xffffffffu, pred);
      if (active == 0) { break; }  // a lane's pairs come first: no later round has any
      const uint32_t q    = pred ? out.q0 + static_cast<uint32_t>(keys[j] >> 32) : 0xffffffffu;
      const uint32_t same = __match_any_sync(0xffffffffu, q) & active;
      if (pred) {
        if ((same & below) == 0) {
          atomicAdd(sink.query_counts + q, static_cast<unsigned long long>(__popc(same)));
        }
        if (st + j < sink.capacity) {
          sink.queries[st + j] = q;
          sink.indices[st + j] = ids[static_cast<uint32_t>(keys[j])];
          if (sink.distances != nullptr) { sink.distances[st + j] = dists[j]; }
        }
      }
    }
    return;
  }
  // under a cap: in each round j, the lanes whose pair j has the same query count their pairs with
  // one atomic, and the first ones in lane order are staged
  bool keep[MaxPerLane];
  int kept = 0;
#pragma unroll
  for (int j = 0; j < MaxPerLane; j++) {
    keep[j]               = false;
    const bool pred       = j < c;
    const uint32_t active = __ballot_sync(0xffffffffu, pred);
    if (active == 0) { continue; }
    const uint32_t q           = pred ? out.q0 + static_cast<uint32_t>(keys[j] >> 32) : 0xffffffffu;
    const uint32_t same        = __match_any_sync(0xffffffffu, q) & active;
    const int leader           = pred ? __ffs(same) - 1 : lane;
    unsigned long long staging = 0;
    if (pred && leader == lane) {
      staging = sink.stage_count(q, static_cast<unsigned long long>(__popc(same)));
    }
    staging = __shfl_sync(0xffffffffu, staging, leader);
    keep[j] = pred && __popc(same & below) < staging;
    kept += keep[j] ? 1 : 0;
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

/**
 * Warp-aggregated push of accepted pairs into the range-search pair sink: every lane calls it;
 * the lanes with `pred` push (q, id, d): one atomic for the slots, one per distinct query for the
 * counts. Under the sink's cap, the lanes past a query's first max_k (in lane order) are counted
 * and not staged; with a bound (`best`, whose searches push from the exact level only), the pairs
 * that do not pass it. `Refusing`: out.refusing().
 */
template <bool Refusing>
__device__ inline void warp_push_any(
  bool pred, uint32_t q, int64_t id, float d, const accept_sink& out)
{
  const uint32_t active = __ballot_sync(0xffffffffu, pred);
  if (active == 0) { return; }
  const auto& sink = out.v;
  const int lane   = threadIdx.x & 31;
  // no cap and no bound: every pair is staged, its count needs no reply
  if constexpr (!Refusing) {
    const int first         = __ffs(active) - 1;
    unsigned long long base = 0;
    if (lane == first) {
      base = atomicAdd(sink.total, static_cast<unsigned long long>(__popc(active)));
    }
    base                = __shfl_sync(0xffffffffu, base, first);
    const uint32_t same = __match_any_sync(0xffffffffu, pred ? q : 0xffffffffu) & active;
    if (pred) {
      const uint32_t qq = out.q0 + q;
      if (lane == __ffs(same) - 1) {
        atomicAdd(sink.query_counts + qq, static_cast<unsigned long long>(__popc(same)));
      }
      const auto st = base + __popc(active & ((1u << lane) - 1u));
      if (st < sink.capacity) {
        sink.queries[st] = qq;
        sink.indices[st] = id;
        if (sink.distances != nullptr) { sink.distances[st] = d; }
      }
    }
    return;
  }
  const uint32_t same        = __match_any_sync(0xffffffffu, pred ? q : 0xffffffffu) & active;
  const int leader           = same != 0 ? __ffs(same) - 1 : 0;
  unsigned long long staging = 0;
  if (pred && lane == leader) {
    staging = sink.stage_count(out.q0 + q, static_cast<unsigned long long>(__popc(same)));
  }
  staging   = __shfl_sync(0xffffffffu, staging, leader);
  bool keep = pred && __popc(same & ((1u << lane) - 1u)) < staging;
  // with a bound (range_select::best): only the pairs that pass it, counted per query
  if (sink.bound != nullptr) { keep = keep && sink.passes(out.q0 + q, id, d); }
  const uint32_t kept = __ballot_sync(0xffffffffu, keep);
  if (sink.passed != nullptr && pred && lane == leader && (kept & same) != 0) {
    atomicAdd(sink.passed + out.q0 + q, static_cast<unsigned long long>(__popc(kept & same)));
  }
  if (kept == 0) { return; }
  const int first         = __ffs(kept) - 1;
  unsigned long long base = 0;
  if (lane == first) {
    base = atomicAdd(sink.total, static_cast<unsigned long long>(__popc(kept)));
  }
  base = __shfl_sync(0xffffffffu, base, first);
  if (keep) {
    const auto st = base + __popc(kept & ((1u << lane) - 1u));
    if (st < sink.capacity) {
      sink.queries[st] = out.q0 + q;
      sink.indices[st] = id;
      if (sink.distances != nullptr) { sink.distances[st] = d; }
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
  const id_map_t* ids;  ///< dataset index of every position (the id map)
  const int* unit_list;
  const int* unit_row0;  ///< first row of the unit within its list
  const int* unit_q0;    ///< first index into list_queries of the unit's query group
  const int* list_query_offsets;
  const int* list_queries;
  const int* n_units;  ///< [kMaxPlanBuckets] units of each bucket of the plan's lists
  int unit_bucket;     ///< the bucket this launch scans (its units follow those of the ones before)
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
  /**
   * With `exact`: accepted pairs go to `undecided` instead, so that the next levels tighten their
   * intervals (range_select::best ranks the pairs by them before the exact level).
   */
  bool refine_accepted;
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

/**
 * The per-pair epilogue shared by every level-0 kernel: decide, then classify into the outputs.
 * `E` drops the branches that cannot be taken by the searches plan_mma_epilogue gives it (the
 * decision is the same): scan_epilogue::any and ::exact run without a filter or refine_accepted and
 * with fp32 factors (e_fr = e_fa = 0, as load_factors0 gives them), `any` without the exact level
 * (`kch` stays empty) and `exact` with it (`kin` and `din` stay empty).
 */
template <int MaxPerLane, scan_epilogue E = scan_epilogue::general>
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
  float2 iv;
  const int dcs = decide(f, pt, dhi, dlo, a.eps0, extra, qpv, est, iv);
  if (dcs < 0) { return; }
  if constexpr (E == scan_epilogue::general) {
    if (a.bitset.bits != nullptr && !a.bitset.keep(a.ids[pos])) { return; }
  }
  const key_t key = (static_cast<key_t>(q) << 32) | static_cast<key_t>(static_cast<uint32_t>(pos));
  if constexpr (E == scan_epilogue::general) {
    if (dcs > 0 && a.refine_accepted) {
      kun[nun++] = key;
    } else if (dcs > 0) {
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
  } else if constexpr (E == scan_epilogue::any) {  // !refine_accepted, !exact
    if (dcs > 0) {
      kin[nin] = key;
      din[nin] = score_to_distance(a.l2, a.cosine, est);
      nin++;
    } else {  // dcs == 0
      kun[nun++] = key;
    }
  } else {  // scan_epilogue::exact: !refine_accepted, exact
    if (dcs > 0) {
      kch[nch++] = key;
    } else {  // dcs == 0
      kun[nun++] = key;
    }
  }
}

/**
 * The dp4a dot products of one level-0 row (this lane's chunks) with the first GQ queries of the
 * staged group; the other accumulators are left alone (GQ <= G).
 */
template <int NB, int G, int GQ>
__device__ __forceinline__ void dp4a_row(const uint2* __restrict__ row,
                                         int first_chunk,
                                         int n_chunks,
                                         const int* __restrict__ qw_smem,
                                         int qwords,
                                         int (&acc)[G])
{
  constexpr int kWords  = 2 * NB;  // 32-bit words of one row per 64-dimension chunk
  constexpr int kGroups = 8 / NB;  // 4-dimension groups per word
#pragma unroll 2
  for (int kc = first_chunk; kc < n_chunks; kc += 2) {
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
        for (int g = 0; g < GQ; g++) {
          acc[g] = __dp4a(x, qw_smem[g * qwords + qwi], acc[g]);
        }
      }
    }
  }
}

/**
 * The first unit of the launch's bucket: the units of the buckets before it (at most two), summed
 * without a loop up to `unit_bucket` (a loop costs the dp4a kernels registers and a block per SM).
 */
__device__ __forceinline__ auto first_unit(const scan_args& a) -> int64_t
{
  return (a.unit_bucket > 0 ? int64_t{a.n_units[0]} : 0) +
         (a.unit_bucket > 1 ? int64_t{a.n_units[1]} : 0);
}

/**
 * Level-0 scan for small query groups (G = 1, 2, 4 or 8), on CUDA cores: two lanes per row, dp4a
 * dot products of the NB-bit level-0 codes against the group's int8 queries staged in shared
 * memory. Rows per unit: 16 per warp. Persistent: every block takes a contiguous range of the
 * device-side unit list, so consecutive units of one list reuse the staged queries.
 *
 * A row's level 0 is a whole number of 64-dimension chunks (8 NB bytes each), split between the
 * two lanes chunk by chunk: correct for every padded dimension, including 64 (one chunk, the second
 * lane idle). `Refusing`: a.accept.refusing() (see warp_accept).
 */
template <int G, int NB, bool Refusing>
RAFT_KERNEL scan_dp4a_kernel(scan_args a)
{
  extern __shared__ __align__(16) int qw_smem[];  // [G][padded_dim / 4] int8x4 words
  __shared__ int sq[G];
  __shared__ query_params sqp[G];
  __shared__ pair_terms spt[G];
  __shared__ float s_scales[4];
  const int64_t u0 = first_unit(a);
  const int64_t nu = max(int64_t{0}, min(int64_t{a.n_units[a.unit_bucket]}, a.unit_capacity - u0));
  const int warp   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int prr    = lane >> 1;
  const int half_lane = lane & 1;
  const int n_chunks  = static_cast<int>(a.padded_dim / kChunkDim);
  const int qwords    = static_cast<int>(a.padded_dim / 4);
  const int64_t per   = (nu + gridDim.x - 1) / gridDim.x;
  const int64_t ubeg  = u0 + blockIdx.x * per;
  const int64_t uend  = min(u0 + nu, ubeg + per);
  const int64_t rb    = int64_t{a.padded_dim} * NB / 8;
  int prev_l = -1, prev_g0 = -1, lend = 0, gq = 0;
  int64_t lbeg = 0;
  // the next unit's description, loaded one unit ahead
  int next_l = 0, next_g0 = 0, next_r0 = 0;
  if (ubeg < uend) {
    next_l  = a.unit_list[ubeg];
    next_g0 = a.unit_q0[ubeg];
    next_r0 = a.unit_row0[ubeg];
  }
  for (int64_t u = ubeg; u < uend; u++) {
    const int L       = next_l;
    const int g0      = next_g0;
    const int unit_r0 = next_r0;
    if (u + 1 < uend) {
      next_l  = a.unit_list[u + 1];
      next_g0 = a.unit_q0[u + 1];
      next_r0 = a.unit_row0[u + 1];
    }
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
    const int row_in_list = unit_r0 + warp * 16 + prr;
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
      // only the group's queries (a list often has fewer than G of the batch): gq is uniform
      // over the block
      if (gq <= 1) {
        dp4a_row<NB, G, 1>(row, half_lane, n_chunks, qw_smem, qwords, acc);
      } else if (gq <= 2) {
        dp4a_row<NB, G, (G < 2 ? G : 2)>(row, half_lane, n_chunks, qw_smem, qwords, acc);
      } else if (gq <= 4) {
        dp4a_row<NB, G, (G < 4 ? G : 4)>(row, half_lane, n_chunks, qw_smem, qwords, acc);
      } else {
        dp4a_row<NB, G, G>(row, half_lane, n_chunks, qw_smem, qwords, acc);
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
    warp_accept<GL, Refusing>(kin, din, nin, a.ids, a.accept);
    warp_append<GL>(kun, nun, static_cast<uint32_t>(L), a.undecided, a.accept);
    warp_append<GL>(kch, nch, static_cast<uint32_t>(L), a.check, a.accept);
  }
}

/** Everything a refine level needs (passed by value). */
struct refine_args {
  key_source in;
  /** Level 0's codes and the later levels' records (device or device-accessible memory). */
  level_ptrs<const uint8_t*> levels;
  level_layout layout;
  uint32_t level;  ///< this level; its code is the prefix of levels 0..level
  /**
   * A pair's records in shared memory (see refine_kernel): `slot_bytes` per pair, level j's record
   * (levels 1..level) at `slot_offset[j]`, of which the first `load_vectors[j]` 16-byte vectors are
   * copied (the codes; for this level, its factors too, at `factor_offset` in the record).
   */
  uint32_t slot_bytes;
  uint32_t slot_offset[kMaxLevels];
  uint32_t load_vectors[kMaxLevels];
  uint32_t factor_offset;
  /**
   * Whether a level the pairs read is in host memory: the staged kernel then hides the round
   * trips; with every level in device memory, the direct kernel reads the records in place.
   */
  bool staged;
  /**
   * Per level, for a level read from a level file: each pair's slot in the records gathered for
   * the batch (`levels` then holds them compactly, with no blocks), which the staged loads read
   * instead of the pair's position; nullptr for a level in memory.
   */
  const uint32_t* slots[kMaxLevels];
  const id_map_t* ids;  ///< the id map
  const float* u;       ///< fp32 rotated queries [n_queries, padded_dim], natural order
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
  bool
    refine_accepted;  ///< see scan_args::refine_accepted (`undecided` is `check` at the last level)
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
 * Lanes per pair of the refine level: one 32-dimension chunk per lane, rounded up to a power of
 * two (at most a warp), so that a warp refines 32 / lanes pairs at once at small dimensions.
 */
inline auto refine_lanes(uint32_t padded_dim) -> int
{
  int s = 1;
  while (s < 32 && static_cast<uint32_t>(s) * 32 < padded_dim) {
    s *= 2;
  }
  return s;
}

/** Shared memory of a refine launch: one record slot per pair of every warp. */
inline auto refine_smem_bytes(const refine_args& a, int threads, int lanes_per_pair) -> size_t
{
  return static_cast<size_t>(threads / 32) * (32 / lanes_per_pair) * a.slot_bytes;
}

/**
 * The record slots of refine level `a.level` (see refine_args; levels 1..level, 16-byte vectors of
 * the codes and factors of each record).
 */
inline void set_refine_slots(refine_args& a, uint32_t padded_dim, const level_layout& layout)
{
  uint32_t off = 0;
  for (uint32_t j = 1; j <= a.level; j++) {
    const uint32_t rb  = padded_dim * layout.bits[j] / 8;
    const uint32_t vec = (record_factor_offset(rb) + kRecordFactorBytes) / 16;
    a.slot_offset[j]   = off;
    a.load_vectors[j]  = j < a.level ? (rb + 15) / 16 : vec;
    off += 16 * vec;
  }
  a.factor_offset = record_factor_offset(padded_dim * layout.bits[a.level] / 8);
  a.slot_bytes    = off;
}

/**
 * A refine level: S lanes per undecided pair (32 / S pairs per warp). Rebuilds the level's code
 * (levels 0..level) for the pair's row, takes its fp32 dot product with the fp32 rotated query
 * (|fl - exact| <= gamma_D |2y| |u|, folded into the half-width as gamma_D f.w |q|), and decides
 * with the level's factors. With 2 y_j the signed prefix of levels 0..j,
 * 2 y_j = 2^{b_j} 2 y_{j-1} + (2 v_j - (2^{b_j} - 1)).
 *
 * Loads. With every level the pairs read in device memory, the records are read in place. When one
 * is in host memory (`Staged`), the S lanes of a pair first copy the records it needs into the
 * pair's shared-memory slot, each record with one 16-byte vector per lane (one instruction for up
 * to 16 S bytes): levels 1..level-1 their codes, this level its codes and factors. Every load of
 * the pair (and its level-0 words and per-(query, list) terms) is issued before the first is used,
 * so a pair waits for one round trip to host memory and reads one request per record.
 *
 * Lane l of a pair sums the 32-dimension chunks l, l + S, ... in order; the lanes' sums are then
 * reduced by butterfly over the S lanes. S covers every chunk (S = 32 beyond 1,024 dimensions), so
 * the sum, and the decision, do not depend on S: a butterfly over more lanes only adds zeros of
 * lanes without a chunk first.
 */
template <int S, bool Staged>
RAFT_KERNEL refine_kernel(refine_args a)
{
  static_assert(S >= 1 && S <= 32 && (S & (S - 1)) == 0, "lanes per pair: a power of two");
  constexpr int P     = 32 / S;  // pairs per warp
  constexpr int kRows = 8;       // 16-byte loads in flight per lane
  extern __shared__ __align__(16) uint8_t refine_slots[];
  const int lane        = threadIdx.x & 31;
  const int sub         = lane / S;
  const int sl          = lane % S;
  const int64_t m       = key_count(a.in);
  const int64_t warp0   = (blockIdx.x * int64_t{blockDim.x} + threadIdx.x) >> 5;
  const int64_t n_warps = (int64_t{gridDim.x} * blockDim.x) >> 5;
  uint8_t* slot = refine_slots + (static_cast<uint32_t>(threadIdx.x >> 5) * P + sub) * a.slot_bytes;
  // rows of S vectors per record: the levels before this one without their factors
  uint32_t n_rows = 0;
  if constexpr (Staged) {
    for (uint32_t j = 1; j <= a.level; j++) {
      n_rows += (a.load_vectors[j] + S - 1) / S;
    }
  }
  const uint32_t b0 = a.layout.bits[0];
  uint32_t qc       = 0;  // the query of this lane's pairs, moving forward
  for (int64_t w0 = warp0 * P; w0 < m; w0 += n_warps * P) {
    const int64_t w   = w0 + sub;
    const bool valid  = w < m;
    const key_t key   = valid ? key_at_after(a.in, w, qc) : key_t{0};
    const uint32_t q  = qc;
    const int64_t pos = key_position(key);
    const uint32_t L  = key_list(key);
    if constexpr (Staged) { __syncwarp(); }  // the slots' previous pairs are done
    // 1. (staged) issue every load of the pair, then stage its records
    uint32_t w0s[4]  = {};
    query_params qpv = {};
    float cqv = 0.f, cnv = 0.f, rmv = 0.f;
    double qn2v = 0;
    for (uint32_t r0 = 0; r0 < n_rows; r0 += kRows) {
      uint4 v[kRows];
      uint32_t dst[kRows];
      uint32_t cj        = 0;
      const uint8_t* rec = nullptr;
#pragma unroll
      for (int u = 0; u < kRows; u++) {
        dst[u]           = ~0u;
        const uint32_t r = r0 + u;
        if (!valid || r >= n_rows) { continue; }
        uint32_t j = 1, rr = r;
        while (true) {
          const uint32_t rows_j = (a.load_vectors[j] + S - 1) / S;
          if (rr < rows_j) { break; }
          rr -= rows_j;
          j++;
        }
        const uint32_t i = rr * S + sl;
        if (i >= a.load_vectors[j]) { continue; }
        if (j != cj) {
          cj  = j;
          rec = a.levels.row(static_cast<int>(j), a.slots[j] != nullptr ? a.slots[j][w] : pos);
        }
        v[u]   = reinterpret_cast<const uint4*>(rec)[i];
        dst[u] = a.slot_offset[j] + 16 * i;
      }
      if (r0 == 0 && valid) {
        // the level-0 words of the lane's first chunk, and the pair's terms
        if (sl * 32 < a.padded_dim) {
          const auto* src0 = reinterpret_cast<const uint32_t*>(a.levels.row(0, pos)) + sl * b0;
#pragma unroll
          for (uint32_t i = 0; i < 4; i++) {
            if (i < b0) { w0s[i] = src0[i]; }
          }
        }
        if (sl == 0) {
          qpv  = a.qp[q];
          cqv  = a.cq[static_cast<int64_t>(q) * a.n_lists + L];
          qn2v = a.qn2[q];
          cnv  = a.center_norms[L];
          rmv  = a.max_residual_norms[L];
        }
      }
#pragma unroll
      for (int u = 0; u < kRows; u++) {
        if (dst[u] != ~0u) { *reinterpret_cast<uint4*>(slot + dst[u]) = v[u]; }
      }
    }
    if constexpr (Staged) { __syncwarp(); }
    // 2. the code of levels 0..level against the query
    const float* uq = a.u + static_cast<int64_t>(q) * a.padded_dim;
    float s         = 0.f;
    for (uint32_t d0 = sl * 32; valid && d0 < a.padded_dim; d0 += S * 32) {
      // 32 dimensions: b_j words of every level j
      int two_y[32];
#pragma unroll
      for (int i = 0; i < 32; i++) {
        two_y[i] = 0;
      }
      for (uint32_t j = 0; j <= a.level; j++) {
        const uint32_t b  = a.layout.bits[j];
        uint32_t words[9] = {};
        if (Staged && j == 0 && d0 == sl * 32) {
#pragma unroll
          for (uint32_t i = 0; i < 4; i++) {
            if (i < b) { words[i] = w0s[i]; }
          }
        } else {
          const uint8_t* row =
            j == 0 || !Staged ? a.levels.row(static_cast<int>(j), pos) : slot + a.slot_offset[j];
          const auto* src = reinterpret_cast<const uint32_t*>(row) + d0 / 32 * b;
          for (uint32_t i = 0; i < b; i++) {
            words[i] = src[i];
          }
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
    for (int o = S / 2; o > 0; o >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    if (sl != 0 || !valid) { continue; }
    if constexpr (!Staged) {
      qpv  = a.qp[q];
      cqv  = a.cq[static_cast<int64_t>(q) * a.n_lists + L];
      qn2v = a.qn2[q];
      cnv  = a.center_norms[L];
      rmv  = a.max_residual_norms[L];
    }
    const pair_terms pt = make_pair_terms(cqv, qn2v, qpv.qn, cnv, rmv, a.kappa, a.gamma_dim, a.l2);
    const uint8_t* frow =
      Staged ? slot + a.slot_offset[a.level] : a.levels.row(static_cast<int>(a.level), pos);
    const float4 f = *reinterpret_cast<const float4*>(frow + a.factor_offset);
    const float d  = 0.5f * s;
    // the fp32 sum, and the rotated query against the exact rotation of q (covered by the slack)
    const float re = __fmul_ru(__fmul_ru(static_cast<float>(a.gamma_padded), f.w), qpv.qn);
    float est;
    float2 iv;
    const int dcs = decide(f, pt, d, d, a.eps0, re, qpv, est, iv);
    if (dcs > 0) {
      if (a.refine_accepted) {
        append_one(q, key, a.undecided, a.accept, iv);
      } else if (a.exact) {
        append_one(q, key, a.check, a.accept, iv);
      } else {
        a.accept.push(q, a.ids[pos], score_to_distance(a.l2, a.cosine, est));
      }
    } else if (dcs == 0) {
      append_one(q, key, a.undecided, a.accept, iv);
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
  /**
   * Rows gathered from a row file, one chunk of them. The pairs of `in` sorted by row are given by
   * their dataset ids `pair_rows`, their queries `pair_queries` and their row slots `pair_slots`
   * (1 + the index of the row among the batch's distinct rows); the chunk's pairs are positions
   * [pair_bounds[0], pair_bounds[1]), and the row of slot `s` starts at element
   * `row_offsets[s - slot0]` of `rows`. `pair_bounds == nullptr`: the rows are not gathered, and
   * every pair of `in` is decided, its row found through `ids`.
   */
  const int64_t* pair_bounds   = nullptr;
  const uint64_t* pair_rows    = nullptr;
  const uint32_t* pair_queries = nullptr;
  const int64_t* pair_slots    = nullptr;
  const uint64_t* row_offsets  = nullptr;
  int64_t slot0                = 0;
  /**
   * The pairs of `in` regrouped by row (rows in device memory, see exact_regroup_kernel): pair `w`
   * is `(query << 32) | position`, for `w` in [0, key_count(in)). nullptr: `in` read per query.
   */
  const uint64_t* flat_pairs = nullptr;
  /**
   * With `flat_pairs`: the rows the pairs read at least (`regroup_taken`, row bytes `dim *
   * sizeof(T)`) for the regrouped pairs to be decided; with fewer, the pairs of `in` are decided
   * query by query (exact_regroup_kernel exits at once, exact_kernel decides them).
   */
  uint64_t regroup_min_bytes = 0;
  /**
   * Test hook (null: none): [0] counts the launches that decided the regrouped pairs, [1] sums
   * the exact-level pairs of the regroup's launches (exact_regroup_kernel).
   */
  unsigned long long* regroup_probe = nullptr;
  const id_map_t* ids;  ///< the id map
  /**
   * The rows are in the index's order (`row_order::index`): `rows` is indexed by position, and the
   * gathered `pair_rows` are positions, whose dataset ids come from `ids`.
   */
  bool by_position = false;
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
 * The in-range decision of the exact level on a pair's fp32 sums (s = <q, x> or |x - q|^2,
 * sa = sum |q x|, xx = |x|^2 for the cosine metric) with an a-priori rounding margin: 1 in, -1
 * out, 0 inside the margin (decided in fp64). `distance` is the fp32-sum distance.
 */
__device__ inline auto exact_decide(int metric,
                                    float s,
                                    float sa,
                                    float xx,
                                    const query_params& qpv,
                                    double gamma_dim,
                                    double& distance) -> int
{
  const double g = gamma_dim + 0x1p-22;
  const double r = static_cast<double>(qpv.radius);
  int dcs        = 0;
  distance       = 0;
  if (metric == 0) {
    const double mg = g * sa;
    if (s - mg >= r) {
      dcs = 1;
    } else if (s + mg < r) {
      dcs = -1;
    }
    distance = s;
  } else if (metric == 1) {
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
  return dcs;
}

/** Where the exact level reads its pairs (see exact_args). */
enum class exact_input {
  keys,      ///< `in`, query by query
  gathered,  ///< one chunk of rows gathered from a file, the pairs sorted by row
  flat,      ///< `flat_pairs`, `in` regrouped by row (rows in device memory)
};

/**
 * The exact level. A warp takes P consecutive pairs at a time (P = 1 to 32, from the number of
 * pairs, the same for every warp) and computes their fp32 sums one pair after the other with all
 * its lanes (lane l sums dimensions l, l + 32, ..., then a butterfly). Lane i then decides pair i
 * with an a-priori rounding margin (the fp64 arithmetic of the decision runs once per pair, not on
 * every lane). The pairs inside the margin are recomputed in fp64 by the whole warp from the
 * caller's fp32 query and the stored row and compared with double(radius), the reference the
 * exact mode is defined against. The accepted pairs are then pushed at once.
 *
 * With rows gathered from a file, the pairs are one chunk's, sorted by row, and come with their
 * queries and dataset ids (the id map is not read again). Cosine rows are normalized on the fly
 * (the row's norm comes from the same pass); a zero-norm row or query has no cosine and is never in
 * range (range_search.hpp). A pair's decision and distance depend only on its query and row, not
 * on the order the pairs come in (`In`). `Refusing`: a.accept.refusing().
 */
template <typename T, exact_input In, bool Refusing>
__device__ __forceinline__ void exact_pairs(const exact_args<T>& a)
{
  // the regroup's device-side decision: the flat pairs or the per-query keys, never both
  if constexpr (In != exact_input::gathered) {
    const bool flat = a.flat_pairs != nullptr &&
                      regroup_taken(a.in, uint64_t{a.dim} * sizeof(T), a.regroup_min_bytes);
    if (flat != (In == exact_input::flat)) { return; }
    if (In == exact_input::flat && a.regroup_probe != nullptr && blockIdx.x == 0 &&
        threadIdx.x == 0) {
      atomicAdd(a.regroup_probe, 1ull);
    }
  }
  const int lane          = threadIdx.x & 31;
  constexpr bool gathered = In == exact_input::gathered;  // a.pair_bounds != nullptr
  const int64_t begin     = gathered ? a.pair_bounds[0] : 0;
  const int64_t m         = gathered ? a.pair_bounds[1] - begin : key_count(a.in);
  const int64_t warp0     = (blockIdx.x * int64_t{blockDim.x} + threadIdx.x) >> 5;
  const int64_t n_warps   = (int64_t{gridDim.x} * blockDim.x) >> 5;
  int P                   = 1;  // pairs per warp step: as many as keep every warp busy
  while (P < 32 && int64_t{2 * P} * n_warps <= m) {
    P *= 2;
  }
  uint32_t qc = 0;  // the query of this warp's pairs, moving forward
  for (int64_t w0 = warp0 * P; w0 < m; w0 += n_warps * P) {
    const int np = static_cast<int>(min<int64_t>(P, m - w0));
    float my_s = 0.f, my_sa = 0.f, my_xx = 0.f;
    uint32_t my_q = 0;
    int64_t my_id = 0;
    const T* my_x = nullptr;
    bool my_pair  = false;  // this lane holds a pair to decide
    for (int pi = 0; pi < np; pi++) {
      uint32_t q = 0;
      int64_t id = 0;
      const T* x = nullptr;
      if constexpr (gathered) {
        const int64_t s = begin + w0 + pi;
        q               = a.pair_queries[s];
        id              = static_cast<int64_t>(a.pair_rows[s]);
        if (a.by_position) { id = a.ids[id]; }
        x = a.rows + a.row_offsets[a.pair_slots[s] - a.slot0];
      } else {
        int64_t pos = 0;
        if constexpr (In == exact_input::flat) {
          const uint64_t pair = a.flat_pairs[w0 + pi];
          pos                 = static_cast<uint32_t>(pair);
          q                   = static_cast<uint32_t>(pair >> 32);
        } else {
          pos = key_position(key_at_after(a.in, w0 + pi, qc));
          q   = qc;
        }
        id = a.ids[pos];
        x  = a.rows + (a.by_position ? pos : id) * a.dim;
      }
      const float* qv = a.metric == 2 ? a.queries + static_cast<int64_t>(q) * a.dim
                                      : a.qs + static_cast<int64_t>(q) * a.padded_dim;
      float s = 0.f, sa = 0.f, xx = 0.f;
      if (a.metric == 2) {
        for (uint32_t i = lane; i < a.dim; i += 32) {
          const float df = row_value(x, i) - qv[i];
          s              = fmaf(df, df, s);
        }
      } else if (a.metric == 0) {
        for (uint32_t i = lane; i < a.dim; i += 32) {
          const float xi = row_value(x, i);
          const float qi = qv[i];
          s              = fmaf(qi, xi, s);
          sa             = fmaf(fabsf(qi), fabsf(xi), sa);
        }
      } else {
        for (uint32_t i = lane; i < a.dim; i += 32) {
          const float xi = row_value(x, i);
          const float qi = qv[i];
          s              = fmaf(qi, xi, s);
          sa             = fmaf(fabsf(qi), fabsf(xi), sa);
          xx             = fmaf(xi, xi, xx);
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, o);
      }
      if (a.metric != 2) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          sa += __shfl_xor_sync(0xffffffffu, sa, o);
        }
      }
      if (a.metric == 1) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          xx += __shfl_xor_sync(0xffffffffu, xx, o);
        }
      }
      if (lane == pi) {
        my_s    = s;
        my_sa   = sa;
        my_xx   = xx;
        my_q    = q;
        my_id   = id;
        my_x    = x;
        my_pair = true;
      }
    }
    // lane i decides pair i
    const bool mine = my_pair;
    double distance = 0;
    int dcs =
      mine ? exact_decide(a.metric, my_s, my_sa, my_xx, a.qp[my_q], a.gamma_dim, distance) : -1;
    // the pairs inside the margin: fp64 from the caller's query and the stored row, whole warp
    uint32_t todo = __ballot_sync(0xffffffffu, mine && dcs == 0);
    while (todo != 0) {
      const int pi = __ffs(todo) - 1;
      todo &= todo - 1;
      const auto x =
        reinterpret_cast<const T*>(__shfl_sync(0xffffffffu, reinterpret_cast<uintptr_t>(my_x), pi));
      const uint32_t q = __shfl_sync(0xffffffffu, my_q, pi);
      const float* q0  = a.queries + static_cast<int64_t>(q) * a.dim;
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
      if (lane == pi) {
        const double r = static_cast<double>(a.qp[q].radius);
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
    warp_push_any<Refusing>(mine && dcs > 0, my_q, my_id, static_cast<float>(distance), a.accept);
  }
}

/** The exact level of `in` (`Gathered` false) or of a gathered chunk (see exact_pairs). */
template <typename T, bool Gathered, bool Refusing>
RAFT_KERNEL exact_kernel(exact_args<T> a)
{
  exact_pairs<T, Gathered ? exact_input::gathered : exact_input::keys, Refusing>(a);
}

/** Threads of the exact kernels. */
constexpr int kExactThreads = 256;

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
