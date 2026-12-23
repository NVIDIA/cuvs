/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "probe_plan.cuh"

#include "../../../core/nvtx.hpp"

#include <raft/core/detail/macros.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <cstring>

namespace cuvs::neighbors::detail::range {

namespace kernels {

constexpr int kScoreTile = 64;  // queries and lists per block of centroid_scores
constexpr int kScoreK    = 16;  // dimensions per shared-memory stage

/**
 * out[q, l] = <queries[q], centers[l]>, each accumulated with fmaf in increasing dimension order.
 * The result of a (query, list) pair does not depend on the other queries of the batch or on the
 * tiling, unlike a cuBLAS GEMM whose algorithm may change with the batch size.
 * 256 threads, each computing a 4 x 4 block of a 64 x 64 tile.
 */
RAFT_KERNEL __launch_bounds__(256) centroid_scores(const float* __restrict__ queries,
                                                   int64_t n_queries,
                                                   const float* __restrict__ centers,
                                                   int64_t n_lists,
                                                   int64_t dim,
                                                   float* __restrict__ out)
{
  __shared__ float qs[kScoreK][kScoreTile];
  __shared__ float cs[kScoreK][kScoreTile];
  const int tx = threadIdx.x % 16, ty = threadIdx.x / 16;
  const int64_t q_base = int64_t(blockIdx.y) * kScoreTile;
  const int64_t l_base = int64_t(blockIdx.x) * kScoreTile;
  float acc[4][4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      acc[i][j] = 0.f;
    }
  }
  for (int64_t k0 = 0; k0 < dim; k0 += kScoreK) {
#pragma unroll
    for (int e = threadIdx.x; e < kScoreK * kScoreTile; e += 256) {
      const int r = e / kScoreK, k = e % kScoreK;
      const int64_t qi = q_base + r, li = l_base + r, kd = k0 + k;
      qs[k][r] = (qi < n_queries && kd < dim) ? queries[qi * dim + kd] : 0.f;
      cs[k][r] = (li < n_lists && kd < dim) ? centers[li * dim + kd] : 0.f;
    }
    __syncthreads();
    const int kmax = static_cast<int>(dim - k0 < kScoreK ? dim - k0 : kScoreK);
    for (int k = 0; k < kmax; k++) {
      float a[4], b[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        a[i] = qs[k][ty * 4 + i];
        b[i] = cs[k][tx * 4 + i];
      }
#pragma unroll
      for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int64_t qi = q_base + ty * 4 + i;
    if (qi >= n_queries) { continue; }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int64_t li = l_base + tx * 4 + j;
      if (li < n_lists) { out[qi * n_lists + li] = acc[i][j]; }
    }
  }
}

/**
 * |x|^2 of one row by one warp (every lane gets lane 0's value): per-lane fmaf sums over the
 * elements lane, lane + 32, ..., then a butterfly. The planner's |q|^2 always comes from here.
 */
__device__ __forceinline__ float warp_sqnorm(const float* __restrict__ x, int64_t dim, int lane)
{
  float s = 0.f;
  for (int64_t i = lane; i < dim; i += 32) {
    const float v = x[i];
    s             = fmaf(v, v, s);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
  }
  return __shfl_sync(0xffffffffu, s, 0);
}

/** |q|^2 for every query, one warp per query. */
RAFT_KERNEL query_sqnorms(const float* __restrict__ queries,
                          int64_t n_queries,
                          int64_t dim,
                          float* __restrict__ out)
{
  const int64_t q = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane  = threadIdx.x % 32;
  if (q >= n_queries) { return; }
  const float s = warp_sqnorm(queries + q * dim, dim, lane);
  if (lane == 0) { out[q] = s; }
}

constexpr int kSkinnyLists = 64;  // lists (one per thread) per CTA of the skinny kernel
constexpr int kSkinnyChunk = 32;  // dimensions per shared-memory stage

/**
 * Centroid scores of a small batch (at most kB queries), one thread per list, with exactly the
 * per-element arithmetic of `centroid_scores` (fmaf in increasing dimension order from 0), so a
 * query gets the same bits whichever kernel its batch uses. The centers are read once, coalesced,
 * through shared memory; the queries are broadcast from shared memory.
 *
 * kNorms: the list's |c_L| is computed from the same reads, bit for bit as `row_norms` (32
 * strided partial sums, combined in the order of lane 0 of its butterfly), and written to
 * `center_norms_out`; otherwise it is read from `center_norms` (for the probe).
 * kProbe: the probe epilogue of `plan_probe` follows (gap, margin, probe bits), and since a thread
 * sees every query of the batch for its list, it writes the list's probing-query count directly.
 */
template <int kB, bool kNorms, bool kProbe>
RAFT_KERNEL __launch_bounds__(kSkinnyLists) skinny_scores(const float* __restrict__ queries,
                                                          int n_queries,
                                                          const float* __restrict__ centers,
                                                          int n_lists,
                                                          int64_t dim,
                                                          float* __restrict__ out,
                                                          const float* __restrict__ center_norms,
                                                          float* __restrict__ center_norms_out,
                                                          const uint32_t* __restrict__ list_sizes,
                                                          const float* __restrict__ radii,
                                                          int64_t n_radii,
                                                          const float* __restrict__ margins,
                                                          int64_t n_margins,
                                                          cuvs::distance::DistanceType metric,
                                                          const float* __restrict__ spreads,
                                                          float center_scale,
                                                          float* __restrict__ query_sqnorms_out,
                                                          uint32_t* __restrict__ probe_mask,
                                                          int32_t* __restrict__ list_query_counts)
{
  constexpr int kWarps       = kSkinnyLists / 32;
  constexpr int kRowsPerWarp = kSkinnyLists / kWarps;
  __shared__ float cs[kSkinnyChunk][kSkinnyLists + 1];
  __shared__ alignas(16) float qs[kSkinnyChunk][kB];  // dimension-major: 16-byte loads of 4 queries
  __shared__ float s_qn2[kB], s_radius[kB], s_margin[kB];
  const int t = threadIdx.x, lane = t % 32, warp = t / 32;
  const int64_t l0   = int64_t(blockIdx.x) * kSkinnyLists;
  const int64_t list = l0 + t;
  if constexpr (kProbe) {
    const bool sq = probe_needs_sqnorms(metric, spreads);
#pragma unroll
    for (int g = warp; g < kB; g += kWarps) {
      const float qn2 = sq && g < n_queries ? warp_sqnorm(queries + g * dim, dim, lane) : 0.f;
      if (lane == 0) {
        s_qn2[g]    = qn2;
        s_radius[g] = g < n_queries ? radius_at(radii, n_radii, g) : 0.f;
        s_margin[g] = g < n_queries ? margin_at(margins, n_margins, g) : 0.f;
        if (sq && blockIdx.x == 0 && g < n_queries) { query_sqnorms_out[g] = qn2; }
      }
    }
  }
  float acc[kB];
#pragma unroll
  for (int g = 0; g < kB; g++) {
    acc[g] = 0.f;
  }
  float sn[kNorms ? 32 : 1];  // the 32 lane sums of row_norms: element d goes to sum d % 32
#pragma unroll
  for (int k = 0; k < (kNorms ? 32 : 1); k++) {
    sn[k] = 0.f;
  }
  for (int64_t d0 = 0; d0 < dim; d0 += kSkinnyChunk) {
    const int kc = static_cast<int>(dim - d0 < kSkinnyChunk ? dim - d0 : kSkinnyChunk);
    __syncthreads();  // the previous chunk is consumed
    {
      // every warp loads its rows (lane = dimension), all loads in flight before the stores
      float v[kRowsPerWarp];
#pragma unroll
      for (int i = 0; i < kRowsPerWarp; i++) {
        const int64_t l = l0 + warp + i * kWarps;
        v[i]            = l < n_lists && lane < kc ? centers[l * dim + d0 + lane] : 0.f;
      }
#pragma unroll
      for (int i = 0; i < kRowsPerWarp; i++) {
        cs[lane][warp + i * kWarps] = v[i];
      }
    }
#pragma unroll
    for (int i = 0; i < (kB * kSkinnyChunk + kSkinnyLists - 1) / kSkinnyLists; i++) {
      const int e = t + i * kSkinnyLists;
      if (e < kB * kSkinnyChunk) {
        const int g = e % kB, k = e / kB;
        qs[k][g] = g < n_queries && k < kc ? queries[g * dim + d0 + k] : 0.f;
      }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < kSkinnyChunk; k++) {
      if (k < kc) {
        const float c = cs[k][t];
        if constexpr (kNorms) { sn[k] = fmaf(c, c, sn[k]); }
        if constexpr (kB % 4 == 0) {
#pragma unroll
          for (int g = 0; g < kB; g += 4) {
            const float4 q4 = *reinterpret_cast<const float4*>(&qs[k][g]);
            acc[g]          = fmaf(q4.x, c, acc[g]);
            acc[g + 1]      = fmaf(q4.y, c, acc[g + 1]);
            acc[g + 2]      = fmaf(q4.z, c, acc[g + 2]);
            acc[g + 3]      = fmaf(q4.w, c, acc[g + 3]);
          }
        } else {
#pragma unroll
          for (int g = 0; g < kB; g++) {
            acc[g] = fmaf(qs[k][g], c, acc[g]);
          }
        }
      }
    }
  }
  const bool valid = list < n_lists;
  float cn         = 0.f;
  if constexpr (kNorms) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
      for (int j = 0; j < o; j++) {
        sn[j] = sn[j] + sn[j + o];
      }
    }
    cn = sqrtf(sn[0]);
    if (valid && center_norms_out != nullptr) { center_norms_out[list] = cn; }
  } else if constexpr (kProbe) {
    if (valid) { cn = center_norms[list]; }
  }
  if (valid) {
#pragma unroll
    for (int g = 0; g < kB; g++) {
      if (g < n_queries) { out[int64_t(g) * n_lists + list] = acc[g]; }
    }
  }
  if constexpr (kProbe) {
    const uint32_t size = valid ? list_sizes[list] : 0u;
    const int n_words   = raft::div_rounding_up_safe(n_lists, 32);
    int32_t count       = 0;
#pragma unroll
    for (int g = 0; g < kB; g++) {
      if (g < n_queries) {
        bool probe = false;
        if (size > 0) {
          probe = probe_gap_rule(metric,
                                 spreads,
                                 list,
                                 center_scale * acc[g],
                                 center_scale * cn,
                                 s_qn2[g],
                                 s_radius[g]) <= s_margin[g];
        }
        count += probe ? 1 : 0;
        const uint32_t bits = __ballot_sync(0xffffffffu, probe);
        const int64_t w0    = l0 + warp * 32;
        if (lane == 0 && w0 < n_lists) { probe_mask[int64_t(g) * n_words + w0 / 32] = bits; }
      }
    }
    if (valid) { list_query_counts[list] = count; }
  }
}

/**
 * Gap, margin and probe bit of every (query, list) pair.
 * Block (32, 8): x = list within a 32-list tile, y = query.
 */
RAFT_KERNEL plan_probe(const float* __restrict__ centroid_scores,
                       const float* __restrict__ query_sqnorms,
                       const float* __restrict__ center_norms,
                       const uint32_t* __restrict__ list_sizes,
                       const float* __restrict__ radii,
                       int64_t n_radii,
                       const float* __restrict__ margins,
                       int64_t n_margins,
                       cuvs::distance::DistanceType metric,
                       const float* __restrict__ spreads,
                       float center_scale,
                       int n_queries,
                       int n_lists,
                       uint32_t* __restrict__ probe_mask,
                       int32_t* __restrict__ list_query_counts)
{
  const int list = blockIdx.x * 32 + threadIdx.x;
  const int q    = blockIdx.y * blockDim.y + threadIdx.y;
  bool probe     = false;
  if (q < n_queries && list < n_lists && list_sizes[list] > 0) {
    const float radius = radius_at(radii, n_radii, q);
    const float cs     = center_scale * centroid_scores[int64_t(q) * n_lists + list];
    const float cn     = center_scale * center_norms[list];
    const float gap    = probe_gap_rule(
      metric, spreads, list, cs, cn, query_sqnorms != nullptr ? query_sqnorms[q] : 0.f, radius);
    probe = gap <= margin_at(margins, n_margins, q);
    if (probe) { atomicAdd(list_query_counts + list, 1); }
  }
  const uint32_t bits = __ballot_sync(0xffffffffu, probe);
  if (threadIdx.x == 0 && q < n_queries) {
    probe_mask[int64_t(q) * raft::div_rounding_up_safe(n_lists, 32) + blockIdx.x] = bits;
  }
}

constexpr int kScanThreads = 512;
constexpr int kScanItems   = 16;  // lists per thread and pass: 8192 lists per pass

/** The buckets of a plan's lists (see probe_plan_params), passed by value to the plan kernels. */
struct plan_buckets {
  int n                      = 1;   ///< buckets in use
  int qpu[kMaxPlanBuckets]   = {};  ///< queries per unit of each bucket
  int above[kMaxPlanBuckets] = {};  ///< bucket k > 0: lists probed by more than above[k]
  int shift[kMaxPlanBuckets] = {};  ///< log2(qpu[k]), or -1

  /** The bucket of a list probed by `count` queries. */
  [[nodiscard]] __device__ __forceinline__ auto of(int32_t count) const -> int
  {
    int k = 0;
#pragma unroll
    for (int j = 1; j < kMaxPlanBuckets; j++) {
      k += (j < n && count > above[j]) ? 1 : 0;
    }
    return k;
  }
  /** Queries per unit of bucket `k` (selected, not indexed: the struct stays in registers). */
  [[nodiscard]] __device__ __forceinline__ auto qpu_of(int k) const -> int
  {
    int v = qpu[0];
#pragma unroll
    for (int j = 1; j < kMaxPlanBuckets; j++) {
      v = k == j ? qpu[j] : v;
    }
    return v;
  }
  /** log2 of the queries per unit of bucket `k`, or -1 (selected, as qpu_of). */
  [[nodiscard]] __device__ __forceinline__ auto shift_of(int k) const -> int
  {
    int v = shift[0];
#pragma unroll
    for (int j = 1; j < kMaxPlanBuckets; j++) {
      v = k == j ? shift[j] : v;
    }
    return v;
  }
};

/** The buckets of a plan's parameters. */
inline auto buckets_of(const probe_plan_params& p) -> plan_buckets
{
  auto log2_or = [](uint32_t v) { return v > 0 && (v & (v - 1)) == 0 ? __builtin_ctz(v) : -1; };
  plan_buckets b;
  b.qpu[0]   = static_cast<int>(p.queries_per_unit);
  b.shift[0] = log2_or(p.queries_per_unit);
  for (int k = 0; k + 1 < kMaxPlanBuckets && p.bucket_queries_per_unit[k] > 0; k++) {
    b.qpu[b.n]   = static_cast<int>(p.bucket_queries_per_unit[k]);
    b.above[b.n] = p.bucket_above[k];
    b.shift[b.n] = log2_or(p.bucket_queries_per_unit[k]);
    b.n++;
  }
  return b;
}

/** Running sums of the list scan: probing queries, and the units of each of NB buckets. */
template <int NB>
struct scan_pair {
  int64_t queries;
  int64_t units[NB];
};
template <int NB>
__device__ __forceinline__ auto add(const scan_pair<NB>& a, const scan_pair<NB>& b) -> scan_pair<NB>
{
  scan_pair<NB> r{a.queries + b.queries, {}};
#pragma unroll
  for (int k = 0; k < NB; k++) {
    r.units[k] = a.units[k] + b.units[k];
  }
  return r;
}

static_assert(kMaxPlanBuckets <= 3, "the plan scan takes its counters two at a time, in two scans");

/** Two running sums: the block scans take the counters two at a time (the shape of one scan). */
struct scan2 {
  int64_t a, b;
};
struct scan2_sum {
  __device__ __forceinline__ scan2 operator()(const scan2& x, const scan2& y) const
  {
    return {x.a + y.a, x.b + y.b};
  }
};

/** `N` consecutive values from `p[i0]` (zero past `n`); 16-byte loads where possible. */
template <typename T, int N>
__device__ __forceinline__ void load_run(const T* __restrict__ p, int64_t i0, int64_t n, T (&v)[N])
{
  static_assert(sizeof(T) == 4 && N % 4 == 0);
  if (i0 + N <= n && reinterpret_cast<uintptr_t>(p + i0) % 16 == 0) {
#pragma unroll
    for (int j = 0; j < N; j += 4) {
      const uint4 w = __ldg(reinterpret_cast<const uint4*>(p + i0 + j));
      memcpy(v + j, &w, 16);
    }
  } else {
#pragma unroll
    for (int j = 0; j < N; j++) {
      v[j] = i0 + j < n ? p[i0 + j] : T{0};
    }
  }
}

/**
 * The work of a list probed by `c` queries in a plan scan: its bucket, query groups and units (the
 * unit shape is a power of two in practice: shifts instead of integer divisions).
 */
template <int NB>
__device__ __forceinline__ void list_work(int32_t c,
                                          uint32_t size,
                                          const plan_buckets& buckets,
                                          int rows_per_unit,
                                          int r_shift,
                                          int& bucket,
                                          int32_t& groups,
                                          int32_t& units)
{
  bucket          = NB == 1 ? 0 : buckets.of(c);
  const int qpu   = buckets.qpu_of(bucket);
  const int shift = buckets.shift_of(bucket);
  groups          = shift >= 0 ? (c + qpu - 1) >> shift : raft::div_rounding_up_safe(c, qpu);
  const int32_t tiles =
    r_shift >= 0 ? static_cast<int32_t>((size + uint32_t(rows_per_unit) - 1) >> r_shift)
                 : static_cast<int32_t>(raft::div_rounding_up_safe<uint32_t>(size, rows_per_unit));
  units = groups * tiles;
}

/**
 * One CTA of kScanThreads threads: exclusive scans over the lists of the probing-query counts (list
 * -> queries offsets) and of the unit counts of each bucket (unit offsets within the bucket), plus
 * the totals and statistics. Each thread takes `kScanItems` consecutive lists per pass (coalesced
 * 16-byte loads and stores, all issued at once).
 */
template <int NB>
RAFT_KERNEL __launch_bounds__(kScanThreads) plan_scan(const int32_t* __restrict__ list_query_counts,
                                                      const uint32_t* __restrict__ list_sizes,
                                                      int n_lists,
                                                      int rows_per_unit,
                                                      plan_buckets buckets,
                                                      int32_t* __restrict__ list_query_offsets,
                                                      int64_t* __restrict__ list_unit_offsets,
                                                      int32_t* __restrict__ n_units,
                                                      int64_t* __restrict__ stats)
{
  using scan_t      = cub::BlockScan<scan2, kScanThreads>;
  using reduce_t    = cub::BlockReduce<int64_t, kScanThreads>;
  auto log2_or      = [](int v) { return v > 0 && (v & (v - 1)) == 0 ? __ffs(v) - 1 : -1; };
  const int r_shift = log2_or(rows_per_unit);
  __shared__ union {
    typename scan_t::TempStorage scan;
    typename reduce_t::TempStorage reduce;
  } tmp;
  scan_pair<NB> carry{};
  int64_t rows = 0, streamed = 0;
  for (int64_t p0 = 0; p0 < n_lists; p0 += int64_t(kScanThreads) * kScanItems) {
    const int64_t l0 = p0 + int64_t(threadIdx.x) * kScanItems;
    int32_t c[kScanItems];
    uint32_t size[kScanItems];
    load_run(list_query_counts, l0, n_lists, c);
    load_run(list_sizes, l0, n_lists, size);
    int32_t units[kScanItems];
    scan_pair<NB> own{};
#pragma unroll
    for (int j = 0; j < kScanItems; j++) {
      // the bucket is recomputed from the count where needed (fewer live registers than an array)
      int bucket;
      int32_t g;
      list_work<NB>(c[j], size[j], buckets, rows_per_unit, r_shift, bucket, g, units[j]);
      own.queries += c[j];
#pragma unroll
      for (int k = 0; k < NB; k++) {
        own.units[k] += bucket == k ? units[j] : 0;
      }
      rows += int64_t(c[j]) * size[j];
      streamed += int64_t(g) * size[j];
    }
    // scan (queries, bucket 0), then (bucket 1, bucket 2) if the plan has buckets
    scan_pair<NB> excl, total;
    {
      scan2 e, t;
      scan_t(tmp.scan).ExclusiveScan(scan2{own.queries, own.units[0]}, e, scan2{}, scan2_sum{}, t);
      __syncthreads();
      excl.queries   = e.a;
      excl.units[0]  = e.b;
      total.queries  = t.a;
      total.units[0] = t.b;
    }
    if constexpr (NB > 1) {
      scan2 e, t;
      const scan2 v{own.units[1], NB > 2 ? own.units[NB > 2 ? 2 : 1] : 0};
      scan_t(tmp.scan).ExclusiveScan(v, e, scan2{}, scan2_sum{}, t);
      __syncthreads();
      excl.units[1]  = e.a;
      total.units[1] = t.a;
      if constexpr (NB > 2) {
        excl.units[2]  = e.b;
        total.units[2] = t.b;
      }
    }
    // c becomes the exclusive query offsets (int32: at most n_queries * n_lists, checked by the
    // plan), and the unit offsets (64-bit) count within each bucket
    scan_pair<NB> run = add(carry, excl);
    int64_t ou[kScanItems];
#pragma unroll
    for (int j = 0; j < kScanItems; j++) {
      const int32_t cj = c[j];
      const int bucket = NB == 1 ? 0 : buckets.of(cj);
      c[j]             = static_cast<int32_t>(run.queries);
      run.queries += cj;
#pragma unroll
      for (int k = 0; k < NB; k++) {
        if (bucket == k) {
          ou[j] = run.units[k];
          run.units[k] += units[j];
        }
      }
    }
    if (l0 + kScanItems <= n_lists &&
        reinterpret_cast<uintptr_t>(list_query_offsets + l0) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(list_unit_offsets + l0) % 16 == 0) {
#pragma unroll
      for (int j = 0; j < kScanItems; j += 4) {
        uint4 wq;
        memcpy(&wq, c + j, 16);
        *reinterpret_cast<uint4*>(list_query_offsets + l0 + j) = wq;
      }
#pragma unroll
      for (int j = 0; j < kScanItems; j += 2) {
        uint4 wu;
        memcpy(&wu, ou + j, 16);
        *reinterpret_cast<uint4*>(list_unit_offsets + l0 + j) = wu;
      }
    } else {
#pragma unroll
      for (int j = 0; j < kScanItems; j++) {
        if (l0 + j < n_lists) {
          list_query_offsets[l0 + j] = c[j];
          list_unit_offsets[l0 + j]  = ou[j];
        }
      }
    }
    carry = add(carry, total);
  }
  const int64_t r = reduce_t(tmp.reduce).Sum(rows);
  __syncthreads();
  const int64_t st = reduce_t(tmp.reduce).Sum(streamed);
  if (threadIdx.x == 0) {
    constexpr int64_t kMax = std::numeric_limits<int32_t>::max();
    int64_t units          = 0;
    for (int k = 0; k < NB; k++) {
      units += carry.units[k];
      n_units[k] = static_cast<int32_t>(carry.units[k] < kMax ? carry.units[k] : kMax);
    }
    for (int k = NB; k < kMaxPlanBuckets; k++) {
      n_units[k] = 0;
    }
    list_query_offsets[n_lists] = static_cast<int32_t>(carry.queries);
    list_unit_offsets[n_lists]  = units;
    stats[kProbedPairs]         = carry.queries;
    stats[kUnits]               = units;
    stats[kScannedRows]         = r;
    stats[kStreamedRows]        = st;
  }
}

constexpr int kTileThreads = 256;
constexpr int kTileItems   = static_cast<int>(kPlanTileLists / kTileThreads);  // lists per thread
static_assert(kTileThreads * kTileItems == kPlanTileLists && kTileItems % 4 == 0);

/** A published counter of another CTA's tile (read past L1, after the status word). */
__device__ __forceinline__ auto load_published(const int64_t* p) -> int64_t
{
  return *reinterpret_cast<const volatile int64_t*>(p);
}

/**
 * The plan scan of a one-query plan (see make_plan_units): the same results as plan_scan, bit for
 * bit (integer sums), from one CTA per tile of kPlanTileLists lists.
 *
 * A CTA takes its tile from a ticket (so a tile only waits for tiles that running CTAs hold,
 * whatever the order in which CTAs start), scans its lists as plan_scan does, publishes its
 * aggregate, and its first warp looks back over the tiles before it (Merrill and Garland,
 * "Single-pass parallel prefix scan with decoupled look-back", 2016): a window of 32 tiles at a
 * time, each lane waiting for its tile's status word, summing aggregates up to the nearest
 * inclusive prefix. A tile publishes its counters, fences, then sets its status word; a reader
 * reads the status word, fences, then the counters. The ticket and the status words are zeroed by
 * make_plan_units before every launch. The last tile writes the totals and the statistics.
 * `aggregates_only` (tests): tiles past the first publish their aggregates only, so every look-back
 * walks back to the first tile (every window, and the lanes past the first tile).
 */
template <int NB>
RAFT_KERNEL __launch_bounds__(kTileThreads)
  plan_scan_tiles(const int32_t* __restrict__ list_query_counts,
                  const uint32_t* __restrict__ list_sizes,
                  int n_lists,
                  int rows_per_unit,
                  plan_buckets buckets,
                  uint32_t* __restrict__ tile_status,  // [1 + n_tiles]: the ticket, the statuses
                  int64_t* __restrict__ tile_aggregate,
                  int64_t* __restrict__ tile_inclusive,
                  int32_t* __restrict__ list_query_offsets,
                  int64_t* __restrict__ list_unit_offsets,
                  int32_t* __restrict__ n_units,
                  int64_t* __restrict__ stats,
                  bool aggregates_only)
{
  using scan_t      = cub::BlockScan<scan2, kTileThreads>;
  using reduce_t    = cub::BlockReduce<scan2, kTileThreads>;
  constexpr int F   = kPlanTileFields;
  constexpr int kQ  = 0;                    // field of the probes
  constexpr int kU  = 1;                    // fields of the units of the buckets: kU + k
  constexpr int kR  = 1 + kMaxPlanBuckets;  // rows, then streamed rows
  auto log2_or      = [](int v) { return v > 0 && (v & (v - 1)) == 0 ? __ffs(v) - 1 : -1; };
  const int r_shift = log2_or(rows_per_unit);
  const int n_tiles = static_cast<int>((n_lists + kPlanTileLists - 1) / kPlanTileLists);
  __shared__ union {
    typename scan_t::TempStorage scan;
    typename reduce_t::TempStorage reduce;
  } tmp;
  __shared__ uint32_t s_tile;
  __shared__ int64_t s_agg[F];
  __shared__ int64_t s_prefix[F];
  if (threadIdx.x == 0) { s_tile = atomicAdd(tile_status, 1u); }
  __syncthreads();
  if (s_tile >= static_cast<uint32_t>(n_tiles)) { return; }
  const int tile   = static_cast<int>(s_tile);
  uint32_t* status = tile_status + 1;

  // the tile's lists, as plan_scan scans them
  const int64_t l0 = int64_t(tile) * kPlanTileLists + int64_t(threadIdx.x) * kTileItems;
  int32_t c[kTileItems];
  uint32_t size[kTileItems];
  load_run(list_query_counts, l0, n_lists, c);
  load_run(list_sizes, l0, n_lists, size);
  int32_t units[kTileItems];
  scan_pair<NB> own{};
  int64_t rows = 0, streamed = 0;
#pragma unroll
  for (int j = 0; j < kTileItems; j++) {
    int bucket;
    int32_t g;
    list_work<NB>(c[j], size[j], buckets, rows_per_unit, r_shift, bucket, g, units[j]);
    own.queries += c[j];
#pragma unroll
    for (int k = 0; k < NB; k++) {
      own.units[k] += bucket == k ? units[j] : 0;
    }
    rows += int64_t(c[j]) * size[j];
    streamed += int64_t(g) * size[j];
  }
  scan_pair<NB> excl, total;
  {
    scan2 e, t;
    scan_t(tmp.scan).ExclusiveScan(scan2{own.queries, own.units[0]}, e, scan2{}, scan2_sum{}, t);
    __syncthreads();
    excl.queries   = e.a;
    excl.units[0]  = e.b;
    total.queries  = t.a;
    total.units[0] = t.b;
  }
  if constexpr (NB > 1) {
    scan2 e, t;
    const scan2 v{own.units[1], NB > 2 ? own.units[NB > 2 ? 2 : 1] : 0};
    scan_t(tmp.scan).ExclusiveScan(v, e, scan2{}, scan2_sum{}, t);
    __syncthreads();
    excl.units[1]  = e.a;
    total.units[1] = t.a;
    if constexpr (NB > 2) {
      excl.units[2]  = e.b;
      total.units[2] = t.b;
    }
  }
  const scan2 rs = reduce_t(tmp.reduce).Reduce(scan2{rows, streamed}, scan2_sum{});
  if (threadIdx.x == 0) {
    s_agg[kQ] = total.queries;
#pragma unroll
    for (int k = 0; k < kMaxPlanBuckets; k++) {
      s_agg[kU + k] = k < NB ? total.units[k < NB ? k : 0] : 0;
    }
    s_agg[kR]     = rs.a;
    s_agg[kR + 1] = rs.b;
  }
  __syncthreads();

  // publish, then look back (the first warp)
  if (threadIdx.x < 32) {
    const int lane = threadIdx.x;
    int64_t pre[F];
#pragma unroll
    for (int f = 0; f < F; f++) {
      pre[f] = 0;
    }
    if (lane == 0) {
      int64_t* dst = (tile == 0 ? tile_inclusive : tile_aggregate) + int64_t(tile) * F;
#pragma unroll
      for (int f = 0; f < F; f++) {
        dst[f] = s_agg[f];
      }
      __threadfence();
      *reinterpret_cast<volatile uint32_t*>(status + tile) = tile == 0 ? 2u : 1u;
    }
    if (tile > 0) {
      for (int top = tile - 1;; top -= 32) {
        const int t = top - lane;
        uint32_t st = 2;  // past the first tile: nothing to add, and the window ends there
        if (t >= 0) {
          do {
            st = *reinterpret_cast<volatile uint32_t*>(status + t);
          } while (st == 0);
          __threadfence();
        }
        const uint32_t inclusive = __ballot_sync(0xffffffffu, st == 2);
        const int stop           = inclusive != 0 ? __ffs(inclusive) - 1 : 32;
        int64_t v[F];
#pragma unroll
        for (int f = 0; f < F; f++) {
          v[f] = 0;
        }
        if (t >= 0 && lane <= stop) {
          const int64_t* src = (lane == stop ? tile_inclusive : tile_aggregate) + int64_t(t) * F;
#pragma unroll
          for (int f = 0; f < F; f++) {
            v[f] = load_published(src + f);
          }
        }
#pragma unroll
        for (int f = 0; f < F; f++) {
#pragma unroll
          for (int d = 16; d > 0; d >>= 1) {
            v[f] += __shfl_down_sync(0xffffffffu, v[f], d);
          }
          pre[f] += v[f];
        }
        if (inclusive != 0) { break; }
      }
      if (lane == 0 && !aggregates_only) {
        int64_t* dst = tile_inclusive + int64_t(tile) * F;
#pragma unroll
        for (int f = 0; f < F; f++) {
          dst[f] = pre[f] + s_agg[f];
        }
        __threadfence();
        *reinterpret_cast<volatile uint32_t*>(status + tile) = 2u;
      }
    }
    if (lane == 0) {
#pragma unroll
      for (int f = 0; f < F; f++) {
        s_prefix[f] = pre[f];
      }
    }
  }
  __syncthreads();

  // the tile's offsets, as plan_scan writes them
  scan_pair<NB> run{};
  run.queries = s_prefix[kQ] + excl.queries;
#pragma unroll
  for (int k = 0; k < NB; k++) {
    run.units[k] = s_prefix[kU + k] + excl.units[k];
  }
  int64_t ou[kTileItems];
#pragma unroll
  for (int j = 0; j < kTileItems; j++) {
    const int32_t cj = c[j];
    const int bucket = NB == 1 ? 0 : buckets.of(cj);
    c[j]             = static_cast<int32_t>(run.queries);
    run.queries += cj;
#pragma unroll
    for (int k = 0; k < NB; k++) {
      if (bucket == k) {
        ou[j] = run.units[k];
        run.units[k] += units[j];
      }
    }
  }
  if (l0 + kTileItems <= n_lists &&
      reinterpret_cast<uintptr_t>(list_query_offsets + l0) % 16 == 0 &&
      reinterpret_cast<uintptr_t>(list_unit_offsets + l0) % 16 == 0) {
#pragma unroll
    for (int j = 0; j < kTileItems; j += 4) {
      uint4 wq;
      memcpy(&wq, c + j, 16);
      *reinterpret_cast<uint4*>(list_query_offsets + l0 + j) = wq;
    }
#pragma unroll
    for (int j = 0; j < kTileItems; j += 2) {
      uint4 wu;
      memcpy(&wu, ou + j, 16);
      *reinterpret_cast<uint4*>(list_unit_offsets + l0 + j) = wu;
    }
  } else {
#pragma unroll
    for (int j = 0; j < kTileItems; j++) {
      if (l0 + j < n_lists) {
        list_query_offsets[l0 + j] = c[j];
        list_unit_offsets[l0 + j]  = ou[j];
      }
    }
  }

  // the totals and statistics, from the last tile (as plan_scan's thread 0 writes them)
  if (tile == n_tiles - 1 && threadIdx.x == 0) {
    constexpr int64_t kMax = std::numeric_limits<int32_t>::max();
    int64_t all_units      = 0;
    for (int k = 0; k < NB; k++) {
      const int64_t u = s_prefix[kU + k] + s_agg[kU + k];
      all_units += u;
      n_units[k] = static_cast<int32_t>(u < kMax ? u : kMax);
    }
    for (int k = NB; k < kMaxPlanBuckets; k++) {
      n_units[k] = 0;
    }
    const int64_t queries       = s_prefix[kQ] + s_agg[kQ];
    list_query_offsets[n_lists] = static_cast<int32_t>(queries);
    list_unit_offsets[n_lists]  = all_units;
    stats[kProbedPairs]         = queries;
    stats[kUnits]               = all_units;
    stats[kScannedRows]         = s_prefix[kR] + s_agg[kR];
    stats[kStreamedRows]        = s_prefix[kR + 1] + s_agg[kR + 1];
  }
}

/**
 * Warps over the lists (grid-stride): the list -> queries CSR (ascending queries) and the list's
 * work units (those of a list in bucket k after every unit of the buckets before it).
 */
RAFT_KERNEL plan_fill(const uint32_t* __restrict__ probe_mask,
                      const uint32_t* __restrict__ list_sizes,
                      const int32_t* __restrict__ list_query_offsets,
                      const int64_t* __restrict__ list_unit_offsets,
                      int n_queries,
                      int n_lists,
                      int rows_per_unit,
                      plan_buckets buckets,
                      const int32_t* __restrict__ n_units,
                      bool tile_major,
                      int32_t* __restrict__ list_queries,
                      int32_t* __restrict__ unit_list,
                      int32_t* __restrict__ unit_row0,
                      int32_t* __restrict__ unit_query0,
                      int64_t unit_capacity)
{
  const int lane    = threadIdx.x % 32;
  const int n_warps = int(int64_t(gridDim.x) * blockDim.x / 32);
  for (int list = int((int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32); list < n_lists;
       list += n_warps) {
    const int32_t begin = list_query_offsets[list];
    const int32_t count = list_query_offsets[list + 1] - begin;
    if (count == 0) { continue; }
    const int n_words = raft::div_rounding_up_safe(n_lists, 32);
    int32_t pos       = begin;
    for (int q0 = 0; q0 < n_queries; q0 += 32) {
      const int q = q0 + lane;
      const bool bit =
        q < n_queries && ((probe_mask[int64_t(q) * n_words + list / 32] >> (list % 32)) & 1u);
      const uint32_t bits = __ballot_sync(0xffffffffu, bit);
      if (bit) { list_queries[pos + __popc(bits & ((1u << lane) - 1u))] = q; }
      pos += __popc(bits);
    }
    if (unit_capacity == 0) { continue; }  // the scans decode the units (plan_unit_at)
    // the units of a list in bucket k follow every unit of the buckets before it
    const int bucket     = buckets.of(count);
    const int qpu        = buckets.qpu_of(bucket);
    const int32_t tiles  = raft::div_rounding_up_safe<uint32_t>(list_sizes[list], rows_per_unit);
    const int32_t groups = raft::div_rounding_up_safe(count, qpu);
    const int32_t units  = groups * tiles;
    int64_t first        = list_unit_offsets[list];
    for (int k = 0; k < bucket; k++) {
      first += n_units[k];
    }
    for (int32_t k = lane; k < units; k += 32) {
      const int64_t u = int64_t(first) + k;
      if (u < unit_capacity) {
        const int32_t tile  = tile_major ? k / groups : k % tiles;
        const int32_t group = tile_major ? k % groups : k / tiles;
        unit_list[u]        = list;
        unit_row0[u]        = rows_per_unit * tile;
        unit_query0[u]      = begin + qpu * group;
      }
    }
  }
}

/** Euclidean norm of every row, one warp per row. */
RAFT_KERNEL row_norms(const float* __restrict__ x,
                      int64_t n_rows,
                      int64_t dim,
                      float* __restrict__ out)
{
  const int64_t r = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane  = threadIdx.x % 32;
  if (r >= n_rows) { return; }
  float s = 0.f;
  for (int64_t i = lane; i < dim; i += 32) {
    const float v = x[r * dim + i];
    s             = fmaf(v, v, s);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
  }
  if (lane == 0) { out[r] = sqrtf(s); }
}

}  // namespace kernels

namespace {

/** The probe inputs and outputs of the skinny kernel (see kernels::skinny_scores). */
struct skinny_probe {
  const uint32_t* list_sizes;
  const float* radii;
  int64_t n_radii;
  const float* margins;
  int64_t n_margins;
  cuvs::distance::DistanceType metric;
  const float* spreads;
  float center_scale;
  float* query_sqnorms;
  uint32_t* probe_mask;
  int32_t* list_query_counts;
};

template <int kB, bool kNorms, bool kProbe>
void launch_skinny_b(raft::resources const& res,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
                     float* out,
                     const float* center_norms,
                     float* center_norms_out,
                     const skinny_probe& p)
{
  const int64_t n_lists = centers.extent(0);
  kernels::skinny_scores<kB, kNorms, kProbe>
    <<<raft::div_rounding_up_safe<int64_t>(n_lists, kernels::kSkinnyLists),
       kernels::kSkinnyLists,
       0,
       raft::resource::get_cuda_stream(res).get()>>>(queries.data_handle(),
                                                     static_cast<int>(queries.extent(0)),
                                                     centers.data_handle(),
                                                     static_cast<int>(n_lists),
                                                     centers.extent(1),
                                                     out,
                                                     center_norms,
                                                     center_norms_out,
                                                     p.list_sizes,
                                                     p.radii,
                                                     p.n_radii,
                                                     p.margins,
                                                     p.n_margins,
                                                     p.metric,
                                                     p.spreads,
                                                     p.center_scale,
                                                     p.query_sqnorms,
                                                     p.probe_mask,
                                                     p.list_query_counts);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** The skinny kernel for a batch of at most kSkinnyMaxQueries queries. */
template <bool kNorms, bool kProbe>
void launch_skinny(raft::resources const& res,
                   raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                   raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
                   float* out,
                   const float* center_norms,
                   float* center_norms_out,
                   const skinny_probe* probe)
{
  const skinny_probe p = probe != nullptr ? *probe : skinny_probe{};
  const int64_t b      = queries.extent(0);
  if (b <= 1) {
    launch_skinny_b<1, kNorms, kProbe>(
      res, queries, centers, out, center_norms, center_norms_out, p);
  } else if (b <= 2) {
    launch_skinny_b<2, kNorms, kProbe>(
      res, queries, centers, out, center_norms, center_norms_out, p);
  } else if (b <= 4) {
    launch_skinny_b<4, kNorms, kProbe>(
      res, queries, centers, out, center_norms, center_norms_out, p);
  } else if (b <= 8) {
    launch_skinny_b<8, kNorms, kProbe>(
      res, queries, centers, out, center_norms, center_norms_out, p);
  } else {
    launch_skinny_b<16, kNorms, kProbe>(
      res, queries, centers, out, center_norms, center_norms_out, p);
  }
}

}  // namespace

void compute_row_norms(raft::resources const& res,
                       raft::device_matrix_view<const float, int64_t, raft::row_major> x,
                       raft::device_vector_view<float, int64_t> norms)
{
  RAFT_EXPECTS(norms.extent(0) == x.extent(0), "One norm per row");
  if (x.extent(0) == 0) { return; }
  auto stream                = raft::resource::get_cuda_stream(res);
  constexpr int kThreads     = 256;
  const int64_t rows_per_cta = kThreads / 32;
  kernels::
    row_norms<<<raft::div_rounding_up_safe(x.extent(0), rows_per_cta), kThreads, 0, stream.get()>>>(
      x.data_handle(), x.extent(0), x.extent(1), norms.data_handle());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void compute_row_sqnorms(raft::resources const& res,
                         raft::device_matrix_view<const float, int64_t, raft::row_major> x,
                         float* sqnorms)
{
  const int64_t n = x.extent(0);
  if (n == 0) { return; }
  constexpr int kThreads = 256;
  kernels::query_sqnorms<<<raft::div_rounding_up_safe<int64_t>(n, kThreads / 32),
                           kThreads,
                           0,
                           raft::resource::get_cuda_stream(res).get()>>>(
    x.data_handle(), n, x.extent(1), sqnorms);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void compute_centroid_scores(
  raft::resources const& res,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
  float* out)
{
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> stage("range::centroid_scores");
  const int64_t n_queries = queries.extent(0), n_lists = centers.extent(0);
  if (n_queries == 0 || n_lists == 0) { return; }
  if (n_queries <= kSkinnyMaxQueries) {
    launch_skinny<false, false>(res, queries, centers, out, nullptr, nullptr, nullptr);
    return;
  }
  RAFT_EXPECTS(raft::div_rounding_up_safe<int64_t>(n_queries, kernels::kScoreTile) <= 65535,
               "Too many queries for one centroid-score launch");
  dim3 grid(raft::div_rounding_up_safe<int64_t>(n_lists, kernels::kScoreTile),
            raft::div_rounding_up_safe<int64_t>(n_queries, kernels::kScoreTile));
  kernels::centroid_scores<<<grid, 256, 0, raft::resource::get_cuda_stream(res).get()>>>(
    queries.data_handle(), n_queries, centers.data_handle(), n_lists, centers.extent(1), out);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void make_probe_plan(raft::resources const& res,
                     cuvs::distance::DistanceType metric,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
                     raft::device_vector_view<const float, int64_t> center_norms,
                     raft::device_vector_view<const uint32_t, int64_t> list_sizes,
                     raft::device_vector_view<const float, int64_t> radii,
                     std::optional<raft::device_vector_view<const float, int64_t>> margins,
                     probe_plan& plan,
                     const float* list_spreads,
                     float center_scale)
{
  const int64_t n_queries = queries.extent(0);
  const int64_t n_lists   = centers.extent(0);
  const int64_t dim       = centers.extent(1);
  RAFT_EXPECTS(queries.extent(1) == dim, "Query and center dimensions differ");
  RAFT_EXPECTS(plan.n_lists == n_lists && plan.n_queries >= n_queries,
               "The probe plan is too small for this batch");
  RAFT_EXPECTS(radii.extent(0) == 1 || radii.extent(0) == n_queries,
               "radii must hold one radius per query, or a single radius");
  RAFT_EXPECTS(!margins.has_value() || margins->extent(0) == 1 || margins->extent(0) == n_queries,
               "probe margins must hold one margin per query, or a single margin");
  RAFT_EXPECTS(center_norms.extent(0) == n_lists || center_norms.extent(0) == 0,
               "One center norm per list, or none");
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> stage("range::probe");
  auto stream            = raft::resource::get_cuda_stream(res);
  const bool sq          = probe_needs_sqnorms(metric, list_spreads);
  const bool norms_given = center_norms.extent(0) == n_lists && n_lists > 0;
  if (n_queries > 0 && n_queries <= kSkinnyMaxQueries) {
    // one kernel: scores (and |c_L| when not given), |q|^2, probe bits and per-list counts
    skinny_probe p{list_sizes.data_handle(),
                   radii.data_handle(),
                   radii.extent(0),
                   margins.has_value() ? margins->data_handle() : nullptr,
                   margins.has_value() ? margins->extent(0) : 0,
                   metric,
                   list_spreads,
                   center_scale,
                   plan.query_sqnorms.data(),
                   plan.probe_mask.data(),
                   plan.list_query_counts.data()};
    if (norms_given) {
      launch_skinny<false, true>(res,
                                 queries,
                                 centers,
                                 plan.centroid_scores.data(),
                                 center_norms.data_handle(),
                                 nullptr,
                                 &p);
    } else {
      launch_skinny<true, true>(
        res, queries, centers, plan.centroid_scores.data(), nullptr, plan.center_norms.data(), &p);
    }
    make_plan_units(res, list_sizes, n_queries, plan);
    return;
  }
  if (!norms_given && n_lists > 0) {
    compute_row_norms(
      res,
      centers,
      raft::make_device_vector_view<float, int64_t>(plan.center_norms.data(), n_lists));
  }
  const float* cnorms = norms_given ? center_norms.data_handle() : plan.center_norms.data();
  RAFT_CUDA_TRY(
    cudaMemsetAsync(plan.list_query_counts.data(), 0, sizeof(int32_t) * n_lists, stream.get()));
  if (n_queries == 0) {
    RAFT_CUDA_TRY(cudaMemsetAsync(
      plan.list_query_offsets.data(), 0, sizeof(int32_t) * (n_lists + 1), stream.get()));
    RAFT_CUDA_TRY(
      cudaMemsetAsync(plan.n_units.data(), 0, kMaxPlanBuckets * sizeof(int32_t), stream.get()));
    RAFT_CUDA_TRY(
      cudaMemsetAsync(plan.stats.data(), 0, sizeof(int64_t) * kNumPlanStats, stream.get()));
    return;
  }

  compute_centroid_scores(res, queries, centers, plan.centroid_scores.data());
  if (sq) { compute_row_sqnorms(res, queries, plan.query_sqnorms.data()); }
  {
    dim3 block(32, 8);
    dim3 grid(raft::div_rounding_up_safe<int64_t>(n_lists, 32),
              raft::div_rounding_up_safe<int64_t>(n_queries, 8));
    kernels::plan_probe<<<grid, block, 0, stream.get()>>>(
      plan.centroid_scores.data(),
      sq ? plan.query_sqnorms.data() : nullptr,
      cnorms,
      list_sizes.data_handle(),
      radii.data_handle(),
      radii.extent(0),
      margins.has_value() ? margins->data_handle() : nullptr,
      margins.has_value() ? margins->extent(0) : 0,
      metric,
      list_spreads,
      center_scale,
      static_cast<int>(n_queries),
      static_cast<int>(n_lists),
      plan.probe_mask.data(),
      plan.list_query_counts.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  make_plan_units(res, list_sizes, n_queries, plan);
}

void make_plan_units(raft::resources const& res,
                     raft::device_vector_view<const uint32_t, int64_t> list_sizes,
                     int64_t n_queries,
                     probe_plan& plan,
                     bool tile_scan,
                     bool tile_aggregates_only)
{
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> stage("range::plan_units");
  const int64_t n_lists = plan.n_lists;
  RAFT_EXPECTS(list_sizes.extent(0) == n_lists, "One list size per list");
  RAFT_EXPECTS(n_queries <= plan.n_queries, "The probe plan is too small for this batch");
  auto stream        = raft::resource::get_cuda_stream(res);
  const auto buckets = kernels::buckets_of(plan.params);
  // a plan without buckets scans one unit counter (its scan is on the path of every batch); one
  // with two takes the three-counter scan, which measured faster than a two-counter one
  const int64_t n_tiles = raft::div_rounding_up_safe<int64_t>(n_lists, kPlanTileLists);
  if (tile_scan && n_queries == 1 && n_tiles > 0 &&
      plan.tile_status.size() == static_cast<size_t>(1 + n_tiles)) {
    // one query: one CTA per tile of lists, chained by a look-back whose ticket and status words
    // are zeroed here, on every call
    RAFT_CUDA_TRY(cudaMemsetAsync(
      plan.tile_status.data(), 0, plan.tile_status.size() * sizeof(uint32_t), stream.get()));
    const auto scan_tiles =
      buckets.n == 1 ? kernels::plan_scan_tiles<1> : kernels::plan_scan_tiles<kMaxPlanBuckets>;
    scan_tiles<<<static_cast<unsigned>(n_tiles), kernels::kTileThreads, 0, stream.get()>>>(
      plan.list_query_counts.data(),
      list_sizes.data_handle(),
      static_cast<int>(n_lists),
      static_cast<int>(plan.params.rows_per_unit),
      buckets,
      plan.tile_status.data(),
      plan.tile_aggregate.data(),
      plan.tile_inclusive.data(),
      plan.list_query_offsets.data(),
      plan.list_unit_offsets.data(),
      plan.n_units.data(),
      plan.stats.data(),
      tile_aggregates_only);
  } else {
    const auto plan_scan =
      buckets.n == 1 ? kernels::plan_scan<1> : kernels::plan_scan<kMaxPlanBuckets>;
    plan_scan<<<1, kernels::kScanThreads, 0, stream.get()>>>(
      plan.list_query_counts.data(),
      list_sizes.data_handle(),
      static_cast<int>(n_lists),
      static_cast<int>(plan.params.rows_per_unit),
      buckets,
      plan.list_query_offsets.data(),
      plan.list_unit_offsets.data(),
      plan.n_units.data(),
      plan.stats.data());
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  {
    constexpr int kThreads = 256;
    const int64_t sms      = raft::resource::get_device_properties(res).multiProcessorCount;
    kernels::plan_fill<<<std::clamp<int64_t>(
                           raft::div_rounding_up_safe<int64_t>(n_lists, kThreads / 32), 1, 4 * sms),
                         kThreads,
                         0,
                         stream.get()>>>(plan.probe_mask.data(),
                                         list_sizes.data_handle(),
                                         plan.list_query_offsets.data(),
                                         plan.list_unit_offsets.data(),
                                         static_cast<int>(n_queries),
                                         static_cast<int>(n_lists),
                                         static_cast<int>(plan.params.rows_per_unit),
                                         buckets,
                                         plan.n_units.data(),
                                         plan.params.tile_major,
                                         plan.list_queries.data(),
                                         plan.unit_list.data(),
                                         plan.unit_row0.data(),
                                         plan.unit_query0.data(),
                                         plan.unit_capacity);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

}  // namespace cuvs::neighbors::detail::range
