/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../detail/range/probe_plan.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <raft/core/error.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

/** The most buckets of a batch's lists by their number of probing queries (a plan's buckets). */
constexpr int kScanBuckets = 3;

/**
 * The scan kernels and query-group sizes picked for a batch: `kernel` with groups of `group`
 * queries for the lists of bucket 0 (every list without further buckets), and for each further
 * bucket k + 1 (`bucket_group[k] > 0`), the lists probed by more than `bucket_above[k]` queries
 * of the batch, the tensor-core scan with groups of `bucket_group[k]` (see plan_scan_kernel).
 */
struct scan_choice {
  scan_kernel kernel                      = scan_kernel::dp4a;
  uint32_t group                          = 1;
  uint32_t bucket_group[kScanBuckets - 1] = {};
  int32_t bucket_above[kScanBuckets - 1]  = {};
};

/** What the scan planner needs to know about the device. */
struct scan_device {
  int compute_capability  = 0;  ///< major * 10 + minor
  size_t max_dynamic_smem = 0;  ///< opt-in dynamic shared memory per block, bytes
};

/** Dynamic shared memory of the tensor-core scan: the int8 query block, padded rows. */
constexpr auto mma_scan_smem(uint32_t group, uint32_t padded_dim) -> size_t
{
  return static_cast<size_t>(group) * (padded_dim + 16);
}

/** Upper bound of the tensor-core scan's static shared memory per query of the group, bytes. */
constexpr size_t kMmaScanStaticSmemPerQuery = 64;

/**
 * Queries above which a list's scan takes the tensor cores, and above which it takes 32-query
 * groups instead of 16. The rule is per list, by its number of probing queries, for every padded
 * dimension: dp4a's work per row grows with the queries present and the tensor cores' does not, so
 * a list probed by a few queries is cheaper on CUDA cores, and a list probed by more is cheaper in
 * one tensor-core group, of 16 queries up to 16 and of 32 above. Measured basis (sm_120, 2-bit
 * level 0, 16,384 Lloyd lists, calibrated margins; thresholds 2 / 4 / 8 / 16 swept): 4 was the best
 * or within 1% of the best on deep-10M (D = 128) at b = 128 and 1024 and on wiki_all-10M (D = 768)
 * at b = 16 and 128, r10 to r10k; 8 was 12-18% slower than 4 on wiki at b = 16 (r1k, r10k), and 16
 * was 4% slower at deep r1k b = 128. Re-tune per architecture.
 */
constexpr int32_t kDp4aListQueries  = 4;
constexpr int32_t kMma16ListQueries = 16;

/**
 * The level-0 scan kernels for a batch of `n_queries` queries (host-only heuristic).
 *
 * - An explicit `kernel` or `group` wins and applies to every list (`group` 1 / 2 / 4 / 8: dp4a,
 *   16 / 32 / 64: mma).
 * - Otherwise the choice is per list, from the number of the batch's queries probing it (the probe
 *   plan's per-list counts, on the device), in up to three buckets: integer dot products on CUDA
 *   cores (dp4a, in the batch's dp4a group) for the lists probed by at most kDp4aListQueries
 *   queries, and integer tensor cores (m16n8k32 mma.sync) for the others, in 16-query groups up to
 *   kMma16ListQueries queries and in 32-query groups above. A batch of at most kDp4aListQueries
 *   queries scans every list with dp4a. 64-query groups are used only on request.
 * - The tensor-core kernel needs compute capability 8.0 (sm_80) or newer; older devices use dp4a
 *   for every list, also when the tensor cores are requested explicitly. Its group shrinks while
 *   the query block (group x (D + 16) bytes) exceeds the device's shared memory.
 *
 * A list is streamed once per query group, so the lists probed by most queries of a large batch
 * (large radii) want large groups, and the lists probed by a few queries want the CUDA cores' work
 * per present query: with one choice per batch, deep-10M at b = 128 and D = 128 took 27.65 ms per
 * call at r10k with dp4a groups of 8 and 18.41 ms with 32-query tensor-core groups, and 1.31 vs
 * 1.56 ms at r10 (sm_120, 16,384 lists, 2-bit level 0, calibrated margins). Every choice returns
 * the same answer (exact integer dot products, one shared epilogue).
 */
inline auto plan_scan_kernel(scan_kernel kernel,
                             uint32_t group,
                             int64_t n_queries,
                             uint32_t padded_dim,
                             const scan_device& dev) -> scan_choice
{
  const bool mma_ok = dev.compute_capability >= 80;
  auto fits         = [&](uint32_t g) {
    return mma_scan_smem(g, padded_dim) + g * kMmaScanStaticSmemPerQuery <= dev.max_dynamic_smem;
  };
  // the largest tensor-core group of at most g queries whose query block fits (0: none)
  auto fitting = [&](uint32_t g) {
    while (g > 16 && !fits(g)) {
      g /= 2;
    }
    return fits(g) ? g : 0u;
  };
  const uint32_t dp4a_group = n_queries <= 1 ? 1 : n_queries <= 2 ? 2 : n_queries <= 4 ? 4 : 8;
  scan_choice c;
  if (kernel == scan_kernel::automatic && group == 0) {
    c.kernel = scan_kernel::dp4a;
    c.group  = dp4a_group;
    if (mma_ok && n_queries > kDp4aListQueries && fitting(16) == 16) {
      c.bucket_group[0] = 16;
      c.bucket_above[0] = kDp4aListQueries;
      if (n_queries > kMma16ListQueries && fitting(32) == 32) {
        c.bucket_group[1] = 32;
        c.bucket_above[1] = kMma16ListQueries;
      }
    }
    return c;
  }
  if (kernel == scan_kernel::automatic) {
    kernel = group <= 8 ? scan_kernel::dp4a : scan_kernel::mma;
  }
  if (kernel == scan_kernel::mma && !mma_ok) {
    kernel = scan_kernel::dp4a;
    if (group > 8) { group = 8; }
  }
  c.kernel = kernel;
  if (kernel == scan_kernel::dp4a) {
    if (group != 0) {
      RAFT_EXPECTS(group == 1 || group == 2 || group == 4 || group == 8,
                   "ivf_rabitq range_search: the dp4a scan takes groups of 1, 2, 4 or 8 queries");
      c.group = group;
    } else {
      c.group = dp4a_group;
    }
    return c;
  }
  if (group != 0) {
    RAFT_EXPECTS(
      group == 16 || group == 32 || group == 64,
      "ivf_rabitq range_search: the tensor-core scan takes groups of 16, 32 or 64 queries");
  } else {
    group = (padded_dim >= 512 && n_queries > 32) ? 32 : 16;
  }
  c.group = fitting(group);
  if (c.group == 0) {  // very large D: CUDA cores
    c.kernel = scan_kernel::dp4a;
    c.group  = 8;
  }
  return c;
}

/** Rows of one list per scan work unit (16 per warp). */
constexpr uint32_t kScanWarps       = 8;
constexpr uint32_t kRowsPerScanUnit = 16 * kScanWarps;

// a scan bucket per plan bucket; first_unit (search_kernels.cuh) sums at most two buckets
static_assert(kScanBuckets == cuvs::neighbors::detail::range::kMaxPlanBuckets && kScanBuckets == 3,
              "scan buckets");

/** The work units of a probe plan for the scan kernels `choice`: a plan bucket per scan bucket. */
inline auto plan_params(const scan_choice& choice)
  -> cuvs::neighbors::detail::range::probe_plan_params
{
  cuvs::neighbors::detail::range::probe_plan_params pp;
  pp.rows_per_unit    = kRowsPerScanUnit;
  pp.queries_per_unit = choice.group;
  for (int k = 0; k + 1 < kScanBuckets; k++) {
    pp.bucket_queries_per_unit[k] = choice.bucket_group[k];
    pp.bucket_above[k]            = choice.bucket_above[k];
  }
  return pp;
}

/** Bounds of the default per-query capacity of the undecided-pair buffers. */
constexpr int64_t kMinDefaultBandCapacity = int64_t{1} << 14;
constexpr int64_t kMaxDefaultBandCapacity = int64_t{1} << 20;
/** The largest per-query capacity of one undecided-pair buffer. */
constexpr int64_t kMaxBandCapacity = int64_t{1} << 30;
/** The band budget of the memory estimate (bytes): that of a workspace with 4 GiB free. */
constexpr int64_t kBandBudget = int64_t{1} << 30;
/** Bytes per query and unit of band capacity: three buffers of 8-byte keys. */
constexpr int64_t kBandBytesPerPair = 24;

/**
 * Workspace the band buffers of one batch may take: a quarter of `free_workspace`, and at least
 * one query at the smallest default capacity.
 */
inline auto band_budget(uint64_t free_workspace) -> int64_t
{
  return std::max<int64_t>(static_cast<int64_t>(free_workspace / 4),
                           kBandBytesPerPair * kMinDefaultBandCapacity);
}

/**
 * Per-query capacity of each undecided-pair buffer: `band_capacity`, or by default an equal share
 * of `budget` for each query of a full batch (`max_batch` queries, 1024 when 0, at most
 * `n_queries`), between 2^14 and 2^20. A full batch then fits in the budget: the default splits a
 * batch only when the free workspace cannot hold it at 2^14 pairs per query.
 */
inline auto band_per_query(const range_search_params& params, int64_t n_queries, int64_t budget)
  -> uint32_t
{
  if (params.band_capacity > 0) {
    RAFT_EXPECTS(params.band_capacity <= kMaxBandCapacity,
                 "ivf_rabitq range_search: a query needs %lld undecided pairs per buffer, more "
                 "than 2^30; probe fewer lists or use a smaller radius",
                 static_cast<long long>(params.band_capacity));
    return static_cast<uint32_t>(params.band_capacity);
  }
  const int64_t full = std::max<int64_t>(
    1, std::min<int64_t>(n_queries, params.max_batch > 0 ? params.max_batch : 1024));
  return static_cast<uint32_t>(std::clamp<int64_t>(
    budget / (kBandBytesPerPair * full), kMinDefaultBandCapacity, kMaxDefaultBandCapacity));
}

/**
 * Queries per internal batch: `max_batch` (1024 when 0), at most what the band budget (bytes; one
 * query at least), the probe plan's int32 sizes and the launch grids allow.
 *
 * Every batch of b <= m queries (the returned m), a call's last and smaller batch included, has at
 * most INT32_MAX materialized units: groups(b) * per_grp, per_grp = ceil(n_rows /
 * kRowsPerScanUnit) + n_lists, with groups(b) = plan_params(plan_scan_kernel(.., b, ..))
 * .max_list_groups(b), the most query groups of one list. For the plans plan_scan_kernel gives,
 * groups(b) = ceil(b / g(b)), with g(b) the group of the last bucket: in the bucketed choice the
 * lists of an earlier bucket have one group (at most 4 queries in groups of the batch's dp4a group,
 * of at least min(b, 4); at most 16 in groups of 16). The loop bounds groups(m) * per_grp, and
 * groups(b) does not decrease with b (automatic: g(b) is the dp4a group of b, at least b, up to 4
 * queries, then 16 up to 16 queries and 32 above, or 16 when 32-query blocks do not fit, or 8
 * without the tensor cores; a constant for an explicit group; 16 up to 32 queries then 32 for the
 * explicit tensor cores), so the bound holds for every b <= m. Under the documented bounds
 * (n_rows < 2^31, n_lists <= 2^24), INT32_MAX / per_grp >= 63, so the loop stops by its second
 * pass.
 */
inline auto plan_batch(const range_search_params& params,
                       int64_t n_rows,
                       uint32_t n_lists,
                       uint32_t padded_dim,
                       uint32_t per_query,
                       int64_t budget,
                       const scan_device& dev) -> int64_t
{
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  int64_t m                   = params.max_batch > 0 ? params.max_batch : 1024;
  m = std::min<int64_t>(m, std::max<int64_t>(1, budget / (kBandBytesPerPair * int64_t{per_query})));
  m = std::min<int64_t>(m, kInt32Max / std::max<int64_t>(1, n_lists));
  m = std::min<int64_t>(m, int64_t{65535} * 8);  // grid.y of the certified probe kernel
  // the plan's unit arrays: max_list_groups(m) * (ceil(n_rows / rows_per_unit) + n_lists) units
  for (int i = 0; i < 3; i++) {
    const auto pp =
      plan_params(plan_scan_kernel(params.kernel, params.scan_group_size, m, padded_dim, dev));
    const int64_t per_grp = (n_rows + kRowsPerScanUnit - 1) / kRowsPerScanUnit + n_lists;
    if (pp.max_list_groups(m) <= kInt32Max / per_grp) { break; }
    m = std::max<int64_t>(1, int64_t{pp.last_queries_per_unit()} * (kInt32Max / per_grp));
  }
  return std::max<int64_t>(1, m);
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
