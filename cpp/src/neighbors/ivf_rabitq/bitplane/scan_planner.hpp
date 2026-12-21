/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <raft/core/error.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

/** The scan kernel and query-group size picked for a batch. */
struct scan_choice {
  scan_kernel kernel = scan_kernel::dp4a;
  uint32_t group     = 1;
};

/** What the scan planner needs to know about the device. */
struct scan_device {
  int compute_capability  = 0;  ///< major * 10 + minor
  size_t max_dynamic_smem = 0;  ///< opt-in dynamic shared memory per block, bytes
};

/**
 * The scan kernel and query-group size of a batch: an explicit `group` wins; otherwise the group
 * size is rounded up from the batch (integer dot products on CUDA cores).
 */
inline auto plan_scan_kernel(scan_kernel kernel,
                             uint32_t group,
                             int64_t n_queries,
                             uint32_t padded_dim,
                             const scan_device& dev) -> scan_choice
{
  (void)padded_dim;
  (void)dev;
  RAFT_EXPECTS(kernel != scan_kernel::mma,
               "ivf_rabitq range_search: the tensor-core scan is not available in this build");
  scan_choice c;
  c.kernel = scan_kernel::dp4a;
  if (group != 0) {
    RAFT_EXPECTS(group == 1 || group == 2 || group == 4 || group == 8,
                 "ivf_rabitq range_search: the dp4a scan takes groups of 1, 2, 4 or 8 queries");
    c.group = group;
  } else {
    c.group = n_queries <= 1 ? 1 : n_queries <= 2 ? 2 : n_queries <= 4 ? 4 : 8;
  }
  return c;
}

/** Rows of one list per scan work unit (16 per warp). */
constexpr uint32_t kScanWarps       = 8;
constexpr uint32_t kRowsPerScanUnit = 16 * kScanWarps;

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
 * most INT32_MAX materialized units: ceil(b / group(b)) * per_grp, per_grp = ceil(n_rows /
 * kRowsPerScanUnit) + n_lists. The loop bounds it at b = m; for b < m, ceil(b / group(b)) is at
 * most max(16, ceil(m / group(m))) (the group grows with b, and the count of groups drops only at
 * the dp4a -> mma switch), and the documented bounds (n_rows < 2^31, n_lists <= 2^24) give
 * INT32_MAX / per_grp >= 63 > 16. The loop stops by its second pass (machine-checked, with an
 * exhaustive check of plan_scan_kernel's groups).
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
  // the plan's unit arrays: ceil(m / group) * (ceil(n_rows / rows_per_unit) + n_lists) units
  for (int i = 0; i < 3; i++) {
    const auto choice = plan_scan_kernel(params.kernel, params.scan_group_size, m, padded_dim, dev);
    const int64_t per_grp = (n_rows + kRowsPerScanUnit - 1) / kRowsPerScanUnit + n_lists;
    const int64_t m_units = int64_t{choice.group} * (kInt32Max / per_grp);
    if (m <= m_units) { break; }
    m = std::max<int64_t>(1, m_units);
  }
  return std::max<int64_t>(1, m);
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
