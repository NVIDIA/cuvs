/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "probe_plan.cuh"
#include "range_common.cuh"

#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

/**
 * Probe-margin calibration for IVF range search (the gap rule with a split-conformal margin).
 *
 * For a tuning query q with true matches T_q at radius t, probing the lists with gap <= m covers
 * the matches whose list has gap <= m. So the smallest margin that covers ceil(coverage |T_q|) of
 * them is the ceil(coverage |T_q|)-th smallest gap among the lists of q's matches. The margin used
 * at search time is the split-conformal order statistic k = ceil((n + 1)(1 - alpha)) of these
 * per-query margins over the n tuning queries with matches, rounded up to the next float (+inf if
 * k > n). See ConANN (PVLDB 19(1), 2025) for conformally calibrated IVF probing; the guarantee is
 * marginal over queries distributed like the tuning queries.
 *
 * The kernels and the functions below are compiled once, in calibration.cu.
 */
namespace cuvs::neighbors::detail::range {

/** Largest number of calibration points. */
constexpr int kMaxCalibrationPoints = 32;

/**
 * The margins of a calibration, packed by value into kernel parameters (no host memory is read by
 * the kernel, so a captured CUDA graph does not depend on it). Radii are stored as monotone keys:
 * `key = -radius` for a similarity, `key = radius` otherwise, so a smaller key is more selective.
 */
struct margin_table {
  int n_points    = 0;
  bool similarity = false;
  float keys[kMaxCalibrationPoints];
  float margins[kMaxCalibrationPoints];

  /**
   * The margin of a radius: +inf without calibration points or outside the calibrated range, the
   * point's margin at a calibration radius, the larger margin of the two neighboring points in
   * between.
   */
  __host__ __device__ inline float margin(float radius) const
  {
    const float inf = std::numeric_limits<float>::infinity();
    if (n_points == 0) { return inf; }
    const float key = similarity ? -radius : radius;
    if (!(key >= keys[0] && key <= keys[n_points - 1])) { return inf; }
    int i = 0;
    while (i + 1 < n_points && keys[i + 1] <= key) {
      ++i;
    }
    if (keys[i] == key || i + 1 == n_points) { return margins[i]; }
    return margins[i] > margins[i + 1] ? margins[i] : margins[i + 1];
  }
};

/** Throws unless `params` are valid calibration parameters (checked before any use). */
inline void check_calibration_params(const cuvs::neighbors::range_calibration_params& params)
{
  RAFT_EXPECTS(!params.radii.empty(), "Calibration needs at least one radius");
  RAFT_EXPECTS(params.radii.size() <= static_cast<size_t>(kMaxCalibrationPoints),
               "A calibration can have at most %d radii",
               kMaxCalibrationPoints);
  for (auto r : params.radii) {
    RAFT_EXPECTS(std::isfinite(r), "Calibration radii must be finite");
  }
  RAFT_EXPECTS(params.coverage > 0 && params.coverage <= 1, "coverage must be in (0, 1]");
  RAFT_EXPECTS(params.alpha >= 0 && params.alpha < 1, "alpha must be in [0, 1)");
  RAFT_EXPECTS(params.list_spread_quantile > 0 && params.list_spread_quantile <= 1,
               "list_spread_quantile must be in (0, 1]");
}

/**
 * Throws unless `cal` is a well-formed calibration: a supported metric, at most
 * kMaxCalibrationPoints points with one margin each (and one tuning-query count each, or none for
 * a calibration made by hand), no NaN radius or margin, and coverage / alpha in range. Used before
 * a calibration is applied, written or accepted from a file.
 */
inline void validate_range_calibration(const cuvs::neighbors::range_calibration& cal)
{
  check_range_metric(cal.metric);
  RAFT_EXPECTS(cal.radii.size() <= static_cast<size_t>(kMaxCalibrationPoints),
               "A calibration can have at most %d points",
               kMaxCalibrationPoints);
  RAFT_EXPECTS(cal.margins.size() == cal.radii.size(),
               "A calibration needs one margin per calibration radius");
  RAFT_EXPECTS(cal.n_queries.empty() || cal.n_queries.size() == cal.radii.size(),
               "A calibration needs one tuning-query count per calibration radius, or none");
  for (size_t i = 0; i < cal.radii.size(); i++) {
    RAFT_EXPECTS(!std::isnan(cal.radii[i]), "Calibration radii must not be NaN");
    RAFT_EXPECTS(!std::isnan(cal.margins[i]), "Calibration margins must not be NaN");
  }
  for (auto n : cal.n_queries) {
    RAFT_EXPECTS(n >= 0, "Calibration tuning-query counts must not be negative");
  }
  RAFT_EXPECTS(cal.coverage >= 0 && cal.coverage <= 1, "Calibration coverage must be in [0, 1]");
  RAFT_EXPECTS(cal.alpha >= 0 && cal.alpha < 1, "Calibration alpha must be in [0, 1)");
  RAFT_EXPECTS(cal.rule == cuvs::neighbors::range_probe_rule::gap ||
                 cal.rule == cuvs::neighbors::range_probe_rule::cap,
               "Unknown calibration probe rule");
  if (cal.rule == cuvs::neighbors::range_probe_rule::cap) {
    RAFT_EXPECTS(cal.n_lists > 0 && cal.list_spreads.size() == cal.n_lists,
                 "A cap-rule calibration needs one spread per list of its index");
    for (auto v : cal.list_spreads) {
      RAFT_EXPECTS(v >= 0 && std::isfinite(v), "List spreads must be finite and non-negative");
    }
  } else {
    RAFT_EXPECTS(cal.list_spreads.empty(), "A gap-rule calibration has no list spreads");
  }
}

/** Packs a calibration into a margin table. */
inline auto make_margin_table(const cuvs::neighbors::range_calibration& cal) -> margin_table
{
  margin_table t;
  t.similarity = is_similarity(cal.metric);
  if (cal.empty()) { return t; }
  validate_range_calibration(cal);  // before sorting: no NaN keys
  std::vector<size_t> order(cal.radii.size());
  for (size_t i = 0; i < order.size(); i++) {
    order[i] = i;
  }
  auto key = [&](size_t i) { return t.similarity ? -cal.radii[i] : cal.radii[i]; };
  std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return key(a) < key(b); });
  t.n_points = static_cast<int>(order.size());
  for (int i = 0; i < t.n_points; i++) {
    t.keys[i]    = key(order[i]);
    t.margins[i] = cal.margins[order[i]];
  }
  return t;
}

/** The probe margins of a batch of radii, on the device (see
 * cuvs::neighbors::compute_probe_margins). */
void margins_from_calibration(raft::resources const& res,
                              const cuvs::neighbors::range_calibration& calibration,
                              raft::device_vector_view<const float, int64_t> radii,
                              raft::device_vector_view<float, int64_t> margins);

/**
 * A checksum of the centroids: the sum (mod 2^64) of a 64-bit mix of every element's index and
 * bits. It does not depend on the order of the reduction. Synchronizes with the host.
 *
 * Exported from libcuvs only for its unit tests (NEIGHBORS_ANN_IVF_FLAT_RANGE_TEST); not public
 * API.
 */
CUVS_EXPORT auto centers_checksum(
  raft::resources const& res,
  raft::device_matrix_view<const float, int64_t, raft::row_major> centers) -> uint64_t;

/**
 * Maps the ground-truth entries [first, first + n) to the lists holding their dataset indices (-1:
 * not in the index): writes `lists[0, n)` on the device, on the stream of the resources the
 * calibration runs on. `bytes_per_entry` is the workspace the mapping allocates per entry.
 */
struct gt_list_map {
  std::function<void(int64_t first, int64_t n, int32_t* lists)> map;
  size_t bytes_per_entry = 0;
};

/**
 * A lower bound of the calibration's workspace per ground-truth pair: every chunk of ground-truth
 * entries holds at most max(256, (free workspace) / (2 kCalibrationMinBytesPerPair)) of them (see
 * calibrate_margins).
 */
constexpr size_t kCalibrationMinBytesPerPair = 16;

/**
 * Computes the probe margins of an IVF index from tuning queries and their ground truth.
 *
 * Memory: the device workspace does not grow with the number of ground-truth pairs. Besides the
 * buffers of a batch of up to 1024 queries (centroid scores, a few values per query and calibration
 * point), the ground truth is walked in chunks of whole queries whose pairs fit half the workspace
 * free after those buffers (`raft::resource::get_workspace_free_bytes`), at 8 B per pair (list and
 * distance) plus the larger of the list mapping's workspace and 12 B (the gaps, sorted, and the
 * sort's temporaries). A query with more pairs than that is processed alone, in sub-chunks: its
 * margin is selected exactly by radix selection, its gaps recomputed in every pass. The result is
 * bit-identical for any workspace size.
 *
 * The ground-truth views (offsets, distances, and what `map_lists` reads) may be in device memory
 * or in device-accessible host memory (pinned or managed): each chunk is read in place, its
 * distances copied to the workspace.
 *
 * Host memory: a copy of `gt_offsets` (8 B per query), the per-query margins of every rule and
 * point (4 B each), and the margins and counts of one batch (8 B per query, rule and point);
 * nothing per pair.
 *
 * @param[in] res raft resources
 * @param[in] params calibration radii, coverage and alpha
 * @param[in] metric index metric
 * @param[in] queries fp32 tuning queries [n_queries, dim] (normalized for CosineExpanded)
 * @param[in] centers list centroids [n_lists, dim]
 * @param[in] center_norms Euclidean norms of the centroids [n_lists]
 * @param[in] gt_offsets ground-truth CSR row offsets [n_queries + 1], at a radius at least as loose
 *            as the loosest calibration radius
 * @param[in] map_lists maps ground-truth entries to their lists (-1: not in the index)
 * @param[in] gt_distances distance of every ground-truth neighbor
 * @param[in] list_sizes rows per list [n_lists] (with list_spreads)
 * @param[in] list_spreads per-list spreads of the cap rule [n_lists], or empty (the default).
 *            Without spreads (the bit-plane index) the result is a gap-rule calibration and
 *            `params.rule == cap` is an error; with spreads (IVF-Flat) the margins of both rules
 *            are computed and the rule whose margins probe fewer rows for the tuning queries
 *            (summed over the points) is kept, unless `params.rule` forces one
 * @param[in] center_scale the factor from `centers` (and `center_norms`) to the units of the
 *            queries, applied to every centroid score and center norm before the gap, as the
 *            planner does (make_probe_plan); the spreads must be in the units of the queries
 * @return the calibration
 *
 * The ground-truth CSR is validated (offsets non-negative, non-decreasing and within the entry
 * arrays). Exported from libcuvs only for its unit tests; not public API.
 */
CUVS_EXPORT auto calibrate_margins(
  raft::resources const& res,
  const cuvs::neighbors::range_calibration_params& params,
  cuvs::distance::DistanceType metric,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
  raft::device_vector_view<const float, int64_t> center_norms,
  raft::device_vector_view<const int64_t, int64_t> gt_offsets,
  const gt_list_map& map_lists,
  raft::device_vector_view<const float, int64_t> gt_distances,
  raft::device_vector_view<const uint32_t, int64_t> list_sizes = {},
  raft::device_vector_view<const float, int64_t> list_spreads  = {},
  float center_scale = 1.f) -> cuvs::neighbors::range_calibration;

/**
 * As above, with the list of every ground-truth entry given (`gt_lists`, the same size as
 * `gt_distances`; -1: not in the index).
 */
CUVS_EXPORT auto calibrate_margins(
  raft::resources const& res,
  const cuvs::neighbors::range_calibration_params& params,
  cuvs::distance::DistanceType metric,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
  raft::device_vector_view<const float, int64_t> center_norms,
  raft::device_vector_view<const int64_t, int64_t> gt_offsets,
  raft::device_vector_view<const int32_t, int64_t> gt_lists,
  raft::device_vector_view<const float, int64_t> gt_distances,
  raft::device_vector_view<const uint32_t, int64_t> list_sizes = {},
  raft::device_vector_view<const float, int64_t> list_spreads  = {},
  float center_scale = 1.f) -> cuvs::neighbors::range_calibration;

/** Workspace map_ids_to_lists allocates per index (positions, sorted ids, the sort's buffers). */
constexpr size_t kMapIdsBytesPerEntry = 32;

/**
 * Maps dataset indices to the lists of an IVF index holding them, from the index's per-list id
 * arrays: -1 for indices that are not in the index. Synchronizes with the host.
 *
 * Only `ids` are sorted (workspace proportional to ids.extent(0), at most kMapIdsBytesPerEntry per
 * index, not to the index; at most 2^31 - 1 indices); `ids` may be in device-accessible host
 * memory. Throws if one of `ids` is held by two different lists (an index extended with duplicate
 * indices): its list, and so its gap, would be ambiguous.
 *
 * @param[in] res raft resources
 * @param[in] list_sizes rows per list [n_lists]
 * @param[in] list_ids device array of the n_lists device pointers to the ids of each list
 * @param[in] ids dataset indices
 * @param[out] lists the list holding each index, or -1 [ids.extent(0)]
 */
void map_ids_to_lists(raft::resources const& res,
                      raft::device_vector_view<const uint32_t, int64_t> list_sizes,
                      const int64_t* const* list_ids,
                      raft::device_vector_view<const int64_t, int64_t> ids,
                      raft::device_vector_view<int32_t, int64_t> lists);

}  // namespace cuvs::neighbors::detail::range
