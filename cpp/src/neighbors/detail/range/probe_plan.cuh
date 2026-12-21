/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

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
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/memory_resource>

#include <cstdint>
#include <limits>
#include <optional>

/**
 * Device-side probe planning for IVF range search.
 *
 * For a batch of queries, the plan decides which (query, list) pairs to probe from the list's gap
 * to the query's radius and the query's probe margin (see "Probe margins" in range_search.hpp),
 * and turns the probed pairs into work units for the list scans:
 *
 *   1. centroid scores <q, c_L> (a batch-invariant kernel: the same bits for a query whatever the
 *      batch it is in, so that searching a query alone or in a batch probes the same lists);
 *   2. per (query, list): gap, margin, probe bit, and the number of queries probing each list;
 *   3. one CTA: exclusive scans over the lists (list -> queries offsets, work-unit offsets);
 *   4. one warp per list: the list -> queries CSR (queries in ascending order) and the units.
 *
 * A work unit is (list, first row within the list, first index into the list's queries): a tile
 * of at most `rows_per_unit` rows of one list, against a group of at most `queries_per_unit` of
 * the queries probing it. Nothing is copied to the host: the scan kernels read the number of
 * units from device memory.
 *
 * The kernels and the functions below are compiled once, in probe_plan.cu, instead of in every
 * TU of the indexes that use them.
 */
namespace cuvs::neighbors::detail::range {

/**
 * Batches of at most this many queries get their centroid scores from a kernel with one thread per
 * list (bandwidth-bound, with the same per-element arithmetic as the tiled kernel of larger
 * batches), fused with the probe decisions in make_probe_plan.
 */
constexpr int64_t kSkinnyMaxQueries = 16;

/** Shape of the work units of a probe plan. */
struct probe_plan_params {
  /** Rows of one list per work unit (a multiple of 32). */
  uint32_t rows_per_unit = 1024;
  /** Queries per work unit (at most). */
  uint32_t queries_per_unit = 32;
  /** Order units tile by tile (all query groups of a tile, then the next tile) instead of group
   * by group. */
  bool tile_major = false;
};

/** Indices of the statistics a plan records (device, `int64_t`). */
enum plan_stat : int {
  /** Probed (query, list) pairs. */
  kProbedPairs = 0,
  /** Rows scanned: the sum over probed (query, list) pairs of the list size. */
  kScannedRows = 1,
  /** Rows streamed: the sum over work units of their row-tile size. */
  kStreamedRows = 2,
  /** Number of work units. */
  kUnits = 3,
  kNumPlanStats
};

/** A device-side probe plan for one batch of queries (see the file comment). */
struct probe_plan {
  int64_t n_queries = 0;
  int64_t n_lists   = 0;
  probe_plan_params params;
  /** Capacity of the unit arrays (an upper bound of the number of units). */
  int64_t unit_capacity = 0;

  /** One workspace allocation holding every array below. */
  rmm::device_uvector<char> storage;

  /** <q, c_L>, row-major [n_queries, n_lists] (fp32, batch-invariant). */
  device_array<float> centroid_scores;
  /** |q|^2 [n_queries] (L2 metrics only). */
  device_array<float> query_sqnorms;
  /** |c_L| [n_lists], when make_probe_plan computed them (no center norms given). */
  device_array<float> center_norms;
  /** Probe bits, row-major [n_queries, ceil(n_lists / 32)]; bit L % 32 of word L / 32. */
  device_array<uint32_t> probe_mask;
  /** Number of queries probing each list [n_lists]. */
  device_array<int32_t> list_query_counts;
  /** list -> queries CSR offsets [n_lists + 1]. */
  device_array<int32_t> list_query_offsets;
  /** list -> queries CSR values (query indices, ascending within a list) [n_queries * n_lists]. */
  device_array<int32_t> list_queries;
  /** First offset of each list's units [n_lists]. */
  device_array<int32_t> list_unit_offsets;
  /** Work units: list, first row within the list, first index into `list_queries`. */
  device_array<int32_t> unit_list;
  device_array<int32_t> unit_row0;
  device_array<int32_t> unit_query0;
  /** Number of units [1]. */
  device_array<int32_t> n_units;
  /** plan_stat counters [kNumPlanStats]. */
  device_array<int64_t> stats;

  /** The capacity of the unit arrays, after checking the parameters (before any allocation). */
  static auto checked_unit_capacity(int64_t n_queries,
                                    int64_t n_lists,
                                    int64_t total_rows,
                                    const probe_plan_params& params) -> int64_t
  {
    RAFT_EXPECTS(params.rows_per_unit > 0 && params.rows_per_unit % 32 == 0,
                 "rows_per_unit must be a positive multiple of 32");
    RAFT_EXPECTS(params.queries_per_unit > 0, "queries_per_unit must be positive");
    RAFT_EXPECTS(n_queries >= 0 && n_lists >= 0 && total_rows >= 0, "Negative plan sizes");
    RAFT_EXPECTS(n_lists == 0 || n_queries <= std::numeric_limits<int32_t>::max() / n_lists,
                 "Too many queries in one range-search batch for this many lists");
    const int64_t capacity =
      raft::div_rounding_up_safe<int64_t>(n_queries, params.queries_per_unit) *
      (raft::div_rounding_up_safe<int64_t>(total_rows, params.rows_per_unit) + n_lists);
    RAFT_EXPECTS(capacity <= std::numeric_limits<int32_t>::max(),
                 "Too many queries in one range-search batch for this many lists");
    return capacity;
  }

  probe_plan(raft::resources const& res,
             int64_t n_queries,
             int64_t n_lists,
             int64_t total_rows,
             const probe_plan_params& params,
             cuda::mr::device_resource_ref mr)
    : n_queries(n_queries),
      n_lists(n_lists),
      params(params),
      unit_capacity(checked_unit_capacity(n_queries, n_lists, total_rows, params)),
      storage(layout(nullptr).bytes, raft::resource::get_cuda_stream(res), mr)
  {
    layout(this);
  }

 private:
  /** Sizes the arrays; with a plan, also points its arrays into its storage. */
  auto layout(probe_plan* p) const -> buffer_layout
  {
    buffer_layout l;
    const auto nq = static_cast<size_t>(n_queries), nl = static_cast<size_t>(n_lists);
    const auto nu      = static_cast<size_t>(unit_capacity);
    const size_t words = (nl + 31) / 32;
    const size_t o_cs = l.add<float>(nq * nl), o_qn = l.add<float>(nq), o_cn = l.add<float>(nl);
    const size_t o_pm = l.add<uint32_t>(nq * words), o_lc = l.add<int32_t>(nl);
    const size_t o_lo = l.add<int32_t>(nl + 1), o_lq = l.add<int32_t>(nq * nl);
    const size_t o_lu = l.add<int32_t>(nl), o_ul = l.add<int32_t>(nu), o_ur = l.add<int32_t>(nu);
    const size_t o_uq = l.add<int32_t>(nu), o_nu = l.add<int32_t>(1);
    const size_t o_st = l.add<int64_t>(kNumPlanStats);
    if (p != nullptr) {
      void* b               = p->storage.data();
      p->centroid_scores    = buffer_layout::carve<float>(b, o_cs, nq * nl);
      p->query_sqnorms      = buffer_layout::carve<float>(b, o_qn, nq);
      p->center_norms       = buffer_layout::carve<float>(b, o_cn, nl);
      p->probe_mask         = buffer_layout::carve<uint32_t>(b, o_pm, nq * words);
      p->list_query_counts  = buffer_layout::carve<int32_t>(b, o_lc, nl);
      p->list_query_offsets = buffer_layout::carve<int32_t>(b, o_lo, nl + 1);
      p->list_queries       = buffer_layout::carve<int32_t>(b, o_lq, nq * nl);
      p->list_unit_offsets  = buffer_layout::carve<int32_t>(b, o_lu, nl);
      p->unit_list          = buffer_layout::carve<int32_t>(b, o_ul, nu);
      p->unit_row0          = buffer_layout::carve<int32_t>(b, o_ur, nu);
      p->unit_query0        = buffer_layout::carve<int32_t>(b, o_uq, nu);
      p->n_units            = buffer_layout::carve<int32_t>(b, o_nu, 1);
      p->stats              = buffer_layout::carve<int64_t>(b, o_st, kNumPlanStats);
    }
    return l;
  }
};

/*
 * The functions below marked CUVS_EXPORT are exported from libcuvs only for its unit tests
 * (NEIGHBORS_ANN_IVF_FLAT_RANGE_TEST); they are not public API. The others are used inside libcuvs
 * only.
 */

/**
 * Computes the Euclidean norm of every center (or any row-major matrix), on the stream of `res`.
 */
CUVS_EXPORT void compute_row_norms(
  raft::resources const& res,
  raft::device_matrix_view<const float, int64_t, raft::row_major> x,
  raft::device_vector_view<float, int64_t> norms);

/**
 * Computes the squared Euclidean norm of every row of `x` (the |q|^2 used by the L2 probe rule), on
 * the stream of `res`. The planner and the calibration use this same kernel.
 */
void compute_row_sqnorms(raft::resources const& res,
                         raft::device_matrix_view<const float, int64_t, raft::row_major> x,
                         float* sqnorms);

/**
 * <q, c_L> for every (query, list) pair into `out` ([n_queries, n_lists], row-major),
 * batch-invariant: every element is the fmaf sum of its products in increasing dimension order from
 * 0, whatever the batch (a tiled kernel, or one thread per list for at most kSkinnyMaxQueries
 * queries).
 */
CUVS_EXPORT void compute_centroid_scores(
  raft::resources const& res,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
  float* out);

/**
 * Steps 3 and 4 of the plan (see the file comment): turns the probe bits and the per-list query
 * counts of `plan` into the list -> queries CSR, the work units and the statistics. make_probe_plan
 * calls it; an index with its own probe rule fills `plan.probe_mask` and `plan.list_query_counts`
 * (zeroed first) and calls it directly. No host synchronization.
 *
 * @param[in] res raft resources
 * @param[in] list_sizes rows per list [n_lists]
 * @param[in] n_queries queries of the batch (at most `plan.n_queries`)
 * @param[inout] plan the plan of the batch
 */
void make_plan_units(raft::resources const& res,
                     raft::device_vector_view<const uint32_t, int64_t> list_sizes,
                     int64_t n_queries,
                     probe_plan& plan);

/**
 * Builds the probe plan of one batch of queries (no host synchronization).
 *
 * @param[in] res raft resources (the plan is built on its stream)
 * @param[in] metric index metric
 * @param[in] queries fp32 queries [n_queries, dim]; for CosineExpanded they must be normalized
 * @param[in] centers list centroids [n_lists, dim]
 * @param[in] center_norms Euclidean norms of the centroids [n_lists], or an empty view: the plan
 *            computes them (bit for bit as compute_row_norms) into `plan.center_norms`
 * @param[in] list_sizes rows per list [n_lists]
 * @param[in] radii one radius per query, or one for all queries
 * @param[in] margins probe margins, one per query or one for all (nullopt: every list)
 * @param[inout] plan a plan sized for at least `n_queries` queries and the index's lists
 * @param[in] center_scale the factor from the stored centers to the units of the queries (a power
 *            of two: the gaps are those of the scaled centers, bit for bit); the centroid scores
 *            and center norms of the plan stay those of the stored centers
 *
 * Batches of at most kSkinnyMaxQueries queries take one kernel for steps 1 and 2 (and the center
 * norms), with the same results as the kernels of larger batches.
 */
CUVS_EXPORT void make_probe_plan(
  raft::resources const& res,
  cuvs::distance::DistanceType metric,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
  raft::device_vector_view<const float, int64_t> center_norms,
  raft::device_vector_view<const uint32_t, int64_t> list_sizes,
  raft::device_vector_view<const float, int64_t> radii,
  std::optional<raft::device_vector_view<const float, int64_t>> margins,
  probe_plan& plan,
  float center_scale = 1.f);

}  // namespace cuvs::neighbors::detail::range
