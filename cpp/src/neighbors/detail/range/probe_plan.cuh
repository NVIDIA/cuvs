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

#include <algorithm>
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
 * the queries probing it. With further buckets (`bucket_queries_per_unit`), the lists probed by
 * more queries take larger groups, and the units of each bucket follow those of the buckets before
 * it, so that a scan of each bucket takes a contiguous range. Nothing is copied to the host: the
 * scan kernels read the number of units from device memory.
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

/** The most buckets of a plan's lists by number of probing queries (see probe_plan_params). */
constexpr int kMaxPlanBuckets = 3;

/**
 * Lists per tile of the one-query plan scan (see make_plan_units): one CTA scans a tile, the tiles
 * chained by a decoupled look-back.
 */
constexpr int64_t kPlanTileLists = 2048;
/** Counters per tile of the one-query plan scan: probes, units per bucket, rows, streamed. */
constexpr int kPlanTileFields = 1 + kMaxPlanBuckets + 2;

/** Shape of the work units of a probe plan. */
struct probe_plan_params {
  /** Rows of one list per work unit (a multiple of 32). */
  uint32_t rows_per_unit = 1024;
  /** Queries per work unit (at most), of the lists in bucket 0. */
  uint32_t queries_per_unit = 32;
  /**
   * Further buckets of lists (0: none from this entry on): bucket k + 1 holds the lists probed by
   * more than `bucket_above[k]` queries (and by at most `bucket_above[k + 1]`), in groups of
   * `bucket_queries_per_unit[k]` queries; bucket 0 holds the others. The thresholds increase, and
   * the groups do not decrease from `queries_per_unit` on. Buckets need materialized units.
   */
  uint32_t bucket_queries_per_unit[kMaxPlanBuckets - 1] = {};
  int32_t bucket_above[kMaxPlanBuckets - 1]             = {};
  /** Order units tile by tile (all query groups of a tile, then the next tile) instead of group
   * by group. */
  bool tile_major = false;
  /**
   * Write every unit to `unit_list` / `unit_row0` / `unit_query0` (sized from a host bound of
   * max_list_groups(n_queries) * (ceil(total_rows / rows_per_unit) + n_lists) units, which must
   * stay below 2^31). Without, a scan decodes unit u on the device with plan_unit_at from the
   * per-list unit offsets, and the plan holds no per-unit array: its size grows with the batch and
   * the lists, not with the row tiles.
   */
  bool materialize_units = true;

  /** Buckets in use (1 without further buckets). */
  [[nodiscard]] auto n_buckets() const -> int
  {
    int n = 1;
    while (n < kMaxPlanBuckets && bucket_queries_per_unit[n - 1] > 0) {
      n++;
    }
    return n;
  }
  /** Queries per unit of the last bucket: the only one whose lists any number of queries probe. */
  [[nodiscard]] auto last_queries_per_unit() const -> uint32_t
  {
    const int n = n_buckets();
    return n == 1 ? queries_per_unit : bucket_queries_per_unit[n - 2];
  }
  /**
   * The most query groups of one list in a plan of `n_queries` queries: the lists of bucket k are
   * probed by at most bucket_above[k] queries (those of the last bucket by `n_queries`), in groups
   * of the bucket's size. The unit arrays hold this many groups per row tile of every list (see
   * probe_plan::checked_unit_capacity).
   */
  [[nodiscard]] auto max_list_groups(int64_t n_queries) const -> int64_t
  {
    const int n    = n_buckets();
    int64_t groups = 0;
    for (int k = 0; k < n; k++) {
      const uint32_t qpu = k == 0 ? queries_per_unit : bucket_queries_per_unit[k - 1];
      const int64_t most = k + 1 < n ? std::min<int64_t>(n_queries, bucket_above[k]) : n_queries;
      groups             = std::max(groups, raft::div_rounding_up_safe<int64_t>(most, qpu));
    }
    return groups;
  }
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
  /**
   * First unit of each list within its bucket [n_lists + 1] (64-bit; the last element is the number
   * of units); a list's units in bucket k start after the n_units[0] + ... + n_units[k - 1] units
   * of the buckets before it.
   */
  device_array<int64_t> list_unit_offsets;
  /** Work units: list, first row within the list, first index into `list_queries`. */
  device_array<int32_t> unit_list;
  device_array<int32_t> unit_row0;
  device_array<int32_t> unit_query0;
  /**
   * Number of units of each bucket [kMaxPlanBuckets] (0 for the unused ones). With materialized
   * units; else min(units, 2^31 - 1) in bucket 0, see stats.
   */
  device_array<int32_t> n_units;
  /** plan_stat counters [kNumPlanStats]. */
  device_array<int64_t> stats;
  /**
   * The look-back state of the one-query plan scan (a plan of one query only; empty otherwise):
   * [1 + n_tiles] the tile ticket, then a status word per tile (0: nothing, 1: its aggregate, 2:
   * its inclusive prefix), zeroed by make_plan_units on every call; the tiles' aggregates and
   * inclusive prefixes [n_tiles * kPlanTileFields] each.
   */
  device_array<uint32_t> tile_status;
  device_array<int64_t> tile_aggregate;
  device_array<int64_t> tile_inclusive;

  /** The capacity of the unit arrays, after checking the parameters (before any allocation). */
  static auto checked_unit_capacity(int64_t n_queries,
                                    int64_t n_lists,
                                    int64_t total_rows,
                                    const probe_plan_params& params) -> int64_t
  {
    RAFT_EXPECTS(params.rows_per_unit > 0 && params.rows_per_unit % 32 == 0,
                 "rows_per_unit must be a positive multiple of 32");
    RAFT_EXPECTS(params.queries_per_unit > 0, "queries_per_unit must be positive");
    for (int k = 0; k + 1 < kMaxPlanBuckets; k++) {
      const uint32_t qpu = params.bucket_queries_per_unit[k];
      if (qpu == 0) {
        RAFT_EXPECTS(k + 2 >= kMaxPlanBuckets || params.bucket_queries_per_unit[k + 1] == 0,
                     "The buckets of a plan are a prefix of bucket_queries_per_unit");
        continue;
      }
      const uint32_t prev_qpu =
        k == 0 ? params.queries_per_unit : params.bucket_queries_per_unit[k - 1];
      const int32_t prev_above = k == 0 ? -1 : params.bucket_above[k - 1];
      RAFT_EXPECTS(
        params.materialize_units && qpu >= prev_qpu && params.bucket_above[k] > prev_above,
        "A bucket needs materialized units, a group at least as large as the bucket's "
        "before it, and a larger threshold");
    }
    RAFT_EXPECTS(n_queries >= 0 && n_lists >= 0 && total_rows >= 0, "Negative plan sizes");
    // the list -> queries CSR has int32 offsets: n_queries * n_lists probes at most
    RAFT_EXPECTS(n_lists == 0 || n_queries <= std::numeric_limits<int32_t>::max() / n_lists,
                 "Too many queries in one range-search batch for this many lists");
    if (!params.materialize_units) { return 0; }
    // a list of `size` rows probed by `c` queries has ceil(size / rows_per_unit) <= size /
    // rows_per_unit + 1 tiles in at most max_list_groups(n_queries) groups
    const int64_t capacity =
      params.max_list_groups(n_queries) *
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
      storage(layout(n_queries, n_lists, unit_capacity, nullptr).bytes,
              raft::resource::get_cuda_stream(res),
              mr)
  {
    layout(n_queries, n_lists, unit_capacity, this);
  }

  /** The bytes of the storage of a plan with these sizes and parameters (allocates nothing). */
  static auto storage_bytes(int64_t n_queries,
                            int64_t n_lists,
                            int64_t total_rows,
                            const probe_plan_params& params) -> size_t
  {
    return layout(n_queries,
                  n_lists,
                  checked_unit_capacity(n_queries, n_lists, total_rows, params),
                  nullptr)
      .bytes;
  }

 private:
  /** Sizes the arrays; with a plan, also points its arrays into its storage. */
  static auto layout(int64_t n_queries, int64_t n_lists, int64_t unit_capacity, probe_plan* p)
    -> buffer_layout
  {
    buffer_layout l;
    const auto nq = static_cast<size_t>(n_queries), nl = static_cast<size_t>(n_lists);
    const auto nu      = static_cast<size_t>(unit_capacity);
    const size_t words = (nl + 31) / 32;
    const size_t o_cs = l.add<float>(nq * nl), o_qn = l.add<float>(nq), o_cn = l.add<float>(nl);
    const size_t o_pm = l.add<uint32_t>(nq * words), o_lc = l.add<int32_t>(nl);
    const size_t o_lo = l.add<int32_t>(nl + 1), o_lq = l.add<int32_t>(nq * nl);
    const size_t o_lu = l.add<int64_t>(nl + 1), o_ul = l.add<int32_t>(nu),
                 o_ur = l.add<int32_t>(nu);
    const size_t o_uq = l.add<int32_t>(nu), o_nu = l.add<int32_t>(kMaxPlanBuckets);
    const size_t o_st = l.add<int64_t>(kNumPlanStats);
    // the look-back state of the one-query plan scan
    const size_t nt   = n_queries == 1 ? (nl + kPlanTileLists - 1) / kPlanTileLists : 0;
    const size_t o_ts = l.add<uint32_t>(nt > 0 ? 1 + nt : 0);
    const size_t o_ta = l.add<int64_t>(nt * kPlanTileFields);
    const size_t o_ti = l.add<int64_t>(nt * kPlanTileFields);
    if (p != nullptr) {
      void* b               = p->storage.data();
      p->centroid_scores    = buffer_layout::carve<float>(b, o_cs, nq * nl);
      p->query_sqnorms      = buffer_layout::carve<float>(b, o_qn, nq);
      p->center_norms       = buffer_layout::carve<float>(b, o_cn, nl);
      p->probe_mask         = buffer_layout::carve<uint32_t>(b, o_pm, nq * words);
      p->list_query_counts  = buffer_layout::carve<int32_t>(b, o_lc, nl);
      p->list_query_offsets = buffer_layout::carve<int32_t>(b, o_lo, nl + 1);
      p->list_queries       = buffer_layout::carve<int32_t>(b, o_lq, nq * nl);
      p->list_unit_offsets  = buffer_layout::carve<int64_t>(b, o_lu, nl + 1);
      p->unit_list          = buffer_layout::carve<int32_t>(b, o_ul, nu);
      p->unit_row0          = buffer_layout::carve<int32_t>(b, o_ur, nu);
      p->unit_query0        = buffer_layout::carve<int32_t>(b, o_uq, nu);
      p->n_units            = buffer_layout::carve<int32_t>(b, o_nu, kMaxPlanBuckets);
      p->stats              = buffer_layout::carve<int64_t>(b, o_st, kNumPlanStats);
      p->tile_status        = buffer_layout::carve<uint32_t>(b, o_ts, nt > 0 ? 1 + nt : 0);
      p->tile_aggregate     = buffer_layout::carve<int64_t>(b, o_ta, nt * kPlanTileFields);
      p->tile_inclusive     = buffer_layout::carve<int64_t>(b, o_ti, nt * kPlanTileFields);
    }
    return l;
  }
};

/** A work unit of a plan: the list, its first row within the list, its first index into
 * `list_queries` (the unit's queries are the next min(queries_per_unit, count - that) ones). */
struct plan_unit {
  int32_t list;
  uint32_t row0;
  int32_t query0;
};

/** What a scan needs to decode the units of a plan on the device (see plan_unit_at). */
struct plan_units_view {
  const int64_t* list_unit_offsets;   ///< [n_lists + 1]
  const int32_t* list_query_offsets;  ///< [n_lists + 1]
  const uint32_t* list_sizes;         ///< [n_lists]
  int32_t n_lists;
  uint32_t rows_per_unit;
  uint32_t queries_per_unit;
  bool tile_major;
};

/** The units view of a plan (no host synchronization; the count stays on the device). */
inline auto units_view(const probe_plan& plan, const uint32_t* list_sizes) -> plan_units_view
{
  return {plan.list_unit_offsets.data(),
          plan.list_query_offsets.data(),
          list_sizes,
          static_cast<int32_t>(plan.n_lists),
          plan.params.rows_per_unit,
          plan.params.queries_per_unit,
          plan.params.tile_major};
}

/** The number of units of a plan, on the device. */
__device__ __forceinline__ int64_t plan_unit_count(const plan_units_view& v)
{
  return v.list_unit_offsets[v.n_lists];
}

/**
 * Unit `u` of a plan (u < plan_unit_count), in the order make_plan_units writes them: its list
 * by a 32-ary search of the unit offsets (every lane of the warp calls it and gets the unit), then
 * its tile and query group within the list.
 */
__device__ inline plan_unit plan_unit_at(const plan_units_view& v, int64_t u)
{
  const int lane = threadIdx.x % 32;
  int32_t lo = 0, hi = v.n_lists;  // list_unit_offsets[lo] <= u < list_unit_offsets[hi]
  while (hi - lo > 1) {
    const int32_t step = (hi - lo + 31) / 32;
    const int64_t c    = int64_t(lo) + int64_t(lane + 1) * step;
    const bool le      = c < hi && v.list_unit_offsets[c] <= u;
    const int k        = __popc(__ballot_sync(0xffffffffu, le));  // the offsets are monotone
    const int32_t nlo  = lo + k * step;
    hi                 = nlo + step < hi ? nlo + step : hi;
    lo                 = nlo;
  }
  const int64_t k     = u - v.list_unit_offsets[lo];
  const int32_t begin = v.list_query_offsets[lo];
  const int32_t count = v.list_query_offsets[lo + 1] - begin;
  const auto tiles =
    static_cast<int64_t>((v.list_sizes[lo] + v.rows_per_unit - 1) / v.rows_per_unit);
  const auto groups   = static_cast<int64_t>((count + v.queries_per_unit - 1) / v.queries_per_unit);
  const int64_t tile  = v.tile_major ? k / groups : k % tiles;
  const int64_t group = v.tile_major ? k % groups : k / tiles;
  return {lo,
          static_cast<uint32_t>(tile * v.rows_per_unit),
          static_cast<int32_t>(begin + group * v.queries_per_unit)};
}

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
 * The scan of the lists runs in one CTA; a plan of one query (`plan.n_queries == n_queries == 1`)
 * scans them in tiles of kPlanTileLists lists instead, one CTA each, chained by a decoupled
 * look-back (a single query's plan is on the path of every call, and one CTA over 16K lists is
 * latency-bound). Every result is an integer sum, so both give the same plan, bit for bit.
 *
 * @param[in] res raft resources
 * @param[in] list_sizes rows per list [n_lists]
 * @param[in] n_queries queries of the batch (at most `plan.n_queries`)
 * @param[inout] plan the plan of the batch
 * @param[in] tile_scan false: the one-CTA scan for a plan of one query too (for tests)
 * @param[in] tile_aggregates_only true: the tiles of the one-query scan past the first publish
 *            their aggregates only, so every look-back walks back to the first tile (for tests; the
 *            same plan)
 */
CUVS_EXPORT void make_plan_units(raft::resources const& res,
                                 raft::device_vector_view<const uint32_t, int64_t> list_sizes,
                                 int64_t n_queries,
                                 probe_plan& plan,
                                 bool tile_scan            = true,
                                 bool tile_aggregates_only = false);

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
 * @param[in] list_spreads per-list spreads [n_lists] on the device: the margins are cap-rule
 *            margins (probe_gap_cap); null (the default): gap-rule margins (probe_gap)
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
  const float* list_spreads = nullptr,
  float center_scale        = 1.f);

}  // namespace cuvs::neighbors::detail::range
