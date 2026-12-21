/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>
#include <istream>
#include <optional>
#include <ostream>
#include <vector>

namespace CUVS_EXPORT cuvs {
namespace neighbors {

/**
 * @defgroup range_search_cpp Range search: common types
 * @{
 *
 * A range search returns, for every query, every indexed vector within the query's radius. The
 * answer size depends on the data and the query, so the output is a CSR matrix with one row per
 * query. Every index that supports range search uses the same contract:
 *
 * - **Radius per metric.** A pair is in range when its distance is at least as good as the radius:
 *   `distance >= radius` for `InnerProduct` (a similarity) and `distance <= radius` for the
 *   distances `L2Expanded` (squared, as in `epsilon_neighborhood`), `L2SqrtExpanded` and
 *   `CosineExpanded` (`1 - cos`), against the radius as given (a `float`). Each index documents
 *   its arithmetic (IVF-Flat: single precision for floating-point data, exact for integer data).
 *   A NaN radius, and a negative radius of an L2 metric, match nothing; an infinite radius on the
 *   inclusive side matches every scanned vector. Under `CosineExpanded` a zero-norm query or a
 *   zero-norm vector has no defined cosine and is never in range, whatever the radius. Radii are a
 *   device vector with one radius per query, or a single radius for every query.
 * - **Caller-owned output, appended as in `epsilon_neighborhood::compute`.** `n_neighbors` (a
 *   device scalar) is read as the first slot to write and increased by the number of pairs found.
 *   `row_offsets` (`n_queries + 1` elements) receives absolute slot offsets:
 *   `row_offsets[0] == n_neighbors` on entry, and row `q` occupies slots
 *   `[row_offsets[q], row_offsets[q + 1])` of `indices` and `distances`. The capacity is
 *   `indices.extent(0)`, counted in absolute (64-bit) slots; slots at or past it are never
 *   written, and slots before `n_neighbors` cost nothing. A row is written only if it fits
 *   entirely, and then it is complete and sorted by increasing dataset index (copies of one index,
 *   after `extend` with duplicate indices, by distance; with `range_select::best`, from the best
 *   pair, see "Result cap"); a `range_status::incomplete` row is never written. `row_offsets` is
 *   always exact (except for `incomplete` rows), so a call with `n_neighbors == capacity` counts
 *   the answer without writing it (size, then fill).
 * - **Status (optional).** One `range_status` per query tells which rows were written. A call
 *   stages the pairs it finds in a workspace budget (about 20 bytes per pair, at most half the
 *   free workspace); rows that do not fit in it are reported as `overflow` too. When the workspace
 *   allows, sorting the pairs into rows takes 8 more bytes per staged pair. When the capacity
 *   or the budget is exceeded, which of the rows that would fit are written may vary between runs.
 *   The budget is also at most the capacity, counted from slot 0: the first free slot is on the
 *   device, so a count-only call or an append near the end of a large output still reserves
 *   staging for min(capacity, budget) pairs (with `range_select::best`, the whole budget, see
 *   there). The count of an `incomplete` query, a lower bound, may also vary between runs (see
 *   `range_status`).
 * - **Result cap (optional).** With `max_k > 0` in the index's range search parameters, a row
 *   holds at most `max_k` pairs per query, chosen by the parameters' `select` (see
 *   `range_select`): by default (`any`) any `max_k` of the query's in-range pairs, not the nearest
 *   (as `ball_cover::eps_nn`'s `max_k`), sorted by dataset index; with `best` the `max_k` best,
 *   sorted from the best. `row_offsets`, `n_neighbors` and a count-only call count the capped
 *   rows, min(count, `max_k`), so `n_neighbors + n_queries * max_k` slots always suffice and the
 *   owning form never searches a query again for lack of output space. A query with more pairs is
 *   reported `truncated`. With `any`, which pairs a truncated row holds is not deterministic and
 *   may depend on the batch: the one exception to batch invariance; rows of at most `max_k` pairs
 *   are the uncapped answer. With `best`, every row is deterministic and batch-invariant. The
 *   per-query counts go to the optional output `total_neighbors` (a device vector, [n_queries], in
 *   the parameters; it must outlive the call). They are exact for IVF-Flat. For the bit-plane
 *   index they are exact only with `exact_totals`; by default they are a lower bound (at least
 *   `max_k`) for truncated rows and for the rows of such queries reported `overflow` instead (a
 *   caller-owned row that does not fit the capacity, e.g. every row of a count-only call), because
 *   the index then stops deciding the candidates of a query that has `max_k` pairs (with `any`),
 *   or the candidates that cannot rank among its best (with `best`): exact counts cost the reads
 *   the cap saves.
 * - **Filters.** A bitset filter keeps the vectors whose dataset index has its bit set (as
 *   `search`, honouring the bitset's `original_nbits`); indices outside `[0, bitset size)`,
 *   including negative ones, are filtered out.
 * - **Owning output.** An overload fills a `raft::device_csr_matrix`, sizing it itself, and
 *   searches again only the queries that did not fit, in calls that fit the staging budget, so it
 *   can return more than 2^31 pairs. A single query with more pairs than one call can stage is an
 *   error. Under a cap with `range_select::best` (see there) the only errors are instead a `max_k`
 *   not below the pairs one call can stage; more copies of one pair (one distance and one dataset
 *   index, from IVF-Flat `extend` with duplicate indices) at or past a query's `max_k`-th pair than
 *   one call can stage beyond `max_k`; or more pairs tied at a query's `max_k`-th distance than one
 *   call can stage among dataset indices outside [0, 2^32), whose packed bound loses the
 *   tie-break. Its per-query statuses go to the optional output `query_status` of the index's
 *   range search parameters (a device vector, [n_queries]; it must outlive the call): `complete` or
 *   `truncated`, since the queries that overflow or lose candidates are searched again. Under a cap
 *   with lower-bound counts, a truncated row's count may equal its `max_k` pairs: the status tells
 *   it from a complete row. The caller-owned form reports statuses through its `status` argument
 *   and rejects a `query_status` in its parameters.
 *
 *   Memory: its temporaries come from the workspace resource
 *   (`raft::resource::get_workspace_resource`), and only the result from the current device
 *   resource. Besides the workspace of the call it runs (a caller-owned search of the queries it
 *   searches), it holds that call's outputs: 12 bytes per slot, 25 bytes per query (33 under a cap
 *   with `best`) and 16 bytes, and in a call that searches some of the queries again 8 more per
 *   query and the queries, radii and margins the index gathers for them. The first call has the
 *   `capacity_hint` slots of the index's range search parameters (under a cap, `max_k` per query);
 *   a later call the slots its queries need: their exact row lengths, or for a query that lost
 *   candidates (`incomplete`, a count `c` that is only a lower bound) 2c + 64. The rows of a call
 *   go straight into the result once every row length is known; while a query that lost candidates
 *   waits to be searched again, the rows already complete are held too, 12 bytes per pair, or in
 *   the call's own outputs, 12 bytes per slot of that call: always for the call over every query,
 *   and for a later call when its completed rows fill at least half of its slots or that copy
 *   cannot be allocated. The queries that lost candidates are searched again first, so that the
 *   result is sized early. Each copy of rows takes 24 bytes per row for its row list while it
 *   runs. A call is packed to the free workspace: its pairs take 52 bytes each (76 with `best`:
 *   twice the 20 (32) bytes of the staging budget and the 12 of a slot), its queries their bytes
 *   above, and 3088 bytes more (the call's fixed bytes and the alignment of its buffers). So the
 *   most pairs a single query can have is about 23% (16% with `best`) below the caller-owned
 *   form's staging budget for the same free workspace, less its own and its gathered bytes.
 * - **No host synchronization** in the caller-owned form (see each index for the conditions under
 *   which it can be captured in a CUDA graph).
 * - **Probe margins (IVF indexes).** List `L` is probed for query `q` when the list's gap to the
 *   query's radius is within the query's probe margin, `gap(q, L) <= margin`. The gap measures how
 *   far the list's centroid `c_L` is from reaching the radius:
 *   - `InnerProduct`: `radius - <q, c_L> / |c_L|`;
 *   - `CosineExpanded`: `(1 - radius) - <q, c_L> / (|q| |c_L|)`;
 *   - `L2Expanded`: `|q - c_L| - sqrt(radius)`; `L2SqrtExpanded`: `|q - c_L| - radius`.
 *
 *   The centroid `c_L` is in the units of the rows and queries: for an IVF-Flat index of int8
 *   (uint8) rows, whose k-means stores its centers scaled down, `c_L` is `centers()` times 128
 *   (256).
 *
 *   Margins are an optional device vector (one per query, or one for all). Without margins, or
 *   with an infinite margin, every list is probed.
 *
 *   **The cap rule** (`range_probe_rule::cap`, list-adaptive) measures the gap in units of the
 *   list's own spread `s_L`, a quantile of how far the list's rows are from its centroid (the
 *   spherical-cap rule of IVF range search on normalized data):
 *   - `InnerProduct`, `CosineExpanded`: `(acos cos(q, c_L) - acos t) / s_L`, the angle from the
 *     query to the centroid beyond the angle of the radius (`t = radius / |q|` for
 *     `InnerProduct`, exact for unit-norm rows; `t = 1 - radius` for `CosineExpanded`), with
 *     `s_L` a quantile of the angles between the list's rows and `c_L`;
 *   - `L2Expanded`, `L2SqrtExpanded`: the gap above divided by `s_L`, a quantile of the distances
 *     of the list's rows to `c_L`.
 *
 *   List `L` is then probed when `gap(q, L) / s_L <= margin`: the margin is a multiple of the
 *   list's spread, so lists of a wider spread are probed from farther away. A calibration chooses
 *   the rule (see range_calibration); cap-rule margins go with the calibration's per-list
 *   spreads, which the search takes on the device (see the index's range search parameters).
 */

/**
 * @brief Per-query outcome of a range search (one byte per query, optional output).
 */
enum class range_status : uint8_t {
  /** Every pair of the query was written. */
  complete = 0,
  /**
   * The query's pairs were not written: its row does not fit below the capacity (or, when the
   * capacity is exceeded, it was not among the rows written). Its row offsets, and so its number
   * of pairs, are exact; under a cap with lower-bound counts (see "Result cap"), its row size
   * min(count, `max_k`) is exact, but its `total_neighbors` can be a lower bound (at least
   * `max_k`). Searching the query again with enough capacity returns its pairs.
   */
  overflow = 1,
  /**
   * An internal candidate buffer of the index overflowed for this query: some of its candidates
   * were not decided. Its pairs are not written (as an `overflow` row's), and its count is a lower
   * bound and may vary between runs (which candidates were decided before the buffer overflowed
   * depends on the order of their appends). Searching the query again with a larger candidate
   * buffer (see the index's range search parameters) returns the full answer; the owning form
   * does (its answer is then as deterministic as any other query's, see "Result cap"). With
   * `range_select::best`, also a query whose index dropped one of its best pairs before ranking
   * them (the bit-plane index's pruning, see its `select`): the owning form searches it again
   * without pruning.
   */
  incomplete = 2,
  /**
   * The query has more pairs than its row holds (see "Result cap" in this header): its row was
   * written with `max_k` of them. Its count (`total_neighbors`) is exact, or a lower bound of at
   * least `max_k` when the index stopped deciding its candidates (the bit-plane index without
   * `exact_totals`).
   */
  truncated = 3,
};

/**
 * @brief Which pairs a row holds under the result cap (see "Result cap" above).
 */
enum class range_select : uint8_t {
  /**
   * Any `max_k` of the query's in-range pairs, the cheapest to find: those the search stages
   * first, sorted by dataset index. Which ones is not deterministic and may depend on the batch.
   */
  any = 0,
  /**
   * The `max_k` best in-range pairs: the smallest distances (the largest similarities for
   * `InnerProduct`), ties broken by the smaller dataset index; the row is sorted from the best
   * pair, in that order (with `max_k == 0`, every pair, sorted the same way). Deterministic and
   * batch-invariant. A call reserves staging for the pairs it may keep, whatever the capacity:
   * about 32 bytes of workspace per pair, at most half the free workspace (only a call with
   * capacity 0 stages none); rows whose pairs do not fit are `overflow`. Under a cap, the owning
   * form searches such a query again with a bound on its `max_k`-th best pair (from the pairs its
   * call kept), and pairs past the bound are counted but not staged: so a heavy-tailed answer
   * costs a re-run, not a failure. Each index documents what else the selection takes (the
   * bit-plane IVF-RaBitQ index compares the pairs it returns with their rows, and prunes before
   * them the pairs that cannot rank among the best).
   */
  best = 1,
};

/** @} */

/**
 * @defgroup range_calibration_cpp Range search: probe-margin calibration
 * @{
 *
 * IVF range search probes the lists whose gap to a query's radius is within the query's probe
 * margin (see "Probe margins" above). A calibration (`calibrate_range` of the index) learns one
 * margin per calibration radius from tuning queries, and `compute_probe_margins` turns it into the
 * margins of a batch of radii, so each query can have its own radius.
 *
 * The calibration rule: for each tuning query with at least one match at a calibration radius, the
 * smallest margin at which the probed lists hold at least `coverage` of its matches; the margin is
 * the split-conformal quantile of these per-query margins at level `alpha` (as in conformally
 * calibrated IVF probing, e.g. ConANN, PVLDB 19(1), 2025). The result is a **marginal** guarantee
 * over queries drawn like the tuning queries: about `1 - alpha` of such queries have at least
 * `coverage` of their matches in the probed lists. It is not a guarantee for any single query.
 */

/** @brief How the probe margins of a calibration are measured (see "Probe margins" above). */
enum class range_probe_rule : uint8_t {
  /** The gap of the list to the radius. */
  gap = 0,
  /** The gap in units of the list's spread (the list-adaptive cap rule). */
  cap = 1,
};

/** @brief Parameters of a probe-margin calibration. */
struct range_calibration_params {
  /** Calibration radii, spanning the radii the index will be searched with (at most 32). */
  std::vector<float> radii;
  /** Share of each tuning query's matches the probed lists must hold. */
  double coverage = 0.995;
  /** Split-conformal miscoverage level: the share of tuning queries allowed above the margin. */
  double alpha = 0.008;
  /**
   * Quantile of the per-list spreads of the cap rule, in (0, 1]. For an index whose calibration
   * supports the cap rule (IVF-Flat), a calibration computes the margins of both rules and keeps
   * the one whose margins probe fewer rows for the tuning queries, summed over the calibration
   * radii. The other indexes calibrate the gap rule only.
   */
  double list_spread_quantile = 0.99;
  /**
   * The probe rule to calibrate: unset (the default), the cheaper of the rules the index supports
   * (see list_spread_quantile); or the given rule (an index without the cap rule rejects `cap`).
   */
  std::optional<range_probe_rule> rule = std::nullopt;
};

/**
 * @brief Probe margins of an IVF index for range search, at a set of calibration radii.
 *
 * A radius between two calibration radii gets the larger of their two margins; a radius outside
 * the calibrated range gets an infinite margin (every list is probed). An empty calibration gives
 * every radius an infinite margin.
 *
 * The margins depend on the centroids of the index they were computed for (recorded in
 * `n_lists`, `dim` and `centroid_checksum`) and on its data. They stay valid after `extend()` with
 * data drawn like the data the calibration saw, provided the centroids do not move (indexes with
 * adaptive centers are rejected), and should be recomputed after a rebuild or on drift.
 */
struct range_calibration {
  /** Metric of the index the margins were computed for. */
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded;
  /** Number of lists of that index (0: any index, for a uniform margin). */
  uint32_t n_lists = 0;
  /** Dimension of that index (0: any index). */
  uint32_t dim = 0;
  /** Checksum of that index's centroids (0: any index). */
  uint64_t centroid_checksum = 0;
  /** Calibration radii, sorted from the most to the least selective. */
  std::vector<float> radii;
  /** Probe margin at each calibration radius. */
  std::vector<float> margins;
  /** `range_calibration_params::coverage` used to compute the margins. */
  double coverage = 0;
  /** `range_calibration_params::alpha` used to compute the margins. */
  double alpha = 0;
  /** Number of tuning queries with at least one match, at each calibration radius. */
  std::vector<int64_t> n_queries;
  /**
   * How the margins are measured. Hand-made and uniform calibrations use the gap rule; a
   * computed calibration keeps the rule that probes fewer rows on its tuning queries.
   */
  range_probe_rule rule = range_probe_rule::gap;
  /**
   * Cap rule only: the spread of every list of the index [n_lists] (see "Probe margins"). The
   * margins are multiples of these spreads, so a search with these margins must also be given
   * the spreads, on the device; empty for the gap rule.
   */
  std::vector<float> list_spreads;

  /** @brief Whether the calibration is empty (every list is probed). */
  [[nodiscard]] bool empty() const noexcept { return radii.empty(); }
};

/**
 * @brief A calibration that gives every radius the same probe margin, for any index.
 *
 * @param[in] metric metric of the index
 * @param[in] margin probe margin, in the units of the metric's gap
 */
auto make_uniform_range_calibration(cuvs::distance::DistanceType metric, float margin)
  -> range_calibration;

/**
 * @brief The probe margins of a batch of radii, on the device, for a gap-rule calibration.
 *
 * Does not synchronize with the host; the calibration table is passed to the kernel by value.
 * This function does not check that the calibration belongs to the index searched. A cap-rule
 * calibration is rejected: its margins are only meaningful with its list spreads (use the overload
 * below).
 *
 * @param[in] res raft resources
 * @param[in] calibration a gap-rule calibration
 * @param[in] radii radii [n] (one per query, or one for all)
 * @param[out] margins probe margins [n]
 */
void compute_probe_margins(raft::resources const& res,
                           const range_calibration& calibration,
                           raft::device_vector_view<const float, int64_t> radii,
                           raft::device_vector_view<float, int64_t> margins);

/**
 * @brief The probe margins of a batch of radii, and the list spreads they go with, on the device.
 *
 * As the overload above, for either rule. For a cap-rule calibration it also copies the per-list
 * spreads (`calibration.list_spreads`) to `list_spreads`, which the search then takes with the
 * margins (for IVF-Flat, `ivf_flat::range_search_params::probe_list_spreads`); the spreads do not
 * depend on the radii, so a caller can compute them once. For a gap-rule calibration nothing is
 * written to `list_spreads`, which may be empty, and the search takes no spreads.
 *
 * @param[in] res raft resources
 * @param[in] calibration a calibration
 * @param[in] radii radii [n] (one per query, or one for all)
 * @param[out] margins probe margins [n]
 * @param[out] list_spreads [calibration.list_spreads.size()]: the list spreads (cap rule)
 */
void compute_probe_margins(raft::resources const& res,
                           const range_calibration& calibration,
                           raft::device_vector_view<const float, int64_t> radii,
                           raft::device_vector_view<float, int64_t> margins,
                           raft::device_vector_view<float, int64_t> list_spreads);

/**
 * @brief Writes a calibration to a stream.
 *
 * @param[in] res raft resources
 * @param[out] os output stream
 * @param[in] calibration the calibration to write
 */
void serialize_range_calibration(raft::resources const& res,
                                 std::ostream& os,
                                 const range_calibration& calibration);

/**
 * @brief Reads a calibration written by `serialize_range_calibration`.
 *
 * @param[in] res raft resources
 * @param[in] is input stream
 * @param[out] calibration the calibration read
 */
void deserialize_range_calibration(raft::resources const& res,
                                   std::istream& is,
                                   range_calibration* calibration);

/** @} */

}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
