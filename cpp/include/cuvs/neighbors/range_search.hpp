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
 *   after `extend` with duplicate indices, by distance); a `range_status::incomplete` row is never
 *   written. `row_offsets` is always exact (except for `incomplete` rows), so a call with
 *   `n_neighbors == capacity` counts the answer without writing it (size, then fill).
 * - **Status (optional).** One `range_status` per query tells which rows were written. A call
 *   stages the pairs it finds in a workspace budget (about 20 bytes per pair, at most half the
 *   free workspace); rows that do not fit in it are reported as `overflow` too. When the capacity
 *   or the budget is exceeded, which of the rows that would fit are written may vary between runs.
 *   The budget is also at most the capacity, counted from slot 0: the first free slot is on the
 *   device, so a count-only call or an append near the end of a large output still reserves
 *   staging for min(capacity, budget) pairs.
 * - **Result cap (optional).** With `max_k > 0` in the index's range search parameters, a row
 *   holds at most `max_k` pairs per query: any `max_k` of the query's in-range pairs, not the
 *   nearest (as `ball_cover::eps_nn`'s `max_k`), sorted by dataset index. `row_offsets`,
 *   `n_neighbors` and a count-only call count the capped rows, min(count, `max_k`), so
 *   `n_neighbors + n_queries * max_k` slots always suffice and the owning form never searches a
 *   query again for lack of space. A query with more pairs is reported `truncated`. Which pairs a
 *   truncated row holds is not deterministic and may depend on the batch: the one exception to
 *   batch invariance; rows of at most `max_k` pairs are the uncapped answer. The per-query counts
 *   go to the optional output `total_neighbors` (a device vector, [n_queries], in the parameters;
 *   it must outlive the call): exact for IVF-Flat; for the bit-plane index exact only with
 *   `exact_totals`, and by default a lower bound (at least `max_k`) for truncated rows, because the
 *   index then stops deciding a query's candidates once it has `max_k` pairs (exact counts cost
 *   the reads the cap saves).
 * - **Filters.** A bitset filter keeps the vectors whose dataset index has its bit set (as
 *   `search`, honouring the bitset's `original_nbits`); indices outside `[0, bitset size)`,
 *   including negative ones, are filtered out.
 * - **Owning output.** An overload fills a `raft::device_csr_matrix`, sizing it itself, and
 *   searches again only the queries that did not fit, in calls that fit the staging budget (so it
 *   can return more than 2^31 pairs; a single query with more pairs than one call can stage is an
 *   error). Its per-query statuses go to the optional output `query_status` of the index's range
 *   search parameters (a device vector, [n_queries]; it must outlive the call): `complete` or
 *   `truncated`, since the queries that overflow or lose candidates are searched again. Under a cap
 *   with lower-bound counts, a truncated row's count may equal its `max_k` pairs: the status tells
 *   it from a complete row. The caller-owned form reports statuses through its `status` argument
 *   and rejects a `query_status` in its parameters.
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
   * bound. Searching the query again with a larger candidate buffer (see the index's range search
   * parameters) returns the full answer.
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

/** @} */

}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
