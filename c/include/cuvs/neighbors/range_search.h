/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/c_api.h>
#include <cuvs/distance/distance.h>
#include <dlpack/dlpack.h>
#include <stdbool.h>
#include <stdint.h>

#include <cuvs/core/export.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @defgroup range_search_c Range search: types shared by the indexes
 * @{
 *
 * A range search returns, for every query, every indexed vector within the query's radius: the
 * distance is at most the radius (L2Expanded, L2SqrtExpanded, CosineExpanded) or the similarity
 * at least the radius (InnerProduct). The result is a CSR matrix with one row per query, the
 * dataset indices as columns (sorted by increasing index within a row) and the distances as
 * values. See `cuvs/neighbors/range_search.hpp` for the full contract.
 *
 * Each index offers two forms:
 *  - the caller-owned form writes into caller buffers and never synchronizes with the host; a
 *    query whose row does not fit is reported in the optional `status` output;
 *  - the owning form allocates a cuvsRangeResult_t of the exact size, searching again only the
 *    queries whose rows did not fit; its optional `status` output holds every query's final
 *    status, CUVS_RANGE_COMPLETE or (under a cap) CUVS_RANGE_TRUNCATED.
 *
 * Result cap: with `max_k > 0` in an index's range search parameters, a row holds at most `max_k`
 * pairs per query, chosen by the parameters' `select` (see cuvsRangeSelect): any `max_k` of the
 * query's pairs within the radius, not the nearest, sorted by index (CUVS_RANGE_SELECT_ANY), or the
 * `max_k` best, sorted from the best (CUVS_RANGE_SELECT_BEST). Row lengths and `n_neighbors` count
 * the capped rows, so `n_neighbors + n_queries * max_k` slots always suffice. A query with more
 * pairs is reported as CUVS_RANGE_TRUNCATED; with CUVS_RANGE_SELECT_ANY which pairs its row holds
 * is not deterministic. The optional `total_neighbors` output (an int64 device tensor
 * [n_queries], in both forms) receives every query's number of pairs, also beyond the cap: exact
 * for IVF-Flat; for the bit-plane index a lower bound for incomplete queries (which may vary
 * between runs) and, without `exact_totals`, for truncated ones (at least `max_k`) and for the
 * rows of such queries reported CUVS_RANGE_OVERFLOW instead (a caller-owned row that does not fit
 * the capacity, for example every row of a count-only call).
 */

/**
 * @brief Status of one query in the optional `status` output (a uint8 tensor) of a range search.
 */
typedef enum {
  /** The query's row is written and holds every pair within the radius among the probed lists. */
  CUVS_RANGE_COMPLETE = 0,
  /**
   * The row did not fit in the output and was not written; its length is exact. Under a cap with
   * lower-bound totals (see "Result cap" above), its length min(count, `max_k`) is exact, but its
   * total can be a lower bound (at least `max_k`).
   */
  CUVS_RANGE_OVERFLOW = 1,
  /**
   * The index lost candidates of this query (bit-plane index): its row was not written, and its
   * length is a lower bound and may vary between runs (which candidates were decided before the
   * buffer overflowed depends on the order of their appends). Searching it again with a larger
   * candidate buffer returns its pairs; the owning form does (its answer is then as deterministic
   * as any other query's, see "Result cap" above). With CUVS_RANGE_SELECT_BEST, also a query whose
   * index dropped one of its best pairs before ranking them (the bit-plane index's pruning, see its
   * `select`): the owning form searches it again without pruning.
   */
  CUVS_RANGE_INCOMPLETE = 2,
  /**
   * The query has more pairs than `max_k` (see "Result cap" above): its row was written with
   * `max_k` of them. Its total is exact, or a lower bound of at least `max_k` (the bit-plane index
   * without `exact_totals`).
   */
  CUVS_RANGE_TRUNCATED = 3
} cuvsRangeStatus;

/**
 * @brief Which pairs a row holds under the result cap (the `select` of an index's range search
 * parameters, see "Result cap" above).
 */
typedef enum {
  /**
   * Any `max_k` of the query's pairs within the radius, the cheapest to find, sorted by dataset
   * index. Which ones is not deterministic and may depend on the batch.
   */
  CUVS_RANGE_SELECT_ANY = 0,
  /**
   * The `max_k` best pairs within the radius: the smallest distances (the largest similarities for
   * InnerProduct), ties broken by the smaller dataset index, and the row sorted from the best pair
   * in that order (with `max_k == 0`, every pair, sorted the same way). Deterministic and
   * batch-invariant. The search records the distances it ranks by, so the caller-owned form's
   * `distances` output stays optional. A call reserves staging for the pairs it may keep, whatever
   * the capacity (about 32 bytes of workspace per pair, at most half the free workspace); rows
   * that do not fit are CUVS_RANGE_OVERFLOW, and the owning form searches them again. Each index
   * documents what else the selection takes (the bit-plane IVF-RaBitQ index compares the pairs it
   * returns with their rows, and prunes before them the pairs that cannot rank among the best).
   */
  CUVS_RANGE_SELECT_BEST = 1
} cuvsRangeSelect;

/**
 * @brief Opaque handle of the result of an owning range search: a CSR matrix on the device.
 *
 * The result holds device memory allocated with the resources it was filled with: destroy it
 * before those resources.
 */
typedef struct cuvsRangeResult* cuvsRangeResult_t;

/**
 * @brief Allocate an empty range-search result.
 *
 * @param[out] result the new result
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeResultCreate(cuvsRangeResult_t* result);

/**
 * @brief De-allocate a range-search result and its device memory.
 *
 * @param[in] result the result
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeResultDestroy(cuvsRangeResult_t result);

/**
 * @brief Number of queries (rows) of a range-search result (0 before a search filled it).
 *
 * @param[in] result the result
 * @param[out] n_queries number of rows
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeResultGetNQueries(cuvsRangeResult_t result, int64_t* n_queries);

/**
 * @brief Number of (query, neighbor) pairs of a range-search result.
 *
 * @param[in] result the result
 * @param[out] nnz number of pairs
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeResultGetNnz(cuvsRangeResult_t result, int64_t* nnz);

/**
 * @brief Device view of the CSR row offsets of a result: int64 [n_queries + 1], `row_offsets[0]
 * == 0`.
 *
 * The view does not own the memory, which stays valid until the result is destroyed or filled
 * again. Release the view's metadata with `row_offsets->deleter(row_offsets)`.
 *
 * @param[in] result the result
 * @param[out] row_offsets the view
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeResultGetRowOffsets(cuvsRangeResult_t result,
                                                     DLManagedTensor* row_offsets);

/**
 * @brief Device view of the dataset indices of a result: int64 [nnz]. See
 * cuvsRangeResultGetRowOffsets for the lifetime of the view.
 *
 * @param[in] result the result
 * @param[out] indices the view
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeResultGetIndices(cuvsRangeResult_t result,
                                                  DLManagedTensor* indices);

/**
 * @brief Device view of the distances of a result: float32 [nnz]. See
 * cuvsRangeResultGetRowOffsets for the lifetime of the view.
 *
 * @param[in] result the result
 * @param[out] distances the view
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeResultGetDistances(cuvsRangeResult_t result,
                                                    DLManagedTensor* distances);

/**
 * @}
 */

/**
 * @defgroup range_calibration_c Range search: probe-margin calibration
 * @{
 *
 * An IVF index scans, for each query, the lists whose gap to the query's radius is within the
 * query's probe margin (every list without margins). A calibration holds the margins learned at
 * a few radii from tuning queries, with the fingerprint of the index it was computed for;
 * cuvsComputeProbeMargins turns it into the per-query margins of a search.
 *
 * A calibration measures its margins with one of two probe rules (cuvsRangeProbeRule): the gap
 * rule, or the list-adaptive cap rule, whose margins are multiples of per-list spreads. A
 * cap-rule calibration holds those spreads, and a search with its margins must also be given the
 * spreads (cuvsComputeProbeMargins writes them; see the index's range search).
 */

/**
 * @brief How the probe margins of a calibration are measured (see "Probe margins" in
 * `cuvs/neighbors/range_search.hpp`).
 */
typedef enum {
  /** The gap of the list to the radius. */
  CUVS_RANGE_PROBE_RULE_GAP = 0,
  /** The gap in units of the list's spread (the list-adaptive cap rule). */
  CUVS_RANGE_PROBE_RULE_CAP = 1,
  /** Calibration parameters only: the rule whose margins probe fewer rows (of those supported). */
  CUVS_RANGE_PROBE_RULE_AUTO = 2
} cuvsRangeProbeRule;

/**
 * @brief Parameters of a probe-margin calibration.
 */
struct cuvsRangeCalibrationParams {
  /** Host array of the radii to calibrate (1 to 32 finite values); read by the calibration. */
  const float* radii;
  /** Number of radii. */
  uint32_t n_radii;
  /** Fraction of each tuning query's matches the margin must cover, in (0, 1]. */
  double coverage;
  /** Split-conformal miscoverage level over tuning queries, in [0, 1). */
  double alpha;
  /** Quantile of the per-list spreads of the cap rule, in (0, 1]. */
  double list_spread_quantile;
  /**
   * The rule to calibrate: CUVS_RANGE_PROBE_RULE_AUTO (the cheaper of the rules the index
   * supports: both for IVF-Flat, the gap rule for the others), or a given rule.
   */
  cuvsRangeProbeRule rule;
};

typedef struct cuvsRangeCalibrationParams* cuvsRangeCalibrationParams_t;

/**
 * @brief Allocate calibration params with default values (no radii, coverage 0.995, alpha
 * 0.008, list_spread_quantile 0.99, rule CUVS_RANGE_PROBE_RULE_AUTO).
 *
 * @param[out] params the new params
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeCalibrationParamsCreate(cuvsRangeCalibrationParams_t* params);

/**
 * @brief De-allocate calibration params.
 *
 * @param[in] params the params
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeCalibrationParamsDestroy(cuvsRangeCalibrationParams_t params);

/**
 * @brief Opaque handle of a probe-margin calibration (host memory only).
 */
typedef struct cuvsRangeCalibration* cuvsRangeCalibration_t;

/**
 * @brief Allocate an empty calibration (fill it with an index's calibrate function,
 * cuvsRangeCalibrationSetUniform or cuvsRangeCalibrationDeserialize).
 *
 * @param[out] calibration the new calibration
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeCalibrationCreate(cuvsRangeCalibration_t* calibration);

/**
 * @brief De-allocate a calibration.
 *
 * @param[in] calibration the calibration
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeCalibrationDestroy(cuvsRangeCalibration_t calibration);

/**
 * @brief Make `calibration` the same margin at every radius, for any index of the given metric.
 *
 * @param[inout] calibration the calibration
 * @param[in] metric the index metric
 * @param[in] margin the probe margin (+inf: every list)
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeCalibrationSetUniform(cuvsRangeCalibration_t calibration,
                                                       cuvsDistanceType metric,
                                                       float margin);

/**
 * @brief Number of calibrated radii (0 for an empty calibration).
 *
 * @param[in] calibration the calibration
 * @param[out] n_points number of radii
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeCalibrationGetNPoints(cuvsRangeCalibration_t calibration,
                                                       uint32_t* n_points);

/**
 * @brief Copy the calibrated points to host arrays of `n_points` elements; any may be NULL.
 *
 * @param[in] calibration the calibration
 * @param[out] radii the calibrated radii
 * @param[out] margins the margin at each radius
 * @param[out] n_queries the number of tuning queries with matches at each radius
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeCalibrationGetPoints(cuvsRangeCalibration_t calibration,
                                                      float* radii,
                                                      float* margins,
                                                      int64_t* n_queries);

/**
 * @brief The metric, coverage, alpha and probe rule of a calibration; any output may be NULL.
 *
 * @param[in] calibration the calibration
 * @param[out] metric the index metric
 * @param[out] coverage the per-query coverage it was calibrated for
 * @param[out] alpha the miscoverage level it was calibrated for
 * @param[out] rule how its margins are measured (CUVS_RANGE_PROBE_RULE_GAP or _CAP)
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeCalibrationGetInfo(cuvsRangeCalibration_t calibration,
                                                    cuvsDistanceType* metric,
                                                    double* coverage,
                                                    double* alpha,
                                                    cuvsRangeProbeRule* rule);

/**
 * @brief The per-list spreads of a cap-rule calibration (none for the gap rule).
 *
 * @param[in] calibration the calibration
 * @param[out] n_lists the number of spreads: the index's number of lists for the cap rule, 0 for
 *             the gap rule
 * @param[out] list_spreads optional (NULL: not written) host array of `n_lists` elements
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeCalibrationGetListSpreads(cuvsRangeCalibration_t calibration,
                                                           uint32_t* n_lists,
                                                           float* list_spreads);

/**
 * @brief Save a calibration to a file.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] filename the file name
 * @param[in] calibration the calibration
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeCalibrationSerialize(cuvsResources_t res,
                                                      const char* filename,
                                                      cuvsRangeCalibration_t calibration);

/**
 * @brief Load a calibration from a file.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] filename the file name
 * @param[inout] calibration the calibration to fill
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRangeCalibrationDeserialize(cuvsResources_t res,
                                                        const char* filename,
                                                        cuvsRangeCalibration_t calibration);

/**
 * @brief The probe margin of every radius of a batch, and the list spreads they go with, on the
 * device (no host synchronization).
 *
 * A radius between two calibrated radii gets the larger of their two margins; a radius outside
 * the calibrated range, and every radius of an empty calibration, gets +inf (every list).
 *
 * For a cap-rule calibration the per-list spreads are also copied to `list_spreads`, which the
 * search then takes next to the margins; they do not depend on the radii. With `list_spreads`
 * NULL, a cap-rule calibration is rejected (its margins mean nothing without the spreads).
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] calibration the calibration
 * @param[in] radii float32 device tensor [n]
 * @param[out] margins float32 device tensor [n]
 * @param[out] list_spreads optional float32 device tensor of as many elements as
 *             cuvsRangeCalibrationGetListSpreads gives (0 for the gap rule), or NULL
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsComputeProbeMargins(cuvsResources_t res,
                                                cuvsRangeCalibration_t calibration,
                                                DLManagedTensor* radii,
                                                DLManagedTensor* margins,
                                                DLManagedTensor* list_spreads);

/**
 * @}
 */

#ifdef __cplusplus
}
#endif
