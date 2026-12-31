/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/c_api.h>
#include <cuvs/distance/distance.h>
#include <cuvs/neighbors/common.h>
#include <cuvs/neighbors/range_search.h>
#include <dlpack/dlpack.h>
#include <stdbool.h>
#include <stdint.h>

#include <cuvs/core/export.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @defgroup ivf_flat_c_index_params IVF-Flat index build parameters
 * @{
 */
/**
 * @brief Supplemental parameters to build IVF-Flat Index
 *
 */
struct cuvsIvfFlatIndexParams {
  /** Distance type. */
  cuvsDistanceType metric;
  /** The argument used by some distance metrics. */
  float metric_arg;
  /**
   * Whether to add the dataset content to the index, i.e.:
   *
   *  - `true` means the index is filled with the dataset vectors and ready to search after calling
   * `build`.
   *  - `false` means `build` only trains the underlying model (e.g. quantizer or clustering), but
   * the index is left empty; you'd need to call `extend` on the index afterwards to populate it.
   */
  bool add_data_on_build;
  /** The number of inverted lists (clusters) */
  uint32_t n_lists;
  /** The number of iterations searching for kmeans centers (index building). */
  uint32_t kmeans_n_iters;
  /** The fraction of data to use during iterative kmeans building. */
  double kmeans_trainset_fraction;
  /**
   * By default (adaptive_centers = false), the cluster centers are trained in `ivf_flat::build`,
   * and never modified in `ivf_flat::extend`. As a result, you may need to retrain the index
   * from scratch after invoking (`ivf_flat::extend`) a few times with new data, the distribution of
   * which is no longer representative of the original training set.
   *
   * The alternative behavior (adaptive_centers = true) is to update the cluster centers for new
   * data when it is added. In this case, `index.centers()` are always exactly the centroids of the
   * data in the corresponding clusters. The drawback of this behavior is that the centroids depend
   * on the order of adding new data (through the classification of the added data); that is,
   * `index.centers()` "drift" together with the changing distribution of the newly added data.
   */
  bool adaptive_centers;
  /**
   * By default, the algorithm allocates more space than necessary for individual clusters
   * (`list_data`). This allows to amortize the cost of memory allocation and reduce the number of
   * data copies during repeated calls to `extend` (extending the database).
   *
   * The alternative is the conservative allocation behavior; when enabled, the algorithm always
   * allocates the minimum amount of memory required to store the given number of records. Set this
   * flag to `true` if you prefer to use as little GPU memory for the database as possible.
   */
  bool conservative_memory_allocation;
};

typedef struct cuvsIvfFlatIndexParams* cuvsIvfFlatIndexParams_t;

/**
 * @brief Allocate IVF-Flat Index params, and populate with default values
 *
 * @param[in] index_params cuvsIvfFlatIndexParams_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatIndexParamsCreate(cuvsIvfFlatIndexParams_t* index_params);

/**
 * @brief De-allocate IVF-Flat Index params
 *
 * @param[in] index_params
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatIndexParamsDestroy(cuvsIvfFlatIndexParams_t index_params);
/**
 * @}
 */

/**
 * @defgroup ivf_flat_c_search_params IVF-Flat index search parameters
 * @{
 */
/**
 * @brief Supplemental parameters to search IVF-Flat index
 *
 */
struct cuvsIvfFlatSearchParams {
  /** The number of clusters to search. */
  uint32_t n_probes;
};

typedef struct cuvsIvfFlatSearchParams* cuvsIvfFlatSearchParams_t;

/**
 * @brief Allocate IVF-Flat search params, and populate with default values
 *
 * @param[in] params cuvsIvfFlatSearchParams_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatSearchParamsCreate(cuvsIvfFlatSearchParams_t* params);

/**
 * @brief De-allocate IVF-Flat search params
 *
 * @param[in] params
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatSearchParamsDestroy(cuvsIvfFlatSearchParams_t params);
/**
 * @}
 */

/**
 * @defgroup ivf_flat_c_index IVF-Flat index
 * @{
 */
/**
 * @brief Struct to hold address of cuvs::neighbors::ivf_flat::index and its active trained dtype
 *
 */
typedef struct {
  uintptr_t addr;
  DLDataType dtype;
} cuvsIvfFlatIndex;

typedef cuvsIvfFlatIndex* cuvsIvfFlatIndex_t;

/**
 * @brief Allocate IVF-Flat index
 *
 * @param[in] index cuvsIvfFlatIndex_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatIndexCreate(cuvsIvfFlatIndex_t* index);

/**
 * @brief De-allocate IVF-Flat index
 *
 * @param[in] index cuvsIvfFlatIndex_t to de-allocate
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatIndexDestroy(cuvsIvfFlatIndex_t index);

/**
 * @brief Get the number of clusters/inverted lists in the index
 *
 * @param[in] index cuvsIvfFlatIndex_t Built IVF-Flat index
 * @param[out] n_lists Pointer to store the number of lists
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatIndexGetNLists(cuvsIvfFlatIndex_t index, int64_t* n_lists);

/**
 * @brief Get the dimensionality of the indexed data
 *
 * @param[in] index cuvsIvfFlatIndex_t Built IVF-Flat index
 * @param[out] dim Pointer to store the dimensionality
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatIndexGetDim(cuvsIvfFlatIndex_t index, int64_t* dim);

/**
 * @brief Get the cluster centers corresponding to the lists [n_lists, dim]
 *
 * @param[in] index cuvsIvfFlatIndex_t Built Ivf-Flat Index
 * @param[out] centers Preallocated array on host or device memory to store output, [n_lists, dim]
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatIndexGetCenters(cuvsIvfFlatIndex_t index, DLManagedTensor* centers);

/**
 * @}
 */

/**
 * @defgroup ivf_flat_c_index_build IVF-Flat index build
 * @{
 */
/**
 * @brief Build a IVF-Flat index with a `DLManagedTensor` which has underlying
 *        `DLDeviceType` equal to `kDLCUDA`, `kDLCUDAHost`, `kDLCUDAManaged`,
 *        or `kDLCPU`. Also, acceptable underlying types are:
 *        1. `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 32`
 *        2. `kDLDataType.code == kDLInt` and `kDLDataType.bits = 8`
 *        3. `kDLDataType.code == kDLUInt` and `kDLDataType.bits = 8`
 *
 * @code {.c}
 * #include <cuvs/core/c_api.h>
 * #include <cuvs/neighbors/ivf_flat.h>
 *
 * // Create cuvsResources_t
 * cuvsResources_t res;
 * cuvsError_t res_create_status = cuvsResourcesCreate(&res);
 *
 * // Assume a populated `DLManagedTensor` type here
 * DLManagedTensor dataset;
 *
 * // Create default index params
 * cuvsIvfFlatIndexParams_t index_params;
 * cuvsError_t params_create_status = cuvsIvfFlatIndexParamsCreate(&index_params);
 *
 * // Create IVF-Flat index
 * cuvsIvfFlatIndex_t index;
 * cuvsError_t index_create_status = cuvsIvfFlatIndexCreate(&index);
 *
 * // Build the IVF-Flat Index
 * cuvsError_t build_status = cuvsIvfFlatBuild(res, index_params, &dataset, index);
 *
 * // de-allocate `index_params`, `index` and `res`
 * cuvsError_t params_destroy_status = cuvsIvfFlatIndexParamsDestroy(index_params);
 * cuvsError_t index_destroy_status = cuvsIvfFlatIndexDestroy(index);
 * cuvsError_t res_destroy_status = cuvsResourcesDestroy(res);
 * @endcode
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] index_params cuvsIvfFlatIndexParams_t used to build IVF-Flat index
 * @param[in] dataset DLManagedTensor* training dataset
 * @param[out] index cuvsIvfFlatIndex_t Newly built IVF-Flat index
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatBuild(cuvsResources_t res,
                             cuvsIvfFlatIndexParams_t index_params,
                             DLManagedTensor* dataset,
                             cuvsIvfFlatIndex_t index);
/**
 * @}
 */

/**
 * @defgroup ivf_flat_c_index_search IVF-Flat index search
 * @{
 */
/**
 * @brief Search a IVF-Flat index with a `DLManagedTensor` which has underlying
 *        `DLDeviceType` equal to `kDLCUDA`, `kDLCUDAHost`, `kDLCUDAManaged`.
 *        It is also important to note that the IVF-Flat Index must have been built
 *        with the same type of `queries`, such that `index.dtype.code ==
 * queries.dl_tensor.dtype.code` Types for input are:
 *        1. `queries`: `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 32`
 *        2. `neighbors`: `kDLDataType.code == kDLUInt` and `kDLDataType.bits = 32`
 *        3. `distances`: `kDLDataType.code == kDLFloat` and `kDLDataType.bits = 32`
 *
 * @code {.c}
 * #include <cuvs/core/c_api.h>
 * #include <cuvs/neighbors/ivf_flat.h>
 *
 * // Create cuvsResources_t
 * cuvsResources_t res;
 * cuvsError_t res_create_status = cuvsResourcesCreate(&res);
 *
 * // Assume a populated `DLManagedTensor` type here
 * DLManagedTensor dataset;
 * DLManagedTensor queries;
 * DLManagedTensor neighbors;
 *
 * // Create default search params
 * cuvsIvfFlatSearchParams_t search_params;
 * cuvsError_t params_create_status = cuvsIvfFlatSearchParamsCreate(&search_params);
 *
 * // Search the `index` built using `ivfFlatBuild`
 * cuvsError_t search_status = cuvsIvfFlatSearch(res, search_params, index, &queries, &neighbors,
 * &distances);
 *
 * // de-allocate `search_params` and `res`
 * cuvsError_t params_destroy_status = cuvsIvfFlatSearchParamsDestroy(search_params);
 * cuvsError_t res_destroy_status = cuvsResourcesDestroy(res);
 * @endcode
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] search_params cuvsIvfFlatSearchParams_t used to search IVF-Flat index
 * @param[in] index ivfFlatIndex which has been returned by `ivfFlatBuild`
 * @param[in] queries DLManagedTensor* queries dataset to search
 * @param[out] neighbors DLManagedTensor* output `k` neighbors for queries
 * @param[out] distances DLManagedTensor* output `k` distances for queries
 * @param[in] filter cuvsFilter input filter that can be used
              to filter queries and neighbors based on the given bitset.
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatSearch(cuvsResources_t res,
                              cuvsIvfFlatSearchParams_t search_params,
                              cuvsIvfFlatIndex_t index,
                              DLManagedTensor* queries,
                              DLManagedTensor* neighbors,
                              DLManagedTensor* distances,
                              cuvsFilter filter);

/**
 * @}
 */

/**
 * @defgroup ivf_flat_c_range_search IVF-Flat range search
 * @{
 *
 * Range search returns, for every query, every indexed vector within the query's radius (see
 * `cuvs/neighbors/range_search.h`). IVF-Flat scans the lists within the optional per-query probe
 * margins, or every list without margins; within the scanned lists the answer is exact.
 *
 * Supported metrics: L2Expanded, L2SqrtExpanded, InnerProduct and CosineExpanded. Queries have the
 * dtype of the index; a float16 index also takes float32 queries.
 */
/**
 * @brief Parameters of an IVF-Flat range search.
 */
struct cuvsIvfFlatRangeSearchParams {
  /**
   * Owning form only: pairs reserved for the first pass (0: a default from the number of
   * queries). It does not change the result.
   */
  int64_t capacity_hint;
  /**
   * At most `max_k` pairs per query (0: no cap): a query with more pairs gets a row of any `max_k`
   * of them and the status CUVS_RANGE_TRUNCATED (see "Result cap" in
   * `cuvs/neighbors/range_search.h`). IVF-Flat still scans every probed row, so its totals stay
   * exact.
   */
  int64_t max_k;
  /**
   * Which pairs a capped row holds: CUVS_RANGE_SELECT_ANY (the default), or CUVS_RANGE_SELECT_BEST,
   * the `max_k` best, sorted from the best (every row is then sorted that way, also without a cap).
   * With CUVS_RANGE_SELECT_BEST a call stages all of its pairs, so that it can rank them.
   */
  cuvsRangeSelect select;
};

typedef struct cuvsIvfFlatRangeSearchParams* cuvsIvfFlatRangeSearchParams_t;

/**
 * @brief Allocate IVF-Flat range search params, and populate with default values
 *
 * @param[out] params cuvsIvfFlatRangeSearchParams_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatRangeSearchParamsCreate(cuvsIvfFlatRangeSearchParams_t* params);

/**
 * @brief De-allocate IVF-Flat range search params
 *
 * @param[in] params
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatRangeSearchParamsDestroy(cuvsIvfFlatRangeSearchParams_t params);

/**
 * @brief Range search of an IVF-Flat index into caller-owned buffers (no host synchronization).
 *
 * The output is a CSR matrix appended at `*n_neighbors`: on entry `n_neighbors` holds the first
 * free slot n_in (0 for a fresh output); on exit `row_offsets[0] == n_in`,
 * `row_offsets[q + 1] - row_offsets[q]` is the number of pairs of query q, and `n_neighbors` is
 * n_in plus the number of pairs found. The capacity is the number of elements of `indices`,
 * counted from slot 0. A query's row is written, sorted by increasing index (from the best pair
 * with CUVS_RANGE_SELECT_BEST), if it fits within the capacity (and in the call's staging budget, a
 * share of the workspace); otherwise it is reported as CUVS_RANGE_OVERFLOW and its length is still
 * exact. Slots are 64-bit. Passing a capacity equal to n_in (for example an empty `indices` with
 * `*n_neighbors == 0`) only counts: allocate `*n_neighbors` slots and search again.
 *
 * @code {.c}
 * #include <cuvs/neighbors/ivf_flat.h>
 *
 * // `queries` [n_queries, dim] on the device; `radius` a float32 host tensor [1];
 * // `row_offsets` int64 [n_queries + 1], `indices` int64 [capacity], `n_neighbors` int64 [1]
 * // (set to 0) on the device.
 * cuvsIvfFlatRangeSearchParams_t params;
 * cuvsIvfFlatRangeSearchParamsCreate(&params);
 * cuvsFilter filter = {.addr = 0, .type = NO_FILTER};
 * cuvsIvfFlatRangeSearch(res, params, index, &queries, &radius, NULL, NULL, &row_offsets,
 *                        &indices, NULL, &n_neighbors, &status, NULL, filter);
 * cuvsIvfFlatRangeSearchParamsDestroy(params);
 * @endcode
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] params cuvsIvfFlatRangeSearchParams_t
 * @param[in] index IVF-Flat index
 * @param[in] queries device tensor [n_queries, dim]
 * @param[in] radii float32 device tensor [n_queries] or [1], or float32 host tensor [1]
 * @param[in] probe_margins optional float32 device tensor [n_queries] or [1] (NULL: every list),
 *            see cuvsComputeProbeMargins
 * @param[in] probe_list_spreads optional float32 device tensor [n_lists]: the list spreads of a
 *            cap-rule calibration, which its margins need (NULL: gap-rule margins), see
 *            cuvsComputeProbeMargins
 * @param[out] row_offsets int64 device tensor [n_queries + 1]
 * @param[out] indices int64 device tensor [capacity]
 * @param[out] distances optional float32 device tensor [capacity] (NULL: no distances)
 * @param[inout] n_neighbors int64 device tensor [1]: first free slot on entry and on exit
 * @param[out] status optional uint8 device tensor [n_queries] of cuvsRangeStatus (NULL: none)
 * @param[out] total_neighbors optional int64 device tensor [n_queries]: every query's number of
 *             pairs, exact, also beyond `params->max_k` (NULL: none)
 * @param[in] filter cuvsFilter (NO_FILTER or BITSET over the dataset indices)
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatRangeSearch(cuvsResources_t res,
                                               cuvsIvfFlatRangeSearchParams_t params,
                                               cuvsIvfFlatIndex_t index,
                                               DLManagedTensor* queries,
                                               DLManagedTensor* radii,
                                               DLManagedTensor* probe_margins,
                                               DLManagedTensor* probe_list_spreads,
                                               DLManagedTensor* row_offsets,
                                               DLManagedTensor* indices,
                                               DLManagedTensor* distances,
                                               DLManagedTensor* n_neighbors,
                                               DLManagedTensor* status,
                                               DLManagedTensor* total_neighbors,
                                               cuvsFilter filter);

/**
 * @brief Range search of an IVF-Flat index into a library-allocated result.
 *
 * Searches once with `params->capacity_hint` slots, then again only the queries whose rows did not
 * fit, with exactly the space they need, and merges the rows in query order. The result is the
 * same as one caller-owned search with enough capacity. With `params->max_k > 0` the calls hold
 * `max_k` slots per query (the hint is not used) and no query is searched again for lack of output
 * space. Synchronizes with the host.
 *
 * @code {.c}
 * #include <cuvs/neighbors/ivf_flat.h>
 *
 * cuvsRangeResult_t result;
 * cuvsRangeResultCreate(&result);
 * cuvsIvfFlatRangeSearchAlloc(res, params, index, &queries, &radius, NULL, NULL, result, NULL,
 *                             NULL, filter);
 * int64_t nnz;
 * cuvsRangeResultGetNnz(result, &nnz);
 * DLManagedTensor indices;  // a view of the result's memory
 * cuvsRangeResultGetIndices(result, &indices);
 * // ... use indices.dl_tensor.data ...
 * indices.deleter(&indices);
 * cuvsRangeResultDestroy(result);
 * @endcode
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] params cuvsIvfFlatRangeSearchParams_t
 * @param[in] index IVF-Flat index
 * @param[in] queries device tensor [n_queries, dim]
 * @param[in] radii float32 device tensor [n_queries] or [1], or float32 host tensor [1]
 * @param[in] probe_margins optional float32 device tensor [n_queries] or [1] (NULL: every list)
 * @param[in] probe_list_spreads optional float32 device tensor [n_lists] of a cap-rule
 *            calibration (NULL: gap-rule margins)
 * @param[inout] result a result from cuvsRangeResultCreate; its previous content is released
 * @param[out] status optional uint8 device tensor [n_queries] of cuvsRangeStatus: every query's
 *             final status, CUVS_RANGE_COMPLETE or, under `params->max_k`, CUVS_RANGE_TRUNCATED
 *             (NULL: none)
 * @param[out] total_neighbors optional int64 device tensor [n_queries]: every query's number of
 *             pairs, exact, also beyond `params->max_k` (NULL: none)
 * @param[in] filter cuvsFilter (NO_FILTER or BITSET over the dataset indices)
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatRangeSearchAlloc(cuvsResources_t res,
                                                    cuvsIvfFlatRangeSearchParams_t params,
                                                    cuvsIvfFlatIndex_t index,
                                                    DLManagedTensor* queries,
                                                    DLManagedTensor* radii,
                                                    DLManagedTensor* probe_margins,
                                                    DLManagedTensor* probe_list_spreads,
                                                    cuvsRangeResult_t result,
                                                    DLManagedTensor* status,
                                                    DLManagedTensor* total_neighbors,
                                                    cuvsFilter filter);

/**
 * @brief Calibrate the probe margins of an IVF-Flat index for range search.
 *
 * With ground truth (`gt_offsets`, `gt_indices` and `gt_distances` all given), the ground truth
 * must hold every indexed vector within the least selective calibration radius of each tuning
 * query. Without it (all three NULL), the ground truth comes from a range search of every list.
 * With `params->rule` CUVS_RANGE_PROBE_RULE_AUTO the calibration computes the margins of both the
 * gap and the cap rule and keeps the one that probes fewer rows for the tuning queries; a cap-rule
 * calibration's margins must be searched with its list spreads (see cuvsComputeProbeMargins).
 * Rejects indexes with adaptive centers. Synchronizes with the host.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] params cuvsRangeCalibrationParams_t (radii, coverage, alpha)
 * @param[in] index IVF-Flat index
 * @param[in] queries device tensor [n_queries, dim] of tuning queries
 * @param[in] gt_offsets optional int64 device tensor [n_queries + 1]
 * @param[in] gt_indices optional int64 device tensor [nnz] (dataset indices)
 * @param[in] gt_distances optional float32 device tensor [nnz]
 * @param[inout] calibration a calibration from cuvsRangeCalibrationCreate, filled on success
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatCalibrateRange(cuvsResources_t res,
                                                  cuvsRangeCalibrationParams_t params,
                                                  cuvsIvfFlatIndex_t index,
                                                  DLManagedTensor* queries,
                                                  DLManagedTensor* gt_offsets,
                                                  DLManagedTensor* gt_indices,
                                                  DLManagedTensor* gt_distances,
                                                  cuvsRangeCalibration_t calibration);

/**
 * @brief Whether a calibration was computed for this index (same metric, number of lists,
 * dimension and centroids), or is a uniform calibration of its metric.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] calibration the calibration
 * @param[in] index IVF-Flat index
 * @param[out] is_calibration the answer
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatIsCalibrationOf(cuvsResources_t res,
                                                   cuvsRangeCalibration_t calibration,
                                                   cuvsIvfFlatIndex_t index,
                                                   bool* is_calibration);
/**
 * @}
 */

/**
 * @defgroup ivf_flat_c_index_serialize IVF-Flat C-API serialize functions
 * @{
 */
/**
 * Save the index to file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @code{.cpp}
 * #include <cuvs/neighbors/ivf_flat.h>
 *
 * // Create cuvsResources_t
 * cuvsResources_t res;
 * cuvsError_t res_create_status = cuvsResourcesCreate(&res);
 *
 * // create an index with `cuvsIvfFlatBuild`
 * cuvsIvfFlatSerialize(res, "/path/to/index", index, true);
 * @endcode
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] filename the file name for saving the index
 * @param[in] index IVF-Flat index
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatSerialize(cuvsResources_t res,
                                 const char* filename,
                                 cuvsIvfFlatIndex_t index);

/**
 * Load index from file.
 *
 * Experimental, both the API and the serialization format are subject to change.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] filename the name of the file that stores the index
 * @param[out] index IVF-Flat index loaded disk
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatDeserialize(cuvsResources_t res,
                                   const char* filename,
                                   cuvsIvfFlatIndex_t index);
/**
 * @}
 */

/**
 * @defgroup ivf_flat_c_index_extend IVF-Flat index extend
 * @{
 */
/**
 * @brief Extend the index with the new data.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] new_vectors DLManagedTensor* the new vectors to add to the index
 * @param[in] new_indices DLManagedTensor* vector of new indices for the new vectors
 * @param[inout] index IVF-Flat index to be extended
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfFlatExtend(cuvsResources_t res,
                              DLManagedTensor* new_vectors,
                              DLManagedTensor* new_indices,
                              cuvsIvfFlatIndex_t index);
/**
 * @}
 */
#ifdef __cplusplus
}
#endif
