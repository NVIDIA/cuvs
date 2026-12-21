/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/cluster/kmeans.h>
#include <cuvs/core/c_api.h>
#include <cuvs/distance/distance.h>
#include <cuvs/neighbors/common.h>
#include <cuvs/neighbors/range_search.h>
#include <dlpack/dlpack.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <cuvs/core/export.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @defgroup ivf_rabitq_bitplane_c_index_params IVF-RaBitQ bit-plane index build parameters
 * @{
 *
 * A bit-plane IVF-RaBitQ index stores the RaBitQ codes of every vector (a `bits_per_dim`-bit code
 * per padded dimension of the rotated residual to its IVF list centroid) most significant bits
 * first, split into code levels: level `k` holds the next `level_bits[k]` bits of every dimension.
 * Levels `0..k` together are a valid shorter code, each with its own correction factors. A range
 * search scans level 0 of the probed lists, reads further levels only for the pairs a shorter code
 * cannot decide, and reads the vector itself (the index's attached rows) only for the pairs no
 * code level decides. See `cuvs/neighbors/ivf_rabitq_bitplane.hpp` for the full description.
 *
 * Supported metrics: L2Expanded, InnerProduct and CosineExpanded. Rows are float32 or float16;
 * queries are float32.
 */

/** The most code levels of an index (at most 8 code bits per dimension, at least 1 per level). */
#define CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS 8

/** @brief The random rotation applied before quantization. */
enum cuvsIvfRabitqBitplaneRotation {
  /**
   * A Haar-random orthogonal matrix, stored in the index; the failure probabilities of a range
   * search hold for this rotation.
   */
  CUVS_IVF_RABITQ_BITPLANE_ROTATION_HAAR = 0,
  /**
   * The fast Hadamard transform with Kac's walk: cheaper, but not Haar distributed, so the
   * failure probabilities are the Haar-model values, not guarantees.
   */
  CUVS_IVF_RABITQ_BITPLANE_ROTATION_FHT_KAC = 1,
};

/** @brief Where an array of the index lives. */
enum cuvsIvfRabitqBitplanePlacement {
  /** Device memory. */
  CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_DEVICE = 0,
  /** Pinned host memory, read by the kernels through unified addressing. */
  CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST = 1,
};

/** @brief Where a code level is while searching (see cuvsIvfRabitqBitplaneMemory). */
enum cuvsIvfRabitqBitplaneLevelPlacement {
  /** Device memory. */
  CUVS_IVF_RABITQ_BITPLANE_LEVEL_DEVICE = 0,
  /** Pinned host memory, read by the kernels through unified addressing. */
  CUVS_IVF_RABITQ_BITPLANE_LEVEL_HOST = 1,
  /** A level file, read while searching (see cuvsIvfRabitqBitplaneLevelFile). */
  CUVS_IVF_RABITQ_BITPLANE_LEVEL_FILE = 2,
};

/** @brief Storage type of the level-0 correction factors. */
enum cuvsIvfRabitqBitplaneFactorDtype {
  /** 16 bytes per row. */
  CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT32 = 0,
  /** 8 bytes per row (fp16 values with a per-list scale; the bounds stay rigorous). */
  CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT16 = 1,
};

/**
 * @brief The padding of the refine-level records (the levels after the first).
 *
 * Every refine level stores one record per row: the level's codes, then its four fp32 factors at
 * the next multiple of 16 bytes, then zero padding. It trades the memory the records take against
 * how fast a search reads them.
 */
enum cuvsIvfRabitqBitplaneRecordLayout {
  /**
   * Records padded to a multiple of 32 bytes, the sector the device reads, so that every record
   * starts a sector: the fastest reads. With 2-bit levels and 128 padded dimensions (65 to 128
   * dimensions) a record takes 64 bytes for 48 bytes of codes and factors (+33%).
   */
  CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED = 0,
  /**
   * Records padded to a multiple of 16 bytes: almost no memory over the codes and factors (48 bytes
   * per row with 2-bit levels and 128 padded dimensions, that is 65 to 128 dimensions; 85 records
   * to a 4 KiB block), slightly slower reads than CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED.
   */
  CUVS_IVF_RABITQ_BITPLANE_RECORD_PACKED = 1,
};

/**
 * @brief Parameters to build a bit-plane IVF-RaBitQ index.
 */
struct cuvsIvfRabitqBitplaneIndexParams {
  /** Distance type: L2Expanded, InnerProduct or CosineExpanded. */
  cuvsDistanceType metric;
  /** The number of inverted lists (clusters). */
  uint32_t n_lists;
  /** The number of code bits per dimension, in [1, 8]. */
  uint32_t bits_per_dim;
  /**
   * The number of code levels in `level_bits` (at most CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS); 0
   * uses 2-bit levels (`bits_per_dim` must then be even).
   */
  uint32_t n_levels;
  /**
   * The bits of every code level, most significant first (the first `n_levels` entries); they sum
   * to `bits_per_dim`. Level 0, the scanned level, has 1, 2 or 4 bits; later levels 1 to 4 bits.
   */
  uint32_t level_bits[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS];
  /** Storage type of the level-0 factors. */
  enum cuvsIvfRabitqBitplaneFactorDtype level0_factors;
  /**
   * The padding of the refine levels' records (CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED by default;
   * see cuvsIvfRabitqBitplaneRecordLayout for the memory each layout takes and the speed it buys
   * with refine levels in pinned host memory). With every level in device memory, the layout does
   * not change the search speed (within 1%).
   */
  enum cuvsIvfRabitqBitplaneRecordLayout refine_records;
  /** The number of iterations searching for k-means centers. */
  uint32_t kmeans_n_iters;
  /**
   * The k-means flavour of the coarse quantizer: balanced (equal-sized lists) or Lloyd's (centers
   * that follow the clusters: fewer lists per answer on clustered data, more list-size skew).
   */
  cuvsKMeansType kmeans_type;
  /** The number of data vectors per cluster used to train the k-means centers (at least 1). */
  uint32_t max_train_points_per_cluster;
  /** The random rotation applied before quantization. */
  enum cuvsIvfRabitqBitplaneRotation rotation;
  /**
   * Quantize every vector with one pre-estimated scaling factor (faster build); false searches a
   * rescale factor per vector (slightly tighter codes).
   */
  bool fast_quantize;
  /** Seed of the random rotation. */
  uint64_t seed;
  /**
   * The number of leading code levels (and their factors) kept in device memory; 0 keeps every
   * level there. Level 0 is always in device memory; the others go to pinned host memory.
   */
  uint32_t device_levels;
  /** Placement of the position -> dataset index map (8 bytes per row). */
  enum cuvsIvfRabitqBitplanePlacement id_map;
  /** The number of rows encoded per batch of the build. */
  int64_t batch_size;
  /**
   * When neither NULL nor empty, the build also writes the dataset to this file in the index's
   * order (CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX): a cuvs-bench binary file (`.fbin` for
   * float32 rows, `.f16bin` / `.hbin` for float16 rows) with a header of two uint32 (rows, dim),
   * whose row `p` is the dataset row at position `p` (so ids and ground truth computed from it are
   * positions, not dataset ids). Attach it with cuvsIvfRabitqBitplaneUpdateRowsFromFile at offset
   * 8 in CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX. A device dataset is gathered on the device; a
   * host dataset is read in order, as cuvsIvfRabitqBitplaneReorderRows reads its input with a zero
   * `buffer_bytes` (a buffer of a quarter of the available host memory, taken before the index's
   * arrays are allocated, so that refine levels in pinned host memory do not shrink it). The file
   * is written before the index's arrays are allocated, so a build that fails after that leaves the
   * complete file. It is written as `path + ".tmp"`, synced and renamed, so `path` is either
   * complete or untouched. The string is not copied: it must stay valid until the build returns.
   * NULL by default.
   *
   * Do not name the dataset's own file: the write would replace it. A host build refuses a path
   * (or its `.tmp` name) that is the file its dataset is mapped from (the same device and inode);
   * a device build cannot tell where its dataset came from.
   */
  const char* row_file_path;
};

typedef struct cuvsIvfRabitqBitplaneIndexParams* cuvsIvfRabitqBitplaneIndexParams_t;

/**
 * @brief Allocate bit-plane IVF-RaBitQ index params, and populate with default values
 *
 * @param[out] params cuvsIvfRabitqBitplaneIndexParams_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t
cuvsIvfRabitqBitplaneIndexParamsCreate(cuvsIvfRabitqBitplaneIndexParams_t* params);

/**
 * @brief De-allocate bit-plane IVF-RaBitQ index params
 *
 * @param[in] params
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t
cuvsIvfRabitqBitplaneIndexParamsDestroy(cuvsIvfRabitqBitplaneIndexParams_t params);
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_bitplane_c_range_search_params IVF-RaBitQ bit-plane range search parameters
 * @{
 */
/** @brief The kernel of the level-0 scan of a range search (every choice gives the same answer). */
enum cuvsIvfRabitqBitplaneScanKernel {
  /**
   * Chosen per list by the number of the batch's queries probing it: dp4a up to 4 queries, 16-query
   * tensor-core groups up to 16, 32-query groups above when the batch has more than 16 queries (the
   * tensor cores on sm_80 and newer, while their query block fits in shared memory). An explicit
   * kernel or group applies to every list.
   */
  CUVS_IVF_RABITQ_BITPLANE_SCAN_AUTO = 0,
  /** Integer dot products (dp4a), groups of up to 8 queries. */
  CUVS_IVF_RABITQ_BITPLANE_SCAN_DP4A = 1,
  /** Integer tensor-core MMA (sm_80 and newer), groups of 16 to 64 queries. */
  CUVS_IVF_RABITQ_BITPLANE_SCAN_MMA = 2,
};

/**
 * @brief Parameters of a bit-plane IVF-RaBitQ range search.
 *
 * Every (query, row) pair of a probed list is decided in code levels, then, for the pairs no code
 * level decides, by an exact comparison with the attached row. With a Haar rotation, a code level
 * decides a given pair on the wrong side of the radius with probability at most
 * `failure_probability / n_levels` per decision side (over the rotation drawn at build time).
 */
struct cuvsIvfRabitqBitplaneRangeSearchParams {
  /** Failure probability per pair and per decision side, split over the code levels. */
  double failure_probability;
  /**
   * Compare every pair accepted by a code level with its row: every returned pair is then within
   * the radius, and the distances are computed from the rows.
   */
  bool exact;
  /** Capacity per query of the buffers of undecided pairs between the levels (0: automatic). */
  int64_t band_capacity;
  /** The most queries planned and scanned at once (0: automatic); the answer does not change. */
  int64_t max_batch;
  /** Owning form only: pairs reserved for the first pass (0: a default from the queries). */
  int64_t capacity_hint;
  /**
   * The kernel of the level-0 scan (see cuvsIvfRabitqBitplaneScanKernel); an explicit kernel or
   * group applies to every list.
   */
  enum cuvsIvfRabitqBitplaneScanKernel kernel;
  /**
   * Queries per work group of the level-0 scan: 1, 2, 4 or 8 for dp4a; 16, 32 or 64 for MMA. 0:
   * chosen per list with the automatic kernel (see above), from the batch size with an explicit
   * kernel.
   */
  uint32_t scan_group_size;
  /**
   * At most `max_k` pairs per query (0: no cap): a query with more pairs gets a row of any `max_k`
   * of them and the status CUVS_RANGE_TRUNCATED (see "Result cap" in
   * `cuvs/neighbors/range_search.h`).
   */
  int64_t max_k;
  /**
   * Which pairs a capped row holds: CUVS_RANGE_SELECT_ANY (the default), or CUVS_RANGE_SELECT_BEST,
   * the `max_k` best, sorted from the best (every row is then sorted that way, also without a cap).
   * The best are ranked by exact distances: with CUVS_RANGE_SELECT_BEST the returned pairs are
   * compared with their rows, as with `exact`. Under a cap, before the exact level, a query keeps
   * only the pairs that can rank among its `max_k` best by their code-level bounds (trusted as the
   * code levels' decisions are, see `failure_probability`); the others take no row read. `exact`
   * does not cover this pruning: a pruned pair is never compared with its row. A failed bound can
   * change which pairs rank among the best, so the probability of a wrong best row grows with the
   * pairs a query holds before the exact level, not with `max_k`. A query whose pruning dropped one
   * of its best pairs outright is reported CUVS_RANGE_INCOMPLETE (its row is not written), and the
   * owning form searches it again without pruning. Every row is ranked by exact distances only
   * without a cap, or with an index of one code level.
   */
  cuvsRangeSelect select;
  /**
   * With `max_k > 0` and CUVS_RANGE_SELECT_ANY: decide every candidate of a query, so that its
   * total is exact. When false, a query that holds `max_k` decided pairs after a code level stops
   * there (no further code-level reads, exact-level comparisons or file rows for it): its row is
   * still `max_k` pairs within the radius, and its total is a lower bound of at least `max_k` (a
   * caller-owned row of such a query that does not fit the capacity, for example every row of a
   * count-only call, is CUVS_RANGE_OVERFLOW with the same lower-bound total; its length, `max_k`,
   * is exact).
   *
   * With CUVS_RANGE_SELECT_BEST under a cap: true prunes only accepted pairs before the exact level
   * (the totals stay exact); false also prunes undecided pairs that cannot rank among the best, and
   * a query that loses one has a lower-bound total (at least `max_k`) and is truncated.
   */
  bool exact_totals;
  /**
   * Regroup the exact level's pairs by row, so that the pairs of one row are decided close
   * together. Default false: the plain exact level, with no regroup launch and no regroup
   * workspace (the estimate's `regroup_bytes` is 0). It applies with rows in device memory,
   * CUVS_RANGE_SELECT_ANY, no cap and batches of at least 64 queries. Enable it when one search at
   * a time runs on the device: it pays at large radii (1.045-1.18x faster at about 10,000
   * neighbors per query with batches of 128 and 1,024 queries; not measured with batches of 64);
   * when several searches share the device, it may cost about 1-2% at small radii (within the noise
   * of that measurement), possibly because it is one cooperative kernel launch. The answer is the
   * same either way. See the C++ `range_search_params::exact_regroup`.
   */
  bool exact_regroup;
};

typedef struct cuvsIvfRabitqBitplaneRangeSearchParams* cuvsIvfRabitqBitplaneRangeSearchParams_t;

/**
 * @brief Allocate bit-plane IVF-RaBitQ range search params, and populate with default values
 *
 * @param[out] params cuvsIvfRabitqBitplaneRangeSearchParams_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t
cuvsIvfRabitqBitplaneRangeSearchParamsCreate(cuvsIvfRabitqBitplaneRangeSearchParams_t* params);

/**
 * @brief De-allocate bit-plane IVF-RaBitQ range search params
 *
 * @param[in] params
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t
cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(cuvsIvfRabitqBitplaneRangeSearchParams_t params);
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_bitplane_c_index IVF-RaBitQ bit-plane index
 * @{
 */
/**
 * @brief Opaque handle of a bit-plane IVF-RaBitQ index (empty until built or deserialized).
 *
 * The index does not own the rows its exact level reads: they are attached with
 * cuvsIvfRabitqBitplaneUpdateRows (a device-memory build attaches its dataset) or
 * cuvsIvfRabitqBitplaneUpdateRowsFromFile, must outlive every search, and are not serialized.
 *
 * The index owns its arrays, in device memory and in pinned host memory (the levels and id map
 * placed in host memory come from a pinned memory resource the index owns): it may outlive the
 * resources it was built or deserialized with, and be searched with others. Its device arrays are
 * freed on the stream they were allocated on, so a stream set on those resources (cuvsStreamSet)
 * must outlive the index.
 *
 * Searches of one index may run at once from several host threads, each with its own resources.
 * Building, deserializing into, or attaching rows to an index (cuvsIvfRabitqBitplaneUpdateRows,
 * cuvsIvfRabitqBitplaneUpdateRowsFromFile) must not run while it is searched.
 */
typedef struct cuvsIvfRabitqBitplaneIndex* cuvsIvfRabitqBitplaneIndex_t;

/**
 * @brief Allocate an empty bit-plane IVF-RaBitQ index
 *
 * @param[out] index cuvsIvfRabitqBitplaneIndex_t to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIndexCreate(cuvsIvfRabitqBitplaneIndex_t* index);

/**
 * @brief De-allocate a bit-plane IVF-RaBitQ index and its memory
 *
 * @param[in] index cuvsIvfRabitqBitplaneIndex_t to de-allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIndexDestroy(cuvsIvfRabitqBitplaneIndex_t index);

/**
 * @brief The data type of the index's rows (float32 or float16); `code == 0, bits == 0` for an
 * empty index.
 *
 * @param[in] index the index
 * @param[out] dtype the row data type
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIndexGetDtype(cuvsIvfRabitqBitplaneIndex_t index,
                                                           DLDataType* dtype);

/**
 * @brief The distance metric of a built index
 *
 * @param[in] index the index
 * @param[out] metric the metric
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIndexGetMetric(cuvsIvfRabitqBitplaneIndex_t index,
                                                            cuvsDistanceType* metric);

/**
 * @brief The number of indexed rows
 *
 * @param[in] index the index
 * @param[out] size the number of rows
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIndexGetSize(cuvsIvfRabitqBitplaneIndex_t index,
                                                          int64_t* size);

/**
 * @brief The dimensionality of the indexed rows
 *
 * @param[in] index the index
 * @param[out] dim the dimensionality
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIndexGetDim(cuvsIvfRabitqBitplaneIndex_t index,
                                                         int64_t* dim);

/**
 * @brief The number of IVF lists
 *
 * @param[in] index the index
 * @param[out] n_lists the number of lists
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIndexGetNLists(cuvsIvfRabitqBitplaneIndex_t index,
                                                            int64_t* n_lists);

/**
 * @brief The code level schedule of a built index
 *
 * @param[in] index the index
 * @param[out] n_levels the number of code levels
 * @param[out] level_bits optional (NULL: not written) host array of
 *             CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS elements: the bits of every level
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIndexGetLevelBits(cuvsIvfRabitqBitplaneIndex_t index,
                                                               uint32_t* n_levels,
                                                               uint32_t* level_bits);

/**
 * @brief The memory placement of a built index; any output may be NULL
 *
 * @param[in] index the index
 * @param[out] device_levels the number of leading levels in device memory
 * @param[out] host_levels the number of refine levels after them in pinned host memory (all of
 *             them as built or loaded without a level file; the others are read from the attached
 *             level file; 0 before an index loaded without them is attached)
 * @param[out] id_map placement of the position -> dataset index map
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t
cuvsIvfRabitqBitplaneIndexGetPlacement(cuvsIvfRabitqBitplaneIndex_t index,
                                       uint32_t* device_levels,
                                       uint32_t* host_levels,
                                       enum cuvsIvfRabitqBitplanePlacement* id_map);

/**
 * @brief The padding of the refine levels' records of a built index
 *
 * @param[in] index the index
 * @param[out] refine_records the record layout
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIndexGetRefineRecordLayout(
  cuvsIvfRabitqBitplaneIndex_t index, enum cuvsIvfRabitqBitplaneRecordLayout* refine_records);

/**
 * @brief Whether rows are attached to the index (in memory or as a file), as a search needs
 *
 * @param[in] index the index
 * @param[out] has_rows the answer
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIndexHasRows(cuvsIvfRabitqBitplaneIndex_t index,
                                                          bool* has_rows);
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_bitplane_c_index_build IVF-RaBitQ bit-plane index build
 * @{
 */
/**
 * @brief Build a bit-plane IVF-RaBitQ index.
 *
 * The dataset is float32 or float16, row-major [n_rows, dim]:
 *  - in device memory (`kDLCUDA`, `kDLCUDAManaged`): the dataset is also attached as the index's
 *    rows, so it must outlive the index's searches (or be replaced with
 *    cuvsIvfRabitqBitplaneUpdateRows);
 *  - in host memory (`kDLCPU`, `kDLCUDAHost`, e.g. a memory-mapped file): it is streamed in
 *    batches through pinned buffers and no rows are attached; attach them before searching.
 *
 * Row `i` of the dataset has index `i`.
 *
 * @code {.c}
 * #include <cuvs/core/c_api.h>
 * #include <cuvs/neighbors/ivf_rabitq_bitplane.h>
 *
 * cuvsResources_t res;
 * cuvsResourcesCreate(&res);
 * DLManagedTensor dataset;  // float32 [n_rows, dim] on the device
 * cuvsIvfRabitqBitplaneIndexParams_t params;
 * cuvsIvfRabitqBitplaneIndexParamsCreate(&params);
 * params->metric  = InnerProduct;
 * params->n_lists = 1024;
 * cuvsIvfRabitqBitplaneIndex_t index;
 * cuvsIvfRabitqBitplaneIndexCreate(&index);
 * cuvsIvfRabitqBitplaneBuild(res, params, &dataset, index);
 * // ... search ...
 * cuvsIvfRabitqBitplaneIndexDestroy(index);
 * cuvsIvfRabitqBitplaneIndexParamsDestroy(params);
 * cuvsResourcesDestroy(res);
 * @endcode
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] params cuvsIvfRabitqBitplaneIndexParams_t
 * @param[in] dataset float32 or float16 tensor [n_rows, dim], on the device or the host
 * @param[inout] index an index from cuvsIvfRabitqBitplaneIndexCreate; its previous content is
 *               released when the build starts. A call that fails before then (a NULL argument,
 *               or `params` with an unknown enum value or more than
 *               CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS levels) leaves it unchanged; a later failure
 *               leaves it empty
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneBuild(cuvsResources_t res,
                                                   cuvsIvfRabitqBitplaneIndexParams_t params,
                                                   DLManagedTensor* dataset,
                                                   cuvsIvfRabitqBitplaneIndex_t index);

/**
 * @brief The order of the rows attached to an index for its exact level.
 *
 * Both orders give the same answers. The positions go list by list, so in the index's order the
 * rows of a list are contiguous, and the rows a batch takes from a list share pages and coalesce
 * into fewer reads: with rows much smaller than a page on file, this cuts the exact level's reads
 * (on Deep-100M with 192-byte rows, {2,2,2} levels and batches of 128, about 2x fewer). The build
 * writes an index-ordered file (`row_file_path` of cuvsIvfRabitqBitplaneIndexParams), and
 * cuvsIvfRabitqBitplaneReorderRows writes one from a dataset-order file;
 * cuvsIvfRabitqBitplaneRowPositions finds the rows of dataset ids in it.
 */
enum cuvsIvfRabitqBitplaneRowOrder {
  /** Row `i` is the dataset's row `i`, in the order the index was built from. */
  CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_DATASET = 0,
  /** Row `p` is the row at the index's position `p`. */
  CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX = 1,
};

/**
 * @brief Attach the rows the exact level of a search reads (non-owning).
 *
 * The rows are the dataset the index was built from, in the order `order`, with the index's dtype:
 * on the device, or in host memory the device can access (pinned or managed). They must outlive
 * every search; they replace any rows attached before. They are checked as a row file's are (see
 * cuvsIvfRabitqBitplaneUpdateRowsFromFile): the rows the build sampled must match their hashes at
 * their records in `order`, so rows in the other order fail at an order witness. This copies the
 * sampled rows to the host (at most 18 single-row copies, on the stream of `res`, which is
 * synchronized); a search does no checks.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[inout] index the index
 * @param[in] rows tensor [n_rows, dim] of the index's dtype
 * @param[in] order the order of `rows` (see cuvsIvfRabitqBitplaneRowOrder)
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneUpdateRows(cuvsResources_t res,
                                                        cuvsIvfRabitqBitplaneIndex_t index,
                                                        DLManagedTensor* rows,
                                                        enum cuvsIvfRabitqBitplaneRowOrder order);

/**
 * @brief How a search reads data that is not in device memory: the exact level's rows attached
 * from a file (see cuvsIvfRabitqBitplaneUpdateRowsFromFile) and the refine levels read from a level
 * file (see cuvsIvfRabitqBitplaneUpdateLevels: BUFFERED or DIRECT; its `host_levels` are read into
 * pinned host memory as PINNED reads a row file).
 *
 * The modes trade RAM for latency and its predictability. PINNED holds the whole data in pinned
 * RAM, and a search takes as long cold as warm. BUFFERED holds what the page cache keeps
 * (reclaimable, shared with every other process): rows that repeated or overlapping queries need
 * again come from RAM, so a warm cache is much faster than a cold one, and every row read costs one
 * more copy, from the page cache to the staging buffer. DIRECT holds nothing: every row comes from
 * the drive, cold or warm. A measurement of BUFFERED is cold or warm and should say which (drop
 * the page cache before a cold run); DIRECT is the drive's worst case. Every mode gives the same
 * answers.
 */
enum cuvsIvfRabitqBitplaneIoMode {
  /**
   * The rows are read into pinned host memory the index owns when the file is attached (with
   * O_DIRECT where the file system supports it, so that they do not fill the page cache), and the
   * file is closed; a search reads them through unified addressing and nothing from the file.
   */
  CUVS_IVF_RABITQ_BITPLANE_IO_PINNED = 0,
  /**
   * A search reads the rows it needs from the file through the page cache, without readahead
   * (POSIX_FADV_RANDOM: a read reads only its pages, the same device bytes as
   * CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT), on the reader team, into pinned staging buffers (the
   * default of the C++ `row_file`). Every reader thread reads through a descriptor of its own on
   * the same file (opened together on the reader's first buffered read, through /proc/self/fd, or
   * by path with an inode check where /proc is not mounted, with O_NOATIME where permitted), so
   * that the threads do not contend on one open file: a file is open up to `io_threads` more times
   * while it is attached; fewer when the process is near its limit of open descriptors
   * (RLIMIT_NOFILE), or when a reopen fails or is not on the reader's inode (the threads past them
   * read through the reader's own descriptor); and none when `io_threads` is 1.
   */
  CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED = 1,
  /**
   * As CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED, but the reads bypass the page cache (O_DIRECT, where
   * the file system supports it; buffered reads otherwise).
   */
  CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT = 2,
};

/**
 * @brief Read the rows the exact level of a search needs from a file.
 *
 * The file holds the dataset rows the index was built from, raw, row-major, in build order or in
 * the index's order (`order`): `size * dim` contiguous elements of the index's dtype from byte
 * `offset` on. The file may hold other data before and after them, so an index built from a range
 * of rows of a larger file reads them in place (for rows `[r0, r0 + n)` of a `.fbin` / `.f16bin`
 * file with a 2 x uint32 header, `offset` is `8 + r0 * dim * element size`). The file is opened
 * when attached (read-only) and checked: it must hold at least `offset + size * dim * element
 * size` bytes, and the rows the build sampled must match their hashes at their records (16 rows
 * and two order witnesses, at their ids in dataset order, at their positions in the index's
 * order). This catches most wrong offsets, element types and row permutations, and every file
 * attached in the wrong order (it fails at a witness). The path is never written into a serialized
 * index. With CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED (the recommended default) or
 * CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT the index keeps its descriptors while the file is attached
 * (with CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED one per reader thread, see
 * cuvsIvfRabitqBitplaneIoMode), and a search gathers the rows of its exact-level pairs from the
 * file through pinned staging buffers and synchronizes its stream to do so; with
 * CUVS_IVF_RABITQ_BITPLANE_IO_PINNED the rows are read into pinned host memory the index owns
 * (`size * dim * element size` bytes, plus less than 12 KiB) and the file is closed.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[inout] index the index
 * @param[in] path the file
 * @param[in] offset byte offset of the first row (a multiple of the element size)
 * @param[in] io_mode how the rows are read (see cuvsIvfRabitqBitplaneIoMode):
 *            CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED is the default of the C++ API
 * @param[in] order the order of the rows in the file (see cuvsIvfRabitqBitplaneRowOrder)
 * @param[in] io_threads the most threads (each with one read in flight) that read the rows of one
 *            search call (with CUVS_IVF_RABITQ_BITPLANE_IO_PINNED: the rows of the attach): the
 *            searching thread and io_threads - 1 threads of the file's reader, kept with the file
 *            and shared by concurrent searches; 0 picks four times the hardware threads, between
 *            16 and 64
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t
cuvsIvfRabitqBitplaneUpdateRowsFromFile(cuvsResources_t res,
                                        cuvsIvfRabitqBitplaneIndex_t index,
                                        const char* path,
                                        uint64_t offset,
                                        enum cuvsIvfRabitqBitplaneIoMode io_mode,
                                        enum cuvsIvfRabitqBitplaneRowOrder order,
                                        uint32_t io_threads);

/**
 * @brief The order of the rows attached to an index (see cuvsIvfRabitqBitplaneRowOrder)
 *
 * @param[in] index the index
 * @param[out] order the order of the attached rows (CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_DATASET
 *             when none are attached)
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIndexGetRowsOrder(
  cuvsIvfRabitqBitplaneIndex_t index, enum cuvsIvfRabitqBitplaneRowOrder* order);

/**
 * @brief Write the rows of a dataset-order row file in the index's order.
 *
 * The rows of the input file (as in cuvsIvfRabitqBitplaneUpdateRowsFromFile, in
 * CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_DATASET; checked against the build's fingerprint) go to
 * `out_path` as a cuvs-bench binary file: a header of two uint32 (rows, dim), then the rows of
 * positions 0, 1, ... (what `row_file_path` of cuvsIvfRabitqBitplaneIndexParams writes at build).
 * Attach it with cuvsIvfRabitqBitplaneUpdateRowsFromFile at offset 8 in
 * CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX. `out_path` is written as `out_path + ".tmp"`, synced
 * and renamed, so it is either complete or untouched. An `out_path` that would replace or truncate
 * the input (`out_path` or `out_path + ".tmp"` is the input file: the same device and inode, also
 * through a link) is refused before anything is written.
 *
 * Memory and reads: the output is assembled in a host buffer of `floor(buffer_bytes / row bytes)`
 * rows (at least one, at most all of them), one range of positions at a time, and the input is
 * read in order once per range, 64 MiB at a time (with O_DIRECT unless `io_mode` is
 * CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED). On top of the buffer: the 64 MiB input block and a host
 * copy of the id map's inverse (8 bytes per row). The default buffer is a quarter of the host
 * memory available at the call (`MemAvailable`), at least 256 MiB and at most a quarter of the
 * host's memory; pass `buffer_bytes` to bound it further (each halving doubles the passes over the
 * input). An index with refine levels in pinned host memory leaves that much less for the buffer.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] index the index built from the rows
 * @param[in] path the dataset-order row file
 * @param[in] offset byte offset of its first row (a multiple of the element size)
 * @param[in] io_mode how the input is read (see cuvsIvfRabitqBitplaneIoMode)
 * @param[in] io_threads the most threads that read the input (0: as in
 *            cuvsIvfRabitqBitplaneUpdateRowsFromFile)
 * @param[in] out_path the file to write
 * @param[in] buffer_bytes bytes of the output buffer; 0: a quarter of the available host memory
 *            (at least 256 MiB, at most a quarter of the host's memory)
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneReorderRows(cuvsResources_t res,
                                                         cuvsIvfRabitqBitplaneIndex_t index,
                                                         const char* path,
                                                         uint64_t offset,
                                                         enum cuvsIvfRabitqBitplaneIoMode io_mode,
                                                         uint32_t io_threads,
                                                         const char* out_path,
                                                         uint64_t buffer_bytes);

/**
 * @brief The index positions of dataset ids: where their rows are in an index-ordered row file.
 *
 * `positions[i]` is the position `p` whose dataset row is `ids[i]`, or -1 if `ids[i]` is not in
 * the index. One pass over the id map (after a sort of `ids`), on the stream of `res`.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] index the index
 * @param[in] ids int64 device tensor [n] of dataset ids
 * @param[out] positions int64 device tensor [n]
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneRowPositions(cuvsResources_t res,
                                                          cuvsIvfRabitqBitplaneIndex_t index,
                                                          DLManagedTensor* ids,
                                                          DLManagedTensor* positions);

/**
 * @brief A file holding the refine levels of a bit-plane index (see
 * cuvsIvfRabitqBitplaneWriteLevelFile and cuvsIvfRabitqBitplaneUpdateLevels).
 *
 * The file holds every refine level (levels 1, 2, ...) of one index, byte for byte the records the
 * index keeps in memory (see `refine_records` of cuvsIvfRabitqBitplaneIndexParams): a 4 KiB
 * header, then each level's array in level order (whole 4 KiB blocks of records, in position
 * order). No record straddles a block, so a refine level reads one 4 KiB page for each record it
 * needs.
 *
 * The levels are placed in level order: levels [0, device_levels) in device memory, the next
 * `host_levels` in pinned host memory (read from the file when it is attached), and the rest read
 * from the file while searching. A level file is a capacity option, not a speed option: use it
 * when the refine levels do not fit in host RAM. Refine-level reads are not pruned, so a search
 * reads far more from the drive. On Deep-100M {2,2,2} (batches of 128 queries, rows read with
 * CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT in the index's order) a level file read with
 * CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT ran at 0.26-0.28x the speed of pinned levels uncapped and
 * 0.06x for best-k 100, limited by the drive's reads per second and bandwidth; read with
 * CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED from a warm page cache it ran at 0.67-0.86x. It frees the
 * pinned host memory of the levels it serves (12.8 GB there). `host_levels` makes it a middle
 * tier: the leading refine levels stay in pinned host memory and only the later ones, which see
 * fewer pairs, are read from the drive.
 *
 * Building and loading: the build keeps every level in memory, the levels past `device_levels` in
 * pinned host memory (cuvsIvfRabitqBitplaneEstimateMemory estimates them: at a billion rows of 96
 * dimensions with levels {2,2,2}, the two refine levels take 2 x 64 GB with aligned records, 2 x 48
 * GB packed), so the build host must be able to pin them. Write the level file there
 * (cuvsIvfRabitqBitplaneWriteLevelFile) and the index (cuvsIvfRabitqBitplaneSerialize); a search
 * host that cannot pin the levels loads the index with
 * cuvsIvfRabitqBitplaneDeserializeWithPlacement and the level file, which allocates only its
 * `host_levels`.
 */
struct cuvsIvfRabitqBitplaneLevelFile {
  /** The file; opened when attached, and never written into a serialized index. */
  const char* path;
  /**
   * How the levels on the file are read while searching (see cuvsIvfRabitqBitplaneIoMode):
   * CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED (the default of the C++ `level_file`; with it every reader
   * thread reads through a descriptor of its own on the file) or
   * CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT. The levels kept in pinned host memory are given by
   * `host_levels`.
   */
  enum cuvsIvfRabitqBitplaneIoMode io_mode;
  /**
   * The most threads that read the records of one refine level of a search, each with one read in
   * flight: the searching thread and io_threads - 1 threads of the file's reader, kept with the
   * file and shared by concurrent searches (and the threads that read the `host_levels` when the
   * file is attached); 0 picks four times the hardware threads, between 16 and 64.
   */
  uint32_t io_threads;
  /**
   * The number of refine levels after `device_levels` kept in pinned host memory, in
   * [0, n_levels - device_levels]: they are read from the file into it when it is attached (once,
   * in one pass with O_DIRECT where the file system supports it, so that they do not fill the page
   * cache), and the levels after them are read from the file while searching, by `io_mode`. 0 reads
   * every refine level from the file while searching; n_levels - device_levels keeps every refine
   * level in pinned host memory, and the file is closed once they are read.
   */
  uint32_t host_levels;
};

/**
 * @brief Attach the refine levels beyond `device_levels` from a level file: its `host_levels` into
 * pinned host memory, the levels after them read from the file.
 *
 * The file is opened read-only and checked before the index changes: its header must describe this
 * index (its shape, level schedule and record layout, and the level-0 codes of sampled positions,
 * which tell the build apart), and sampled records of every level past `device_levels` must match
 * the header's hashes. `io_mode` must be CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED or
 * CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT, and `host_levels` at most n_levels - device_levels.
 *
 * The index then drops the levels it held past `device_levels` (its pinned levels and an attached
 * level file), allocates pinned host memory for exactly the `host_levels` levels and reads them
 * into it, in one pass with O_DIRECT where the file system supports it (where it does not, the read
 * goes through the page cache, which counts against a memory cgroup's limit while it runs). If the
 * allocation or the read fails the levels are dropped, and a search fails until a later attach. The
 * peak of pinned memory is the larger of the old and the new levels, not their sum. The levels
 * after the `host_levels` stay on the file, and the index keeps its descriptors (with
 * CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED one per reader thread, see cuvsIvfRabitqBitplaneIoMode):
 * before each refine level that reads a level from the file, a search gathers the records of the
 * level's undecided pairs (their distinct positions, as 4 KiB pages, sorted and coalesced) through
 * pinned staging into device memory, and synchronizes its stream to do so. Every placement gives
 * the same answers. Levels in device memory stay there.
 *
 * Must not run while a search of the index runs: synchronize the streams of its searches first (the
 * pinned levels are freed at once).
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[inout] index the index
 * @param[in] file the level file
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t
cuvsIvfRabitqBitplaneUpdateLevels(cuvsResources_t res,
                                  cuvsIvfRabitqBitplaneIndex_t index,
                                  const struct cuvsIvfRabitqBitplaneLevelFile* file);

/**
 * @brief Write the refine levels of an index to a level file (see cuvsIvfRabitqBitplaneLevelFile).
 *
 * Every refine level is written, so the file serves any `device_levels`. The levels must be in
 * memory (device or pinned host memory, not on a level file). `path` is written as
 * `path + ".tmp"`, synced and renamed, so it is either complete or untouched. Attach it with
 * cuvsIvfRabitqBitplaneUpdateLevels.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] index the index
 * @param[in] path the file to write
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneWriteLevelFile(cuvsResources_t res,
                                                            cuvsIvfRabitqBitplaneIndex_t index,
                                                            const char* path);

/**
 * @brief The pinned host memory an index holds
 *
 * The `host_levels` refine levels after `device_levels` (and 4 KiB for their alignment), a host id
 * map, the rows of a row file attached with CUVS_IVF_RABITQ_BITPLANE_IO_PINNED. The staging pools
 * of row and level files are not included.
 *
 * @param[in] index the index
 * @param[out] pinned_bytes bytes of pinned host memory
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIndexGetPinnedBytes(cuvsIvfRabitqBitplaneIndex_t index,
                                                                 uint64_t* pinned_bytes);
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_bitplane_c_range_search IVF-RaBitQ bit-plane range search
 * @{
 *
 * Range search returns, for every query, every indexed vector within the query's radius (see
 * `cuvs/neighbors/range_search.h`). Without probe margins, the certified probe rule scans exactly
 * the lists that can hold a vector within the radius; with them, the lists within the margins.
 */
/**
 * @brief Range search of a bit-plane IVF-RaBitQ index into caller-owned buffers.
 *
 * The output protocol is the one of cuvsIvfFlatRangeSearch: the CSR rows are appended at
 * `*n_neighbors` (the first free slot on entry, the next one on exit), a query whose row does not
 * fit is reported as CUVS_RANGE_OVERFLOW with an exact length, and a capacity equal to the first
 * free slot only counts. A query whose undecided pairs overflow the index's internal buffers is
 * reported as CUVS_RANGE_INCOMPLETE (not written; its length is a lower bound, which may vary
 * between runs); the owning form searches such queries again. No host synchronization, unless a
 * search reads rows or refine levels from a file (CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED or
 * CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT).
 *
 * @code {.c}
 * #include <cuvs/neighbors/ivf_rabitq_bitplane.h>
 *
 * // `queries` float32 [n_queries, dim] on the device; `radius` a float32 host tensor [1];
 * // `row_offsets` int64 [n_queries + 1], `indices` int64 [capacity], `n_neighbors` int64 [1]
 * // (set to 0) and `status` uint8 [n_queries] on the device.
 * cuvsIvfRabitqBitplaneRangeSearchParams_t params;
 * cuvsIvfRabitqBitplaneRangeSearchParamsCreate(&params);
 * params->exact = true;
 * cuvsFilter filter = {.addr = 0, .type = NO_FILTER};
 * cuvsIvfRabitqBitplaneRangeSearch(res, params, index, &queries, &radius, NULL, &row_offsets,
 *                                  &indices, NULL, &n_neighbors, &status, NULL, filter);
 * cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(params);
 * @endcode
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] params cuvsIvfRabitqBitplaneRangeSearchParams_t
 * @param[in] index the index, with rows attached
 * @param[in] queries float32 device tensor [n_queries, dim]
 * @param[in] radii float32 device tensor [n_queries] or [1], or float32 host tensor [1]
 * @param[in] probe_margins optional float32 device tensor [n_queries] or [1] (NULL: the certified
 *            probe rule), see cuvsComputeProbeMargins
 * @param[out] row_offsets int64 device tensor [n_queries + 1]
 * @param[out] indices int64 device tensor [capacity]
 * @param[out] distances optional float32 device tensor [capacity] (NULL: no distances)
 * @param[inout] n_neighbors int64 device tensor [1]: first free slot on entry and on exit
 * @param[out] status optional uint8 device tensor [n_queries] of cuvsRangeStatus (NULL: none)
 * @param[out] total_neighbors optional int64 device tensor [n_queries]: every query's number of
 *             pairs, also beyond `params->max_k` (a lower bound, which may vary between runs,
 *             for incomplete queries, and, without `params->exact_totals`, for truncated ones and
 *             for the overflow rows of such queries; NULL: none)
 * @param[in] filter cuvsFilter (NO_FILTER or BITSET over the dataset indices)
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t
cuvsIvfRabitqBitplaneRangeSearch(cuvsResources_t res,
                                 cuvsIvfRabitqBitplaneRangeSearchParams_t params,
                                 cuvsIvfRabitqBitplaneIndex_t index,
                                 DLManagedTensor* queries,
                                 DLManagedTensor* radii,
                                 DLManagedTensor* probe_margins,
                                 DLManagedTensor* row_offsets,
                                 DLManagedTensor* indices,
                                 DLManagedTensor* distances,
                                 DLManagedTensor* n_neighbors,
                                 DLManagedTensor* status,
                                 DLManagedTensor* total_neighbors,
                                 cuvsFilter filter);

/**
 * @brief Range search of a bit-plane IVF-RaBitQ index into a library-allocated result.
 *
 * Searches once with `params->capacity_hint` slots, then again only the queries whose rows did not
 * fit (with exactly the space they need) and the incomplete queries (with the buffer capacity they
 * reported needing, as often as that capacity grows; a query whose buffers do not fit in the
 * workspace, or need more than 2^30 pairs, is an error), and merges the rows in query order.
 * With `params->max_k > 0` the calls hold `max_k` slots per query (the hint is not used) and only
 * incomplete queries are searched again. Synchronizes with the host.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] params cuvsIvfRabitqBitplaneRangeSearchParams_t
 * @param[in] index the index, with rows attached
 * @param[in] queries float32 device tensor [n_queries, dim]
 * @param[in] radii float32 device tensor [n_queries] or [1], or float32 host tensor [1]
 * @param[in] probe_margins optional float32 device tensor [n_queries] or [1] (NULL: the certified
 *            probe rule)
 * @param[inout] result a result from cuvsRangeResultCreate; its previous content is released
 * @param[out] status optional uint8 device tensor [n_queries] of cuvsRangeStatus: every query's
 *             final status, CUVS_RANGE_COMPLETE or, under `params->max_k`, CUVS_RANGE_TRUNCATED
 *             (NULL: none). Without `params->exact_totals` a truncated query's total may be
 *             exactly `max_k`: the status tells it from a complete row of `max_k` pairs
 * @param[out] total_neighbors optional int64 device tensor [n_queries]: every query's number of
 *             pairs, also beyond `params->max_k` (a lower bound for truncated queries without
 *             `params->exact_totals`; NULL: none)
 * @param[in] filter cuvsFilter (NO_FILTER or BITSET over the dataset indices)
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t
cuvsIvfRabitqBitplaneRangeSearchAlloc(cuvsResources_t res,
                                      cuvsIvfRabitqBitplaneRangeSearchParams_t params,
                                      cuvsIvfRabitqBitplaneIndex_t index,
                                      DLManagedTensor* queries,
                                      DLManagedTensor* radii,
                                      DLManagedTensor* probe_margins,
                                      cuvsRangeResult_t result,
                                      DLManagedTensor* status,
                                      DLManagedTensor* total_neighbors,
                                      cuvsFilter filter);

/**
 * @brief Calibrate the probe margins of a bit-plane IVF-RaBitQ index for range search.
 *
 * The ground truth holds every tuning query's true neighbors within the least selective
 * calibration radius (or beyond), as CSR rows with distances (for example the owning result of an
 * exact range search). Synchronizes with the host.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] params cuvsRangeCalibrationParams_t (radii, coverage, alpha)
 * @param[in] index the index
 * @param[in] queries float32 device tensor [n_queries, dim] of tuning queries
 * @param[in] gt_offsets int64 device tensor [n_queries + 1]
 * @param[in] gt_indices int64 device tensor [nnz] (dataset indices)
 * @param[in] gt_distances float32 device tensor [nnz]
 * @param[inout] calibration a calibration from cuvsRangeCalibrationCreate, filled on success
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneCalibrateRange(cuvsResources_t res,
                                                            cuvsRangeCalibrationParams_t params,
                                                            cuvsIvfRabitqBitplaneIndex_t index,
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
 * @param[in] index the index
 * @param[out] is_calibration the answer
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneIsCalibrationOf(cuvsResources_t res,
                                                             cuvsRangeCalibration_t calibration,
                                                             cuvsIvfRabitqBitplaneIndex_t index,
                                                             bool* is_calibration);
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_bitplane_c_index_serialize IVF-RaBitQ bit-plane index serialize
 * @{
 */
/**
 * @brief Save the index to a file. The attached rows (or row file) are not written.
 *
 * An index whose refine levels past `device_levels` are not in memory is refused before anything
 * is written: levels read from a level file (cuvsIvfRabitqBitplaneUpdateLevels with fewer
 * `host_levels` than the refine levels past `device_levels`) or dropped by a failed attach. Attach
 * the level file with `host_levels` = n_levels - device_levels first.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] filename the file name for saving the index
 * @param[in] index the index
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneSerialize(cuvsResources_t res,
                                                       const char* filename,
                                                       cuvsIvfRabitqBitplaneIndex_t index);

/**
 * @brief Load an index from a file written by cuvsIvfRabitqBitplaneSerialize, with its serialized
 * memory placement. Attach its rows before searching.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] filename the name of the file that stores the index
 * @param[inout] index an index from cuvsIvfRabitqBitplaneIndexCreate; its previous content is
 *               released when the load starts. A call that fails before then (a NULL argument, or
 *               a file that cannot be opened or does not start with a supported row type) leaves
 *               it unchanged; a later failure leaves it empty
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsIvfRabitqBitplaneDeserialize(cuvsResources_t res,
                                                         const char* filename,
                                                         cuvsIvfRabitqBitplaneIndex_t index);

/**
 * @brief Load an index from a file, overriding its serialized memory placement.
 *
 * With `levels`, the refine levels past `device_levels` come from that level file (see
 * cuvsIvfRabitqBitplaneLevelFile) instead of the index file: their arrays in the index file are
 * skipped, the index allocates no memory for them, and the level file is then attached and checked
 * as cuvsIvfRabitqBitplaneUpdateLevels does (its `host_levels` are read from the level file into
 * pinned host memory, at most n_levels - device_levels with the `device_levels` used here). A host
 * that cannot pin the refine levels loads an index this way
 * (cuvsIvfRabitqBitplaneIndexGetPinnedBytes then counts only the `host_levels`).
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] filename the name of the file that stores the index
 * @param[in] device_levels optional (NULL: as serialized): the number of leading code levels to
 *            keep in device memory, the others in pinned host memory or as `levels` places them
 *            (0: every level on device)
 * @param[in] id_map optional (NULL: as serialized): placement of the id map
 * @param[in] levels optional (NULL: none): the level file of the index's refine levels past
 *            `device_levels` (there must be at least one)
 * @param[inout] index an index from cuvsIvfRabitqBitplaneIndexCreate; its previous content is
 *               released when the load starts. A call that fails before then (a NULL argument, an
 *               unknown `id_map` or level file io mode, a level file with a NULL path, or a file
 *               that cannot be opened or does not start with a supported row type) leaves it
 *               unchanged; a later failure leaves it empty
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t
cuvsIvfRabitqBitplaneDeserializeWithPlacement(cuvsResources_t res,
                                              const char* filename,
                                              const uint32_t* device_levels,
                                              const enum cuvsIvfRabitqBitplanePlacement* id_map,
                                              const struct cuvsIvfRabitqBitplaneLevelFile* levels,
                                              cuvsIvfRabitqBitplaneIndex_t index);
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_bitplane_c_memory IVF-RaBitQ bit-plane index memory estimate
 * @{
 */
/** @brief The device workspace of one internal batch of a range search. */
struct cuvsIvfRabitqBitplaneSearchWorkspace {
  /** Queries per internal batch. */
  int64_t batch;
  /** Queries per scan work group of the densest lists (sizes the plan). */
  uint32_t group;
  /** The buffers of undecided pairs between the levels. */
  uint64_t band_bytes;
  /** The probe plan (sized for every query probing every list). */
  uint64_t plan_bytes;
  /** The batch's prepared queries. */
  uint64_t query_bytes;
  /**
   * The exact level's pairs regrouped by row (with `exact_regroup`, an uncapped `any` and batches
   * of at least 64 queries; rows in device memory and no CUDA graph capture assumed), else 0: see
   * the C++ `bitplane_memory_estimate::search_workspace::regroup_bytes`.
   */
  uint64_t regroup_bytes;
  /** The sum of the above. */
  uint64_t total_bytes;
  /**
   * The owning form's outputs, not in `total_bytes`: those of its first search over the queries
   * (12 bytes per slot; uncapped, an explicit `capacity_hint` slots, by default 65536 per query
   * within one call's staging; under a cap `max_k` per query; 25 bytes per query, 33 under a cap
   * with CUVS_RANGE_SELECT_BEST) and those of one later search of the queries searched again (at
   * most one call's staging of slots, and per query those bytes, 8 more and its query, radius and
   * margin), for 4 GiB of free workspace. While queries are searched again the rows of further
   * later searches can be held too, beyond this: size the workspace with headroom. See the C++
   * `bitplane_memory_estimate::search_workspace::owning_bytes`.
   */
  uint64_t owning_bytes;
};

/** @brief The memory of a bit-plane IVF-RaBitQ index (see cuvsIvfRabitqBitplaneEstimateMemory). */
struct cuvsIvfRabitqBitplaneMemory {
  /** The number of code levels. */
  uint32_t n_levels;
  /** Code bits per dimension of every level (the first `n_levels` entries). */
  uint32_t level_bits[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS];
  /** Code bytes of every level. */
  uint64_t level_code_bytes[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS];
  /** Factor bytes of every level. */
  uint64_t level_factor_bytes[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS];
  /**
   * Record padding bytes of every level: for the levels after the first, the rest of their records
   * (the padding of every record and the tails of the 4 KiB blocks); 0 for level 0. With 2-bit
   * levels and 128 padded dimensions it is a third of the codes and factors (`n_rows * 16` bytes
   * per level) with aligned records.
   */
  uint64_t level_padding_bytes[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS];
  /**
   * Bytes per row of every level: `padded_dim * bits / 8` for level 0, the record size for later
   * levels (see `refine_records`).
   */
  uint32_t level_record_bytes[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS];
  /** Where every level (and its factors) is: device memory, pinned host memory or a level file. */
  enum cuvsIvfRabitqBitplaneLevelPlacement level_placement[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS];
  /**
   * Device memory of the index: levels in device memory (codes, factors and record padding),
   * lists, centroids, rotation.
   */
  uint64_t device_bytes;
  /**
   * Pinned host memory of the index: the refine levels in pinned host memory (with their record
   * padding), and the id map there.
   */
  uint64_t host_bytes;
  /**
   * The refine levels read from a level file while searching (their arrays, with record padding):
   * the bytes of the file a search can read. 0 without a level file.
   */
  uint64_t file_bytes;
  /** The rows the exact level reads, wherever they are attached (`n_rows * dim * row_size`). */
  uint64_t row_bytes;
  /** Whether `search` is filled (search parameters were given). */
  bool has_search;
  /**
   * The device workspace of one internal batch of a range search.
   *
   * Not included: the staged pairs, 16 bytes per slot while searching (at most the output
   * capacity and half the free workspace at 20 bytes per pair; with `best`, at most
   * `band_capacity` pairs per query, automatic or given, and half the free workspace at 32 bytes
   * per pair, whatever the capacity) and, with `best`, 12 more per slot while sorting them into
   * rows; the caller-owned form's output arrays are the caller's, and the owning form's outputs
   * are its `owning_bytes`.
   */
  struct cuvsIvfRabitqBitplaneSearchWorkspace search;
};

/**
 * @brief The memory a bit-plane IVF-RaBitQ index of `n_rows` rows of `dim` dimensions takes when
 * built with `params`, and optionally the device workspace of a range search.
 *
 * The search workspace assumes the tensor-core scan (sm_80 or newer) and 4 GiB of free workspace
 * for the default band capacity (a search with less free workspace has smaller default buffers).
 *
 * @param[in] params cuvsIvfRabitqBitplaneIndexParams_t
 * @param[in] n_rows number of rows (at most 2^31 - 1, as for the build)
 * @param[in] dim dimensionality, in [1, 2^32)
 * @param[in] row_size bytes per element of the rows: 2 (float16) or 4 (float32)
 * @param[in] host_levels optional (NULL: all of them, as built): the refine levels after
 *            `device_levels` in pinned host memory, in [0, n_levels - device_levels]; the others
 *            on a level file (see cuvsIvfRabitqBitplaneLevelFile)
 * @param[in] search_params optional cuvsIvfRabitqBitplaneRangeSearchParams_t (NULL: no search
 *            workspace estimate)
 * @param[in] n_queries queries per search call (with `search_params`, at least 1)
 * @param[out] memory the estimate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t
cuvsIvfRabitqBitplaneEstimateMemory(cuvsIvfRabitqBitplaneIndexParams_t params,
                                    int64_t n_rows,
                                    int64_t dim,
                                    size_t row_size,
                                    const uint32_t* host_levels,
                                    cuvsIvfRabitqBitplaneRangeSearchParams_t search_params,
                                    int64_t n_queries,
                                    struct cuvsIvfRabitqBitplaneMemory* memory);
/**
 * @}
 */

#ifdef __cplusplus
}
#endif
