---
slug: api-reference/c-api-neighbors-ivf-rabitq-bitplane
---

# IVF Rabitq Bitplane

_Source header: `cuvs/neighbors/ivf_rabitq_bitplane.h`_

## IVF-RaBitQ bit-plane index build parameters

<a id="cuvsivfrabitqbitplanerotation"></a>
### cuvsIvfRabitqBitplaneRotation

The random rotation applied before quantization.

```c
enum cuvsIvfRabitqBitplaneRotation {
  CUVS_IVF_RABITQ_BITPLANE_ROTATION_HAAR = 0,
  CUVS_IVF_RABITQ_BITPLANE_ROTATION_FHT_KAC = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_IVF_RABITQ_BITPLANE_ROTATION_HAAR` | `0` |
| `CUVS_IVF_RABITQ_BITPLANE_ROTATION_FHT_KAC` | `1` |

<a id="cuvsivfrabitqbitplaneplacement"></a>
### cuvsIvfRabitqBitplanePlacement

Where an array of the index lives.

```c
enum cuvsIvfRabitqBitplanePlacement {
  CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_DEVICE = 0,
  CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_DEVICE` | `0` |
| `CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST` | `1` |

<a id="cuvsivfrabitqbitplanelevelplacement"></a>
### cuvsIvfRabitqBitplaneLevelPlacement

Where a code level is while searching (see cuvsIvfRabitqBitplaneMemory).

```c
enum cuvsIvfRabitqBitplaneLevelPlacement {
  CUVS_IVF_RABITQ_BITPLANE_LEVEL_DEVICE = 0,
  CUVS_IVF_RABITQ_BITPLANE_LEVEL_HOST = 1,
  CUVS_IVF_RABITQ_BITPLANE_LEVEL_FILE = 2
};
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_IVF_RABITQ_BITPLANE_LEVEL_DEVICE` | `0` |
| `CUVS_IVF_RABITQ_BITPLANE_LEVEL_HOST` | `1` |
| `CUVS_IVF_RABITQ_BITPLANE_LEVEL_FILE` | `2` |

<a id="cuvsivfrabitqbitplanefactordtype"></a>
### cuvsIvfRabitqBitplaneFactorDtype

Storage type of the level-0 correction factors.

```c
enum cuvsIvfRabitqBitplaneFactorDtype {
  CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT32 = 0,
  CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT16 = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT32` | `0` |
| `CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT16` | `1` |

<a id="cuvsivfrabitqbitplanerecordlayout"></a>
### cuvsIvfRabitqBitplaneRecordLayout

The padding of the refine-level records (the levels after the first).

Every refine level stores one record per row: the level's codes, then its four fp32 factors at the next multiple of 16 bytes, then zero padding. It trades the memory the records take against how fast a search reads them.

```c
enum cuvsIvfRabitqBitplaneRecordLayout {
  CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED = 0,
  CUVS_IVF_RABITQ_BITPLANE_RECORD_PACKED = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED` | `0` |
| `CUVS_IVF_RABITQ_BITPLANE_RECORD_PACKED` | `1` |

<a id="cuvsivfrabitqbitplaneindexparams"></a>
### cuvsIvfRabitqBitplaneIndexParams

Parameters to build a bit-plane IVF-RaBitQ index.

```c
struct cuvsIvfRabitqBitplaneIndexParams {
  cuvsDistanceType metric;
  uint32_t n_lists;
  uint32_t bits_per_dim;
  uint32_t n_levels;
  uint32_t level_bits;
  enum cuvsIvfRabitqBitplaneFactorDtype level0_factors;
  enum cuvsIvfRabitqBitplaneRecordLayout refine_records;
  uint32_t kmeans_n_iters;
  cuvsKMeansType kmeans_type;
  uint32_t max_train_points_per_cluster;
  enum cuvsIvfRabitqBitplaneRotation rotation;
  bool fast_quantize;
  uint64_t seed;
  uint32_t device_levels;
  enum cuvsIvfRabitqBitplanePlacement id_map;
  int64_t batch_size;
  const char* row_file_path;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `metric` | [`cuvsDistanceType`](/api-reference/c-api-distance-distance#cuvsdistancetype) | Distance type: L2Expanded, InnerProduct or CosineExpanded. |
| `n_lists` | `uint32_t` | The number of inverted lists (clusters). |
| `bits_per_dim` | `uint32_t` | The number of code bits per dimension, in [1, 8]. |
| `n_levels` | `uint32_t` | The number of code levels in `level_bits` (at most CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS); 0 uses 2-bit levels (`bits_per_dim` must then be even). |
| `level_bits` | `uint32_t` | The bits of every code level, most significant first (the first `n_levels` entries); they sum to `bits_per_dim`. Level 0, the scanned level, has 1, 2 or 4 bits; later levels 1 to 4 bits. |
| `level0_factors` | [`enum cuvsIvfRabitqBitplaneFactorDtype`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanefactordtype) | Storage type of the level-0 factors. |
| `refine_records` | [`enum cuvsIvfRabitqBitplaneRecordLayout`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanerecordlayout) | The padding of the refine levels' records (CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED by default; see cuvsIvfRabitqBitplaneRecordLayout for the memory each layout takes and the speed it buys with refine levels in pinned host memory). With every level in device memory, the layout does not change the search speed (within 1%). |
| `kmeans_n_iters` | `uint32_t` | The number of iterations searching for k-means centers. |
| `kmeans_type` | [`cuvsKMeansType`](/api-reference/c-api-cluster-kmeans#cuvskmeanstype) | The k-means flavour of the coarse quantizer: balanced (equal-sized lists) or Lloyd's (centers that follow the clusters: fewer lists per answer on clustered data, more list-size skew). |
| `max_train_points_per_cluster` | `uint32_t` | The number of data vectors per cluster used to train the k-means centers (at least 1). |
| `rotation` | [`enum cuvsIvfRabitqBitplaneRotation`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanerotation) | The random rotation applied before quantization. |
| `fast_quantize` | `bool` | Quantize every vector with one pre-estimated scaling factor (faster build); false searches a rescale factor per vector (slightly tighter codes). |
| `seed` | `uint64_t` | Seed of the random rotation. |
| `device_levels` | `uint32_t` | The number of leading code levels (and their factors) kept in device memory; 0 keeps every level there. Level 0 is always in device memory; the others go to pinned host memory. |
| `id_map` | [`enum cuvsIvfRabitqBitplanePlacement`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneplacement) | Placement of the position -&gt; dataset index map (4 bytes per row). |
| `batch_size` | `int64_t` | The number of rows encoded per batch of the build. |
| `row_file_path` | `const char*` | When neither NULL nor empty, the build also writes the dataset to this file in the index's order (CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX): a cuvs-bench binary file (`.fbin` for float32 rows, `.f16bin` / `.hbin` for float16 rows) with a header of two uint32 (rows, dim), whose row `p` is the dataset row at position `p` (so ids and ground truth computed from it are positions, not dataset ids). Attach it with cuvsIvfRabitqBitplaneUpdateRowsFromFile at offset 8 in CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX. A device dataset is gathered on the device; a host dataset is read in order, as cuvsIvfRabitqBitplaneReorderRows reads its input with a zero `buffer_bytes` (a buffer of a quarter of the available host memory, taken before the index's arrays are allocated, so that refine levels in pinned host memory do not shrink it). The file is written before the index's arrays are allocated, so a build that fails after that leaves the complete file. It is written as `path + ".tmp"`, synced and renamed, so `path` is either complete or untouched. The string is not copied: it must stay valid until the build returns. NULL by default.<br /><br />Do not name the dataset's own file: the write would replace it. A host build refuses a path (or its `.tmp` name) that is the file its dataset is mapped from (the same device and inode); a device build cannot tell where its dataset came from. |

<a id="cuvsivfrabitqbitplaneindexparamscreate"></a>
### cuvsIvfRabitqBitplaneIndexParamsCreate

Allocate bit-plane IVF-RaBitQ index params, and populate with default values

```c
cuvsError_t
cuvsIvfRabitqBitplaneIndexParamsCreate(cuvsIvfRabitqBitplaneIndexParams_t* params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | out | [`cuvsIvfRabitqBitplaneIndexParams_t*`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindexparams) | cuvsIvfRabitqBitplaneIndexParams_t to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexparamsdestroy"></a>
### cuvsIvfRabitqBitplaneIndexParamsDestroy

De-allocate bit-plane IVF-RaBitQ index params

```c
cuvsError_t
cuvsIvfRabitqBitplaneIndexParamsDestroy(cuvsIvfRabitqBitplaneIndexParams_t params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsIvfRabitqBitplaneIndexParams_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindexparams) |  |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## IVF-RaBitQ bit-plane range search parameters

<a id="cuvsivfrabitqbitplanescankernel"></a>
### cuvsIvfRabitqBitplaneScanKernel

The kernel of the level-0 scan of a range search (every choice gives the same answer).

```c
enum cuvsIvfRabitqBitplaneScanKernel {
  CUVS_IVF_RABITQ_BITPLANE_SCAN_AUTO = 0,
  CUVS_IVF_RABITQ_BITPLANE_SCAN_DP4A = 1,
  CUVS_IVF_RABITQ_BITPLANE_SCAN_MMA = 2
};
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_IVF_RABITQ_BITPLANE_SCAN_AUTO` | `0` |
| `CUVS_IVF_RABITQ_BITPLANE_SCAN_DP4A` | `1` |
| `CUVS_IVF_RABITQ_BITPLANE_SCAN_MMA` | `2` |

<a id="cuvsivfrabitqbitplanerangesearchparams"></a>
### cuvsIvfRabitqBitplaneRangeSearchParams

Parameters of a bit-plane IVF-RaBitQ range search.

Every (query, row) pair of a probed list is decided in code levels, then, for the pairs no code level decides, by an exact comparison with the attached row. With a Haar rotation, a code level decides a given pair on the wrong side of the radius with probability at most `failure_probability / n_levels` per decision side (over the rotation drawn at build time).

```c
struct cuvsIvfRabitqBitplaneRangeSearchParams {
  double failure_probability;
  bool exact;
  int64_t band_capacity;
  int64_t max_batch;
  int64_t capacity_hint;
  enum cuvsIvfRabitqBitplaneScanKernel kernel;
  uint32_t scan_group_size;
  int64_t max_k;
  cuvsRangeSelect select;
  bool exact_totals;
  bool exact_regroup;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `failure_probability` | `double` | Failure probability per pair and per decision side, split over the code levels. |
| `exact` | `bool` | Compare every pair accepted by a code level with its row: every returned pair is then within the radius, and the distances are computed from the rows. |
| `band_capacity` | `int64_t` | Capacity per query of the buffers of undecided pairs between the levels (0: automatic). |
| `max_batch` | `int64_t` | The most queries planned and scanned at once (0: automatic); the answer does not change. |
| `capacity_hint` | `int64_t` | Owning form only: pairs reserved for the first pass (0: a default from the queries). |
| `kernel` | [`enum cuvsIvfRabitqBitplaneScanKernel`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanescankernel) | The kernel of the level-0 scan (see cuvsIvfRabitqBitplaneScanKernel); an explicit kernel or group applies to every list. |
| `scan_group_size` | `uint32_t` | Queries per work group of the level-0 scan: 1, 2, 4 or 8 for dp4a; 16, 32 or 64 for MMA. 0: chosen per list with the automatic kernel (see above), from the batch size with an explicit kernel. |
| `max_k` | `int64_t` | At most `max_k` pairs per query (0: no cap): a query with more pairs gets a row of any `max_k` of them and the status CUVS_RANGE_TRUNCATED (see "Result cap" in `cuvs/neighbors/range_search.h`). |
| `select` | [`cuvsRangeSelect`](/api-reference/c-api-neighbors-range-search#cuvsrangeselect) | Which pairs a capped row holds: CUVS_RANGE_SELECT_ANY (the default), or CUVS_RANGE_SELECT_BEST, the `max_k` best, sorted from the best (every row is then sorted that way, also without a cap). The best are ranked by exact distances: with CUVS_RANGE_SELECT_BEST the returned pairs are compared with their rows, as with `exact`. Under a cap, before the exact level, a query keeps only the pairs that can rank among its `max_k` best by their code-level bounds (trusted as the code levels' decisions are, see `failure_probability`); the others take no row read. `exact` does not cover this pruning: a pruned pair is never compared with its row. A failed bound can change which pairs rank among the best, so the probability of a wrong best row grows with the pairs a query holds before the exact level, not with `max_k`. A query whose pruning dropped one of its best pairs outright is reported CUVS_RANGE_INCOMPLETE (its row is not written), and the owning form searches it again without pruning. Every row is ranked by exact distances only without a cap, or with an index of one code level. |
| `exact_totals` | `bool` | With `max_k > 0` and CUVS_RANGE_SELECT_ANY: decide every candidate of a query, so that its total is exact. When false, a query that holds `max_k` decided pairs after a code level stops there (no further code-level reads, exact-level comparisons or file rows for it): its row is still `max_k` pairs within the radius, and its total is a lower bound of at least `max_k` (a caller-owned row of such a query that does not fit the capacity, for example every row of a count-only call, is CUVS_RANGE_OVERFLOW with the same lower-bound total; its length, `max_k`, is exact).<br /><br />With CUVS_RANGE_SELECT_BEST under a cap: true prunes only accepted pairs before the exact level (the totals stay exact); false also prunes undecided pairs that cannot rank among the best, and a query that loses one has a lower-bound total (at least `max_k`) and is truncated. |
| `exact_regroup` | `bool` | Regroup the exact level's pairs by row, so that the pairs of one row are decided close together. Default false: the plain exact level, with no regroup launch and no regroup workspace (the estimate's `regroup_bytes` is 0). It applies with rows in device memory, CUVS_RANGE_SELECT_ANY, no cap and batches of at least 64 queries. Enable it when one search at a time runs on the device: it pays at large radii (1.045-1.18x faster at about 10,000 neighbors per query with batches of 128 and 1,024 queries; not measured with batches of 64); when several searches share the device, it may cost about 1-2% at small radii (within the noise of that measurement), possibly because it is one cooperative kernel launch. The answer is the same either way. See the C++ `range_search_params::exact_regroup`. |

<a id="cuvsivfrabitqbitplanerangesearchparamscreate"></a>
### cuvsIvfRabitqBitplaneRangeSearchParamsCreate

Allocate bit-plane IVF-RaBitQ range search params, and populate with default values

```c
cuvsError_t
cuvsIvfRabitqBitplaneRangeSearchParamsCreate(cuvsIvfRabitqBitplaneRangeSearchParams_t* params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | out | [`cuvsIvfRabitqBitplaneRangeSearchParams_t*`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanerangesearchparams) | cuvsIvfRabitqBitplaneRangeSearchParams_t to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplanerangesearchparamsdestroy"></a>
### cuvsIvfRabitqBitplaneRangeSearchParamsDestroy

De-allocate bit-plane IVF-RaBitQ range search params

```c
cuvsError_t
cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(cuvsIvfRabitqBitplaneRangeSearchParams_t params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsIvfRabitqBitplaneRangeSearchParams_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanerangesearchparams) |  |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## IVF-RaBitQ bit-plane index

<a id="cuvsivfrabitqbitplaneindex-t"></a>
### cuvsIvfRabitqBitplaneIndex_t

Opaque handle of a bit-plane IVF-RaBitQ index (empty until built or deserialized).

```c
typedef struct cuvsIvfRabitqBitplaneIndex* cuvsIvfRabitqBitplaneIndex_t;
```

<a id="cuvsivfrabitqbitplaneindexcreate"></a>
### cuvsIvfRabitqBitplaneIndexCreate

Allocate an empty bit-plane IVF-RaBitQ index

```c
cuvsError_t cuvsIvfRabitqBitplaneIndexCreate(cuvsIvfRabitqBitplaneIndex_t* index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | out | [`cuvsIvfRabitqBitplaneIndex_t*`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | cuvsIvfRabitqBitplaneIndex_t to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexdestroy"></a>
### cuvsIvfRabitqBitplaneIndexDestroy

De-allocate a bit-plane IVF-RaBitQ index and its memory

```c
cuvsError_t cuvsIvfRabitqBitplaneIndexDestroy(cuvsIvfRabitqBitplaneIndex_t index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | cuvsIvfRabitqBitplaneIndex_t to de-allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexgetdtype"></a>
### cuvsIvfRabitqBitplaneIndexGetDtype

The data type of the index's rows (float32 or float16); `code == 0, bits == 0` for an empty index.

```c
cuvsError_t cuvsIvfRabitqBitplaneIndexGetDtype(cuvsIvfRabitqBitplaneIndex_t index,
DLDataType* dtype);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `dtype` | out | `DLDataType*` | the row data type |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexgetmetric"></a>
### cuvsIvfRabitqBitplaneIndexGetMetric

The distance metric of a built index

```c
cuvsError_t cuvsIvfRabitqBitplaneIndexGetMetric(cuvsIvfRabitqBitplaneIndex_t index,
cuvsDistanceType* metric);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `metric` | out | [`cuvsDistanceType*`](/api-reference/c-api-distance-distance#cuvsdistancetype) | the metric |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexgetsize"></a>
### cuvsIvfRabitqBitplaneIndexGetSize

The number of indexed rows

```c
cuvsError_t cuvsIvfRabitqBitplaneIndexGetSize(cuvsIvfRabitqBitplaneIndex_t index,
int64_t* size);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `size` | out | `int64_t*` | the number of rows |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexgetdim"></a>
### cuvsIvfRabitqBitplaneIndexGetDim

The dimensionality of the indexed rows

```c
cuvsError_t cuvsIvfRabitqBitplaneIndexGetDim(cuvsIvfRabitqBitplaneIndex_t index,
int64_t* dim);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `dim` | out | `int64_t*` | the dimensionality |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexgetnlists"></a>
### cuvsIvfRabitqBitplaneIndexGetNLists

The number of IVF lists

```c
cuvsError_t cuvsIvfRabitqBitplaneIndexGetNLists(cuvsIvfRabitqBitplaneIndex_t index,
int64_t* n_lists);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `n_lists` | out | `int64_t*` | the number of lists |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexgetlevelbits"></a>
### cuvsIvfRabitqBitplaneIndexGetLevelBits

The code level schedule of a built index

```c
cuvsError_t cuvsIvfRabitqBitplaneIndexGetLevelBits(cuvsIvfRabitqBitplaneIndex_t index,
uint32_t* n_levels,
uint32_t* level_bits);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `n_levels` | out | `uint32_t*` | the number of code levels |
| `level_bits` | out | `uint32_t*` | optional (NULL: not written) host array of CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS elements: the bits of every level |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexgetplacement"></a>
### cuvsIvfRabitqBitplaneIndexGetPlacement

The memory placement of a built index; any output may be NULL

```c
cuvsError_t
cuvsIvfRabitqBitplaneIndexGetPlacement(cuvsIvfRabitqBitplaneIndex_t index,
uint32_t* device_levels,
uint32_t* host_levels,
enum cuvsIvfRabitqBitplanePlacement* id_map);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `device_levels` | out | `uint32_t*` | the number of leading levels in device memory |
| `host_levels` | out | `uint32_t*` | the number of refine levels after them in pinned host memory (all of them as built or loaded without a level file; the others are read from the attached level file; 0 before an index loaded without them is attached) |
| `id_map` | out | [`enum cuvsIvfRabitqBitplanePlacement*`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneplacement) | placement of the position -&gt; dataset index map |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexgetrefinerecordlayout"></a>
### cuvsIvfRabitqBitplaneIndexGetRefineRecordLayout

The padding of the refine levels' records of a built index

```c
cuvsError_t cuvsIvfRabitqBitplaneIndexGetRefineRecordLayout(
cuvsIvfRabitqBitplaneIndex_t index, enum cuvsIvfRabitqBitplaneRecordLayout* refine_records);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `refine_records` | out | [`enum cuvsIvfRabitqBitplaneRecordLayout*`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanerecordlayout) | the record layout |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexhasrows"></a>
### cuvsIvfRabitqBitplaneIndexHasRows

Whether rows are attached to the index (in memory or as a file), as a search needs

```c
cuvsError_t cuvsIvfRabitqBitplaneIndexHasRows(cuvsIvfRabitqBitplaneIndex_t index,
bool* has_rows);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `has_rows` | out | `bool*` | the answer |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## IVF-RaBitQ bit-plane index build

<a id="cuvsivfrabitqbitplanebuild"></a>
### cuvsIvfRabitqBitplaneBuild

Build a bit-plane IVF-RaBitQ index.

```c
cuvsError_t cuvsIvfRabitqBitplaneBuild(cuvsResources_t res,
cuvsIvfRabitqBitplaneIndexParams_t params,
DLManagedTensor* dataset,
cuvsIvfRabitqBitplaneIndex_t index);
```

The dataset is float32 or float16, row-major [n_rows, dim]:

- in device memory (`kDLCUDA`, `kDLCUDAManaged`): the dataset is also attached as the index's rows, so it must outlive the index's searches (or be replaced with cuvsIvfRabitqBitplaneUpdateRows);
- in host memory (`kDLCPU`, `kDLCUDAHost`, e.g. a memory-mapped file): it is streamed in batches through pinned buffers and no rows are attached; attach them before searching.

Row `i` of the dataset has index `i`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `params` | in | [`cuvsIvfRabitqBitplaneIndexParams_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindexparams) | cuvsIvfRabitqBitplaneIndexParams_t |
| `dataset` | in | `DLManagedTensor*` | float32 or float16 tensor [n_rows, dim], on the device or the host |
| `index` | inout | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | an index from cuvsIvfRabitqBitplaneIndexCreate; its previous content is released when the build starts. A call that fails before then (a NULL argument, or `params` with an unknown enum value or more than CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS levels) leaves it unchanged; a later failure leaves it empty |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneroworder"></a>
### cuvsIvfRabitqBitplaneRowOrder

The order of the rows attached to an index for its exact level.

Both orders give the same answers. The positions go list by list, so in the index's order the rows of a list are contiguous, and the rows a batch takes from a list share pages and coalesce into fewer reads: with rows much smaller than a page on file, this cuts the exact level's reads (on Deep-100M with 192-byte rows, \{2,2,2\} levels and batches of 128, about 2x fewer). The build writes an index-ordered file (`row_file_path` of cuvsIvfRabitqBitplaneIndexParams), and cuvsIvfRabitqBitplaneReorderRows writes one from a dataset-order file; cuvsIvfRabitqBitplaneRowPositions finds the rows of dataset ids in it.

```c
enum cuvsIvfRabitqBitplaneRowOrder {
  CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_DATASET = 0,
  CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_DATASET` | `0` |
| `CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX` | `1` |

<a id="cuvsivfrabitqbitplaneupdaterows"></a>
### cuvsIvfRabitqBitplaneUpdateRows

Attach the rows the exact level of a search reads (non-owning).

```c
cuvsError_t cuvsIvfRabitqBitplaneUpdateRows(cuvsResources_t res,
cuvsIvfRabitqBitplaneIndex_t index,
DLManagedTensor* rows,
enum cuvsIvfRabitqBitplaneRowOrder order);
```

The rows are the dataset the index was built from, in the order `order`, with the index's dtype: on the device, or in host memory the device can access (pinned or managed). They must outlive every search; they replace any rows attached before. They are checked as a row file's are (see cuvsIvfRabitqBitplaneUpdateRowsFromFile): the rows the build sampled must match their hashes at their records in `order`, so rows in the other order fail at an order witness. This copies the sampled rows to the host (at most 18 single-row copies, on the stream of `res`, which is synchronized); a search does no checks.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `index` | inout | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `rows` | in | `DLManagedTensor*` | tensor [n_rows, dim] of the index's dtype |
| `order` | in | [`enum cuvsIvfRabitqBitplaneRowOrder`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneroworder) | the order of `rows` (see cuvsIvfRabitqBitplaneRowOrder) |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneiomode"></a>
### cuvsIvfRabitqBitplaneIoMode

How a search reads data that is not in device memory: the exact level's rows attached from a file (see cuvsIvfRabitqBitplaneUpdateRowsFromFile) and the refine levels read from a level file (see cuvsIvfRabitqBitplaneUpdateLevels: BUFFERED or DIRECT; its `host_levels` are read into pinned host memory as PINNED reads a row file).

The modes trade RAM for latency and its predictability. PINNED holds the whole data in pinned RAM, and a search takes as long cold as warm. BUFFERED holds what the page cache keeps (reclaimable, shared with every other process): rows that repeated or overlapping queries need again come from RAM, so a warm cache is much faster than a cold one, and every row read costs one more copy, from the page cache to the staging buffer. DIRECT holds nothing: every row comes from the drive, cold or warm. A measurement of BUFFERED is cold or warm and should say which (drop the page cache before a cold run); DIRECT is the drive's worst case. Every mode gives the same answers.

```c
enum cuvsIvfRabitqBitplaneIoMode {
  CUVS_IVF_RABITQ_BITPLANE_IO_PINNED = 0,
  CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED = 1,
  CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT = 2
};
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_IVF_RABITQ_BITPLANE_IO_PINNED` | `0` |
| `CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED` | `1` |
| `CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT` | `2` |

<a id="cuvsivfrabitqbitplaneupdaterowsfromfile"></a>
### cuvsIvfRabitqBitplaneUpdateRowsFromFile

Read the rows the exact level of a search needs from a file.

```c
cuvsError_t
cuvsIvfRabitqBitplaneUpdateRowsFromFile(cuvsResources_t res,
cuvsIvfRabitqBitplaneIndex_t index,
const char* path,
uint64_t offset,
enum cuvsIvfRabitqBitplaneIoMode io_mode,
enum cuvsIvfRabitqBitplaneRowOrder order,
uint32_t io_threads);
```

The file holds the dataset rows the index was built from, raw, row-major, in build order or in the index's order (`order`): `size * dim` contiguous elements of the index's dtype from byte `offset` on. The file may hold other data before and after them, so an index built from a range of rows of a larger file reads them in place (for rows `[r0, r0 + n)` of a `.fbin` / `.f16bin` file with a 2 x uint32 header, `offset` is `8 + r0 * dim * element size`). The file is opened when attached (read-only) and checked: it must hold at least `offset + size * dim * element size` bytes, and the rows the build sampled must match their hashes at their records (16 rows and two order witnesses, at their ids in dataset order, at their positions in the index's order). This catches most wrong offsets, element types and row permutations, and every file attached in the wrong order (it fails at a witness). The path is never written into a serialized index. With CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED (the recommended default) or CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT the index keeps its descriptors while the file is attached (with CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED one per reader thread, see cuvsIvfRabitqBitplaneIoMode), and a search gathers the rows of its exact-level pairs from the file through pinned staging buffers and synchronizes its stream to do so; with CUVS_IVF_RABITQ_BITPLANE_IO_PINNED the rows are read into pinned host memory the index owns (`size * dim * element size` bytes, plus less than 12 KiB) and the file is closed.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `index` | inout | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `path` | in | `const char*` | the file |
| `offset` | in | `uint64_t` | byte offset of the first row (a multiple of the element size) |
| `io_mode` | in | [`enum cuvsIvfRabitqBitplaneIoMode`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneiomode) | how the rows are read (see cuvsIvfRabitqBitplaneIoMode): CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED is the default of the C++ API |
| `order` | in | [`enum cuvsIvfRabitqBitplaneRowOrder`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneroworder) | the order of the rows in the file (see cuvsIvfRabitqBitplaneRowOrder) |
| `io_threads` | in | `uint32_t` | the most threads (each with one read in flight) that read the rows of one search call (with CUVS_IVF_RABITQ_BITPLANE_IO_PINNED: the rows of the attach): the searching thread and io_threads - 1 threads of the file's reader, kept with the file and shared by concurrent searches; 0 picks four times the hardware threads, between 16 and 64 |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexgetrowsorder"></a>
### cuvsIvfRabitqBitplaneIndexGetRowsOrder

The order of the rows attached to an index (see cuvsIvfRabitqBitplaneRowOrder)

```c
cuvsError_t cuvsIvfRabitqBitplaneIndexGetRowsOrder(
cuvsIvfRabitqBitplaneIndex_t index, enum cuvsIvfRabitqBitplaneRowOrder* order);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `order` | out | [`enum cuvsIvfRabitqBitplaneRowOrder*`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneroworder) | the order of the attached rows (CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_DATASET when none are attached) |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplanereorderrows"></a>
### cuvsIvfRabitqBitplaneReorderRows

Write the rows of a dataset-order row file in the index's order.

```c
cuvsError_t cuvsIvfRabitqBitplaneReorderRows(cuvsResources_t res,
cuvsIvfRabitqBitplaneIndex_t index,
const char* path,
uint64_t offset,
enum cuvsIvfRabitqBitplaneIoMode io_mode,
uint32_t io_threads,
const char* out_path,
uint64_t buffer_bytes);
```

The rows of the input file (as in cuvsIvfRabitqBitplaneUpdateRowsFromFile, in CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_DATASET; checked against the build's fingerprint) go to `out_path` as a cuvs-bench binary file: a header of two uint32 (rows, dim), then the rows of positions 0, 1, ... (what `row_file_path` of cuvsIvfRabitqBitplaneIndexParams writes at build). Attach it with cuvsIvfRabitqBitplaneUpdateRowsFromFile at offset 8 in CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX. `out_path` is written as `out_path + ".tmp"`, synced and renamed, so it is either complete or untouched. An `out_path` that would replace or truncate the input (`out_path` or `out_path + ".tmp"` is the input file: the same device and inode, also through a link) is refused before anything is written.

Memory and reads: the output is assembled in a host buffer of `floor(buffer_bytes / row bytes)` rows (at least one, at most all of them), one range of positions at a time, and the input is read in order once per range, 64 MiB at a time (with O_DIRECT unless `io_mode` is CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED). On top of the buffer: the 64 MiB input block and a host copy of the id map's inverse (8 bytes per row). The default buffer is a quarter of the host memory available at the call (`MemAvailable`), at least 256 MiB and at most a quarter of the host's memory; pass `buffer_bytes` to bound it further (each halving doubles the passes over the input). An index with refine levels in pinned host memory leaves that much less for the buffer.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index built from the rows |
| `path` | in | `const char*` | the dataset-order row file |
| `offset` | in | `uint64_t` | byte offset of its first row (a multiple of the element size) |
| `io_mode` | in | [`enum cuvsIvfRabitqBitplaneIoMode`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneiomode) | how the input is read (see cuvsIvfRabitqBitplaneIoMode) |
| `io_threads` | in | `uint32_t` | the most threads that read the input (0: as in cuvsIvfRabitqBitplaneUpdateRowsFromFile) |
| `out_path` | in | `const char*` | the file to write |
| `buffer_bytes` | in | `uint64_t` | bytes of the output buffer; 0: a quarter of the available host memory (at least 256 MiB, at most a quarter of the host's memory) |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplanerowpositions"></a>
### cuvsIvfRabitqBitplaneRowPositions

The index positions of dataset ids: where their rows are in an index-ordered row file.

```c
cuvsError_t cuvsIvfRabitqBitplaneRowPositions(cuvsResources_t res,
cuvsIvfRabitqBitplaneIndex_t index,
DLManagedTensor* ids,
DLManagedTensor* positions);
```

`positions[i]` is the position `p` whose dataset row is `ids[i]`, or -1 if `ids[i]` is not in the index. One pass over the id map (after a sort of `ids`), on the stream of `res`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `ids` | in | `DLManagedTensor*` | int64 device tensor [n] of dataset ids |
| `positions` | out | `DLManagedTensor*` | int64 device tensor [n] |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplanelevelfile"></a>
### cuvsIvfRabitqBitplaneLevelFile

A file holding the refine levels of a bit-plane index (see cuvsIvfRabitqBitplaneWriteLevelFile and cuvsIvfRabitqBitplaneUpdateLevels).

The file holds every refine level (levels 1, 2, ...) of one index, byte for byte the records the index keeps in memory (see `refine_records` of cuvsIvfRabitqBitplaneIndexParams): a 4 KiB header, then each level's array in level order (whole 4 KiB blocks of records, in position order). No record straddles a block, so a refine level reads one 4 KiB page for each record it needs.

The levels are placed in level order: levels [0, device_levels) in device memory, the next `host_levels` in pinned host memory (read from the file when it is attached), and the rest read from the file while searching. A level file is a capacity option, not a speed option: use it when the refine levels do not fit in host RAM. Refine-level reads are not pruned, so a search reads far more from the drive. On Deep-100M \{2,2,2\} (batches of 128 queries, rows read with CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT in the index's order) a level file read with CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT ran at 0.26-0.28x the speed of pinned levels uncapped and 0.06x for best-k 100, limited by the drive's reads per second and bandwidth; read with CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED from a warm page cache it ran at 0.67-0.86x. It frees the pinned host memory of the levels it serves (12.8 GB there). `host_levels` makes it a middle tier: the leading refine levels stay in pinned host memory and only the later ones, which see fewer pairs, are read from the drive.

Building and loading: the build keeps every level in memory, the levels past `device_levels` in pinned host memory (cuvsIvfRabitqBitplaneEstimateMemory estimates them: at a billion rows of 96 dimensions with levels \{2,2,2\}, the two refine levels take 2 x 64 GB with aligned records, 2 x 48 GB packed), so the build host must be able to pin them. Write the level file there (cuvsIvfRabitqBitplaneWriteLevelFile) and the index (cuvsIvfRabitqBitplaneSerialize); a search host that cannot pin the levels loads the index with cuvsIvfRabitqBitplaneDeserializeWithPlacement and the level file, which allocates only its `host_levels`.

```c
struct cuvsIvfRabitqBitplaneLevelFile {
  const char* path;
  enum cuvsIvfRabitqBitplaneIoMode io_mode;
  uint32_t io_threads;
  uint32_t host_levels;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `path` | `const char*` | The file; opened when attached, and never written into a serialized index. |
| `io_mode` | [`enum cuvsIvfRabitqBitplaneIoMode`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneiomode) | How the levels on the file are read while searching (see cuvsIvfRabitqBitplaneIoMode): CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED (the default of the C++ `level_file`; with it every reader thread reads through a descriptor of its own on the file) or CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT. The levels kept in pinned host memory are given by `host_levels`. |
| `io_threads` | `uint32_t` | The most threads that read the records of one refine level of a search, each with one read in flight: the searching thread and io_threads - 1 threads of the file's reader, kept with the file and shared by concurrent searches (and the threads that read the `host_levels` when the file is attached); 0 picks four times the hardware threads, between 16 and 64. |
| `host_levels` | `uint32_t` | The number of refine levels after `device_levels` kept in pinned host memory, in [0, n_levels - device_levels]: they are read from the file into it when it is attached (once, in one pass with O_DIRECT where the file system supports it, so that they do not fill the page cache), and the levels after them are read from the file while searching, by `io_mode`. 0 reads every refine level from the file while searching; n_levels - device_levels keeps every refine level in pinned host memory, and the file is closed once they are read. |

<a id="cuvsivfrabitqbitplaneupdatelevels"></a>
### cuvsIvfRabitqBitplaneUpdateLevels

Attach the refine levels beyond `device_levels` from a level file: its `host_levels` into pinned host memory, the levels after them read from the file.

```c
cuvsError_t
cuvsIvfRabitqBitplaneUpdateLevels(cuvsResources_t res,
cuvsIvfRabitqBitplaneIndex_t index,
const struct cuvsIvfRabitqBitplaneLevelFile* file);
```

The file is opened read-only and checked before the index changes: its header must describe this index (its shape, level schedule and record layout, and the level-0 codes of sampled positions, which tell the build apart), and sampled records of every level past `device_levels` must match the header's hashes. `io_mode` must be CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED or CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT, and `host_levels` at most n_levels - device_levels.

The index then drops the levels it held past `device_levels` (its pinned levels and an attached level file), allocates pinned host memory for exactly the `host_levels` levels and reads them into it, in one pass with O_DIRECT where the file system supports it (where it does not, the read goes through the page cache, which counts against a memory cgroup's limit while it runs). If the allocation or the read fails the levels are dropped, and a search fails until a later attach. The peak of pinned memory is the larger of the old and the new levels, not their sum. The levels after the `host_levels` stay on the file, and the index keeps its descriptors (with CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED one per reader thread, see cuvsIvfRabitqBitplaneIoMode): before each refine level that reads a level from the file, a search gathers the records of the level's undecided pairs (their distinct positions, as 4 KiB pages, sorted and coalesced) through pinned staging into device memory, and synchronizes its stream to do so. Every placement gives the same answers. Levels in device memory stay there.

Must not run while a search of the index runs: synchronize the streams of its searches first (the pinned levels are freed at once).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `index` | inout | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `file` | in | [`const struct cuvsIvfRabitqBitplaneLevelFile*`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanelevelfile) | the level file |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplanewritelevelfile"></a>
### cuvsIvfRabitqBitplaneWriteLevelFile

Write the refine levels of an index to a level file (see cuvsIvfRabitqBitplaneLevelFile).

```c
cuvsError_t cuvsIvfRabitqBitplaneWriteLevelFile(cuvsResources_t res,
cuvsIvfRabitqBitplaneIndex_t index,
const char* path);
```

Every refine level is written, so the file serves any `device_levels`. The levels must be in memory (device or pinned host memory, not on a level file). `path` is written as `path + ".tmp"`, synced and renamed, so it is either complete or untouched. Attach it with cuvsIvfRabitqBitplaneUpdateLevels.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `path` | in | `const char*` | the file to write |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneindexgetpinnedbytes"></a>
### cuvsIvfRabitqBitplaneIndexGetPinnedBytes

The pinned host memory an index holds

```c
cuvsError_t cuvsIvfRabitqBitplaneIndexGetPinnedBytes(cuvsIvfRabitqBitplaneIndex_t index,
uint64_t* pinned_bytes);
```

The `host_levels` refine levels after `device_levels` (and 4 KiB for their alignment), a host id map, the rows of a row file attached with CUVS_IVF_RABITQ_BITPLANE_IO_PINNED. The staging pools of row and level files are not included.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `pinned_bytes` | out | `uint64_t*` | bytes of pinned host memory |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## IVF-RaBitQ bit-plane range search

<a id="cuvsivfrabitqbitplanerangesearch"></a>
### cuvsIvfRabitqBitplaneRangeSearch

Range search of a bit-plane IVF-RaBitQ index into caller-owned buffers.

```c
cuvsError_t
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
```

The output protocol is the one of cuvsIvfFlatRangeSearch: the CSR rows are appended at `*n_neighbors` (the first free slot on entry, the next one on exit), a query whose row does not fit is reported as CUVS_RANGE_OVERFLOW with an exact length, and a capacity equal to the first free slot only counts. A query whose undecided pairs overflow the index's internal buffers is reported as CUVS_RANGE_INCOMPLETE (not written; its length is a lower bound, which may vary between runs); the owning form searches such queries again. No host synchronization, unless a search reads rows or refine levels from a file (CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED or CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `params` | in | [`cuvsIvfRabitqBitplaneRangeSearchParams_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanerangesearchparams) | cuvsIvfRabitqBitplaneRangeSearchParams_t |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index, with rows attached |
| `queries` | in | `DLManagedTensor*` | float32 device tensor [n_queries, dim] |
| `radii` | in | `DLManagedTensor*` | float32 device tensor [n_queries] or [1], or float32 host tensor [1] |
| `probe_margins` | in | `DLManagedTensor*` | optional float32 device tensor [n_queries] or [1] (NULL: the certified probe rule), see cuvsComputeProbeMargins |
| `row_offsets` | out | `DLManagedTensor*` | int64 device tensor [n_queries + 1] |
| `indices` | out | `DLManagedTensor*` | int64 device tensor [capacity] |
| `distances` | out | `DLManagedTensor*` | optional float32 device tensor [capacity] (NULL: no distances) |
| `n_neighbors` | inout | `DLManagedTensor*` | int64 device tensor [1]: first free slot on entry and on exit |
| `status` | out | `DLManagedTensor*` | optional uint8 device tensor [n_queries] of cuvsRangeStatus (NULL: none) |
| `total_neighbors` | out | `DLManagedTensor*` | optional int64 device tensor [n_queries]: every query's number of pairs, also beyond `params->max_k` (a lower bound, which may vary between runs, for incomplete queries, and, without `params->exact_totals`, for truncated ones and for the overflow rows of such queries; NULL: none) |
| `filter` | in | [`cuvsFilter`](/api-reference/c-api-core-filter#cuvsfilter) | cuvsFilter (NO_FILTER or BITSET over the dataset indices) |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplanerangesearchalloc"></a>
### cuvsIvfRabitqBitplaneRangeSearchAlloc

Range search of a bit-plane IVF-RaBitQ index into a library-allocated result.

```c
cuvsError_t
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
```

Searches once with `params->capacity_hint` slots, then again only the queries whose rows did not fit (with exactly the space they need) and the incomplete queries (with the buffer capacity they reported needing, as often as that capacity grows; a query whose buffers do not fit in the workspace, or need more than 2^30 pairs, is an error), and merges the rows in query order. With `params->max_k > 0` the calls hold `max_k` slots per query (the hint is not used) and only incomplete queries are searched again. Synchronizes with the host.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `params` | in | [`cuvsIvfRabitqBitplaneRangeSearchParams_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanerangesearchparams) | cuvsIvfRabitqBitplaneRangeSearchParams_t |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index, with rows attached |
| `queries` | in | `DLManagedTensor*` | float32 device tensor [n_queries, dim] |
| `radii` | in | `DLManagedTensor*` | float32 device tensor [n_queries] or [1], or float32 host tensor [1] |
| `probe_margins` | in | `DLManagedTensor*` | optional float32 device tensor [n_queries] or [1] (NULL: the certified probe rule) |
| `result` | inout | [`cuvsRangeResult_t`](/api-reference/c-api-neighbors-range-search#cuvsrangeresult-t) | a result from cuvsRangeResultCreate; its previous content is released |
| `status` | out | `DLManagedTensor*` | optional uint8 device tensor [n_queries] of cuvsRangeStatus: every query's final status, CUVS_RANGE_COMPLETE or, under `params->max_k`, CUVS_RANGE_TRUNCATED (NULL: none). Without `params->exact_totals` a truncated query's total may be exactly `max_k`: the status tells it from a complete row of `max_k` pairs |
| `total_neighbors` | out | `DLManagedTensor*` | optional int64 device tensor [n_queries]: every query's number of pairs, also beyond `params->max_k` (a lower bound for truncated queries without `params->exact_totals`; NULL: none) |
| `filter` | in | [`cuvsFilter`](/api-reference/c-api-core-filter#cuvsfilter) | cuvsFilter (NO_FILTER or BITSET over the dataset indices) |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplanecalibraterange"></a>
### cuvsIvfRabitqBitplaneCalibrateRange

Calibrate the probe margins of a bit-plane IVF-RaBitQ index for range search.

```c
cuvsError_t cuvsIvfRabitqBitplaneCalibrateRange(cuvsResources_t res,
cuvsRangeCalibrationParams_t params,
cuvsIvfRabitqBitplaneIndex_t index,
DLManagedTensor* queries,
DLManagedTensor* gt_offsets,
DLManagedTensor* gt_indices,
DLManagedTensor* gt_distances,
cuvsRangeCalibration_t calibration);
```

The ground truth holds every tuning query's true neighbors within the least selective calibration radius (or beyond), as CSR rows with distances (for example the owning result of an exact range search). Synchronizes with the host.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `params` | in | [`cuvsRangeCalibrationParams_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibrationparams) | cuvsRangeCalibrationParams_t (radii, coverage, alpha) |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `queries` | in | `DLManagedTensor*` | float32 device tensor [n_queries, dim] of tuning queries |
| `gt_offsets` | in | `DLManagedTensor*` | int64 device tensor [n_queries + 1] |
| `gt_indices` | in | `DLManagedTensor*` | int64 device tensor [nnz] (dataset indices) |
| `gt_distances` | in | `DLManagedTensor*` | float32 device tensor [nnz] |
| `calibration` | inout | [`cuvsRangeCalibration_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibration-t) | a calibration from cuvsRangeCalibrationCreate, filled on success |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplaneiscalibrationof"></a>
### cuvsIvfRabitqBitplaneIsCalibrationOf

Whether a calibration was computed for this index (same metric, number of lists, dimension and centroids), or is a uniform calibration of its metric.

```c
cuvsError_t cuvsIvfRabitqBitplaneIsCalibrationOf(cuvsResources_t res,
cuvsRangeCalibration_t calibration,
cuvsIvfRabitqBitplaneIndex_t index,
bool* is_calibration);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `calibration` | in | [`cuvsRangeCalibration_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibration-t) | the calibration |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |
| `is_calibration` | out | `bool*` | the answer |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## IVF-RaBitQ bit-plane index serialize

<a id="cuvsivfrabitqbitplaneserialize"></a>
### cuvsIvfRabitqBitplaneSerialize

Save the index to a file. The attached rows (or row file) are not written.

```c
cuvsError_t cuvsIvfRabitqBitplaneSerialize(cuvsResources_t res,
const char* filename,
cuvsIvfRabitqBitplaneIndex_t index);
```

An index whose refine levels past `device_levels` are not in memory is refused before anything is written: levels read from a level file (cuvsIvfRabitqBitplaneUpdateLevels with fewer `host_levels` than the refine levels past `device_levels`) or dropped by a failed attach. Attach the level file with `host_levels` = n_levels - device_levels first.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `filename` | in | `const char*` | the file name for saving the index |
| `index` | in | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | the index |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplanedeserialize"></a>
### cuvsIvfRabitqBitplaneDeserialize

Load an index from a file written by cuvsIvfRabitqBitplaneSerialize, with its serialized memory placement. Attach its rows before searching.

```c
cuvsError_t cuvsIvfRabitqBitplaneDeserialize(cuvsResources_t res,
const char* filename,
cuvsIvfRabitqBitplaneIndex_t index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `filename` | in | `const char*` | the name of the file that stores the index |
| `index` | inout | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | an index from cuvsIvfRabitqBitplaneIndexCreate; its previous content is released when the load starts. A call that fails before then (a NULL argument, or a file that cannot be opened or does not start with a supported row type) leaves it unchanged; a later failure leaves it empty |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsivfrabitqbitplanedeserializewithplacement"></a>
### cuvsIvfRabitqBitplaneDeserializeWithPlacement

Load an index from a file, overriding its serialized memory placement.

```c
cuvsError_t
cuvsIvfRabitqBitplaneDeserializeWithPlacement(cuvsResources_t res,
const char* filename,
const uint32_t* device_levels,
const enum cuvsIvfRabitqBitplanePlacement* id_map,
const struct cuvsIvfRabitqBitplaneLevelFile* levels,
cuvsIvfRabitqBitplaneIndex_t index);
```

With `levels`, the refine levels past `device_levels` come from that level file (see cuvsIvfRabitqBitplaneLevelFile) instead of the index file: their arrays in the index file are skipped, the index allocates no memory for them, and the level file is then attached and checked as cuvsIvfRabitqBitplaneUpdateLevels does (its `host_levels` are read from the level file into pinned host memory, at most n_levels - device_levels with the `device_levels` used here). A host that cannot pin the refine levels loads an index this way (cuvsIvfRabitqBitplaneIndexGetPinnedBytes then counts only the `host_levels`).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `filename` | in | `const char*` | the name of the file that stores the index |
| `device_levels` | in | `const uint32_t*` | optional (NULL: as serialized): the number of leading code levels to keep in device memory, the others in pinned host memory or as `levels` places them (0: every level on device) |
| `id_map` | in | [`const enum cuvsIvfRabitqBitplanePlacement*`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneplacement) | optional (NULL: as serialized): placement of the id map |
| `levels` | in | [`const struct cuvsIvfRabitqBitplaneLevelFile*`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanelevelfile) | optional (NULL: none): the level file of the index's refine levels past `device_levels` (there must be at least one) |
| `index` | inout | [`cuvsIvfRabitqBitplaneIndex_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindex-t) | an index from cuvsIvfRabitqBitplaneIndexCreate; its previous content is released when the load starts. A call that fails before then (a NULL argument, an unknown `id_map` or level file io mode, a level file with a NULL path, or a file that cannot be opened or does not start with a supported row type) leaves it unchanged; a later failure leaves it empty |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## IVF-RaBitQ bit-plane index memory estimate

<a id="cuvsivfrabitqbitplanesearchworkspace"></a>
### cuvsIvfRabitqBitplaneSearchWorkspace

The device workspace of one internal batch of a range search.

```c
struct cuvsIvfRabitqBitplaneSearchWorkspace {
  int64_t batch;
  uint32_t group;
  uint64_t band_bytes;
  uint64_t plan_bytes;
  uint64_t query_bytes;
  uint64_t regroup_bytes;
  uint64_t total_bytes;
  uint64_t owning_bytes;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `batch` | `int64_t` | Queries per internal batch. |
| `group` | `uint32_t` | Queries per scan work group of the densest lists (sizes the plan). |
| `band_bytes` | `uint64_t` | The buffers of undecided pairs between the levels. |
| `plan_bytes` | `uint64_t` | The probe plan (sized for every query probing every list). |
| `query_bytes` | `uint64_t` | The batch's prepared queries. |
| `regroup_bytes` | `uint64_t` | The exact level's pairs regrouped by row (with `exact_regroup`, an uncapped `any` and batches of at least 64 queries; rows in device memory and no CUDA graph capture assumed), else 0: see the C++ `bitplane_memory_estimate::search_workspace::regroup_bytes`. |
| `total_bytes` | `uint64_t` | The sum of the above. |
| `owning_bytes` | `uint64_t` | The owning form's outputs, not in `total_bytes`: those of its first search over the queries (12 bytes per slot; uncapped, an explicit `capacity_hint` slots, by default 65536 per query within one call's staging; under a cap `max_k` per query; 25 bytes per query, 33 under a cap with CUVS_RANGE_SELECT_BEST) and those of one later search of the queries searched again (at most one call's staging of slots, and per query those bytes, 8 more and its query, radius and margin), for 4 GiB of free workspace. While queries are searched again the rows of further later searches can be held too, beyond this: size the workspace with headroom. See the C++ `bitplane_memory_estimate::search_workspace::owning_bytes`. |

<a id="cuvsivfrabitqbitplanememory"></a>
### cuvsIvfRabitqBitplaneMemory

The memory of a bit-plane IVF-RaBitQ index (see cuvsIvfRabitqBitplaneEstimateMemory).

```c
struct cuvsIvfRabitqBitplaneMemory {
  uint32_t n_levels;
  uint32_t level_bits;
  uint64_t level_code_bytes;
  uint64_t level_factor_bytes;
  uint64_t level_padding_bytes;
  uint32_t level_record_bytes;
  enum cuvsIvfRabitqBitplaneLevelPlacement level_placement;
  uint64_t device_bytes;
  uint64_t host_bytes;
  uint64_t file_bytes;
  uint64_t row_bytes;
  bool has_search;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `n_levels` | `uint32_t` | The number of code levels. |
| `level_bits` | `uint32_t` | Code bits per dimension of every level (the first `n_levels` entries). |
| `level_code_bytes` | `uint64_t` | Code bytes of every level. |
| `level_factor_bytes` | `uint64_t` | Factor bytes of every level. |
| `level_padding_bytes` | `uint64_t` | Record padding bytes of every level: for the levels after the first, the rest of their records (the padding of every record and the tails of the 4 KiB blocks); 0 for level 0. With 2-bit levels and 128 padded dimensions it is a third of the codes and factors (`n_rows * 16` bytes per level) with aligned records. |
| `level_record_bytes` | `uint32_t` | Bytes per row of every level: `padded_dim * bits / 8` for level 0, the record size for later levels (see `refine_records`). |
| `level_placement` | [`enum cuvsIvfRabitqBitplaneLevelPlacement`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanelevelplacement) | Where every level (and its factors) is: device memory, pinned host memory or a level file. |
| `device_bytes` | `uint64_t` | Device memory of the index: levels in device memory (codes, factors and record padding), lists, centroids, rotation. |
| `host_bytes` | `uint64_t` | Pinned host memory of the index: the refine levels in pinned host memory (with their record padding), and the id map there. |
| `file_bytes` | `uint64_t` | The refine levels read from a level file while searching (their arrays, with record padding): the bytes of the file a search can read. 0 without a level file. |
| `row_bytes` | `uint64_t` | The rows the exact level reads, wherever they are attached (`n_rows * dim * row_size`). |
| `has_search` | `bool` | Whether `search` is filled (search parameters were given). |

<a id="cuvsivfrabitqbitplanememory-cuvsivfrabitqbitplanesearchworkspace"></a>
### cuvsIvfRabitqBitplaneMemory::cuvsIvfRabitqBitplaneSearchWorkspace

The device workspace of one internal batch of a range search.

Not included: the staged pairs, 16 bytes per slot while searching (at most the output capacity and half the free workspace at 20 bytes per pair; with `best`, at most `band_capacity` pairs per query, automatic or given, and half the free workspace at 32 bytes per pair, whatever the capacity) and, with `best`, 12 more per slot while sorting them into rows; the caller-owned form's output arrays are the caller's, and the owning form's outputs are its `owning_bytes`.

```c
struct cuvsIvfRabitqBitplaneSearchWorkspace search;
```

<a id="cuvsivfrabitqbitplaneestimatememory"></a>
### cuvsIvfRabitqBitplaneEstimateMemory

The memory a bit-plane IVF-RaBitQ index of `n_rows` rows of `dim` dimensions takes when built with `params`, and optionally the device workspace of a range search.

```c
cuvsError_t
cuvsIvfRabitqBitplaneEstimateMemory(cuvsIvfRabitqBitplaneIndexParams_t params,
int64_t n_rows,
int64_t dim,
size_t row_size,
const uint32_t* host_levels,
cuvsIvfRabitqBitplaneRangeSearchParams_t search_params,
int64_t n_queries,
struct cuvsIvfRabitqBitplaneMemory* memory);
```

The search workspace assumes the tensor-core scan (sm_80 or newer) and 4 GiB of free workspace for the default band capacity (a search with less free workspace has smaller default buffers).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsIvfRabitqBitplaneIndexParams_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplaneindexparams) | cuvsIvfRabitqBitplaneIndexParams_t |
| `n_rows` | in | `int64_t` | number of rows (at most 2^31 - 1, as for the build) |
| `dim` | in | `int64_t` | dimensionality, in [1, 2^32) |
| `row_size` | in | `size_t` | bytes per element of the rows: 2 (float16) or 4 (float32) |
| `host_levels` | in | `const uint32_t*` | optional (NULL: all of them, as built): the refine levels after `device_levels` in pinned host memory, in [0, n_levels - device_levels]; the others on a level file (see cuvsIvfRabitqBitplaneLevelFile) |
| `search_params` | in | [`cuvsIvfRabitqBitplaneRangeSearchParams_t`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanerangesearchparams) | optional cuvsIvfRabitqBitplaneRangeSearchParams_t (NULL: no search workspace estimate) |
| `n_queries` | in | `int64_t` | queries per search call (with `search_params`, at least 1) |
| `memory` | out | [`struct cuvsIvfRabitqBitplaneMemory*`](/api-reference/c-api-neighbors-ivf-rabitq-bitplane#cuvsivfrabitqbitplanememory) | the estimate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)
