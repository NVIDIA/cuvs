---
slug: api-reference/python-api-neighbors-ivf-flat
---

# IVF Flat

_Python module: `cuvs.neighbors.ivf_flat`_

## Index

```python
cdef class Index
```

IvfFlat index object. This object stores the trained IvfFlat index state
which can be used to perform nearest neighbors searches.

**Members**

| Name | Kind |
| --- | --- |
| `trained` | property |
| `n_lists` | property |
| `dim` | property |
| `centers` | property |

### trained

```python
def trained(self)
```

### n_lists

```python
def n_lists(self)
```

The number of inverted lists (clusters)

### dim

```python
def dim(self)
```

dimensionality of the cluster centers

### centers

```python
def centers(self)
```

Get the cluster centers corresponding to the lists in the
original space

## IndexParams

```python
cdef class IndexParams
```

Parameters to build index for IvfFlat nearest neighbor search

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `n_lists` | `int, default = 1024` | The number of clusters used in the coarse quantizer. |
| `metric` | `str, default = "sqeuclidean"` | String denoting the metric type.<br />Valid values for metric: ["sqeuclidean", "inner_product", "euclidean", "cosine"], where<br /><br />- sqeuclidean is the euclidean distance without the square root operation, i.e.: distance(a,b) = \\sum_i (a_i - b_i)^2,<br />- euclidean is the euclidean distance<br />- inner product distance is defined as distance(a, b) = \\sum_i a_i * b_i.<br />- cosine distance is defined as distance(a, b) = 1 - \\sum_i a_i * b_i / ( \|\|a\|\|_2 * \|\|b\|\|_2). |
| `kmeans_n_iters` | `int, default = 20` | The number of iterations searching for kmeans centers during index building. The default setting is often fine, but this parameter can be decreased to improve training time wih larger trainset fractions (10M+ vectors) or increased for smaller trainset fractions (very small number of vectors) to improve recall. |
| `kmeans_trainset_fraction` | `int, default = 0.5` | If kmeans_trainset_fraction is less than 1, then the dataset is subsampled, and only n_samples * kmeans_trainset_fraction rows are used for training. |
| `add_data_on_build` | `bool, default = True` | After training the coarse and fine quantizers, we will populate the index with the dataset if add_data_on_build == True, otherwise the index is left empty, and the extend method can be used to add new vectors to the index. |
| `adaptive_centers` | `bool, default = False` | By default (adaptive_centers = False), the cluster centers are trained in `ivf_flat.build`, and and never modified in `ivf_flat.extend`. The alternative behavior (adaptive_centers = true) is to update the cluster centers for new data when it is added. In this case, `index.centers()` are always exactly the centroids of the data in the corresponding clusters. The drawback of this behavior is that the centroids depend on the order of adding new data (through the classification of the added data); that is, `index.centers()` "drift" together with the changing distribution of the newly added data. |

**Constructor**

```python
def __init__(self, *, n_lists=1024, metric="sqeuclidean", metric_arg=2.0, kmeans_n_iters=20, kmeans_trainset_fraction=0.5, adaptive_centers=False, add_data_on_build=True, conservative_memory_allocation=False)
```

**Members**

| Name | Kind |
| --- | --- |
| `get_handle` | method |
| `metric` | property |
| `metric_arg` | property |
| `add_data_on_build` | property |
| `n_lists` | property |
| `kmeans_n_iters` | property |
| `kmeans_trainset_fraction` | property |
| `adaptive_centers` | property |
| `conservative_memory_allocation` | property |

### get_handle

```python
def get_handle(self)
```

### metric

```python
def metric(self)
```

### metric_arg

```python
def metric_arg(self)
```

### add_data_on_build

```python
def add_data_on_build(self)
```

### n_lists

```python
def n_lists(self)
```

### kmeans_n_iters

```python
def kmeans_n_iters(self)
```

### kmeans_trainset_fraction

```python
def kmeans_trainset_fraction(self)
```

### adaptive_centers

```python
def adaptive_centers(self)
```

### conservative_memory_allocation

```python
def conservative_memory_allocation(self)
```

## RangeSearchParams

```python
cdef class RangeSearchParams
```

Supplemental parameters of an IVF-Flat range search.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `capacity_hint` | `int, default = 0` | Pairs reserved for the first search pass (0: a default from the number of queries). It does not change the result: the queries whose rows do not fit are searched again with exactly the space they need. Not used with ``max_k``. |
| `max_k` | `int, default = 0` | At most ``max_k`` pairs per query (0: no cap). A query with more pairs gets a row of ``max_k`` of them, chosen by ``select``; rows of at most ``max_k`` pairs are the uncapped answer. IVF-Flat still scans every probed row, so the counts written to the ``total_neighbors`` output of range_search stay exact. |
| `select` | `str, default = "any"` | Which pairs a capped row holds: "any" ``max_k`` of them (not the nearest, and not necessarily the same ones from one call to the next), sorted by index; or the ``max_k`` "best": the smallest distances (the largest similarities for "inner_product"), ties broken by the smaller index, sorted from the best (every row is then sorted that way, also without a cap). With "best" a search stages all of its pairs, so that it can rank them; its rows do not depend on the batch. |

**Constructor**

```python
def __init__(self, *, capacity_hint=0, max_k=0, select="any")
```

**Members**

| Name | Kind |
| --- | --- |
| `get_handle` | method |
| `max_k` | property |
| `select` | property |
| `capacity_hint` | property |

### get_handle

```python
def get_handle(self)
```

### max_k

```python
def max_k(self)
```

### select

```python
def select(self)
```

### capacity_hint

```python
def capacity_hint(self)
```

## SearchParams

```python
cdef class SearchParams
```

Supplemental parameters to search IVF-Flat index

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `n_probes` | `int` | The number of clusters to search. |

**Constructor**

```python
def __init__(self, *, n_probes=20)
```

**Members**

| Name | Kind |
| --- | --- |
| `get_handle` | method |
| `n_probes` | property |

### get_handle

```python
def get_handle(self)
```

### n_probes

```python
def n_probes(self)
```

## build

`@auto_sync_resources`

```python
def build(IndexParams index_params, dataset, resources=None)
```

Build the IvfFlat index from the dataset for efficient search.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index_params` | `cuvs.neighbors.ivf_flat.IndexParams` |  |
| `dataset` | `CUDA array interface compliant matrix shape (n_samples, dim)` | Supported dtype [float32, float16, int8, uint8] |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.neighbors.ivf_flat.Index` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_flat
>>> n_samples = 50000
>>> n_features = 50
>>> n_queries = 1000
>>> k = 10
>>> dataset = cp.random.random_sample((n_samples, n_features),
...                                   dtype=cp.float32)
>>> build_params = ivf_flat.IndexParams(metric="sqeuclidean")
>>> index = ivf_flat.build(build_params, dataset)
>>> distances, neighbors = ivf_flat.search(ivf_flat.SearchParams(),
...                                        index, dataset,
...                                        k)
>>> distances = cp.asarray(distances)
>>> neighbors = cp.asarray(neighbors)
```

## calibrate_range

`@auto_sync_resources`

```python
def calibrate_range(Index index not None, queries, radii, *, coverage=0.995, alpha=0.008, ground_truth=None, rule=None, list_spread_quantile=0.99, resources=None)
```

Calibrate the probe margins of the index for range search.

For each radius, the margin is chosen so that the scanned lists hold at
least ``coverage`` of each tuning query's matches, for all but a share
``alpha`` of queries distributed like the tuning queries (split-conformal
rule). By default the margins of both probe rules are computed (the gap
rule, and the cap rule, whose margins are multiples of each list's
spread) and the rule that probes fewer rows for the tuning queries is
kept; search with ``calibration=`` to apply either. Indexes with adaptive
centers are rejected.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.neighbors.ivf_flat.Index` |  |
| `queries` | `CUDA array interface compliant matrix shape (n_queries, dim)` | Tuning queries, distributed like the queries the index will be searched with. |
| `radii` | `sequence of float` | The calibration radii (1 to 32), spanning the radii of the searches. |
| `coverage` | `float, default = 0.995` | Share of each tuning query's matches the scanned lists must hold. |
| `alpha` | `float, default = 0.008` | Share of tuning queries allowed below that coverage. |
| `ground_truth` | `Optional tuple (distances, indices, row_offsets)` | The exact matches of the tuning queries at a radius at least as loose as every calibration radius, as returned by range_search (default None: computed by a range search of every list). |
| `rule` | `Optional str` | "gap" or "cap" to calibrate that probe rule (default None: the one that probes fewer rows). |
| `list_spread_quantile` | `float, default = 0.99` | Quantile of the distances (angles for "inner_product" and "cosine") of each list's rows to its centroid that is the list's spread in the cap rule. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `calibration` | `cuvs.neighbors.range_calibration.RangeCalibration` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_flat, range_calibration
>>> n_samples = 10000
>>> n_features = 16
>>> dataset = cp.random.random_sample((n_samples, n_features),
...                                   dtype=cp.float32)
>>> index = ivf_flat.build(ivf_flat.IndexParams(n_lists=64), dataset)
>>> tuning = cp.random.random_sample((500, n_features), dtype=cp.float32)
>>> cal = ivf_flat.calibrate_range(index, tuning, [0.4, 0.6])
>>> cal.rule in ("gap", "cap")
True
>>> queries = cp.random.random_sample((10, n_features), dtype=cp.float32)
>>> radii = cp.full(10, 0.5, dtype=cp.float32)
>>> distances, indices, row_offsets = ivf_flat.range_search(
...     ivf_flat.RangeSearchParams(), index, queries, radii,
...     calibration=cal)
```

## extend

`@auto_sync_resources`

```python
def extend(Index index, new_vectors, new_indices, resources=None)
```

Extend an existing index with new vectors.

The input array can be either CUDA array interface compliant matrix or
array interface compliant matrix in host memory.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `ivf_flat.Index` | Trained ivf_flat object. |
| `new_vectors` | `array interface compliant matrix shape (n_samples, dim)` | Supported dtype [float32, float16, int8, uint8] |
| `new_indices` | `array interface compliant vector shape (n_samples)` | Supported dtype [int64] |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.neighbors.ivf_flat.Index` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_flat
>>> n_samples = 50000
>>> n_features = 50
>>> n_queries = 1000
>>> dataset = cp.random.random_sample((n_samples, n_features),
...                                   dtype=cp.float32)
>>> index = ivf_flat.build(ivf_flat.IndexParams(), dataset)
>>> n_rows = 100
>>> more_data = cp.random.random_sample((n_rows, n_features),
...                                     dtype=cp.float32)
>>> indices = n_samples + cp.arange(n_rows, dtype=cp.int64)
>>> index = ivf_flat.extend(index, more_data, indices)
>>> # Search using the built index
>>> queries = cp.random.random_sample((n_queries, n_features),
...                                   dtype=cp.float32)
>>> distances, neighbors = ivf_flat.search(ivf_flat.SearchParams(),
...                                      index, queries,
...                                      k=10)
```

## is_calibration_of

`@auto_sync_resources`

```python
def is_calibration_of(RangeCalibration calibration not None, Index index not None, resources=None)
```

Whether a calibration was computed for this index (same metric, number
of lists, dimension and centroids), or is a uniform calibration of its
metric.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `calibration` | `cuvs.neighbors.range_calibration.RangeCalibration` |  |
| `index` | `cuvs.neighbors.ivf_flat.Index` |  |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

bool

## load

`@auto_sync_resources`

```python
def load(filename, resources=None)
```

Loads index from file.

Saving / loading the index is experimental. The serialization format is
subject to change, therefore loading an index saved with a previous
version of cuvs is not guaranteed to work.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filename` | `string` | Name of the file. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `Index` |  |

## range_search

`@auto_sync_resources`
`@auto_convert_output`

```python
def range_search(RangeSearchParams search_params not None, Index index not None, queries, radius, *, probe_margins=None, probe_list_spreads=None, filter=None, calibration=None, total_neighbors=None, status=None, resources=None)
```

Find, for every query, every indexed vector within the query's radius.

The distance must be at most the radius for the "sqeuclidean",
"euclidean" and "cosine" metrics, and the similarity at least the radius
for "inner_product". IVF-Flat scans the lists within the probe margins,
or every list without margins; within the scanned lists the answer is
exact. The result is a CSR matrix: the pairs of query ``q`` are
``indices[row_offsets[q]:row_offsets[q + 1]]`` (sorted by increasing
index, or from the best with ``search_params.select`` "best") and the
matching ``distances``. With ``search_params.max_k``, a row holds at
most ``max_k`` pairs.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `search_params` | `cuvs.neighbors.ivf_flat.RangeSearchParams` |  |
| `index` | `cuvs.neighbors.ivf_flat.Index` | Trained IvfFlat index; metric "sqeuclidean", "euclidean", "inner_product" or "cosine". |
| `queries` | `CUDA array interface compliant matrix shape (n_queries, dim)` | Supported dtype [float32, float16, int8, uint8], the dtype of the index (a float16 index also takes float32 queries). |
| `radius` | `float, or array of float32 shape (n_queries,)` | One radius for all queries, or one per query. |
| `probe_margins` | `Optional array of float32 shape (n_queries,) or (1,)` | Probe margins, e.g. from cuvs.neighbors.range_calibration.compute_probe_margins (default None: every list is scanned). |
| `probe_list_spreads` | `Optional array of float32 shape (n_lists,)` | The list spreads of a cap-rule calibration, which its margins need (see cuvs.neighbors.range_calibration.compute_probe_margins;<br />default None: gap-rule margins). |
| `filter` | `Optional cuvs.neighbors.cuvsFilter can be used to filter` | neighbors based on a given bitset. (default None) |
| `calibration` | `Optional` | cuvs.neighbors.range_calibration.RangeCalibration of this index: its probe margins for the radii (and its list spreads for the cap rule) are computed here, instead of passing ``probe_margins``. |
| `total_neighbors` | `Optional CUDA array interface compliant vector shape` | (n_queries,), dtype int64. If supplied, the number of pairs of every query is written here in place: exact, also beyond ``search_params.max_k`` (a row was truncated when its count exceeds its length). |
| `status` | `Optional CUDA array interface compliant vector shape` | (n_queries,), dtype uint8. If supplied, the final status of every query is written here in place: ``RANGE_COMPLETE``, or ``RANGE_TRUNCATED`` when the query has more pairs than its row of ``search_params.max_k`` holds. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `distances` | `device array of float32, shape (n_pairs,)` |  |
| `indices` | `device array of int64, shape (n_pairs,)` |  |
| `row_offsets` | `device array of int64, shape (n_queries + 1,)` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_flat
>>> n_samples = 10000
>>> n_features = 16
>>> dataset = cp.random.random_sample((n_samples, n_features),
...                                   dtype=cp.float32)
>>> index = ivf_flat.build(ivf_flat.IndexParams(n_lists=64), dataset)
>>> queries = dataset[:10]
>>> distances, indices, row_offsets = ivf_flat.range_search(
...     ivf_flat.RangeSearchParams(), index, queries, 0.5)
>>> offsets = cp.asnumpy(cp.asarray(row_offsets))
>>> neighbors_of_query_0 = cp.asarray(indices)[offsets[0]:offsets[1]]
>>> # at most 5 pairs per query, with every query's full count and status
>>> totals = cp.empty(10, dtype=cp.int64)
>>> status = cp.empty(10, dtype=cp.uint8)
>>> distances, indices, row_offsets = ivf_flat.range_search(
...     ivf_flat.RangeSearchParams(max_k=5), index, queries, 0.5,
...     total_neighbors=totals, status=status)
>>> truncated = status == ivf_flat.RANGE_TRUNCATED
>>> bool((totals[truncated] > 5).all())
True
>>> # the 5 nearest pairs within the radius, sorted from the nearest
>>> distances, indices, row_offsets = ivf_flat.range_search(
...     ivf_flat.RangeSearchParams(max_k=5, select="best"), index,
...     queries, 0.5)
```

## save

`@auto_sync_resources`

```python
def save(filename, Index index, bool include_dataset=True, resources=None)
```

Saves the index to a file.

Saving / loading the index is experimental. The serialization format is
subject to change.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filename` | `string` | Name of the file. |
| `index` | `Index` | Trained IVF-Flat index. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_flat
>>> n_samples = 50000
>>> n_features = 50
>>> dataset = cp.random.random_sample((n_samples, n_features),
...                                   dtype=cp.float32)
>>> # Build index
>>> index = ivf_flat.build(ivf_flat.IndexParams(), dataset)
>>> # Serialize and deserialize the ivf_flat index built
>>> ivf_flat.save("my_index.bin", index)
>>> index_loaded = ivf_flat.load("my_index.bin")
```

## search

`@auto_sync_resources`
`@auto_convert_output`

```python
def search(SearchParams search_params, Index index, queries, k, neighbors=None, distances=None, resources=None, filter=None)
```

Find the k nearest neighbors for each query.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `search_params` | `cuvs.neighbors.ivf_flat.SearchParams` |  |
| `index` | `cuvs.neighbors.ivf_flat.Index` | Trained IvfFlat index. |
| `queries` | `CUDA array interface compliant matrix shape (n_samples, dim)` | Supported dtype [float32, float16, int8, uint8] |
| `k` | `int` | The number of neighbors. |
| `neighbors` | `Optional CUDA array interface compliant matrix shape` | (n_queries, k), dtype int64_t. If supplied, neighbor indices will be written here in-place. (default None) |
| `distances` | `Optional CUDA array interface compliant matrix shape` | (n_queries, k) If supplied, the distances to the neighbors will be written here in-place. (default None) |
| `filter` | `Optional cuvs.neighbors.cuvsFilter can be used to filter` | neighbors based on a given bitset. (default None) |
| `resources` | `cuvs.common.Resources, optional` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_flat
>>> n_samples = 50000
>>> n_features = 50
>>> n_queries = 1000
>>> dataset = cp.random.random_sample((n_samples, n_features),
...                                   dtype=cp.float32)
>>> # Build the index
>>> index = ivf_flat.build(ivf_flat.IndexParams(), dataset)
>>>
>>> # Search using the built index
>>> queries = cp.random.random_sample((n_queries, n_features),
...                                   dtype=cp.float32)
>>> k = 10
>>> search_params = ivf_flat.SearchParams(n_probes=20)
>>>
>>> distances, neighbors = ivf_flat.search(search_params, index, queries,
...                                     k)
```
