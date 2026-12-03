---
slug: api-reference/cpp-api-neighbors-jasper
---

# Jasper

_Source header: `cuvs/neighbors/jasper.hpp`_

## Jasper index build parameters

<a id="neighbors-jasper-index-params"></a>
### neighbors::jasper::index_params

Parameters used to build a Jasper index.

Jasper builds a Vamana-style navigable graph on the GPU by inserting vectors in batches of geometrically increasing size. Each batch is searched against the graph built so far, its candidates are robust-pruned into forward edges, and the reverse edges are merged and pruned into the targets' edge lists. By default a second pass then re-inserts every vector into the finished graph, as in Vamana.

Supported metrics: `L2Expanded` and `InnerProduct`.

```cpp
struct index_params : cuvs::neighbors::index_params {
  uint32_t graph_degree;
  uint32_t build_beam_width;
  float alpha;
  uint32_t build_passes;
  uint32_t max_batch_size;
  int64_t initial_capacity;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `graph_degree` | `uint32_t` | Maximum out-degree of the graph (the R parameter of Vamana). Must be 16, 32 or 64. |
| `build_beam_width` | `uint32_t` | Beam width of the searches run while inserting vectors (the L parameter of Vamana). Must be between 16 and 192. Larger values give a better graph and a slower build. |
| `alpha` | `float` | Robust-prune factor. 1.0 keeps only the closest non-occluded neighbors; values above 1.0 keep longer edges, which helps navigation. Must be at least 1.0. |
| `build_passes` | `uint32_t` | Number of construction passes over the dataset, as in Vamana. With 2 or more, the first pass inserts every vector with alpha 1.0 and each later pass re-inserts every vector with `alpha`, merging its new candidates with its current edges. 1 runs a single pass with `alpha`. Each pass costs about as much as the first. Must be at least 1. |
| `max_batch_size` | `uint32_t` | Largest number of vectors inserted in one batch. Batches start at one vector and double until they reach this size. Larger batches build faster; above about 10% of the dataset they also give a slightly worse graph. 0 selects 10% of the dataset (at least 1024). Any value is reduced so that the batch workspace fits in 1/8 of the device memory. |
| `initial_capacity` | `int64_t` | Number of slots to allocate for the index, so that later calls to `extend` do not need to grow the storage. 0 allocates exactly the dataset size. Values below the dataset size are raised to the dataset size. |

## Jasper index search parameters

<a id="neighbors-jasper-search-params"></a>
### neighbors::jasper::search_params

Parameters for searching a Jasper index. Each call can use different values.

```cpp
struct search_params : cuvs::neighbors::search_params {
  uint32_t beam_width;
  uint32_t max_iterations;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `beam_width` | `uint32_t` | Number of candidates kept during the graph walk. Must be at least `k` and at most 1983 (`beam_width + 64` must stay below 2048). Larger values give higher recall and lower throughput. |
| `max_iterations` | `uint32_t` | Largest number of nodes expanded per query. 0 means no limit beyond the convergence of the beam. |

<a id="neighbors-jasper-extend-params"></a>
### neighbors::jasper::extend_params

Parameters for inserting vectors into an existing Jasper index.

```cpp
struct extend_params {
  float alpha;
  uint32_t beam_width;
  uint32_t max_batch_size;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `alpha` | `float` | Robust-prune factor used to select the new vectors' edges. Must be at least 1.0. |
| `beam_width` | `uint32_t` | Beam width of the searches that find the new vectors' neighbors. Must be between 16 and 192; normally the `build_beam_width` the index was built with. |
| `max_batch_size` | `uint32_t` | Largest number of new vectors wired into the graph in one batch. 0 selects 10% of the index size after the extend (at least 1024). Any value is reduced so that the batch workspace fits in 1/8 of the device memory. |

<a id="neighbors-jasper-consolidate-params"></a>
### neighbors::jasper::consolidate_params

Parameters for repairing the graph around deleted vectors.

```cpp
struct consolidate_params {
  float alpha;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `alpha` | `float` | Robust-prune factor used when replacing edges to deleted vectors. Must be at least 1.0. |

## Jasper index type

<a id="neighbors-jasper-index"></a>
### neighbors::jasper::index

An updatable GPU graph index.

The index owns its dataset, its graph and its deletion state, all in device memory allocated through the memory resource of the `raft::resources` it was created with. It has room for `capacity()` vectors and grows geometrically when `extend` needs more.

Every vector has two numbers:

- a *slot*, its row in `dataset()` and `graph()`. Slots are dense and `compact` renumbers them.
- a *stable ID*, which `build` and `extend` assign and `search` returns. A stable ID never changes and is never reused, including across `compact`. `slot_ids()` maps slots to stable IDs.

Until the first `compact` that reclaims space, the stable ID of each vector equals its slot.

Deleting is a three-step process:

1. `remove` marks vectors as deleted. `search` never returns them from then on, but the graph still routes through them.
2. `consolidate` repairs the edges that pointed at deleted vectors.
3. `compact` reclaims their slots, so the index occupies exactly `size()` slots again.

Concurrency: updates (`extend`, `remove`, `consolidate`, `compact`, `deserialize`) must not run concurrently with each other or with `search` on the same index. The caller is responsible for this synchronization; the index takes no locks. Concurrent searches are safe.

Only `T = half` and `IdxT = uint32_t` are instantiated.

```cpp
template <typename T, typename IdxT>
struct index;
```

<a id="neighbors-jasper-index-index"></a>
### neighbors::jasper::index::index

Construct an empty index, for example as the target of `deserialize`.

```cpp
explicit index(raft::resources const& res,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `metric` |  | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | Default: `cuvs::distance::DistanceType::L2Expanded`. |

**Returns**

`explicit`

<a id="neighbors-jasper-index-metric"></a>
### neighbors::jasper::index::metric

Distance metric used for build and search.

```cpp
[[nodiscard]] constexpr inline auto metric() const noexcept -> cuvs::distance::DistanceType;
```

**Returns**

[`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype)

<a id="neighbors-jasper-index-size"></a>
### neighbors::jasper::index::size

Number of live vectors: those that were inserted and not removed.

```cpp
[[nodiscard]] constexpr inline auto size() const noexcept -> IdxT;
```

**Returns**

`IdxT`

<a id="neighbors-jasper-index-n-slots"></a>
### neighbors::jasper::index::n_slots

Number of occupied slots: live vectors plus removed vectors that are not yet compacted.

```cpp
[[nodiscard]] constexpr inline auto n_slots() const noexcept -> IdxT;
```

**Returns**

`IdxT`

<a id="neighbors-jasper-index-n-deleted"></a>
### neighbors::jasper::index::n_deleted

Number of removed vectors whose slots are not yet reclaimed by `compact`.

```cpp
[[nodiscard]] constexpr inline auto n_deleted() const noexcept -> IdxT;
```

**Returns**

`IdxT`

<a id="neighbors-jasper-index-capacity"></a>
### neighbors::jasper::index::capacity

Number of allocated slots.

```cpp
[[nodiscard]] inline auto capacity() const noexcept -> IdxT;
```

**Returns**

`IdxT`

<a id="neighbors-jasper-index-dim"></a>
### neighbors::jasper::index::dim

Dimensionality of the vectors.

```cpp
[[nodiscard]] constexpr inline auto dim() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-jasper-index-graph-degree"></a>
### neighbors::jasper::index::graph_degree

Maximum out-degree of the graph.

```cpp
[[nodiscard]] constexpr inline auto graph_degree() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-jasper-index-next-id"></a>
### neighbors::jasper::index::next_id

One past the largest stable ID assigned so far. A bitset filter passed to `search` must

```cpp
[[nodiscard]] constexpr inline auto next_id() const noexcept -> IdxT;
```

cover IDs `[0, next_id())`.

**Returns**

`IdxT`

<a id="neighbors-jasper-index-medoid"></a>
### neighbors::jasper::index::medoid

Slot of the search entry point.

```cpp
[[nodiscard]] constexpr inline auto medoid() const noexcept -> IdxT;
```

**Returns**

`IdxT`

<a id="neighbors-jasper-index-graph"></a>
### neighbors::jasper::index::graph

Adjacency lists, `[n_slots(), graph_degree()]`. Values are slots, not stable IDs. Each row

```cpp
[[nodiscard]] inline auto graph() const noexcept
-> raft::device_matrix_view<const IdxT, int64_t, raft::row_major>;
```

holds the node's neighbors first; unused entries are `std::numeric_limits<IdxT>::max()`. Rows of removed vectors are emptied by `consolidate`.

**Returns**

`raft::device_matrix_view<const IdxT, int64_t, raft::row_major>`

<a id="neighbors-jasper-index-dataset"></a>
### neighbors::jasper::index::dataset

The stored vectors, `[n_slots(), dim()]`. Rows are padded to a multiple of 16 bytes, so the

```cpp
[[nodiscard]] inline auto dataset() const noexcept
-> raft::device_matrix_view<const T, int64_t, raft::layout_stride>;
```

row stride is at least `dim()`.

**Returns**

`raft::device_matrix_view<const T, int64_t, raft::layout_stride>`

<a id="neighbors-jasper-index-slot-ids"></a>
### neighbors::jasper::index::slot_ids

Stable ID of the vector in each slot, `[n_slots()]`.

```cpp
[[nodiscard]] inline auto slot_ids() const noexcept
-> raft::device_vector_view<const IdxT, int64_t>;
```

**Returns**

`raft::device_vector_view<const IdxT, int64_t>`

## Jasper index build

<a id="neighbors-jasper-build"></a>
### neighbors::jasper::build

Build a Jasper index from a device dataset.

```cpp
auto build(raft::resources const& res,
const index_params& params,
raft::device_matrix_view<const half, int64_t, raft::row_major> dataset)
-> index<half, uint32_t>;
```

The dataset is copied into the index. The vector in row `i` gets stable ID `i`.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const index_params&`](/api-reference/cpp-api-neighbors-jasper#neighbors-jasper-index-params) | build parameters |
| `dataset` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | device matrix view, row-major `[n_rows, dim]` |

**Returns**

[`index<half, uint32_t>`](/api-reference/cpp-api-neighbors-jasper#neighbors-jasper-index)

## Jasper index updates

<a id="neighbors-jasper-extend"></a>
### neighbors::jasper::extend

Insert vectors into a Jasper index.

```cpp
void extend(raft::resources const& res,
const extend_params& params,
raft::device_matrix_view<const half, int64_t, raft::row_major> new_vectors,
raft::device_vector_view<uint32_t, int64_t> new_ids,
index<half, uint32_t>* idx);
```

The new vectors are placed in slots `[n_slots(), n_slots() + n_new)` and wired into the graph with the same search-and-prune procedure as `build`. Storage grows geometrically if needed. Each vector gets a fresh stable ID, written to `new_ids` in input order.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const extend_params&`](/api-reference/cpp-api-neighbors-jasper#neighbors-jasper-extend-params) | extend parameters |
| `new_vectors` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | device matrix view, row-major `[n_new, dim]` |
| `new_ids` | out | `raft::device_vector_view<uint32_t, int64_t>` | device vector view `[n_new]` that receives the assigned stable IDs |
| `idx` | inout | [`index<half, uint32_t>*`](/api-reference/cpp-api-neighbors-jasper#neighbors-jasper-index) | the index to extend |

**Returns**

`void`

<a id="neighbors-jasper-remove"></a>
### neighbors::jasper::remove

Mark vectors as deleted.

```cpp
void remove(raft::resources const& res,
raft::device_vector_view<const uint32_t, int64_t> ids,
index<half, uint32_t>* idx);
```

Search stops returning the vectors immediately. The graph still routes through them until `consolidate`, and their slots stay allocated until `compact`.

Every ID must be a live stable ID of the index and appear at most once; otherwise the call throws and the index is left unchanged. If the search entry point is removed, a live neighbor of it becomes the new entry point.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `ids` | in | `raft::device_vector_view<const uint32_t, int64_t>` | device vector view of stable IDs to remove |
| `idx` | inout | [`index<half, uint32_t>*`](/api-reference/cpp-api-neighbors-jasper#neighbors-jasper-index) | the index |

**Returns**

`void`

<a id="neighbors-jasper-consolidate"></a>
### neighbors::jasper::consolidate

Repair the graph around removed vectors.

```cpp
void consolidate(raft::resources const& res,
const consolidate_params& params,
index<half, uint32_t>* idx);
```

Every edge `n -> d` from a live vector `n` to a removed vector `d` is replaced by candidate edges `n -> m` for the live neighbors `m` of `d`, robust-pruned into `n`'s edge list (FreshDiskANN-style). Afterwards no live vector has an edge to a removed vector, and removed vectors have no edges. The removed vectors keep their slots until `compact`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const consolidate_params&`](/api-reference/cpp-api-neighbors-jasper#neighbors-jasper-consolidate-params) | consolidate parameters |
| `idx` | inout | [`index<half, uint32_t>*`](/api-reference/cpp-api-neighbors-jasper#neighbors-jasper-index) | the index |

**Returns**

`void`

<a id="neighbors-jasper-compact"></a>
### neighbors::jasper::compact

Reclaim the slots of removed vectors.

```cpp
void compact(raft::resources const& res, index<half, uint32_t>* idx);
```

Runs `consolidate` with default parameters first, then moves live vectors from the end of the slot range into the holes left by removed vectors, so that the live vectors occupy slots `[0, size())`. Stable IDs do not change. Capacity is not released.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `idx` | inout | [`index<half, uint32_t>*`](/api-reference/cpp-api-neighbors-jasper#neighbors-jasper-index) | the index |

**Returns**

`void`

## Jasper index serialize

<a id="neighbors-jasper-serialize"></a>
### neighbors::jasper::serialize

Write the index to an output stream, including its removed-but-not-compacted vectors.

```cpp
void serialize(raft::resources const& res, std::ostream& os, const index<half, uint32_t>& idx);
```

Experimental: the serialization format may change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `os` | in | `std::ostream&` | output stream |
| `idx` | in | [`const index<half, uint32_t>&`](/api-reference/cpp-api-neighbors-jasper#neighbors-jasper-index) | the index |

**Returns**

`void`

**Additional overload:** `neighbors::jasper::serialize`

Write the index to a file.

```cpp
void serialize(raft::resources const& res,
const std::string& filename,
const index<half, uint32_t>& idx);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `filename` | in | `const std::string&` | path of the file to write |
| `idx` | in | [`const index<half, uint32_t>&`](/api-reference/cpp-api-neighbors-jasper#neighbors-jasper-index) | the index |

**Returns**

`void`

<a id="neighbors-jasper-deserialize"></a>
### neighbors::jasper::deserialize

Read an index from an input stream, replacing the contents of `idx`.

```cpp
void deserialize(raft::resources const& res, std::istream& is, index<half, uint32_t>* idx);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `is` | in | `std::istream&` | input stream |
| `idx` | out | [`index<half, uint32_t>*`](/api-reference/cpp-api-neighbors-jasper#neighbors-jasper-index) | the index to fill |

**Returns**

`void`

**Additional overload:** `neighbors::jasper::deserialize`

Read an index from a file, replacing the contents of `idx`.

```cpp
void deserialize(raft::resources const& res,
const std::string& filename,
index<half, uint32_t>* idx);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `filename` | in | `const std::string&` | path of the file to read |
| `idx` | out | [`index<half, uint32_t>*`](/api-reference/cpp-api-neighbors-jasper#neighbors-jasper-index) | the index to fill |

**Returns**

`void`
