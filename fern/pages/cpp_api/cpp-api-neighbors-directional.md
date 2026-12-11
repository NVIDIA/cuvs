---
slug: api-reference/cpp-api-neighbors-directional
---

# Directional

_Source header: `cuvs/neighbors/directional.hpp`_

## Directional index build parameters

<a id="neighbors-experimental-directional-index-params"></a>
### neighbors::experimental::directional::index_params

Parameters used to build a directional index on top of a CAGRA graph.

A directional index adds, to every edge `u -> v` of an existing graph, a 1-bit RaBitQ code of the direction of `v - u`. Directional beam search scores the neighbors of an expanded node from these codes instead of reading their vectors, and computes exact distances only for the nodes it expands.

The codes cover the first `rq_dim() = 8 * k_ranks` coordinates of the randomly rotated vectors, so they cost `rq_dim() / 8 + 4` bytes per edge.

Supported metrics: `L2Expanded` and `InnerProduct`. When building from a CAGRA index, the metric of the CAGRA index is used and `metric` is ignored.

```cpp
struct index_params : cuvs::neighbors::index_params {
  uint32_t k_ranks;
  cuvs::preprocessing::quantize::rabitq::rotator_kind rotator;
  uint64_t seed;
  int64_t max_batch_size;
  raft::memory_type memory_type;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `k_ranks` | `uint32_t` | Size of the per-edge codes, in units of 8 dimensions: each edge's code covers `8 * k_ranks` rotated coordinates. Must be 0, 4, 8, 16 or 32. Larger values estimate distances more accurately and use more memory. Recall is best when the codes cover every coordinate, that is, when `8 * k_ranks` is at least the dimension rounded up to a multiple of 32.<br /><br />0 (the default) picks the value from the dimension: 16 for up to 128 dimensions, where the codes cover every coordinate, and 32 above that.<br />Use `index::k_ranks()` to read the value used. |
| `rotator` | [`cuvs::preprocessing::quantize::rabitq::rotator_kind`](/api-reference/cpp-api-preprocessing-quantize-rabitq#preprocessing-quantize-rabitq-rotator-kind) | Random rotation applied to the vectors before coding them. |
| `seed` | `uint64_t` | Seed of the random rotation. |
| `max_batch_size` | `int64_t` | Largest number of graph nodes whose edges are encoded in one batch. 0 picks a batch whose temporary buffers take about 512 MiB. |
| `memory_type` | `raft::memory_type` | Where the index stores its arrays (the rotated vectors, the graph and the edge codes and scales): `raft::memory_type::device` (the default) or `raft::memory_type::pinned`, page-locked host memory that search reads over the PCIe bus. A pinned index takes almost no device memory, so it can hold datasets that do not fit on the GPU, at a large cost in search throughput. Building a pinned index also reads the neighbors' rotated vectors over the bus. |

## Directional index search parameters

<a id="neighbors-experimental-directional-search-params"></a>
### neighbors::experimental::directional::search_params

Parameters for directional beam search. Each call can use different values.

The search keeps a list of candidates sorted by estimated distance. Each step expands the best candidate not expanded yet: it computes that node's exact distance, which enters the top-k, and scores its neighbors from their edge codes, without reading their vectors.

```cpp
struct search_params : cuvs::neighbors::search_params {
  uint32_t beam_width;
  uint32_t rerank;
  float adaptive_gamma;
  uint32_t max_iterations;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `beam_width` | `uint32_t` | Number of best candidates that may be expanded. The search stops once the `beam_width` best candidates have all been expanded. Must be at least `k`. Larger values give higher recall and lower throughput. |
| `rerank` | `uint32_t` | Number of extra candidates kept past `beam_width`. When the search stops, the best `rerank` candidates that were not expanded get an exact distance and compete for the top-k, one vector read each. `beam_width + rerank` must be at most 1024. |
| `adaptive_gamma` | `float` | Adaptive stop rule (Adaptive Beam Search, Al-Jazzazi et al. 2025). With a value `>= 0`, the search also stops before expanding a candidate whose estimate is past the `k`-th best estimate among the other candidates by a factor of `1 + adaptive_gamma` in distance (L2), or by a relative gap of `adaptive_gamma` (inner product). Negative values turn the rule off. |
| `max_iterations` | `uint32_t` | Largest number of nodes expanded per query. 0 means no limit. |

## Directional index type

<a id="neighbors-experimental-directional-index"></a>
### neighbors::experimental::directional::index

A graph index with RaBitQ-coded edge directions, for directional beam search.

The index is self-contained: it owns a copy of the graph, a randomly rotated copy of the dataset, the rotation, and the per-edge codes. The rotation is in device memory. The other arrays are in device memory from the current device memory resource or, if the index was built or loaded with `raft::memory_type::pinned`, in pinned host memory that the search kernel reads directly; see `memory_type()`.

Per edge `u -> v` (slot `e` of row `u` of the graph) it stores:

- `edge_codes()`: the signs of the first `rq_dim()` coordinates of `R v - R u`, where `R` is the rotation. Bit `d % 32` of word `w = d / 32` is 1 if coordinate `d` is non-negative. The words of a node are stored word-major, at column `w * graph_degree() + e` of row `u`, so that consecutive edges of one word are contiguous.
- `edge_rescale()`: `1 / <x, n>`, where `n` is the unit vector along those coordinates of `R v - R u` and `x` is its code, with each bit mapped to `+-1/2`. It is 0 if those coordinates of `R v - R u` are all zero.
- `edge_mag_sq()`: `\|\|v - u\|\|^2` over all dimensions, as the bit pattern of a bfloat16.

Coordinates past `padded_dim()` are zero on both sides, so when `rq_dim() > padded_dim()` the extra bits are unused.

Only `T = float` and `T = half` with `IdxT = uint32_t` are instantiated.

```cpp
template <typename T, typename IdxT>
struct index;
```

<a id="neighbors-experimental-directional-index-index"></a>
### neighbors::experimental::directional::index::index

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

<a id="neighbors-experimental-directional-index-metric"></a>
### neighbors::experimental::directional::index::metric

Distance metric used for search.

```cpp
[[nodiscard]] constexpr inline auto metric() const noexcept -> cuvs::distance::DistanceType;
```

**Returns**

[`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype)

<a id="neighbors-experimental-directional-index-size"></a>
### neighbors::experimental::directional::index::size

Number of vectors.

```cpp
[[nodiscard]] inline auto size() const noexcept -> IdxT;
```

**Returns**

`IdxT`

<a id="neighbors-experimental-directional-index-dim"></a>
### neighbors::experimental::directional::index::dim

Dimensionality of the input vectors.

```cpp
[[nodiscard]] constexpr inline auto dim() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-experimental-directional-index-padded-dim"></a>
### neighbors::experimental::directional::index::padded_dim

Width of the rotated vectors: `dim()` rounded up to a multiple of 32.

```cpp
[[nodiscard]] inline auto padded_dim() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-experimental-directional-index-graph-degree"></a>
### neighbors::experimental::directional::index::graph_degree

Out-degree of every node of the graph.

```cpp
[[nodiscard]] inline auto graph_degree() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-experimental-directional-index-k-ranks"></a>
### neighbors::experimental::directional::index::k_ranks

See index_params::k_ranks.

```cpp
[[nodiscard]] constexpr inline auto k_ranks() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-experimental-directional-index-memory-type"></a>
### neighbors::experimental::directional::index::memory_type

Where the arrays of the index live: `raft::memory_type::device` or `raft::memory_type::pinned`.

```cpp
[[nodiscard]] constexpr inline auto memory_type() const noexcept -> raft::memory_type;
```

The views returned below are device-accessible in both cases.

**Returns**

`raft::memory_type`

<a id="neighbors-experimental-directional-index-rq-dim"></a>
### neighbors::experimental::directional::index::rq_dim

Number of rotated coordinates covered by each edge code, `8 * k_ranks()`.

```cpp
[[nodiscard]] constexpr inline auto rq_dim() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-experimental-directional-index-code-words"></a>
### neighbors::experimental::directional::index::code_words

Number of 32-bit words in each edge code, `rq_dim() / 32`.

```cpp
[[nodiscard]] constexpr inline auto code_words() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-experimental-directional-index-medoid"></a>
### neighbors::experimental::directional::index::medoid

The vector closest to the mean of the dataset: the default search entry point.

```cpp
[[nodiscard]] constexpr inline auto medoid() const noexcept -> IdxT;
```

**Returns**

`IdxT`

<a id="neighbors-experimental-directional-index-rotator"></a>
### neighbors::experimental::directional::index::rotator

The random rotation. Queries must be rotated by it before they are compared to the index.

```cpp
[[nodiscard]] inline auto rotator() const noexcept
-> cuvs::preprocessing::quantize::rabitq::rotator<float> const&;
```

**Returns**

[`cuvs::preprocessing::quantize::rabitq::rotator<float> const&`](/api-reference/cpp-api-preprocessing-quantize-rabitq#preprocessing-quantize-rabitq-rotator)

<a id="neighbors-experimental-directional-index-graph"></a>
### neighbors::experimental::directional::index::graph

Adjacency lists, `[size(), graph_degree()]`. Entries `>= size()` are not edges.

```cpp
[[nodiscard]] inline auto graph() const noexcept
-> raft::device_matrix_view<const IdxT, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<const IdxT, int64_t, raft::row_major>`

<a id="neighbors-experimental-directional-index-rotated-dataset"></a>
### neighbors::experimental::directional::index::rotated_dataset

The rotated vectors, `[size(), padded_dim()]`.

```cpp
[[nodiscard]] inline auto rotated_dataset() const noexcept
-> raft::device_matrix_view<const T, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<const T, int64_t, raft::row_major>`

<a id="neighbors-experimental-directional-index-edge-codes"></a>
### neighbors::experimental::directional::index::edge_codes

Edge sign codes, `[size(), code_words() * graph_degree()]`. See the class description.

```cpp
[[nodiscard]] inline auto edge_codes() const noexcept
-> raft::device_matrix_view<const uint32_t, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<const uint32_t, int64_t, raft::row_major>`

<a id="neighbors-experimental-directional-index-edge-rescale"></a>
### neighbors::experimental::directional::index::edge_rescale

Edge rescale factors, `[size(), graph_degree()]`. See the class description.

```cpp
[[nodiscard]] inline auto edge_rescale() const noexcept
-> raft::device_matrix_view<const half, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<const half, int64_t, raft::row_major>`

<a id="neighbors-experimental-directional-index-edge-mag-sq"></a>
### neighbors::experimental::directional::index::edge_mag_sq

Edge squared lengths as bfloat16 bit patterns, `[size(), graph_degree()]`.

```cpp
[[nodiscard]] inline auto edge_mag_sq() const noexcept
-> raft::device_matrix_view<const uint16_t, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<const uint16_t, int64_t, raft::row_major>`

## Directional index build

<a id="neighbors-experimental-directional-build"></a>
### neighbors::experimental::directional::build

Build a directional index from a CAGRA index.

```cpp
auto build(raft::resources const& res,
const index_params& params,
const cuvs::neighbors::cagra::index<float, uint32_t>& cagra_index)
-> index<float, uint32_t>;
```

The graph and the dataset are copied out of the CAGRA index, so it is not needed afterwards. The CAGRA index must hold its dataset and have graph degree 32 or 64. The metric of the CAGRA index is used.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const index_params&`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index-params) | build parameters |
| `cagra_index` | in | [`const cuvs::neighbors::cagra::index<float, uint32_t>&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index) | a CAGRA index with its dataset attached |

**Returns**

[`index<float, uint32_t>`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index)

**Additional overload:** `neighbors::experimental::directional::build`

Build a directional index from a CAGRA index over half-precision data.

```cpp
auto build(raft::resources const& res,
const index_params& params,
const cuvs::neighbors::cagra::index<half, uint32_t>& cagra_index)
-> index<half, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | [`const index_params&`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index-params) |  |
| `cagra_index` |  | [`const cuvs::neighbors::cagra::index<half, uint32_t>&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index) |  |

**Returns**

[`index<half, uint32_t>`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index)

**Additional overload:** `neighbors::experimental::directional::build`

Build a directional index from a graph and its dataset.

```cpp
auto build(raft::resources const& res,
const index_params& params,
raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
-> index<float, uint32_t>;
```

Both are copied into the index. `params.metric` is used.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const index_params&`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index-params) | build parameters |
| `graph` | in | `raft::device_matrix_view<const uint32_t, int64_t, raft::row_major>` | device matrix view, row-major `[n_rows, graph_degree]`, with graph degree 32 or 64. Entries `>= n_rows` are not edges. |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | device matrix view, row-major `[n_rows, dim]` |

**Returns**

[`index<float, uint32_t>`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index)

**Additional overload:** `neighbors::experimental::directional::build`

Build a directional index from a graph and its half-precision dataset.

```cpp
auto build(raft::resources const& res,
const index_params& params,
raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
raft::device_matrix_view<const half, int64_t, raft::row_major> dataset)
-> index<half, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | [`const index_params&`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index-params) |  |
| `graph` |  | `raft::device_matrix_view<const uint32_t, int64_t, raft::row_major>` |  |
| `dataset` |  | `raft::device_matrix_view<const half, int64_t, raft::row_major>` |  |

**Returns**

[`index<half, uint32_t>`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index)

## Directional index search

<a id="neighbors-experimental-directional-search"></a>
### neighbors::experimental::directional::search

Search a directional index for the `k` nearest neighbors of each query.

```cpp
void search(raft::resources const& res,
const search_params& params,
const index<float, uint32_t>& idx,
raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
raft::device_matrix_view<float, int64_t, raft::row_major> distances);
```

`k` is the number of columns of `neighbors`. Queries are given in the original space; the search rotates them. The returned distances are exact: squared L2 distances for `L2Expanded`, and inner products for `InnerProduct`, where larger is closer. If fewer than `k` results are found, the remaining entries hold `std::numeric_limits<uint32_t>::max()` and the worst possible distance for the metric.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const search_params&`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-search-params) | search parameters |
| `idx` | in | [`const index<float, uint32_t>&`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index) | the index |
| `queries` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | device matrix view, row-major `[n_queries, dim]` |
| `neighbors` | out | `raft::device_matrix_view<uint32_t, int64_t, raft::row_major>` | device matrix view, row-major `[n_queries, k]` |
| `distances` | out | `raft::device_matrix_view<float, int64_t, raft::row_major>` | device matrix view, row-major `[n_queries, k]` |

**Returns**

`void`

**Additional overload:** `neighbors::experimental::directional::search`

Search a directional index over half-precision data.

```cpp
void search(raft::resources const& res,
const search_params& params,
const index<half, uint32_t>& idx,
raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
raft::device_matrix_view<float, int64_t, raft::row_major> distances);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | [`const search_params&`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-search-params) |  |
| `idx` |  | [`const index<half, uint32_t>&`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index) |  |
| `queries` |  | `raft::device_matrix_view<const half, int64_t, raft::row_major>` |  |
| `neighbors` |  | `raft::device_matrix_view<uint32_t, int64_t, raft::row_major>` |  |
| `distances` |  | `raft::device_matrix_view<float, int64_t, raft::row_major>` |  |

**Returns**

`void`

## Directional index serialize

<a id="neighbors-experimental-directional-serialize"></a>
### neighbors::experimental::directional::serialize

Write the index to an output stream.

```cpp
void serialize(raft::resources const& res, std::ostream& os, const index<float, uint32_t>& idx);
```

Experimental: the serialization format may change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `os` | in | `std::ostream&` | output stream |
| `idx` | in | [`const index<float, uint32_t>&`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index) | the index |

**Returns**

`void`

**Additional overload:** `neighbors::experimental::directional::serialize`

Write a half-precision index to an output stream.

```cpp
void serialize(raft::resources const& res, std::ostream& os, const index<half, uint32_t>& idx);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `idx` |  | [`const index<half, uint32_t>&`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index) |  |

**Returns**

`void`

**Additional overload:** `neighbors::experimental::directional::serialize`

Write the index to a file.

```cpp
void serialize(raft::resources const& res,
const std::string& filename,
const index<float, uint32_t>& idx);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `filename` | in | `const std::string&` | path of the file to write |
| `idx` | in | [`const index<float, uint32_t>&`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index) | the index |

**Returns**

`void`

**Additional overload:** `neighbors::experimental::directional::serialize`

Write a half-precision index to a file.

```cpp
void serialize(raft::resources const& res,
const std::string& filename,
const index<half, uint32_t>& idx);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `idx` |  | [`const index<half, uint32_t>&`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index) |  |

**Returns**

`void`

<a id="neighbors-experimental-directional-deserialize"></a>
### neighbors::experimental::directional::deserialize

Read an index from an input stream, replacing the contents of `idx`.

```cpp
void deserialize(raft::resources const& res,
std::istream& is,
index<float, uint32_t>* idx,
raft::memory_type memory_type = raft::memory_type::device);
```

The rotation is read from the stream, so the index gives the same results on any GPU. The stream does not record where the index was stored: an index saved from device memory can be loaded into pinned host memory and the other way around.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `is` | in | `std::istream&` | input stream |
| `idx` | out | [`index<float, uint32_t>*`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index) | the index to fill |
| `memory_type` | in | `raft::memory_type` | where to store the arrays of the index: `raft::memory_type::device` or `raft::memory_type::pinned`. See index_params::memory_type.<br />Default: `raft::memory_type::device`. |

**Returns**

`void`

**Additional overload:** `neighbors::experimental::directional::deserialize`

Read a half-precision index from an input stream.

```cpp
void deserialize(raft::resources const& res,
std::istream& is,
index<half, uint32_t>* idx,
raft::memory_type memory_type = raft::memory_type::device);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `is` |  | `std::istream&` |  |
| `idx` |  | [`index<half, uint32_t>*`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index) |  |
| `memory_type` |  | `raft::memory_type` | Default: `raft::memory_type::device`. |

**Returns**

`void`

**Additional overload:** `neighbors::experimental::directional::deserialize`

Read an index from a file, replacing the contents of `idx`.

```cpp
void deserialize(raft::resources const& res,
const std::string& filename,
index<float, uint32_t>* idx,
raft::memory_type memory_type = raft::memory_type::device);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `filename` | in | `const std::string&` | path of the file to read |
| `idx` | out | [`index<float, uint32_t>*`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index) | the index to fill |
| `memory_type` | in | `raft::memory_type` | where to store the arrays of the index: `raft::memory_type::device` or `raft::memory_type::pinned`. See index_params::memory_type.<br />Default: `raft::memory_type::device`. |

**Returns**

`void`

**Additional overload:** `neighbors::experimental::directional::deserialize`

Read a half-precision index from a file.

```cpp
void deserialize(raft::resources const& res,
const std::string& filename,
index<half, uint32_t>* idx,
raft::memory_type memory_type = raft::memory_type::device);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `idx` |  | [`index<half, uint32_t>*`](/api-reference/cpp-api-neighbors-directional#neighbors-experimental-directional-index) |  |
| `memory_type` |  | `raft::memory_type` | Default: `raft::memory_type::device`. |

**Returns**

`void`
