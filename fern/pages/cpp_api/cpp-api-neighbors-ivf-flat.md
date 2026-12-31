---
slug: api-reference/cpp-api-neighbors-ivf-flat
---

# IVF Flat

_Source header: `cuvs/neighbors/ivf_flat.hpp`_

## IVF-Flat index search parameters

<a id="neighbors-ivf-flat-search-params"></a>
### neighbors::ivf_flat::search_params

IVF-Flat index search parameters

```cpp
struct search_params : cuvs::neighbors::search_params {
  uint32_t n_probes;
  std::optional<std::string> metric_udf;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `n_probes` | `uint32_t` | The number of clusters to search. |
| `metric_udf` | `std::optional<std::string>` | Custom metric UDF code. |

<a id="neighbors-ivf-flat-list-spec-make-list-extents"></a>
### neighbors::ivf_flat::list_spec::make_list_extents

Determine the extents of an array enough to hold a given amount of data.

```cpp
constexpr auto make_list_extents(SizeT n_rows) const -> list_extents;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `n_rows` |  | `SizeT` |  |

**Returns**

[`list_extents`](/api-reference/cpp-api-neighbors-ivf-pq#list-extents)

## IVF-Flat index

<a id="neighbors-ivf-flat-index"></a>
### neighbors::ivf_flat::index

IVF-flat index.

```cpp
template <typename T, typename IdxT>
struct index;
```

<a id="neighbors-ivf-flat-index-index"></a>
### neighbors::ivf_flat::index::index

Construct an empty index.

```cpp
index(raft::resources const& res);
```

Constructs an empty index. This index will either need to be trained with `build` or loaded from a saved copy with `deserialize`

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::index::index`

Construct an empty index. It needs to be trained and then populated.

```cpp
index(raft::resources const& res, const index_params& params, uint32_t dim);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | `const index_params&` |  |
| `dim` |  | `uint32_t` |  |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::index::index`

Construct an empty index. It needs to be trained and then populated.

```cpp
index(raft::resources const& res,
cuvs::distance::DistanceType metric,
uint32_t n_lists,
bool adaptive_centers,
bool conservative_memory_allocation,
uint32_t dim);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `metric` |  | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) |  |
| `n_lists` |  | `uint32_t` |  |
| `adaptive_centers` |  | `bool` |  |
| `conservative_memory_allocation` |  | `bool` |  |
| `dim` |  | `uint32_t` |  |

**Returns**

`void`

<a id="neighbors-ivf-flat-index-veclen"></a>
### neighbors::ivf_flat::index::veclen

Vectorized load/store size in elements, determines the size of interleaved data chunks.

```cpp
uint32_t veclen() const noexcept;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-flat-index-metric"></a>
### neighbors::ivf_flat::index::metric

Distance metric used for clustering.

```cpp
cuvs::distance::DistanceType metric() const noexcept;
```

**Returns**

[`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype)

<a id="neighbors-ivf-flat-index-adaptive-centers"></a>
### neighbors::ivf_flat::index::adaptive_centers

Whether `centers()` change upon extending the index (ivf_flat::extend).

```cpp
bool adaptive_centers() const noexcept;
```

**Returns**

`bool`

<a id="neighbors-ivf-flat-index-list-sizes"></a>
### neighbors::ivf_flat::index::list_sizes

Sizes of the lists (clusters) [n_lists]

```cpp
raft::device_vector_view<uint32_t, uint32_t> list_sizes() noexcept;
```

NB: This may differ from the actual list size if the shared lists have been extended by another index

**Returns**

`raft::device_vector_view<uint32_t, uint32_t>`

<a id="neighbors-ivf-flat-index-centers"></a>
### neighbors::ivf_flat::index::centers

k-means cluster centers corresponding to the lists [n_lists, dim]

```cpp
raft::device_matrix_view<float, uint32_t, raft::row_major> centers() noexcept;
```

**Returns**

`raft::device_matrix_view<float, uint32_t, raft::row_major>`

<a id="neighbors-ivf-flat-index-center-norms"></a>
### neighbors::ivf_flat::index::center_norms

(Optional) Precomputed norms of the `centers` w.r.t. the chosen distance metric [n_lists].

```cpp
std::optional<raft::device_vector_view<float, uint32_t>> center_norms() noexcept;
```

NB: this may be empty if the index is empty or if the metric does not require the center norms calculation.

**Returns**

`std::optional<raft::device_vector_view<float, uint32_t>>`

<a id="neighbors-ivf-flat-index-accum-sorted-sizes"></a>
### neighbors::ivf_flat::index::accum_sorted_sizes

Accumulated list sizes, sorted in descending order [n_lists + 1].

```cpp
auto accum_sorted_sizes() noexcept -> raft::host_vector_view<IdxT, uint32_t>;
```

The last value contains the total length of the index. The value at index zero is always zero.

That is, the content of this span is as if the `list_sizes` was sorted and then accumulated.

This span is used during search to estimate the maximum size of the workspace.

**Returns**

`raft::host_vector_view<IdxT, uint32_t>`

<a id="neighbors-ivf-flat-index-size"></a>
### neighbors::ivf_flat::index::size

Total length of the index.

```cpp
IdxT size() const noexcept;
```

**Returns**

`IdxT`

<a id="neighbors-ivf-flat-index-dim"></a>
### neighbors::ivf_flat::index::dim

Dimensionality of the data.

```cpp
uint32_t dim() const noexcept;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-flat-index-n-lists"></a>
### neighbors::ivf_flat::index::n_lists

Number of clusters/inverted lists.

```cpp
uint32_t n_lists() const noexcept;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-flat-index-inds-ptrs"></a>
### neighbors::ivf_flat::index::inds_ptrs

Pointers to the inverted lists (clusters) indices  [n_lists].

```cpp
raft::device_vector_view<IdxT*, uint32_t> inds_ptrs() noexcept;
```

**Returns**

`raft::device_vector_view<IdxT*, uint32_t>`

<a id="neighbors-ivf-flat-index-conservative-memory-allocation"></a>
### neighbors::ivf_flat::index::conservative_memory_allocation

Whether to use conservative memory allocation when extending the list (cluster) data

```cpp
bool conservative_memory_allocation() const noexcept;
```

(see index_params.conservative_memory_allocation).

**Returns**

`bool`

<a id="neighbors-ivf-flat-index-lists"></a>
### neighbors::ivf_flat::index::lists

Lists' data and indices.

```cpp
std::vector<std::shared_ptr<list_data<T, IdxT>>>& lists() noexcept;
```

**Returns**

`std::vector<std::shared_ptr<list_data<T, IdxT>>>&`

## IVF-Flat index build

<a id="neighbors-ivf-flat-build"></a>
### neighbors::ivf_flat::build

Build the index from the dataset for efficient search.

```cpp
auto build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_flat::index<float, int64_t>;
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | a device pointer to a row-major matrix [n_rows, dim] |

**Returns**

[`cuvs::neighbors::ivf_flat::index<float, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
void build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
cuvs::neighbors::ivf_flat::index<float, int64_t>& idx);
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | raft::device_matrix_view to a row-major matrix [n_rows, dim] |
| `idx` | out | [`cuvs::neighbors::ivf_flat::index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | reference to ivf_flat::index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
auto build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::device_matrix_view<const half, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_flat::index<half, int64_t>;
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | a device pointer to a row-major matrix [n_rows, dim] |

**Returns**

[`cuvs::neighbors::ivf_flat::index<half, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
void build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
cuvs::neighbors::ivf_flat::index<half, int64_t>& idx);
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | raft::device_matrix_view to a row-major matrix [n_rows, dim] |
| `idx` | out | [`cuvs::neighbors::ivf_flat::index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | reference to ivf_flat::index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
auto build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::device_matrix_view<const int8_t, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_flat::index<int8_t, int64_t>;
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::device_matrix_view<const int8_t, int64_t, raft::row_major>` | a device pointer to a row-major matrix [n_rows, dim] |

**Returns**

[`cuvs::neighbors::ivf_flat::index<int8_t, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
void build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::device_matrix_view<const int8_t, int64_t, raft::row_major> dataset,
cuvs::neighbors::ivf_flat::index<int8_t, int64_t>& idx);
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::device_matrix_view<const int8_t, int64_t, raft::row_major>` | raft::device_matrix_view to a row-major matrix [n_rows, dim] |
| `idx` | out | [`cuvs::neighbors::ivf_flat::index<int8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | reference to ivf_flat::index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
auto build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>;
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::device_matrix_view<const uint8_t, int64_t, raft::row_major>` | a device pointer to a row-major matrix [n_rows, dim] |

**Returns**

[`cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
void build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> dataset,
cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>& idx);
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::device_matrix_view<const uint8_t, int64_t, raft::row_major>` | raft::device_matrix_view to a row-major matrix [n_rows, dim] |
| `idx` | out | [`cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | reference to ivf_flat::index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
auto build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::host_matrix_view<const float, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_flat::index<float, int64_t>;
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Note, if index_params.add_data_on_build is set to true, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::host_matrix_view<const float, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, dim] |

**Returns**

[`cuvs::neighbors::ivf_flat::index<float, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
void build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
cuvs::neighbors::ivf_flat::index<float, int64_t>& idx);
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Note, if index_params.add_data_on_build is set to true, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::host_matrix_view<const float, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, dim] |
| `idx` | out | [`cuvs::neighbors::ivf_flat::index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | reference to ivf_flat::index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
auto build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::host_matrix_view<const half, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_flat::index<half, int64_t>;
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Note, if index_params.add_data_on_build is set to true, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::host_matrix_view<const half, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, dim] |

**Returns**

[`cuvs::neighbors::ivf_flat::index<half, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
void build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::host_matrix_view<const half, int64_t, raft::row_major> dataset,
cuvs::neighbors::ivf_flat::index<half, int64_t>& idx);
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Note, if index_params.add_data_on_build is set to true, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::host_matrix_view<const half, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, dim] |
| `idx` | out | [`cuvs::neighbors::ivf_flat::index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | reference to ivf_flat::index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
auto build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::host_matrix_view<const int8_t, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_flat::index<int8_t, int64_t>;
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Note, if index_params.add_data_on_build is set to true, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::host_matrix_view<const int8_t, int64_t, raft::row_major>` | a host pointer to a row-major matrix [n_rows, dim] |

**Returns**

[`cuvs::neighbors::ivf_flat::index<int8_t, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
void build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::host_matrix_view<const int8_t, int64_t, raft::row_major> dataset,
cuvs::neighbors::ivf_flat::index<int8_t, int64_t>& idx);
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Note, if index_params.add_data_on_build is set to true, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::host_matrix_view<const int8_t, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, dim] |
| `idx` | out | [`cuvs::neighbors::ivf_flat::index<int8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | reference to ivf_flat::index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
auto build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::host_matrix_view<const uint8_t, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>;
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Note, if index_params.add_data_on_build is set to true, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>` | a host pointer to a row-major matrix [n_rows, dim] |

**Returns**

[`cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::build`

Build the index from the dataset for efficient search.

```cpp
void build(raft::resources const& handle,
const cuvs::neighbors::ivf_flat::index_params& index_params,
raft::host_matrix_view<const uint8_t, int64_t, raft::row_major> dataset,
cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>& idx);
```

NB: Currently, the following distance metrics are supported:

- L2Expanded
- L2Unexpanded
- InnerProduct
- CosineExpanded

Note, if index_params.add_data_on_build is set to true, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `index_params` | in | `const cuvs::neighbors::ivf_flat::index_params&` | configure the index building |
| `dataset` | in | `raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, dim] |
| `idx` | out | [`cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | reference to ivf_flat::index |

**Returns**

`void`

## IVF-Flat index extend

<a id="neighbors-ivf-flat-extend"></a>
### neighbors::ivf_flat::extend

Build a new index containing the data of the original plus new extra vectors.

```cpp
auto extend(raft::resources const& handle,
raft::device_matrix_view<const float, int64_t, raft::row_major> new_vectors,
std::optional<raft::device_vector_view<const int64_t, int64_t>> new_indices,
const cuvs::neighbors::ivf_flat::index<float, int64_t>& idx)
-> cuvs::neighbors::ivf_flat::index<float, int64_t>;
```

Implementation note: The new data is clustered according to existing kmeans clusters, then the cluster centers are adjusted to match the newly labeled data.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | raft::device_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::device_vector_view<const int64_t, int64_t>>` | optional raft::device_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | in | [`const cuvs::neighbors::ivf_flat::index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | original index |

**Returns**

[`cuvs::neighbors::ivf_flat::index<float, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::extend`

Extend the index in-place with the new data.

```cpp
void extend(raft::resources const& handle,
raft::device_matrix_view<const float, int64_t, raft::row_major> new_vectors,
std::optional<raft::device_vector_view<const int64_t, int64_t>> new_indices,
cuvs::neighbors::ivf_flat::index<float, int64_t>* idx);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | raft::device_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::device_vector_view<const int64_t, int64_t>>` | optional raft::device_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | inout | [`cuvs::neighbors::ivf_flat::index<float, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to index, to be overwritten in-place |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::extend`

Build a new index containing the data of the original plus new extra vectors.

```cpp
auto extend(raft::resources const& handle,
raft::device_matrix_view<const half, int64_t, raft::row_major> new_vectors,
std::optional<raft::device_vector_view<const int64_t, int64_t>> new_indices,
const cuvs::neighbors::ivf_flat::index<half, int64_t>& idx)
-> cuvs::neighbors::ivf_flat::index<half, int64_t>;
```

Implementation note: The new data is clustered according to existing kmeans clusters, then the cluster centers are adjusted to match the newly labeled data.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | raft::device_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::device_vector_view<const int64_t, int64_t>>` | optional raft::device_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | in | [`const cuvs::neighbors::ivf_flat::index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | original index |

**Returns**

[`cuvs::neighbors::ivf_flat::index<half, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::extend`

Extend the index in-place with the new data.

```cpp
void extend(raft::resources const& handle,
raft::device_matrix_view<const half, int64_t, raft::row_major> new_vectors,
std::optional<raft::device_vector_view<const int64_t, int64_t>> new_indices,
cuvs::neighbors::ivf_flat::index<half, int64_t>* idx);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | raft::device_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::device_vector_view<const int64_t, int64_t>>` | optional raft::device_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | inout | [`cuvs::neighbors::ivf_flat::index<half, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to index, to be overwritten in-place |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::extend`

Build a new index containing the data of the original plus new extra vectors.

```cpp
auto extend(raft::resources const& handle,
raft::device_matrix_view<const int8_t, int64_t, raft::row_major> new_vectors,
std::optional<raft::device_vector_view<const int64_t, int64_t>> new_indices,
const cuvs::neighbors::ivf_flat::index<int8_t, int64_t>& idx)
-> cuvs::neighbors::ivf_flat::index<int8_t, int64_t>;
```

Implementation note: The new data is clustered according to existing kmeans clusters, then the cluster centers are adjusted to match the newly labeled data.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::device_matrix_view<const int8_t, int64_t, raft::row_major>` | raft::device_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::device_vector_view<const int64_t, int64_t>>` | optional raft::device_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | in | [`const cuvs::neighbors::ivf_flat::index<int8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | original index |

**Returns**

[`cuvs::neighbors::ivf_flat::index<int8_t, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::extend`

Extend the index in-place with the new data.

```cpp
void extend(raft::resources const& handle,
raft::device_matrix_view<const int8_t, int64_t, raft::row_major> new_vectors,
std::optional<raft::device_vector_view<const int64_t, int64_t>> new_indices,
cuvs::neighbors::ivf_flat::index<int8_t, int64_t>* idx);
```

Usage example:

If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::device_matrix_view<const int8_t, int64_t, raft::row_major>` | raft::device_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::device_vector_view<const int64_t, int64_t>>` | optional raft::device_vector_view to a vector of indices [n_rows]. |
| `idx` | inout | [`cuvs::neighbors::ivf_flat::index<int8_t, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to index, to be overwritten in-place |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::extend`

Build a new index containing the data of the original plus new extra vectors.

```cpp
auto extend(raft::resources const& handle,
raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> new_vectors,
std::optional<raft::device_vector_view<const int64_t, int64_t>> new_indices,
const cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>& idx)
-> cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>;
```

Implementation note: The new data is clustered according to existing kmeans clusters, then the cluster centers are adjusted to match the newly labeled data.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::device_matrix_view<const uint8_t, int64_t, raft::row_major>` | raft::device_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::device_vector_view<const int64_t, int64_t>>` | optional raft::device_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | in | [`const cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | original index |

**Returns**

[`cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::extend`

Extend the index in-place with the new data.

```cpp
void extend(raft::resources const& handle,
raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> new_vectors,
std::optional<raft::device_vector_view<const int64_t, int64_t>> new_indices,
cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>* idx);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::device_matrix_view<const uint8_t, int64_t, raft::row_major>` | raft::device_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::device_vector_view<const int64_t, int64_t>>` | optional raft::device_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | inout | [`cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to index, to be overwritten in-place |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::extend`

Build a new index containing the data of the original plus new extra vectors.

```cpp
auto extend(raft::resources const& handle,
raft::host_matrix_view<const float, int64_t, raft::row_major> new_vectors,
std::optional<raft::host_vector_view<const int64_t, int64_t>> new_indices,
const cuvs::neighbors::ivf_flat::index<float, int64_t>& idx)
-> cuvs::neighbors::ivf_flat::index<float, int64_t>;
```

Note, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Implementation note: The new data is clustered according to existing kmeans clusters, then the cluster centers are adjusted to match the newly labeled data.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::host_matrix_view<const float, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::host_vector_view<const int64_t, int64_t>>` | optional raft::host_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | in | [`const cuvs::neighbors::ivf_flat::index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | original index |

**Returns**

[`cuvs::neighbors::ivf_flat::index<float, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::extend`

Extend the index in-place with the new data.

```cpp
void extend(raft::resources const& handle,
raft::host_matrix_view<const float, int64_t, raft::row_major> new_vectors,
std::optional<raft::host_vector_view<const int64_t, int64_t>> new_indices,
cuvs::neighbors::ivf_flat::index<float, int64_t>* idx);
```

Note, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::host_matrix_view<const float, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::host_vector_view<const int64_t, int64_t>>` | optional raft::host_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | inout | [`cuvs::neighbors::ivf_flat::index<float, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to index, to be overwritten in-place |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::extend`

Build a new index containing the data of the original plus new extra vectors.

```cpp
auto extend(raft::resources const& handle,
raft::host_matrix_view<const half, int64_t, raft::row_major> new_vectors,
std::optional<raft::host_vector_view<const int64_t, int64_t>> new_indices,
const cuvs::neighbors::ivf_flat::index<half, int64_t>& idx)
-> cuvs::neighbors::ivf_flat::index<half, int64_t>;
```

Note, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Implementation note: The new data is clustered according to existing kmeans clusters, then the cluster centers are adjusted to match the newly labeled data.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::host_matrix_view<const half, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::host_vector_view<const int64_t, int64_t>>` | optional raft::host_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | in | [`const cuvs::neighbors::ivf_flat::index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | original index |

**Returns**

[`cuvs::neighbors::ivf_flat::index<half, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::extend`

Extend the index in-place with the new data.

```cpp
void extend(raft::resources const& handle,
raft::host_matrix_view<const half, int64_t, raft::row_major> new_vectors,
std::optional<raft::host_vector_view<const int64_t, int64_t>> new_indices,
cuvs::neighbors::ivf_flat::index<half, int64_t>* idx);
```

Note, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::host_matrix_view<const half, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::host_vector_view<const int64_t, int64_t>>` | optional raft::host_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | inout | [`cuvs::neighbors::ivf_flat::index<half, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to index, to be overwritten in-place |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::extend`

Build a new index containing the data of the original plus new extra vectors.

```cpp
auto extend(raft::resources const& handle,
raft::host_matrix_view<const int8_t, int64_t, raft::row_major> new_vectors,
std::optional<raft::host_vector_view<const int64_t, int64_t>> new_indices,
const cuvs::neighbors::ivf_flat::index<int8_t, int64_t>& idx)
-> cuvs::neighbors::ivf_flat::index<int8_t, int64_t>;
```

Note, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Implementation note: The new data is clustered according to existing kmeans clusters, then the cluster centers are adjusted to match the newly labeled data.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::host_matrix_view<const int8_t, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::host_vector_view<const int64_t, int64_t>>` | optional raft::host_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | in | [`const cuvs::neighbors::ivf_flat::index<int8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | original index |

**Returns**

[`cuvs::neighbors::ivf_flat::index<int8_t, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::extend`

Extend the index in-place with the new data.

```cpp
void extend(raft::resources const& handle,
raft::host_matrix_view<const int8_t, int64_t, raft::row_major> new_vectors,
std::optional<raft::host_vector_view<const int64_t, int64_t>> new_indices,
cuvs::neighbors::ivf_flat::index<int8_t, int64_t>* idx);
```

Note, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::host_matrix_view<const int8_t, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::host_vector_view<const int64_t, int64_t>>` | optional raft::host_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | inout | [`cuvs::neighbors::ivf_flat::index<int8_t, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to index, to be overwritten in-place |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::extend`

Build a new index containing the data of the original plus new extra vectors.

```cpp
auto extend(raft::resources const& handle,
raft::host_matrix_view<const uint8_t, int64_t, raft::row_major> new_vectors,
std::optional<raft::host_vector_view<const int64_t, int64_t>> new_indices,
const cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>& idx)
-> cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>;
```

Note, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Implementation note: The new data is clustered according to existing kmeans clusters, then the cluster centers are adjusted to match the newly labeled data.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::host_vector_view<const int64_t, int64_t>>` | optional raft::host_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | in | [`const cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | original index |

**Returns**

[`cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index)

**Additional overload:** `neighbors::ivf_flat::extend`

Extend the index in-place with the new data.

```cpp
void extend(raft::resources const& handle,
raft::host_matrix_view<const uint8_t, int64_t, raft::row_major> new_vectors,
std::optional<raft::host_vector_view<const int64_t, int64_t>> new_indices,
cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>* idx);
```

Note, the user can set a stream pool in the input raft::resource with at least one stream to enable kernel and copy overlapping.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` |  |
| `new_vectors` | in | `raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>` | raft::host_matrix_view to a row-major matrix [n_rows, index.dim()] |
| `new_indices` | in | `std::optional<raft::host_vector_view<const int64_t, int64_t>>` | optional raft::host_vector_view to a vector of indices [n_rows]. If the original index is empty (`orig_index.size() == 0`), you can pass `std::nullopt` here to imply a continuous range `[0...n_rows)`. |
| `idx` | inout | [`cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to index, to be overwritten in-place |

**Returns**

`void`

## IVF-Flat index range search

<a id="neighbors-ivf-flat-range-search-params"></a>
### neighbors::ivf_flat::range_search_params

Parameters of an IVF-Flat range search.

```cpp
struct range_search_params : cuvs::neighbors::search_params {
  int64_t capacity_hint;
  raft::device_vector_view<const float, int64_t> probe_list_spreads;
  int64_t max_k;
  cuvs::neighbors::range_select select;
  raft::device_vector_view<int64_t, int64_t> total_neighbors;
  raft::device_vector_view<cuvs::neighbors::range_status, int64_t> query_status;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `capacity_hint` | `int64_t` | Owning overloads only: pairs reserved for the first pass (0: 65536 per query, at least 2^16, at most what one call can stage with its output slots: the free workspace, less 25 bytes per query and 3088, over 52 bytes per pair, 76 with `range_select::best`). It does not change the result: queries whose rows do not fit are searched again with exactly the space they need. The owning form's workspace: see the owning `range_search`. |
| `probe_list_spreads` | `raft::device_vector_view<const float, int64_t>` | The per-list spreads of a cap-rule calibration (`range_calibration::list_spreads`, one per list of the index), on the device: the probe margins are then cap-rule margins (see "Probe margins" in `cuvs/neighbors/range_search.hpp`). Empty (the default): gap-rule margins. A calibration whose `rule` is `range_probe_rule::cap` must be searched with its spreads. |
| `max_k` | `int64_t` | At most `max_k` pairs per query (0, the default: no cap). See "Result cap" in `cuvs/neighbors/range_search.hpp`: a query with more pairs gets a row of `max_k` of them (see `select`) and the status `range_status::truncated`. IVF-Flat still scans every probed row (the cap saves staging and output, not distance computations), so its counts stay exact. |
| `select` | [`cuvs::neighbors::range_select`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-select) | Which pairs a capped row holds (see `cuvs::neighbors::range_select`): any `max_k` (the<br />default), or the `max_k` best, sorted from the best (every row is then sorted that way, also without a cap). With `best`, a call stages all of its pairs, so that it can rank them. |
| `total_neighbors` | `raft::device_vector_view<int64_t, int64_t>` | Optional output (empty, the default: none): the number of in-range pairs of every query [n_queries], on the device, exact (also for truncated rows). The view must outlive the call; both the caller-owned and the owning forms fill it. |
| `query_status` | [`raft::device_vector_view<cuvs::neighbors::range_status, int64_t>`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-status) | Optional output of the owning form (empty, the default: none): the status of every query [n_queries], on the device: `complete`, or `truncated` under a cap (see "Owning output" in `cuvs/neighbors/range_search.hpp`). The view must outlive the call. The caller-owned form takes its statuses as an argument, and rejects this field. |

## IVF-Flat range search calibration

<a id="neighbors-ivf-flat-calibrate-range"></a>
### neighbors::ivf_flat::calibrate_range

Calibrates the probe margins of an index from tuning queries and their ground truth.

```cpp
auto calibrate_range(raft::resources const& handle,
const cuvs::neighbors::range_calibration_params& params,
const index<float, int64_t>& index,
raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
raft::device_vector_view<const int64_t, int64_t> gt_offsets,
raft::device_vector_view<const int64_t, int64_t> gt_indices,
raft::device_vector_view<const float, int64_t> gt_distances)
-> cuvs::neighbors::range_calibration;
```

The ground truth is a CSR matrix of the true neighbors of every tuning query (dataset indices and distances), at a radius at least as loose as the loosest calibration radius; neighbors that are not in the index are ignored. Indexes with adaptive centers are rejected: their centroids move on `extend`, which would invalidate the margins.

Memory: the device workspace (`raft::resource::get_workspace_resource`) the calibration takes does not grow with the number of ground-truth pairs. It walks the tuning queries in chunks whose pairs fit half of the workspace still free, at up to 40 B per pair (the pair's list, found by sorting the chunk's indices against the index's lists, its distance and gaps), besides buffers of the queries (centroid scores of up to 1024 queries at a time, the fp32 queries); a query with more pairs than a chunk holds is processed alone in several chunks. The ground truth itself may stay in device-accessible host memory (pinned or managed, e.g. when it does not fit on the device next to the index): the views below may point to it, and every chunk is read from it in place. The result does not depend on the workspace size. Host memory: 8 B per tuning query, and 4 B per tuning query, calibration point and probe rule (the per-query margins); none per pair.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::range_calibration_params&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration-params) | calibration parameters |
| `index` | in | [`const index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | the index |
| `queries` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | tuning queries [n_queries, index.dim()] |
| `gt_offsets` | in | `raft::device_vector_view<const int64_t, int64_t>` | ground-truth CSR row offsets [n_queries + 1], on the device or in device-accessible host memory |
| `gt_indices` | in | `raft::device_vector_view<const int64_t, int64_t>` | ground-truth dataset indices, on the device or in device-accessible host memory |
| `gt_distances` | in | `raft::device_vector_view<const float, int64_t>` | ground-truth distances (same size as gt_indices), on the device or in device-accessible host memory |

**Returns**

[`cuvs::neighbors::range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

**Additional overload:** `neighbors::ivf_flat::calibrate_range`

Calibrates the probe margins from tuning queries and their ground truth: half-precision data and queries.

```cpp
auto calibrate_range(raft::resources const& handle,
const cuvs::neighbors::range_calibration_params& params,
const index<half, int64_t>& index,
raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
raft::device_vector_view<const int64_t, int64_t> gt_offsets,
raft::device_vector_view<const int64_t, int64_t> gt_indices,
raft::device_vector_view<const float, int64_t> gt_distances)
-> cuvs::neighbors::range_calibration;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::range_calibration_params&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration-params) |  |
| `index` |  | [`const index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) |  |
| `queries` |  | `raft::device_matrix_view<const half, int64_t, raft::row_major>` |  |
| `gt_offsets` |  | `raft::device_vector_view<const int64_t, int64_t>` |  |
| `gt_indices` |  | `raft::device_vector_view<const int64_t, int64_t>` |  |
| `gt_distances` |  | `raft::device_vector_view<const float, int64_t>` |  |

**Returns**

[`cuvs::neighbors::range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

**Additional overload:** `neighbors::ivf_flat::calibrate_range`

Calibrates the probe margins from tuning queries and their ground truth: half-precision data, fp32 queries.

```cpp
auto calibrate_range(raft::resources const& handle,
const cuvs::neighbors::range_calibration_params& params,
const index<half, int64_t>& index,
raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
raft::device_vector_view<const int64_t, int64_t> gt_offsets,
raft::device_vector_view<const int64_t, int64_t> gt_indices,
raft::device_vector_view<const float, int64_t> gt_distances)
-> cuvs::neighbors::range_calibration;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::range_calibration_params&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration-params) |  |
| `index` |  | [`const index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) |  |
| `queries` |  | `raft::device_matrix_view<const float, int64_t, raft::row_major>` |  |
| `gt_offsets` |  | `raft::device_vector_view<const int64_t, int64_t>` |  |
| `gt_indices` |  | `raft::device_vector_view<const int64_t, int64_t>` |  |
| `gt_distances` |  | `raft::device_vector_view<const float, int64_t>` |  |

**Returns**

[`cuvs::neighbors::range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

**Additional overload:** `neighbors::ivf_flat::calibrate_range`

Calibrates the probe margins from tuning queries and their ground truth: int8 data.

```cpp
auto calibrate_range(raft::resources const& handle,
const cuvs::neighbors::range_calibration_params& params,
const index<int8_t, int64_t>& index,
raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries,
raft::device_vector_view<const int64_t, int64_t> gt_offsets,
raft::device_vector_view<const int64_t, int64_t> gt_indices,
raft::device_vector_view<const float, int64_t> gt_distances)
-> cuvs::neighbors::range_calibration;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::range_calibration_params&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration-params) |  |
| `index` |  | [`const index<int8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) |  |
| `queries` |  | `raft::device_matrix_view<const int8_t, int64_t, raft::row_major>` |  |
| `gt_offsets` |  | `raft::device_vector_view<const int64_t, int64_t>` |  |
| `gt_indices` |  | `raft::device_vector_view<const int64_t, int64_t>` |  |
| `gt_distances` |  | `raft::device_vector_view<const float, int64_t>` |  |

**Returns**

[`cuvs::neighbors::range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

**Additional overload:** `neighbors::ivf_flat::calibrate_range`

Calibrates the probe margins from tuning queries and their ground truth: uint8 data.

```cpp
auto calibrate_range(raft::resources const& handle,
const cuvs::neighbors::range_calibration_params& params,
const index<uint8_t, int64_t>& index,
raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries,
raft::device_vector_view<const int64_t, int64_t> gt_offsets,
raft::device_vector_view<const int64_t, int64_t> gt_indices,
raft::device_vector_view<const float, int64_t> gt_distances)
-> cuvs::neighbors::range_calibration;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::range_calibration_params&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration-params) |  |
| `index` |  | [`const index<uint8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) |  |
| `queries` |  | `raft::device_matrix_view<const uint8_t, int64_t, raft::row_major>` |  |
| `gt_offsets` |  | `raft::device_vector_view<const int64_t, int64_t>` |  |
| `gt_indices` |  | `raft::device_vector_view<const int64_t, int64_t>` |  |
| `gt_distances` |  | `raft::device_vector_view<const float, int64_t>` |  |

**Returns**

[`cuvs::neighbors::range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

**Additional overload:** `neighbors::ivf_flat::calibrate_range`

Calibrates the probe margins of an index from tuning queries alone.

```cpp
auto calibrate_range(raft::resources const& handle,
const cuvs::neighbors::range_calibration_params& params,
const index<float, int64_t>& index,
raft::device_matrix_view<const float, int64_t, raft::row_major> queries)
-> cuvs::neighbors::range_calibration;
```

The ground truth is an exact range search of every list at the loosest calibration radius, held on the device (12 B per pair) during the calibration; with more pairs than fit next to the index, pass a ground truth in host memory to the overload above instead.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::range_calibration_params&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration-params) | calibration parameters |
| `index` | in | [`const index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | the index |
| `queries` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | tuning queries [n_queries, index.dim()] |

**Returns**

[`cuvs::neighbors::range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

**Additional overload:** `neighbors::ivf_flat::calibrate_range`

Calibrates the probe margins from tuning queries alone: half-precision data and queries.

```cpp
auto calibrate_range(raft::resources const& handle,
const cuvs::neighbors::range_calibration_params& params,
const index<half, int64_t>& index,
raft::device_matrix_view<const half, int64_t, raft::row_major> queries)
-> cuvs::neighbors::range_calibration;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::range_calibration_params&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration-params) |  |
| `index` |  | [`const index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) |  |
| `queries` |  | `raft::device_matrix_view<const half, int64_t, raft::row_major>` |  |

**Returns**

[`cuvs::neighbors::range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

**Additional overload:** `neighbors::ivf_flat::calibrate_range`

Calibrates the probe margins from tuning queries alone: half-precision data, fp32 queries.

```cpp
auto calibrate_range(raft::resources const& handle,
const cuvs::neighbors::range_calibration_params& params,
const index<half, int64_t>& index,
raft::device_matrix_view<const float, int64_t, raft::row_major> queries)
-> cuvs::neighbors::range_calibration;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::range_calibration_params&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration-params) |  |
| `index` |  | [`const index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) |  |
| `queries` |  | `raft::device_matrix_view<const float, int64_t, raft::row_major>` |  |

**Returns**

[`cuvs::neighbors::range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

**Additional overload:** `neighbors::ivf_flat::calibrate_range`

Calibrates the probe margins from tuning queries alone: int8 data.

```cpp
auto calibrate_range(raft::resources const& handle,
const cuvs::neighbors::range_calibration_params& params,
const index<int8_t, int64_t>& index,
raft::device_matrix_view<const int8_t, int64_t, raft::row_major> queries)
-> cuvs::neighbors::range_calibration;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::range_calibration_params&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration-params) |  |
| `index` |  | [`const index<int8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) |  |
| `queries` |  | `raft::device_matrix_view<const int8_t, int64_t, raft::row_major>` |  |

**Returns**

[`cuvs::neighbors::range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

**Additional overload:** `neighbors::ivf_flat::calibrate_range`

Calibrates the probe margins from tuning queries alone: uint8 data.

```cpp
auto calibrate_range(raft::resources const& handle,
const cuvs::neighbors::range_calibration_params& params,
const index<uint8_t, int64_t>& index,
raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> queries)
-> cuvs::neighbors::range_calibration;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::range_calibration_params&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration-params) |  |
| `index` |  | [`const index<uint8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) |  |
| `queries` |  | `raft::device_matrix_view<const uint8_t, int64_t, raft::row_major>` |  |

**Returns**

[`cuvs::neighbors::range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

<a id="neighbors-ivf-flat-is-calibration-of"></a>
### neighbors::ivf_flat::is_calibration_of

Whether a calibration was computed for this index (same metric, number of lists, dimension and centroids), or applies to any index (a uniform margin).

```cpp
bool is_calibration_of(raft::resources const& handle,
const cuvs::neighbors::range_calibration& calibration,
const index<float, int64_t>& index);
```

Compares a checksum of the centroids, computed on the device: it synchronizes with the host.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft resources |
| `calibration` | in | [`const cuvs::neighbors::range_calibration&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration) | a calibration |
| `index` | in | [`const index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | the index |

**Returns**

`bool`

**Additional overload:** `neighbors::ivf_flat::is_calibration_of`

Whether a calibration was computed for this index (see the float overload).

```cpp
bool is_calibration_of(raft::resources const& handle,
const cuvs::neighbors::range_calibration& calibration,
const index<half, int64_t>& index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `calibration` |  | [`const cuvs::neighbors::range_calibration&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration) |  |
| `index` |  | [`const index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) |  |

**Returns**

`bool`

**Additional overload:** `neighbors::ivf_flat::is_calibration_of`

Whether a calibration was computed for this index (see the float overload).

```cpp
bool is_calibration_of(raft::resources const& handle,
const cuvs::neighbors::range_calibration& calibration,
const index<int8_t, int64_t>& index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `calibration` |  | [`const cuvs::neighbors::range_calibration&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration) |  |
| `index` |  | [`const index<int8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) |  |

**Returns**

`bool`

**Additional overload:** `neighbors::ivf_flat::is_calibration_of`

Whether a calibration was computed for this index (see the float overload).

```cpp
bool is_calibration_of(raft::resources const& handle,
const cuvs::neighbors::range_calibration& calibration,
const index<uint8_t, int64_t>& index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `calibration` |  | [`const cuvs::neighbors::range_calibration&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration) |  |
| `index` |  | [`const index<uint8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) |  |

**Returns**

`bool`

## IVF-Flat index serialize

<a id="neighbors-ivf-flat-serialize"></a>
### neighbors::ivf_flat::serialize

Save the index to file.

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::ivf_flat::index<float, int64_t>& index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | [`const cuvs::neighbors::ivf_flat::index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

<a id="neighbors-ivf-flat-deserialize"></a>
### neighbors::ivf_flat::deserialize

Load index from file.

```cpp
void deserialize(raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::ivf_flat::index<float, int64_t>* index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the name of the file that stores the index |
| `index` | in | [`cuvs::neighbors::ivf_flat::index<float, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::serialize`

Write the index to an output stream

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::ivf_flat::index<float, int64_t>& index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | [`const cuvs::neighbors::ivf_flat::index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::deserialize`

Load index from input stream

```cpp
void deserialize(raft::resources const& handle,
std::istream& is,
cuvs::neighbors::ivf_flat::index<float, int64_t>* index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `is` | in | `std::istream&` | input stream |
| `index` | in | [`cuvs::neighbors::ivf_flat::index<float, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::serialize`

Save the index to file.

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::ivf_flat::index<half, int64_t>& index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | [`const cuvs::neighbors::ivf_flat::index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::deserialize`

Load index from file.

```cpp
void deserialize(raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::ivf_flat::index<half, int64_t>* index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the name of the file that stores the index |
| `index` | in | [`cuvs::neighbors::ivf_flat::index<half, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::serialize`

Write the index to an output stream

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::ivf_flat::index<half, int64_t>& index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | [`const cuvs::neighbors::ivf_flat::index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::deserialize`

Load index from input stream

```cpp
void deserialize(raft::resources const& handle,
std::istream& is,
cuvs::neighbors::ivf_flat::index<half, int64_t>* index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `is` | in | `std::istream&` | input stream |
| `index` | in | [`cuvs::neighbors::ivf_flat::index<half, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::serialize`

Save the index to file.

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::ivf_flat::index<int8_t, int64_t>& index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | [`const cuvs::neighbors::ivf_flat::index<int8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::deserialize`

Load index from file.

```cpp
void deserialize(raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::ivf_flat::index<int8_t, int64_t>* index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the name of the file that stores the index |
| `index` | in | [`cuvs::neighbors::ivf_flat::index<int8_t, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::serialize`

Write the index to an output stream

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::ivf_flat::index<int8_t, int64_t>& index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | [`const cuvs::neighbors::ivf_flat::index<int8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::deserialize`

Load index from input stream

```cpp
void deserialize(raft::resources const& handle,
std::istream& is,
cuvs::neighbors::ivf_flat::index<int8_t, int64_t>* index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `is` | in | `std::istream&` | input stream |
| `index` | in | [`cuvs::neighbors::ivf_flat::index<int8_t, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::serialize`

Save the index to file.

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>& index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | [`const cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::deserialize`

Load index from file.

```cpp
void deserialize(raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>* index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the name of the file that stores the index |
| `index` | in | [`cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::serialize`

Write the index to an output stream

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>& index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | [`const cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::deserialize`

Load index from input stream

```cpp
void deserialize(raft::resources const& handle,
std::istream& is,
cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>* index);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `is` | in | `std::istream&` | input stream |
| `index` | in | [`cuvs::neighbors::ivf_flat::index<uint8_t, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | IVF-Flat index |

**Returns**

`void`

## Helper functions for IVF Flat

<a id="neighbors-ivf-flat-helpers-codepacker-pack"></a>
### neighbors::ivf_flat::helpers::codepacker::pack

Write flat codes into an existing list by the given offset.

```cpp
void pack(raft::resources const& res,
raft::device_matrix_view<const float, uint32_t, raft::row_major> codes,
uint32_t veclen,
uint32_t offset,
raft::device_mdspan<float,
typename list_spec<uint32_t, float, int64_t>::list_extents,
raft::row_major> list_data);
```

NB: no memory allocation happens here; the list must fit the data (offset + n_vec).

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` |  |
| `codes` | in | `raft::device_matrix_view<const float, uint32_t, raft::row_major>` | flat codes [n_vec, dim] |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | how many records to skip before writing the data into the list |
| `list_data` | inout | [`raft::device_mdspan<float, typename list_spec<uint32_t, float, int64_t>::list_extents, raft::row_major>`](/api-reference/cpp-api-neighbors-ivf-pq#list-extents) | block to write into |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::codepacker::pack`

Write flat codes into an existing list by the given offset.

```cpp
void pack(raft::resources const& res,
raft::device_matrix_view<const half, uint32_t, raft::row_major> codes,
uint32_t veclen,
uint32_t offset,
raft::device_mdspan<half,
typename list_spec<uint32_t, half, int64_t>::list_extents,
raft::row_major> list_data);
```

NB: no memory allocation happens here; the list must fit the data (offset + n_vec).

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` |  |
| `codes` | in | `raft::device_matrix_view<const half, uint32_t, raft::row_major>` | flat codes [n_vec, dim] |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | how many records to skip before writing the data into the list |
| `list_data` | inout | [`raft::device_mdspan<half, typename list_spec<uint32_t, half, int64_t>::list_extents, raft::row_major>`](/api-reference/cpp-api-neighbors-ivf-pq#list-extents) | block to write into |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::codepacker::pack`

Write flat codes into an existing list by the given offset.

```cpp
void pack(raft::resources const& res,
raft::device_matrix_view<const int8_t, uint32_t, raft::row_major> codes,
uint32_t veclen,
uint32_t offset,
raft::device_mdspan<int8_t,
typename list_spec<uint32_t, int8_t, int64_t>::list_extents,
raft::row_major> list_data);
```

NB: no memory allocation happens here; the list must fit the data (offset + n_vec).

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` |  |
| `codes` | in | `raft::device_matrix_view<const int8_t, uint32_t, raft::row_major>` | flat codes [n_vec, dim] |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | how many records to skip before writing the data into the list |
| `list_data` | inout | [`raft::device_mdspan<int8_t, typename list_spec<uint32_t, int8_t, int64_t>::list_extents, raft::row_major>`](/api-reference/cpp-api-neighbors-ivf-pq#list-extents) | block to write into |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::codepacker::pack`

Write flat codes into an existing list by the given offset.

```cpp
void pack(raft::resources const& res,
raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> codes,
uint32_t veclen,
uint32_t offset,
raft::device_mdspan<uint8_t,
typename list_spec<uint32_t, uint8_t, int64_t>::list_extents,
raft::row_major> list_data);
```

NB: no memory allocation happens here; the list must fit the data (offset + n_vec).

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` |  |
| `codes` | in | `raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major>` | flat codes [n_vec, dim] |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | how many records to skip before writing the data into the list |
| `list_data` | inout | [`raft::device_mdspan<uint8_t, typename list_spec<uint32_t, uint8_t, int64_t>::list_extents, raft::row_major>`](/api-reference/cpp-api-neighbors-ivf-pq#list-extents) | block to write into |

**Returns**

`void`

<a id="neighbors-ivf-flat-helpers-codepacker-unpack"></a>
### neighbors::ivf_flat::helpers::codepacker::unpack

Unpack `n_take` consecutive records of a single list (cluster) in the compressed index starting at given `offset`.

```cpp
void unpack(raft::resources const& res,
raft::device_mdspan<const float,
typename list_spec<uint32_t, float, int64_t>::list_extents,
raft::row_major> list_data,
uint32_t veclen,
uint32_t offset,
raft::device_matrix_view<float, uint32_t, raft::row_major> codes);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `list_data` | in | [`raft::device_mdspan<const float, typename list_spec<uint32_t, float, int64_t>::list_extents, raft::row_major>`](/api-reference/cpp-api-neighbors-ivf-pq#list-extents) | block to read from |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | How many records in the list to skip. |
| `codes` | inout | `raft::device_matrix_view<float, uint32_t, raft::row_major>` | the destination buffer [n_take, index.dim()]. The length `n_take` defines how many records to unpack, it must be &lt;= the list size. |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::codepacker::unpack`

Unpack `n_take` consecutive records of a single list (cluster) in the compressed index starting at given `offset`.

```cpp
void unpack(raft::resources const& res,
raft::device_mdspan<const half,
typename list_spec<uint32_t, half, int64_t>::list_extents,
raft::row_major> list_data,
uint32_t veclen,
uint32_t offset,
raft::device_matrix_view<half, uint32_t, raft::row_major> codes);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `list_data` | in | [`raft::device_mdspan<const half, typename list_spec<uint32_t, half, int64_t>::list_extents, raft::row_major>`](/api-reference/cpp-api-neighbors-ivf-pq#list-extents) | block to read from |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | How many records in the list to skip. |
| `codes` | inout | `raft::device_matrix_view<half, uint32_t, raft::row_major>` | the destination buffer [n_take, index.dim()]. The length `n_take` defines how many records to unpack, it must be &lt;= the list size. |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::codepacker::unpack`

Unpack `n_take` consecutive records of a single list (cluster) in the compressed index starting at given `offset`.

```cpp
void unpack(raft::resources const& res,
raft::device_mdspan<const int8_t,
typename list_spec<uint32_t, int8_t, int64_t>::list_extents,
raft::row_major> list_data,
uint32_t veclen,
uint32_t offset,
raft::device_matrix_view<int8_t, uint32_t, raft::row_major> codes);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `list_data` | in | [`raft::device_mdspan<const int8_t, typename list_spec<uint32_t, int8_t, int64_t>::list_extents, raft::row_major>`](/api-reference/cpp-api-neighbors-ivf-pq#list-extents) | block to read from |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | How many records in the list to skip. |
| `codes` | inout | `raft::device_matrix_view<int8_t, uint32_t, raft::row_major>` | the destination buffer [n_take, index.dim()]. The length `n_take` defines how many records to unpack, it must be &lt;= the list size. |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::codepacker::unpack`

Unpack `n_take` consecutive records of a single list (cluster) in the compressed index starting at given `offset`.

```cpp
void unpack(raft::resources const& res,
raft::device_mdspan<const uint8_t,
typename list_spec<uint32_t, uint8_t, int64_t>::list_extents,
raft::row_major> list_data,
uint32_t veclen,
uint32_t offset,
raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> codes);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `list_data` | in | [`raft::device_mdspan<const uint8_t, typename list_spec<uint32_t, uint8_t, int64_t>::list_extents, raft::row_major>`](/api-reference/cpp-api-neighbors-ivf-pq#list-extents) | block to read from |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | How many records in the list to skip. |
| `codes` | inout | `raft::device_matrix_view<uint8_t, uint32_t, raft::row_major>` | the destination buffer [n_take, index.dim()]. The length `n_take` defines how many records to unpack, it must be &lt;= the list size. |

**Returns**

`void`

<a id="neighbors-ivf-flat-helpers-codepacker-pack-1"></a>
### neighbors::ivf_flat::helpers::codepacker::pack_1

Write one flat code into a block by the given offset. The offset indicates the id of the record

```cpp
void pack_1(const float* flat_code, float* block, uint32_t dim, uint32_t veclen, uint32_t offset);
```

in the list. This function interleaves the code and is intended to later copy the interleaved codes over to the IVF list on device. NB: no memory allocation happens here; the block must fit the record (offset + 1).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `flat_code` | in | `const float*` | input flat code |
| `block` | out | `float*` | block of memory to write interleaved codes to |
| `dim` | in | `uint32_t` | dimension of the flat code |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | how many records to skip before writing the data into the list |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::codepacker::pack_1`

Write one flat code into a block by the given offset. The offset indicates the id of the record

```cpp
void pack_1(const half* flat_code, half* block, uint32_t dim, uint32_t veclen, uint32_t offset);
```

in the list. This function interleaves the code and is intended to later copy the interleaved codes over to the IVF list on device. NB: no memory allocation happens here; the block must fit the record (offset + 1).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `flat_code` | in | `const half*` | input flat code |
| `block` | out | `half*` | block of memory to write interleaved codes to |
| `dim` | in | `uint32_t` | dimension of the flat code |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | how many records to skip before writing the data into the list |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::codepacker::pack_1`

Write one flat code into a block by the given offset. The offset indicates the id of the record

```cpp
void pack_1(const int8_t* flat_code, int8_t* block, uint32_t dim, uint32_t veclen, uint32_t offset);
```

in the list. This function interleaves the code and is intended to later copy the interleaved codes over to the IVF list on device. NB: no memory allocation happens here; the block must fit the record (offset + 1).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `flat_code` | in | `const int8_t*` | input flat code |
| `block` | out | `int8_t*` | block of memory to write interleaved codes to |
| `dim` | in | `uint32_t` | dimension of the flat code |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | how many records to skip before writing the data into the list |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::codepacker::pack_1`

Write one flat code into a block by the given offset. The offset indicates the id of the record

```cpp
void pack_1(
const uint8_t* flat_code, uint8_t* block, uint32_t dim, uint32_t veclen, uint32_t offset);
```

in the list. This function interleaves the code and is intended to later copy the interleaved codes over to the IVF list on device. NB: no memory allocation happens here; the block must fit the record (offset + 1).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `flat_code` | in | `const uint8_t*` | input flat code |
| `block` | out | `uint8_t*` | block of memory to write interleaved codes to |
| `dim` | in | `uint32_t` | dimension of the flat code |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | how many records to skip before writing the data into the list |

**Returns**

`void`

<a id="neighbors-ivf-flat-helpers-codepacker-unpack-1"></a>
### neighbors::ivf_flat::helpers::codepacker::unpack_1

Unpack 1 record of a single list (cluster) in the index to fetch the flat code. The offset

```cpp
void unpack_1(const float* block, float* flat_code, uint32_t dim, uint32_t veclen, uint32_t offset);
```

indicates the id of the record. This function fetches one flat code from an interleaved code.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `block` | in | `const float*` | interleaved block. The block can be thought of as the whole inverted list in interleaved format. |
| `flat_code` | out | `float*` | output flat code |
| `dim` | in | `uint32_t` | dimension of the flat code |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | fetch the flat code by the given offset |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::codepacker::unpack_1`

Unpack 1 record of a single list (cluster) in the index to fetch the flat code. The offset

```cpp
void unpack_1(const half* block, half* flat_code, uint32_t dim, uint32_t veclen, uint32_t offset);
```

indicates the id of the record. This function fetches one flat code from an interleaved code.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `block` | in | `const half*` | interleaved block. The block can be thought of as the whole inverted list in interleaved format. |
| `flat_code` | out | `half*` | output flat code |
| `dim` | in | `uint32_t` | dimension of the flat code |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | fetch the flat code by the given offset |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::codepacker::unpack_1`

Unpack 1 record of a single list (cluster) in the index to fetch the flat code. The offset

```cpp
void unpack_1(
const int8_t* block, int8_t* flat_code, uint32_t dim, uint32_t veclen, uint32_t offset);
```

indicates the id of the record. This function fetches one flat code from an interleaved code.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `block` | in | `const int8_t*` | interleaved block. The block can be thought of as the whole inverted list in interleaved format. |
| `flat_code` | out | `int8_t*` | output flat code |
| `dim` | in | `uint32_t` | dimension of the flat code |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | fetch the flat code by the given offset |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::codepacker::unpack_1`

Unpack 1 record of a single list (cluster) in the index to fetch the flat code. The offset

```cpp
void unpack_1(
const uint8_t* block, uint8_t* flat_code, uint32_t dim, uint32_t veclen, uint32_t offset);
```

indicates the id of the record. This function fetches one flat code from an interleaved code.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `block` | in | `const uint8_t*` | interleaved block. The block can be thought of as the whole inverted list in interleaved format. |
| `flat_code` | out | `uint8_t*` | output flat code |
| `dim` | in | `uint32_t` | dimension of the flat code |
| `veclen` | in | `uint32_t` | size of interleaved data chunks |
| `offset` | in | `uint32_t` | fetch the flat code by the given offset |

**Returns**

`void`

<a id="neighbors-ivf-flat-helpers-reset-index"></a>
### neighbors::ivf_flat::helpers::reset_index

Public helper API to reset the data and indices ptrs, and the list sizes. Useful for externally modifying the index without going through the build stage. The data and indices of the IVF lists will be lost.

```cpp
void reset_index(const raft::resources& res, index<float, int64_t>* index);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `const raft::resources&` | raft resource |
| `index` | inout | [`index<float, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::reset_index`

Public helper API to reset the data and indices ptrs, and the list sizes. Useful for externally modifying the index without going through the build stage. The data and indices of the IVF lists will be lost.

```cpp
void reset_index(const raft::resources& res, index<half, int64_t>* index);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `const raft::resources&` | raft resource |
| `index` | inout | [`index<half, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::reset_index`

Public helper API to reset the data and indices ptrs, and the list sizes. Useful for externally modifying the index without going through the build stage. The data and indices of the IVF lists will be lost.

```cpp
void reset_index(const raft::resources& res, index<int8_t, int64_t>* index);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `const raft::resources&` | raft resource |
| `index` | inout | [`index<int8_t, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::reset_index`

Public helper API to reset the data and indices ptrs, and the list sizes. Useful for externally modifying the index without going through the build stage. The data and indices of the IVF lists will be lost.

```cpp
void reset_index(const raft::resources& res, index<uint8_t, int64_t>* index);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `const raft::resources&` | raft resource |
| `index` | inout | [`index<uint8_t, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to IVF-Flat index |

**Returns**

`void`

<a id="neighbors-ivf-flat-helpers-recompute-internal-state"></a>
### neighbors::ivf_flat::helpers::recompute_internal_state

Helper exposing the re-computation of list sizes and related arrays if IVF lists have been modified externally.

```cpp
void recompute_internal_state(const raft::resources& res, index<float, int64_t>* index);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `const raft::resources&` | raft resource |
| `index` | inout | [`index<float, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::recompute_internal_state`

Helper exposing the re-computation of list sizes and related arrays if IVF lists have been modified externally.

```cpp
void recompute_internal_state(const raft::resources& res, index<half, int64_t>* index);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `const raft::resources&` | raft resource |
| `index` | inout | [`index<half, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::recompute_internal_state`

Helper exposing the re-computation of list sizes and related arrays if IVF lists have been modified externally.

```cpp
void recompute_internal_state(const raft::resources& res, index<int8_t, int64_t>* index);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `const raft::resources&` | raft resource |
| `index` | inout | [`index<int8_t, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to IVF-Flat index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_flat::helpers::recompute_internal_state`

Helper exposing the re-computation of list sizes and related arrays if IVF lists have been modified externally.

```cpp
void recompute_internal_state(const raft::resources& res, index<uint8_t, int64_t>* index);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `const raft::resources&` | raft resource |
| `index` | inout | [`index<uint8_t, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | pointer to IVF-Flat index |

**Returns**

`void`

## Types

<a id="neighbors-ivf-flat-experimental-udf-point"></a>
### neighbors::ivf_flat::experimental::udf::point

Wrapper for vector elements that provides both packed and unpacked access.

For float: trivial wrapper around scalar values For int8/uint8 with Veclen &gt; 1: wraps packed bytes in a 32-bit word

```cpp
template <typename T, typename AccT, int Veclen>
struct point {
  static constexpr int veclen;
  storage_type data_;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `veclen` | `static constexpr int` |  |
| `data_` | `storage_type` |  |

<a id="neighbors-ivf-flat-experimental-udf-metric-interface"></a>
### neighbors::ivf_flat::experimental::udf::metric_interface

Base interface for custom distance metrics.

```cpp
template <typename T, typename AccT, int Veclen = 1>
struct metric_interface;
```
