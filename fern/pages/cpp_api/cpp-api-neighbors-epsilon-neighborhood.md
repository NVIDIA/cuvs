---
slug: api-reference/cpp-api-neighbors-epsilon-neighborhood
---

# Epsilon Neighborhood

_Source header: `cuvs/neighbors/epsilon_neighborhood.hpp`_

## Epsilon Neighborhood L2 Operations

<a id="neighbors-epsilon-neighborhood-compute"></a>
### neighbors::epsilon_neighborhood::compute

Computes epsilon neighborhood for the given distance metric and ball size. The epsilon neighbors is represented by a dense boolean adjacency matrix of size m * n and an array of degrees for each vertex, which can be used as a compressed sparse row (CSR) indptr array.

```cpp
template <typename value_t, typename idx_t, typename matrix_idx_t>
void compute(raft::resources const& handle,
raft::device_matrix_view<const value_t, matrix_idx_t, raft::row_major> x,
raft::device_matrix_view<const value_t, matrix_idx_t, raft::row_major> y,
raft::device_matrix_view<bool, matrix_idx_t, raft::row_major> adj,
raft::device_vector_view<idx_t, matrix_idx_t> vd,
value_t eps,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded);
```

Currently, only L2Unexpanded (L2-squared) distance metric is supported. Other metrics will throw an exception.

**Template Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `value_t` | `` | IO and math type |
| `idx_t` | `` | Index type |
| `matrix_idx_t` | `` | matrix indexing type |

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle to manage library resources |
| `x` | in | `raft::device_matrix_view<const value_t, matrix_idx_t, raft::row_major>` | first matrix [row-major] [on device] [dim = m x k] |
| `y` | in | `raft::device_matrix_view<const value_t, matrix_idx_t, raft::row_major>` | second matrix [row-major] [on device] [dim = n x k] |
| `adj` | out | `raft::device_matrix_view<bool, matrix_idx_t, raft::row_major>` | adjacency matrix [row-major] [on device] [dim = m x n] |
| `vd` | out | `raft::device_vector_view<idx_t, matrix_idx_t>` | vertex degree array [on device] [len = m + 1] `vd + m` stores the total number of edges in the adjacency matrix. Pass a nullptr if you don't need this info. |
| `eps` | in | `value_t` | defines epsilon neighborhood radius (should be passed as squared when using L2Unexpanded metric) |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance metric to use. Currently only L2Unexpanded is supported.<br />Default: `cuvs::distance::DistanceType::L2Unexpanded`. |

**Returns**

`void`

**Additional overload:** `neighbors::epsilon_neighborhood::compute`

Computes the epsilon neighborhood of int8 vectors as a sparse adjacency matrix.

```cpp
int64_t compute(raft::resources const& handle,
raft::device_matrix_view<const int8_t, int64_t, raft::row_major> x,
raft::device_matrix_view<const int8_t, int64_t, raft::row_major> y,
raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
float eps,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
int64_t max_neighbors               = std::numeric_limits<int64_t>::max());
```

The coordinate (COO) matrix `adj` holds one element (i, j) for every row j of `y` whose squared L2 distance to row i of `x` is at most `eps`, ordered by i and then by j. The matrix is resized to the number of neighbors found, so its memory grows with the neighborhoods instead of with m * n; `max_neighbors` bounds it. Distances between int8 vectors are computed exactly.

This overload requires a cuVS build with cuTile support and a GPU it has kernels for; it throws otherwise.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle to manage library resources |
| `x` | in | `raft::device_matrix_view<const int8_t, int64_t, raft::row_major>` | first matrix [row-major] [on device] [dim = m x k] |
| `y` | in | `raft::device_matrix_view<const int8_t, int64_t, raft::row_major>` | second matrix [row-major] [on device] [dim = n x k] |
| `adj` | out | `raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>&` | sparsity-owning COO adjacency matrix [on device] [dim = m x n]; every stored element is true |
| `eps` | in | `float` | defines epsilon neighborhood radius, as a squared L2 distance |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance metric to use. Only squared L2 (L2Expanded or L2Unexpanded) is supported.<br />Default: `cuvs::distance::DistanceType::L2Expanded`. |
| `max_neighbors` | in | `int64_t` | most neighbors to return. When more are found, `adj` is left with no elements and only their number is returned.<br />Default: `std::numeric_limits<int64_t>::max()`. |

**Returns**

`int64_t`

the number of neighbors found

**Additional overload:** `neighbors::epsilon_neighborhood::compute`

Computes the epsilon neighborhood of half-precision vectors as a sparse adjacency matrix.

```cpp
int64_t compute(raft::resources const& handle,
raft::device_matrix_view<const half, int64_t, raft::row_major> x,
raft::device_matrix_view<const half, int64_t, raft::row_major> y,
raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
float eps,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
int64_t max_neighbors               = std::numeric_limits<int64_t>::max());
```

As the int8 overload, except that distances are computed in single precision as `\|x\|^2 + \|y\|^2 - 2 <x, y>`. Their rounding error grows with the squared norms of the two rows, so a pair whose distance differs from `eps` by less than that error may fall on either side of it; this includes close pairs of rows with large norms.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle to manage library resources |
| `x` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | first matrix [row-major] [on device] [dim = m x k] |
| `y` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | second matrix [row-major] [on device] [dim = n x k] |
| `adj` | out | `raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>&` | sparsity-owning COO adjacency matrix [on device] [dim = m x n]; every stored element is true |
| `eps` | in | `float` | defines epsilon neighborhood radius, as a squared L2 distance |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance metric to use. Only squared L2 (L2Expanded or L2Unexpanded) is supported.<br />Default: `cuvs::distance::DistanceType::L2Expanded`. |
| `max_neighbors` | in | `int64_t` | most neighbors to return. When more are found, `adj` is left with no elements and only their number is returned.<br />Default: `std::numeric_limits<int64_t>::max()`. |

**Returns**

`int64_t`

the number of neighbors found

**Additional overload:** `neighbors::epsilon_neighborhood::compute`

Computes the epsilon neighborhood of int8 vectors with one radius per row of `x`.

```cpp
int64_t compute(raft::resources const& handle,
raft::device_matrix_view<const int8_t, int64_t, raft::row_major> x,
raft::device_matrix_view<const int8_t, int64_t, raft::row_major> y,
raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
raft::device_vector_view<const float, int64_t> eps,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
int64_t max_neighbors               = std::numeric_limits<int64_t>::max());
```

As the single-radius int8 overload, except that row i of `x` keeps the rows of `y` whose squared L2 distance to it is at most `eps[i]`. A row whose radius is negative or NaN has no neighbors.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle to manage library resources |
| `x` | in | `raft::device_matrix_view<const int8_t, int64_t, raft::row_major>` | first matrix [row-major] [on device] [dim = m x k] |
| `y` | in | `raft::device_matrix_view<const int8_t, int64_t, raft::row_major>` | second matrix [row-major] [on device] [dim = n x k] |
| `adj` | out | `raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>&` | sparsity-owning COO adjacency matrix [on device] [dim = m x n]; every stored element is true |
| `eps` | in | `raft::device_vector_view<const float, int64_t>` | epsilon neighborhood radius of each row of `x`, as a squared L2 distance [on device] [len = m] |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance metric to use. Only squared L2 (L2Expanded or L2Unexpanded) is supported.<br />Default: `cuvs::distance::DistanceType::L2Expanded`. |
| `max_neighbors` | in | `int64_t` | most neighbors to return. When more are found, `adj` is left with no elements and only their number is returned.<br />Default: `std::numeric_limits<int64_t>::max()`. |

**Returns**

`int64_t`

the number of neighbors found

**Additional overload:** `neighbors::epsilon_neighborhood::compute`

Computes the epsilon neighborhood of half-precision vectors with one radius per row of `x`.

```cpp
int64_t compute(raft::resources const& handle,
raft::device_matrix_view<const half, int64_t, raft::row_major> x,
raft::device_matrix_view<const half, int64_t, raft::row_major> y,
raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>& adj,
raft::device_vector_view<const float, int64_t> eps,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
int64_t max_neighbors               = std::numeric_limits<int64_t>::max());
```

As the single-radius half-precision overload, except that row i of `x` keeps the rows of `y` whose squared L2 distance to it is at most `eps[i]`. A row whose radius is NaN has no neighbors.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle to manage library resources |
| `x` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | first matrix [row-major] [on device] [dim = m x k] |
| `y` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | second matrix [row-major] [on device] [dim = n x k] |
| `adj` | out | `raft::device_coo_matrix<bool, int64_t, int64_t, int64_t>&` | sparsity-owning COO adjacency matrix [on device] [dim = m x n]; every stored element is true |
| `eps` | in | `raft::device_vector_view<const float, int64_t>` | epsilon neighborhood radius of each row of `x`, as a squared L2 distance [on device] [len = m] |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance metric to use. Only squared L2 (L2Expanded or L2Unexpanded) is supported.<br />Default: `cuvs::distance::DistanceType::L2Expanded`. |
| `max_neighbors` | in | `int64_t` | most neighbors to return. When more are found, `adj` is left with no elements and only their number is returned.<br />Default: `std::numeric_limits<int64_t>::max()`. |

**Returns**

`int64_t`

the number of neighbors found

**Additional overload:** `neighbors::epsilon_neighborhood::compute`

Appends the epsilon neighborhood of int8 vectors to buffers the caller owns.

```cpp
void compute(raft::resources const& handle,
raft::device_matrix_view<const int8_t, int64_t, raft::row_major> x,
raft::device_matrix_view<const int8_t, int64_t, raft::row_major> y,
raft::device_vector_view<int64_t, int64_t> rows,
raft::device_vector_view<int64_t, int64_t> cols,
raft::device_scalar_view<int64_t> n_neighbors,
raft::device_vector_view<const float, int64_t> eps,
std::optional<raft::device_vector_view<const int32_t, int64_t>> x_norms = std::nullopt,
std::optional<raft::device_vector_view<const int32_t, int64_t>> y_norms = std::nullopt,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded);
```

Every pair (i, j) with row j of `y` within squared L2 distance `eps[i]` of row i of `x` is appended as `rows[s] = i`, `cols[s] = j`, from slot `n_neighbors` on, and `n_neighbors` is raised by the number of pairs found. A call appends its pairs in the same order every time: by i and then by j when the search runs as one batch. Slots past the end of the buffers are not written, so `n_neighbors` can end above their size: the caller then knows how many pairs there were, and can search again with larger buffers after setting `n_neighbors` back to its value before the call.

Nothing here waits for the GPU, so many searches can be queued one after another on a stream before `n_neighbors` is read. Distances between int8 vectors are computed exactly. Requires a cuVS build with cuTile support and a GPU it has kernels for; it throws otherwise.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle to manage library resources |
| `x` | in | `raft::device_matrix_view<const int8_t, int64_t, raft::row_major>` | first matrix [row-major] [on device] [dim = m x k] |
| `y` | in | `raft::device_matrix_view<const int8_t, int64_t, raft::row_major>` | second matrix [row-major] [on device] [dim = n x k] |
| `rows` | out | `raft::device_vector_view<int64_t, int64_t>` | row of `x` of each neighbor pair [on device] |
| `cols` | out | `raft::device_vector_view<int64_t, int64_t>` | row of `y` of each neighbor pair [on device] [same size as rows] |
| `n_neighbors` | inout | `raft::device_scalar_view<int64_t>` | number of pairs in `rows` and `cols` [on device] |
| `eps` | in | `raft::device_vector_view<const float, int64_t>` | epsilon neighborhood radius of each row of `x`, as a squared L2 distance [on device] [len = m]. A negative or NaN radius keeps nothing. |
| `x_norms` | in | `std::optional<raft::device_vector_view<const int32_t, int64_t>>` | squared L2 norms of the rows of `x` [on device] [len = m]; computed here when not given<br />Default: `std::nullopt`. |
| `y_norms` | in | `std::optional<raft::device_vector_view<const int32_t, int64_t>>` | squared L2 norms of the rows of `y` [on device] [len = n]; computed here when not given<br />Default: `std::nullopt`. |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance metric to use. Only squared L2 (L2Expanded or L2Unexpanded) is supported.<br />Default: `cuvs::distance::DistanceType::L2Expanded`. |

**Returns**

`void`

**Additional overload:** `neighbors::epsilon_neighborhood::compute`

Appends the epsilon neighborhood of half-precision vectors to buffers the caller owns.

```cpp
void compute(raft::resources const& handle,
raft::device_matrix_view<const half, int64_t, raft::row_major> x,
raft::device_matrix_view<const half, int64_t, raft::row_major> y,
raft::device_vector_view<int64_t, int64_t> rows,
raft::device_vector_view<int64_t, int64_t> cols,
raft::device_scalar_view<int64_t> n_neighbors,
raft::device_vector_view<const float, int64_t> eps,
std::optional<raft::device_vector_view<const float, int64_t>> x_norms = std::nullopt,
std::optional<raft::device_vector_view<const float, int64_t>> y_norms = std::nullopt,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded);
```

As the int8 overload that appends to buffers, except that distances are computed in single precision as `\|x\|^2 + \|y\|^2 - 2 <x, y>`, with the rounding described for the half-precision overload above, and the norms are single precision.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle to manage library resources |
| `x` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | first matrix [row-major] [on device] [dim = m x k] |
| `y` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | second matrix [row-major] [on device] [dim = n x k] |
| `rows` | out | `raft::device_vector_view<int64_t, int64_t>` | row of `x` of each neighbor pair [on device] |
| `cols` | out | `raft::device_vector_view<int64_t, int64_t>` | row of `y` of each neighbor pair [on device] [same size as rows] |
| `n_neighbors` | inout | `raft::device_scalar_view<int64_t>` | number of pairs in `rows` and `cols` [on device] |
| `eps` | in | `raft::device_vector_view<const float, int64_t>` | epsilon neighborhood radius of each row of `x`, as a squared L2 distance [on device] [len = m]. A NaN radius keeps nothing. |
| `x_norms` | in | `std::optional<raft::device_vector_view<const float, int64_t>>` | squared L2 norms of the rows of `x` [on device] [len = m]; computed here when not given<br />Default: `std::nullopt`. |
| `y_norms` | in | `std::optional<raft::device_vector_view<const float, int64_t>>` | squared L2 norms of the rows of `y` [on device] [len = n]; computed here when not given<br />Default: `std::nullopt`. |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance metric to use. Only squared L2 (L2Expanded or L2Unexpanded) is supported.<br />Default: `cuvs::distance::DistanceType::L2Expanded`. |

**Returns**

`void`
