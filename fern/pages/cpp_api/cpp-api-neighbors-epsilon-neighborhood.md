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
void compute(raft::resources const& handle,
raft::device_matrix_view<const float, int64_t, raft::row_major> x,
raft::device_matrix_view<const float, int64_t, raft::row_major> y,
raft::device_matrix_view<bool, int64_t, raft::row_major> adj,
raft::device_vector_view<int64_t, int64_t> vd,
float eps,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded);
```

Currently, only L2Unexpanded (L2-squared) distance metric is supported, so `eps` must be the squared neighborhood radius (e.g. pass 4 for a radius of 2). Other metrics will throw an exception.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle to manage library resources |
| `x` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | first matrix [row-major] [on device] [dim = m x k] |
| `y` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | second matrix [row-major] [on device] [dim = n x k] |
| `adj` | out | `raft::device_matrix_view<bool, int64_t, raft::row_major>` | adjacency matrix [row-major] [on device] [dim = m x n] |
| `vd` | out | `raft::device_vector_view<int64_t, int64_t>` | vertex degree array [on device] [len = m + 1] `vd[m]` stores the total number of edges in the adjacency matrix. To skip computing degrees, pass a typed empty view, e.g. `raft::device_vector_view<int64_t, int64_t>{}`. |
| `eps` | in | `float` | squared epsilon neighborhood radius (L2Unexpanded metric) |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance-type#distance-distancetype) | distance metric to use. Currently only L2Unexpanded is supported.<br />Default: `cuvs::distance::DistanceType::L2Unexpanded`. |

**Returns**

`void`

**Additional overload:** `neighbors::epsilon_neighborhood::compute`

Computes epsilon neighborhood for the given distance metric and ball size.

```cpp
void compute(raft::resources const& handle,
raft::device_matrix_view<const float, int64_t, raft::row_major> x,
raft::device_matrix_view<const float, int64_t, raft::row_major> y,
raft::device_matrix_view<bool, int64_t, raft::row_major> adj,
raft::device_vector_view<int, int64_t> vd,
float eps,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `x` |  | `raft::device_matrix_view<const float, int64_t, raft::row_major>` |  |
| `y` |  | `raft::device_matrix_view<const float, int64_t, raft::row_major>` |  |
| `adj` |  | `raft::device_matrix_view<bool, int64_t, raft::row_major>` |  |
| `vd` |  | `raft::device_vector_view<int, int64_t>` |  |
| `eps` |  | `float` |  |
| `metric` |  | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance-type#distance-distancetype) | Default: `cuvs::distance::DistanceType::L2Unexpanded`. |

**Returns**

`void`

**Additional overload:** `neighbors::epsilon_neighborhood::compute`

Computes epsilon neighborhood for the given distance metric and ball size.

```cpp
void compute(raft::resources const& handle,
raft::device_matrix_view<const double, int64_t, raft::row_major> x,
raft::device_matrix_view<const double, int64_t, raft::row_major> y,
raft::device_matrix_view<bool, int64_t, raft::row_major> adj,
raft::device_vector_view<int, int64_t> vd,
double eps,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `x` |  | `raft::device_matrix_view<const double, int64_t, raft::row_major>` |  |
| `y` |  | `raft::device_matrix_view<const double, int64_t, raft::row_major>` |  |
| `adj` |  | `raft::device_matrix_view<bool, int64_t, raft::row_major>` |  |
| `vd` |  | `raft::device_vector_view<int, int64_t>` |  |
| `eps` |  | `double` |  |
| `metric` |  | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance-type#distance-distancetype) | Default: `cuvs::distance::DistanceType::L2Unexpanded`. |

**Returns**

`void`

**Additional overload:** `neighbors::epsilon_neighborhood::compute`

Computes epsilon neighborhood for the given distance metric and ball size.

```cpp
void compute(raft::resources const& handle,
raft::device_matrix_view<const double, int64_t, raft::row_major> x,
raft::device_matrix_view<const double, int64_t, raft::row_major> y,
raft::device_matrix_view<bool, int64_t, raft::row_major> adj,
raft::device_vector_view<int64_t, int64_t> vd,
double eps,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `x` |  | `raft::device_matrix_view<const double, int64_t, raft::row_major>` |  |
| `y` |  | `raft::device_matrix_view<const double, int64_t, raft::row_major>` |  |
| `adj` |  | `raft::device_matrix_view<bool, int64_t, raft::row_major>` |  |
| `vd` |  | `raft::device_vector_view<int64_t, int64_t>` |  |
| `eps` |  | `double` |  |
| `metric` |  | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance-type#distance-distancetype) | Default: `cuvs::distance::DistanceType::L2Unexpanded`. |

**Returns**

`void`
