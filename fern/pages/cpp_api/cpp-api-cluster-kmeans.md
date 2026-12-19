---
slug: api-reference/cpp-api-cluster-kmeans
---

# K-Means

_Source header: `cuvs/cluster/kmeans.hpp`_

## Types

<a id="cluster-kmeans-base-params"></a>
### cluster::kmeans::base_params

Base structure for parameters that are common to all k-means algorithms

```cpp
struct base_params {
  cuvs::distance::DistanceType metric;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `metric` | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | Metric to use for distance computation. The supported metrics can vary per algorithm. |

## k-means hyperparameters

<a id="cluster-kmeans-ann-assignment-params"></a>
### cluster::kmeans::ann_assignment_params

CAGRA settings for the optional approximate nearest-centroid assignment of Lloyd's k-means (see

`params::use_ann_for_assignment`): the build parameters of the CAGRA index over the centroids and the search parameters used to find each point's nearest centroid.

The defaults differ from CAGRA's own: the graph is built with NN-descent (`graph_build_params` holds `nn_descent_params`, which is faster than IVF-PQ for the small centroid sets built here, and is not left to CAGRA's heuristic), and `search_params::itopk_size` is 32 (CAGRA's default is 64), which keeps the centroid quality while making the search faster.

The following `index_params` fields are always overridden, since the feature relies on them: `metric` is set to L2Expanded, `attach_dataset_on_build` to true, and `graph_degree` and `intermediate_graph_degree` are clamped to `n_clusters - 1` (an NN-descent `graph_degree` is aligned with the clamped `intermediate_graph_degree`). ACE graph build params (`ace_params`) are not supported for the centroid index: they log a warning and brute force is used.

```cpp
struct ann_assignment_params {
  cuvs::neighbors::cagra::index_params index_params;
  cuvs::neighbors::cagra::search_params search_params;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `index_params` | `cuvs::neighbors::cagra::index_params` | CAGRA index (build) parameters of the centroid index. |
| `search_params` | `cuvs::neighbors::cagra::search_params` | CAGRA search parameters used to find each point's nearest centroid. |

<a id="cluster-kmeans-params"></a>
### cluster::kmeans::params

Simple object to specify hyper-parameters to the kmeans algorithm.

```cpp
struct params : base_params {
  int n_clusters;
  InitMethod init;
  int max_iter;
  double tol;
  rapids_logger::level_enum verbosity;
  raft::random::RngState rng_state;
  int n_init;
  double oversampling_factor;
  int batch_samples;
  int batch_centroids;
  int64_t init_size;
  int64_t device_buffer_samples;
  bool use_ann_for_assignment;
  std::optional<ann_assignment_params> ann_params;
  bool auto_pad_features;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `n_clusters` | `int` | The number of clusters to form as well as the number of centroids to generate (default:8). |
| `init` | `InitMethod` | Method for initialization, defaults to k-means++:<br />- InitMethod::KMeansPlusPlus (k-means++): Use scalable k-means++ algorithm to select the initial cluster centers.<br />- InitMethod::Random (random): Choose 'n_clusters' observations (rows) at random from the input data for the initial centroids.<br />- InitMethod::Array (ndarray): Use 'centroids' as initial cluster centers. |
| `max_iter` | `int` | Maximum number of iterations of the k-means algorithm for a single run. |
| `tol` | `double` | Relative tolerance with regards to inertia to declare convergence. |
| `verbosity` | `rapids_logger::level_enum` | verbosity level. |
| `rng_state` | `raft::random::RngState` | Seed to the random number generator. |
| `n_init` | `int` | Number of instance k-means algorithm will be run with different seeds. |
| `oversampling_factor` | `double` | Oversampling factor for use in the k-means\|\| algorithm.<br /><br />In the single-GPU path the value `0` is overloaded as an algorithm switch that selects the classic sequential k-means++ instead of the scalable variant. Any value `> 0` is used as-is.<br /><br />In the multi-GPU path (a `fit` call issued with a multi-GPU `handle` and device-resident inputs) any value `< 1.0` (including `0`) is internally clamped to `1.0`. Values `>= 1.0` are passed through unchanged. |
| `batch_samples` | `int` | batch_samples and batch_centroids are used to tile 1NN computation which is useful to optimize/control the memory footprint<br />Default tile is [batch_samples x n_clusters] i.e. when batch_centroids is 0 then don't tile the centroids<br /><br />NB: These parameters are unrelated to device_buffer_samples, which specifies the number of training vectors that get buffered on device when the training vectors are passed in on host. |
| `batch_centroids` | `int` | if 0 then batch_centroids = n_clusters |
| `init_size` | `int64_t` | Number of samples to randomly draw for the KMeansPlusPlus initialization step. A random subset of this size is used for centroid seeding.<br /><br />Only applies when dataset is on host; for device data the full dataset is always used for seeding and this parameter is ignored.<br /><br />When set to 0 (default) with host data uses `min(3 * n_clusters, n_samples)` as a default.<br /><br />In Batched multi-GPU host-data fits, the effective KMeansPlusPlus initialization sample is materialized on device on every rank. Every rank must have enough GPU memory for this sample, and rank 0 must also have enough GPU memory for the seeding workspace.<br /><br />Default: 0. |
| `device_buffer_samples` | `int64_t` | Number of samples to process per GPU batch when fitting with host data. When set to 0, defaults to n_samples (process all at once). Only used by the batched (host-data) code path and ignored by device-data overloads.<br /><br />Default: 0. For a single host input matrix, this creates one full-dataset input buffer on the GPU, even when an auxiliary stream is configured. To stream that matrix in smaller batches, set a positive value less than n_samples.<br /><br />Inputs spanning multiple batches are double-buffered when the handle has an auxiliary stream, and use one buffer otherwise. No auxiliary stream pool is configured by<br />default, so transfers and compute are serialized. Configure a pool with at least one auxiliary stream to enable transfer/compute overlap. Budget about `device_buffer_samples * n_features * sizeof(value_type)` bytes per input buffer, plus algorithm workspaces. Sample weights require the same number of additional buffers with `device_buffer_samples * sizeof(value_type)` bytes each. In these estimates, substitute n_samples for device_buffer_samples when it is 0.<br /><br />In multi-GPU mode this is a per-rank batch size: each rank processes up to this many local samples per batch, clamped to that rank's local sample count. This is ignored by device-data overloads. |
| `use_ann_for_assignment` | `bool` | Use approximate nearest neighbor search (a CAGRA index built over the centroids) instead of brute force for the nearest-centroid assignment (E-step) of `fit` and `predict`.<br /><br />ANN assignment only pays off when `n_clusters` is very large: for small `n_clusters` it is slower than brute force. There is no automatic threshold, so benchmark on your own data and hardware.<br /><br />In `fit` the ANN index is rebuilt over the current centroids on EVERY Lloyd iteration (the centroids move each iteration, so the index is never reused), and each point is assigned its approximate nearest centroid (top-1) from that fresh index. The CAGRA build and search settings come from `ann_params` (defaults, see `ann_assignment_params`, are used when it is `std::nullopt`); a larger `itopk_size` is more accurate and slower.<br /><br />Only `float` data is supported; other data types log a warning and use brute force (Lloyd's k-means itself already requires the L2Expanded or L2SqrtExpanded metric). When `n_features` is not a multiple of 4 (CAGRA row alignment), the centroids are copied into a zero-padded buffer for each index build. Ignored by the multi-GPU `fit`. The reported inertia of `fit` is always computed exactly.<br /><br />Default: false. |
| `ann_params` | [`std::optional<ann_assignment_params>`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-ann-assignment-params) | CAGRA settings (index build and search parameters) for the ANN assignment. Only used when `use_ann_for_assignment` is true. When `std::nullopt`, a default-constructed `ann_assignment_params` is used (NN-descent graph build, `itopk_size = 32`).<br /><br />Held in a `std::optional`: the CAGRA params contain nested variants that are not worth constructing unless the feature is used. |
| `auto_pad_features` | `bool` | Allow padding `n_features` with zero columns to the next 16-byte row (a multiple of 4 for `float`, 8 for `half`) when that is expected to make the nearest-centroid assignment faster.<br /><br />Applies to `fit`, `predict` and `fit_predict` with `float` or `half` data in device memory. Host-data (batched) `fit` and `double` data are never padded. The padded copy of X is temporary, so this costs GPU memory and a copy per call.<br /><br />Default: true (prefer performance). Set to `false` to never allocate the padded copy and save GPU memory. |

<a id="cluster-kmeans-balanced-donor-selection"></a>
### cluster::kmeans::balanced_donor_selection

Donor selection strategy used by balanced k-means rebalancing.

```cpp
enum class balanced_donor_selection {
  SizeSorted = 0,
  Random = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `SizeSorted` | `0` |
| `Random` | `1` |

## k-means clustering APIs

<a id="cluster-kmeans-fit"></a>
### cluster::kmeans::fit

Fit single-GPU KMeans to native FP16 device input.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
raft::device_matrix_view<const half, int> X,
std::optional<raft::device_vector_view<const float, int>> sample_weight,
raft::device_matrix_view<float, int> centroids,
raft::host_scalar_view<float> inertia,
raft::host_scalar_view<int> n_iter);
```

Centroids, sample weights, centroid accumulation, norms and inertia are FP32. Assignment uses AUTO with a reusable FP16 centroid shadow, refreshed after each centroid update. If native FP16 assignment is unavailable, bounded input chunks use the existing FP32 AUTO path. Final inertia uses the authoritative FP32 centroids. Array and Random initialization do not promote the full dataset; KMeans++ uses an initialization-only FP32 copy. ANN assignment and multi-GPU handles are unsupported.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) |  |
| `X` |  | `raft::device_matrix_view<const half, int>` |  |
| `sample_weight` |  | `std::optional<raft::device_vector_view<const float, int>>` |  |
| `centroids` |  | `raft::device_matrix_view<float, int>` |  |
| `inertia` |  | `raft::host_scalar_view<float>` |  |
| `n_iter` |  | `raft::host_scalar_view<int>` |  |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Native FP16 single-GPU fit with int64 extents and FP32 centroid arithmetic.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
raft::device_matrix_view<const half, int64_t> X,
std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
raft::device_matrix_view<float, int64_t> centroids,
raft::host_scalar_view<float> inertia,
raft::host_scalar_view<int64_t> n_iter);
```

raft::device_matrix_view&lt;const half, int&gt;, std::optional&lt;raft::device_vector_view&lt;const float, int&gt;&gt;, raft::device_matrix_view&lt;float, int&gt;, raft::host_scalar_view&lt;float&gt;, raft::host_scalar_view&lt;int&gt;)

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) |  |
| `X` |  | `raft::device_matrix_view<const half, int64_t>` |  |
| `sample_weight` |  | `std::optional<raft::device_vector_view<const float, int64_t>>` |  |
| `centroids` |  | `raft::device_matrix_view<float, int64_t>` |  |
| `inertia` |  | `raft::host_scalar_view<float>` |  |
| `n_iter` |  | `raft::host_scalar_view<int64_t>` |  |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Find clusters with k-means algorithm using batched processing of host data.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
raft::host_matrix_view<const float, int64_t> X,
std::optional<raft::host_vector_view<const float, int64_t>> sample_weight,
raft::device_matrix_view<float, int64_t> centroids,
raft::host_scalar_view<float> inertia,
raft::host_scalar_view<int64_t> n_iter);
```

Runs on multiple GPUs when `handle` carries an SNMG clique (`raft::resource::is_multi_gpu(handle)`) or initialized RAFT comms (`raft::resource::comms_initialized(handle)`), and on a single GPU otherwise.

TODO: Evaluate replacing the extent type with int64_t. Reference issue: https://github.com/NVIDIA/cuvs/issues/1961

This overload supports out-of-core computation where the dataset resides on the host. Data is processed in batches, streaming from host to device. The batch size is controlled by `params.device_buffer_samples`. Multiple batches are double-buffered when an auxiliary stream is available. Without a stream pool, the fit uses one input buffer and remains correct but serialized. One auxiliary stream is sufficient to overlap transfer and compute. Pageable and unregistered `mmap`-backed input is read through one batch-sized pinned host staging buffer per device buffer. The complete input is never registered or copied into pinned memory. Already pinned input is transferred directly. Overlap depends on the host reader supplying batches fast enough for the GPU.

A pool memory resource is optional but recommended, especially for repeated fits. Configure both pools before `fit` and before first using the handle's workspace resources.

Multi-GPU dispatch is selected automatically based on the handle state:

- If `raft::resource::is_multi_gpu(handle)` (cuVS SNMG): the full dataset X is split across GPUs internally with an OpenMP parallel region and NCCL.
- If `raft::resource::comms_initialized(handle)` (Dask/Ray/MPI): X is treated as this worker's partition, and RAFT communicators are used for collectives.
- Otherwise: single-GPU batched k-means.

With `params.init == InitMethod::KMeansPlusPlus` in multi-GPU mode, the effective initialization sample must fit in GPU memory on every rank because it is materialized on every device. Rank 0 must also have enough GPU memory for the seeding workspace before centroids are broadcast.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. When a multi-GPU resource is attached, multi-GPU dispatch is used automatically. |
| `params` | in | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. Batch size is read from params.device_buffer_samples. |
| `X` | in | `raft::host_matrix_view<const float, int64_t>` | Training instances on HOST memory. The data must be in row-major format. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::host_vector_view<const float, int64_t>>` | Optional weights for each observation in X (on host). [len = n_samples] |
| `centroids` | inout | `raft::device_matrix_view<float, int64_t>` | [in] When init is InitMethod::Array, use centroids as the initial cluster centers. [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `inertia` | out | `raft::host_scalar_view<float>` | Sum of squared distances of samples to their closest cluster center. |
| `n_iter` | out | `raft::host_scalar_view<int64_t>` | Number of iterations run. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Find clusters with k-means algorithm using batched processing of host data.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
raft::host_matrix_view<const double, int64_t> X,
std::optional<raft::host_vector_view<const double, int64_t>> sample_weight,
raft::device_matrix_view<double, int64_t> centroids,
raft::host_scalar_view<double> inertia,
raft::host_scalar_view<int64_t> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) |  |
| `X` |  | `raft::host_matrix_view<const double, int64_t>` |  |
| `sample_weight` |  | `std::optional<raft::host_vector_view<const double, int64_t>>` |  |
| `centroids` |  | `raft::device_matrix_view<double, int64_t>` |  |
| `inertia` |  | `raft::host_scalar_view<double>` |  |
| `n_iter` |  | `raft::host_scalar_view<int64_t>` |  |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Find clusters with k-means algorithm. Initial centroids are chosen with k-means++ algorithm. Empty clusters are reinitialized by choosing new centroids with k-means++ algorithm.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
raft::device_matrix_view<const float, int> X,
std::optional<raft::device_vector_view<const float, int>> sample_weight,
raft::device_matrix_view<float, int> centroids,
raft::host_scalar_view<float> inertia,
raft::host_scalar_view<int> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const float, int>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const float, int>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | inout | `raft::device_matrix_view<float, int>` | [in] When init is InitMethod::Array, use centroids as the initial cluster centers. [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `inertia` | out | `raft::host_scalar_view<float>` | Sum of squared distances of samples to their closest cluster center. |
| `n_iter` | out | `raft::host_scalar_view<int>` | Number of iterations run. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Find clusters with k-means algorithm. Initial centroids are chosen with k-means++ algorithm. Empty clusters are reinitialized by choosing new centroids with k-means++ algorithm.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
raft::device_matrix_view<const float, int64_t> X,
std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
raft::device_matrix_view<float, int64_t> centroids,
raft::host_scalar_view<float> inertia,
raft::host_scalar_view<int64_t> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const float, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const float, int64_t>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | inout | `raft::device_matrix_view<float, int64_t>` | [in] When init is InitMethod::Array, use centroids as the initial cluster centers. [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `inertia` | out | `raft::host_scalar_view<float>` | Sum of squared distances of samples to their closest cluster center. |
| `n_iter` | out | `raft::host_scalar_view<int64_t>` | Number of iterations run. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Find clusters with k-means algorithm. Initial centroids are chosen with k-means++ algorithm. Empty clusters are reinitialized by choosing new centroids with k-means++ algorithm.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
raft::device_matrix_view<const double, int> X,
std::optional<raft::device_vector_view<const double, int>> sample_weight,
raft::device_matrix_view<double, int> centroids,
raft::host_scalar_view<double> inertia,
raft::host_scalar_view<int> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const double, int>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const double, int>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | inout | `raft::device_matrix_view<double, int>` | [in] When init is InitMethod::Array, use centroids as the initial cluster centers. [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `inertia` | out | `raft::host_scalar_view<double>` | Sum of squared distances of samples to their closest cluster center. |
| `n_iter` | out | `raft::host_scalar_view<int>` | Number of iterations run. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Find clusters with k-means algorithm. Initial centroids are chosen with k-means++ algorithm. Empty clusters are reinitialized by choosing new centroids with k-means++ algorithm.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
raft::device_matrix_view<const double, int64_t> X,
std::optional<raft::device_vector_view<const double, int64_t>> sample_weight,
raft::device_matrix_view<double, int64_t> centroids,
raft::host_scalar_view<double> inertia,
raft::host_scalar_view<int64_t> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const double, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const double, int64_t>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | inout | `raft::device_matrix_view<double, int64_t>` | [in] When init is InitMethod::Array, use centroids as the initial cluster centers. [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `inertia` | out | `raft::host_scalar_view<double>` | Sum of squared distances of samples to their closest cluster center. |
| `n_iter` | out | `raft::host_scalar_view<int64_t>` | Number of iterations run. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Find clusters with k-means algorithm. Initial centroids are chosen with k-means++ algorithm. Empty clusters are reinitialized by choosing new centroids with k-means++ algorithm.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
raft::device_matrix_view<const int8_t, int> X,
std::optional<raft::device_vector_view<const int8_t, int>> sample_weight,
raft::device_matrix_view<int8_t, int> centroids,
raft::host_scalar_view<int8_t> inertia,
raft::host_scalar_view<int> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const int8_t, int>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const int8_t, int>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | inout | `raft::device_matrix_view<int8_t, int>` | [in] When init is InitMethod::Array, use centroids as the initial cluster centers. [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `inertia` | out | `raft::host_scalar_view<int8_t>` | Sum of squared distances of samples to their closest cluster center. |
| `n_iter` | out | `raft::host_scalar_view<int>` | Number of iterations run. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Find balanced clusters with k-means algorithm.

```cpp
void fit(const raft::resources& handle,
cuvs::cluster::kmeans::balanced_params const& params,
raft::device_matrix_view<const float, int64_t> X,
raft::device_matrix_view<float, int64_t> centroids,
std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | `cuvs::cluster::kmeans::balanced_params const&` | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const float, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | out | `raft::device_matrix_view<float, int64_t>` | [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `inertia` | out | `std::optional<raft::host_scalar_view<float>>` | Sum of squared distances of samples to their closest cluster center.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Find balanced clusters with k-means algorithm.

```cpp
void fit(const raft::resources& handle,
cuvs::cluster::kmeans::balanced_params const& params,
raft::device_matrix_view<const int8_t, int64_t> X,
raft::device_matrix_view<float, int64_t> centroids,
std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | `cuvs::cluster::kmeans::balanced_params const&` | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const int8_t, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | inout | `raft::device_matrix_view<float, int64_t>` | [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `inertia` | out | `std::optional<raft::host_scalar_view<float>>` | Sum of squared distances of samples to their closest cluster center.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Find balanced clusters with k-means algorithm.

```cpp
void fit(const raft::resources& handle,
cuvs::cluster::kmeans::balanced_params const& params,
raft::device_matrix_view<const half, int64_t> X,
raft::device_matrix_view<float, int64_t> centroids,
std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | `cuvs::cluster::kmeans::balanced_params const&` | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const half, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | inout | `raft::device_matrix_view<float, int64_t>` | [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `inertia` | out | `std::optional<raft::host_scalar_view<float>>` | Sum of squared distances of samples to their closest cluster center.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Find balanced clusters with k-means algorithm.

```cpp
void fit(const raft::resources& handle,
cuvs::cluster::kmeans::balanced_params const& params,
raft::device_matrix_view<const uint8_t, int64_t> X,
raft::device_matrix_view<float, int64_t> centroids,
std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);
```

**Note:** When `params.is_packed_binary` is true, `X.extent(1)` counts packed bytes,<br />and centroids must have `8 * X.extent(1)` floating-point coordinates. Bits are<br />expanded least-significant bit first to \{-1, +1\}; the selected metric operates<br />on those expanded vectors. CosineExpanded is not supported in packed binary mode.<br />With the flag disabled, uint8_t values are numeric.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | `cuvs::cluster::kmeans::balanced_params const&` | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const uint8_t, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | inout | `raft::device_matrix_view<float, int64_t>` | [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `inertia` | out | `std::optional<raft::host_scalar_view<float>>` | Sum of squared distances of samples to their closest cluster center.<br />Default: `std::nullopt`. |

**Returns**

`void`

<a id="cluster-kmeans-predict"></a>
### cluster::kmeans::predict

Predict the closest cluster each sample in X belongs to.

```cpp
void predict(raft::resources const& handle,
const kmeans::params& params,
raft::device_matrix_view<const float, int> X,
std::optional<raft::device_vector_view<const float, int>> sample_weight,
raft::device_matrix_view<const float, int> centroids,
raft::device_vector_view<int, int> labels,
bool normalize_weight,
raft::host_scalar_view<float> inertia);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const float, int>` | New data to predict. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const float, int>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | in | `raft::device_matrix_view<const float, int>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<int, int>` | Index of the cluster each sample in X belongs to. [len = n_samples] |
| `normalize_weight` | in | `bool` | True if the weights should be normalized |
| `inertia` | out | `raft::host_scalar_view<float>` | Sum of squared distances of samples to their closest cluster center. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::predict`

Predict the closest cluster each sample in X belongs to.

```cpp
void predict(raft::resources const& handle,
const kmeans::params& params,
raft::device_matrix_view<const float, int64_t> X,
std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
raft::device_matrix_view<const float, int64_t> centroids,
raft::device_vector_view<int64_t, int64_t> labels,
bool normalize_weight,
raft::host_scalar_view<float> inertia);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const float, int64_t>` | New data to predict. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const float, int64_t>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | in | `raft::device_matrix_view<const float, int64_t>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<int64_t, int64_t>` | Index of the cluster each sample in X belongs to. [len = n_samples] |
| `normalize_weight` | in | `bool` | True if the weights should be normalized |
| `inertia` | out | `raft::host_scalar_view<float>` | Sum of squared distances of samples to their closest cluster center. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::predict`

Predict the closest cluster each sample in X belongs to.

```cpp
void predict(raft::resources const& handle,
const kmeans::params& params,
raft::device_matrix_view<const double, int> X,
std::optional<raft::device_vector_view<const double, int>> sample_weight,
raft::device_matrix_view<const double, int> centroids,
raft::device_vector_view<int, int> labels,
bool normalize_weight,
raft::host_scalar_view<double> inertia);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const double, int>` | New data to predict. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const double, int>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | in | `raft::device_matrix_view<const double, int>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<int, int>` | Index of the cluster each sample in X belongs to. [len = n_samples] |
| `normalize_weight` | in | `bool` | True if the weights should be normalized |
| `inertia` | out | `raft::host_scalar_view<double>` | Sum of squared distances of samples to their closest cluster center. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::predict`

Predict the closest cluster each sample in X belongs to.

```cpp
void predict(raft::resources const& handle,
const kmeans::params& params,
raft::device_matrix_view<const double, int64_t> X,
std::optional<raft::device_vector_view<const double, int64_t>> sample_weight,
raft::device_matrix_view<const double, int64_t> centroids,
raft::device_vector_view<int64_t, int64_t> labels,
bool normalize_weight,
raft::host_scalar_view<double> inertia);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const double, int64_t>` | New data to predict. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const double, int64_t>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | in | `raft::device_matrix_view<const double, int64_t>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<int64_t, int64_t>` | Index of the cluster each sample in X belongs to. [len = n_samples] |
| `normalize_weight` | in | `bool` | True if the weights should be normalized |
| `inertia` | out | `raft::host_scalar_view<double>` | Sum of squared distances of samples to their closest cluster center. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::predict`

Predict the closest cluster each sample in X belongs to.

```cpp
void predict(raft::resources const& handle,
const kmeans::params& params,
raft::device_matrix_view<const half, int> X,
std::optional<raft::device_vector_view<const float, int>> sample_weight,
raft::device_matrix_view<const float, int> centroids,
raft::device_vector_view<int, int> labels,
bool normalize_weight,
raft::host_scalar_view<float> inertia);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const half, int>` | New FP16 data to predict. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const float, int>>` | Optional FP32 weights for each observation in X. [len = n_samples] |
| `centroids` | in | `raft::device_matrix_view<const float, int>` | FP32 cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<int, int>` | Index of the cluster each sample in X belongs to. [len = n_samples] |
| `normalize_weight` | in | `bool` | True if the weights should be normalized |
| `inertia` | out | `raft::host_scalar_view<float>` | Sum of squared distances of samples to their closest cluster center. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::predict`

Predict the closest cluster each sample in X belongs to.

```cpp
void predict(raft::resources const& handle,
const kmeans::params& params,
raft::device_matrix_view<const half, int64_t> X,
std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
raft::device_matrix_view<const float, int64_t> centroids,
raft::device_vector_view<int, int64_t> labels,
bool normalize_weight,
raft::host_scalar_view<float> inertia);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const half, int64_t>` | New FP16 data to predict. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const float, int64_t>>` | Optional FP32 weights for each observation in X. [len = n_samples] |
| `centroids` | in | `raft::device_matrix_view<const float, int64_t>` | FP32 cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<int, int64_t>` | Index of the cluster each sample in X belongs to. Cluster ids fit `int`, since `params.n_clusters` is an `int`. [len = n_samples] |
| `normalize_weight` | in | `bool` | True if the weights should be normalized |
| `inertia` | out | `raft::host_scalar_view<float>` | Sum of squared distances of samples to their closest cluster center. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::predict`

Predict the closest cluster each sample in X belongs to.

```cpp
void predict(const raft::resources& handle,
cuvs::cluster::kmeans::balanced_params const& params,
raft::device_matrix_view<const int8_t, int64_t> X,
raft::device_matrix_view<const float, int64_t> centroids,
raft::device_vector_view<uint32_t, int64_t> labels);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | `cuvs::cluster::kmeans::balanced_params const&` | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const int8_t, int64_t>` | New data to predict. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int64_t>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<uint32_t, int64_t>` | Index of the cluster each sample in X belongs to. [len = n_samples] |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::predict`

Predict the closest cluster each sample in X belongs to.

```cpp
void predict(const raft::resources& handle,
cuvs::cluster::kmeans::balanced_params const& params,
raft::device_matrix_view<const int8_t, int64_t> X,
raft::device_matrix_view<const float, int64_t> centroids,
raft::device_vector_view<int, int64_t> labels);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | `cuvs::cluster::kmeans::balanced_params const&` | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const int8_t, int64_t>` | New data to predict. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int64_t>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<int, int64_t>` | Index of the cluster each sample in X belongs to. [len = n_samples] |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::predict`

Predict the closest cluster each sample in X belongs to.

```cpp
void predict(const raft::resources& handle,
cuvs::cluster::kmeans::balanced_params const& params,
raft::device_matrix_view<const float, int64_t> X,
raft::device_matrix_view<const float, int64_t> centroids,
raft::device_vector_view<int, int64_t> labels);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | `cuvs::cluster::kmeans::balanced_params const&` | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const float, int64_t>` | New data to predict. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int64_t>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<int, int64_t>` | Index of the cluster each sample in X belongs to. [len = n_samples] |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::predict`

Predict the closest cluster each sample in X belongs to.

```cpp
void predict(const raft::resources& handle,
cuvs::cluster::kmeans::balanced_params const& params,
raft::device_matrix_view<const float, int64_t> X,
raft::device_matrix_view<const float, int64_t> centroids,
raft::device_vector_view<uint32_t, int64_t> labels);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | `cuvs::cluster::kmeans::balanced_params const&` | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const float, int64_t>` | New data to predict. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int64_t>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<uint32_t, int64_t>` | Index of the cluster each sample in X belongs to. [len = n_samples] |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::predict`

Predict the closest cluster each sample in X belongs to.

```cpp
void predict(const raft::resources& handle,
cuvs::cluster::kmeans::balanced_params const& params,
raft::device_matrix_view<const half, int64_t> X,
raft::device_matrix_view<const float, int64_t> centroids,
raft::device_vector_view<uint32_t, int64_t> labels);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | `cuvs::cluster::kmeans::balanced_params const&` | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const half, int64_t>` | New data to predict. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int64_t>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<uint32_t, int64_t>` | Index of the cluster each sample in X belongs to. [len = n_samples] |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::predict`

Predict the closest cluster each sample in X belongs to.

```cpp
void predict(const raft::resources& handle,
cuvs::cluster::kmeans::balanced_params const& params,
raft::device_matrix_view<const uint8_t, int64_t> X,
raft::device_matrix_view<const float, int64_t> centroids,
raft::device_vector_view<uint32_t, int64_t> labels);
```

**Note:** When `params.is_packed_binary` is true, `X.extent(1)` counts packed bytes,<br />and centroids must have `8 * X.extent(1)` floating-point coordinates. Bits are<br />expanded least-significant bit first to \{-1, +1\}; the selected metric operates<br />on those expanded vectors. CosineExpanded is not supported in packed binary mode.<br />With the flag disabled, uint8_t values are numeric.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | `cuvs::cluster::kmeans::balanced_params const&` | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const uint8_t, int64_t>` | New data to predict. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int64_t>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<uint32_t, int64_t>` | Index of the cluster each sample in X belongs to. [len = n_samples] |

**Returns**

`void`

<a id="cluster-kmeans-fit-predict"></a>
### cluster::kmeans::fit_predict

Compute k-means clustering and predicts cluster index for each sample in the input.

```cpp
void fit_predict(raft::resources const& handle,
const kmeans::params& params,
raft::device_matrix_view<const float, int> X,
std::optional<raft::device_vector_view<const float, int>> sample_weight,
std::optional<raft::device_matrix_view<float, int>> centroids,
raft::device_vector_view<int, int> labels,
raft::host_scalar_view<float> inertia,
raft::host_scalar_view<int> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const float, int>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const float, int>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | inout | `std::optional<raft::device_matrix_view<float, int>>` | Optional [in] When init is InitMethod::Array, use centroids  as the initial cluster centers [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<int, int>` | Index of the cluster each sample in X belongs to. [len = n_samples] |
| `inertia` | out | `raft::host_scalar_view<float>` | Sum of squared distances of samples to their closest cluster center. |
| `n_iter` | out | `raft::host_scalar_view<int>` | Number of iterations run. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit_predict`

Compute k-means clustering and predicts cluster index for each sample in the input.

```cpp
void fit_predict(raft::resources const& handle,
const kmeans::params& params,
raft::device_matrix_view<const float, int64_t> X,
std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
std::optional<raft::device_matrix_view<float, int64_t>> centroids,
raft::device_vector_view<int64_t, int64_t> labels,
raft::host_scalar_view<float> inertia,
raft::host_scalar_view<int64_t> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const float, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const float, int64_t>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | inout | `std::optional<raft::device_matrix_view<float, int64_t>>` | Optional [in] When init is InitMethod::Array, use centroids  as the initial cluster centers [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<int64_t, int64_t>` | Index of the cluster each sample in X belongs to. [len = n_samples] |
| `inertia` | out | `raft::host_scalar_view<float>` | Sum of squared distances of samples to their closest cluster center. |
| `n_iter` | out | `raft::host_scalar_view<int64_t>` | Number of iterations run. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit_predict`

Compute k-means clustering and predicts cluster index for each sample in the input.

```cpp
void fit_predict(raft::resources const& handle,
const kmeans::params& params,
raft::device_matrix_view<const double, int> X,
std::optional<raft::device_vector_view<const double, int>> sample_weight,
std::optional<raft::device_matrix_view<double, int>> centroids,
raft::device_vector_view<int, int> labels,
raft::host_scalar_view<double> inertia,
raft::host_scalar_view<int> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const double, int>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const double, int>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | inout | `std::optional<raft::device_matrix_view<double, int>>` | Optional [in] When init is InitMethod::Array, use centroids  as the initial cluster centers [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<int, int>` | Index of the cluster each sample in X belongs to. [len = n_samples] |
| `inertia` | out | `raft::host_scalar_view<double>` | Sum of squared distances of samples to their closest cluster center. |
| `n_iter` | out | `raft::host_scalar_view<int>` | Number of iterations run. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit_predict`

Compute k-means clustering and predicts cluster index for each sample in the input.

```cpp
void fit_predict(raft::resources const& handle,
const kmeans::params& params,
raft::device_matrix_view<const double, int64_t> X,
std::optional<raft::device_vector_view<const double, int64_t>> sample_weight,
std::optional<raft::device_matrix_view<double, int64_t>> centroids,
raft::device_vector_view<int64_t, int64_t> labels,
raft::host_scalar_view<double> inertia,
raft::host_scalar_view<int64_t> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const double, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const double, int64_t>>` | Optional weights for each observation in X. [len = n_samples] |
| `centroids` | inout | `std::optional<raft::device_matrix_view<double, int64_t>>` | Optional [in] When init is InitMethod::Array, use centroids  as the initial cluster centers [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<int64_t, int64_t>` | Index of the cluster each sample in X belongs to. [len = n_samples] |
| `inertia` | out | `raft::host_scalar_view<double>` | Sum of squared distances of samples to their closest cluster center. |
| `n_iter` | out | `raft::host_scalar_view<int64_t>` | Number of iterations run. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit_predict`

Compute balanced k-means clustering and predicts cluster index for each sample in the input.

```cpp
void fit_predict(const raft::resources& handle,
cuvs::cluster::kmeans::balanced_params const& params,
raft::device_matrix_view<const float, int64_t> X,
raft::device_matrix_view<float, int64_t> centroids,
raft::device_vector_view<uint32_t, int64_t> labels);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | `cuvs::cluster::kmeans::balanced_params const&` | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const float, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | inout | `raft::device_matrix_view<float, int64_t>` | Optional [in] When init is InitMethod::Array, use centroids  as the initial cluster centers [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<uint32_t, int64_t>` | Index of the cluster each sample in X belongs to. [len = n_samples] |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit_predict`

Compute balanced k-means clustering and predicts cluster index for each sample in the input.

```cpp
void fit_predict(const raft::resources& handle,
cuvs::cluster::kmeans::balanced_params const& params,
raft::device_matrix_view<const int8_t, int64_t> X,
raft::device_matrix_view<float, int64_t> centroids,
raft::device_vector_view<uint32_t, int64_t> labels);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | `cuvs::cluster::kmeans::balanced_params const&` | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const int8_t, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | inout | `raft::device_matrix_view<float, int64_t>` | Optional [in] When init is InitMethod::Array, use centroids  as the initial cluster centers [out] The generated centroids from the kmeans algorithm are stored at the address pointed by 'centroids'. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<uint32_t, int64_t>` | Index of the cluster each sample in X belongs to. [len = n_samples] |

**Returns**

`void`

<a id="cluster-kmeans-transform"></a>
### cluster::kmeans::transform

Transform X to a cluster-distance space.

```cpp
void transform(raft::resources const& handle,
const kmeans::params& params,
raft::device_matrix_view<const float, int> X,
raft::device_matrix_view<const float, int> centroids,
raft::device_matrix_view<float, int> X_new);
```

Supports L2Expanded, L2SqrtExpanded, L2Unexpanded and L2SqrtUnexpanded through `params.metric`. The unexpanded metrics compute distances directly from coordinate differences, avoiding cancellation for points close to centroids. Input rows are processed in batches controlled by `params.batch_samples`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const float, int>` | Training instances to cluster. The data must be in row-major format [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `X_new` | out | `raft::device_matrix_view<float, int>` | X transformed in the new space. [dim = n_samples x n_clusters] |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::transform`

Transform X to a cluster-distance space.

```cpp
void transform(raft::resources const& handle,
const kmeans::params& params,
raft::device_matrix_view<const double, int> X,
raft::device_matrix_view<const double, int> centroids,
raft::device_matrix_view<double, int> X_new);
```

Supports L2Expanded, L2SqrtExpanded, L2Unexpanded and L2SqrtUnexpanded through `params.metric`. The unexpanded metrics compute distances directly from coordinate differences, avoiding cancellation for points close to centroids. Input rows are processed in batches controlled by `params.batch_samples`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. |
| `params` | in | [`const kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | Parameters for KMeans model. |
| `X` | in | `raft::device_matrix_view<const double, int>` | Training instances to cluster. The data must be in row-major format [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const double, int>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `X_new` | out | `raft::device_matrix_view<double, int>` | X transformed in the new space. [dim = n_samples x n_clusters] |

**Returns**

`void`

<a id="cluster-kmeans-cluster-cost"></a>
### cluster::kmeans::cluster_cost

Compute (optionally weighted) cluster cost

```cpp
void cluster_cost(
const raft::resources& handle,
raft::device_matrix_view<const float, int> X,
raft::device_matrix_view<const float, int> centroids,
raft::host_scalar_view<float> cost,
std::optional<raft::device_vector_view<const float, int>> sample_weight = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle |
| `X` | in | `raft::device_matrix_view<const float, int>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `cost` | out | `raft::host_scalar_view<float>` | Resulting cluster cost |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const float, int>>` | Optional per-sample weights. [len = n_samples]<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::cluster_cost`

Compute cluster cost

```cpp
void cluster_cost(
const raft::resources& handle,
raft::device_matrix_view<const double, int> X,
raft::device_matrix_view<const double, int> centroids,
raft::host_scalar_view<double> cost,
std::optional<raft::device_vector_view<const double, int>> sample_weight = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle |
| `X` | in | `raft::device_matrix_view<const double, int>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const double, int>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `cost` | out | `raft::host_scalar_view<double>` | Resulting cluster cost |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const double, int>>` | Optional per-sample weights. [len = n_samples]<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::cluster_cost`

Compute (optionally weighted) cluster cost

```cpp
void cluster_cost(
const raft::resources& handle,
raft::device_matrix_view<const half, int> X,
raft::device_matrix_view<const float, int> centroids,
raft::host_scalar_view<float> cost,
std::optional<raft::device_vector_view<const float, int>> sample_weight = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle |
| `X` | in | `raft::device_matrix_view<const half, int>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int>` | FP32 cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `cost` | out | `raft::host_scalar_view<float>` | Resulting cluster cost |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const float, int>>` | Optional per-sample FP32 weights. [len = n_samples]<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::cluster_cost`

Compute (optionally weighted) cluster cost

```cpp
void cluster_cost(
const raft::resources& handle,
raft::device_matrix_view<const float, int64_t> X,
raft::device_matrix_view<const float, int64_t> centroids,
raft::host_scalar_view<float> cost,
std::optional<raft::device_vector_view<const float, int64_t>> sample_weight = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle |
| `X` | in | `raft::device_matrix_view<const float, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int64_t>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `cost` | out | `raft::host_scalar_view<float>` | Resulting cluster cost |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const float, int64_t>>` | Optional per-sample weights. [len = n_samples]<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::cluster_cost`

Compute (optionally weighted) cluster cost

```cpp
void cluster_cost(
const raft::resources& handle,
raft::device_matrix_view<const double, int64_t> X,
raft::device_matrix_view<const double, int64_t> centroids,
raft::host_scalar_view<double> cost,
std::optional<raft::device_vector_view<const double, int64_t>> sample_weight = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle |
| `X` | in | `raft::device_matrix_view<const double, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const double, int64_t>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `cost` | out | `raft::host_scalar_view<double>` | Resulting cluster cost |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const double, int64_t>>` | Optional per-sample weights. [len = n_samples]<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::cluster_cost`

Compute (optionally weighted) cluster cost

```cpp
void cluster_cost(
const raft::resources& handle,
raft::device_matrix_view<const half, int64_t> X,
raft::device_matrix_view<const float, int64_t> centroids,
raft::host_scalar_view<float> cost,
std::optional<raft::device_vector_view<const float, int64_t>> sample_weight = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle |
| `X` | in | `raft::device_matrix_view<const half, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int64_t>` | FP32 cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `cost` | out | `raft::host_scalar_view<float>` | Resulting cluster cost |
| `sample_weight` | in | `std::optional<raft::device_vector_view<const float, int64_t>>` | Optional per-sample FP32 weights. [len = n_samples]<br />Default: `std::nullopt`. |

**Returns**

`void`

## Multi-GPU / out-of-core k-means fit (multiple partitions per rank)

**Additional overload:** `cluster::kmeans::fit`

Multi-GPU k-means fit with one or more local data partitions per rank.

```cpp
void fit(
raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
const std::vector<raft::device_matrix_view<const float, int>>& X_parts,
const std::optional<std::vector<raft::device_vector_view<const float, int>>>& sample_weight_parts,
raft::device_matrix_view<float, int> centroids,
raft::host_scalar_view<float> inertia,
raft::host_scalar_view<int> n_iter);
```

Each rank supplies its local training data as a vector of partitions. For host-resident partitions the implementation streams each partition using `params.device_buffer_samples` (per rank). For device-resident partitions `device_buffer_samples` is ignored and each local partition is processed in full. Host partitions spanning multiple batches are double-buffered when an auxiliary stream is available. Each rank needs one auxiliary stream for transfer/compute overlap; otherwise execution uses one input buffer and is correct but serialized. Pageable and unregistered `mmap`-backed partitions use bounded pinned host staging buffers; already pinned partitions are transferred directly. Overlap depends on the host reader supplying batches fast enough for the GPU. A per-device memory pool is also recommended. With `raft::device_resources_snmg`, configure these before `fit` with `handle.set_stream_pool(1)` and `handle.set_memory_pool(percent)`; both calls apply the setting to every device managed by the handle. With independently managed per-rank resources, configure the stream pool and current RMM memory resource in each process.

The active backend is selected by the resources attached to `handle`:

- When `raft::resource::is_multi_gpu(handle)` is true (SNMG clique), the call must be issued from inside an OpenMP region with one thread per rank in the clique.
- Otherwise, multi-process NCCL comms must be initialized on the handle (`raft::resource::comms_initialized(handle)`); each process supplies its own local partitions.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | The raft handle. Must have NCCL comms or a SNMG clique initialized. |
| `params` | in | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) | K-means parameters. For host-resident partitions the per-rank streaming batch size is read from `params.device_buffer_samples`; it is ignored for device-resident partitions. |
| `X_parts` | in | `const std::vector<raft::device_matrix_view<const float, int>>&` | Per-partition local data on this rank. Each entry is [n_rows_i x n_features]. |
| `sample_weight_parts` | in | `const std::optional<std::vector<raft::device_vector_view<const float, int>>>&` | Optional per-partition row weights with one vector per data partition. |
| `centroids` | inout | `raft::device_matrix_view<float, int>` | Device matrix [n_clusters x n_features]. On entry, used as the initial centers when `params.init == InitMethod::Array`. On return, holds the converged centroids. |
| `inertia` | out | `raft::host_scalar_view<float>` | Host scalar receiving the final clustering cost. |
| `n_iter` | out | `raft::host_scalar_view<int>` | Host scalar receiving the iteration count at which the run terminated. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Multi-GPU k-means fit.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
const std::vector<raft::device_matrix_view<const float, int64_t>>& X_parts,
const std::optional<std::vector<raft::device_vector_view<const float, int64_t>>>&
sample_weight_parts,
raft::device_matrix_view<float, int64_t> centroids,
raft::host_scalar_view<float> inertia,
raft::host_scalar_view<int64_t> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) |  |
| `X_parts` |  | `const std::vector<raft::device_matrix_view<const float, int64_t>>&` |  |
| `sample_weight_parts` |  | `const std::optional<std::vector<raft::device_vector_view<const float, int64_t>>>&` |  |
| `centroids` |  | `raft::device_matrix_view<float, int64_t>` |  |
| `inertia` |  | `raft::host_scalar_view<float>` |  |
| `n_iter` |  | `raft::host_scalar_view<int64_t>` |  |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Multi-GPU k-means fit.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
const std::vector<raft::device_matrix_view<const double, int>>& X_parts,
const std::optional<std::vector<raft::device_vector_view<const double, int>>>&
sample_weight_parts,
raft::device_matrix_view<double, int> centroids,
raft::host_scalar_view<double> inertia,
raft::host_scalar_view<int> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) |  |
| `X_parts` |  | `const std::vector<raft::device_matrix_view<const double, int>>&` |  |
| `sample_weight_parts` |  | `const std::optional<std::vector<raft::device_vector_view<const double, int>>>&` |  |
| `centroids` |  | `raft::device_matrix_view<double, int>` |  |
| `inertia` |  | `raft::host_scalar_view<double>` |  |
| `n_iter` |  | `raft::host_scalar_view<int>` |  |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Multi-GPU k-means fit.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
const std::vector<raft::device_matrix_view<const double, int64_t>>& X_parts,
const std::optional<std::vector<raft::device_vector_view<const double, int64_t>>>&
sample_weight_parts,
raft::device_matrix_view<double, int64_t> centroids,
raft::host_scalar_view<double> inertia,
raft::host_scalar_view<int64_t> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) |  |
| `X_parts` |  | `const std::vector<raft::device_matrix_view<const double, int64_t>>&` |  |
| `sample_weight_parts` |  | `const std::optional<std::vector<raft::device_vector_view<const double, int64_t>>>&` |  |
| `centroids` |  | `raft::device_matrix_view<double, int64_t>` |  |
| `inertia` |  | `raft::host_scalar_view<double>` |  |
| `n_iter` |  | `raft::host_scalar_view<int64_t>` |  |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Multi-GPU / out-of-core k-means fit.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
const std::vector<raft::host_matrix_view<const float, int64_t>>& X_parts,
const std::optional<std::vector<raft::host_vector_view<const float, int64_t>>>&
sample_weight_parts,
raft::device_matrix_view<float, int64_t> centroids,
raft::host_scalar_view<float> inertia,
raft::host_scalar_view<int64_t> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) |  |
| `X_parts` |  | `const std::vector<raft::host_matrix_view<const float, int64_t>>&` |  |
| `sample_weight_parts` |  | `const std::optional<std::vector<raft::host_vector_view<const float, int64_t>>>&` |  |
| `centroids` |  | `raft::device_matrix_view<float, int64_t>` |  |
| `inertia` |  | `raft::host_scalar_view<float>` |  |
| `n_iter` |  | `raft::host_scalar_view<int64_t>` |  |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::fit`

Multi-GPU / out-of-core k-means fit.

```cpp
void fit(raft::resources const& handle,
const cuvs::cluster::kmeans::params& params,
const std::vector<raft::host_matrix_view<const double, int64_t>>& X_parts,
const std::optional<std::vector<raft::host_vector_view<const double, int64_t>>>&
sample_weight_parts,
raft::device_matrix_view<double, int64_t> centroids,
raft::host_scalar_view<double> inertia,
raft::host_scalar_view<int64_t> n_iter);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::cluster::kmeans::params&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-params) |  |
| `X_parts` |  | `const std::vector<raft::host_matrix_view<const double, int64_t>>&` |  |
| `sample_weight_parts` |  | `const std::optional<std::vector<raft::host_vector_view<const double, int64_t>>>&` |  |
| `centroids` |  | `raft::device_matrix_view<double, int64_t>` |  |
| `inertia` |  | `raft::host_scalar_view<double>` |  |
| `n_iter` |  | `raft::host_scalar_view<int64_t>` |  |

**Returns**

`void`

## k-means API helpers

<a id="cluster-kmeans-helpers-find-k"></a>
### cluster::kmeans::helpers::find_k

Automatically find the optimal value of k using a binary search. This method maximizes the Calinski-Harabasz Index while minimizing the per-cluster inertia.

```cpp
void find_k(raft::resources const& handle,
raft::device_matrix_view<const float, int> X,
raft::host_scalar_view<int> best_k,
raft::host_scalar_view<float> inertia,
raft::host_scalar_view<int> n_iter,
int kmax,
int kmin    = 1,
int maxiter = 100,
float tol   = 1e-3);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` | raft handle |
| `X` |  | `raft::device_matrix_view<const float, int>` | input observations (shape n_samples, n_dims) |
| `best_k` |  | `raft::host_scalar_view<int>` | best k found from binary search |
| `inertia` |  | `raft::host_scalar_view<float>` | inertia of best k found |
| `n_iter` |  | `raft::host_scalar_view<int>` | number of iterations used to find best k |
| `kmax` |  | `int` | maximum k to try in search |
| `kmin` |  | `int` | minimum k to try in search (should be &gt;= 1)<br />Default: `1`. |
| `maxiter` |  | `int` | maximum number of iterations to run<br />Default: `100`. |
| `tol` |  | `float` | tolerance for early stopping convergence<br />Default: `1e-3`. |

**Returns**

`void`

## Experimental SuperKMeans APIs

<a id="cluster-kmeans-experimental-superkmeans-params"></a>
### cluster::kmeans::experimental::superkmeans_params

Simple object to specify hyper-parameters to the SuperKMeans algorithm.

SuperKMeans is Lloyd's k-means with a pruned assignment step: the first iteration assigns every row with the fused 1-NN over all dimensions; later iterations compute partial distances over the first 256 dimensions, discard centroids that are unlikely to beat a row's current one (the ADSampling bound, without its random rotation), and finish the remaining dimensions only for the survivors.

`fit` and `fit_predict` raise an error for inputs with 256 or fewer clusters or 1024 or fewer dimensions. They also require row strides divisible by 16 bytes, 16-byte-aligned dataset and centroid pointers, and a build and device that provide the pruning kernel. For inputs that cannot use pruning, call Lloyd's k-means explicitly through `cuvs::cluster::kmeans::fit` with `cuvs::cluster::kmeans::params`.

The number of clusters is taken from the `centroids` argument. The start centroids are rows sampled at random, as with kmeans::params::InitMethod::Random; all `n_iters` iterations run (there is no convergence test), and an empty cluster keeps its previous centroid.

Pruning is approximate and can discard the true nearest centroid. The first filter uses FP16 tensor cores for both float and half input; surviving candidates are refined in FP32 over subsequent tiles of up to 256 dimensions, with further pruning between tiles.

Prediction uses full nearest-centroid assignment without pruning. Returned labels and optional inertia are computed with a full assignment against the final centroids.

The following metrics are currently supported:

- L2Expanded

```cpp
struct superkmeans_params : base_params {
  uint32_t n_iters;
  raft::random::RngState rng_state;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `n_iters` | `uint32_t` | Number of training iterations (default 10). |
| `rng_state` | `raft::random::RngState` | Seed to the random number generator (the start rows); default seed 0. |

<a id="cluster-kmeans-experimental-fit"></a>
### cluster::kmeans::experimental::fit

Find clusters with the SuperKMeans algorithm.

```cpp
void fit(const raft::resources& handle,
cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
raft::device_matrix_view<const float, int64_t> X,
raft::device_matrix_view<float, int64_t> centroids,
std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | [`cuvs::cluster::kmeans::experimental::superkmeans_params const&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-experimental-superkmeans-params) | Parameters for SuperKMeans. |
| `X` | in | `raft::device_matrix_view<const float, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | out | `raft::device_matrix_view<float, int64_t>` | The generated centroids. [dim = n_clusters x n_features] |
| `inertia` | out | `std::optional<raft::host_scalar_view<float>>` | Sum of squared distances of samples to their closest cluster center. Synchronize the handle's stream before reading or releasing the host scalar.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::experimental::fit`

Find clusters with the SuperKMeans algorithm.

```cpp
void fit(const raft::resources& handle,
cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
raft::device_matrix_view<const half, int64_t> X,
raft::device_matrix_view<float, int64_t> centroids,
std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);
```

With half input the distance GEMMs run on FP16 tensor cores against an FP16 copy of the centroids, which are accumulated and returned in FP32.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | [`cuvs::cluster::kmeans::experimental::superkmeans_params const&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-experimental-superkmeans-params) | Parameters for SuperKMeans. |
| `X` | in | `raft::device_matrix_view<const half, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | out | `raft::device_matrix_view<float, int64_t>` | The generated centroids. [dim = n_clusters x n_features] |
| `inertia` | out | `std::optional<raft::host_scalar_view<float>>` | Sum of squared distances of samples to their closest cluster center. Synchronize the handle's stream before reading or releasing the host scalar.<br />Default: `std::nullopt`. |

**Returns**

`void`

<a id="cluster-kmeans-experimental-predict"></a>
### cluster::kmeans::experimental::predict

Predict the closest cluster each sample in X belongs to, for SuperKMeans centroids.

```cpp
void predict(const raft::resources& handle,
cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
raft::device_matrix_view<const float, int64_t> X,
raft::device_matrix_view<const float, int64_t> centroids,
raft::device_vector_view<uint32_t, int64_t> labels);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | [`cuvs::cluster::kmeans::experimental::superkmeans_params const&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-experimental-superkmeans-params) | Parameters for SuperKMeans. |
| `X` | in | `raft::device_matrix_view<const float, int64_t>` | New data to predict. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int64_t>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<uint32_t, int64_t>` | Index of the closest centroid for each sample. [len = n_samples] |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::experimental::predict`

Predict the closest cluster each sample in X belongs to, for SuperKMeans centroids.

```cpp
void predict(const raft::resources& handle,
cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
raft::device_matrix_view<const half, int64_t> X,
raft::device_matrix_view<const float, int64_t> centroids,
raft::device_vector_view<uint32_t, int64_t> labels);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | [`cuvs::cluster::kmeans::experimental::superkmeans_params const&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-experimental-superkmeans-params) | Parameters for SuperKMeans. |
| `X` | in | `raft::device_matrix_view<const half, int64_t>` | New data to predict. [dim = n_samples x n_features] |
| `centroids` | in | `raft::device_matrix_view<const float, int64_t>` | Cluster centroids. The data must be in row-major format. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<uint32_t, int64_t>` | Index of the closest centroid for each sample. [len = n_samples] |

**Returns**

`void`

<a id="cluster-kmeans-experimental-fit-predict"></a>
### cluster::kmeans::experimental::fit_predict

Compute SuperKMeans clusters and predict the cluster index of each sample.

```cpp
void fit_predict(const raft::resources& handle,
cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
raft::device_matrix_view<const float, int64_t> X,
raft::device_matrix_view<float, int64_t> centroids,
raft::device_vector_view<uint32_t, int64_t> labels,
std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | [`cuvs::cluster::kmeans::experimental::superkmeans_params const&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-experimental-superkmeans-params) | Parameters for SuperKMeans. |
| `X` | in | `raft::device_matrix_view<const float, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | out | `raft::device_matrix_view<float, int64_t>` | The generated centroids. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<uint32_t, int64_t>` | Index of the closest centroid for each sample. [len = n_samples] |
| `inertia` | out | `std::optional<raft::host_scalar_view<float>>` | Sum of squared distances of samples to their closest cluster center. Synchronize the handle's stream before reading or releasing the host scalar.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `cluster::kmeans::experimental::fit_predict`

Compute SuperKMeans clusters and predict the cluster index of each sample.

```cpp
void fit_predict(const raft::resources& handle,
cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
raft::device_matrix_view<const half, int64_t> X,
raft::device_matrix_view<float, int64_t> centroids,
raft::device_vector_view<uint32_t, int64_t> labels,
std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `const raft::resources&` | The raft handle. |
| `params` | in | [`cuvs::cluster::kmeans::experimental::superkmeans_params const&`](/api-reference/cpp-api-cluster-kmeans#cluster-kmeans-experimental-superkmeans-params) | Parameters for SuperKMeans. |
| `X` | in | `raft::device_matrix_view<const half, int64_t>` | Training instances to cluster. The data must be in row-major format. [dim = n_samples x n_features] |
| `centroids` | out | `raft::device_matrix_view<float, int64_t>` | The generated centroids. [dim = n_clusters x n_features] |
| `labels` | out | `raft::device_vector_view<uint32_t, int64_t>` | Index of the closest centroid for each sample. [len = n_samples] |
| `inertia` | out | `std::optional<raft::host_scalar_view<float>>` | Sum of squared distances of samples to their closest cluster center. Synchronize the handle's stream before reading or releasing the host scalar.<br />Default: `std::nullopt`. |

**Returns**

`void`
