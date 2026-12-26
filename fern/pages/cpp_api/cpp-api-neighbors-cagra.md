---
slug: api-reference/cpp-api-neighbors-cagra
---

# Cagra

_Source header: `cuvs/neighbors/cagra.hpp`_

## CAGRA index search parameters

<a id="neighbors-cagra-search-algo"></a>
### neighbors::cagra::search_algo

CAGRA index search parameters

```cpp
enum class search_algo {
  SINGLE_CTA = 0,
  MULTI_CTA = 1,
  MULTI_KERNEL = 2,
  AUTO = 100
};
```

**Values**

| Name | Value |
| --- | --- |
| `SINGLE_CTA` | `0` |
| `MULTI_CTA` | `1` |
| `MULTI_KERNEL` | `2` |
| `AUTO` | `100` |

<a id="neighbors-cagra-graph-storage-kind"></a>
### neighbors::cagra::graph_storage_kind

Graph representation used by a CAGRA index.

```cpp
enum class graph_storage_kind {
  device = 0,
  tiered = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `device` | `0` |
| `tiered` | `1` |

<a id="neighbors-cagra-tiered-graph-params"></a>
### neighbors::cagra::tiered_graph_params

Experimental GPU/CPU graph layout. The budget excludes datasets and search workspaces.

```cpp
struct tiered_graph_params {
  std::size_t device_graph_budget_bytes;
  std::uint16_t node_per_cacheline;
  bool grouping_enabled;
  std::uint32_t n_groups;
  std::uint16_t n_bits;
  double balance_tolerance;
  std::size_t training_rows;
  std::size_t assignment_batch_rows;
  std::uint32_t kmeans_n_iters;
  bool validate;
  std::uint32_t num_seeds;
  std::size_t seed_training_rows;
  std::uint64_t seed;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `device_graph_budget_bytes` | `std::size_t` | Maximum packed resident graph bytes, excluding datasets and queues. Zero stores all edges on host. |
| `node_per_cacheline` | `std::uint16_t` | Consecutive nodes per packed row: [1, 64] with grouping, [1, 32] without grouping. |
| `grouping_enabled` | `bool` | Group and reorder nodes for locality; false retains the rank-only layout. |
| `n_groups` | `std::uint32_t` | Final group count, at most 65,536. Zero uses one group if IDs fit; otherwise ceil(N * (1 + balance_tolerance) / 2^b). Each k-means node has at most 16 children. |
| `n_bits` | `std::uint16_t` | Local-ID width. Zero selects min(24, max(4, align_up_4(ceil(log2(N))))). Explicit widths must be in [1, 32]. |
| `balance_tolerance` | `double` | Allowed relative deviation from average group size, in the open interval (0, 1). Hard ID capacity still applies. |
| `training_rows` | `std::size_t` | Maximum sample rows per k-means node. Zero shares a 160,000-row budget by subtree leaf count, bounded by 256 to 10,000 rows per child and actual node size. |
| `assignment_batch_rows` | `std::size_t` | Rows assigned per GPU batch. Zero targets a 256 MiB vector buffer; distance/label buffers and host capacity-repair storage are additional. |
| `kmeans_n_iters` | `std::uint32_t` | Positive number of balanced k-means training iterations. |
| `validate` | `bool` | Verify encoded edges after rearrangement; intended for tests and small builds. |
| `num_seeds` | `std::uint32_t` | Number of medoid seeds generated at build time; zero disables seed generation. |
| `seed_training_rows` | `std::size_t` | Rows sampled to train seed centroids. Zero selects an automatic limit. |
| `seed` | `std::uint64_t` | Deterministic seed for rotating the uniform k-means training sample. |

<a id="neighbors-cagra-tiered-search-params"></a>
### neighbors::cagra::tiered_search_params

Experimental tiered search and reusable host queue settings.

```cpp
struct tiered_search_params {
  std::uint32_t num_seeds;
  float sync_window_scale;
  std::uint32_t sync_drop_threshold;
  std::uint32_t num_queues;
  std::uint32_t empty_pause;
  bool collect_statistics;
  bool keep_pollers_running;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `num_seeds` | `std::uint32_t` | Maximum number of stored medoid seeds used per query; zero uses random initialization. |
| `sync_window_scale` | `float` | Scale for the adaptive deferred-cross-edge synchronization window. |
| `sync_drop_threshold` | `std::uint32_t` | Parent-position drop that forces synchronization of a submitted cross-edge request. |
| `num_queues` | `std::uint32_t` | Positive number of independent GPU-to-CPU command queues. |
| `empty_pause` | `std::uint32_t` | Number of CPU pause instructions after an empty poll; zero disables this pause. |
| `collect_statistics` | `bool` | Collect aggregate queue and polling counters. |
| `keep_pollers_running` | `bool` | Keep pollers active between calls for low latency. Consumes host CPU while idle. |

<a id="neighbors-cagra-search-params"></a>
### neighbors::cagra::search_params

CAGRA search parameters.

**Note:** The optional tiered settings change this struct's C++ ABI, including builds with<br />FlowANN disabled. Rebuild consumers with headers matching the linked cuVS library.

```cpp
struct search_params : cuvs::neighbors::search_params {
  size_t max_queries;
  size_t itopk_size;
  size_t max_iterations;
  search_algo algo;
  size_t team_size;
  size_t search_width;
  size_t min_iterations;
  size_t thread_block_size;
  hash_mode hashmap_mode;
  size_t hashmap_min_bitlen;
  float hashmap_max_fill_rate;
  uint32_t num_random_samplings;
  uint64_t rand_xor_mask;
  bool persistent;
  float persistent_lifetime;
  float persistent_device_usage;
  float filtering_rate;
  internal_dtype smem_dtype;
  std::optional<tiered_search_params> tiered;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `max_queries` | `size_t` | Maximum number of queries to search at the same time (batch size). Auto select when 0. |
| `itopk_size` | `size_t` | Number of intermediate search results retained during the search.<br /><br />This is the main knob to adjust trade off between accuracy and search speed. Higher values improve the search accuracy. |
| `max_iterations` | `size_t` | Upper limit of search iterations. Auto select when 0. |
| `algo` | [`search_algo`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-search-algo) | Which search implementation to use. |
| `team_size` | `size_t` | Number of threads used to calculate a single distance. 4, 8, 16, or 32. |
| `search_width` | `size_t` | Number of graph nodes to select as the starting point for the search in each iteration. aka search width? |
| `min_iterations` | `size_t` | Lower limit of search iterations. |
| `thread_block_size` | `size_t` | Thread block size. 0, 64, 128, 256, 512, 1024. Auto selection when 0. |
| `hashmap_mode` | `hash_mode` | Hashmap type. Auto selection when AUTO. |
| `hashmap_min_bitlen` | `size_t` | Lower limit of hashmap bit length. More than 8. |
| `hashmap_max_fill_rate` | `float` | Upper limit of hashmap fill rate. More than 0.1, less than 0.9. |
| `num_random_samplings` | `uint32_t` | Number of iterations of initial random seed node selection. 1 or more. |
| `rand_xor_mask` | `uint64_t` | Bit mask used for initial random seed node selection. |
| `persistent` | `bool` | Whether to use the persistent version of the kernel (only SINGLE_CTA is supported a.t.m.) |
| `persistent_lifetime` | `float` | Persistent kernel: time in seconds before the kernel stops if no requests received. |
| `persistent_device_usage` | `float` | Set the fraction of maximum grid size used by persistent kernel. Value 1.0 means the kernel grid size is maximum possible for the selected device. The value must be greater than 0.0 and not greater than 1.0.<br /><br />One may need to run other kernels alongside this persistent kernel. This parameter can be used to reduce the grid size of the persistent kernel to leave a few SMs idle.<br />Note: running any other work on GPU alongside with the persistent kernel makes the setup fragile.<br />- Running another kernel in another thread usually works, but no progress guaranteed<br />- Any CUDA allocations block the context (this issue may be obscured by using pools)<br />- Memory copies to not-pinned host memory may block the context<br /><br />Even when we know there are no other kernels working at the same time, setting kDeviceUsage to 1.0 surprisingly sometimes hurts performance. Proceed with care. If you suspect this is an issue, you can reduce this number to ~0.9 without a significant impact on the throughput. |
| `filtering_rate` | `float` | A parameter indicating the rate of nodes to be filtered-out, when filtering is used. The value must be equal to or greater than 0.0 and less than 1.0. Default value is negative, in which case the filtering rate is automatically calculated when possible. For `filtering::udf_filter`, CAGRA uses `udf_filter::filtering_rate` when this value is negative. If both values are negative, CAGRA assumes 0.0 because a UDF's selectivity cannot be inferred from the source string. |
| `smem_dtype` | `internal_dtype` | Data type of the query vector and codebook table on shared memory. Currently, only VPQ supports FP8. * |
| `tiered` | [`std::optional<tiered_search_params>`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-tiered-search-params) | Settings for tiered indexes. Must be unset for ordinary device-graph indexes; search throws otherwise. Tiered indexes use default settings when this is unset. |

## CAGRA index build parameters

<a id="neighbors-vpq-params"></a>
### neighbors::vpq_params

Parameters for VPQ compression.

```cpp
struct vpq_params {
  uint32_t pq_bits;
  uint32_t pq_dim;
  uint32_t vq_n_centers;
  uint32_t kmeans_n_iters;
  double vq_kmeans_trainset_fraction;
  double pq_kmeans_trainset_fraction;
  cuvs::cluster::kmeans::kmeans_type pq_kmeans_type;
  uint32_t max_train_points_per_pq_code;
  uint32_t max_train_points_per_vq_cluster;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `pq_bits` | `uint32_t` | The bit length of the vector element after compression by PQ.<br /><br />Possible values: [4, 5, 6, 7, 8].<br /><br />Hint: the smaller the 'pq_bits', the smaller the index size and the better the search performance, but the lower the recall. |
| `pq_dim` | `uint32_t` | The dimensionality of the vector after compression by PQ. When zero, an optimal value is selected using a heuristic.<br /><br />TODO: at the moment `dim` must be a multiple `pq_dim`. |
| `vq_n_centers` | `uint32_t` | Vector Quantization (VQ) codebook size - number of "coarse cluster centers". When zero, an optimal value is selected using a heuristic. |
| `kmeans_n_iters` | `uint32_t` | The number of iterations searching for kmeans centers (both VQ & PQ phases). |
| `vq_kmeans_trainset_fraction` | `double` | The fraction of data to use during iterative kmeans building (VQ phase). When zero, an optimal value is selected using a heuristic. |
| `pq_kmeans_trainset_fraction` | `double` | The fraction of data to use during iterative kmeans building (PQ phase). When zero, an optimal value is selected using a heuristic. |
| `pq_kmeans_type` | [`cuvs::cluster::kmeans::kmeans_type`](/api-reference/cpp-api-neighbors-common#cluster-kmeans-kmeans-type) | Type of k-means algorithm for PQ training. Balanced k-means tends to be faster than regular k-means for PQ training, for problem sets where the number of points per cluster are approximately equal. Regular k-means may be better for skewed cluster distributions. |
| `max_train_points_per_pq_code` | `uint32_t` | The max number of data points to use per PQ code during PQ codebook training. Using more data points per PQ code may increase the quality of PQ codebook but may also increase the build time. We will use `pq_n_centers * max_train_points_per_pq_code` training points to train each PQ codebook. |
| `max_train_points_per_vq_cluster` | `uint32_t` | The max number of data points to use per VQ cluster during training. |

<a id="graph-build-params-t"></a>
### graph_build_params_t

CAGRA index build parameters

```cpp
using graph_build_params_t = std::variant<std::monostate,
graph_build_params::ivf_pq_params,
graph_build_params::nn_descent_params,
graph_build_params::ace_params,
graph_build_params::iterative_search_params,
graph_build_params::brute_force_params,
graph_build_params::gpipnn_params>;
```

<a id="neighbors-cagra-hnsw-heuristic-type"></a>
### neighbors::cagra::hnsw_heuristic_type

A strategy for selecting the graph build parameters based on similar HNSW index parameters.

Define how `cagra::index_params::from_hnsw_params` should construct a graph to construct a graph that is to be converted to (used by) a CPU HNSW index.

```cpp
enum class hnsw_heuristic_type : uint32_t {
  SIMILAR_SEARCH_PERFORMANCE = 0,
  SAME_GRAPH_FOOTPRINT = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `SIMILAR_SEARCH_PERFORMANCE` | `0` |
| `SAME_GRAPH_FOOTPRINT` | `1` |

<a id="neighbors-cagra-index-params"></a>
### neighbors::cagra::index_params

CAGRA index construction parameters.

**Note:** The graph storage selector and optional tiered settings change this struct's C++ ABI,<br />including builds with FlowANN disabled. Rebuild consumers against matching cuVS headers.

```cpp
struct index_params : cuvs::neighbors::index_params {
  size_t intermediate_graph_degree;
  size_t graph_degree;
  double variable_graph_degree_fraction;
  graph_build_params_t graph_build_params;
  bool guarantee_connectivity;
  bool attach_dataset_on_build;
  graph_storage_kind graph_storage;
  std::optional<tiered_graph_params> tiered;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `intermediate_graph_degree` | `size_t` | Degree of input graph for pruning. |
| `graph_degree` | `size_t` | Degree of output graph. |
| `variable_graph_degree_fraction` | `double` | Fraction of output graph_degree to define the minimum output graph degree, allowing variable-degree neighbor graphs.<br /><br />This fraction is used as the target for low-detour edges during the pruning step. Must be in (0, 1]. The default value of 1.0 disables variable-degree logic (normal CAGRA behavior). Values &lt; 1.0 enable variable-degree graphs: the optimize step finds the minimum detour threshold that covers at least ceil(graph_degree * fraction) edges per node, then lets reverse edges expand the degree further. Unused slots are filled with a sentinel value (`kInvalidNeighbor`).<br /><br />This is intended for the CAGRA-to-HNSW conversion pipeline: the resulting graph, when imported into hnswlib, produces variable-degree neighbor lists similar to natively-built HNSW graphs. Do not use this with CAGRA's native GPU search. |
| `graph_build_params` | [`graph_build_params_t`](/api-reference/cpp-api-neighbors-cagra#graph-build-params-t) | Parameters for graph building.<br /><br />Set ivf_pq_params, nn_descent_params, ace_params, iterative_search_params or gpipnn_params to select the graph build algorithm and control their parameters. The default (std::monostate) is to use a heuristic to decide the algorithm and its parameters.<br /><br />GPiPNN differs from the others in four ways that affect the parameters around it. It prunes to `graph_degree` itself rather than handing an intermediate graph to `optimize()`, so `intermediate_graph_degree` is unused and `guarantee_connectivity` cannot be honoured; it supports only L2Expanded and CosineExpanded; it takes the dataset exactly as `gpipnn::build_graph` needs it -- device-resident, with contiguous rows and an even number of columns -- and rejects anything else rather than silently copying the dataset into shape on your behalf; and it requires compute capability 8.0 or newer. Asking for it on hardware where it cannot run falls back to NN-descent with a warning rather than failing, since the point of this field is to choose among interchangeable builders. |
| `guarantee_connectivity` | `bool` | Whether to use MST optimization to guarantee graph connectivity. |
| `attach_dataset_on_build` | `bool` | Whether to attach the dataset to the index after graph construction, i.e.:<br /><br />- `true` (default) means `build` attaches the input dataset as a **non-owning view** to the index. The caller is responsible for keeping the underlying dataset storage alive for as long as the index is used. A device-backed index is ready to search immediately; a host-backed index retains the dataset for operations such as serialization but is not searchable.<br />- `false` means `build` only builds the graph and the caller is expected to attach a dataset separately via `cuvs::neighbors::cagra::update_dataset` before searching.<br /><br />Unlike the legacy behavior, no copy of the dataset is made: the index always stores a view. Setting `attach_dataset_on_build = false` is useful when the caller needs to apply specific memory placement or transformation (e.g. moving to managed memory) before attaching.<br /><br />Host indexes are not directly searchable. Call the type-changing `update_dataset` with a user-provided device-padded dataset view to obtain a search-ready `device_padded_index`. Disk-based ACE builds manage file-backed dataset state separately and ignore this flag. |
| `graph_storage` | [`graph_storage_kind`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-graph-storage-kind) | Ordinary device graph by default; tiered storage is experimental and opt-in. |
| `tiered` | [`std::optional<tiered_graph_params>`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-tiered-graph-params) | A zero tiered graph budget stores all graph edges on the host. |

<a id="neighbors-cagra-index-params-graph-build-heuristic"></a>
### neighbors::cagra::index_params::graph_build_heuristic

Select the graph build algorithm and its parameters for a dataset.

```cpp
static graph_build_params_t graph_build_heuristic(
raft::matrix_extent<int64_t> dataset,
size_t intermediate_graph_degree,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
size_t build_quality                = 7);
```

This is the main CAGRA build heuristic: it chooses between NN-descent and IVF-PQ based on the dataset size and tunes their parameters based on the target intermediate graph degree and the requested build quality. It returns the `graph_build_params` variant only; the caller is responsible for setting `graph_degree` / `intermediate_graph_degree`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `dataset` |  | `raft::matrix_extent<int64_t>` | The shape of the input dataset |
| `intermediate_graph_degree` |  | `size_t` | The intermediate (kNN) graph degree the build should target.<br />Note: the intermediate graph degree must be not smaller than the output graph degree; a good practice is to have it 1.5x to 2x of the desired graph_degree and a multiple of 32. |
| `metric` |  | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | The distance metric to search<br />Default: `cuvs::distance::DistanceType::L2Expanded`. |
| `build_quality` |  | `size_t` | Higher values increase the build quality (and cost) up to a point. Any value is valid, but values below 20 are the most practical (default = 7).<br />Default: `7`. |

**Returns**

[`static graph_build_params_t`](/api-reference/cpp-api-neighbors-cagra#graph-build-params-t)

<a id="neighbors-cagra-index-params-from-dataset"></a>
### neighbors::cagra::index_params::from_dataset

Create CAGRA index parameters heuristically tuned for a dataset.

```cpp
static cagra::index_params from_dataset(
raft::matrix_extent<int64_t> dataset,
size_t graph_degree                 = 64,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
size_t build_quality                = 7);
```

Returns default CAGRA `index_params` with `graph_build_params` selected by `graph_build_heuristic` for the given dataset.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `dataset` |  | `raft::matrix_extent<int64_t>` | The shape of the input dataset |
| `graph_degree` |  | `size_t` | Degree of the output graph.<br />Default: `64`. |
| `metric` |  | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | The distance metric to search<br />Default: `cuvs::distance::DistanceType::L2Expanded`. |
| `build_quality` |  | `size_t` | Higher values increase the build quality (and cost) up to a point. Any value is valid, but values below 20 are the most practical (default = 7).<br /><br />Default: `7`. |

**Returns**

[`static cagra::index_params`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params)

<a id="neighbors-cagra-index-params-from-hnsw-params"></a>
### neighbors::cagra::index_params::from_hnsw_params

Create a CAGRA index parameters compatible with HNSW index

```cpp
static cagra::index_params from_hnsw_params(
raft::matrix_extent<int64_t> dataset,
int M,
int ef_construction,
hnsw_heuristic_type heuristic       = hnsw_heuristic_type::SIMILAR_SEARCH_PERFORMANCE,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded);
```

* IMPORTANT NOTE *

The reference HNSW index and the corresponding from-CAGRA generated HNSW index will NOT produce exactly the same recalls and QPS for the same parameter `ef`. The graphs are different internally. Depending on the selected heuristics, the CAGRA-produced graph's QPS-Recall curve may be shifted along the curve right or left. See the heuristics descriptions for more details.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `dataset` |  | `raft::matrix_extent<int64_t>` | The shape of the input dataset |
| `M` |  | `int` | HNSW index parameter M |
| `ef_construction` |  | `int` | HNSW index parameter ef_construction |
| `heuristic` |  | [`hnsw_heuristic_type`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-hnsw-heuristic-type) | The heuristic to use for selecting the graph build parameters<br />Default: `hnsw_heuristic_type::SIMILAR_SEARCH_PERFORMANCE`. |
| `metric` |  | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | The distance metric to search<br /><br />Default: `cuvs::distance::DistanceType::L2Expanded`. |

**Returns**

[`static cagra::index_params`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params)

## Types

<a id="neighbors-graph-build-params-iterative-search-params"></a>
### neighbors::graph_build_params::iterative_search_params

Parameters for the iterative CAGRA graph build algorithm.

Inherits from cagra::search_params so that all search tuning knobs (search_width, max_iterations, itopk_size, etc.) are available for controlling the search-and-optimize loop during graph construction. The defaults are tuned for the build loop (e.g. search_width=1, max_iterations=8) and may differ from the regular search defaults.

```cpp
struct iterative_search_params;
```

<a id="neighbors-graph-build-params-ace-params"></a>
### neighbors::graph_build_params::ace_params

Specialized parameters for ACE (Augmented Core Extraction) graph build

```cpp
struct ace_params {
  size_t npartitions;
  size_t ef_construction;
  std::string build_dir;
  bool use_disk;
  double max_host_memory_gb;
  double max_gpu_memory_gb;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `npartitions` | `size_t` | Number of partitions for ACE (Augmented Core Extraction) partitioned build.<br /><br />When set to 0 (default), the number of partitions is automatically derived based on available host and GPU memory to maximize partition size while ensuring the build fits in memory.<br /><br />Small values might improve recall but potentially degrade performance and increase memory usage. Partitions should not be too small to prevent issues in KNN graph construction. The partition size is on average 2 * (n_rows / npartitions) * dim * sizeof(T). 2 is because of the core and augmented vectors. Please account for imbalance in the partition sizes (up to 3x in our tests).<br /><br />If the specified number of partitions results in partitions that exceed available memory, the value will be automatically increased to fit memory constraints and a warning will be issued. |
| `ef_construction` | `size_t` | The index quality for the ACE build.<br /><br />Bigger values increase the index quality. At some point, increasing this will no longer improve the quality. |
| `build_dir` | `std::string` | Directory to store ACE build artifacts (e.g., KNN graph, optimized graph).<br /><br />Used when `use_disk` is true or when the graph does not fit in host and GPU memory. This should be the fastest disk in the system and hold enough space for twice the dataset, final graph, and label mapping. The directory may already exist, but ACE's named artifacts must not already exist. Simultaneous builds must use different directories. On failure, ACE removes only artifacts it created and never deletes unrelated directory contents. |
| `use_disk` | `bool` | Whether to use disk-based storage for ACE build.<br /><br />When true, enables disk-based operations for memory-efficient graph construction. |
| `max_host_memory_gb` | `double` | Maximum host memory to use for ACE build in GiB.<br /><br />When set to 0 (default), uses available host memory. When set to a positive value, limits host memory usage to the specified amount. Useful for testing or when running alongside other memory-intensive processes. |
| `max_gpu_memory_gb` | `double` | Maximum GPU memory to use for ACE build in GiB.<br /><br />When set to 0 (default), uses available GPU memory. When set to a positive value, limits GPU memory usage to the specified amount. Useful for testing or when running alongside other memory-intensive processes. |

## CAGRA index extend parameters

<a id="neighbors-cagra-extend-params"></a>
### neighbors::cagra::extend_params

CAGRA index extend parameters

```cpp
struct extend_params {
  uint32_t max_chunk_size;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `max_chunk_size` | `uint32_t` | The additional dataset is divided into chunks and added to the graph. This is the knob to adjust the tradeoff between the recall and operation throughput. Large chunk sizes can result in high throughput, but use more working memory (O(max_chunk_size*degree^2)). This can also degrade recall because no edges are added between the nodes in the same chunk. Auto select when 0. |

## CAGRA index type

<a id="neighbors-cagra-index"></a>
### neighbors::cagra::index

CAGRA index.

The index stores the dataset and a kNN graph in device memory.

```cpp
template <typename T,
typename IdxT,
ann_dataset_view DatasetViewT = device_padded_dataset_view<T, int64_t>>
struct index;
```

<a id="neighbors-cagra-index-metric"></a>
### neighbors::cagra::index::metric

Distance metric used for clustering.

```cpp
[[nodiscard]] constexpr inline auto metric() const noexcept -> cuvs::distance::DistanceType;
```

**Returns**

[`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype)

<a id="neighbors-cagra-index-size"></a>
### neighbors::cagra::index::size

Total length of the index (number of vectors).

```cpp
[[nodiscard]] constexpr inline auto size() const noexcept -> IdxT;
```

**Returns**

`IdxT`

<a id="neighbors-cagra-index-dim"></a>
### neighbors::cagra::index::dim

Dimensionality of the data.

```cpp
[[nodiscard]] constexpr inline auto dim() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-cagra-index-graph-degree"></a>
### neighbors::cagra::index::graph_degree

Graph degree

```cpp
[[nodiscard]] constexpr inline auto graph_degree() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-cagra-index-graph-size"></a>
### neighbors::cagra::index::graph_size

Number of rows represented by the graph.

```cpp
[[nodiscard]] constexpr inline auto graph_size() const noexcept -> IdxT;
```

**Returns**

`IdxT`

<a id="neighbors-cagra-index-graph-storage"></a>
### neighbors::cagra::index::graph_storage

Return the actual graph representation.

```cpp
[[nodiscard]] auto graph_storage() const noexcept -> graph_storage_kind;
```

**Returns**

[`graph_storage_kind`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-graph-storage-kind)

<a id="neighbors-cagra-index-dataset"></a>
### neighbors::cagra::index::dataset

Dataset binding; a tiered index owns its reordered dataset internally.

```cpp
[[nodiscard]] inline auto dataset() const noexcept -> DatasetViewT const&;
```

**Returns**

`DatasetViewT const&`

<a id="neighbors-cagra-index-graph"></a>
### neighbors::cagra::index::graph

Device neighborhood graph with shape [size, graph_degree].

```cpp
[[nodiscard]] inline auto graph() const
-> raft::device_matrix_view<const graph_index_type, int64_t, raft::row_major>;
```

Throws raft::logic_error when graph_storage() is tiered. Tiered graphs have separate device and host edge storage and cannot be represented by a single device adjacency matrix.

**Returns**

`raft::device_matrix_view<const graph_index_type, int64_t, raft::row_major>`

<a id="neighbors-cagra-index-source-indices"></a>
### neighbors::cagra::index::source_indices

Mapping from internal graph node indices to the original user-provided indices.

```cpp
[[nodiscard]] inline auto source_indices() const noexcept
-> std::optional<raft::device_vector_view<const index_type, int64_t>>;
```

**Returns**

`std::optional<raft::device_vector_view<const index_type, int64_t>>`

<a id="neighbors-cagra-index-dataset-fd"></a>
### neighbors::cagra::index::dataset_fd

Get the dataset file descriptor (for disk-backed index)

```cpp
[[nodiscard]] inline auto dataset_fd() const noexcept
-> const std::optional<cuvs::util::file_descriptor>&;
```

**Returns**

[`const std::optional<cuvs::util::file_descriptor>&`](/api-reference/cpp-api-util-file-io#util-file-descriptor)

<a id="neighbors-cagra-index-graph-fd"></a>
### neighbors::cagra::index::graph_fd

Get the graph file descriptor (for disk-backed index)

```cpp
[[nodiscard]] inline auto graph_fd() const noexcept
-> const std::optional<cuvs::util::file_descriptor>&;
```

**Returns**

[`const std::optional<cuvs::util::file_descriptor>&`](/api-reference/cpp-api-util-file-io#util-file-descriptor)

<a id="neighbors-cagra-index-mapping-fd"></a>
### neighbors::cagra::index::mapping_fd

Get the mapping file descriptor (for disk-backed index)

```cpp
[[nodiscard]] inline auto mapping_fd() const noexcept
-> const std::optional<cuvs::util::file_descriptor>&;
```

**Returns**

[`const std::optional<cuvs::util::file_descriptor>&`](/api-reference/cpp-api-util-file-io#util-file-descriptor)

<a id="neighbors-cagra-index-dataset-norms"></a>
### neighbors::cagra::index::dataset_norms

Dataset norms for cosine distance [size]

```cpp
[[nodiscard]] inline auto dataset_norms() const noexcept
-> std::optional<raft::device_vector_view<const float, int64_t>>;
```

**Returns**

`std::optional<raft::device_vector_view<const float, int64_t>>`

<a id="neighbors-cagra-index-index"></a>
### neighbors::cagra::index::index

```cpp
index(const index&)                    = delete;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `arg1` |  | [`const index&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index) |  |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::index::index`

Construct a graph-only index with a zero-row dataset view placeholder.

```cpp
explicit index(raft::resources const& res,
cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded)
requires(cuvs::neighbors::ann_dataset_view<DatasetViewT, int64_t>)
: cuvs::neighbors::index(),;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `metric` |  | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | Default: `cuvs::distance::DistanceType::L2Expanded`. |

**Returns**

`explicit`

**Additional overload:** `neighbors::cagra::index::index`

Construct an index from a `dataset_view` and knn_graph.

```cpp
template <typename graph_accessor>
index(raft::resources const& res,
cuvs::distance::DistanceType metric,
DatasetViewT const& dataset,
raft::mdspan<const graph_index_type,
raft::matrix_extent<int64_t>,
raft::row_major,
graph_accessor> knn_graph);
```

Stores a shallow copy of the dataset view. The index stores a **non-owning** view; the caller must keep the underlying host or device storage alive for the index lifetime.

Example — **non-owning** `make_device_padded_dataset_view` (wraps an existing device matrix; that matrix must outlive the index):

Example — **owning** `make_device_padded_dataset` returns owning storage (`std::unique_ptr`). You must **keep that object alive** (e.g. hold the `unique_ptr` in a variable or member) for as long as the index uses the dataset; the index does not take ownership of the buffer.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `metric` |  | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) |  |
| `dataset` |  | `DatasetViewT const&` |  |
| `knn_graph` |  | `raft::mdspan<const graph_index_type, raft::matrix_extent<int64_t>, raft::row_major, graph_accessor>` |  |

**Returns**

`void`

<a id="neighbors-cagra-index-update-graph"></a>
### neighbors::cagra::index::update_graph

Replace the graph with a new graph.

```cpp
void update_graph(
raft::resources const& res,
raft::device_matrix_view<const graph_index_type, int64_t, raft::row_major> knn_graph);
```

Since the new graph is a device array, we store a reference to that, and it is the caller's responsibility to ensure that knn_graph stays alive as long as the index.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `knn_graph` |  | `raft::device_matrix_view<const graph_index_type, int64_t, raft::row_major>` |  |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::index::update_graph`

Replace the graph by taking ownership of an existing device matrix.

```cpp
void update_graph(raft::resources const&,
raft::device_matrix<graph_index_type, int64_t, raft::row_major>&& knn_graph);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `arg1` |  | `raft::resources const&` |  |
| `knn_graph` |  | `raft::device_matrix<graph_index_type, int64_t, raft::row_major>&&` |  |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::index::update_graph`

Replace the graph with a new graph.

```cpp
void update_graph(
raft::resources const& res,
raft::host_matrix_view<const graph_index_type, int64_t, raft::row_major> knn_graph);
```

We create a copy of the graph on the device. The index manages the lifetime of this copy.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `knn_graph` |  | `raft::host_matrix_view<const graph_index_type, int64_t, raft::row_major>` |  |

**Returns**

`void`

<a id="neighbors-cagra-index-update-source-indices"></a>
### neighbors::cagra::index::update_source_indices

Replace the source indices with a new source indices taking the ownership of the passed vector.

```cpp
void update_source_indices(raft::device_vector<index_type, int64_t>&& source_indices);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `source_indices` |  | `raft::device_vector<index_type, int64_t>&&` |  |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::index::update_source_indices`

Copy the provided source indices into the index.

```cpp
template <typename Accessor>
void update_source_indices(
raft::resources const& res,
raft::mdspan<const index_type, raft::vector_extent<int64_t>, raft::row_major, Accessor>
source_indices);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `source_indices` |  | `raft::mdspan<const index_type, raft::vector_extent<int64_t>, raft::row_major, Accessor>` |  |

**Returns**

`void`

<a id="neighbors-cagra-index-update-dataset"></a>
### neighbors::cagra::index::update_dataset

Update the dataset from a disk file using a file descriptor.

```cpp
void update_dataset(raft::resources const& res, cuvs::util::file_descriptor&& fd);
```

This method configures the index to use a disk-based dataset. The dataset file should contain a numpy header followed by vectors in row-major format. The number of rows and dimensionality are read from the numpy header.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `fd` | in | [`cuvs::util::file_descriptor&&`](/api-reference/cpp-api-util-file-io#util-file-descriptor) | File descriptor (will be moved into the index for lifetime management) |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::index::update_graph`

Update the graph from a disk file using a file descriptor.

```cpp
void update_graph(raft::resources const& res, cuvs::util::file_descriptor&& fd);
```

This method configures the index to use a disk-based graph. The graph file should contain a numpy header followed by neighbor indices in row-major format. The number of rows and graph degree are read from the numpy header.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `fd` | in | [`cuvs::util::file_descriptor&&`](/api-reference/cpp-api-util-file-io#util-file-descriptor) | File descriptor (will be moved into the index for lifetime management) |

**Returns**

`void`

<a id="neighbors-cagra-index-update-mapping"></a>
### neighbors::cagra::index::update_mapping

Update the dataset mapping from a disk file using a file descriptor.

```cpp
void update_mapping(raft::resources const& res, cuvs::util::file_descriptor&& fd);
```

This method configures the index to use a disk-based dataset mapping. The mapping file should contain a numpy header followed by index mappings.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `fd` | in | [`cuvs::util::file_descriptor&&`](/api-reference/cpp-api-util-file-io#util-file-descriptor) | File descriptor (will be moved into the index for lifetime management) |

**Returns**

`void`

## CAGRA index build functions

<a id="neighbors-cagra-build"></a>
### neighbors::cagra::build

Build directly from a device VPQ dataset view with FP16 codebooks.

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_vpq_dataset_view<half, int64_t> dataset)
-> cuvs::neighbors::cagra::device_pq_index<float, uint32_t, half>;
```

A VPQ input can only use iterative CAGRA graph construction. When `graph_build_params` is `std::monostate`, iterative construction is selected automatically; explicitly selecting another graph builder is an error. The metric must be `L2Expanded`, PQ codes must be 8-bit, and the PQ subvector length must be 2, 4, or 8.

The returned index accepts float queries and stores a non-owning copy of `dataset` when `attach_dataset_on_build` is true. The owning `device_vpq_dataset` must outlive the index.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::device_vpq_dataset_view<half, int64_t>` | device VPQ dataset view |

**Returns**

`cuvs::neighbors::cagra::device_pq_index<float, uint32_t, half>`

built `index<float, uint32_t, device_vpq_dataset_view<half, int64_t>>`

**Additional overload:** `neighbors::cagra::build`

Build from a device padded dataset view (`float`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_padded_dataset_view<float, int64_t> dataset)
-> cuvs::neighbors::cagra::device_padded_index<float, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::device_padded_dataset_view<float, int64_t>` | device padded dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::device_padded_index<float, uint32_t>`

built `device_padded_index<float, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a device standard dataset view (`float`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_standard_dataset_view<float, int64_t> dataset)
-> cuvs::neighbors::cagra::device_standard_index<float, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::device_standard_dataset_view<float, int64_t>` | device standard dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::device_standard_index<float, uint32_t>`

built `device_standard_index<float, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a host padded dataset view (`float`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::host_padded_dataset_view<float, int64_t> dataset)
-> cuvs::neighbors::cagra::host_padded_index<float, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::host_padded_dataset_view<float, int64_t>` | host padded dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::host_padded_index<float, uint32_t>`

built `host_padded_index<float, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a host standard dataset view (`float`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::host_standard_dataset_view<float, int64_t> dataset)
-> cuvs::neighbors::cagra::host_standard_index<float, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::host_standard_dataset_view<float, int64_t>` | host standard dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::host_standard_index<float, uint32_t>`

built `host_standard_index<float, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a device padded dataset view (`half`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_padded_dataset_view<half, int64_t> dataset)
-> cuvs::neighbors::cagra::device_padded_index<half, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::device_padded_dataset_view<half, int64_t>` | device padded dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::device_padded_index<half, uint32_t>`

built `device_padded_index<half, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a device standard dataset view (`half`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_standard_dataset_view<half, int64_t> dataset)
-> cuvs::neighbors::cagra::device_standard_index<half, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::device_standard_dataset_view<half, int64_t>` | device standard dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::device_standard_index<half, uint32_t>`

built `device_standard_index<half, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a host padded dataset view (`half`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::host_padded_dataset_view<half, int64_t> dataset)
-> cuvs::neighbors::cagra::host_padded_index<half, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::host_padded_dataset_view<half, int64_t>` | host padded dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::host_padded_index<half, uint32_t>`

built `host_padded_index<half, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a host standard dataset view (`half`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::host_standard_dataset_view<half, int64_t> dataset)
-> cuvs::neighbors::cagra::host_standard_index<half, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::host_standard_dataset_view<half, int64_t>` | host standard dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::host_standard_index<half, uint32_t>`

built `host_standard_index<half, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a device padded dataset view (`int8_t`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t> dataset)
-> cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t>` | device padded dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>`

built `device_padded_index<int8_t, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a device standard dataset view (`int8_t`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_standard_dataset_view<int8_t, int64_t> dataset)
-> cuvs::neighbors::cagra::device_standard_index<int8_t, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::device_standard_dataset_view<int8_t, int64_t>` | device standard dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::device_standard_index<int8_t, uint32_t>`

built `device_standard_index<int8_t, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a host padded dataset view (`int8_t`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::host_padded_dataset_view<int8_t, int64_t> dataset)
-> cuvs::neighbors::cagra::host_padded_index<int8_t, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::host_padded_dataset_view<int8_t, int64_t>` | host padded dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::host_padded_index<int8_t, uint32_t>`

built `host_padded_index<int8_t, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a host standard dataset view (`int8_t`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::host_standard_dataset_view<int8_t, int64_t> dataset)
-> cuvs::neighbors::cagra::host_standard_index<int8_t, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::host_standard_dataset_view<int8_t, int64_t>` | host standard dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::host_standard_index<int8_t, uint32_t>`

built `host_standard_index<int8_t, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a device padded dataset view (`uint8_t`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t> dataset)
-> cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t>` | device padded dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>`

built `device_padded_index<uint8_t, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a device standard dataset view (`uint8_t`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_standard_dataset_view<uint8_t, int64_t> dataset)
-> cuvs::neighbors::cagra::device_standard_index<uint8_t, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::device_standard_dataset_view<uint8_t, int64_t>` | device standard dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::device_standard_index<uint8_t, uint32_t>`

built `device_standard_index<uint8_t, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a host padded dataset view (`uint8_t`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::host_padded_dataset_view<uint8_t, int64_t> dataset)
-> cuvs::neighbors::cagra::host_padded_index<uint8_t, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::host_padded_dataset_view<uint8_t, int64_t>` | host padded dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::host_padded_index<uint8_t, uint32_t>`

built `host_padded_index<uint8_t, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a host standard dataset view (`uint8_t`).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::host_standard_dataset_view<uint8_t, int64_t> dataset)
-> cuvs::neighbors::cagra::host_standard_index<uint8_t, uint32_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::host_standard_dataset_view<uint8_t, int64_t>` | host standard dataset view [n_rows, dim] |

**Returns**

`cuvs::neighbors::cagra::host_standard_index<uint8_t, uint32_t>`

built `host_standard_index<uint8_t, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

Build from a device BBQ-quantized dataset view, optionally against a second, wider encoding of the same rows.

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_bbq_dataset_view<float, int64_t> dataset,
std::optional<cuvs::neighbors::device_bbq_dataset_view<float, int64_t>> dataset_query =
std::nullopt) -> cuvs::neighbors::cagra::device_bbq_index<float, uint32_t>;
```

The kNN graph is built from the quantized codes alone, so the uncompressed vectors are never needed and peak memory is driven by the code size. Without `dataset_query`, distances are symmetric between the codes of `dataset`; with it, they are asymmetric between the codes of (dataset, dataset_query) layout pairs are (packed_1b, packed_4b), (packed_1b, transposed_2b), (packed_1b, transposed_4b) and (transposed_2b, transposed_4b); both datasets must hold the same rows, encoded against the same centroid.

Only nn-descent graph construction is available (IVF-PQ, iterative CAGRA search, and ACE all read uncompressed vectors), and the metric must be one of L2Expanded, L2SqrtExpanded, CosineExpanded, or InnerProduct and must match the metric the quantizer corrections were generated for.

The returned index refers to `dataset` when `params.attach_dataset_on_build` is set, and cannot be searched: CAGRA has no BBQ search kernels. Call the type-changing `update_dataset` with an uncompressed device-padded dataset to search the resulting graph.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) | CAGRA index build parameters |
| `dataset` | in | `cuvs::neighbors::device_bbq_dataset_view<float, int64_t>` | device BBQ dataset view read on the document side [n_rows, dim] |
| `dataset_query` | in | `std::optional<cuvs::neighbors::device_bbq_dataset_view<float, int64_t>>` | optional device BBQ dataset view read on the query side [n_rows, dim]<br />Default: `std::nullopt`. |

**Returns**

`cuvs::neighbors::cagra::device_bbq_index<float, uint32_t>`

built `device_bbq_index<float, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

cuvs::neighbors::device_bbq_dataset_view&lt;float, int64_t&gt; dataset,

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_bbq_dataset_view<half, int64_t> dataset,
std::optional<cuvs::neighbors::device_bbq_dataset_view<half, int64_t>> dataset_query =
std::nullopt) -> cuvs::neighbors::cagra::device_bbq_index<half, uint32_t>;
```

std::optional&lt;cuvs::neighbors::device_bbq_dataset_view&lt;float, int64_t&gt;&gt; dataset_query)

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) |  |
| `dataset` |  | `cuvs::neighbors::device_bbq_dataset_view<half, int64_t>` |  |
| `dataset_query` |  | `std::optional<cuvs::neighbors::device_bbq_dataset_view<half, int64_t>>` | Default: `std::nullopt`. |

**Returns**

`cuvs::neighbors::cagra::device_bbq_index<half, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

cuvs::neighbors::device_bbq_dataset_view&lt;float, int64_t&gt; dataset,

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_bbq_dataset_view<int8_t, int64_t> dataset,
std::optional<cuvs::neighbors::device_bbq_dataset_view<int8_t, int64_t>> dataset_query =
std::nullopt) -> cuvs::neighbors::cagra::device_bbq_index<int8_t, uint32_t>;
```

std::optional&lt;cuvs::neighbors::device_bbq_dataset_view&lt;float, int64_t&gt;&gt; dataset_query)

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) |  |
| `dataset` |  | `cuvs::neighbors::device_bbq_dataset_view<int8_t, int64_t>` |  |
| `dataset_query` |  | `std::optional<cuvs::neighbors::device_bbq_dataset_view<int8_t, int64_t>>` | Default: `std::nullopt`. |

**Returns**

`cuvs::neighbors::cagra::device_bbq_index<int8_t, uint32_t>`

**Additional overload:** `neighbors::cagra::build`

cuvs::neighbors::device_bbq_dataset_view&lt;float, int64_t&gt; dataset,

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::cagra::index_params& params,
cuvs::neighbors::device_bbq_dataset_view<uint8_t, int64_t> dataset,
std::optional<cuvs::neighbors::device_bbq_dataset_view<uint8_t, int64_t>> dataset_query =
std::nullopt) -> cuvs::neighbors::cagra::device_bbq_index<uint8_t, uint32_t>;
```

std::optional&lt;cuvs::neighbors::device_bbq_dataset_view&lt;float, int64_t&gt;&gt; dataset_query)

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::cagra::index_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-index-params) |  |
| `dataset` |  | `cuvs::neighbors::device_bbq_dataset_view<uint8_t, int64_t>` |  |
| `dataset_query` |  | `std::optional<cuvs::neighbors::device_bbq_dataset_view<uint8_t, int64_t>>` | Default: `std::nullopt`. |

**Returns**

`cuvs::neighbors::cagra::device_bbq_index<uint8_t, uint32_t>`

<a id="neighbors-cagra-build-knn-graph"></a>
### neighbors::cagra::build_knn_graph

Build an exact kNN graph using brute-force search.

```cpp
void build_knn_graph(raft::resources const& res,
raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
graph_build_params::brute_force_params build_params);
```

Each row of the output contains the nearest neighbor indices for the corresponding dataset point, ordered by distance and excluding the point itself. The graph is stored in host memory. The full dataset is copied to device memory and must fit alongside the search workspace.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | RAFT resources. |
| `dataset` | in | `raft::host_matrix_view<const float, int64_t, raft::row_major>` | Row-major host dataset of float values, with shape [n_rows, dim]. |
| `knn_graph` | out | `raft::host_matrix_view<uint32_t, int64_t, raft::row_major>` | Host output with shape [n_rows, degree], where degree is in [1, n_rows - 1]. |
| `build_params` | in | `graph_build_params::brute_force_params` | Brute-force index and search parameters. Supported metrics are L2Expanded, L2SqrtExpanded, InnerProduct and CosineExpanded. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::build_knn_graph`

Build an exact kNN graph using brute-force search.

```cpp
void build_knn_graph(raft::resources const& res,
raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
graph_build_params::brute_force_params build_params);
```

Each row of the output contains the nearest neighbor indices for the corresponding dataset point, ordered by distance and excluding the point itself. The graph is stored in host memory. The dataset is processed in chunks, allowing graphs larger than available device memory to be built.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | RAFT resources. |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | Row-major device dataset of float values, with shape [n_rows, dim]. |
| `knn_graph` | out | `raft::host_matrix_view<uint32_t, int64_t, raft::row_major>` | Host output with shape [n_rows, degree], where degree is in [1, n_rows - 1]. |
| `build_params` | in | `graph_build_params::brute_force_params` | Brute-force index and search parameters. Supported metrics are L2Expanded, L2SqrtExpanded, InnerProduct and CosineExpanded. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::build_knn_graph`

Build an exact kNN graph using brute-force search.

```cpp
void build_knn_graph(raft::resources const& res,
raft::host_matrix_view<const half, int64_t, raft::row_major> dataset,
raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
graph_build_params::brute_force_params build_params);
```

Each row of the output contains the nearest neighbor indices for the corresponding dataset point, ordered by distance and excluding the point itself. The graph is stored in host memory. The full dataset is copied to device memory and must fit alongside the search workspace.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | RAFT resources. |
| `dataset` | in | `raft::host_matrix_view<const half, int64_t, raft::row_major>` | Row-major host dataset of half values, with shape [n_rows, dim]. |
| `knn_graph` | out | `raft::host_matrix_view<uint32_t, int64_t, raft::row_major>` | Host output with shape [n_rows, degree], where degree is in [1, n_rows - 1]. |
| `build_params` | in | `graph_build_params::brute_force_params` | Brute-force index and search parameters. Supported metrics are L2Expanded, L2SqrtExpanded, InnerProduct and CosineExpanded. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::build_knn_graph`

Build an exact kNN graph using brute-force search.

```cpp
void build_knn_graph(raft::resources const& res,
raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
raft::host_matrix_view<uint32_t, int64_t, raft::row_major> knn_graph,
graph_build_params::brute_force_params build_params);
```

Each row of the output contains the nearest neighbor indices for the corresponding dataset point, ordered by distance and excluding the point itself. The graph is stored in host memory. The dataset is processed in chunks, allowing graphs larger than available device memory to be built.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | RAFT resources. |
| `dataset` | in | `raft::device_matrix_view<const half, int64_t, raft::row_major>` | Row-major device dataset of half values, with shape [n_rows, dim]. |
| `knn_graph` | out | `raft::host_matrix_view<uint32_t, int64_t, raft::row_major>` | Host output with shape [n_rows, degree], where degree is in [1, n_rows - 1]. |
| `build_params` | in | `graph_build_params::brute_force_params` | Brute-force index and search parameters. Supported metrics are L2Expanded, L2SqrtExpanded, InnerProduct and CosineExpanded. |

**Returns**

`void`

## CAGRA extend functions

<a id="neighbors-cagra-extend"></a>
### neighbors::cagra::extend

Add new vectors to a CAGRA index

```cpp
void extend(raft::resources const& handle,
const cagra::extend_params& params,
cuvs::neighbors::device_padded_dataset_view<float, int64_t> extended_dataset,
int64_t new_start_row,
cuvs::neighbors::cagra::device_padded_index<float, uint32_t>& idx);
```

Note: `extend` does not concatenate datasets. The caller owns the final dataset and must pre-populate a single padded device matrix of size `(n_old + n_new) x dim` (or overallocation with a view whose logical `n_rows` is `n_old + n_new`):

- rows `[0, new_start_row)` hold the original vectors attached to `idx`
- rows `[new_start_row, n_rows)` hold the additional vectors `new_start_row` must equal `idx.size()` today. The library only extends the graph and rebinds the index to `extended_dataset`. Keep that view alive for the index lifetime.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cagra::extend_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-extend-params) | extend params |
| `extended_dataset` | in | `cuvs::neighbors::device_padded_dataset_view<float, int64_t>` | caller-owned device-padded view already containing old \|\| new rows |
| `new_start_row` | in | `int64_t` | row index where the additional vectors begin (must equal `idx.size()`) |
| `idx` | in,out | `cuvs::neighbors::cagra::device_padded_index<float, uint32_t>&` | CAGRA index; graph is extended and dataset view is rebound |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::extend`

Add new vectors to a CAGRA index. See the float overload for the full contract.

```cpp
void extend(raft::resources const& handle,
const cagra::extend_params& params,
cuvs::neighbors::device_padded_dataset_view<half, int64_t> extended_dataset,
int64_t new_start_row,
cuvs::neighbors::cagra::device_padded_index<half, uint32_t>& idx);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cagra::extend_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-extend-params) |  |
| `extended_dataset` |  | `cuvs::neighbors::device_padded_dataset_view<half, int64_t>` |  |
| `new_start_row` |  | `int64_t` |  |
| `idx` |  | `cuvs::neighbors::cagra::device_padded_index<half, uint32_t>&` |  |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::extend`

Add new vectors to a CAGRA index. See the float overload for the full contract.

```cpp
void extend(raft::resources const& handle,
const cagra::extend_params& params,
cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t> extended_dataset,
int64_t new_start_row,
cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>& idx);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cagra::extend_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-extend-params) |  |
| `extended_dataset` |  | `cuvs::neighbors::device_padded_dataset_view<int8_t, int64_t>` |  |
| `new_start_row` |  | `int64_t` |  |
| `idx` |  | `cuvs::neighbors::cagra::device_padded_index<int8_t, uint32_t>&` |  |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::extend`

Add new vectors to a CAGRA index. See the float overload for the full contract.

```cpp
void extend(raft::resources const& handle,
const cagra::extend_params& params,
cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t> extended_dataset,
int64_t new_start_row,
cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>& idx);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `params` |  | [`const cagra::extend_params&`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-extend-params) |  |
| `extended_dataset` |  | `cuvs::neighbors::device_padded_dataset_view<uint8_t, int64_t>` |  |
| `new_start_row` |  | `int64_t` |  |
| `idx` |  | `cuvs::neighbors::cagra::device_padded_index<uint8_t, uint32_t>&` |  |

**Returns**

`void`

## CAGRA serialize functions

<a id="neighbors-cagra-serialized-dataset-kind"></a>
### neighbors::cagra::serialized_dataset_kind

Dataset storage kind recorded in a serialized CAGRA index.

```cpp
enum class serialized_dataset_kind : std::uint32_t {
  none = 0,
  device_padded = 1,
  device_standard = 2,
  host_padded = 3,
  host_standard = 4
};
```

**Values**

| Name | Value |
| --- | --- |
| `none` | `0` |
| `device_padded` | `1` |
| `device_standard` | `2` |
| `host_padded` | `3` |
| `host_standard` | `4` |

<a id="neighbors-cagra-serialize"></a>
### neighbors::cagra::serialize

Save the index to file.

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::device_padded_index<float>& index,
bool include_dataset = true);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<float>&` | CAGRA index |
| `include_dataset` | in | `bool` | Whether or not to write out the dataset to the file.<br />Default: `true`. |

**Returns**

`void`

<a id="neighbors-cagra-deserialize"></a>
### neighbors::cagra::deserialize

Load index from file.

```cpp
void deserialize(
raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::cagra::device_padded_index<float>* index,
std::unique_ptr<cuvs::neighbors::device_padded_dataset<float, int64_t>>* out_dataset = nullptr);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the name of the file that stores the index |
| `index` | out | `cuvs::neighbors::cagra::device_padded_index<float>*` | the cagra index |
| `out_dataset` | out | `std::unique_ptr<cuvs::neighbors::device_padded_dataset<float, int64_t>>*` | if non-null, on success may be set to an owned deserialized dataset when the file includes dataset data; may be left unchanged otherwise. Optional; pass nullptr to ignore.<br />Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

Write the index to an output stream

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::device_padded_index<float>& index,
bool include_dataset = true);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<float>&` | CAGRA index |
| `include_dataset` | in | `bool` | Whether or not to write out the dataset to the file.<br />Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

Load index from input stream

```cpp
void deserialize(
raft::resources const& handle,
std::istream& is,
cuvs::neighbors::cagra::device_padded_index<float>* index,
std::unique_ptr<cuvs::neighbors::device_padded_dataset<float, int64_t>>* out_dataset = nullptr);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `is` | in | `std::istream&` | input stream |
| `index` | out | `cuvs::neighbors::cagra::device_padded_index<float>*` | the cagra index |
| `out_dataset` | out | `std::unique_ptr<cuvs::neighbors::device_padded_dataset<float, int64_t>>*` | if non-null, on success may be set to an owned deserialized dataset when the stream includes dataset data; may be left unchanged otherwise. Optional; pass nullptr to ignore.<br />Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

Save the index to file.

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::device_padded_index<half>& index,
bool include_dataset = true);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<half>&` | CAGRA index |
| `include_dataset` | in | `bool` | Whether or not to write out the dataset to the file.<br />Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

Load index from file.

```cpp
void deserialize(
raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::cagra::device_padded_index<half>* index,
std::unique_ptr<cuvs::neighbors::device_padded_dataset<half, int64_t>>* out_dataset = nullptr);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the name of the file that stores the index |
| `index` | out | `cuvs::neighbors::cagra::device_padded_index<half>*` | the cagra index |
| `out_dataset` | out | `std::unique_ptr<cuvs::neighbors::device_padded_dataset<half, int64_t>>*` | if non-null, on success may be set to an owned deserialized dataset when the file includes dataset data; may be left unchanged otherwise. Optional; pass nullptr to ignore.<br />Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

Write the index to an output stream

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::device_padded_index<half>& index,
bool include_dataset = true);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<half>&` | CAGRA index |
| `include_dataset` | in | `bool` | Whether or not to write out the dataset to the file.<br />Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

Load index from input stream

```cpp
void deserialize(
raft::resources const& handle,
std::istream& is,
cuvs::neighbors::cagra::device_padded_index<half>* index,
std::unique_ptr<cuvs::neighbors::device_padded_dataset<half, int64_t>>* out_dataset = nullptr);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `is` | in | `std::istream&` | input stream |
| `index` | out | `cuvs::neighbors::cagra::device_padded_index<half>*` | the cagra index |
| `out_dataset` | out | `std::unique_ptr<cuvs::neighbors::device_padded_dataset<half, int64_t>>*` | if non-null, on success may be set to an owned deserialized dataset when the stream includes dataset data; may be left unchanged otherwise. Optional; pass nullptr to ignore.<br />Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

Save the index to file.

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::device_padded_index<int8_t>& index,
bool include_dataset = true);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<int8_t>&` | CAGRA index |
| `include_dataset` | in | `bool` | Whether or not to write out the dataset to the file.<br />Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

Load index from file.

```cpp
void deserialize(
raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::cagra::device_padded_index<int8_t>* index,
std::unique_ptr<cuvs::neighbors::device_padded_dataset<int8_t, int64_t>>* out_dataset = nullptr);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the name of the file that stores the index |
| `index` | out | `cuvs::neighbors::cagra::device_padded_index<int8_t>*` | the cagra index |
| `out_dataset` | out | `std::unique_ptr<cuvs::neighbors::device_padded_dataset<int8_t, int64_t>>*` | if non-null, on success may be set to an owned deserialized dataset when the file includes dataset data; may be left unchanged otherwise. Optional; pass nullptr to ignore.<br />Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

Write the index to an output stream

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::device_padded_index<int8_t>& index,
bool include_dataset = true);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<int8_t>&` | CAGRA index |
| `include_dataset` | in | `bool` | Whether or not to write out the dataset to the file.<br />Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

Load index from input stream

```cpp
void deserialize(
raft::resources const& handle,
std::istream& is,
cuvs::neighbors::cagra::device_padded_index<int8_t>* index,
std::unique_ptr<cuvs::neighbors::device_padded_dataset<int8_t, int64_t>>* out_dataset = nullptr);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `is` | in | `std::istream&` | input stream |
| `index` | out | `cuvs::neighbors::cagra::device_padded_index<int8_t>*` | the cagra index |
| `out_dataset` | out | `std::unique_ptr<cuvs::neighbors::device_padded_dataset<int8_t, int64_t>>*` | if non-null, on success may be set to an owned deserialized dataset when the stream includes dataset data; may be left unchanged otherwise. Optional; pass nullptr to ignore.<br />Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

Save the index to file.

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::device_padded_index<uint8_t>& index,
bool include_dataset = true);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<uint8_t>&` | CAGRA index |
| `include_dataset` | in | `bool` | Whether or not to write out the dataset to the file.<br />Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

Load index from file.

```cpp
void deserialize(
raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::cagra::device_padded_index<uint8_t>* index,
std::unique_ptr<cuvs::neighbors::device_padded_dataset<uint8_t, int64_t>>* out_dataset = nullptr);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the name of the file that stores the index |
| `index` | out | `cuvs::neighbors::cagra::device_padded_index<uint8_t>*` | the cagra index |
| `out_dataset` | out | `std::unique_ptr<cuvs::neighbors::device_padded_dataset<uint8_t, int64_t>>*` | if non-null, on success may be set to an owned deserialized dataset when the file includes dataset data; may be left unchanged otherwise. Optional; pass nullptr to ignore.<br />Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

Write the index to an output stream

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::device_padded_index<uint8_t>& index,
bool include_dataset = true);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<uint8_t>&` | CAGRA index |
| `include_dataset` | in | `bool` | Whether or not to write out the dataset to the file.<br />Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

Load index from input stream

```cpp
void deserialize(
raft::resources const& handle,
std::istream& is,
cuvs::neighbors::cagra::device_padded_index<uint8_t>* index,
std::unique_ptr<cuvs::neighbors::device_padded_dataset<uint8_t, int64_t>>* out_dataset = nullptr);
```

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `is` | in | `std::istream&` | input stream |
| `index` | out | `cuvs::neighbors::cagra::device_padded_index<uint8_t>*` | the cagra index |
| `out_dataset` | out | `std::unique_ptr<cuvs::neighbors::device_padded_dataset<uint8_t, int64_t>>*` | if non-null, on success may be set to an owned deserialized dataset when the stream includes dataset data; may be left unchanged otherwise. Optional; pass nullptr to ignore.<br />Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::host_padded_index<float>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_padded_index<float>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::host_padded_index<float>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_padded_index<float>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::host_standard_index<float>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_standard_index<float>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::host_standard_index<float>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_standard_index<float>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::host_padded_index<half>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_padded_index<half>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::host_padded_index<half>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_padded_index<half>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::host_standard_index<half>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_standard_index<half>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::host_standard_index<half>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_standard_index<half>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::host_padded_index<int8_t>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_padded_index<int8_t>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::host_padded_index<int8_t>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_padded_index<int8_t>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::host_standard_index<int8_t>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_standard_index<int8_t>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::host_standard_index<int8_t>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_standard_index<int8_t>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::host_padded_index<uint8_t>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_padded_index<uint8_t>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::host_padded_index<uint8_t>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_padded_index<uint8_t>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::host_standard_index<uint8_t>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_standard_index<uint8_t>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize`

```cpp
void serialize(raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::host_standard_index<uint8_t>& index,
bool include_dataset = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_standard_index<uint8_t>&` |  |
| `include_dataset` |  | `bool` | Default: `true`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

```cpp
void deserialize(
raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::cagra::host_padded_index<float>* index,
std::unique_ptr<cuvs::neighbors::host_padded_dataset<float, int64_t>>* out_dataset = nullptr);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `cuvs::neighbors::cagra::host_padded_index<float>*` |  |
| `out_dataset` |  | `std::unique_ptr<cuvs::neighbors::host_padded_dataset<float, int64_t>>*` | Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

```cpp
void deserialize(
raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::cagra::host_standard_index<float>* index,
std::unique_ptr<cuvs::neighbors::host_standard_dataset<float, int64_t>>* out_dataset = nullptr);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `cuvs::neighbors::cagra::host_standard_index<float>*` |  |
| `out_dataset` |  | `std::unique_ptr<cuvs::neighbors::host_standard_dataset<float, int64_t>>*` | Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

```cpp
void deserialize(
raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::cagra::host_padded_index<half>* index,
std::unique_ptr<cuvs::neighbors::host_padded_dataset<half, int64_t>>* out_dataset = nullptr);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `cuvs::neighbors::cagra::host_padded_index<half>*` |  |
| `out_dataset` |  | `std::unique_ptr<cuvs::neighbors::host_padded_dataset<half, int64_t>>*` | Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

```cpp
void deserialize(
raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::cagra::host_standard_index<half>* index,
std::unique_ptr<cuvs::neighbors::host_standard_dataset<half, int64_t>>* out_dataset = nullptr);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `cuvs::neighbors::cagra::host_standard_index<half>*` |  |
| `out_dataset` |  | `std::unique_ptr<cuvs::neighbors::host_standard_dataset<half, int64_t>>*` | Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

```cpp
void deserialize(
raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::cagra::host_padded_index<int8_t>* index,
std::unique_ptr<cuvs::neighbors::host_padded_dataset<int8_t, int64_t>>* out_dataset = nullptr);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `cuvs::neighbors::cagra::host_padded_index<int8_t>*` |  |
| `out_dataset` |  | `std::unique_ptr<cuvs::neighbors::host_padded_dataset<int8_t, int64_t>>*` | Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

```cpp
void deserialize(
raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::cagra::host_standard_index<int8_t>* index,
std::unique_ptr<cuvs::neighbors::host_standard_dataset<int8_t, int64_t>>* out_dataset = nullptr);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `cuvs::neighbors::cagra::host_standard_index<int8_t>*` |  |
| `out_dataset` |  | `std::unique_ptr<cuvs::neighbors::host_standard_dataset<int8_t, int64_t>>*` | Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

```cpp
void deserialize(
raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::cagra::host_padded_index<uint8_t>* index,
std::unique_ptr<cuvs::neighbors::host_padded_dataset<uint8_t, int64_t>>* out_dataset = nullptr);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `cuvs::neighbors::cagra::host_padded_index<uint8_t>*` |  |
| `out_dataset` |  | `std::unique_ptr<cuvs::neighbors::host_padded_dataset<uint8_t, int64_t>>*` | Default: `nullptr`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::deserialize`

```cpp
void deserialize(
raft::resources const& handle,
const std::string& filename,
cuvs::neighbors::cagra::host_standard_index<uint8_t>* index,
std::unique_ptr<cuvs::neighbors::host_standard_dataset<uint8_t, int64_t>>* out_dataset = nullptr);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | `cuvs::neighbors::cagra::host_standard_index<uint8_t>*` |  |
| `out_dataset` |  | `std::unique_ptr<cuvs::neighbors::host_standard_dataset<uint8_t, int64_t>>*` | Default: `nullptr`. |

**Returns**

`void`

<a id="neighbors-cagra-serialize-to-hnswlib"></a>
### neighbors::cagra::serialize_to_hnswlib

Write the CAGRA built index as a base layer HNSW index to an output stream

```cpp
void serialize_to_hnswlib(
raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::device_padded_index<float>& index,
std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
std::nullopt);
```

NOTE: The saved index can only be read by the hnswlib wrapper in cuVS, as the serialization format is not compatible with the original hnswlib.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<float>&` | CAGRA index |
| `dataset` | in | `std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>>` | [optional] host array that stores the dataset, required if the index does not contain the dataset.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize_to_hnswlib`

Save a CAGRA build index in hnswlib base-layer-only serialized format

```cpp
void serialize_to_hnswlib(
raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::device_padded_index<float>& index,
std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
std::nullopt);
```

NOTE: The saved index can only be read by the hnswlib wrapper in cuVS, as the serialization format is not compatible with the original hnswlib.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<float>&` | CAGRA index |
| `dataset` | in | `std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>>` | [optional] host array that stores the dataset, required if the index does not contain the dataset.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize_to_hnswlib`

Write the CAGRA built index as a base layer HNSW index to an output stream

```cpp
void serialize_to_hnswlib(
raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::device_padded_index<half>& index,
std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
std::nullopt);
```

NOTE: The saved index can only be read by the hnswlib wrapper in cuVS, as the serialization format is not compatible with the original hnswlib.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<half>&` | CAGRA index |
| `dataset` | in | `std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>>` | [optional] host array that stores the dataset, required if the index does not contain the dataset.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize_to_hnswlib`

Save a CAGRA build index in hnswlib base-layer-only serialized format

```cpp
void serialize_to_hnswlib(
raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::device_padded_index<half>& index,
std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>> dataset =
std::nullopt);
```

NOTE: The saved index can only be read by the hnswlib wrapper in cuVS, as the serialization format is not compatible with the original hnswlib.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<half>&` | CAGRA index |
| `dataset` | in | `std::optional<raft::host_matrix_view<const half, int64_t, raft::row_major>>` | [optional] host array that stores the dataset, required if the index does not contain the dataset.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize_to_hnswlib`

Write the CAGRA built index as a base layer HNSW index to an output stream

```cpp
void serialize_to_hnswlib(
raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::device_padded_index<int8_t>& index,
std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
std::nullopt);
```

NOTE: The saved index can only be read by the hnswlib wrapper in cuVS, as the serialization format is not compatible with the original hnswlib.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<int8_t>&` | CAGRA index |
| `dataset` | in | `std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>>` | [optional] host array that stores the dataset, required if the index does not contain the dataset.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize_to_hnswlib`

Save a CAGRA build index in hnswlib base-layer-only serialized format

```cpp
void serialize_to_hnswlib(
raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::device_padded_index<int8_t>& index,
std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>> dataset =
std::nullopt);
```

NOTE: The saved index can only be read by the hnswlib wrapper in cuVS, as the serialization format is not compatible with the original hnswlib.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<int8_t>&` | CAGRA index |
| `dataset` | in | `std::optional<raft::host_matrix_view<const int8_t, int64_t, raft::row_major>>` | [optional] host array that stores the dataset, required if the index does not contain the dataset.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize_to_hnswlib`

Write the CAGRA built index as a base layer HNSW index to an output stream

```cpp
void serialize_to_hnswlib(
raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::device_padded_index<uint8_t>& index,
std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
std::nullopt);
```

NOTE: The saved index can only be read by the hnswlib wrapper in cuVS, as the serialization format is not compatible with the original hnswlib.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `os` | in | `std::ostream&` | output stream |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<uint8_t>&` | CAGRA index |
| `dataset` | in | `std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>>` | [optional] host array that stores the dataset, required if the index does not contain the dataset.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize_to_hnswlib`

Save a CAGRA build index in hnswlib base-layer-only serialized format

```cpp
void serialize_to_hnswlib(
raft::resources const& handle,
const std::string& filename,
const cuvs::neighbors::cagra::device_padded_index<uint8_t>& index,
std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>> dataset =
std::nullopt);
```

NOTE: The saved index can only be read by the hnswlib wrapper in cuVS, as the serialization format is not compatible with the original hnswlib.

Experimental, both the API and the serialization format are subject to change.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | the raft handle |
| `filename` | in | `const std::string&` | the file name for saving the index |
| `index` | in | `const cuvs::neighbors::cagra::device_padded_index<uint8_t>&` | CAGRA index |
| `dataset` | in | `std::optional<raft::host_matrix_view<const uint8_t, int64_t, raft::row_major>>` | [optional] host array that stores the dataset, required if the index does not contain the dataset.<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize_to_hnswlib`

Write the CAGRA built index as a base layer HNSW index to an output stream.

```cpp
void serialize_to_hnswlib(
raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::host_padded_index<float>& index,
std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
std::nullopt);
```

Requires `dataset` — host builds do not store vectors in the index.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_padded_index<float>&` |  |
| `dataset` |  | `std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>>` | Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `neighbors::cagra::serialize_to_hnswlib`

Write the CAGRA built index as a base layer HNSW index to an output stream.

```cpp
void serialize_to_hnswlib(
raft::resources const& handle,
std::ostream& os,
const cuvs::neighbors::cagra::host_standard_index<float>& index,
std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>> dataset =
std::nullopt);
```

Requires `dataset` — host builds do not store vectors in the index.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `index` |  | `const cuvs::neighbors::cagra::host_standard_index<float>&` |  |
| `dataset` |  | `std::optional<raft::host_matrix_view<const float, int64_t, raft::row_major>>` | Default: `std::nullopt`. |

**Returns**

`void`

## CAGRA index build functions

<a id="neighbors-cagra-merge-algo"></a>
### neighbors::cagra::merge_algo

CAGRA index build functions

```cpp
enum class merge_algo {
  AUTO,
  FASTENER,
  REBUILD
};
```

**Values**

| Name | Value |
| --- | --- |
| `AUTO` | `` |
| `FASTENER` | `` |
| `REBUILD` | `` |

<a id="neighbors-cagra-merge-params"></a>
### neighbors::cagra::merge_params

C++ controls for physical CAGRA index merge.

```cpp
struct merge_params {
  merge_algo algo;
  uint32_t levels;
  uint32_t root_fanout;
  uint32_t lower_fanout;
  double leader_fraction;
  uint32_t max_leaders;
  uint32_t leaf_size;
  uint32_t leaf_degree;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `algo` | [`merge_algo`](/api-reference/cpp-api-neighbors-cagra#neighbors-cagra-merge-algo) |  |
| `levels` | `uint32_t` |  |
| `root_fanout` | `uint32_t` |  |
| `lower_fanout` | `uint32_t` |  |
| `leader_fraction` | `double` |  |
| `max_leaders` | `uint32_t` |  |
| `leaf_size` | `uint32_t` |  |
| `leaf_degree` | `uint32_t` |  |
