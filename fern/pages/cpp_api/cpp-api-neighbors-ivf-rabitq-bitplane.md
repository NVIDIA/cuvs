---
slug: api-reference/cpp-api-neighbors-ivf-rabitq-bitplane
---

# IVF Rabitq Bitplane

_Source header: `cuvs/neighbors/ivf_rabitq_bitplane.hpp`_

## IVF-RaBitQ bit-plane index build parameters

<a id="neighbors-ivf-rabitq-rotation-kind"></a>
### neighbors::ivf_rabitq::rotation_kind

The random rotation applied before quantization.

```cpp
enum class rotation_kind : uint8_t {
  haar = 0,
  fht_kac = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `haar` | `0` |
| `fht_kac` | `1` |

<a id="neighbors-ivf-rabitq-factor-dtype"></a>
### neighbors::ivf_rabitq::factor_dtype

Storage type of the level-0 correction factors.

```cpp
enum class factor_dtype : uint8_t {
  float32 = 0,
  float16 = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `float32` | `0` |
| `float16` | `1` |

<a id="neighbors-ivf-rabitq-bitplane-index-params"></a>
### neighbors::ivf_rabitq::bitplane_index_params

Build parameters of an IVF-RaBitQ bit-plane index (`bitplane_index`).

A bit-plane index stores the RaBitQ codes of `cuvs::preprocessing::quantize::rabitq` (a `bits_per_dim`-bit code per padded dimension of each vector's rotated residual to its IVF list centroid) most significant bits first, split into code levels: level `k` holds the next `level_bits[k]` bits of every dimension, as a bit stream per row. Levels `0..k` together are a valid shorter code (a prefix), and every prefix has its own correction factors. A range search scans level 0 of the probed lists, reads further levels only for the pairs a prefix cannot decide, and reads the vector itself only for the pairs no level decides.

Supported metrics: `L2Expanded` (squared Euclidean distance), `InnerProduct` and `CosineExpanded` (`1 - cos`; vectors are normalized before clustering and quantization; a zero-norm query or vector has no cosine and is never in range, as `range_search.hpp` defines).

An index holds at most 2^31 - 1 rows of at most 4096 dimensions.

See `bitplane_memory` for the memory an index takes.

```cpp
struct bitplane_index_params : cuvs::neighbors::index_params {
  uint32_t n_lists;
  uint32_t bits_per_dim;
  std::vector<uint32_t> level_bits;
  factor_dtype level0_factors;
  uint32_t kmeans_n_iters;
  cuvs::cluster::kmeans::kmeans_type kmeans_type;
  uint32_t max_train_points_per_cluster;
  rotation_kind rotation;
  bool fast_quantize;
  uint64_t seed;
  uint32_t device_levels;
  int64_t batch_size;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `n_lists` | `uint32_t` | The number of inverted lists (clusters), at most `cuvs::util::kMaxIvfNLists`. |
| `bits_per_dim` | `uint32_t` | The number of code bits per dimension, in [1, 8]. |
| `level_bits` | `std::vector<uint32_t>` | The bits of every code level, most significant first; they sum to `bits_per_dim`. Level 0 is the level the search scans: 1, 2 or 4 bits. Later levels: 1 to 4 bits each. Empty: 2-bit levels (e.g. \{2, 2, 2\} for 6 bits; `bits_per_dim` must then be even). A 1-bit level 0 scans the least data per row (for very large indexes); wider first levels decide more pairs at once. |
| `level0_factors` | [`factor_dtype`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-factor-dtype) | Storage type of the level-0 factors (the ones every scanned row reads). |
| `kmeans_n_iters` | `uint32_t` | The number of iterations searching for k-means centers. |
| `kmeans_type` | [`cuvs::cluster::kmeans::kmeans_type`](/api-reference/cpp-api-neighbors-common#cluster-kmeans-kmeans-type) | The k-means that trains the list centers: balanced (`KMeansBalanced`, the default: lists of about equal size) or Lloyd's (`KMeans`: random initial centers from the training sample, at most `kmeans_n_iters` iterations, squared L2 distances for every metric, rows normalized for cosine; rows are then assigned to their nearest center in L2).<br /><br />A range search may prefer Lloyd's on clustered data: its centers follow the clusters, so each query's answer lies in fewer lists, the calibrated probe margins are tighter, and fewer rows are scanned for the same recall. The price is list-size skew: the work of a query depends on how large the lists it probes are, which widens the latency tail, and a batch whose queries probe the same large lists scans them in fewer, longer work units; the skew grows with the dataset, so check the list sizes (`list_sizes()`) at very large sizes. |
| `max_train_points_per_cluster` | `uint32_t` | The number of data vectors per cluster used to train the k-means centers (at least 1). |
| `rotation` | [`rotation_kind`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-rotation-kind) | The random rotation applied before quantization. |
| `fast_quantize` | `bool` | Quantize every vector with one pre-estimated scaling factor (faster build). When false, each vector's code is found by a rescale search, which gives slightly tighter codes. See `cuvs::preprocessing::quantize::rabitq::params::use_fast`. |
| `seed` | `uint64_t` | Seed of the random rotation. The rotation is stored in the index, so searches do not depend on the GPU; a rebuild from the same data and seed can differ, though, on another GPU type (the Gaussian draw depends on the launch geometry) and in the last bits of the k-means centers (which accumulate with atomics). |
| `device_levels` | `uint32_t` | The number of leading code levels (and their factors) kept in device memory; 0 keeps every level there. Level 0 is always in device memory. (Levels in host memory are not supported yet: 0 or the number of levels.) |
| `batch_size` | `int64_t` | The number of rows encoded per batch. The dataset is read in order, batch by batch (a host dataset through two pinned staging buffers), and each batch's codes are written to their list positions. A batch needs about `batch_size * (9 * padded_dim + 64)` bytes of device memory (two fp32 rows and one code byte per dimension, the staged rows, per-row scratch), on top of the index, `n_rows * 24` bytes of labels and permutations, and the k-means trainset (`max_train_points_per_cluster * n_lists * dim * 4` bytes). |

## IVF-RaBitQ bit-plane index

<a id="neighbors-ivf-rabitq-bitplane-index"></a>
### neighbors::ivf_rabitq::bitplane_index

An IVF-RaBitQ index with its codes stored as most-significant-first code levels.

Rows are stored list by list ("positions"): the rows of list `l` occupy positions `[list_offsets()[l], list_offsets()[l + 1])`, and `indices()` maps a position to the row's index in the dataset. Code levels and factors are in position order.

The index does not own the rows its exact level reads: they are attached with `update_rows` (the device-memory build attaches its dataset, as CAGRA keeps its dataset), must outlive every search, and are not serialized.

```cpp
template <typename T, typename IdxT>
struct bitplane_index;
```

<a id="neighbors-ivf-rabitq-bitplane-index-bitplane-index"></a>
### neighbors::ivf_rabitq::bitplane_index::bitplane_index

Construct an empty index.

```cpp
explicit bitplane_index(raft::resources const& res);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |

**Returns**

`explicit`

**Additional overload:** `neighbors::ivf_rabitq::bitplane_index::bitplane_index`

Construct an index of the given shape, its arrays allocated but not filled.

```cpp
bitplane_index(raft::resources const& res,
cuvs::distance::DistanceType metric,
int64_t n_rows,
uint32_t dim,
uint32_t n_lists,
const std::vector<uint32_t>& level_bits,
rotation_kind rotation,
factor_dtype level0_factors = factor_dtype::float32,
uint32_t device_levels      = 0);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance metric |
| `n_rows` | in | `int64_t` | number of rows |
| `dim` | in | `uint32_t` | dimensionality of the rows |
| `n_lists` | in | `uint32_t` | number of IVF lists |
| `level_bits` | in | `const std::vector<uint32_t>&` | the bits of every code level (see `bitplane_index_params`) |
| `rotation` | in | [`rotation_kind`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-rotation-kind) | the random rotation |
| `level0_factors` | in | [`factor_dtype`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-factor-dtype) | storage type of the level-0 factors<br />Default: `factor_dtype::float32`. |
| `device_levels` | in | `uint32_t` | the number of leading levels in device memory (0: every level)<br />Default: `0`. |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-bitplane-index-metric"></a>
### neighbors::ivf_rabitq::bitplane_index::metric

Distance metric.

```cpp
[[nodiscard]] auto metric() const noexcept -> cuvs::distance::DistanceType;
```

**Returns**

[`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype)

<a id="neighbors-ivf-rabitq-bitplane-index-size"></a>
### neighbors::ivf_rabitq::bitplane_index::size

Number of indexed rows.

```cpp
[[nodiscard]] auto size() const noexcept -> IdxT;
```

**Returns**

`IdxT`

<a id="neighbors-ivf-rabitq-bitplane-index-dim"></a>
### neighbors::ivf_rabitq::bitplane_index::dim

Dimensionality of the rows.

```cpp
[[nodiscard]] auto dim() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-padded-dim"></a>
### neighbors::ivf_rabitq::bitplane_index::padded_dim

Dimensionality of the codes: `dim` rounded up to a multiple of 64.

```cpp
[[nodiscard]] auto padded_dim() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-n-lists"></a>
### neighbors::ivf_rabitq::bitplane_index::n_lists

Number of IVF lists.

```cpp
[[nodiscard]] auto n_lists() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-bits-per-dim"></a>
### neighbors::ivf_rabitq::bitplane_index::bits_per_dim

Code bits per dimension (the sum of `level_bits()`).

```cpp
[[nodiscard]] auto bits_per_dim() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-level-bits"></a>
### neighbors::ivf_rabitq::bitplane_index::level_bits

The bits of every code level, most significant first.

```cpp
[[nodiscard]] auto level_bits() const noexcept -> const std::vector<uint32_t>&;
```

**Returns**

`const std::vector<uint32_t>&`

<a id="neighbors-ivf-rabitq-bitplane-index-n-levels"></a>
### neighbors::ivf_rabitq::bitplane_index::n_levels

Number of code levels.

```cpp
[[nodiscard]] auto n_levels() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-level-row-bytes"></a>
### neighbors::ivf_rabitq::bitplane_index::level_row_bytes

Bytes of one row of level `k` (`padded_dim * level_bits()[k] / 8`).

```cpp
[[nodiscard]] auto level_row_bytes(uint32_t k) const noexcept -> uint64_t;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `k` |  | `uint32_t` |  |

**Returns**

`uint64_t`

<a id="neighbors-ivf-rabitq-bitplane-index-rotation"></a>
### neighbors::ivf_rabitq::bitplane_index::rotation

The random rotation.

```cpp
[[nodiscard]] auto rotation() const noexcept -> rotation_kind;
```

**Returns**

[`rotation_kind`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-rotation-kind)

<a id="neighbors-ivf-rabitq-bitplane-index-level0-factor-dtype"></a>
### neighbors::ivf_rabitq::bitplane_index::level0_factor_dtype

Storage type of the level-0 factors.

```cpp
[[nodiscard]] auto level0_factor_dtype() const noexcept -> factor_dtype;
```

**Returns**

[`factor_dtype`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-factor-dtype)

<a id="neighbors-ivf-rabitq-bitplane-index-device-levels"></a>
### neighbors::ivf_rabitq::bitplane_index::device_levels

The number of leading levels kept in device memory.

```cpp
[[nodiscard]] auto device_levels() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-level-data"></a>
### neighbors::ivf_rabitq::bitplane_index::level_data

Device-accessible pointer to the codes of level `k` [n_rows, level_row_bytes(k)]: dimension

```cpp
[[nodiscard]] auto level_data(uint32_t k) const noexcept -> const uint8_t*;
```

`d` of a row at bits `[d b, d b + b)` of the row's little-endian bit stream (`b` the level's bits). The level holds bits `[B - P_k, B - P_k + b)` of every `B`-bit code, with `P_k` the bits of levels `0..k`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `k` |  | `uint32_t` |  |

**Returns**

`const uint8_t*`

<a id="neighbors-ivf-rabitq-bitplane-index-level-factor-data"></a>
### neighbors::ivf_rabitq::bitplane_index::level_factor_data

Device-accessible pointer to the fp32 factors of code level `k` [n_rows, 4] (null for level 0

```cpp
[[nodiscard]] auto level_factor_data(uint32_t k) const noexcept -> const float*;
```

with fp16 factors). Level `k`'s code is the prefix of levels `0..k`; its factors are `(f_rescale, f_add, f_error, f_rescale * \|y\|)` in the score form of the metric (see the developer notes of the implementation).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `k` |  | `uint32_t` |  |

**Returns**

`const float*`

<a id="neighbors-ivf-rabitq-bitplane-index-level0-factors-half"></a>
### neighbors::ivf_rabitq::bitplane_index::level0_factors_half

fp16 level-0 factors [n_rows, 4] (empty unless `level0_factor_dtype()` is float16).

```cpp
[[nodiscard]] auto level0_factors_half() const noexcept
-> raft::device_matrix_view<const half, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<const half, int64_t, raft::row_major>`

<a id="neighbors-ivf-rabitq-bitplane-index-level0-factor-scales"></a>
### neighbors::ivf_rabitq::bitplane_index::level0_factor_scales

Per-list scales of the fp16 level-0 factors [n_lists, 4].

```cpp
[[nodiscard]] auto level0_factor_scales() const noexcept
-> raft::device_matrix_view<const float, int64_t, raft::row_major>;
```

A stored value times its list's scale is the factor (empty unless `level0_factor_dtype()` is float16).

**Returns**

`raft::device_matrix_view<const float, int64_t, raft::row_major>`

<a id="neighbors-ivf-rabitq-bitplane-index-codes"></a>
### neighbors::ivf_rabitq::bitplane_index::codes

Every level's codes, concatenated in level order.

```cpp
[[nodiscard]] auto codes() const noexcept -> raft::device_vector_view<const uint8_t, int64_t>;
```

**Returns**

`raft::device_vector_view<const uint8_t, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-factors"></a>
### neighbors::ivf_rabitq::bitplane_index::factors

Every fp32 factor, concatenated in level order ([n_levels or n_levels - 1, n_rows, 4]).

```cpp
[[nodiscard]] auto factors() const noexcept -> raft::device_vector_view<const float, int64_t>;
```

**Returns**

`raft::device_vector_view<const float, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-centers"></a>
### neighbors::ivf_rabitq::bitplane_index::centers

IVF list centroids [n_lists, dim].

```cpp
[[nodiscard]] auto centers() noexcept
-> raft::device_matrix_view<float, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<float, int64_t, raft::row_major>`

<a id="neighbors-ivf-rabitq-bitplane-index-center-norms"></a>
### neighbors::ivf_rabitq::bitplane_index::center_norms

Upward-rounded L2 norms of the centroids [n_lists].

```cpp
[[nodiscard]] auto center_norms() noexcept -> raft::device_vector_view<float, int64_t>;
```

**Returns**

`raft::device_vector_view<float, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-rotated-centers"></a>
### neighbors::ivf_rabitq::bitplane_index::rotated_centers

Rotated, zero-padded centroids [n_lists, padded_dim].

```cpp
[[nodiscard]] auto rotated_centers() noexcept
-> raft::device_matrix_view<float, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<float, int64_t, raft::row_major>`

<a id="neighbors-ivf-rabitq-bitplane-index-list-offsets"></a>
### neighbors::ivf_rabitq::bitplane_index::list_offsets

First position of every list, and the total [n_lists + 1].

```cpp
[[nodiscard]] auto list_offsets() noexcept -> raft::device_vector_view<int64_t, int64_t>;
```

**Returns**

`raft::device_vector_view<int64_t, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-list-sizes"></a>
### neighbors::ivf_rabitq::bitplane_index::list_sizes

Number of rows of every list [n_lists].

```cpp
[[nodiscard]] auto list_sizes() noexcept -> raft::device_vector_view<uint32_t, int64_t>;
```

**Returns**

`raft::device_vector_view<uint32_t, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-max-residual-norms"></a>
### neighbors::ivf_rabitq::bitplane_index::max_residual_norms

Largest residual norm \|x - c_l\| of every list, rounded up [n_lists].

```cpp
[[nodiscard]] auto max_residual_norms() noexcept -> raft::device_vector_view<float, int64_t>;
```

**Returns**

`raft::device_vector_view<float, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-indices"></a>
### neighbors::ivf_rabitq::bitplane_index::indices

Dataset index of the row at every position [n_rows].

```cpp
[[nodiscard]] auto indices() noexcept -> raft::device_vector_view<IdxT, int64_t>;
```

**Returns**

`raft::device_vector_view<IdxT, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-rotation-matrix"></a>
### neighbors::ivf_rabitq::bitplane_index::rotation_matrix

The Haar rotation matrix [padded_dim, padded_dim] (empty for `rotation_kind::fht_kac`).

```cpp
[[nodiscard]] auto rotation_matrix() noexcept
-> raft::device_matrix_view<float, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<float, int64_t, raft::row_major>`

<a id="neighbors-ivf-rabitq-bitplane-index-fht-rotator"></a>
### neighbors::ivf_rabitq::bitplane_index::fht_rotator

The `fht_kac` rotator (empty for `rotation_kind::haar`).

```cpp
[[nodiscard]] auto fht_rotator() const noexcept
-> const cuvs::preprocessing::quantize::rabitq::rotator<float>&;
```

**Returns**

[`const cuvs::preprocessing::quantize::rabitq::rotator<float>&`](/api-reference/cpp-api-preprocessing-quantize-rabitq#preprocessing-quantize-rabitq-rotator)

<a id="neighbors-ivf-rabitq-bitplane-index-encoder"></a>
### neighbors::ivf_rabitq::bitplane_index::encoder

The RaBitQ encoder the codes were made with.

```cpp
[[nodiscard]] auto encoder() const noexcept
-> const cuvs::preprocessing::quantize::rabitq::encoder&;
```

**Returns**

[`const cuvs::preprocessing::quantize::rabitq::encoder&`](/api-reference/cpp-api-preprocessing-quantize-rabitq#preprocessing-quantize-rabitq-encoder)

<a id="neighbors-ivf-rabitq-bitplane-index-set-encoder"></a>
### neighbors::ivf_rabitq::bitplane_index::set_encoder

For the build and the deserializer only: the encoder must be the one the codes were made with.

```cpp
void set_encoder(const cuvs::preprocessing::quantize::rabitq::encoder& e);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `e` |  | [`const cuvs::preprocessing::quantize::rabitq::encoder&`](/api-reference/cpp-api-preprocessing-quantize-rabitq#preprocessing-quantize-rabitq-encoder) |  |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-bitplane-index-rotation-error"></a>
### neighbors::ivf_rabitq::bitplane_index::rotation_error

Bound on the relative floating-point error of the rotation as applied to a vector.

```cpp
[[nodiscard]] auto rotation_error() const noexcept -> float;
```

The measured orthogonality defect plus rounding, set at build time. It widens every code-level bound slightly, so that floating-point error cannot flip a code decision.

**Returns**

`float`

<a id="neighbors-ivf-rabitq-bitplane-index-set-rotation-error"></a>
### neighbors::ivf_rabitq::bitplane_index::set_rotation_error

Set the rotation's error bound (for the build and the deserializer only).

```cpp
void set_rotation_error(float e) noexcept;
```

A value below the rotation's actual error makes the code-level bounds non-rigorous.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `e` |  | `float` |  |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-bitplane-index-rows"></a>
### neighbors::ivf_rabitq::bitplane_index::rows

The attached rows [n_rows, dim] in dataset order, if any.

```cpp
[[nodiscard]] auto rows() const noexcept
-> const std::optional<raft::device_matrix_view<const T, int64_t, raft::row_major>>&;
```

**Returns**

`const std::optional<raft::device_matrix_view<const T, int64_t, raft::row_major>>&`

<a id="neighbors-ivf-rabitq-bitplane-index-update-rows"></a>
### neighbors::ivf_rabitq::bitplane_index::update_rows

Attach the rows the exact level reads (non-owning; they must outlive every search).

```cpp
void update_rows(raft::resources const& res,
raft::device_matrix_view<const T, int64_t, raft::row_major> rows);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `rows` | in | `raft::device_matrix_view<const T, int64_t, raft::row_major>` | the dataset rows [n_rows, dim] on device, in dataset order |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::bitplane_index::update_rows`

Attach rows in host memory that the device can access (pinned or managed memory).

```cpp
void update_rows(raft::resources const& res,
raft::host_matrix_view<const T, int64_t, raft::row_major> rows);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `rows` | in | `raft::host_matrix_view<const T, int64_t, raft::row_major>` | the dataset rows [n_rows, dim], in dataset order |

**Returns**

`void`

## IVF-RaBitQ bit-plane index memory

<a id="neighbors-ivf-rabitq-bitplane-memory-estimate"></a>
### neighbors::ivf_rabitq::bitplane_memory_estimate

The memory a bit-plane index takes (see `bitplane_memory`).

```cpp
struct bitplane_memory_estimate {
  uint64_t device_bytes;
  uint64_t host_bytes;
  uint64_t row_bytes;
  std::vector<level> levels;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `device_bytes` | `uint64_t` | Device memory of the index: levels and factors in device memory, lists, centroids, rotation. |
| `host_bytes` | `uint64_t` | Pinned host memory of the index: the levels kept in host memory. |
| `row_bytes` | `uint64_t` | The rows the exact level reads, wherever they are attached (`n_rows * dim * row_size`). |
| `levels` | [`std::vector<level>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-memory-estimate-level) |  |

<a id="neighbors-ivf-rabitq-bitplane-memory-estimate-level"></a>
### neighbors::ivf_rabitq::bitplane_memory_estimate::level

One code level.

```cpp
struct level {
  uint32_t bits;
  uint64_t code_bytes;
  uint64_t factor_bytes;
  bool on_device;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `bits` | `uint32_t` |  |
| `code_bytes` | `uint64_t` |  |
| `factor_bytes` | `uint64_t` |  |
| `on_device` | `bool` |  |

<a id="neighbors-ivf-rabitq-bitplane-memory"></a>
### neighbors::ivf_rabitq::bitplane_memory

The memory a bit-plane index of `n_rows` rows of `dim` dimensions takes with `params`.

```cpp
auto bitplane_memory(int64_t n_rows,
uint32_t dim,
const bitplane_index_params& params,
size_t row_size = sizeof(half)) -> bitplane_memory_estimate;
```

Example: 10^9 rows of D = 768 in 2^16 lists, `level_bits = {1, 2, 3}`, fp16 level-0 factors, level 0 in device memory and levels 1 and 2 in host memory (`device_levels = 1`):

- level 0: 96 GB of codes + 8 GB of factors (device);
- level 1: 192 GB + 16 GB; level 2: 288 GB + 16 GB (host);
- ids, lists and centroids: about 8.4 GB (device);
- fp16 rows: 1.5 TB (attached with `update_rows`).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `n_rows` | in | `int64_t` | number of rows |
| `dim` | in | `uint32_t` | dimensionality |
| `params` | in | [`const bitplane_index_params&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index-params) | build parameters |
| `row_size` | in | `size_t` | bytes per element of the rows (2 for half, 4 for float)<br />Default: `sizeof(half)`. |

**Returns**

[`bitplane_memory_estimate`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-memory-estimate)

## IVF-RaBitQ bit-plane index build

<a id="neighbors-ivf-rabitq-build"></a>
### neighbors::ivf_rabitq::build

Build a bit-plane index from a dataset in device memory, and attach it as the index's rows.

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>;
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index_params&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index-params) | build parameters |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | a row-major matrix [n_rows, dim] on device; it must outlive the index's searches (or be replaced with `update_rows`) |

**Returns**

[`cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index)

**Additional overload:** `neighbors::ivf_rabitq::build`

Build a bit-plane index from half-precision device rows (see the float overload).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
raft::device_matrix_view<const half, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index_params&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index-params) |  |
| `dataset` |  | `raft::device_matrix_view<const half, int64_t, raft::row_major>` |  |

**Returns**

[`cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index)

**Additional overload:** `neighbors::ivf_rabitq::build`

Build a bit-plane index from a dataset in host memory (for example an mmap of a file).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
raft::host_matrix_view<const float, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>;
```

The dataset is read once in order for the labels and once for the codes, in batches of `params.batch_size` rows staged through pinned buffers; only the codes and factors are kept. No rows are attached: call `update_rows` before searching.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index_params&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index-params) | build parameters |
| `dataset` | in | `raft::host_matrix_view<const float, int64_t, raft::row_major>` | a row-major matrix [n_rows, dim] on host |

**Returns**

[`cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index)

**Additional overload:** `neighbors::ivf_rabitq::build`

Build a bit-plane index from half-precision host rows (see the float overload).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
raft::host_matrix_view<const half, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index_params&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index-params) |  |
| `dataset` |  | `raft::host_matrix_view<const half, int64_t, raft::row_major>` |  |

**Returns**

[`cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index)

## IVF-RaBitQ bit-plane index serialize

<a id="neighbors-ivf-rabitq-serialize"></a>
### neighbors::ivf_rabitq::serialize

Write a bit-plane index to a stream. The attached rows are not written.

```cpp
void serialize(raft::resources const& res,
std::ostream& os,
const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `os` | out | `std::ostream&` | the output stream |
| `index` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::serialize`

Write a bit-plane index with half-precision rows to a stream.

```cpp
void serialize(raft::resources const& res,
std::ostream& os,
const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `index` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::serialize`

Write a bit-plane index to a file. The attached rows are not written.

```cpp
void serialize(raft::resources const& res,
const std::string& filename,
const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `filename` | in | `const std::string&` | the file to write |
| `index` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::serialize`

Write a bit-plane index with half-precision rows to a file.

```cpp
void serialize(raft::resources const& res,
const std::string& filename,
const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-deserialize"></a>
### neighbors::ivf_rabitq::deserialize

Read a bit-plane index from a stream written by `serialize`. Attach its rows with `update_rows` before searching.

```cpp
void deserialize(raft::resources const& res,
std::istream& is,
cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>* index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `is` | in | `std::istream&` | the input stream |
| `index` | out | [`cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::deserialize`

Read a bit-plane index with half-precision rows from a stream.

```cpp
void deserialize(raft::resources const& res,
std::istream& is,
cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>* index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `is` |  | `std::istream&` |  |
| `index` |  | [`cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::deserialize`

Read a bit-plane index from a file written by `serialize`.

```cpp
void deserialize(raft::resources const& res,
const std::string& filename,
cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>* index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `filename` | in | `const std::string&` | the file to read |
| `index` | out | [`cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::deserialize`

Read a bit-plane index with half-precision rows from a file.

```cpp
void deserialize(raft::resources const& res,
const std::string& filename,
cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>* index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | [`cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |

**Returns**

`void`

## IVF-RaBitQ bit-plane index helpers

<a id="neighbors-ivf-rabitq-helpers-bitplane-codepacker-pack"></a>
### neighbors::ivf_rabitq::helpers::bitplane_codepacker::pack

Pack per-dimension RaBitQ codes into most-significant-first code levels.

```cpp
void pack(raft::resources const& res,
raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> codes,
const std::vector<uint32_t>& level_bits,
raft::device_vector_view<uint8_t, int64_t> levels);
```

`codes` is the layout `cuvs::preprocessing::quantize::rabitq::transform_residuals` writes: one byte per padded dimension holding a `sum(level_bits)`-bit value. Level `k` holds the next `level_bits[k]` bits below the levels before it, as a little-endian bit stream per row (dimension `d` at bits `[d b, d b + b)`, `b = level_bits[k]`), all levels concatenated in level order.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `codes` | in | `raft::device_matrix_view<const uint8_t, int64_t, raft::row_major>` | per-dimension codes [n_rows, padded_dim] on device (`padded_dim` a multiple of 32, data 4-byte aligned) |
| `level_bits` | in | `const std::vector<uint32_t>&` | bits of every level (each in [1, 8], summing to at most 8) |
| `levels` | out | `raft::device_vector_view<uint8_t, int64_t>` | [n_rows * padded_dim * sum(level_bits) / 8] on device |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-helpers-bitplane-codepacker-unpack"></a>
### neighbors::ivf_rabitq::helpers::bitplane_codepacker::unpack

Unpack the leading `n_levels` levels into per-dimension code prefixes (the inverse of `pack` when `n_levels` is every level).

```cpp
void unpack(raft::resources const& res,
raft::device_vector_view<const uint8_t, int64_t> levels,
const std::vector<uint32_t>& level_bits,
uint32_t n_levels,
raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `levels` | in | `raft::device_vector_view<const uint8_t, int64_t>` | packed levels as `pack` writes them, on device |
| `level_bits` | in | `const std::vector<uint32_t>&` | bits of every level of `levels` |
| `n_levels` | in | `uint32_t` | number of leading levels to unpack |
| `codes` | out | `raft::device_matrix_view<uint8_t, int64_t, raft::row_major>` | [n_rows, padded_dim] on device: the prefix of each code (the top `sum(level_bits[0..n_levels))` bits, as an integer) |

**Returns**

`void`
