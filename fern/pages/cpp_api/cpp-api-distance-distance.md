---
slug: api-reference/cpp-api-distance-distance
---

# Distance

_Source header: `cuvs/distance/distance.hpp`_

## Types

<a id="distance-distancetype"></a>
### distance::DistanceType

enum to tell how to compute distance

```cpp
enum class DistanceType : int {
  L2Expanded = 0,
  L2SqrtExpanded = 1,
  CosineExpanded = 2,
  L1 = 3,
  L2Unexpanded = 4,
  L2SqrtUnexpanded = 5,
  InnerProduct = 6,
  Linf = 7,
  Canberra = 8,
  LpUnexpanded = 9,
  CorrelationExpanded = 10,
  JaccardExpanded = 11,
  HellingerExpanded = 12,
  Haversine = 13,
  BrayCurtis = 14,
  JensenShannon = 15,
  HammingUnexpanded = 16,
  KLDivergence = 17,
  RusselRaoExpanded = 18,
  DiceExpanded = 19,
  BitwiseHamming = 20,
  BitwiseJaccard = 21,
  Precomputed = 100,
  CustomUDF = 101
};
```

**Values**

| Name | Value |
| --- | --- |
| `L2Expanded` | `0` |
| `L2SqrtExpanded` | `1` |
| `CosineExpanded` | `2` |
| `L1` | `3` |
| `L2Unexpanded` | `4` |
| `L2SqrtUnexpanded` | `5` |
| `InnerProduct` | `6` |
| `Linf` | `7` |
| `Canberra` | `8` |
| `LpUnexpanded` | `9` |
| `CorrelationExpanded` | `10` |
| `JaccardExpanded` | `11` |
| `HellingerExpanded` | `12` |
| `Haversine` | `13` |
| `BrayCurtis` | `14` |
| `JensenShannon` | `15` |
| `HammingUnexpanded` | `16` |
| `KLDivergence` | `17` |
| `RusselRaoExpanded` | `18` |
| `DiceExpanded` | `19` |
| `BitwiseHamming` | `20` |
| `BitwiseJaccard` | `21` |
| `Precomputed` | `100` |
| `CustomUDF` | `101` |

<a id="distance-densitykerneltype"></a>
### distance::DensityKernelType

Density kernel type for Kernel Density Estimation.

These are the smoothing kernels used in KDE — distinct from the dot-product kernels (RBF, Polynomial, etc.) in cuvs::distance::kernels used by SVMs.

```cpp
enum class DensityKernelType : int {
  Gaussian = 0,
  Tophat = 1,
  Epanechnikov = 2,
  Exponential = 3,
  Linear = 4,
  Cosine = 5
};
```

**Values**

| Name | Value |
| --- | --- |
| `Gaussian` | `0` |
| `Tophat` | `1` |
| `Epanechnikov` | `2` |
| `Exponential` | `3` |
| `Linear` | `4` |
| `Cosine` | `5` |

<a id="distance-kernels-kernelparams"></a>
### distance::kernels::KernelParams

Parameters for kernel matrices.

The following kernels are implemented:

- LINEAR $K(x_1,x_2) = \langle x_1,x_2 \rangle,$ where $\langle , \rangle$ is the dot product
- POLYNOMIAL $K(x_1, x_2) = (\gamma \langle x_1,x_2 \rangle + \mathrm{coef0})^\mathrm{degree}$
- RBF $K(x_1, x_2) = \exp(- \gamma \lVert x_1-x_2 \rVert^2)$
- TANH $K(x_1, x_2) = \tanh(\gamma \langle x_1,x_2 \rangle + \mathrm{coef0})$

```cpp
struct KernelParams {
  KernelType kernel;
  int degree;
  double gamma;
  double coef0;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `kernel` | `KernelType` |  |
| `degree` | `int` |  |
| `gamma` | `double` |  |
| `coef0` | `double` |  |

## Pairwise Distances API

<a id="distance-pairwise-distance"></a>
### distance::pairwise_distance

Compute pairwise distances for two matrices

```cpp
void pairwise_distance(
raft::resources const& handle,
raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> const x,
raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> const y,
raft::device_matrix_view<float, std::int64_t, raft::layout_c_contiguous> dist,
cuvs::distance::DistanceType metric,
float metric_arg = 2.0f);
```

Note: Only contiguous row- or column-major layouts supported currently.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle for managing expensive resources |
| `x` | in | `raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> const` | first set of points (size n*k) |
| `y` | in | `raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> const` | second set of points (size m*k) |
| `dist` | out | `raft::device_matrix_view<float, std::int64_t, raft::layout_c_contiguous>` | output distance matrix (size n*m) |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance to evaluate |
| `metric_arg` | in | `float` | metric argument (used for Minkowski distance)<br />Default: `2.0f`. |

**Returns**

`void`

**Additional overload:** `distance::pairwise_distance`

Compute pairwise distances for two matrices

```cpp
void pairwise_distance(
raft::resources const& handle,
raft::device_matrix_view<const double, std::int64_t, raft::layout_c_contiguous> const x,
raft::device_matrix_view<const double, std::int64_t, raft::layout_c_contiguous> const y,
raft::device_matrix_view<double, std::int64_t, raft::layout_c_contiguous> dist,
cuvs::distance::DistanceType metric,
double metric_arg = 2.0f);
```

Note: Only contiguous row- or column-major layouts supported currently.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle for managing expensive resources |
| `x` | in | `raft::device_matrix_view<const double, std::int64_t, raft::layout_c_contiguous> const` | first set of points (size n*k) |
| `y` | in | `raft::device_matrix_view<const double, std::int64_t, raft::layout_c_contiguous> const` | second set of points (size m*k) |
| `dist` | out | `raft::device_matrix_view<double, std::int64_t, raft::layout_c_contiguous>` | output distance matrix (size n*m) |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance to evaluate |
| `metric_arg` | in | `double` | metric argument (used for Minkowski distance)<br />Default: `2.0f`. |

**Returns**

`void`

**Additional overload:** `distance::pairwise_distance`

Compute pairwise distances for two matrices

```cpp
void pairwise_distance(
raft::resources const& handle,
raft::device_matrix_view<const half, std::int64_t, raft::layout_c_contiguous> const x,
raft::device_matrix_view<const half, std::int64_t, raft::layout_c_contiguous> const y,
raft::device_matrix_view<float, std::int64_t, raft::layout_c_contiguous> dist,
cuvs::distance::DistanceType metric,
float metric_arg = 2.0f);
```

Note: Only contiguous row- or column-major layouts supported currently.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle for managing expensive resources |
| `x` | in | `raft::device_matrix_view<const half, std::int64_t, raft::layout_c_contiguous> const` | first set of points (size n*k) |
| `y` | in | `raft::device_matrix_view<const half, std::int64_t, raft::layout_c_contiguous> const` | second set of points (size m*k) |
| `dist` | out | `raft::device_matrix_view<float, std::int64_t, raft::layout_c_contiguous>` | output distance matrix (size n*m) |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance to evaluate |
| `metric_arg` | in | `float` | metric argument (used for Minkowski distance)<br />Default: `2.0f`. |

**Returns**

`void`

**Additional overload:** `distance::pairwise_distance`

Compute pairwise distances for two matrices

```cpp
void pairwise_distance(
raft::resources const& handle,
raft::device_matrix_view<const float, std::int64_t, raft::layout_f_contiguous> const x,
raft::device_matrix_view<const float, std::int64_t, raft::layout_f_contiguous> const y,
raft::device_matrix_view<float, std::int64_t, raft::layout_f_contiguous> dist,
cuvs::distance::DistanceType metric,
float metric_arg = 2.0f);
```

Note: Only contiguous row- or column-major layouts supported currently.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle for managing expensive resources |
| `x` | in | `raft::device_matrix_view<const float, std::int64_t, raft::layout_f_contiguous> const` | first set of points (size n*k) |
| `y` | in | `raft::device_matrix_view<const float, std::int64_t, raft::layout_f_contiguous> const` | second set of points (size m*k) |
| `dist` | out | `raft::device_matrix_view<float, std::int64_t, raft::layout_f_contiguous>` | output distance matrix (size n*m) |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance to evaluate |
| `metric_arg` | in | `float` | metric argument (used for Minkowski distance)<br />Default: `2.0f`. |

**Returns**

`void`

**Additional overload:** `distance::pairwise_distance`

Compute pairwise distances for two matrices

```cpp
void pairwise_distance(
raft::resources const& handle,
raft::device_matrix_view<const double, std::int64_t, raft::layout_f_contiguous> const x,
raft::device_matrix_view<const double, std::int64_t, raft::layout_f_contiguous> const y,
raft::device_matrix_view<double, std::int64_t, raft::layout_f_contiguous> dist,
cuvs::distance::DistanceType metric,
double metric_arg = 2.0f);
```

Note: Only contiguous row- or column-major layouts supported currently.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle for managing expensive resources |
| `x` | in | `raft::device_matrix_view<const double, std::int64_t, raft::layout_f_contiguous> const` | first set of points (size n*k) |
| `y` | in | `raft::device_matrix_view<const double, std::int64_t, raft::layout_f_contiguous> const` | second set of points (size m*k) |
| `dist` | out | `raft::device_matrix_view<double, std::int64_t, raft::layout_f_contiguous>` | output distance matrix (size n*m) |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance to evaluate |
| `metric_arg` | in | `double` | metric argument (used for Minkowski distance)<br />Default: `2.0f`. |

**Returns**

`void`

**Additional overload:** `distance::pairwise_distance`

Compute pairwise distances for two matrices

```cpp
void pairwise_distance(
raft::resources const& handle,
raft::device_matrix_view<const half, std::int64_t, raft::layout_f_contiguous> const x,
raft::device_matrix_view<const half, std::int64_t, raft::layout_f_contiguous> const y,
raft::device_matrix_view<float, std::int64_t, raft::layout_f_contiguous> dist,
cuvs::distance::DistanceType metric,
float metric_arg = 2.0f);
```

Note: Only contiguous row- or column-major layouts supported currently.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft handle for managing expensive resources |
| `x` | in | `raft::device_matrix_view<const half, std::int64_t, raft::layout_f_contiguous> const` | first set of points (size n*k) |
| `y` | in | `raft::device_matrix_view<const half, std::int64_t, raft::layout_f_contiguous> const` | second set of points (size m*k) |
| `dist` | out | `raft::device_matrix_view<float, std::int64_t, raft::layout_f_contiguous>` | output distance matrix (size n*m) |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance to evaluate |
| `metric_arg` | in | `float` | metric argument (used for Minkowski distance)<br />Default: `2.0f`. |

**Returns**

`void`

**Additional overload:** `distance::pairwise_distance`

Compute sparse pairwise distances between x and y, using the provided input configuration and distance function.

```cpp
void pairwise_distance(raft::resources const& handle,
raft::device_csr_matrix_view<const float, int, int, int> x,
raft::device_csr_matrix_view<const float, int, int, int> y,
raft::device_matrix_view<float, int, raft::row_major> dist,
cuvs::distance::DistanceType metric,
float metric_arg = 2.0f);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft::resources |
| `x` | in | `raft::device_csr_matrix_view<const float, int, int, int>` | raft::device_csr_matrix_view |
| `y` | in | `raft::device_csr_matrix_view<const float, int, int, int>` | raft::device_csr_matrix_view |
| `dist` | out | `raft::device_matrix_view<float, int, raft::row_major>` | raft::device_matrix_view dense matrix |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance metric to use |
| `metric_arg` | in | `float` | metric argument (used for Minkowski distance)<br />Default: `2.0f`. |

**Returns**

`void`

**Additional overload:** `distance::pairwise_distance`

Compute sparse pairwise distances between x and y, using the provided input configuration and distance function.

```cpp
void pairwise_distance(raft::resources const& handle,
raft::device_csr_matrix_view<const double, int, int, int> x,
raft::device_csr_matrix_view<const double, int, int, int> y,
raft::device_matrix_view<double, int, raft::row_major> dist,
cuvs::distance::DistanceType metric,
float metric_arg = 2.0f);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | raft::resources |
| `x` | in | `raft::device_csr_matrix_view<const double, int, int, int>` | raft::device_csr_matrix_view |
| `y` | in | `raft::device_csr_matrix_view<const double, int, int, int>` | raft::device_csr_matrix_view |
| `dist` | out | `raft::device_matrix_view<double, int, raft::row_major>` | raft::device_matrix_view dense matrix |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance metric to use |
| `metric_arg` | in | `float` | metric argument (used for Minkowski distance)<br />Default: `2.0f`. |

**Returns**

`void`

## Row-wise Distances API

<a id="distance-bitmaskview"></a>
### distance::BitmaskView

Read-only view of a packed validity mask in device memory.

```cpp
struct BitmaskView {
  raft::device_vector_view<const std::uint32_t, std::int64_t> words;
  std::int64_t bit_offset;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `words` | `raft::device_vector_view<const std::uint32_t, std::int64_t>` | Packed words, with the least significant bit first. |
| `bit_offset` | `std::int64_t` | Index of the first logical bit in words. |

<a id="distance-inputvalidity"></a>
### distance::InputValidity

Optional validity masks for a contiguous row-major input.

```cpp
struct InputValidity {
  std::optional<BitmaskView> rows;
  std::optional<BitmaskView> elements;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `rows` | [`std::optional<BitmaskView>`](/api-reference/cpp-api-distance-distance#distance-bitmaskview) | One bit per row. |
| `elements` | [`std::optional<BitmaskView>`](/api-reference/cpp-api-distance-distance#distance-bitmaskview) | One bit per element, in row-major order. |

<a id="distance-rowwise-distance"></a>
### distance::rowwise_distance

Compute one score per pair of corresponding rows.

```cpp
void rowwise_distance(
raft::resources const& handle,
raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> x,
raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> y,
raft::device_vector_view<float, std::int64_t> out,
DistanceType metric);
```

Inputs are contiguous row-major FP32 matrices with the same number of columns. With equal row counts, score i compares row i of x with row i of y. Either input can have one row, which is paired with every row of the other input. A singleton paired with a zero-row input produces zero scores.

Supported metrics are DistanceType::InnerProduct, DistanceType::L2Unexpanded (squared L2), and DistanceType::CosineExpanded (1 minus cosine similarity). Subtracting the stored FP32 cosine distance from 1 gives an approximate similarity. Very small similarities can round to zero in this conversion. An empty vector (zero columns) yields NaN. Cosine distance also yields NaN when either norm is zero. NaN elements propagate through the calculation.

The score buffer must be disjoint from the inputs. Work is enqueued on the stream in `handle`. The caller keeps the buffers alive until the work on that stream completes.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | RAFT resources. |
| `x` | in | `raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous>` | Left-hand input matrix. |
| `y` | in | `raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous>` | Right-hand input matrix. |
| `out` | out | `raft::device_vector_view<float, std::int64_t>` | One score per row after broadcasting. |
| `metric` | in | [`DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | Metric to evaluate. |

**Returns**

`void`

**Additional overload:** `distance::rowwise_distance`

Compute row-wise scores and an output validity mask.

```cpp
void rowwise_distance(
raft::resources const& handle,
raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> x,
raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> y,
raft::device_vector_view<float, std::int64_t> out,
DistanceType metric,
InputValidity x_validity,
InputValidity y_validity,
raft::device_vector_view<std::uint32_t, std::int64_t> out_validity);
```

Shapes, broadcasting and numeric results follow the overload above. Each omitted input mask represents an all-valid mask. A score is valid only if both rows and all their elements are valid. Invalid score slots are left untouched. A NaN score can be valid.

All masks use 32-bit words with 1 meaning valid. A row mask has one bit per input row. In an input with D columns, feature j of row i uses element bit i * D + j. Each supplied mask starts at its bit_offset and its word buffer must cover that offset and all the mask entries. Broadcast inputs use their original masks for every comparison.

The output mask starts at bit 0 and requires ceil(out.size() / 32) words. Unused bits in its last word are set to 0. Its buffer must be disjoint from the other buffers and stay alive until the work on the stream completes.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | RAFT resources. |
| `x` | in | `raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous>` | Left-hand input matrix. |
| `y` | in | `raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous>` | Right-hand input matrix. |
| `out` | out | `raft::device_vector_view<float, std::int64_t>` | One score per row after broadcasting. |
| `metric` | in | [`DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | Metric to evaluate. |
| `x_validity` | in | [`InputValidity`](/api-reference/cpp-api-distance-distance#distance-inputvalidity) | Row and element masks for x. |
| `y_validity` | in | [`InputValidity`](/api-reference/cpp-api-distance-distance#distance-inputvalidity) | Row and element masks for y. |
| `out_validity` | out | `raft::device_vector_view<std::uint32_t, std::int64_t>` | Packed mask with one bit per score. |

**Returns**

`void`
