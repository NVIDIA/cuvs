---
slug: api-reference/cpp-api-preprocessing-quantize-scalar
---

# Scalar

_Source header: `cuvs/preprocessing/quantize/scalar.hpp`_

## Scalar quantizer utilities

<a id="preprocessing-quantize-scalar-quantization-mode"></a>
### preprocessing::quantize::scalar::quantization_mode

Select global or per-dimension quantization bounds.

```cpp
enum class quantization_mode {
  GLOBAL,
  PER_DIM,
  PER_DIM_SHARED_SCALE
};
```

**Values**

| Name | Value | Description |
| --- | --- | --- |
| `GLOBAL` | `` | one lower and one upper bound shared by all dimensions. |
| `PER_DIM` | `` | a lower and an upper bound for each dimension, so each dimension has its own offset and scale. |
| `PER_DIM_SHARED_SCALE` | `` | one offset per dimension and one scale for all dimensions. For two rows encoded with the same scale and offsets, multiply the L2 distance between their codes by `quantizer::shared_scale<T>()`, where `T` is the input type. The result differs from the original L2 distance by at most the sum of the two row error bounds. These bounds use `lower + scale * (code + 128)`, not the output of inverse_transform. If the ranges vary widely, consider rotating the data first, e.g. with the RaBitQ rotator. |

<a id="preprocessing-quantize-scalar-params"></a>
### preprocessing::quantize::scalar::params

quantizer parameters.

```cpp
struct params {
  float quantile;
  quantization_mode range;
  int64_t device_buffer_samples;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `quantile` | `float` | Fraction used to select bounds in GLOBAL mode. Must be in (0, 1] in that mode. Ignored in per-dimension modes, which warn if this is not 1. |
| `range` | [`quantization_mode`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantization-mode) | Per-dimension training uses the minimum and maximum of each dimension across all rows of a nonempty, finite dataset. Transforms map each dimension's bounds to the quantized range exactly as global bounds are mapped. PER_DIM_SHARED_SCALE then widens every dimension's bounds, around their midpoint, to the width of the widest dimension. |
| `device_buffer_samples` | `int64_t` | Maximum rows staged on device per batch for per-dimension host training and host dataset build. Global training stages its own sample of rows instead.<br />Default: 65536. Zero processes the entire host input in one batch. Ignored for device input. Multiple batches use two input buffers when res has an auxiliary stream pool, and one otherwise. Each input buffer uses at most device_buffer_samples * dim * sizeof(T) bytes, in addition to reduction and encoding workspace. Substitute n_rows when it is zero. |

<a id="preprocessing-quantize-scalar-quantizer"></a>
### preprocessing::quantize::scalar::quantizer

Owns the bounds used to quantize half, float or double data.

Bounds are fixed at construction. Keep the quantizer alive until GPU work using it finishes.

```cpp
struct quantizer;
```

<a id="preprocessing-quantize-scalar-quantizer-global-type"></a>
### preprocessing::quantize::scalar::quantizer::global_type

One range shared by all dimensions.

```cpp
struct global_type {
  double min;
  double max;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `min` | `double` | Lower bound shared by all dimensions. |
| `max` | `double` | Upper bound shared by all dimensions. |

<a id="preprocessing-quantize-scalar-quantizer-per-dim-type"></a>
### preprocessing::quantize::scalar::quantizer::per_dim_type

A separate range for each dimension.

```cpp
struct per_dim_type {
  raft::device_vector<double, int64_t> mins;
  raft::device_vector<double, int64_t> maxs;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `mins` | `raft::device_vector<double, int64_t>` | One finite lower bound per dimension, with mins[j] &lt;= maxs[j]. |
| `maxs` | `raft::device_vector<double, int64_t>` | One finite upper bound per dimension; must have the same extent as mins. |

<a id="preprocessing-quantize-scalar-quantizer-per-dim-shared-scale-type"></a>
### preprocessing::quantize::scalar::quantizer::per_dim_shared_scale_type

Dimension `j` has bounds `[mins[j], mins[j] + width]`.

```cpp
struct per_dim_shared_scale_type {
  raft::device_vector<double, int64_t> mins;
  double width;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `mins` | `raft::device_vector<double, int64_t>` | One finite lower bound per dimension, with mins[j] + width finite. |
| `width` | `double` | Finite, nonnegative width shared by all dimensions. |

<a id="preprocessing-quantize-scalar-quantizer-quantizer"></a>
### preprocessing::quantize::scalar::quantizer::quantizer

Construct default global bounds.

```cpp
quantizer() = default;
```

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::quantizer::quantizer`

Construct from finite global bounds with min &lt;= max.

```cpp
quantizer(double min, double max);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `min` |  | `double` |  |
| `max` |  | `double` |  |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::quantizer::quantizer`

Train from a row-major host or device matrix.

```cpp
template <typename T, typename Accessor>
quantizer(raft::resources const& res,
params params,
raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> dataset);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | [`params`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-params) |  |
| `dataset` |  | `raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor>` |  |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::quantizer::quantizer`

Copy nonempty device bounds of equal length, with finite min &lt;= max.

```cpp
quantizer(raft::resources const& res,
raft::device_vector_view<const double, int64_t> mins,
raft::device_vector_view<const double, int64_t> maxs);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `mins` |  | `raft::device_vector_view<const double, int64_t>` |  |
| `maxs` |  | `raft::device_vector_view<const double, int64_t>` |  |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::quantizer::quantizer`

Copy the lower bounds and use one finite, nonnegative width for all dimensions.

```cpp
quantizer(raft::resources const& res,
raft::device_vector_view<const double, int64_t> mins,
double width);
```

`mins` must be nonempty and each `mins[j] + width` must be finite.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `mins` |  | `raft::device_vector_view<const double, int64_t>` |  |
| `width` |  | `double` |  |

**Returns**

`void`

<a id="preprocessing-quantize-scalar-quantizer-bounds"></a>
### preprocessing::quantize::scalar::quantizer::bounds

Inspect the quantization bounds.

```cpp
[[nodiscard]] auto bounds() const noexcept -> bounds_type const&;
```

**Returns**

`bounds_type const&`

<a id="preprocessing-quantize-scalar-quantizer-shared-scale"></a>
### preprocessing::quantize::scalar::quantizer::shared_scale

Return the int8 scale used in PER_DIM_SHARED_SCALE mode for input type T.

```cpp
template <typename T>
[[nodiscard]] double shared_scale() const;
```

Use the same T as in transform (half, float or double), even for distances computed in double.

**Returns**

`[[nodiscard]] double`

<a id="preprocessing-quantize-scalar-quantizer-with-compute"></a>
### preprocessing::quantize::scalar::quantizer::with_compute

Invoke f with a float or double matching the arithmetic used for input type T.

```cpp
template <typename T, typename F>
auto with_compute(F&& f) const;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `f` |  | `F&&` |  |

**Returns**

`auto`

<a id="preprocessing-quantize-scalar-train"></a>
### preprocessing::quantize::scalar::train

Initializes a scalar quantizer to be used later for quantizing the dataset.

```cpp
quantizer train(raft::resources const& res,
const params params,
raft::device_matrix_view<const double, int64_t> dataset);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `params` | in | [`const params`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-params) | configure scalar quantizer, e.g. quantile |
| `dataset` | in | `raft::device_matrix_view<const double, int64_t>` | a row-major matrix view on device |

**Returns**

[`quantizer`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer)

**Additional overload:** `preprocessing::quantize::scalar::train`

Initializes a scalar quantizer to be used later for quantizing the dataset.

```cpp
quantizer train(raft::resources const& res,
const params params,
raft::host_matrix_view<const double, int64_t> dataset);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `params` | in | [`const params`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-params) | configure scalar quantizer, e.g. quantile |
| `dataset` | in | `raft::host_matrix_view<const double, int64_t>` | a row-major matrix view on host |

**Returns**

[`quantizer`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer)

<a id="preprocessing-quantize-scalar-compute-max-error"></a>
### preprocessing::quantize::scalar::compute_max_error

Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.

```cpp
double compute_max_error(raft::resources const& res,
quantizer const& quantizer,
raft::device_matrix_view<const double, int64_t> dataset);
```

Measures every row, including clipped outliers, and rounds the maximum up with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is nonfinite or exceeds the return type's range. make_sq_dataset can measure it while encoding.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const double, int64_t>` | a row-major matrix view on device |

**Returns**

`double`

upper bound on the maximum row L2 error to the affine reconstruction

**Additional overload:** `preprocessing::quantize::scalar::compute_max_error`

Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.

```cpp
double compute_max_error(raft::resources const& res,
quantizer const& quantizer,
raft::host_matrix_view<const double, int64_t> dataset,
int64_t device_buffer_samples = 1 << 16);
```

Measures every row in GPU batches, including clipped outliers, and rounds the maximum up with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is not finite. make_sq_dataset can measure it while encoding the same dataset.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::host_matrix_view<const double, int64_t>` | a row-major matrix view on host |
| `device_buffer_samples` | in | `int64_t` | maximum rows staged on device per batch; zero stages the entire input in one batch. See params::device_buffer_samples.<br /><br />Default: `1 << 16`. |

**Returns**

`double`

upper bound on the maximum row L2 error to the affine reconstruction

<a id="preprocessing-quantize-scalar-transform"></a>
### preprocessing::quantize::scalar::transform

Applies quantization transform to given dataset

```cpp
void transform(raft::resources const& res,
quantizer const& quantizer,
raft::device_matrix_view<const double, int64_t> dataset,
raft::device_matrix_view<int8_t, int64_t> out);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const double, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<int8_t, int64_t>` | a row-major matrix view on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies quantization transform to given dataset and bounds each row's reconstruction error.

```cpp
void transform(raft::resources const& res,
quantizer const& quantizer,
raft::device_matrix_view<const double, int64_t> dataset,
raft::device_matrix_view<int8_t, int64_t> out,
raft::device_vector_view<double, int64_t> row_errors);
```

row_errors[i] bounds the L2 distance from row i to its affine reconstruction, rounded up as compute_max_error is, and is infinity when that distance is not finite. For rows encoded with the same effective shared scale and offsets, use the scaled code distance and both row error bounds to bound the L2 distance between the original rows.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const double, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<int8_t, int64_t>` | a row-major matrix view on device |
| `row_errors` | out | `raft::device_vector_view<double, int64_t>` | one error bound per row, on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies global quantization to a host dataset

```cpp
void transform(raft::resources const& res,
quantizer const& quantizer,
raft::host_matrix_view<const double, int64_t> dataset,
raft::host_matrix_view<int8_t, int64_t> out);
```

Throws raft::logic_error for per-dimension parameters. Use device transforms or host build for per-dimension quantization.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer with global parameters |
| `dataset` | in | `raft::host_matrix_view<const double, int64_t>` | a row-major matrix view on host |
| `out` | out | `raft::host_matrix_view<int8_t, int64_t>` | a row-major matrix view on host |

**Returns**

`void`

<a id="preprocessing-quantize-scalar-inverse-transform"></a>
### preprocessing::quantize::scalar::inverse_transform

Perform inverse quantization step on previously quantized dataset

```cpp
void inverse_transform(raft::resources const& res,
quantizer const& quantizer,
raft::device_matrix_view<const int8_t, int64_t> dataset,
raft::device_matrix_view<double, int64_t> out);
```

Note that depending on the chosen data types train dataset the conversion is not lossless.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const int8_t, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<double, int64_t>` | a row-major matrix view on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::inverse_transform`

Applies inverse global quantization to a host dataset

```cpp
void inverse_transform(raft::resources const& res,
quantizer const& quantizer,
raft::host_matrix_view<const int8_t, int64_t> dataset,
raft::host_matrix_view<double, int64_t> out);
```

Throws raft::logic_error for per-dimension parameters. Use device inverse_transform for per-dimension quantization.

Note that depending on the chosen data types train dataset the conversion is not lossless.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer with global parameters |
| `dataset` | in | `raft::host_matrix_view<const int8_t, int64_t>` | a row-major matrix view on host |
| `out` | out | `raft::host_matrix_view<double, int64_t>` | a row-major matrix view on host |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::train`

Initializes a scalar quantizer to be used later for quantizing the dataset.

```cpp
quantizer train(raft::resources const& res,
const params params,
raft::device_matrix_view<const float, int64_t> dataset);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `params` | in | [`const params`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-params) | configure scalar quantizer, e.g. quantile |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t>` | a row-major matrix view on device |

**Returns**

[`quantizer`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer)

**Additional overload:** `preprocessing::quantize::scalar::train`

Initializes a scalar quantizer to be used later for quantizing the dataset.

```cpp
quantizer train(raft::resources const& res,
const params params,
raft::host_matrix_view<const float, int64_t> dataset);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `params` | in | [`const params`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-params) | configure scalar quantizer, e.g. quantile |
| `dataset` | in | `raft::host_matrix_view<const float, int64_t>` | a row-major matrix view on host |

**Returns**

[`quantizer`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer)

**Additional overload:** `preprocessing::quantize::scalar::compute_max_error`

Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.

```cpp
float compute_max_error(raft::resources const& res,
quantizer const& quantizer,
raft::device_matrix_view<const float, int64_t> dataset);
```

Measures every row, including clipped outliers, and rounds the maximum up with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is nonfinite or exceeds the return type's range. make_sq_dataset can measure it while encoding.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t>` | a row-major matrix view on device |

**Returns**

`float`

upper bound on the maximum row L2 error to the affine reconstruction

**Additional overload:** `preprocessing::quantize::scalar::compute_max_error`

Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.

```cpp
float compute_max_error(raft::resources const& res,
quantizer const& quantizer,
raft::host_matrix_view<const float, int64_t> dataset,
int64_t device_buffer_samples = 1 << 16);
```

Measures every row in GPU batches, including clipped outliers, and rounds the maximum up with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is nonfinite or outside FP32's range. make_sq_dataset can measure it while encoding the same dataset.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::host_matrix_view<const float, int64_t>` | a row-major matrix view on host |
| `device_buffer_samples` | in | `int64_t` | maximum rows staged on device per batch; zero stages the entire input in one batch. See params::device_buffer_samples.<br /><br />Default: `1 << 16`. |

**Returns**

`float`

upper bound on the maximum row L2 error to the affine reconstruction

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies quantization transform to given dataset

```cpp
void transform(raft::resources const& res,
quantizer const& quantizer,
raft::device_matrix_view<const float, int64_t> dataset,
raft::device_matrix_view<int8_t, int64_t> out);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<int8_t, int64_t>` | a row-major matrix view on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies quantization transform to given dataset and bounds each row's reconstruction error.

```cpp
void transform(raft::resources const& res,
quantizer const& quantizer,
raft::device_matrix_view<const float, int64_t> dataset,
raft::device_matrix_view<int8_t, int64_t> out,
raft::device_vector_view<float, int64_t> row_errors);
```

row_errors[i] bounds the L2 distance from row i to its affine reconstruction, rounded up as compute_max_error is, and is infinity when that distance is nonfinite or outside FP32's range. For rows encoded with the same effective shared scale and offsets, use the scaled code distance and both row error bounds to bound the L2 distance between the original rows.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<int8_t, int64_t>` | a row-major matrix view on device |
| `row_errors` | out | `raft::device_vector_view<float, int64_t>` | one error bound per row, on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies global quantization to a host dataset

```cpp
void transform(raft::resources const& res,
quantizer const& quantizer,
raft::host_matrix_view<const float, int64_t> dataset,
raft::host_matrix_view<int8_t, int64_t> out);
```

Throws raft::logic_error for per-dimension parameters. Use device transforms or host build for per-dimension quantization.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer with global parameters |
| `dataset` | in | `raft::host_matrix_view<const float, int64_t>` | a row-major matrix view on host |
| `out` | out | `raft::host_matrix_view<int8_t, int64_t>` | a row-major matrix view on host |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::inverse_transform`

Perform inverse quantization step on previously quantized dataset

```cpp
void inverse_transform(raft::resources const& res,
quantizer const& quantizer,
raft::device_matrix_view<const int8_t, int64_t> dataset,
raft::device_matrix_view<float, int64_t> out);
```

Note that depending on the chosen data types train dataset the conversion is not lossless.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const int8_t, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<float, int64_t>` | a row-major matrix view on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::inverse_transform`

Applies inverse global quantization to a host dataset

```cpp
void inverse_transform(raft::resources const& res,
quantizer const& quantizer,
raft::host_matrix_view<const int8_t, int64_t> dataset,
raft::host_matrix_view<float, int64_t> out);
```

Throws raft::logic_error for per-dimension parameters. Use device inverse_transform for per-dimension quantization.

Note that depending on the chosen data types train dataset the conversion is not lossless.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer with global parameters |
| `dataset` | in | `raft::host_matrix_view<const int8_t, int64_t>` | a row-major matrix view on host |
| `out` | out | `raft::host_matrix_view<float, int64_t>` | a row-major matrix view on host |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::train`

Initializes a scalar quantizer to be used later for quantizing the dataset.

```cpp
quantizer train(raft::resources const& res,
const params params,
raft::device_matrix_view<const half, int64_t> dataset);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `params` | in | [`const params`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-params) | configure scalar quantizer, e.g. quantile |
| `dataset` | in | `raft::device_matrix_view<const half, int64_t>` | a row-major matrix view on device |

**Returns**

[`quantizer`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer)

**Additional overload:** `preprocessing::quantize::scalar::train`

Initializes a scalar quantizer to be used later for quantizing the dataset.

```cpp
quantizer train(raft::resources const& res,
const params params,
raft::host_matrix_view<const half, int64_t> dataset);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `params` | in | [`const params`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-params) | configure scalar quantizer, e.g. quantile |
| `dataset` | in | `raft::host_matrix_view<const half, int64_t>` | a row-major matrix view on host |

**Returns**

[`quantizer`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer)

**Additional overload:** `preprocessing::quantize::scalar::compute_max_error`

Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.

```cpp
float compute_max_error(raft::resources const& res,
quantizer const& quantizer,
raft::device_matrix_view<const half, int64_t> dataset);
```

Measures every row, including clipped outliers, and rounds the maximum up with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is nonfinite or exceeds the return type's range. make_sq_dataset can measure it while encoding.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const half, int64_t>` | a row-major matrix view on device |

**Returns**

`float`

upper bound on the maximum row L2 error to the affine reconstruction

**Additional overload:** `preprocessing::quantize::scalar::compute_max_error`

Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.

```cpp
float compute_max_error(raft::resources const& res,
quantizer const& quantizer,
raft::host_matrix_view<const half, int64_t> dataset,
int64_t device_buffer_samples = 1 << 16);
```

Measures every row in GPU batches, including clipped outliers, and rounds the maximum up with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is nonfinite or outside FP32's range. make_sq_dataset can measure it while encoding the same dataset.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::host_matrix_view<const half, int64_t>` | a row-major matrix view on host |
| `device_buffer_samples` | in | `int64_t` | maximum rows staged on device per batch; zero stages the entire input in one batch. See params::device_buffer_samples.<br /><br />Default: `1 << 16`. |

**Returns**

`float`

upper bound on the maximum row L2 error to the affine reconstruction

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies quantization transform to given dataset

```cpp
void transform(raft::resources const& res,
quantizer const& quantizer,
raft::device_matrix_view<const half, int64_t> dataset,
raft::device_matrix_view<int8_t, int64_t> out);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const half, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<int8_t, int64_t>` | a row-major matrix view on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies quantization transform to given dataset and bounds each row's reconstruction error.

```cpp
void transform(raft::resources const& res,
quantizer const& quantizer,
raft::device_matrix_view<const half, int64_t> dataset,
raft::device_matrix_view<int8_t, int64_t> out,
raft::device_vector_view<float, int64_t> row_errors);
```

row_errors[i] bounds the L2 distance from row i to its affine reconstruction, rounded up as compute_max_error is, and is infinity when that distance is nonfinite or outside FP32's range. For rows encoded with the same effective shared scale and offsets, use the scaled code distance and both row error bounds to bound the L2 distance between the original rows.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const half, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<int8_t, int64_t>` | a row-major matrix view on device |
| `row_errors` | out | `raft::device_vector_view<float, int64_t>` | one error bound per row, on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies global quantization to a host dataset

```cpp
void transform(raft::resources const& res,
quantizer const& quantizer,
raft::host_matrix_view<const half, int64_t> dataset,
raft::host_matrix_view<int8_t, int64_t> out);
```

Throws raft::logic_error for per-dimension parameters. Use device transforms or host build for per-dimension quantization.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer with global parameters |
| `dataset` | in | `raft::host_matrix_view<const half, int64_t>` | a row-major matrix view on host |
| `out` | out | `raft::host_matrix_view<int8_t, int64_t>` | a row-major matrix view on host |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::inverse_transform`

Perform inverse quantization step on previously quantized dataset

```cpp
void inverse_transform(raft::resources const& res,
quantizer const& quantizer,
raft::device_matrix_view<const int8_t, int64_t> dataset,
raft::device_matrix_view<half, int64_t> out);
```

Note that depending on the chosen data types train dataset the conversion is not lossless.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const int8_t, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<half, int64_t>` | a row-major matrix view on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::inverse_transform`

Applies inverse global quantization to a host dataset

```cpp
void inverse_transform(raft::resources const& res,
quantizer const& quantizer,
raft::host_matrix_view<const int8_t, int64_t> dataset,
raft::host_matrix_view<half, int64_t> out);
```

Throws raft::logic_error for per-dimension parameters. Use device inverse_transform for per-dimension quantization.

Note that depending on the chosen data types train dataset the conversion is not lossless.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer const&`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer) | scalar quantizer with global parameters |
| `dataset` | in | `raft::host_matrix_view<const int8_t, int64_t>` | a row-major matrix view on host |
| `out` | out | `raft::host_matrix_view<half, int64_t>` | a row-major matrix view on host |

**Returns**

`void`
