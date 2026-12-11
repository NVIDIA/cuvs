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
| `PER_DIM_SHARED_SCALE` | `` | a lower bound for each dimension and one width shared by all, so each dimension has its own offset but all share one scale. The L2 distance between two decoded rows is then the shared scale times the L2 distance between their codes, up to rounding of the decoded values. Distances between the original rows differ from that by at most the two rows' reconstruction errors (see compute_max_error and the transform that returns row errors), so integer distances of codes bound them only together with those errors. Dimensions with very different ranges waste code resolution under one scale; rotate such data first, for example with a random orthogonal rotation such as the RaBitQ rotator. |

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
| `quantile` | `float` | Specifies how many outliers at top & bottom will be ignored. Needs to be within range of (0, 1]. |
| `range` | [`quantization_mode`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantization-mode) | Per-dimension training uses every row of a nonempty, finite dataset. It applies the quantile independently to each dimension to select lower and upper bounds. Transforms map each dimension's bounds to the quantized range exactly as global bounds are mapped. PER_DIM_SHARED_SCALE then widens every dimension's bounds, around their midpoint, to the width of the widest dimension. |
| `device_buffer_samples` | `int64_t` | Maximum rows staged on device per batch for per-dimension host training and host dataset build. Global training stages its own sample of rows instead.<br />Default: 65536. Zero processes the entire host input in one batch. Ignored for device input. Multiple batches use two input buffers when res has an auxiliary stream pool, and one otherwise. Each input buffer uses at most device_buffer_samples * dim * sizeof(T) bytes, in addition to reduction and encoding workspace. Substitute n_rows when it is zero.<br /><br />Per-dimension host training with quantile &lt; 1 selects exact quantiles using one column of host scratch (n_rows * sizeof(T) bytes). |

<a id="preprocessing-quantize-scalar-quantizer-view"></a>
### preprocessing::quantize::scalar::quantizer_view

Non-owning scalar quantizer bounds, with the constness semantics of an mdspan:

quantizer_view&lt;double&gt; can modify per-dimension bounds; quantizer_view&lt;const double&gt; cannot. Bounds are stored in double precision independently of the data type they quantize. Global bounds are copied. The owner must outlive stream work using the vectors.

```cpp
template <typename T>
struct quantizer_view {
  std::variant<global_type, per_dim_type, per_dim_shared_scale_type> value;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `value` | [`std::variant<global_type, per_dim_type, per_dim_shared_scale_type>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view-global-type) | Global bounds or borrowed per-dimension bounds. |

<a id="preprocessing-quantize-scalar-quantizer-view-global-type"></a>
### preprocessing::quantize::scalar::quantizer_view::global_type

Global bounds. Transforms derive an affine mapping with

scale = (max - min) / (q_max - q_min) for the code range [q_min, q_max], computed in double precision, and apply it in the data's precision: double for double data, float for half and float data. Encode (x - min) / scale + q_min, rounding to nearest with ties away from zero and clamping to the full quantized range. Decode min + scale * (code - q_min), saturating to finite output limits. Equal bounds represent a constant range; every code decodes to that value, saturated to the output type's finite limits.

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

<a id="preprocessing-quantize-scalar-quantizer-view-per-dim-type"></a>
### preprocessing::quantize::scalar::quantizer_view::per_dim_type

Per-dimension bounds. Transforms map each dimension as global_type does, with that

dimension's bounds.

```cpp
struct per_dim_type {
  vector_view_type mins;
  vector_view_type maxs;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `mins` | `vector_view_type` | One finite lower bound per dimension, with mins[j] &lt;= maxs[j]. |
| `maxs` | `vector_view_type` | One finite upper bound per dimension; must have the same extent as mins. |

<a id="preprocessing-quantize-scalar-quantizer-view-per-dim-shared-scale-type"></a>
### preprocessing::quantize::scalar::quantizer_view::per_dim_shared_scale_type

Per-dimension lower bounds with one shared width: dimension j's bounds are

[mins[j], mins[j] + width]. Transforms map each dimension as global_type does, with that dimension's bounds, and derive every dimension's scale from the one width, so all dimensions share one scale: width / 255 for int8 codes. The width is copied, like global bounds.

```cpp
struct per_dim_shared_scale_type {
  vector_view_type mins;
  double width;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `mins` | `vector_view_type` | One finite lower bound per dimension, with mins[j] + width finite. |
| `width` | `double` | Finite, nonnegative width shared by all dimensions. |

<a id="preprocessing-quantize-scalar-quantizer-view-quantizer-view-u"></a>
### preprocessing::quantize::scalar::quantizer_view::quantizer_view&lt;U&gt;

A mutable view converts to the read-only quantizer_view&lt;const T&gt;, as an mdspan does.

```cpp
template <typename U>
operator quantizer_view<U>() const noexcept  // NOLINT(google-explicit-constructor)
requires(!std::is_const_v<T> && std::is_same_v<U, const T>);
```

The result borrows the same vectors.

**Returns**

`operator`

<a id="preprocessing-quantize-scalar-quantizer"></a>
### preprocessing::quantize::scalar::quantizer

Owns global bounds or device bounds for each dimension, in double precision.

One quantizer applies to half, float and double data. Move-only; copy view() to borrow the parameters.

```cpp
struct quantizer {
  std::variant<global_type, per_dim_type, per_dim_shared_scale_type> value;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `value` | [`std::variant<global_type, per_dim_type, per_dim_shared_scale_type>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view-global-type) | Global bounds or owning per-dimension bounds. |

<a id="preprocessing-quantize-scalar-quantizer-per-dim-type"></a>
### preprocessing::quantize::scalar::quantizer::per_dim_type

Owning per-dimension bounds.

```cpp
struct per_dim_type {
  raft::device_vector<double, int64_t> mins;
  raft::device_vector<double, int64_t> maxs;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `mins` | `raft::device_vector<double, int64_t>` |  |
| `maxs` | `raft::device_vector<double, int64_t>` |  |

<a id="preprocessing-quantize-scalar-quantizer-per-dim-shared-scale-type"></a>
### preprocessing::quantize::scalar::quantizer::per_dim_shared_scale_type

Owning per-dimension lower bounds with one shared width; see

view_type::per_dim_shared_scale_type.

```cpp
struct per_dim_shared_scale_type {
  raft::device_vector<double, int64_t> mins;
  double width;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `mins` | `raft::device_vector<double, int64_t>` |  |
| `width` | `double` |  |

<a id="preprocessing-quantize-scalar-quantizer-quantizer"></a>
### preprocessing::quantize::scalar::quantizer::quantizer

Construct default global bounds.

```cpp
quantizer();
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

Copy nonempty device lower bounds sharing a finite, nonnegative width, with every

```cpp
quantizer(raft::resources const& res,
raft::device_vector_view<const double, int64_t> mins,
double width);
```

mins[j] + width finite.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `mins` |  | `raft::device_vector_view<const double, int64_t>` |  |
| `width` |  | `double` |  |

**Returns**

`void`

<a id="preprocessing-quantize-scalar-quantizer-view"></a>
### preprocessing::quantize::scalar::quantizer::view

Borrow mutable per-dimension bounds; the owner must outlive stream work using them.

```cpp
[[nodiscard]] auto view() noexcept -> view_type;
```

**Returns**

`view_type`

**Additional overload:** `preprocessing::quantize::scalar::quantizer::view`

Borrow read-only bounds; the owner must outlive stream work using per-dimension bounds.

```cpp
[[nodiscard]] auto view() const noexcept -> const_view_type;
```

**Returns**

`const_view_type`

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
quantizer_view<const double> quantizer,
raft::device_matrix_view<const double, int64_t> dataset);
```

Measures every row, including clipped outliers, and rounds the maximum up with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is nonfinite or exceeds the return type's range. make_sq_dataset can measure it while encoding.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const double, int64_t>` | a row-major matrix view on device |

**Returns**

`double`

upper bound on the L2 error between a row and its int8 encode/decode result

**Additional overload:** `preprocessing::quantize::scalar::compute_max_error`

Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.

```cpp
double compute_max_error(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::host_matrix_view<const double, int64_t> dataset,
int64_t device_buffer_samples = 1 << 16);
```

Measures every row in GPU batches, including clipped outliers, and rounds the maximum up with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is not finite. make_sq_dataset can measure it while encoding the same dataset.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::host_matrix_view<const double, int64_t>` | a row-major matrix view on host |
| `device_buffer_samples` | in | `int64_t` | maximum rows staged on device per batch; zero stages the entire input in one batch. See params::device_buffer_samples.<br /><br />Default: `1 << 16`. |

**Returns**

`double`

upper bound on the L2 error between a row and its int8 encode/decode result

<a id="preprocessing-quantize-scalar-transform"></a>
### preprocessing::quantize::scalar::transform

Applies quantization transform to given dataset

```cpp
void transform(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::device_matrix_view<const double, int64_t> dataset,
raft::device_matrix_view<int8_t, int64_t> out);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const double, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<int8_t, int64_t>` | a row-major matrix view on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies quantization transform to given dataset and bounds each row's reconstruction error.

```cpp
void transform(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::device_matrix_view<const double, int64_t> dataset,
raft::device_matrix_view<int8_t, int64_t> out,
raft::device_vector_view<double, int64_t> row_errors);
```

row_errors[i] bounds the L2 distance between row i and the decoding of its codes, rounded up as compute_max_error is, and is infinity when that distance is not finite. Use it to bound distances between codes of rows encoded separately, such as queries and a corpus.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const double, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<int8_t, int64_t>` | a row-major matrix view on device |
| `row_errors` | out | `raft::device_vector_view<double, int64_t>` | one error bound per row, on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies global quantization to a host dataset

```cpp
void transform(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::host_matrix_view<const double, int64_t> dataset,
raft::host_matrix_view<int8_t, int64_t> out);
```

Throws raft::logic_error for per-dimension parameters. Use device transforms or host build for per-dimension quantization.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer with global parameters |
| `dataset` | in | `raft::host_matrix_view<const double, int64_t>` | a row-major matrix view on host |
| `out` | out | `raft::host_matrix_view<int8_t, int64_t>` | a row-major matrix view on host |

**Returns**

`void`

<a id="preprocessing-quantize-scalar-inverse-transform"></a>
### preprocessing::quantize::scalar::inverse_transform

Perform inverse quantization step on previously quantized dataset

```cpp
void inverse_transform(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::device_matrix_view<const int8_t, int64_t> dataset,
raft::device_matrix_view<double, int64_t> out);
```

Note that depending on the chosen data types train dataset the conversion is not lossless.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const int8_t, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<double, int64_t>` | a row-major matrix view on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::inverse_transform`

Applies inverse global quantization to a host dataset

```cpp
void inverse_transform(raft::resources const& res,
quantizer_view<const double> quantizer,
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
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer with global parameters |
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
quantizer_view<const double> quantizer,
raft::device_matrix_view<const float, int64_t> dataset);
```

Measures every row, including clipped outliers, and rounds the maximum up with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is nonfinite or exceeds the return type's range. make_sq_dataset can measure it while encoding.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t>` | a row-major matrix view on device |

**Returns**

`float`

upper bound on the L2 error between a row and its int8 encode/decode result

**Additional overload:** `preprocessing::quantize::scalar::compute_max_error`

Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.

```cpp
float compute_max_error(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::host_matrix_view<const float, int64_t> dataset,
int64_t device_buffer_samples = 1 << 16);
```

Measures every row in GPU batches, including clipped outliers, and rounds the maximum up with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is nonfinite or outside FP32's range. make_sq_dataset can measure it while encoding the same dataset.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::host_matrix_view<const float, int64_t>` | a row-major matrix view on host |
| `device_buffer_samples` | in | `int64_t` | maximum rows staged on device per batch; zero stages the entire input in one batch. See params::device_buffer_samples.<br /><br />Default: `1 << 16`. |

**Returns**

`float`

upper bound on the L2 error between a row and its int8 encode/decode result

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies quantization transform to given dataset

```cpp
void transform(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::device_matrix_view<const float, int64_t> dataset,
raft::device_matrix_view<int8_t, int64_t> out);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<int8_t, int64_t>` | a row-major matrix view on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies quantization transform to given dataset and bounds each row's reconstruction error.

```cpp
void transform(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::device_matrix_view<const float, int64_t> dataset,
raft::device_matrix_view<int8_t, int64_t> out,
raft::device_vector_view<float, int64_t> row_errors);
```

row_errors[i] bounds the L2 distance between row i and the decoding of its codes, rounded up as compute_max_error is, and is infinity when that distance is nonfinite or outside FP32's range. Use it to bound distances between codes of rows encoded separately, such as queries and a corpus.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<int8_t, int64_t>` | a row-major matrix view on device |
| `row_errors` | out | `raft::device_vector_view<float, int64_t>` | one error bound per row, on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies global quantization to a host dataset

```cpp
void transform(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::host_matrix_view<const float, int64_t> dataset,
raft::host_matrix_view<int8_t, int64_t> out);
```

Throws raft::logic_error for per-dimension parameters. Use device transforms or host build for per-dimension quantization.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer with global parameters |
| `dataset` | in | `raft::host_matrix_view<const float, int64_t>` | a row-major matrix view on host |
| `out` | out | `raft::host_matrix_view<int8_t, int64_t>` | a row-major matrix view on host |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::inverse_transform`

Perform inverse quantization step on previously quantized dataset

```cpp
void inverse_transform(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::device_matrix_view<const int8_t, int64_t> dataset,
raft::device_matrix_view<float, int64_t> out);
```

Note that depending on the chosen data types train dataset the conversion is not lossless.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const int8_t, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<float, int64_t>` | a row-major matrix view on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::inverse_transform`

Applies inverse global quantization to a host dataset

```cpp
void inverse_transform(raft::resources const& res,
quantizer_view<const double> quantizer,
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
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer with global parameters |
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
quantizer_view<const double> quantizer,
raft::device_matrix_view<const half, int64_t> dataset);
```

Measures every row, including clipped outliers, and rounds the maximum up with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is nonfinite or exceeds the return type's range. make_sq_dataset can measure it while encoding.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const half, int64_t>` | a row-major matrix view on device |

**Returns**

`float`

upper bound on the L2 error between a row and its int8 encode/decode result

**Additional overload:** `preprocessing::quantize::scalar::compute_max_error`

Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.

```cpp
float compute_max_error(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::host_matrix_view<const half, int64_t> dataset,
int64_t device_buffer_samples = 1 << 16);
```

Measures every row in GPU batches, including clipped outliers, and rounds the maximum up with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is nonfinite or outside FP32's range. make_sq_dataset can measure it while encoding the same dataset.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::host_matrix_view<const half, int64_t>` | a row-major matrix view on host |
| `device_buffer_samples` | in | `int64_t` | maximum rows staged on device per batch; zero stages the entire input in one batch. See params::device_buffer_samples.<br /><br />Default: `1 << 16`. |

**Returns**

`float`

upper bound on the L2 error between a row and its int8 encode/decode result

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies quantization transform to given dataset

```cpp
void transform(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::device_matrix_view<const half, int64_t> dataset,
raft::device_matrix_view<int8_t, int64_t> out);
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const half, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<int8_t, int64_t>` | a row-major matrix view on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies quantization transform to given dataset and bounds each row's reconstruction error.

```cpp
void transform(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::device_matrix_view<const half, int64_t> dataset,
raft::device_matrix_view<int8_t, int64_t> out,
raft::device_vector_view<float, int64_t> row_errors);
```

row_errors[i] bounds the L2 distance between row i and the decoding of its codes, rounded up as compute_max_error is, and is infinity when that distance is nonfinite or outside FP32's range. Use it to bound distances between codes of rows encoded separately, such as queries and a corpus.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const half, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<int8_t, int64_t>` | a row-major matrix view on device |
| `row_errors` | out | `raft::device_vector_view<float, int64_t>` | one error bound per row, on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::transform`

Applies global quantization to a host dataset

```cpp
void transform(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::host_matrix_view<const half, int64_t> dataset,
raft::host_matrix_view<int8_t, int64_t> out);
```

Throws raft::logic_error for per-dimension parameters. Use device transforms or host build for per-dimension quantization.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer with global parameters |
| `dataset` | in | `raft::host_matrix_view<const half, int64_t>` | a row-major matrix view on host |
| `out` | out | `raft::host_matrix_view<int8_t, int64_t>` | a row-major matrix view on host |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::inverse_transform`

Perform inverse quantization step on previously quantized dataset

```cpp
void inverse_transform(raft::resources const& res,
quantizer_view<const double> quantizer,
raft::device_matrix_view<const int8_t, int64_t> dataset,
raft::device_matrix_view<half, int64_t> out);
```

Note that depending on the chosen data types train dataset the conversion is not lossless.

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer |
| `dataset` | in | `raft::device_matrix_view<const int8_t, int64_t>` | a row-major matrix view on device |
| `out` | out | `raft::device_matrix_view<half, int64_t>` | a row-major matrix view on device |

**Returns**

`void`

**Additional overload:** `preprocessing::quantize::scalar::inverse_transform`

Applies inverse global quantization to a host dataset

```cpp
void inverse_transform(raft::resources const& res,
quantizer_view<const double> quantizer,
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
| `quantizer` | in | [`quantizer_view<const double>`](/api-reference/cpp-api-preprocessing-quantize-scalar#preprocessing-quantize-scalar-quantizer-view) | read-only view of a scalar quantizer with global parameters |
| `dataset` | in | `raft::host_matrix_view<const int8_t, int64_t>` | a row-major matrix view on host |
| `out` | out | `raft::host_matrix_view<half, int64_t>` | a row-major matrix view on host |

**Returns**

`void`
