---
slug: api-reference/cpp-api-core-dataset-rabitq
---

# Rabitq

_Source header: `cuvs/core/dataset/rabitq.hpp`_

## RaBitQ representation types

<a id="preprocessing-quantize-rabitq-delta-kind"></a>
### preprocessing::quantize::rabitq::delta_kind

Rule used to derive the per-vector reconstruction scale `delta`.

Used when quantize() requests reconstruction factors. Distance factors do not depend on this setting.

In the formulas below, `code` means the signed levels `c - (2^ex_bits - 0.5)` of the stored code values `c`, not `c` itself.

```cpp
enum class delta_kind : uint8_t {
  reconstruction = 0,
  unbiased = 1,
  plain = 2
};
```

**Values**

| Name | Value | Description |
| --- | --- | --- |
| `reconstruction` | `0` | `delta = (\|residual\| / \|code\|) * cos(residual, code)`; minimizes reconstruction error. |
| `unbiased` | `1` | `delta = (\|residual\| / \|code\|) / cos(residual, code)`; unbiased inner-product estimate. |
| `plain` | `2` | `delta = \|residual\| / \|code\|`; preserves the residual norm, no angular correction. |

<a id="preprocessing-quantize-rabitq-factor-mode"></a>
### preprocessing::quantize::rabitq::factor_mode

Factors retained by the allocating quantize() API.

```cpp
enum class factor_mode : uint8_t {
  distance,
  reconstruction,
  distance_and_reconstruction
};
```

**Values**

| Name | Value |
| --- | --- |
| `distance` | `` |
| `reconstruction` | `` |
| `distance_and_reconstruction` | `` |

<a id="preprocessing-quantize-rabitq-params"></a>
### preprocessing::quantize::rabitq::params

RaBitQ quantizer parameters.

These parameters fully describe the quantizer: RaBitQ is data-oblivious, so none of them are learned from a dataset (see quantize).

```cpp
struct params {
  uint32_t ex_bits;
  rotator_kind rotator;
  uint64_t seed;
  delta_kind delta_mode;
  bool use_fast;
  uint32_t coarse_samples;
  uint32_t fine_samples;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `ex_bits` | `uint32_t` | Number of *extended* bits per dimension. The total code width is `ex_bits + 1` bits (one sign bit plus `ex_bits` magnitude bits), so `ex_bits = 0` is plain 1-bit RaBitQ and `ex_bits = 3` is the common 4-bit configuration. `ex_bits = 8` needs `uint16_t` codes; `uint8_t` codes are rejected.<br /><br />Possible value range: [0, 8]. |
| `rotator` | `rotator_kind` | Random-rotation implementation. |
| `seed` | `uint64_t` | Seed for the RNGs that draw the rotation state and the random probe vectors used to estimate the constant scaling factor. |
| `delta_mode` | [`delta_kind`](/api-reference/cpp-api-core-dataset-rabitq#preprocessing-quantize-rabitq-delta-kind) | Rule used to derive the per-vector `delta` / `vl` pair. |
| `use_fast` | `bool` | When true, every vector is quantized with a single pre-estimated scaling factor (`encoder::const_scaling_factor`) instead of running the per-vector rescale search. This is substantially faster and is the recommended setting; disable it to trade build throughput for slightly tighter codes. |
| `coarse_samples` | `uint32_t` | Number of samples in the coarse stage of the per-vector rescale search. |
| `fine_samples` | `uint32_t` | Number of samples in the refinement stage of the per-vector rescale search. |

<a id="preprocessing-quantize-rabitq-encoder"></a>
### preprocessing::quantize::rabitq::encoder

Stores the (data-independent) configuration used to quantize rotated residuals.

RaBitQ needs no training data, so this is plain metadata plus the single scalar estimated at init time. Like the rotator, it is owned by the caller and has no serialization API - it is cheap to rebuild from `params` and `dim`.

```cpp
struct encoder {
  params params_quantizer;
  float const_scaling_factor;
  int64_t dim;
  int64_t padded_dim;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `params_quantizer` | [`params`](/api-reference/cpp-api-core-dataset-rabitq#preprocessing-quantize-rabitq-params) | Parameters used to build this encoder. |
| `const_scaling_factor` | `float` | Scaling factor shared by all vectors on the `params::use_fast` path, estimated from random Gaussian probe vectors at init time. Left at 1.0 (and unused) when `params::use_fast` is false. |
| `dim` | `int64_t` | Dimensionality of the un-rotated input vectors. |
| `padded_dim` | `int64_t` | Working dimension: `dim` rounded up to a multiple of 32. |

<a id="preprocessing-quantize-rabitq-quantizer-view"></a>
### preprocessing::quantize::rabitq::quantizer_view

Non-owning view of a quantizer, with the constness semantics of an mdspan.

The encoder holds no buffers, so it is its own view.

```cpp
template <typename T = float>
struct quantizer_view {
  rotator_view<T> rotator;
  rabitq::encoder encoder;
  std::optional<raft::device_vector_view<T, int64_t>> centroid;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `rotator` | `rotator_view<T>` | Rotation applied before encoding. |
| `encoder` | [`rabitq::encoder`](/api-reference/cpp-api-core-dataset-rabitq#preprocessing-quantize-rabitq-encoder) | Encoder applied to the rotated residuals. |
| `centroid` | `std::optional<raft::device_vector_view<T, int64_t>>` | Optional centroid in the original, unpadded input space. |

<a id="preprocessing-quantize-rabitq-quantizer-view-requires"></a>
### preprocessing::quantize::rabitq::quantizer_view::requires

A mutable view decays to the read-only one, the way an mdspan does.

```cpp
template <typename U>
requires(!std::is_const_v<T> && std::is_same_v<U, const T>)
operator quantizer_view<U>() const noexcept  // NOLINT(google-explicit-constructor);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `arg1` |  | `!std::is_const_v<T> && std::is_same_v<U, const T>` |  |

**Returns**

`void`

<a id="preprocessing-quantize-rabitq-quantizer"></a>
### preprocessing::quantize::rabitq::quantizer

A RaBitQ quantizer: the rotator and the encoder applied after it.

Created by quantize() and owned by the returned dataset. It holds the exact rotation and encoder state and, when centering is requested, the original unpadded centroid. Access it through the dataset's manifest view; rotate() accepts that view's rotator to transform queries into the same space.

```cpp
template <typename T = float>
struct quantizer {
  rabitq::rotator<T> rotator;
  rabitq::encoder encoder;
  std::optional<raft::device_vector<T, int64_t>> centroid;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `rotator` | `rabitq::rotator<T>` | Rotation applied before encoding. |
| `encoder` | [`rabitq::encoder`](/api-reference/cpp-api-core-dataset-rabitq#preprocessing-quantize-rabitq-encoder) | Encoder applied to the rotated residuals. |
| `centroid` | `std::optional<raft::device_vector<T, int64_t>>` | Optional owned centroid in the original, unpadded input space. Empty when quantize() is called without a centroid. |

<a id="preprocessing-quantize-rabitq-quantizer-quantizer"></a>
### preprocessing::quantize::rabitq::quantizer::quantizer

Construct an empty (uninitialized) quantizer.

```cpp
explicit quantizer(raft::resources const& res);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |

**Returns**

`explicit`

<a id="preprocessing-quantize-rabitq-quantizer-view"></a>
### preprocessing::quantize::rabitq::quantizer::view

A non-owning view of the quantizer.

```cpp
[[nodiscard]] auto view() noexcept -> view_type;
```

**Returns**

`view_type`

**Additional overload:** `preprocessing::quantize::rabitq::quantizer::view`

A read-only non-owning view of the quantizer.

```cpp
[[nodiscard]] auto view() const noexcept -> const_view_type;
```

**Returns**

`const_view_type`

## Types

<a id="rabitq-spec"></a>
### rabitq_spec

RaBitQ-quantized dataset specification.

The data holds everything that scales with the number of rows:

- `codes` [n_rows, padded_dim]: one `CodeT` per padded dimension, each holding an unsigned `ex_bits + 1` bit value;
- optional `factors` [n_rows, 3]: the per-row `(f_add, f_rescale, f_error)` triplet.
- optional `delta` and `vl` [n_rows]: affine reconstruction factors requested in either mode that requests reconstruction factors. quantize() constructs this dataset and can additionally retain `delta` and `vl`.

The manifest is the RaBitQ quantizer (rotator and encoder) that produced them. It also knows the logical dimension `dim`, which the codes cannot tell: their width is padded to a multiple of 32. When centering is requested, the manifest owns the unrotated centroid as well.

```cpp
template <typename MathT, typename CodeT, typename CodePolicy, typename FactorPolicy>
struct rabitq_spec;
```
