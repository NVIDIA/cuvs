---
slug: api-reference/cpp-api-preprocessing-quantize-rabitq
---

# Rabitq

_Source header: `cuvs/preprocessing/quantize/rabitq.hpp`_

## RaBitQ quantizer utilities

<a id="preprocessing-quantize-rabitq-quantize"></a>
### preprocessing::quantize::rabitq::quantize

Quantizes input rows into an owning RaBitQ dataset.

```cpp
template <typename CodeT = uint8_t>
auto quantize(raft::resources const& res,
params const& params,
raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
factor_mode mode = factor_mode::distance,
std::optional<raft::device_vector_view<const float, int64_t>> centroid = std::nullopt)
-> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>;
```

For existing C++ callers, replace make_quantizer() followed by transform() with quantize(res, params, input). The returned dataset owns its codes, requested factors and quantizer state. Access them with data_const_view() and const_manifest_view(); use quantize(res, existing_state, input) to reuse state. Replace transform_residuals() with quantize_residuals(res, existing_state, residuals). Residuals must already be rotated, padded and centered; the state's optional centroid stays in original coordinates. Choose factor_mode to retain distance factors, reconstruction factors or both. The existing C entry points remain available.

The returned dataset owns row-major unpacked codes, the requested factors, and the exact rotation and encoder state. An optional centroid is copied into the manifest in its original unpadded coordinate space. Input rows may be on host or device; the output is on device.

`factor_mode::distance` retains the distance triplet `(f_add, f_rescale, f_error)`. `factor_mode::reconstruction` retains only `delta` and `vl` for affine reconstruction. `factor_mode::distance_and_reconstruction` retains both, computed in one pass. Unrequested factor buffers are absent; this choice is preserved for empty input.

The returned dataset owns all output buffers; its views borrow those buffers and are invalidated when the dataset is destroyed. GPU work is stream-ordered on `res`. Device inputs must remain alive until that work completes; host input rows are no longer read after this call returns.

**Template Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `CodeT` | `` | code element type: uint8_t, or uint16_t for nine-bit codes |

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `params` | in | `params const&` | quantizer parameters |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | row-major `n_rows x dim` host or device input |
| `mode` | in | `factor_mode` | which per-vector factors to retain<br />Default: `factor_mode::distance`. |
| `centroid` | in | `std::optional<raft::device_vector_view<const float, int64_t>>` | optional unrotated `dim` device vector, copied into the result<br />Default: `std::nullopt`. |

**Returns**

`cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>`

an owning device RaBitQ dataset with the original logical dimension

**Additional overload:** `preprocessing::quantize::rabitq::quantize`

```cpp
template <typename CodeT = uint8_t>
auto quantize(raft::resources const& res,
params const& params,
raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
factor_mode mode = factor_mode::distance,
std::optional<raft::device_vector_view<const float, int64_t>> centroid = std::nullopt)
-> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | `params const&` |  |
| `dataset` |  | `raft::host_matrix_view<const float, int64_t, raft::row_major>` |  |
| `mode` |  | `factor_mode` | Default: `factor_mode::distance`. |
| `centroid` |  | `std::optional<raft::device_vector_view<const float, int64_t>>` | Default: `std::nullopt`. |

**Returns**

`cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>`

**Additional overload:** `preprocessing::quantize::rabitq::quantize`

Quantizes another set of rows using existing rotation and encoder state.

```cpp
template <typename CodeT = uint8_t>
auto quantize(raft::resources const& res,
quantizer_view<const float> state,
raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
factor_mode mode = factor_mode::distance)
-> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>;
```

No rotation initialization or scaling-factor estimation is repeated. The supplied state, including its optional original-space centroid, is copied into the returned owning dataset. This copies the rotation matrix or flip bits on device; the input state must remain alive until work on res completes. To use a different centroid, copy the manifest view and set its centroid field.

**Template Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `CodeT` | `` | code element type: uint8_t, or uint16_t for nine-bit codes |

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `state` | in | `quantizer_view<const float>` | existing encoder, rotation and optional centroid |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | row-major n_rows x state.encoder.dim host or device input |
| `mode` | in | `factor_mode` | which per-vector factors to retain<br />Default: `factor_mode::distance`. |

**Returns**

`cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>`

an owning device RaBitQ dataset, independent of the supplied state

**Additional overload:** `preprocessing::quantize::rabitq::quantize`

```cpp
template <typename CodeT = uint8_t>
auto quantize(raft::resources const& res,
quantizer_view<const float> state,
raft::host_matrix_view<const float, int64_t, raft::row_major> dataset,
factor_mode mode = factor_mode::distance)
-> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `state` |  | `quantizer_view<const float>` |  |
| `dataset` |  | `raft::host_matrix_view<const float, int64_t, raft::row_major>` |  |
| `mode` |  | `factor_mode` | Default: `factor_mode::distance`. |

**Returns**

`cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>`

<a id="preprocessing-quantize-rabitq-quantize-residuals"></a>
### preprocessing::quantize::rabitq::quantize_residuals

Quantizes already-rotated, padded residual rows into an owning dataset.

```cpp
template <typename CodeT = uint8_t>
auto quantize_residuals(raft::resources const& res,
quantizer_view<const float> state,
raft::device_matrix_view<const float, int64_t, raft::row_major> residuals,
factor_mode mode = factor_mode::distance)
-> cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>;
```

Input rows must have state.encoder.padded_dim columns and already have the rotated centroid subtracted. No data rotation or centroid subtraction is repeated. The optional original-space centroid in state is rotated only to compute distance factors. Rotation and encoder state are copied into the result as for quantize(existing_state, input). Residual storage and source state buffers must remain valid until work on res completes.

**Template Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `CodeT` | `` | unsigned code element type: uint8_t or uint16_t |

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `state` | in | `quantizer_view<const float>` | existing encoder, rotation and optional original-space centroid |
| `residuals` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | row-major n_rows x padded_dim device input |
| `mode` | in | `factor_mode` | which per-vector factors to retain<br />Default: `factor_mode::distance`. |

**Returns**

`cuvs::device_rabitq_dataset<float, int64_t, float, CodeT>`

an owning device dataset with the original logical dimension

<a id="preprocessing-quantize-rabitq-rotate"></a>
### preprocessing::quantize::rabitq::rotate

Zero-pads rows if needed and applies the random rotation.

```cpp
void rotate(raft::resources const& res,
rotator_view<const float> rotator,
raft::device_matrix_view<const float, int64_t, raft::row_major> in,
raft::device_matrix_view<float, int64_t, raft::row_major> out);
```

Input must be `n_rows x dim`, with `1 <= dim <= rotator::padded_dim`; missing columns are zero-filled before rotation. Output must be `n_rows x rotator::padded_dim`. In-place operation (`in.data_handle() == out.data_handle()`) requires already-padded input and is supported by `rotator_kind::fht_kac` only.

Zero-padding is implicit in the matrix multiplication or fused into the FHT input loads; no separate padding kernel or temporary buffer is needed.

Use this to rotate queries or externally computed centroids so that they live in the same rotated space as the codes.

Usage example:

Power-of-two FHT warp execution requires 16-byte aligned output and, for full-width input, 16-byte aligned input. Unsupported alignment throws.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `rotator` | in | `rotator_view<const float>` | a RaBitQ rotator |
| `in` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | a row-major `n_rows x dim` matrix view on device, `1 <= dim <= padded_dim` |
| `out` | out | `raft::device_matrix_view<float, int64_t, raft::row_major>` | a row-major `n_rows x padded_dim` matrix view on device |

**Returns**

`void`
