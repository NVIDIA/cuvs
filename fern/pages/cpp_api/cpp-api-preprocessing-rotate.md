---
slug: api-reference/cpp-api-preprocessing-rotate
---

# Rotate

_Source header: `cuvs/preprocessing/rotate.hpp`_

## Random rotation utilities

<a id="preprocessing-rotation-rotator-kind"></a>
### preprocessing::rotation::rotator_kind

Random-rotation implementation.

Both kinds produce an orthogonal transform of the padded working dimension; they differ only in cost and in the amount of state they carry.

```cpp
enum class rotator_kind : uint8_t {
  matmul,
  fht_kac
};
```

**Values**

| Name | Value |
| --- | --- |
| `matmul` | `` |
| `fht_kac` | `` |

<a id="preprocessing-rotation-rotator-view"></a>
### preprocessing::rotation::rotator_view

Non-owning view of a rotator, with the constness semantics of an mdspan: `rotator_view<T>` can modify the rotation state, `rotator_view<const T>` cannot.

```cpp
template <typename T = float>
struct rotator_view {
  rotator_kind kind;
  int64_t padded_dim;
  raft::device_matrix_view<T, int64_t, raft::row_major> rotation_matrix;
  raft::device_vector_view<flip_type, int64_t> flip_bits;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `kind` | [`rotator_kind`](/api-reference/cpp-api-preprocessing-rotate#preprocessing-rotation-rotator-kind) | Which implementation the state below belongs to. |
| `padded_dim` | `int64_t` | Working dimension: `dim` rounded up to a multiple of 32. |
| `rotation_matrix` | `raft::device_matrix_view<T, int64_t, raft::row_major>` | See rotator::rotation_matrix. |
| `flip_bits` | `raft::device_vector_view<flip_type, int64_t>` | See rotator::flip_bits. |

<a id="preprocessing-rotation-rotator-view-requires"></a>
### preprocessing::rotation::rotator_view::requires

A mutable view decays to the read-only one, the way an mdspan does.

```cpp
template <typename U>
requires(!std::is_const_v<T> && std::is_same_v<U, const T>)
operator rotator_view<U>() const noexcept  // NOLINT(google-explicit-constructor);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `arg1` |  | `!std::is_const_v<T> && std::is_same_v<U, const T>` |  |

**Returns**

`void`

<a id="preprocessing-rotation-rotator"></a>
### preprocessing::rotation::rotator

Reusable random rotation.

The state is drawn from the supplied seed and defines the coordinate transform. Keep it to apply the same transform to other inputs, or share its views with multiple algorithms. Views borrow the state and must not outlive it. There is no serialization API; callers can retain the matrix or flip-bit buffers in their own storage format.

Creating another rotator with the same seed and kind reproduces the state only with the same padded width, GPU model and library version.

```cpp
template <typename T = float>
struct rotator {
  rotator_kind kind;
  int64_t padded_dim;
  raft::device_matrix<T, int64_t, raft::row_major> rotation_matrix;
  raft::device_vector<uint8_t, int64_t> flip_bits;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `kind` | [`rotator_kind`](/api-reference/cpp-api-preprocessing-rotate#preprocessing-rotation-rotator-kind) | Which implementation the state below belongs to. |
| `padded_dim` | `int64_t` | Working dimension: `dim` rounded up to a multiple of 32.<br /><br />This is the rotator's full identity alongside `kind` and the state below — both transforms operate purely on the padded width (`fht_kac` derives its segment size as `2^floor_log2(padded_dim)`), so the original unpadded `dim` is not part of the rotator. |
| `rotation_matrix` | `raft::device_matrix<T, int64_t, raft::row_major>` | `padded_dim x padded_dim` row-major random orthogonal matrix `R`; rotate() maps each row `x` to `R pad(x)`. Empty unless `kind == rotator_kind::matmul`. |
| `flip_bits` | `raft::device_vector<uint8_t, int64_t>` | Packed sign bits of the four Kac's-walk passes (`4 * padded_dim / 8` bytes). Empty unless `kind == rotator_kind::fht_kac`. |

<a id="preprocessing-rotation-rotator-rotator"></a>
### preprocessing::rotation::rotator::rotator

Construct an empty (uninitialized) rotator.

```cpp
explicit rotator(raft::resources const& res);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |

**Returns**

`explicit`

<a id="preprocessing-rotation-rotator-view"></a>
### preprocessing::rotation::rotator::view

A non-owning view of the rotator.

```cpp
[[nodiscard]] auto view() noexcept -> view_type;
```

**Returns**

`view_type`

**Additional overload:** `preprocessing::rotation::rotator::view`

A read-only non-owning view of the rotator.

```cpp
[[nodiscard]] auto view() const noexcept -> const_view_type;
```

**Returns**

`const_view_type`

<a id="preprocessing-rotation-make-rotator"></a>
### preprocessing::rotation::make_rotator

Creates a random rotation independent of the input data.

```cpp
auto make_rotator(raft::resources const& res,
int64_t dim,
rotator_kind kind = rotator_kind::fht_kac,
uint64_t seed     = 12345ULL) -> rotator<float>;
```

The working dimension is `dim` rounded up to a multiple of 32 and must be below 65536. Keep the returned state to apply the same transform again; regenerating it from a seed can depend on the GPU and library version.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `dim` | in | `int64_t` | logical input dimension, positive |
| `kind` | in | [`rotator_kind`](/api-reference/cpp-api-preprocessing-rotate#preprocessing-rotation-rotator-kind) | rotation implementation<br />Default: `rotator_kind::fht_kac`. |
| `seed` | in | `uint64_t` | seed used to generate the rotation state<br />Default: `12345ULL`. |

**Returns**

[`rotator<float>`](/api-reference/cpp-api-preprocessing-rotate#preprocessing-rotation-rotator)

<a id="preprocessing-rotation-rotate"></a>
### preprocessing::rotation::rotate

Zero-pads rows if needed and applies the random rotation.

```cpp
void rotate(raft::resources const& res,
rotator_view<const float> rotator,
raft::device_matrix_view<const float, int64_t, raft::row_major> in,
raft::device_matrix_view<float, int64_t, raft::row_major> out);
```

Input must be `n_rows x dim`, with `1 <= dim <= rotator::padded_dim`; missing columns are zero-filled before rotation. Output must be `n_rows x rotator::padded_dim`. In-place operation (`in.data_handle() == out.data_handle()`) requires already-padded input and is supported by `rotator_kind::fht_kac` only.

Zero-padding is implicit in the matrix multiplication or fused into the FHT input loads; no separate padding kernel or temporary buffer is needed.

Reuse the same rotator to apply an identical transform to other rows, such as queries or centroids.

Usage example:

Power-of-two FHT warp execution requires 16-byte aligned output and, for full-width input, 16-byte aligned input. Unsupported alignment throws.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resource |
| `rotator` | in | [`rotator_view<const float>`](/api-reference/cpp-api-preprocessing-rotate#preprocessing-rotation-rotator-view) | a rotation state |
| `in` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | a row-major `n_rows x dim` matrix view on device, `1 <= dim <= padded_dim` |
| `out` | out | `raft::device_matrix_view<float, int64_t, raft::row_major>` | a row-major `n_rows x padded_dim` matrix view on device |

**Returns**

`void`
