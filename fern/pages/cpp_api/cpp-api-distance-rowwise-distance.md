---
slug: api-reference/cpp-api-distance-rowwise-distance
---

# Rowwise Distance

_Source header: `cuvs/distance/rowwise_distance.hpp`_

## Types

<a id="distance-rowwisemetric"></a>
### distance::RowwiseMetric

Metric to evaluate for each pair of rows.

```cpp
enum class RowwiseMetric : int {
  InnerProduct = 0,
  SquaredL2 = 1,
  CosineSimilarity = 2
};
```

**Values**

| Name | Value |
| --- | --- |
| `InnerProduct` | `0` |
| `SquaredL2` | `1` |
| `CosineSimilarity` | `2` |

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
| `rows` | [`std::optional<BitmaskView>`](/api-reference/cpp-api-distance-rowwise-distance#distance-bitmaskview) | One bit per row. |
| `elements` | [`std::optional<BitmaskView>`](/api-reference/cpp-api-distance-rowwise-distance#distance-bitmaskview) | One bit per element, in row-major order. |

## Row-wise Distances

<a id="distance-rowwise-distance"></a>
### distance::rowwise_distance

Compute one score per pair of corresponding rows.

```cpp
void rowwise_distance(
raft::resources const& handle,
raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> x,
raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> y,
raft::device_vector_view<float, std::int64_t> out,
RowwiseMetric metric);
```

Inputs are contiguous row-major FP32 matrices with the same number of columns. With equal row counts, score i compares row i of x with row i of y. Either input can have one row, which is paired with every row of the other input. A singleton paired with a zero-row input produces zero scores.

An empty vector (zero columns) yields NaN. Cosine similarity also yields NaN when either norm is zero. NaN elements propagate through the calculation.

The score buffer must be disjoint from the inputs. Work is enqueued on the stream in `handle`. The caller keeps the buffers alive until the work on that stream completes.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `handle` | in | `raft::resources const&` | RAFT resources. |
| `x` | in | `raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous>` | Left-hand input matrix. |
| `y` | in | `raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous>` | Right-hand input matrix. |
| `out` | out | `raft::device_vector_view<float, std::int64_t>` | One score per row after broadcasting. |
| `metric` | in | [`RowwiseMetric`](/api-reference/cpp-api-distance-rowwise-distance#distance-rowwisemetric) | Metric to evaluate. |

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
RowwiseMetric metric,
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
| `metric` | in | [`RowwiseMetric`](/api-reference/cpp-api-distance-rowwise-distance#distance-rowwisemetric) | Metric to evaluate. |
| `x_validity` | in | [`InputValidity`](/api-reference/cpp-api-distance-rowwise-distance#distance-inputvalidity) | Row and element masks for x. |
| `y_validity` | in | [`InputValidity`](/api-reference/cpp-api-distance-rowwise-distance#distance-inputvalidity) | Row and element masks for y. |
| `out_validity` | out | `raft::device_vector_view<std::uint32_t, std::int64_t>` | Packed mask with one bit per score. |

**Returns**

`void`
