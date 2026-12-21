---
slug: api-reference/cpp-api-neighbors-range-search
---

# Range Search

_Source header: `cuvs/neighbors/range_search.hpp`_

## Range search: common types

<a id="neighbors-range-status"></a>
### neighbors::range_status

Per-query outcome of a range search (one byte per query, optional output).

```cpp
enum class range_status : uint8_t {
  complete = 0,
  overflow = 1,
  incomplete = 2,
  truncated = 3
};
```

**Values**

| Name | Value |
| --- | --- |
| `complete` | `0` |
| `overflow` | `1` |
| `incomplete` | `2` |
| `truncated` | `3` |

<a id="neighbors-range-select"></a>
### neighbors::range_select

Which pairs a row holds under the result cap (see "Result cap" above).

```cpp
enum class range_select : uint8_t {
  any = 0,
  best = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `any` | `0` |
| `best` | `1` |

## Range search: probe-margin calibration

<a id="neighbors-range-probe-rule"></a>
### neighbors::range_probe_rule

How the probe margins of a calibration are measured (see "Probe margins" above).

```cpp
enum class range_probe_rule : uint8_t {
  gap = 0,
  cap = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `gap` | `0` |
| `cap` | `1` |

<a id="neighbors-range-calibration-params"></a>
### neighbors::range_calibration_params

Parameters of a probe-margin calibration.

```cpp
struct range_calibration_params {
  std::vector<float> radii;
  double coverage;
  double alpha;
  double list_spread_quantile;
  std::optional<range_probe_rule> rule;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `radii` | `std::vector<float>` | Calibration radii, spanning the radii the index will be searched with (at most 32). |
| `coverage` | `double` | Share of each tuning query's matches the probed lists must hold. |
| `alpha` | `double` | Split-conformal miscoverage level: the share of tuning queries allowed above the margin. |
| `list_spread_quantile` | `double` | Quantile of the per-list spreads of the cap rule, in (0, 1]. For an index whose calibration supports the cap rule (IVF-Flat), a calibration computes the margins of both rules and keeps the one whose margins probe fewer rows for the tuning queries, summed over the calibration radii. The other indexes calibrate the gap rule only. |
| `rule` | [`std::optional<range_probe_rule>`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-probe-rule) | The probe rule to calibrate: unset (the default), the cheaper of the rules the index supports (see list_spread_quantile); or the given rule (an index without the cap rule rejects `cap`). |

<a id="neighbors-range-calibration"></a>
### neighbors::range_calibration

Probe margins of an IVF index for range search, at a set of calibration radii.

A radius between two calibration radii gets the larger of their two margins; a radius outside the calibrated range gets an infinite margin (every list is probed). An empty calibration gives every radius an infinite margin.

The margins depend on the centroids of the index they were computed for (recorded in `n_lists`, `dim` and `centroid_checksum`) and on its data. They stay valid after `extend()` with data drawn like the data the calibration saw, provided the centroids do not move (indexes with adaptive centers are rejected), and should be recomputed after a rebuild or on drift.

```cpp
struct range_calibration {
  cuvs::distance::DistanceType metric;
  uint32_t n_lists;
  uint32_t dim;
  uint64_t centroid_checksum;
  std::vector<float> radii;
  std::vector<float> margins;
  double coverage;
  double alpha;
  std::vector<int64_t> n_queries;
  range_probe_rule rule;
  std::vector<float> list_spreads;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `metric` | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | Metric of the index the margins were computed for. |
| `n_lists` | `uint32_t` | Number of lists of that index (0: any index, for a uniform margin). |
| `dim` | `uint32_t` | Dimension of that index (0: any index). |
| `centroid_checksum` | `uint64_t` | Checksum of that index's centroids (0: any index). |
| `radii` | `std::vector<float>` | Calibration radii, sorted from the most to the least selective. |
| `margins` | `std::vector<float>` | Probe margin at each calibration radius. |
| `coverage` | `double` | `range_calibration_params::coverage` used to compute the margins. |
| `alpha` | `double` | `range_calibration_params::alpha` used to compute the margins. |
| `n_queries` | `std::vector<int64_t>` | Number of tuning queries with at least one match, at each calibration radius. |
| `rule` | [`range_probe_rule`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-probe-rule) | How the margins are measured. Hand-made and uniform calibrations use the gap rule; a computed calibration keeps the rule that probes fewer rows on its tuning queries. |
| `list_spreads` | `std::vector<float>` | Cap rule only: the spread of every list of the index [n_lists] (see "Probe margins"). The margins are multiples of these spreads, so a search with these margins must also be given the spreads, on the device; empty for the gap rule. |

<a id="neighbors-range-calibration-empty"></a>
### neighbors::range_calibration::empty

Whether the calibration is empty (every list is probed).

```cpp
[[nodiscard]] bool empty() const noexcept;
```

**Returns**

`[[nodiscard]] bool`

<a id="neighbors-make-uniform-range-calibration"></a>
### neighbors::make_uniform_range_calibration

A calibration that gives every radius the same probe margin, for any index.

```cpp
auto make_uniform_range_calibration(cuvs::distance::DistanceType metric, float margin)
-> range_calibration;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | metric of the index |
| `margin` | in | `float` | probe margin, in the units of the metric's gap |

**Returns**

[`range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

<a id="neighbors-compute-probe-margins"></a>
### neighbors::compute_probe_margins

The probe margins of a batch of radii, on the device, for a gap-rule calibration.

```cpp
void compute_probe_margins(raft::resources const& res,
const range_calibration& calibration,
raft::device_vector_view<const float, int64_t> radii,
raft::device_vector_view<float, int64_t> margins);
```

Does not synchronize with the host; the calibration table is passed to the kernel by value. This function does not check that the calibration belongs to the index searched. A cap-rule calibration is rejected: its margins are only meaningful with its list spreads (use the overload below).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `calibration` | in | [`const range_calibration&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration) | a gap-rule calibration |
| `radii` | in | `raft::device_vector_view<const float, int64_t>` | radii [n] (one per query, or one for all) |
| `margins` | out | `raft::device_vector_view<float, int64_t>` | probe margins [n] |

**Returns**

`void`

**Additional overload:** `neighbors::compute_probe_margins`

The probe margins of a batch of radii, and the list spreads they go with, on the device.

```cpp
void compute_probe_margins(raft::resources const& res,
const range_calibration& calibration,
raft::device_vector_view<const float, int64_t> radii,
raft::device_vector_view<float, int64_t> margins,
raft::device_vector_view<float, int64_t> list_spreads);
```

As the overload above, for either rule. For a cap-rule calibration it also copies the per-list spreads (`calibration.list_spreads`) to `list_spreads`, which the search then takes with the margins (for IVF-Flat, `ivf_flat::range_search_params::probe_list_spreads`); the spreads do not depend on the radii, so a caller can compute them once. For a gap-rule calibration nothing is written to `list_spreads`, which may be empty, and the search takes no spreads.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `calibration` | in | [`const range_calibration&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration) | a calibration |
| `radii` | in | `raft::device_vector_view<const float, int64_t>` | radii [n] (one per query, or one for all) |
| `margins` | out | `raft::device_vector_view<float, int64_t>` | probe margins [n] |
| `list_spreads` | out | `raft::device_vector_view<float, int64_t>` | [calibration.list_spreads.size()]: the list spreads (cap rule) |

**Returns**

`void`

<a id="neighbors-serialize-range-calibration"></a>
### neighbors::serialize_range_calibration

Writes a calibration to a stream.

```cpp
void serialize_range_calibration(raft::resources const& res,
std::ostream& os,
const range_calibration& calibration);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `os` | out | `std::ostream&` | output stream |
| `calibration` | in | [`const range_calibration&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration) | the calibration to write |

**Returns**

`void`

<a id="neighbors-deserialize-range-calibration"></a>
### neighbors::deserialize_range_calibration

Reads a calibration written by `serialize_range_calibration`.

```cpp
void deserialize_range_calibration(raft::resources const& res,
std::istream& is,
range_calibration* calibration);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `is` | in | `std::istream&` | input stream |
| `calibration` | out | [`range_calibration*`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration) | the calibration read |

**Returns**

`void`
