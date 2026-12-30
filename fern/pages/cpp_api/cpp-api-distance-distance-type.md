---
slug: api-reference/cpp-api-distance-distance-type
---

# Distance Type

_Source header: `cuvs/distance/distance_type.hpp`_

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
