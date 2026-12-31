---
slug: api-reference/c-api-neighbors-range-search
---

# Range Search

_Source header: `cuvs/neighbors/range_search.h`_

## Range search: types shared by the indexes

<a id="cuvsrangestatus"></a>
### cuvsRangeStatus

Status of one query in the optional `status` output (a uint8 tensor) of a range search.

```c
typedef enum {
  CUVS_RANGE_COMPLETE = 0,
  CUVS_RANGE_OVERFLOW = 1,
  CUVS_RANGE_INCOMPLETE = 2,
  CUVS_RANGE_TRUNCATED = 3
} cuvsRangeStatus;
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_RANGE_COMPLETE` | `0` |
| `CUVS_RANGE_OVERFLOW` | `1` |
| `CUVS_RANGE_INCOMPLETE` | `2` |
| `CUVS_RANGE_TRUNCATED` | `3` |

<a id="cuvsrangeselect"></a>
### cuvsRangeSelect

Which pairs a row holds under the result cap (the `select` of an index's range search parameters, see "Result cap" above).

```c
typedef enum {
  CUVS_RANGE_SELECT_ANY = 0,
  CUVS_RANGE_SELECT_BEST = 1
} cuvsRangeSelect;
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_RANGE_SELECT_ANY` | `0` |
| `CUVS_RANGE_SELECT_BEST` | `1` |

<a id="cuvsrangeresult-t"></a>
### cuvsRangeResult_t

Opaque handle of the result of an owning range search: a CSR matrix on the device.

```c
typedef struct cuvsRangeResult* cuvsRangeResult_t;
```

<a id="cuvsrangeresultcreate"></a>
### cuvsRangeResultCreate

Allocate an empty range-search result.

```c
cuvsError_t cuvsRangeResultCreate(cuvsRangeResult_t* result);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `result` | out | [`cuvsRangeResult_t*`](/api-reference/c-api-neighbors-range-search#cuvsrangeresult-t) | the new result |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangeresultdestroy"></a>
### cuvsRangeResultDestroy

De-allocate a range-search result and its device memory.

```c
cuvsError_t cuvsRangeResultDestroy(cuvsRangeResult_t result);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `result` | in | [`cuvsRangeResult_t`](/api-reference/c-api-neighbors-range-search#cuvsrangeresult-t) | the result |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangeresultgetnqueries"></a>
### cuvsRangeResultGetNQueries

Number of queries (rows) of a range-search result (0 before a search filled it).

```c
cuvsError_t cuvsRangeResultGetNQueries(cuvsRangeResult_t result, int64_t* n_queries);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `result` | in | [`cuvsRangeResult_t`](/api-reference/c-api-neighbors-range-search#cuvsrangeresult-t) | the result |
| `n_queries` | out | `int64_t*` | number of rows |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangeresultgetnnz"></a>
### cuvsRangeResultGetNnz

Number of (query, neighbor) pairs of a range-search result.

```c
cuvsError_t cuvsRangeResultGetNnz(cuvsRangeResult_t result, int64_t* nnz);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `result` | in | [`cuvsRangeResult_t`](/api-reference/c-api-neighbors-range-search#cuvsrangeresult-t) | the result |
| `nnz` | out | `int64_t*` | number of pairs |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangeresultgetrowoffsets"></a>
### cuvsRangeResultGetRowOffsets

Device view of the CSR row offsets of a result: int64 [n_queries + 1], `row_offsets[0] == 0`.

```c
cuvsError_t cuvsRangeResultGetRowOffsets(cuvsRangeResult_t result,
DLManagedTensor* row_offsets);
```

The view does not own the memory, which stays valid until the result is destroyed or filled again. Release the view's metadata with `row_offsets->deleter(row_offsets)`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `result` | in | [`cuvsRangeResult_t`](/api-reference/c-api-neighbors-range-search#cuvsrangeresult-t) | the result |
| `row_offsets` | out | `DLManagedTensor*` | the view |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangeresultgetindices"></a>
### cuvsRangeResultGetIndices

Device view of the dataset indices of a result: int64 [nnz]. See cuvsRangeResultGetRowOffsets for the lifetime of the view.

```c
cuvsError_t cuvsRangeResultGetIndices(cuvsRangeResult_t result,
DLManagedTensor* indices);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `result` | in | [`cuvsRangeResult_t`](/api-reference/c-api-neighbors-range-search#cuvsrangeresult-t) | the result |
| `indices` | out | `DLManagedTensor*` | the view |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangeresultgetdistances"></a>
### cuvsRangeResultGetDistances

Device view of the distances of a result: float32 [nnz]. See cuvsRangeResultGetRowOffsets for the lifetime of the view.

```c
cuvsError_t cuvsRangeResultGetDistances(cuvsRangeResult_t result,
DLManagedTensor* distances);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `result` | in | [`cuvsRangeResult_t`](/api-reference/c-api-neighbors-range-search#cuvsrangeresult-t) | the result |
| `distances` | out | `DLManagedTensor*` | the view |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## Range search: probe-margin calibration

<a id="cuvsrangeproberule"></a>
### cuvsRangeProbeRule

How the probe margins of a calibration are measured (see "Probe margins" in `cuvs/neighbors/range_search.hpp`).

```c
typedef enum {
  CUVS_RANGE_PROBE_RULE_GAP = 0,
  CUVS_RANGE_PROBE_RULE_CAP = 1,
  CUVS_RANGE_PROBE_RULE_AUTO = 2
} cuvsRangeProbeRule;
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_RANGE_PROBE_RULE_GAP` | `0` |
| `CUVS_RANGE_PROBE_RULE_CAP` | `1` |
| `CUVS_RANGE_PROBE_RULE_AUTO` | `2` |

<a id="cuvsrangecalibrationparams"></a>
### cuvsRangeCalibrationParams

Parameters of a probe-margin calibration.

```c
struct cuvsRangeCalibrationParams {
  const float* radii;
  uint32_t n_radii;
  double coverage;
  double alpha;
  double list_spread_quantile;
  cuvsRangeProbeRule rule;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `radii` | `const float*` | Host array of the radii to calibrate (1 to 32 finite values); read by the calibration. |
| `n_radii` | `uint32_t` | Number of radii. |
| `coverage` | `double` | Fraction of each tuning query's matches the margin must cover, in (0, 1]. |
| `alpha` | `double` | Split-conformal miscoverage level over tuning queries, in [0, 1). |
| `list_spread_quantile` | `double` | Quantile of the per-list spreads of the cap rule, in (0, 1]. |
| `rule` | [`cuvsRangeProbeRule`](/api-reference/c-api-neighbors-range-search#cuvsrangeproberule) | The rule to calibrate: CUVS_RANGE_PROBE_RULE_AUTO (the cheaper of the rules the index supports: both for IVF-Flat, the gap rule for the others), or a given rule. |

<a id="cuvsrangecalibrationparamscreate"></a>
### cuvsRangeCalibrationParamsCreate

Allocate calibration params with default values (no radii, coverage 0.995, alpha 0.008, list_spread_quantile 0.99, rule CUVS_RANGE_PROBE_RULE_AUTO).

```c
cuvsError_t cuvsRangeCalibrationParamsCreate(cuvsRangeCalibrationParams_t* params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | out | [`cuvsRangeCalibrationParams_t*`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibrationparams) | the new params |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangecalibrationparamsdestroy"></a>
### cuvsRangeCalibrationParamsDestroy

De-allocate calibration params.

```c
cuvsError_t cuvsRangeCalibrationParamsDestroy(cuvsRangeCalibrationParams_t params);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `params` | in | [`cuvsRangeCalibrationParams_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibrationparams) | the params |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangecalibration-t"></a>
### cuvsRangeCalibration_t

Opaque handle of a probe-margin calibration (host memory only).

```c
typedef struct cuvsRangeCalibration* cuvsRangeCalibration_t;
```

<a id="cuvsrangecalibrationcreate"></a>
### cuvsRangeCalibrationCreate

Allocate an empty calibration (fill it with an index's calibrate function, cuvsRangeCalibrationSetUniform or cuvsRangeCalibrationDeserialize).

```c
cuvsError_t cuvsRangeCalibrationCreate(cuvsRangeCalibration_t* calibration);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `calibration` | out | [`cuvsRangeCalibration_t*`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibration-t) | the new calibration |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangecalibrationdestroy"></a>
### cuvsRangeCalibrationDestroy

De-allocate a calibration.

```c
cuvsError_t cuvsRangeCalibrationDestroy(cuvsRangeCalibration_t calibration);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `calibration` | in | [`cuvsRangeCalibration_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibration-t) | the calibration |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangecalibrationsetuniform"></a>
### cuvsRangeCalibrationSetUniform

Make `calibration` the same margin at every radius, for any index of the given metric.

```c
cuvsError_t cuvsRangeCalibrationSetUniform(cuvsRangeCalibration_t calibration,
cuvsDistanceType metric,
float margin);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `calibration` | inout | [`cuvsRangeCalibration_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibration-t) | the calibration |
| `metric` | in | [`cuvsDistanceType`](/api-reference/c-api-distance-distance#cuvsdistancetype) | the index metric |
| `margin` | in | `float` | the probe margin (+inf: every list) |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangecalibrationgetnpoints"></a>
### cuvsRangeCalibrationGetNPoints

Number of calibrated radii (0 for an empty calibration).

```c
cuvsError_t cuvsRangeCalibrationGetNPoints(cuvsRangeCalibration_t calibration,
uint32_t* n_points);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `calibration` | in | [`cuvsRangeCalibration_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibration-t) | the calibration |
| `n_points` | out | `uint32_t*` | number of radii |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangecalibrationgetpoints"></a>
### cuvsRangeCalibrationGetPoints

Copy the calibrated points to host arrays of `n_points` elements; any may be NULL.

```c
cuvsError_t cuvsRangeCalibrationGetPoints(cuvsRangeCalibration_t calibration,
float* radii,
float* margins,
int64_t* n_queries);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `calibration` | in | [`cuvsRangeCalibration_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibration-t) | the calibration |
| `radii` | out | `float*` | the calibrated radii |
| `margins` | out | `float*` | the margin at each radius |
| `n_queries` | out | `int64_t*` | the number of tuning queries with matches at each radius |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangecalibrationgetinfo"></a>
### cuvsRangeCalibrationGetInfo

The metric, coverage, alpha and probe rule of a calibration; any output may be NULL.

```c
cuvsError_t cuvsRangeCalibrationGetInfo(cuvsRangeCalibration_t calibration,
cuvsDistanceType* metric,
double* coverage,
double* alpha,
cuvsRangeProbeRule* rule);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `calibration` | in | [`cuvsRangeCalibration_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibration-t) | the calibration |
| `metric` | out | [`cuvsDistanceType*`](/api-reference/c-api-distance-distance#cuvsdistancetype) | the index metric |
| `coverage` | out | `double*` | the per-query coverage it was calibrated for |
| `alpha` | out | `double*` | the miscoverage level it was calibrated for |
| `rule` | out | [`cuvsRangeProbeRule*`](/api-reference/c-api-neighbors-range-search#cuvsrangeproberule) | how its margins are measured (CUVS_RANGE_PROBE_RULE_GAP or _CAP) |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangecalibrationgetlistspreads"></a>
### cuvsRangeCalibrationGetListSpreads

The per-list spreads of a cap-rule calibration (none for the gap rule).

```c
cuvsError_t cuvsRangeCalibrationGetListSpreads(cuvsRangeCalibration_t calibration,
uint32_t* n_lists,
float* list_spreads);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `calibration` | in | [`cuvsRangeCalibration_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibration-t) | the calibration |
| `n_lists` | out | `uint32_t*` | the number of spreads: the index's number of lists for the cap rule, 0 for the gap rule |
| `list_spreads` | out | `float*` | optional (NULL: not written) host array of `n_lists` elements |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangecalibrationserialize"></a>
### cuvsRangeCalibrationSerialize

Save a calibration to a file.

```c
cuvsError_t cuvsRangeCalibrationSerialize(cuvsResources_t res,
const char* filename,
cuvsRangeCalibration_t calibration);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `filename` | in | `const char*` | the file name |
| `calibration` | in | [`cuvsRangeCalibration_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibration-t) | the calibration |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrangecalibrationdeserialize"></a>
### cuvsRangeCalibrationDeserialize

Load a calibration from a file.

```c
cuvsError_t cuvsRangeCalibrationDeserialize(cuvsResources_t res,
const char* filename,
cuvsRangeCalibration_t calibration);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `filename` | in | `const char*` | the file name |
| `calibration` | inout | [`cuvsRangeCalibration_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibration-t) | the calibration to fill |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvscomputeprobemargins"></a>
### cuvsComputeProbeMargins

The probe margin of every radius of a batch, and the list spreads they go with, on the device (no host synchronization).

```c
cuvsError_t cuvsComputeProbeMargins(cuvsResources_t res,
cuvsRangeCalibration_t calibration,
DLManagedTensor* radii,
DLManagedTensor* margins,
DLManagedTensor* list_spreads);
```

A radius between two calibrated radii gets the larger of their two margins; a radius outside the calibrated range, and every radius of an empty calibration, gets +inf (every list).

For a cap-rule calibration the per-list spreads are also copied to `list_spreads`, which the search then takes next to the margins; they do not depend on the radii. With `list_spreads` NULL, a cap-rule calibration is rejected (its margins mean nothing without the spreads).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `calibration` | in | [`cuvsRangeCalibration_t`](/api-reference/c-api-neighbors-range-search#cuvsrangecalibration-t) | the calibration |
| `radii` | in | `DLManagedTensor*` | float32 device tensor [n] |
| `margins` | out | `DLManagedTensor*` | float32 device tensor [n] |
| `list_spreads` | out | `DLManagedTensor*` | optional float32 device tensor of as many elements as cuvsRangeCalibrationGetListSpreads gives (0 for the gap rule), or NULL |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)
