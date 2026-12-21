---
slug: api-reference/python-api-neighbors-range-calibration
---

# Range Calibration

_Python module: `cuvs.neighbors.range_calibration`_

## RANGE_COMPLETE

```python
RANGE_COMPLETE = <int>CUVS_RANGE_COMPLETE
```

## RANGE_INCOMPLETE

```python
RANGE_INCOMPLETE = <int>CUVS_RANGE_INCOMPLETE
```

## RANGE_OVERFLOW

```python
RANGE_OVERFLOW = <int>CUVS_RANGE_OVERFLOW
```

## RANGE_TRUNCATED

```python
RANGE_TRUNCATED = <int>CUVS_RANGE_TRUNCATED
```

## RangeCalibration

```python
cdef class RangeCalibration
```

Probe margins of an IVF index for range search, at a set of radii.

An IVF range search scans, for each query, the lists whose gap to the
query's radius is within the query's probe margin, or every list
without margins. A calibration holds the margins learned from tuning
queries at a few radii (see ``cuvs.neighbors.ivf_flat.calibrate_range``),
with the fingerprint of the index they were computed for, and
compute_probe_margins turns it into the per-query margins of
a search. A radius between two calibrated radii gets the larger of their
margins; a radius outside the calibrated range gets an infinite margin
(every list).

A calibration measures its margins with one of two probe rules
(rule): "gap", the gap of a list to the radius, or "cap", the
gap in units of each list's spread (list_spreads). A search
with cap-rule margins must also be given the list spreads (see
compute_probe_margins).

A new ``RangeCalibration()`` is empty: it gives every radius an infinite
margin.

**Examples**

```python
>>> import numpy as np
>>> from cuvs.neighbors import range_calibration
>>> cal = range_calibration.RangeCalibration.uniform("sqeuclidean", 0.5)
>>> cal.metric
'sqeuclidean'
>>> margins = range_calibration.compute_probe_margins(
...     cal, np.array([1.0, 2.0], dtype=np.float32))
```

**Members**

| Name | Kind |
| --- | --- |
| `uniform` | method |
| `radii` | property |
| `margins` | property |
| `n_queries` | property |
| `metric` | property |
| `coverage` | property |
| `alpha` | property |
| `rule` | property |
| `list_spreads` | property |
| `empty` | property |
| `get_handle` | method |

### uniform

```python
def uniform(metric, margin)
```

A calibration that gives every radius the same probe margin, for
any index of the given metric.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `metric` | `str` | The index metric, e.g. "sqeuclidean" or "inner_product". |
| `margin` | `float` | The probe margin (``float("inf")``: every list). |

### radii

```python
def radii(self)
```

The calibrated radii (numpy float32 array).

### margins

```python
def margins(self)
```

The probe margin at each calibrated radius (numpy float32).

### n_queries

```python
def n_queries(self)
```

Tuning queries with matches at each calibrated radius.

### metric

```python
def metric(self)
```

The metric of the index the calibration is for.

### coverage

```python
def coverage(self)
```

The per-query coverage the margins were computed for.

### alpha

```python
def alpha(self)
```

The miscoverage level the margins were computed for.

### rule

```python
def rule(self)
```

How the margins are measured: "gap" or "cap".

### list_spreads

```python
def list_spreads(self)
```

The per-list spreads of a cap-rule calibration (numpy float32, one per
list of the index; empty for the gap rule).

### empty

```python
def empty(self)
```

Whether the calibration has no points (every list is probed).

### get_handle

```python
def get_handle(self)
```

## compute_probe_margins

`@auto_sync_resources`
`@auto_convert_output`

```python
def compute_probe_margins(RangeCalibration calibration not None, radii, margins=None, list_spreads=None, resources=None)
```

The probe margin of every radius of a batch, on the device.

A cap-rule calibration's margins go with its per-list spreads: pass a
``list_spreads`` output (or search with ``calibration=``, which computes
both).

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `calibration` | `RangeCalibration` |  |
| `radii` | `array of float32, shape (n,)` | The radii; host arrays are copied to the device. |
| `margins` | `Optional CUDA array interface compliant vector shape (n,), dtype float32. If supplied, the margins are written here in-place.` |  |
| `list_spreads` | `Optional CUDA array interface compliant vector, dtype` | float32, of ``len(calibration.list_spreads)`` elements: the list spreads of a cap-rule calibration are written here (nothing for the gap rule). Required for a cap-rule calibration. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `margins` | `device array of float32, shape (n,)` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import range_calibration
>>> cal = range_calibration.RangeCalibration.uniform("inner_product", 0.1)
>>> radii = cp.full(10, 0.5, dtype=cp.float32)
>>> margins = range_calibration.compute_probe_margins(cal, radii)
```

## load

`@auto_sync_resources`

```python
def load(filename, resources=None)
```

Loads a calibration from a file.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filename` | `string` | Name of the file. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `calibration` | `RangeCalibration` |  |

## save

`@auto_sync_resources`

```python
def save(filename, RangeCalibration calibration not None, resources=None)
```

Saves a calibration to a file.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filename` | `string` | Name of the file. |
| `calibration` | `RangeCalibration` |  |
| `resources` | `cuvs.common.Resources, optional` |  |

**Examples**

```python
>>> from cuvs.neighbors import range_calibration
>>> cal = range_calibration.RangeCalibration.uniform("sqeuclidean", 2.0)
>>> range_calibration.save("my_calibration.bin", cal)
>>> loaded = range_calibration.load("my_calibration.bin")
```
