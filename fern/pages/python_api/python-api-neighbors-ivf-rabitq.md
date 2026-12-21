---
slug: api-reference/python-api-neighbors-ivf-rabitq
---

# IVF Rabitq

_Python module: `cuvs.neighbors.ivf_rabitq`_

## BitplaneIndex

```python
cdef class BitplaneIndex
```

A bit-plane IVF-RaBitQ index (see BitplaneIndexParams).

The index does not own the rows its exact level reads: they are
attached with update_rows (a build from device memory
attaches its dataset), are referenced by the index while attached, and
are not saved. The index owns its arrays and may outlive the resources
it was built or loaded with; it keeps a reference to them only so that
their stream, on which its device arrays are freed, stays valid while
it lives (a stream passed as ``Resources(stream=...)`` remains the
caller's to keep alive).

Searches of one index may run at once from several threads, each with
its own resources; building, loading or attaching rows must not run
while it is searched.

**Members**

| Name | Kind |
| --- | --- |
| `trained` | property |
| `size` | property |
| `dim` | property |
| `n_lists` | property |
| `metric` | property |
| `dtype` | property |
| `level_bits` | property |
| `device_levels` | property |
| `host_levels` | property |
| `id_map` | property |
| `refine_records` | property |
| `has_rows` | property |
| `rows_order` | property |
| `pinned_bytes` | property |

### trained

```python
def trained(self)
```

### size

```python
def size(self)
```

The number of indexed rows.

### dim

```python
def dim(self)
```

The dimensionality of the rows.

### n_lists

```python
def n_lists(self)
```

The number of inverted lists.

### metric

```python
def metric(self)
```

The distance metric.

### dtype

```python
def dtype(self)
```

The dtype of the rows (float32 or float16).

### level_bits

```python
def level_bits(self)
```

The bits of every code level, most significant first.

### device_levels

```python
def device_levels(self)
```

The number of leading code levels in device memory.

### host_levels

```python
def host_levels(self)
```

The number of refine levels after ``device_levels`` in pinned host
memory: all of them as built or loaded without a level file, the
attached LevelFile's ``host_levels`` with one (the levels
after them are read from the file), and 0 before an index loaded
without them is attached.

### id_map

```python
def id_map(self)
```

Placement of the position to dataset index map.

### refine_records

```python
def refine_records(self)
```

The padding of the refine levels' records.

### has_rows

```python
def has_rows(self)
```

Whether rows are attached (in memory or as a file).

### rows_order

```python
def rows_order(self)
```

The order of the attached rows, "dataset" or "index".

### pinned_bytes

```python
def pinned_bytes(self)
```

Bytes of pinned host memory the index holds: the ``host_levels``
refine levels after ``device_levels`` (and 4 KiB for their alignment),
a host id map, the rows of a "pinned" row file (not the staging pools
of row and level files).

## BitplaneIndexParams

```python
cdef class BitplaneIndexParams
```

Parameters to build a bit-plane IVF-RaBitQ index for range search.

A bit-plane index stores the RaBitQ codes of every vector (a
``bits_per_dim``-bit code per dimension of the randomly rotated residual
to its IVF list centroid) most significant bits first, split into code
levels: level ``k`` holds the next ``level_bits[k]`` bits of every
dimension, and levels ``0..k`` together are a valid shorter code with its
own correction factors. A range search scans level 0 of the probed
lists, reads further levels only for the pairs a shorter code cannot
decide, and reads the vector itself (the index's rows, see
update_rows) only for the pairs no code level decides.

Every parameter left as None keeps the library default.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `n_lists` | `int, default = 1024` | The number of inverted lists (clusters). |
| `metric` | `str, default = "sqeuclidean"` | One of "sqeuclidean", "inner_product" or "cosine" (``1 - cos``; vectors are normalized before clustering and quantization). |
| `bits_per_dim` | `int, default = 6` | The number of code bits per dimension, in [1, 8]. |
| `level_bits` | `sequence of int, default = 2-bit levels` | The bits of every code level, most significant first, summing to ``bits_per_dim`` (the default needs an even ``bits_per_dim``). Level 0, the scanned level, has 1, 2 or 4 bits; later levels 1 to 4 bits. |
| `level0_factors` | `str, default = "float32"` | Storage type of the level-0 correction factors, "float32" (16 bytes per row) or "float16" (8 bytes per row; the bounds stay rigorous). |
| `refine_records` | `str, default = "aligned"` | The padding of the records of the refine levels (the levels after the first, which store one record of codes and factors per row): "aligned" (a multiple of 32 bytes, the sector the device reads: the fastest reads) or "packed" (a multiple of 16 bytes: almost no memory over the codes and factors, slightly slower reads). With 2-bit levels and 65 to 128 dimensions a record takes 64 bytes aligned and 48 bytes packed. With the refine levels in pinned host memory aligned records search fastest and packed ones slightly slower; with every level in device memory the layout does not change the search speed (within 1%). |
| `kmeans_n_iters` | `int, default = 20` | The number of iterations searching for k-means centers. |
| `kmeans_type` | `str, default = "balanced"` | The k-means flavour: "balanced" (lists of equal sizes) or "lloyd" (centers that follow the clusters: on clustered data each answer lies in fewer lists, at the price of list-size skew). |
| `max_train_points_per_cluster` | `int, default = 256` | The number of vectors per cluster used to train the k-means centers. |
| `rotation` | `str, default = "haar"` | "haar" (a Haar-random orthogonal matrix, for which the failure probabilities of a search hold) or "fht_kac" (a fast Hadamard transform with Kac's walk: cheaper, not Haar distributed). |
| `fast_quantize` | `bool, default = True` | Quantize every vector with one pre-estimated scaling factor; False searches a scaling factor per vector (slightly tighter codes). |
| `seed` | `int, default = 12345` | Seed of the random rotation. |
| `device_levels` | `int, default = 0` | The number of leading code levels kept in device memory (0: all); the others go to pinned host memory. Level 0 is always in device memory. |
| `id_map` | `str, default = "device"` | Placement of the position to dataset index map (8 bytes per row), "device" or "host". |
| `batch_size` | `int, default = 65536` | The number of rows encoded per batch of the build. |
| `row_file_path` | `str or os.PathLike, default = None` | When set, the build also writes the dataset to this file in the index's order (see RowFile): a cuvs-bench binary file (``.fbin`` for float32 rows, ``.f16bin`` for float16 rows) with a header of two uint32 values (rows, dim), whose row ``p`` is the dataset row at position ``p``. Attach it with ``RowFile(path, offset=8, order="index")``. A host dataset is read in order, as reorder_rows reads its input, with the buffer it takes by default. The file is written before the index's arrays are allocated (so they do not shrink that buffer), and a build that fails after that leaves the complete file. It is written as ``path + ".tmp"``, synced and renamed, so it is either complete or untouched. Do not name the dataset's own file: the write would replace it. A host build refuses a path (or its ``.tmp`` name) that is the file its dataset is mapped from (the same device and inode); a device build cannot tell where its dataset came from. |

**Constructor**

```python
def __init__(self, *, n_lists=None, metric=None, bits_per_dim=None, level_bits=None, level0_factors=None, refine_records=None, kmeans_n_iters=None, kmeans_type=None, max_train_points_per_cluster=None, rotation=None, fast_quantize=None, seed=None, device_levels=None, id_map=None, batch_size=None, row_file_path=None)
```

**Members**

| Name | Kind |
| --- | --- |
| `get_handle` | method |
| `n_lists` | property |
| `metric` | property |
| `bits_per_dim` | property |
| `level_bits` | property |
| `level0_factors` | property |
| `refine_records` | property |
| `kmeans_n_iters` | property |
| `kmeans_type` | property |
| `max_train_points_per_cluster` | property |
| `rotation` | property |
| `fast_quantize` | property |
| `seed` | property |
| `device_levels` | property |
| `id_map` | property |
| `batch_size` | property |
| `row_file_path` | property |

### get_handle

```python
def get_handle(self)
```

### n_lists

```python
def n_lists(self)
```

### metric

```python
def metric(self)
```

### bits_per_dim

```python
def bits_per_dim(self)
```

### level_bits

```python
def level_bits(self)
```

The level schedule (an empty list: 2-bit levels).

### level0_factors

```python
def level0_factors(self)
```

### refine_records

```python
def refine_records(self)
```

### kmeans_n_iters

```python
def kmeans_n_iters(self)
```

### kmeans_type

```python
def kmeans_type(self)
```

### max_train_points_per_cluster

```python
def max_train_points_per_cluster(self)
```

### rotation

```python
def rotation(self)
```

### fast_quantize

```python
def fast_quantize(self)
```

### seed

```python
def seed(self)
```

### device_levels

```python
def device_levels(self)
```

### id_map

```python
def id_map(self)
```

### batch_size

```python
def batch_size(self)
```

### row_file_path

```python
def row_file_path(self)
```

## LevelFile

```python
class LevelFile
```

A file holding the refine levels of a bit-plane index (see
write_level_file, update_levels and
load_bitplane).

The file holds every refine level (levels 1, 2, ...) of one index, byte
for byte the records the index keeps in memory (see ``refine_records``
of BitplaneIndexParams): a 4 KiB header, then each level's
array in level order (whole 4 KiB blocks of records, in position
order). No record straddles a block, so a refine level reads one 4 KiB
page for each record it needs.

The levels are placed in level order: levels ``[0, device_levels)`` in
device memory, the next ``host_levels`` in pinned host memory (read from
the file when it is attached), and the rest read from the file while
searching. A level file is a capacity option, not a speed option: use it
when the refine levels do not fit in host RAM. Refine-level reads are
not pruned, so a search reads far more from the drive. On Deep-100M with
2-bit levels (batches of 128 queries, rows read "direct" in the index's
order) a level file read "direct" ran at 0.26-0.28x the speed of pinned
levels uncapped and 0.06x for best-k 100, limited by the drive's reads
per second and bandwidth; read "buffered" from a warm page cache it ran
at 0.67-0.86x. It frees the pinned host memory of the levels it serves
(12.8 GB there). ``host_levels`` makes it a middle tier: the leading
refine levels stay in pinned host memory and only the later ones,
which see fewer pairs, are read from the drive.

Building and loading: the build keeps every level in memory, the levels
past ``device_levels`` in pinned host memory (see
memory_estimate), so the build host must be able to pin
them. Write the level file there (write_level_file) and the
index (save_bitplane); a search host that cannot pin the
levels loads the index with ``load_bitplane(path, levels=LevelFile(...))``,
which allocates only its ``host_levels``.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `path` | `str, bytes or os.PathLike` | The file. It is opened when attached; the path is never written into a saved index. |
| `io_mode` | `str, default = "buffered"` | How the levels on the file are read while searching: "buffered" (through the page cache) or "direct" (O_DIRECT, where the file system supports it); a search reads the records of each such refine level's undecided pairs from the file. Every placement gives the same answers. With "buffered", every reader thread reads through a descriptor of its own on the file, as a RowFile's do. |
| `io_threads` | `int, default = 0` | The most threads (each with one read in flight) that read the records of one refine level of a search: the searching thread and io_threads - 1 threads of the file's reader, kept with the file and shared by concurrent searches (and the threads that read the ``host_levels`` when the file is attached); 0 picks four times the hardware threads, between 16 and 64. |
| `host_levels` | `int, default = 0` | The number of refine levels after ``device_levels`` kept in pinned host memory, at most the index's refine levels after ``device_levels``: they are read from the file into it when it is attached (once, with O_DIRECT where the file system supports it, so that they do not fill the page cache), and the levels after them are read from the file while searching, by ``io_mode``. 0 reads every refine level from the file while searching; all of them keep every refine level in pinned host memory, and the file is closed once they are read. |

**Constructor**

```python
def __init__(self, path, io_mode="buffered", io_threads=0, host_levels=0)
```

## RangeSearchParams

```python
cdef class RangeSearchParams
```

Parameters of a bit-plane IVF-RaBitQ range search.

Every (query, row) pair of a probed list is decided in code levels, then
by an exact comparison with the index's row for the pairs no code level
decides. With a Haar rotation, a code level decides a given pair on the
wrong side of the radius with probability at most
``failure_probability / n_levels`` per decision side (over the rotation
drawn at build time).

Every parameter left as None keeps the library default.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `failure_probability` | `float, default = 1e-5` | Failure probability per pair and per decision side, split over the code levels. |
| `exact` | `bool, default = False` | Compare every pair accepted by a code level with its row: every returned pair is then within the radius, and the distances are computed from the rows (otherwise they are code estimates). |
| `band_capacity` | `int, default = 0` | Capacity per query of the buffers of undecided pairs between the levels (0: automatic). Queries that overflow them are searched again with larger buffers. |
| `max_batch` | `int, default = 0` | The most queries planned and scanned at once (0: automatic). The answer does not depend on it. |
| `capacity_hint` | `int, default = 0` | Pairs reserved for the first search pass (0: a default from the number of queries). It does not change the result. Not used with ``max_k``. |
| `kernel` | `str, default = "auto"` | The kernel of the level-0 scan, "auto", "dp4a" or "mma" (the answer is the same). "auto": chosen per list by the number of the batch's queries probing it: dp4a up to 4 queries, 16-query tensor-core groups up to 16, 32-query groups above when the batch has more than 16 queries (the tensor cores on sm_80 and newer, while their query block fits in shared memory). An explicit kernel or group applies to every list. |
| `scan_group_size` | `int, default = 0` | Queries per work group of the level-0 scan: 1, 2, 4 or 8 for "dp4a"; 16, 32 or 64 for "mma". 0: chosen per list with the automatic kernel (see above), from the batch size with an explicit kernel. |
| `max_k` | `int, default = 0` | At most ``max_k`` pairs per query (0: no cap). A query with more pairs gets a row of any ``max_k`` of them (not the nearest, and not necessarily the same ones from one call to the next), sorted by index; rows of at most ``max_k`` pairs are the uncapped answer. |
| `select` | `str, default = "any"` | Which pairs a capped row holds: "any" ``max_k`` of them, or the ``max_k`` "best": the smallest distances (the largest similarities for "inner_product"), ties broken by the smaller index, sorted from the best (every row is then sorted that way, also without a cap). The best are ranked by exact distances: with "best" the returned pairs are compared with their rows, as with ``exact``; under a cap, the pairs that cannot rank among a query's best by their code-level bounds take no row read. ``exact`` does not cover this pruning: a pruned pair is never compared with its row, and a failed bound can change which pairs rank among the best (the probability of a wrong best row grows with the pairs a query holds before the exact level, not with ``max_k``). A query whose pruning dropped one of its best pairs is searched again without pruning. Every row is ranked by exact distances only without a cap, or with an index of one code level. |
| `exact_totals` | `bool, default = False` | With ``max_k`` and select "any": decide every candidate of a query, so that its count in the ``total_neighbors`` output of range_search is exact. When False, a query that holds ``max_k`` decided pairs after a code level stops there (no further reads for it); its row is still ``max_k`` pairs within the radius, and its count is a lower bound of at least ``max_k``. With select "best" and a cap: True prunes only accepted pairs that cannot rank among the best (exact counts); False also prunes undecided ones, and a query that loses one has a lower-bound count and is truncated. |
| `exact_regroup` | `bool, default = False` | Regroup the exact level's pairs by row, so that the pairs of one row are decided close together. When False, a search takes the plain exact level (no regroup launch and no regroup workspace; the estimate's ``regroup_bytes`` is 0). It applies with rows in device memory, select "any", no ``max_k`` and batches of at least 64 queries, as one cooperative kernel launch per batch. Enable it when one search at a time runs on the device: it pays at large radii (1.045-1.18x faster at about 10,000 neighbors per query with batches of 128 and 1,024 queries; not measured with batches of 64); when several searches share the device, it may cost about 1-2% at small radii (within the noise of that measurement). The answer is the same either way. |

**Constructor**

```python
def __init__(self, *, failure_probability=None, exact=None, band_capacity=None, max_batch=None, capacity_hint=None, kernel=None, scan_group_size=None, max_k=None, select=None, exact_totals=None, exact_regroup=None)
```

**Members**

| Name | Kind |
| --- | --- |
| `get_handle` | method |
| `failure_probability` | property |
| `exact` | property |
| `band_capacity` | property |
| `max_batch` | property |
| `capacity_hint` | property |
| `kernel` | property |
| `scan_group_size` | property |
| `max_k` | property |
| `select` | property |
| `exact_totals` | property |
| `exact_regroup` | property |

### get_handle

```python
def get_handle(self)
```

### failure_probability

```python
def failure_probability(self)
```

### exact

```python
def exact(self)
```

### band_capacity

```python
def band_capacity(self)
```

### max_batch

```python
def max_batch(self)
```

### capacity_hint

```python
def capacity_hint(self)
```

### kernel

```python
def kernel(self)
```

### scan_group_size

```python
def scan_group_size(self)
```

### max_k

```python
def max_k(self)
```

### select

```python
def select(self)
```

### exact_totals

```python
def exact_totals(self)
```

### exact_regroup

```python
def exact_regroup(self)
```

## RowFile

```python
class RowFile
```

A file holding the rows of a bit-plane index, for update_rows.

The file holds the dataset rows the index was built from, raw,
row-major, in build order or in the index's order (``order``), with the
index's dtype: ``size * dim`` contiguous elements from byte ``offset``
on. The file may hold other data before and after them, so an index
built from a range of rows of a larger file reads them in place (rows
``[r0, r0 + n)`` of a ``.fbin`` or ``.f16bin`` file with a header of two
uint32 values start at ``offset = 8 + r0 * dim * itemsize``). When
attached, the file must hold at least ``offset + size * dim * itemsize``
bytes, and the rows the build sampled must match their hashes at their
records (16 rows and two order witnesses), which catches most wrong
offsets, dtypes and row permutations, and every file in the wrong order.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `path` | `str, bytes or os.PathLike` | The file. It is opened when attached; the path is never written into a saved index. |
| `offset` | `int, default = 0` | Byte offset of the first row (a multiple of the element size). |
| `io_mode` | `str, default = "buffered"` | How a search gets the rows: "buffered" reads the rows it needs through the page cache, "direct" bypasses the page cache (O_DIRECT, where the file system supports it), and "pinned" reads the whole range into pinned host memory the index owns when the file is attached (and then reads nothing from the file). Every mode gives the same answers; they trade RAM for latency and its predictability. "pinned" holds every row in pinned RAM, so a search takes as long cold as warm. "buffered" holds what the page cache keeps (reclaimable, shared with other processes): rows that later queries need again come from RAM, so a warm cache is much faster than a cold one, and every row read costs one more copy. "direct" holds nothing: every row comes from the drive, cold or warm. With "buffered", every reader thread reads through a descriptor of its own on the same file (opened together on the reader's first buffered read, through ``/proc/self/fd``, or by path with an inode check where ``/proc`` is not mounted, with ``O_NOATIME`` where permitted), so that the threads do not contend on one open file: the file is open up to ``io_threads`` more times while it is attached (fewer near the process's limit of open descriptors or where a reopen fails, the other threads then sharing the reader's descriptor; none with one thread). |
| `order` | `str, default = "dataset"` | The order of the rows in the file: "dataset" (row ``i`` is the dataset's row ``i``) or "index" (row ``p`` is the row at the index's position ``p``, as build_bitplane with ``row_file_path`` and reorder_rows write it). Both orders give the same answers. The positions go list by list, so in the index's order the rows of a list are contiguous and a search reads fewer pages (on Deep-100M with 192-byte rows, 2-bit levels and batches of 128 queries, about 2x fewer); row_positions finds the rows of dataset ids in such a file. |
| `io_threads` | `int, default = 0` | The most threads (each with one read in flight) that read the rows of one search call (with "pinned": the rows of the attach): the searching thread and io_threads - 1 threads of the file's reader, kept with the file and shared by concurrent searches; 0 picks four times the hardware threads, between 16 and 64. |

**Constructor**

```python
def __init__(self, path, offset=0, io_mode="buffered", order="dataset", io_threads=0)
```

## build_bitplane

`@auto_sync_resources`

```python
def build_bitplane(BitplaneIndexParams index_params not None, dataset, resources=None)
```

Build a bit-plane IVF-RaBitQ index for range search.

A dataset in device memory is also attached as the index's rows, and
the index keeps a reference to it. A dataset in host memory (a numpy
array, for example a memory map) is streamed in batches and no rows
are attached: attach them with update_rows before searching.
Row ``i`` of the dataset has index ``i``.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index_params` | `cuvs.neighbors.ivf_rabitq.BitplaneIndexParams` |  |
| `dataset` | `CUDA array interface compliant matrix or a host array, shape (n_samples, dim). Supported dtype [float32, float16]` |  |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.neighbors.ivf_rabitq.BitplaneIndex` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_rabitq
>>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
>>> params = ivf_rabitq.BitplaneIndexParams(n_lists=64)
>>> index = ivf_rabitq.build_bitplane(params, dataset)
>>> index.level_bits
[2, 2, 2]
>>> index.has_rows
True
```

## calibrate_range

`@auto_sync_resources`

```python
def calibrate_range(BitplaneIndex index not None, queries, radii, *, ground_truth, coverage=0.995, alpha=0.008, resources=None)
```

Calibrate the probe margins of the index for range search.

For each radius, the margin is chosen so that the probed lists hold at
least ``coverage`` of each tuning query's matches, for all but a share
``alpha`` of queries distributed like the tuning queries (split-conformal
rule).

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.neighbors.ivf_rabitq.BitplaneIndex` |  |
| `queries` | `CUDA array interface compliant matrix shape (n_queries, dim)` | Tuning queries (float32), distributed like the queries the index will be searched with. |
| `radii` | `sequence of float` | The calibration radii (1 to 32), spanning the radii of the searches. |
| `ground_truth` | `tuple (distances, indices, row_offsets)` | The exact matches of the tuning queries at a radius at least as loose as every calibration radius, in the form range_search returns (for example from cuvs.neighbors.ivf_flat.range_search over every list). |
| `coverage` | `float, default = 0.995` | Share of each tuning query's matches the probed lists must hold. |
| `alpha` | `float, default = 0.008` | Share of tuning queries allowed below that coverage. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `calibration` | `cuvs.neighbors.range_calibration.RangeCalibration` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_flat, ivf_rabitq, range_calibration
>>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
>>> index = ivf_rabitq.build_bitplane(
...     ivf_rabitq.BitplaneIndexParams(n_lists=64), dataset)
>>> tuning = cp.random.random_sample((300, 64), dtype=cp.float32)
>>> exact_index = ivf_flat.build(ivf_flat.IndexParams(n_lists=1), dataset)
>>> gt = ivf_flat.range_search(
...     ivf_flat.RangeSearchParams(), exact_index, tuning, 7.0)
>>> cal = ivf_rabitq.calibrate_range(
...     index, tuning, [6.0, 7.0], ground_truth=gt)
>>> ivf_rabitq.is_calibration_of(cal, index)
True
>>> queries = cp.random.random_sample((10, 64), dtype=cp.float32)
>>> radii = cp.full(10, 6.5, dtype=cp.float32)
>>> margins = range_calibration.compute_probe_margins(cal, radii)
>>> distances, indices, row_offsets = ivf_rabitq.range_search(
...     ivf_rabitq.RangeSearchParams(), index, queries, radii,
...     probe_margins=margins)
>>> same = ivf_rabitq.range_search(
...     ivf_rabitq.RangeSearchParams(), index, queries, radii,
...     calibration=cal)
```

## is_calibration_of

`@auto_sync_resources`

```python
def is_calibration_of(RangeCalibration calibration not None, BitplaneIndex index not None, resources=None)
```

Whether a calibration was computed for this index (same metric, number
of lists, dimension and centroids), or is a uniform calibration of its
metric.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `calibration` | `cuvs.neighbors.range_calibration.RangeCalibration` |  |
| `index` | `cuvs.neighbors.ivf_rabitq.BitplaneIndex` |  |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

bool

## load_bitplane

`@auto_sync_resources`

```python
def load_bitplane(filename, device_levels=None, id_map=None, levels=None, resources=None)
```

Loads a bit-plane index from a file written by save_bitplane.

The index has no rows: attach them with update_rows before
searching. With ``levels``, the refine levels past ``device_levels``
come from that level file instead of the index file: the index
allocates no memory for them, and the file is attached and checked as
update_levels does (its ``host_levels`` are read from it into
pinned host memory, at most the refine levels after the
``device_levels`` used here). A host that cannot pin the refine levels
loads an index this way.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filename` | `str, bytes or os.PathLike` | Name of the file. |
| `device_levels` | `Optional int` | The number of leading code levels to keep in device memory (0: all; the others in pinned host memory). Default: as saved. |
| `id_map` | `Optional str` | Placement of the id map, "device" or "host". Default: as saved. |
| `levels` | `Optional LevelFile` | The level file of the index's refine levels past ``device_levels`` (there must be at least one). Default: the levels come from the index file. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.neighbors.ivf_rabitq.BitplaneIndex` |  |

## memory_estimate

```python
def memory_estimate(BitplaneIndexParams index_params not None, n_rows, dim, dtype=np.float16, RangeSearchParams search_params=None, n_queries=None, host_levels=None)
```

The memory a bit-plane index takes, and optionally the device workspace
of a range search.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index_params` | `cuvs.neighbors.ivf_rabitq.BitplaneIndexParams` |  |
| `n_rows` | `int` | The number of rows (at most 2**31 - 1, as for a build). |
| `dim` | `int` | The dimensionality. |
| `dtype` | `numpy dtype, default = float16` | The dtype of the rows. |
| `search_params` | `Optional` | cuvs.neighbors.ivf_rabitq.RangeSearchParams: also estimate the device workspace of one internal batch of a search. |
| `n_queries` | `Optional int` | Queries per search call (required with ``search_params``). |
| `host_levels` | `Optional int` | The refine levels after ``device_levels`` in pinned host memory, the others on a level file (see LevelFile). Default: all of them in pinned host memory, as built. |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `estimate` | `dict` | - ``levels``: one dict per code level, with ``bits``, ``code_bytes``, ``factor_bytes``, ``padding_bytes`` (for the levels after the first, the rest of their records: the padding of every record and the tails of the 4 KiB blocks; 0 for level 0), ``record_bytes`` (bytes per row: the codes for level 0, the record for later levels) and ``placement`` ("device", "host" for pinned host memory, or "file" for a level file).<br />- ``device_bytes``, ``host_bytes`` and ``file_bytes``: the index, with the record padding (``file_bytes``: the levels read from a level file).<br />- ``row_bytes``: the rows, wherever they are attached.<br />- ``search``: None, or a dict of ``batch``, ``group``, ``band_bytes``, ``plan_bytes``, ``query_bytes``, ``regroup_bytes`` (the exact level's pairs regrouped by row, with ``exact_regroup``, an uncapped ``any`` and batches of at least 64 queries; rows in device memory and no CUDA graph capture assumed), ``total_bytes`` (the sum of the above) and ``owning_bytes`` (the owning form's outputs, not in ``total_bytes``: those of its first search and of one later search of the queries searched again, for 4 GiB of free workspace; further later searches can hold more, so size the workspace with headroom). |

**Examples**

```python
>>> from cuvs.neighbors import ivf_rabitq
>>> params = ivf_rabitq.BitplaneIndexParams(level_bits=[2, 2, 2])
>>> estimate = ivf_rabitq.memory_estimate(params, 10**6, 128)
>>> [level["code_bytes"] for level in estimate["levels"]]
[32000000, 32000000, 32000000]
>>> [level["record_bytes"] for level in estimate["levels"]]
[32, 64, 64]
>>> [level["padding_bytes"] for level in estimate["levels"]]
[0, 16000000, 16000000]
>>> packed = ivf_rabitq.BitplaneIndexParams(level_bits=[2, 2, 2],
...                                         refine_records="packed")
>>> estimate = ivf_rabitq.memory_estimate(packed, 10**6, 128)
>>> [level["record_bytes"] for level in estimate["levels"]]
[32, 48, 48]
>>> estimate["row_bytes"]
256000000
>>> split = ivf_rabitq.BitplaneIndexParams(level_bits=[2, 2, 2],
...                                        device_levels=1)
>>> estimate = ivf_rabitq.memory_estimate(split, 10**6, 128,
...                                       host_levels=1)
>>> [level["placement"] for level in estimate["levels"]]
['device', 'host', 'file']
>>> estimate["file_bytes"]
64000000
```

## range_search

`@auto_sync_resources`
`@auto_convert_output`

```python
def range_search(RangeSearchParams search_params not None, BitplaneIndex index not None, queries, radius, *, probe_margins=None, filter=None, calibration=None, total_neighbors=None, status=None, resources=None)
```

Find, for every query, every indexed vector within the query's radius.

The distance must be at most the radius for the "sqeuclidean" and
"cosine" metrics, and the similarity at least the radius for
"inner_product". Without probe margins, the certified probe rule scans
exactly the lists that can hold a vector within the radius; with them,
the lists within the margins (see calibrate_range). Code
decisions follow ``search_params.failure_probability``; with
``search_params.exact`` every returned pair is within the radius. The
result is a CSR matrix: the pairs of query ``q`` are
``indices[row_offsets[q]:row_offsets[q + 1]]`` (sorted by increasing
index, or from the best with ``search_params.select`` "best") and the
matching ``distances``. With ``search_params.max_k``, a
row holds at most ``max_k`` pairs. The index must have rows attached.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `search_params` | `cuvs.neighbors.ivf_rabitq.RangeSearchParams` |  |
| `index` | `cuvs.neighbors.ivf_rabitq.BitplaneIndex` |  |
| `queries` | `CUDA array interface compliant matrix shape (n_queries, dim)` | Supported dtype [float32] |
| `radius` | `float, or array of float32 shape (n_queries,)` | One radius for all queries, or one per query. |
| `probe_margins` | `Optional array of float32 shape (n_queries,) or (1,)` | Probe margins, e.g. from cuvs.neighbors.range_calibration.compute_probe_margins (default None: the certified probe rule). |
| `filter` | `Optional cuvs.neighbors.cuvsFilter can be used to filter` | neighbors based on a given bitset. (default None) |
| `calibration` | `Optional` | cuvs.neighbors.range_calibration.RangeCalibration of this index (see calibrate_range): its probe margins for the radii are computed here, instead of passing ``probe_margins``. |
| `total_neighbors` | `Optional CUDA array interface compliant vector shape` | (n_queries,), dtype int64. If supplied, the number of pairs of every query is written here in place, also beyond ``search_params.max_k`` (a row was truncated when its count exceeds its length): exact, or, for a truncated query without ``search_params.exact_totals``, a lower bound of at least ``max_k``. |
| `status` | `Optional CUDA array interface compliant vector shape` | (n_queries,), dtype uint8. If supplied, the final status of every query is written here in place: ``RANGE_COMPLETE``, or ``RANGE_TRUNCATED`` when its row of ``search_params.max_k`` pairs may not hold all of its pairs (``truncated = status == RANGE_TRUNCATED``). Without ``search_params.exact_totals``, a query that stopped deciding its candidates with ``max_k`` pairs is truncated with a count of ``max_k``: the status tells it from a complete row of ``max_k`` pairs. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `distances` | `device array of float32, shape (n_pairs,)` |  |
| `indices` | `device array of int64, shape (n_pairs,)` |  |
| `row_offsets` | `device array of int64, shape (n_queries + 1,)` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_rabitq
>>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
>>> index = ivf_rabitq.build_bitplane(
...     ivf_rabitq.BitplaneIndexParams(n_lists=64), dataset)
>>> queries = dataset[:10]
>>> distances, indices, row_offsets = ivf_rabitq.range_search(
...     ivf_rabitq.RangeSearchParams(exact=True), index, queries, 6.0)
>>> offsets = cp.asnumpy(cp.asarray(row_offsets))
>>> neighbors_of_query_0 = cp.asarray(indices)[offsets[0]:offsets[1]]
>>> bool((neighbors_of_query_0 == 0).any())
True
>>> # at most 5 pairs per query, with every query's exact count and status
>>> totals = cp.empty(10, dtype=cp.int64)
>>> status = cp.empty(10, dtype=cp.uint8)
>>> distances, indices, row_offsets = ivf_rabitq.range_search(
...     ivf_rabitq.RangeSearchParams(exact=True, max_k=5,
...                                  exact_totals=True),
...     index, queries, 6.0, total_neighbors=totals, status=status)
>>> truncated = status == ivf_rabitq.RANGE_TRUNCATED
>>> bool((totals[truncated] > 5).all())
True
>>> # the 5 nearest pairs within the radius, sorted from the nearest
>>> distances, indices, row_offsets = ivf_rabitq.range_search(
...     ivf_rabitq.RangeSearchParams(max_k=5, select="best"), index,
...     queries, 6.0)
```

## reorder_rows

`@auto_sync_resources`

```python
def reorder_rows(BitplaneIndex index not None, rows, out_path, buffer_bytes=0, resources=None)
```

Write the rows of a dataset-order row file in the index's order.

The rows of ``rows`` (a RowFile in "dataset" order, checked
against the build's fingerprint) go to ``out_path`` as a cuvs-bench
binary file: a header of two uint32 values (rows, dim), then the rows of
positions 0, 1, ... (what build_bitplane writes with
``row_file_path``). Attach it with
``RowFile(out_path, offset=8, order="index")``. ``out_path`` is written
as ``out_path + ".tmp"``, synced and renamed, so it is either complete
or untouched. An ``out_path`` that would replace or truncate the input
(``out_path`` or ``out_path + ".tmp"`` is the input file: the same
device and inode, also through a link) is refused before anything is
written.

The output is assembled in a host buffer, one range of positions at a
time, and the input is read in order once per range, 64 MiB at a time
(through the page cache with ``io_mode="buffered"``, with O_DIRECT
otherwise). On top of the buffer: the 64 MiB input block and a host
copy of the id map's inverse (8 bytes per row). An index with refine
levels in pinned host memory leaves that much less for the default
buffer.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.neighbors.ivf_rabitq.BitplaneIndex` | The index built from the rows. |
| `rows` | `RowFile` | The dataset-order row file. |
| `out_path` | `str, bytes or os.PathLike` | The file to write. |
| `buffer_bytes` | `int, default = 0` | Bytes of the output buffer (at least one row, at most all of them; each halving doubles the passes over the input); 0: a quarter of the host memory available at the call, at least 256 MiB and at most a quarter of the host's memory. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Examples**

```python
>>> import os, tempfile
>>> import numpy as np
>>> from cuvs.neighbors import ivf_rabitq
>>> dataset = np.random.random_sample((10000, 64)).astype(np.float32)
>>> index = ivf_rabitq.build_bitplane(
...     ivf_rabitq.BitplaneIndexParams(n_lists=64), dataset)
>>> with tempfile.TemporaryDirectory() as tmp:
...     path = os.path.join(tmp, "rows.bin")
...     dataset.tofile(path)
...     ordered = os.path.join(tmp, "rows.index.fbin")
...     ivf_rabitq.reorder_rows(
...         index, ivf_rabitq.RowFile(path), ordered)
...     ivf_rabitq.update_rows(index, ivf_rabitq.RowFile(
...         ordered, offset=8, io_mode="pinned", order="index"))
>>> index.rows_order
'index'
```

## row_positions

`@auto_sync_resources`
`@auto_convert_output`

```python
def row_positions(BitplaneIndex index not None, ids, positions=None, resources=None)
```

The index positions of dataset ids: where their rows are in a row file
in the index's order.

``positions[i]`` is the position whose dataset row is ``ids[i]``, or -1
if ``ids[i]`` is not in the index. One pass over the id map (after a
sort of ``ids``).

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.neighbors.ivf_rabitq.BitplaneIndex` |  |
| `ids` | `CUDA array interface compliant int64 vector, shape (n,)` | Dataset ids. |
| `positions` | `Optional CUDA array interface compliant int64 vector, shape (n,): the output, allocated when not given.` |  |
| `resources` | `cuvs.common.Resources, optional` |  |

**Returns**

| Name | Type | Description |
| --- | --- | --- |
| `positions` | `int64 device vector, shape (n,)` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_rabitq
>>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
>>> index = ivf_rabitq.build_bitplane(
...     ivf_rabitq.BitplaneIndexParams(n_lists=64), dataset)
>>> ids = cp.asarray([0, 1, 10000], dtype=cp.int64)
>>> positions = cp.asarray(ivf_rabitq.row_positions(index, ids))
>>> int(positions[2])
-1
```

## save_bitplane

`@auto_sync_resources`

```python
def save_bitplane(filename, BitplaneIndex index not None, resources=None)
```

Saves a bit-plane index to a file. The attached rows are not saved.

An index whose refine levels past ``device_levels`` are not in memory
(some of them read from a level file, or dropped by a failed attach) is
refused before anything is written: attach the level file with every
refine level in ``host_levels`` first.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `filename` | `str, bytes or os.PathLike` | Name of the file. |
| `index` | `cuvs.neighbors.ivf_rabitq.BitplaneIndex` |  |
| `resources` | `cuvs.common.Resources, optional` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_rabitq
>>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
>>> index = ivf_rabitq.build_bitplane(
...     ivf_rabitq.BitplaneIndexParams(n_lists=64), dataset)
>>> ivf_rabitq.save_bitplane("my_bitplane_index.bin", index)
>>> loaded = ivf_rabitq.load_bitplane("my_bitplane_index.bin")
>>> loaded.has_rows
False
>>> ivf_rabitq.update_rows(loaded, dataset)
```

## update_levels

`@auto_sync_resources`

```python
def update_levels(BitplaneIndex index not None, levels, resources=None)
```

Attach a level file: of the refine levels past ``device_levels``, its
``host_levels`` are read from it into pinned host memory and the others
are read from it while searching (see LevelFile).

The file is opened read-only and checked before the index changes: its
header must describe this index (its shape, level schedule and record
layout, and the level-0 codes of sampled positions, which tell the build
apart), and sampled records of every level past ``device_levels`` must
match the header's hashes. The index then drops the levels it held past
``device_levels`` (its pinned levels and an attached level file),
allocates pinned host memory for exactly the ``host_levels`` levels and
reads them into it (if the allocation or the read fails the levels are
dropped, and a search fails until a later attach); the pinned peak is
the larger of the old and the new levels, not their sum. Before each
refine level on the file, a search gathers the records of the level's
undecided pairs from it (and synchronizes its stream to do so). Levels
in device memory stay there. Every placement gives the same answers.

It must not run while a search of the index runs: synchronize the
streams of the index's searches first.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.neighbors.ivf_rabitq.BitplaneIndex` |  |
| `levels` | `LevelFile` |  |
| `resources` | `cuvs.common.Resources, optional` |  |

## update_rows

`@auto_sync_resources`

```python
def update_rows(BitplaneIndex index not None, rows, order=None, resources=None)
```

Attach the rows the exact level of a range search reads.

The rows are the dataset the index was built from, in dataset order or
in the index's order, with the index's dtype: a device array, a host
array the device can access (pinned memory, e.g. from
``cupyx.empty_pinned``), or a RowFile. Arrays are referenced
by the index (not copied) while attached; they replace any rows attached
before. They are checked as a row file's are: the rows the build sampled
must match their hashes at their records in ``order``, so an array in
the other order is rejected (this copies at most 18 rows to the host and
synchronizes; a search does no checks).

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.neighbors.ivf_rabitq.BitplaneIndex` |  |
| `rows` | `CUDA array interface compliant matrix, pinned host array, or` | RowFile |
| `order` | `Optional str` | The order of an array's rows: "dataset" (the default) or "index" (see RowFile); a RowFile has its own. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Examples**

```python
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_rabitq
>>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
>>> params = ivf_rabitq.BitplaneIndexParams(n_lists=64)
>>> index = ivf_rabitq.build_bitplane(params, cp.asnumpy(dataset))
>>> index.has_rows
False
>>> ivf_rabitq.update_rows(index, dataset)
>>> index.has_rows
True
>>> # or from a file of raw rows, read into pinned memory when attached
>>> import os, tempfile
>>> with tempfile.TemporaryDirectory() as tmp:
...     path = os.path.join(tmp, "rows.bin")
...     cp.asnumpy(dataset).tofile(path)
...     ivf_rabitq.update_rows(
...         index, ivf_rabitq.RowFile(path, io_mode="pinned"))
```

## write_level_file

`@auto_sync_resources`

```python
def write_level_file(BitplaneIndex index not None, path, resources=None)
```

Write the refine levels of an index to a level file (see
LevelFile).

Every refine level is written, so the file serves any
``device_levels``. The levels must be in memory (device or pinned host
memory, not on a level file). ``path`` is written as ``path + ".tmp"``,
synced and renamed, so it is either complete or untouched.

**Parameters**

| Name | Type | Description |
| --- | --- | --- |
| `index` | `cuvs.neighbors.ivf_rabitq.BitplaneIndex` |  |
| `path` | `str, bytes or os.PathLike` | The file to write. |
| `resources` | `cuvs.common.Resources, optional` |  |

**Examples**

```python
>>> import os, tempfile
>>> import cupy as cp
>>> from cuvs.neighbors import ivf_rabitq
>>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
>>> params = ivf_rabitq.BitplaneIndexParams(n_lists=64, device_levels=1)
>>> index = ivf_rabitq.build_bitplane(params, dataset)
>>> with tempfile.TemporaryDirectory() as tmp:
...     index_path = os.path.join(tmp, "index.bin")
...     level_path = os.path.join(tmp, "levels.bin")
...     ivf_rabitq.write_level_file(index, level_path)
...     ivf_rabitq.save_bitplane(index_path, index)
...     loaded = ivf_rabitq.load_bitplane(
...         index_path,
...         levels=ivf_rabitq.LevelFile(level_path, host_levels=1))
>>> loaded.host_levels
1
>>> loaded.pinned_bytes > 0
True
```
