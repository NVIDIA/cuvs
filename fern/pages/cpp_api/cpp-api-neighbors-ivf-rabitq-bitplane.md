---
slug: api-reference/cpp-api-neighbors-ivf-rabitq-bitplane
---

# IVF Rabitq Bitplane

_Source header: `cuvs/neighbors/ivf_rabitq_bitplane.hpp`_

## IVF-RaBitQ bit-plane index build parameters

<a id="neighbors-ivf-rabitq-rotation-kind"></a>
### neighbors::ivf_rabitq::rotation_kind

The random rotation applied before quantization.

```cpp
enum class rotation_kind : uint8_t {
  haar = 0,
  fht_kac = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `haar` | `0` |
| `fht_kac` | `1` |

<a id="neighbors-ivf-rabitq-memory-placement"></a>
### neighbors::ivf_rabitq::memory_placement

Where an array of the index lives.

```cpp
enum class memory_placement : uint8_t {
  device = 0,
  host = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `device` | `0` |
| `host` | `1` |

<a id="neighbors-ivf-rabitq-record-layout"></a>
### neighbors::ivf_rabitq::record_layout

The padding of the refine-level records (the levels after the first; see `bitplane_index`).

It trades the memory the records take against how fast a search reads them.

```cpp
enum class record_layout : uint8_t {
  aligned = 0,
  packed = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `aligned` | `0` |
| `packed` | `1` |

<a id="neighbors-ivf-rabitq-factor-dtype"></a>
### neighbors::ivf_rabitq::factor_dtype

Storage type of the level-0 correction factors.

```cpp
enum class factor_dtype : uint8_t {
  float32 = 0,
  float16 = 1
};
```

**Values**

| Name | Value |
| --- | --- |
| `float32` | `0` |
| `float16` | `1` |

<a id="neighbors-ivf-rabitq-bitplane-index-params"></a>
### neighbors::ivf_rabitq::bitplane_index_params

Build parameters of an IVF-RaBitQ bit-plane index (`bitplane_index`).

A bit-plane index stores the RaBitQ codes of `cuvs::preprocessing::quantize::rabitq` (a `bits_per_dim`-bit code per padded dimension of each vector's rotated residual to its IVF list centroid) most significant bits first, split into code levels: level `k` holds the next `level_bits[k]` bits of every dimension, as a bit stream per row. Levels `0..k` together are a valid shorter code (a prefix), and every prefix has its own correction factors. A range search scans level 0 of the probed lists, reads further levels only for the pairs a prefix cannot decide, and reads the vector itself only for the pairs no level decides.

Supported metrics: `L2Expanded` (squared Euclidean distance), `InnerProduct` and `CosineExpanded` (`1 - cos`; vectors are normalized before clustering and quantization; a zero-norm query or vector has no cosine and is never in range, as `range_search.hpp` defines).

An index holds at most 2^31 - 1 rows of at most 4096 dimensions.

See `bitplane_memory` for the memory an index takes.

```cpp
struct bitplane_index_params : cuvs::neighbors::index_params {
  uint32_t n_lists;
  uint32_t bits_per_dim;
  std::vector<uint32_t> level_bits;
  factor_dtype level0_factors;
  record_layout refine_records;
  uint32_t kmeans_n_iters;
  cuvs::cluster::kmeans::kmeans_type kmeans_type;
  uint32_t max_train_points_per_cluster;
  rotation_kind rotation;
  bool fast_quantize;
  uint64_t seed;
  uint32_t device_levels;
  memory_placement id_map;
  int64_t batch_size;
  std::string row_file_path;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `n_lists` | `uint32_t` | The number of inverted lists (clusters), at most `cuvs::util::kMaxIvfNLists`. |
| `bits_per_dim` | `uint32_t` | The number of code bits per dimension, in [1, 8]. |
| `level_bits` | `std::vector<uint32_t>` | The bits of every code level, most significant first; they sum to `bits_per_dim`. Level 0 is the level the search scans: 1, 2 or 4 bits. Later levels: 1 to 4 bits each. Empty: 2-bit levels (e.g. \{2, 2, 2\} for 6 bits; `bits_per_dim` must then be even). A 1-bit level 0 scans the least data per row (for very large indexes); wider first levels decide more pairs at once. |
| `level0_factors` | [`factor_dtype`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-factor-dtype) | Storage type of the level-0 factors (the ones every scanned row reads). |
| `refine_records` | [`record_layout`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-record-layout) | The padding of the refine levels' records (see `record_layout`; `bitplane_index` gives the memory each layout takes and the speed it buys with refine levels in pinned host memory). |
| `kmeans_n_iters` | `uint32_t` | The number of iterations searching for k-means centers. |
| `kmeans_type` | [`cuvs::cluster::kmeans::kmeans_type`](/api-reference/cpp-api-neighbors-common#cluster-kmeans-kmeans-type) | The k-means that trains the list centers: balanced (`KMeansBalanced`, the default: cuVS's balanced k-means) or Lloyd's (`KMeans`: standard k-means, whose centers follow the data's clusters: random initial centers from the training sample, at most `kmeans_n_iters` iterations, squared L2 distances for every metric, rows normalized for cosine; rows are then assigned to their nearest center in L2).<br /><br />A search scans level 0 of every list it probes, so its work grows with the sizes of those lists: check the list sizes (`list_sizes()`) of a large index. |
| `max_train_points_per_cluster` | `uint32_t` | The number of data vectors per cluster used to train the k-means centers (at least 1). |
| `rotation` | [`rotation_kind`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-rotation-kind) | The random rotation applied before quantization. |
| `fast_quantize` | `bool` | Quantize every vector with one pre-estimated scaling factor (faster build). When false, each vector's code is found by a rescale search, which gives slightly tighter codes. See `cuvs::preprocessing::quantize::rabitq::params::use_fast`. |
| `seed` | `uint64_t` | Seed of the random rotation. The rotation is stored in the index, so searches do not depend on the GPU; a rebuild from the same data and seed can differ, though, on another GPU type (the Gaussian draw depends on the launch geometry) and in the last bits of the k-means centers (which accumulate with atomics). |
| `device_levels` | `uint32_t` | The number of leading code levels (and their factors) kept in device memory; 0 keeps every level there. Level 0 is always in device memory. The other levels and their factors go to pinned host memory, which the refine levels read through unified addressing: they read only the rows of the pairs a level leaves undecided, a small share of the scanned rows. |
| `id_map` | [`memory_placement`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-memory-placement) | Placement of the position -&gt; dataset index map (4 bytes per row). On the host, a search reads it, one 4-byte PCIe read each, for the pairs it returns, once for every pair that reaches the exact level (to find its row; with a row file, before the rows are gathered), and, with a sample filter, for the pairs level 0 does not reject. |
| `batch_size` | `int64_t` | The number of rows encoded per batch. The dataset is read in order, batch by batch (a host dataset through two pinned staging buffers), and each batch's codes are written to their list positions. A batch needs about `batch_size * (9 * padded_dim + 2 * dim * sizeof(T) + 64)` bytes of device memory (two fp32 rows and one code byte per dimension, the staged rows, per-row scratch), on top of the index and the k-means trainset (`max_train_points_per_cluster * n_lists * dim * 4` bytes, freed before the index is allocated). Nothing else the build keeps in device memory grows with `n_rows`: the labels of the rows (4 bytes per row) are kept in pinned host memory, and the dataset is read two times (three with fp16 level-0 factors). |
| `row_file_path` | `std::string` | When not empty, the build also writes the dataset to this file in the index's order (`row_order::index`): a cuvs-bench binary file (`.fbin` for float rows, `.f16bin` / `.hbin` for half rows) with a header of two `uint32` (rows, dim), whose row `p` is the dataset row at position `p` (so ids and ground truth computed from it are positions, not dataset ids). Attach it with `row_file{path, 8, io_mode, row_order::index}`. A device dataset is gathered on the device; a host dataset is read in order, as `reorder_rows` reads its input, with its default buffer (a quarter of the available host memory, taken before the index's arrays are allocated, so that refine levels in pinned host memory do not shrink it). The file is written before the index's arrays are allocated, so a build that fails after that leaves the complete file. It is written as `path + ".tmp"`, synced and renamed, so `path` is either complete or untouched.<br /><br />Do not name the dataset's own file: the write would replace it. A host build refuses a `path` (or `path + ".tmp"`) that is the file its dataset is mapped from (same device and inode, read from `/proc/self/maps`); a device build cannot tell where its dataset came from. |

## IVF-RaBitQ range search parameters

<a id="neighbors-ivf-rabitq-scan-kernel"></a>
### neighbors::ivf_rabitq::scan_kernel

The kernel of the level-0 scan of a range search.

```cpp
enum class scan_kernel : uint8_t {
  automatic = 0,
  dp4a = 1,
  mma = 2
};
```

**Values**

| Name | Value |
| --- | --- |
| `automatic` | `0` |
| `dp4a` | `1` |
| `mma` | `2` |

<a id="neighbors-ivf-rabitq-range-search-params"></a>
### neighbors::ivf_rabitq::range_search_params

Search parameters of `ivf_rabitq::range_search`.

Every (query, row) pair of a probed list is decided in code levels: a scan of level 0, one refine level per further level for the pairs still undecided, then an exact comparison with the row (see `bitplane_index::update_rows`) for the pairs no code level decides. A search uses `L = n_levels` code levels. At each one, a pair whose estimate misses the radius by more than its error bound is out of range, and one whose estimate is within the radius by more than the bound is in range. With a Haar rotation, the bound of a level fails for a given pair with probability at most `failure_probability / L` per decision side (see `helpers::range_failure_probability`; it is an upper bound because the bound drops the factor sqrt(1 - &lt;o, q&gt;^2)). The probability is over the rotation drawn at build time: for a given index, the pairs whose bounds fail are fixed and may be correlated.

With `exact = true` (or `select = range_select::best`), every pair accepted by a code level is also compared with its row: every returned pair is then in range by the exact rule (an fp32 pass with a rigorous rounding margin, fp64 near the radius), and only the pairs a code level rejects remain subject to `failure_probability`. The returned distances are fp32 values computed from the stored rows (fp64 ones for the pairs within the fp32 margin of the radius). Without `exact`, the distances of pairs accepted by a code level are the code estimates.

```cpp
struct range_search_params : cuvs::neighbors::search_params {
  double failure_probability;
  bool exact;
  float eta;
  int64_t band_capacity;
  int64_t max_batch;
  int64_t capacity_hint;
  scan_kernel kernel;
  uint32_t scan_group_size;
  int64_t max_k;
  cuvs::neighbors::range_select select;
  bool exact_totals;
  bool exact_regroup;
  raft::device_vector_view<int64_t, int64_t> total_neighbors;
  raft::device_vector_view<cuvs::neighbors::range_status, int64_t> query_status;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `failure_probability` | `double` | Probability, over the rotation, that a code level decides a given pair on the wrong side of the radius, per decision side; split evenly over the `L` code levels of the search. |
| `exact` | `bool` | Compare every pair accepted by a code level with its row (see above). |
| `eta` | `float` | Decision band, in the score units of the metric (those of the radius: the inner product, the cosine distance or the squared distance), at least 0 and finite. With the score s of a pair (larger = closer: the inner product, 1 - the cosine distance, minus the squared distance) and the threshold t of the radius, a code level decides a pair in range when its lower bound is at least t - eta and out of range when its upper bound is below t + eta; a pair that meets both (possible only for eta &gt; 0) is decided by the level's estimate against t. So, subject to `failure_probability`, every returned pair has s &gt;= t - eta and every pair of a probed list that is not returned has s &lt; t + eta, and fewer pairs reach the later levels and the rows: the pairs left undecided shrink as eta grows, and with eta more than every pair's half-width of its last code level's bounds (up to the inward rounding of t - eta and t + eta), none needs its row.<br /><br />The lists are probed as with eta = 0 (the probe rule and its calibrated margins are against t), and the exact comparison with the rows (`exact`, `range_select::best`) stays exact: with it, every returned pair has s &gt;= t, and eta moves both code-level decisions, so pairs within eta below t can be accepted by a code level and then read and rejected at their rows, and pairs within eta above t can be rejected by a code level without a read. The default, 0, decides every pair as before. |
| `band_capacity` | `int64_t` | Capacity, per query and per buffer, of the buffers of undecided pairs between the levels, at most 2^30. Each of the (at most three) buffers takes 8 bytes per pair, i.e. `24 * band_capacity` bytes per query of a batch; only their per-query counters are initialized. 0 (the default) gives each query of a full batch (`max_batch` queries, at most the call's) an equal share of a quarter of the free workspace, between 2^14 and 2^20 pairs: with 8 GiB free (the default workspace of a 32 GiB GPU), 87381 for batches of 1024 queries, 699050 for 128 and 2^20 for 85 or fewer. A full batch then fits; when the free workspace cannot hold one at 2^14 pairs per query, the call is searched in smaller batches. When the buffers cannot be allocated (the device has less memory than the workspace limit allows), the share is halved, down to 2^14 pairs, and then the batches, at the cost of more `incomplete` queries. An explicit `band_capacity` is used as given (the batches are as large as a quarter of the free workspace holds).<br /><br />A query whose pairs overflow one of its buffers is reported `range_status::incomplete` and its row is not written; the counters keep counting past the capacity, and the owning form searches such queries again with the capacity they need. |
| `max_batch` | `int64_t` | The most queries planned and scanned at once (0: automatic). A call is split into batches; the answer does not depend on the batch size. Smaller batches take less workspace: the band buffers (`24 * band_capacity` bytes per query, with an explicit `band_capacity`) and the probe plan (about `12 * ceil(batch / group) * (n_rows / 128 + n_lists) + 8 * batch * n_lists` bytes, with `group` the work group of the lists probed by the most queries: 32 for a batch of more than 16 queries with the automatic kernel; see `bitplane_memory`).<br /><br />With `exact_regroup`, rows in device memory, `range_select::any` and no cap (`max_k` 0), a batch of at least 64 queries also sets up a regroup of the pairs of its exact level by row, so that the pairs of one row are decided close together and their row is read from the L2 cache: `8 * band_capacity` bytes per query of the batch when the index has no refine levels (with refine levels the regroup takes a buffer they have consumed), and 16 bytes per 512 rows of the index (see `bitplane_memory`). The device takes it only when the exact level's pairs read enough rows (below that, the regroup costs more than it saves), with no host synchronization. The answer is the same either way; a batch whose regroup cannot be allocated or launched (it is one cooperative kernel launch), and a call on a stream being captured into a CUDA graph, read the exact level's pairs query by query. |
| `capacity_hint` | `int64_t` | Pairs to reserve for the first round of the owning form (0: 65536 per query, at most what one call can stage with its output slots: the free workspace, less 25 bytes per query and 3088, over 52 bytes per pair, 76 with `range_select::best`); the rows past it are searched again with their exact counts. The owning form's workspace: see "Owning output" in `cuvs/neighbors/range_search.hpp`. |
| `kernel` | [`scan_kernel`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-scan-kernel) | The kernel of the level-0 scan (a tuning knob for benchmarks; every choice returns the same answer). An explicit kernel scans every list with it. |
| `scan_group_size` | `uint32_t` | Queries per work group of the level-0 scan (0: chosen per list with `scan_kernel::automatic`, from the batch size otherwise): 1, 2, 4 or 8 for `scan_kernel::dp4a`; 16, 32 or 64 for `scan_kernel::mma`. An explicit group applies to every list. |
| `max_k` | `int64_t` | At most `max_k` pairs per query (0, the default: no cap). See "Result cap" in `cuvs/neighbors/range_search.hpp`: a query with more pairs gets a row of `max_k` of them (see `select`) and the status `range_status::truncated`. |
| `select` | [`cuvs::neighbors::range_select`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-select) | Which pairs a capped row holds (see `cuvs::neighbors::range_select`): any `max_k` (the<br />default), or the `max_k` best, sorted from the best (every row is then sorted that way, also without a cap). The best are ranked by exact distances: with `best`, the returned pairs are compared with their rows, as with `exact` (they are in range by the exact rule). Under a cap, with refine levels (an index of one code level reads the rows of every accepted pair), the code levels also refine the pairs they accept, and before the exact level a query keeps only the pairs that can rank among its `max_k` best: B is the `max_k`-th largest lower bound of its accepted pairs (in score form, larger is better), and a pair whose upper bound is below B, by more than the exact level's rounding, is pruned. It takes no row read (nor a row from a file) and is not staged. Pruning trusts the code levels' bounds as their in-range decisions do (`failure_probability`), and `exact` does not cover it: a pruned pair is never compared with its row. A failed bound can change which pairs rank among the best: a pair among the `max_k` whose lower bound fails (still in range) can push a pruned pair out, and a pruned pair's own upper bound can fail. So the probability of a wrong best row grows with the pairs a query holds before the exact level (each with its bounds' `failure_probability`), not with `max_k`. A query whose pruning dropped one of its best pairs outright (fewer pairs pass than its row) is reported `range_status::incomplete` (its row is not written), and the owning form searches it again without pruning. Every row is ranked by exact distances only without a cap, or with an index of one code level. A pruned accepted pair is counted as in range; see `exact_totals` for the others. Without a cap every pair is decided at its row, and the counts are exact. |
| `exact_totals` | `bool` | With `max_k > 0` and `range_select::any`: decide every candidate of a query, so that its count (`total_neighbors`) is exact. When false (the default), a query that holds `max_k` decided pairs after a code level stops there: its undecided candidates take no refine-level reads, no exact level and no file rows, its row is still `max_k` in-range pairs, and its count is a lower bound (at least `max_k`), reported `truncated`; it is not `incomplete` either, whatever its candidate buffers lost (a caller-owned row of such a query that does not fit the capacity, e.g. every row of a count-only call, is `overflow` with the same lower-bound count; its row size, `max_k`, is exact). Exact counts cost the reads the cap saves. In exact mode every accepted pair is decided at its row, so only the output is saved.<br /><br />With `range_select::best` under a cap: true prunes only accepted pairs before the exact level (the undecided pairs that cannot rank among the best are still decided at their rows, so the counts are exact). When false (the default), undecided pairs are pruned too: a query that loses one has a lower-bound count (at least `max_k`) and is `truncated`. A query whose candidate buffers lost pairs is `incomplete` either way (they may be among its best). |
| `exact_regroup` | `bool` | Regroup the exact level's pairs by row (see `max_batch`), so that the pairs of one row are decided close together and their row is read from the L2 cache. Off (the default): a search takes the plain exact level, with no regroup launch and no regroup workspace (the workspace estimate's `regroup_bytes` is 0). On, it applies where `max_batch` describes (rows in device memory, `range_select::any`, no cap, batches of at least 64 queries, a stream not being captured), as one cooperative kernel launch per batch whose device decides whether the batch's exact level reads enough rows to regroup them. Enable it when one search at a time runs on the device with batches of at least 64 queries: it pays at large radii (1.045-1.18x faster at about 10,000 neighbors per query with batches of 128 and 1,024 queries on deep-10M and wiki_all-10M; not measured with batches of 64). When several searches share the device on other streams, it may cost about 1-2% at small radii (10 neighbors per query, four concurrent searches; within the noise of that measurement), possibly because its cooperative launch needs room for every block on the device at once. The answer is the same either way. |
| `total_neighbors` | `raft::device_vector_view<int64_t, int64_t>` | Optional output (empty, the default: none): the number of in-range pairs of every query [n_queries], on the device (a lower bound for `incomplete` queries, which may vary between runs, and for truncated ones without `exact_totals`). The view must outlive the call; both the caller-owned and the owning forms fill it. |
| `query_status` | [`raft::device_vector_view<cuvs::neighbors::range_status, int64_t>`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-status) | Optional output of the owning form (empty, the default: none): the status of every query [n_queries], on the device: `complete`, or `truncated` under a cap (see "Owning output" in `cuvs/neighbors/range_search.hpp`; without `exact_totals`, a truncated query's count may be exactly `max_k`). The view must outlive the call. The caller-owned form takes its statuses as an argument, and rejects this field. |

## IVF-RaBitQ bit-plane index

<a id="neighbors-ivf-rabitq-io-mode"></a>
### neighbors::ivf_rabitq::io_mode

How a search reads data that is not in device memory: the exact level's rows attached from a file (`row_file`), and the refine levels read from a level file (`level_file`, with `buffered` or `direct`; its `host_levels` are read into pinned host memory as `pinned` reads a row file).

The modes trade RAM for latency and its predictability. `pinned` holds the whole data in pinned RAM, and a search takes as long cold as warm. `buffered` holds what the page cache keeps (reclaimable, shared with every other process): rows that repeated or overlapping queries need again come from RAM, so a warm cache is much faster than a cold one, and every row read costs one more copy, from the page cache to the staging buffer. `direct` holds nothing: every row comes from the drive, cold or warm. A measurement of `buffered` is cold or warm and should say which (drop the page cache before a cold run); `direct` is the drive's worst case. Every mode gives the same answers. With `buffered`, every reader thread reads through a descriptor of its own: a file is open up to `io_threads` more times while it is attached (fewer when the process is near its limit of open descriptors, `RLIMIT_NOFILE`, and none with one thread; see `cuvs::util::file_record_reader`).

```cpp
enum class io_mode : uint8_t {
  pinned = 0,
  buffered = 1,
  direct = 2
};
```

**Values**

| Name | Value | Description |
| --- | --- | --- |
| `pinned` | `0` | the data is in pinned host memory owned by the index, which the kernels read through unified addressing (one PCIe read per element accessed). A file is read into it when it is attached, with `O_DIRECT` where the file system supports it (so that it does not fill the page cache); a search reads nothing from the file. |
| `buffered` | `1` | a search reads the rows (or records) it needs from the file through the page cache, without readahead (`POSIX_FADV_RANDOM`: a read reads only its pages, the same device bytes as `direct`), on the reader team, into pinned staging buffers. |
| `direct` | `2` | as `buffered`, but the reads bypass the page cache (`O_DIRECT`, where the file system supports it; buffered reads otherwise). |

<a id="neighbors-ivf-rabitq-row-order"></a>
### neighbors::ivf_rabitq::row_order

The order of the rows attached to an index for its exact level.

Both orders give the same answers. The positions go list by list, so in the index's order the rows of a list are contiguous, and the rows a batch takes from a list share pages and coalesce into fewer reads: with rows much smaller than a page on file, this cuts the exact level's reads. `build` writes an index-ordered file (`bitplane_index_params::row_file_path`), and `reorder_rows` writes one from a dataset-order file; `row_positions` finds the rows of dataset ids in it.

```cpp
enum class row_order : uint8_t {
  dataset = 0,
  index = 1
};
```

**Values**

| Name | Value | Description |
| --- | --- | --- |
| `dataset` | `0` | row `i` is the dataset's row `i`, in the order the index was built from. |
| `index` | `1` | row `p` is the row at the index's position `p` (`indices()[p]` in the dataset). |

<a id="neighbors-ivf-rabitq-row-file"></a>
### neighbors::ivf_rabitq::row_file

A file holding the rows of a bit-plane index, for its exact level (see `bitplane_index::update_rows`).

The file holds the dataset rows the index was built from, raw, row-major, `dim` elements of the index's row type per row, in build order or in the index's order (`order`): `size() * dim()` contiguous elements from byte `offset` on. The file may hold other data before and after them, so an index built from a range of rows of a larger file reads them in place: for rows `[r0, r0 + n)` of a cuvs-bench `.fbin` / `.f16bin` / `.hbin` file, `offset` is `cuvs::util::read_bin_file_header(path, sizeof(T)).data_offset + r0 * dim * sizeof(T)`. The build's row fingerprint catches most wrong offsets (see `bitplane_index::update_rows`).

```cpp
struct row_file {
  std::string path;
  uint64_t offset;
  ivf_rabitq::io_mode io_mode;
  row_order order;
  uint32_t io_threads;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `path` | `std::string` | The file; opened when attached, and never written into a serialized index. |
| `offset` | `uint64_t` | Byte offset of the first row (a multiple of the element size). |
| `io_mode` | [`ivf_rabitq::io_mode`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-io-mode) | How the rows are read (see `io_mode`): through the page cache by default. |
| `order` | [`row_order`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-row-order) | The order of the rows in the file (see `row_order`). |
| `io_threads` | `uint32_t` | The most threads that read the rows of one search call, each with one read in flight (with `io_mode::pinned`: the rows of the attach): the searching thread and `io_threads - 1` threads of the row file's reader, started on its first gather of several reads and kept with it (with `io_mode::pinned`, only during the attach). Concurrent searches share the reader's threads. 0 (the default) picks `cuvs::util::file_record_reader::default_io_threads()`: four times the hardware threads, between 16 and 64 (an NVMe drive reaches its rate of small random reads only with many in flight). |

<a id="neighbors-ivf-rabitq-level-file"></a>
### neighbors::ivf_rabitq::level_file

A file holding the refine levels of a bit-plane index (see `write_level_file` and `bitplane_index::update_levels`).

The file holds every refine level (levels 1, 2, ...) of one index, byte for byte the records the index keeps in memory (see `bitplane_index_params::refine_records`): a 4 KiB header, then each level's array in level order (whole 4 KiB blocks of records, in position order). No record straddles a block, so a refine level reads one 4 KiB page for each record it needs.

The levels are placed in level order: levels [0, `device_levels`) in device memory, the next `host_levels` in pinned host memory (read from the file when it is attached), and the rest read from the file while searching. A level file is a capacity option, not a speed option: use it when the refine levels do not fit in host RAM. Refine-level reads are not pruned, so a search reads far more from the drive. It frees the pinned host memory of the levels it serves. `host_levels` makes it a middle tier: the leading refine levels stay in pinned host memory and only the later ones, which see fewer pairs, are read from the drive.

Building and loading: the build keeps every level in memory, the levels past `device_levels` in pinned host memory (`bitplane_memory` estimates them: at a billion rows of 96 dimensions with levels \{2,2,2\}, the two refine levels take 2 x 64 GB with aligned records, 2 x 48 GB packed), so the build host must be able to pin them. Write the level file there (`write_level_file`) and the index (`serialize`); a search host that cannot pin the levels loads the index with `deserialize(res, path, &index, device_levels, id_map, level_file{...})`, which allocates only its `host_levels`.

```cpp
struct level_file {
  std::string path;
  ivf_rabitq::io_mode io_mode;
  uint32_t io_threads;
  uint32_t host_levels;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `path` | `std::string` | The file; opened when attached, and never written into a serialized index. |
| `io_mode` | [`ivf_rabitq::io_mode`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-io-mode) | How the levels on the file are read while searching (see `io_mode`): `buffered` (the default) or `direct`. The levels kept in pinned host memory are given by `host_levels`. |
| `io_threads` | `uint32_t` | The most threads that read the records of one refine level of a search, each with one read in flight: the searching thread and `io_threads - 1` threads of the level file's reader, started on its first gather of several reads and kept with it, and shared by concurrent searches; also the threads that read the `host_levels` when the file is attached. 0 (the default) picks `cuvs::util::file_record_reader::default_io_threads()`. |
| `host_levels` | `uint32_t` | The number of refine levels after `device_levels` kept in pinned host memory, in [0, n_levels - device_levels]: they are read from the file into it when it is attached (once, in one pass with `O_DIRECT` where the file system supports it, so that they do not fill the page cache), and the levels after them are read from the file while searching, by `io_mode`. 0 (the default) reads every refine level from the file while searching; `n_levels - device_levels` keeps every refine level in pinned host memory, and the file is closed once they are read. |

<a id="neighbors-ivf-rabitq-row-sample"></a>
### neighbors::ivf_rabitq::row_sample

A row of the build dataset that the index checks attached rows (a row file or a view) against (see `bitplane_index::row_fingerprint`).

```cpp
struct row_sample {
  int64_t id;
  int64_t position;
  uint64_t hash;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `id` | `int64_t` | The row's dataset id: its record in a file in `row_order::dataset`. |
| `position` | `int64_t` | The row's index position: its record in a file in `row_order::index`. |
| `hash` | `uint64_t` | The 64-bit FNV-1a hash of the row's bytes. |

<a id="neighbors-ivf-rabitq-bitplane-index"></a>
### neighbors::ivf_rabitq::bitplane_index

An IVF-RaBitQ index with its codes stored as most-significant-first code levels.

Rows are stored list by list ("positions"): the rows of list `l` occupy positions `[list_offsets()[l], list_offsets()[l + 1])`, and `indices()` maps a position to the row's index in the dataset. Code levels and factors are in position order.

Level 0, the level every scanned row reads, stores its codes as rows of `level_row_bytes(0)` bytes and its factors apart. Every later level (a refine level, read only for the pairs the levels before it leave undecided) stores one record per row, of `level_record_bytes(k)` bytes: the level's codes (`level_row_bytes(k)` bytes), then its four fp32 factors at the next multiple of 16 bytes, then zero padding to a multiple of 32 bytes (`record_layout::aligned`, the sector the device reads, so that a record starts one) or of 16 bytes (`record_layout::packed`, see `refine_record_layout`). Records are packed whole into 4 KiB blocks (none straddles a block; the tail of a block is zero), so that a refine-level pair reads its record in one request wherever the level is kept (one page of a file); the byte offset of every row is `level_row_offset(k, pos)`.

The padding of `aligned` records costs memory: with 2-bit levels and 128 padded dimensions (65 to 128 dimensions) a record takes 64 bytes for 48 bytes of codes and factors (+33%: 10^9 rows with two refine levels take 128 GB instead of 96 GB; 96.4 GB with `packed` records). In exchange, with refine levels in pinned host memory, `aligned` records are the fastest to search and `packed` ones slightly slower. See `bitplane_memory` for the memory of an index.

The index owns its arrays, in device memory and in pinned host memory (see `memory_placement`): it may outlive the resources it was built or loaded with, and be searched with others. Its device arrays are freed on the stream they were allocated on, so a stream set on those resources must outlive the index.

The index does not own the rows its exact level reads: they are attached with `update_rows` (the device-memory build attaches its dataset, as CAGRA keeps its dataset), must outlive every search, and are not serialized; the rows of a row file of `io_mode::pinned` are read into pinned memory the index owns. `update_rows` must not run while the index is searched.

```cpp
template <typename T, typename IdxT>
struct bitplane_index : cuvs::neighbors::index {
  using id_map_type;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `id_map_type` | `using` | The element type of the id map (`indices()`): a dataset index, below 2^31 (an index holds at most 2^31 - 1 rows), in 4 bytes per row. Searches return `IdxT` indices. |

<a id="id-map-type"></a>
### id_map_type

The element type of the id map (`indices()`): a dataset index, below 2^31 (an index holds at

```cpp
using id_map_type = uint32_t;
```

<a id="neighbors-ivf-rabitq-bitplane-index-bitplane-index"></a>
### neighbors::ivf_rabitq::bitplane_index::bitplane_index

Construct an empty index.

```cpp
explicit bitplane_index(raft::resources const& res);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |

**Returns**

`explicit`

**Additional overload:** `neighbors::ivf_rabitq::bitplane_index::bitplane_index`

Construct an index of the given shape, its arrays allocated but not filled.

```cpp
bitplane_index(raft::resources const& res,
cuvs::distance::DistanceType metric,
int64_t n_rows,
uint32_t dim,
uint32_t n_lists,
const std::vector<uint32_t>& level_bits,
rotation_kind rotation,
factor_dtype level0_factors  = factor_dtype::float32,
uint32_t device_levels       = 0,
memory_placement id_map      = memory_placement::device,
record_layout refine_records = record_layout::aligned,
bool allocate_host_levels    = true);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `metric` | in | [`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype) | distance metric |
| `n_rows` | in | `int64_t` | number of rows |
| `dim` | in | `uint32_t` | dimensionality of the rows |
| `n_lists` | in | `uint32_t` | number of IVF lists |
| `level_bits` | in | `const std::vector<uint32_t>&` | the bits of every code level (see `bitplane_index_params`) |
| `rotation` | in | [`rotation_kind`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-rotation-kind) | the random rotation |
| `level0_factors` | in | [`factor_dtype`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-factor-dtype) | storage type of the level-0 factors<br />Default: `factor_dtype::float32`. |
| `device_levels` | in | `uint32_t` | the number of leading levels in device memory (0: every level)<br />Default: `0`. |
| `id_map` | in | [`memory_placement`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-memory-placement) | placement of the position -&gt; dataset index map<br />Default: `memory_placement::device`. |
| `refine_records` | in | [`record_layout`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-record-layout) | the padding of the refine levels' records<br />Default: `record_layout::aligned`. |
| `allocate_host_levels` | in | `bool` | false: the levels past `device_levels` get no pinned host memory (attach them from a level file with `update_levels` before a search; `deserialize` with a level file does so)<br />Default: `true`. |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-bitplane-index-metric"></a>
### neighbors::ivf_rabitq::bitplane_index::metric

Distance metric.

```cpp
[[nodiscard]] auto metric() const noexcept -> cuvs::distance::DistanceType;
```

**Returns**

[`cuvs::distance::DistanceType`](/api-reference/cpp-api-distance-distance#distance-distancetype)

<a id="neighbors-ivf-rabitq-bitplane-index-size"></a>
### neighbors::ivf_rabitq::bitplane_index::size

Number of indexed rows.

```cpp
[[nodiscard]] auto size() const noexcept -> IdxT;
```

**Returns**

`IdxT`

<a id="neighbors-ivf-rabitq-bitplane-index-dim"></a>
### neighbors::ivf_rabitq::bitplane_index::dim

Dimensionality of the rows.

```cpp
[[nodiscard]] auto dim() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-padded-dim"></a>
### neighbors::ivf_rabitq::bitplane_index::padded_dim

Dimensionality of the codes: `dim` rounded up to a multiple of 64.

```cpp
[[nodiscard]] auto padded_dim() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-n-lists"></a>
### neighbors::ivf_rabitq::bitplane_index::n_lists

Number of IVF lists.

```cpp
[[nodiscard]] auto n_lists() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-bits-per-dim"></a>
### neighbors::ivf_rabitq::bitplane_index::bits_per_dim

Code bits per dimension (the sum of `level_bits()`).

```cpp
[[nodiscard]] auto bits_per_dim() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-level-bits"></a>
### neighbors::ivf_rabitq::bitplane_index::level_bits

The bits of every code level, most significant first.

```cpp
[[nodiscard]] auto level_bits() const noexcept -> const std::vector<uint32_t>&;
```

**Returns**

`const std::vector<uint32_t>&`

<a id="neighbors-ivf-rabitq-bitplane-index-n-levels"></a>
### neighbors::ivf_rabitq::bitplane_index::n_levels

Number of code levels.

```cpp
[[nodiscard]] auto n_levels() const noexcept -> uint32_t;
```

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-level-row-bytes"></a>
### neighbors::ivf_rabitq::bitplane_index::level_row_bytes

Bytes of the codes of one row of level `k` (`padded_dim * level_bits()[k] / 8`).

```cpp
[[nodiscard]] auto level_row_bytes(uint32_t k) const noexcept -> uint64_t;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `k` |  | `uint32_t` |  |

**Returns**

`uint64_t`

<a id="neighbors-ivf-rabitq-bitplane-index-level-record-bytes"></a>
### neighbors::ivf_rabitq::bitplane_index::level_record_bytes

Bytes between consecutive rows of level `k` within a 4 KiB block.

```cpp
[[nodiscard]] auto level_record_bytes(uint32_t k) const noexcept -> uint32_t;
```

`level_row_bytes(0)` for level 0, the record size for a later level (the level's codes, then 16 bytes of factors at the next multiple of 16 bytes, rounded up to a multiple of 32, or of 16 with `record_layout::packed`).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `k` | in | `uint32_t` | the level, below `n_levels()` |

**Returns**

`uint32_t`

the row stride of the level in bytes

<a id="neighbors-ivf-rabitq-bitplane-index-level-row-offset"></a>
### neighbors::ivf_rabitq::bitplane_index::level_row_offset

Byte offset of position `pos` in the array of level `k` (see `level_data`).

```cpp
[[nodiscard]] auto level_row_offset(uint32_t k, int64_t pos) const noexcept -> int64_t;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `k` | in | `uint32_t` | the level, below `n_levels()` |
| `pos` | in | `int64_t` | the position, below `size()` |

**Returns**

`int64_t`

the offset of the row's codes (and, for a refine level, its record) in bytes

<a id="neighbors-ivf-rabitq-bitplane-index-level-bytes"></a>
### neighbors::ivf_rabitq::bitplane_index::level_bytes

Bytes of the array of level `k`.

```cpp
[[nodiscard]] auto level_bytes(uint32_t k) const noexcept -> int64_t;
```

`size() * level_row_bytes(0)` for level 0, whole 4 KiB blocks of records for a later level.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `k` | in | `uint32_t` | the level, below `n_levels()` |

**Returns**

`int64_t`

the size of the level's array in bytes

<a id="neighbors-ivf-rabitq-bitplane-index-rotation"></a>
### neighbors::ivf_rabitq::bitplane_index::rotation

The random rotation.

```cpp
[[nodiscard]] auto rotation() const noexcept -> rotation_kind;
```

**Returns**

[`rotation_kind`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-rotation-kind)

<a id="neighbors-ivf-rabitq-bitplane-index-level0-factor-dtype"></a>
### neighbors::ivf_rabitq::bitplane_index::level0_factor_dtype

Storage type of the level-0 factors.

```cpp
[[nodiscard]] auto level0_factor_dtype() const noexcept -> factor_dtype;
```

**Returns**

[`factor_dtype`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-factor-dtype)

<a id="neighbors-ivf-rabitq-bitplane-index-device-levels"></a>
### neighbors::ivf_rabitq::bitplane_index::device_levels

The number of leading levels kept in device memory (the next `host_levels()` are in pinned host

```cpp
[[nodiscard]] auto device_levels() const noexcept -> uint32_t;
```

memory, and the others on the attached level file).

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-host-levels"></a>
### neighbors::ivf_rabitq::bitplane_index::host_levels

The number of refine levels after `device_levels()` in pinned host memory: all of them as built

```cpp
[[nodiscard]] auto host_levels() const noexcept -> uint32_t;
```

or loaded without a level file, the attached level file's `host_levels` with one (the levels after them are read from the file), and 0 before an index loaded without them is attached or after a failed attach.

**Returns**

`uint32_t`

<a id="neighbors-ivf-rabitq-bitplane-index-id-map-placement"></a>
### neighbors::ivf_rabitq::bitplane_index::id_map_placement

Placement of the position -&gt; dataset index map.

```cpp
[[nodiscard]] auto id_map_placement() const noexcept -> memory_placement;
```

**Returns**

[`memory_placement`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-memory-placement)

<a id="neighbors-ivf-rabitq-bitplane-index-refine-record-layout"></a>
### neighbors::ivf_rabitq::bitplane_index::refine_record_layout

The padding of the refine levels' records.

```cpp
[[nodiscard]] auto refine_record_layout() const noexcept -> record_layout;
```

**Returns**

[`record_layout`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-record-layout)

<a id="neighbors-ivf-rabitq-bitplane-index-level-data"></a>
### neighbors::ivf_rabitq::bitplane_index::level_data

Device-accessible pointer to the array of level `k` (`level_bytes(k)` bytes).

```cpp
[[nodiscard]] auto level_data(uint32_t k) const noexcept -> const uint8_t*;
```

Null for a level read from a level file (`k >= device_levels() + host_levels()` with a level file attached) or not attached yet (`allocate_host_levels = false`, or a failed attach).

Level 0's codes [n_rows, level_row_bytes(0)], or a later level's records. The row at position `pos` starts at byte `level_row_offset(k, pos)`; a record holds the level's codes, then its factors. The codes of a row: dimension `d` at bits `[d b, d b + b)` of the row's little-endian bit stream (`b` the level's bits). The level holds bits `[B - P_k, B - P_k + b)` of every `B`-bit code, with `P_k` the bits of levels `0..k`. Level `k`'s code is the prefix of levels `0..k`; its factors are `(f_rescale, f_add, f_error, f_rescale * \|y\|)` in the score form of the metric (see the developer notes of the implementation).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `k` |  | `uint32_t` |  |

**Returns**

`const uint8_t*`

<a id="neighbors-ivf-rabitq-bitplane-index-level0-factor-data"></a>
### neighbors::ivf_rabitq::bitplane_index::level0_factor_data

Device pointer to the fp32 factors of level 0 [n_rows, 4].

```cpp
[[nodiscard]] auto level0_factor_data() const noexcept -> const float*;
```

Null with fp16 level-0 factors. The factors of later levels are in their records (see `level_data`).

**Returns**

`const float*`

<a id="neighbors-ivf-rabitq-bitplane-index-level0-factors-half"></a>
### neighbors::ivf_rabitq::bitplane_index::level0_factors_half

fp16 level-0 factors [n_rows, 4] (empty unless `level0_factor_dtype()` is float16).

```cpp
[[nodiscard]] auto level0_factors_half() const noexcept
-> raft::device_matrix_view<const half, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<const half, int64_t, raft::row_major>`

<a id="neighbors-ivf-rabitq-bitplane-index-level0-factor-scales"></a>
### neighbors::ivf_rabitq::bitplane_index::level0_factor_scales

Per-list scales of the fp16 level-0 factors [n_lists, 4].

```cpp
[[nodiscard]] auto level0_factor_scales() const noexcept
-> raft::device_matrix_view<const float, int64_t, raft::row_major>;
```

A stored value times its list's scale is the factor (empty unless `level0_factor_dtype()` is float16).

**Returns**

`raft::device_matrix_view<const float, int64_t, raft::row_major>`

<a id="neighbors-ivf-rabitq-bitplane-index-codes"></a>
### neighbors::ivf_rabitq::bitplane_index::codes

The arrays of the levels in device memory.

```cpp
[[nodiscard]] auto codes() const noexcept -> raft::device_vector_view<const uint8_t, int64_t>;
```

The records of the refine levels there in level order (each `level_bytes(k)`, a multiple of 4 KiB), then level 0's codes.

**Returns**

`raft::device_vector_view<const uint8_t, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-factors"></a>
### neighbors::ivf_rabitq::bitplane_index::factors

The fp32 factors of level 0 [n_rows * 4] (empty with fp16 level-0 factors).

```cpp
[[nodiscard]] auto factors() const noexcept -> raft::device_vector_view<const float, int64_t>;
```

**Returns**

`raft::device_vector_view<const float, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-centers"></a>
### neighbors::ivf_rabitq::bitplane_index::centers

IVF list centroids [n_lists, dim].

```cpp
[[nodiscard]] auto centers() noexcept
-> raft::device_matrix_view<float, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<float, int64_t, raft::row_major>`

<a id="neighbors-ivf-rabitq-bitplane-index-center-norms"></a>
### neighbors::ivf_rabitq::bitplane_index::center_norms

Upward-rounded L2 norms of the centroids [n_lists].

```cpp
[[nodiscard]] auto center_norms() noexcept -> raft::device_vector_view<float, int64_t>;
```

**Returns**

`raft::device_vector_view<float, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-rotated-centers"></a>
### neighbors::ivf_rabitq::bitplane_index::rotated_centers

Rotated, zero-padded centroids [n_lists, padded_dim].

```cpp
[[nodiscard]] auto rotated_centers() noexcept
-> raft::device_matrix_view<float, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<float, int64_t, raft::row_major>`

<a id="neighbors-ivf-rabitq-bitplane-index-list-offsets"></a>
### neighbors::ivf_rabitq::bitplane_index::list_offsets

First position of every list, and the total [n_lists + 1].

```cpp
[[nodiscard]] auto list_offsets() noexcept -> raft::device_vector_view<int64_t, int64_t>;
```

**Returns**

`raft::device_vector_view<int64_t, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-list-sizes"></a>
### neighbors::ivf_rabitq::bitplane_index::list_sizes

Number of rows of every list [n_lists].

```cpp
[[nodiscard]] auto list_sizes() noexcept -> raft::device_vector_view<uint32_t, int64_t>;
```

**Returns**

`raft::device_vector_view<uint32_t, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-max-residual-norms"></a>
### neighbors::ivf_rabitq::bitplane_index::max_residual_norms

Largest residual norm \|x - c_l\| of every list, rounded up [n_lists].

```cpp
[[nodiscard]] auto max_residual_norms() noexcept -> raft::device_vector_view<float, int64_t>;
```

**Returns**

`raft::device_vector_view<float, int64_t>`

<a id="neighbors-ivf-rabitq-bitplane-index-indices"></a>
### neighbors::ivf_rabitq::bitplane_index::indices

Dataset index of the row at every position [n_rows], as `id_map_type` (4 bytes per row).

```cpp
[[nodiscard]] auto indices() noexcept -> raft::device_vector_view<id_map_type, int64_t>;
```

In device memory or (see `id_map_placement`) device-accessible pinned host memory.

**Returns**

[`raft::device_vector_view<id_map_type, int64_t>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#id-map-type)

<a id="neighbors-ivf-rabitq-bitplane-index-rotation-matrix"></a>
### neighbors::ivf_rabitq::bitplane_index::rotation_matrix

The Haar rotation matrix [padded_dim, padded_dim] (empty for `rotation_kind::fht_kac`).

```cpp
[[nodiscard]] auto rotation_matrix() noexcept
-> raft::device_matrix_view<float, int64_t, raft::row_major>;
```

**Returns**

`raft::device_matrix_view<float, int64_t, raft::row_major>`

<a id="neighbors-ivf-rabitq-bitplane-index-fht-rotator"></a>
### neighbors::ivf_rabitq::bitplane_index::fht_rotator

The `fht_kac` rotator (empty for `rotation_kind::haar`).

```cpp
[[nodiscard]] auto fht_rotator() const noexcept
-> const cuvs::preprocessing::quantize::rabitq::rotator<float>&;
```

**Returns**

[`const cuvs::preprocessing::quantize::rabitq::rotator<float>&`](/api-reference/cpp-api-preprocessing-quantize-rabitq#preprocessing-quantize-rabitq-rotator)

<a id="neighbors-ivf-rabitq-bitplane-index-encoder"></a>
### neighbors::ivf_rabitq::bitplane_index::encoder

The RaBitQ encoder the codes were made with.

```cpp
[[nodiscard]] auto encoder() const noexcept
-> const cuvs::preprocessing::quantize::rabitq::encoder&;
```

**Returns**

[`const cuvs::preprocessing::quantize::rabitq::encoder&`](/api-reference/cpp-api-preprocessing-quantize-rabitq#preprocessing-quantize-rabitq-encoder)

<a id="neighbors-ivf-rabitq-bitplane-index-set-encoder"></a>
### neighbors::ivf_rabitq::bitplane_index::set_encoder

For the build and the deserializer only: the encoder must be the one the codes were made with.

```cpp
void set_encoder(const cuvs::preprocessing::quantize::rabitq::encoder& e);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `e` |  | [`const cuvs::preprocessing::quantize::rabitq::encoder&`](/api-reference/cpp-api-preprocessing-quantize-rabitq#preprocessing-quantize-rabitq-encoder) |  |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-bitplane-index-rotation-error"></a>
### neighbors::ivf_rabitq::bitplane_index::rotation_error

Bound on the relative floating-point error of the rotation as applied to a vector.

```cpp
[[nodiscard]] auto rotation_error() const noexcept -> float;
```

The measured orthogonality defect plus rounding, set at build time. It widens every code-level bound slightly, so that floating-point error cannot flip a code decision.

**Returns**

`float`

<a id="neighbors-ivf-rabitq-bitplane-index-set-rotation-error"></a>
### neighbors::ivf_rabitq::bitplane_index::set_rotation_error

Set the rotation's error bound (for the build and the deserializer only).

```cpp
void set_rotation_error(float e) noexcept;
```

A value below the rotation's actual error makes the code-level bounds non-rigorous.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `e` |  | `float` |  |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-bitplane-index-rows"></a>
### neighbors::ivf_rabitq::bitplane_index::rows

The attached rows [n_rows, dim], if any, in the order `rows_order()`.

```cpp
[[nodiscard]] auto rows() const noexcept
-> const std::optional<raft::device_matrix_view<const T, int64_t, raft::row_major>>&;
```

With a row file of `io_mode::pinned`, the index's own copy of them.

**Returns**

`const std::optional<raft::device_matrix_view<const T, int64_t, raft::row_major>>&`

<a id="neighbors-ivf-rabitq-bitplane-index-update-rows"></a>
### neighbors::ivf_rabitq::bitplane_index::update_rows

Attach the rows the exact level reads (non-owning; they must outlive every search).

```cpp
void update_rows(raft::resources const& res,
raft::device_matrix_view<const T, int64_t, raft::row_major> rows,
row_order order = row_order::dataset);
```

The rows are checked as a row file's are (see the `row_file` overload): the rows the build sampled (`row_fingerprint`) must match their hashes at their records in `order`, so rows in the other order fail at a witness. This copies each sampled row to the host (at most 18 copies of one row each, on the stream of `res`, which is synchronized); a search does no checks.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `rows` | in | `raft::device_matrix_view<const T, int64_t, raft::row_major>` | the dataset rows [n_rows, dim] on device |
| `order` | in | [`row_order`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-row-order) | the order of `rows` (see `row_order`)<br />Default: `row_order::dataset`. |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::bitplane_index::update_rows`

Attach rows in host memory that the device can access (pinned or managed memory).

```cpp
void update_rows(raft::resources const& res,
raft::host_matrix_view<const T, int64_t, raft::row_major> rows,
row_order order = row_order::dataset);
```

Checked as the device overload checks its rows.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `rows` | in | `raft::host_matrix_view<const T, int64_t, raft::row_major>` | the dataset rows [n_rows, dim] |
| `order` | in | [`row_order`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-row-order) | the order of `rows` (see `row_order`)<br />Default: `row_order::dataset`. |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::bitplane_index::update_rows`

Read the rows the exact level needs from a file (see `row_file`).

```cpp
void update_rows(raft::resources const& res, const row_file& file);
```

The file is opened read-only and checked: it must hold at least `offset + size() * dim() * sizeof(T)` bytes, and the rows the build sampled must match their hashes at their records (`row_fingerprint`: 16 rows and two order witnesses, at their ids in `row_order::dataset`, at their positions in `row_order::index`). This catches most wrong offsets, element types and row permutations (not one that keeps the sampled rows in place), and every file in the wrong order: a dataset-order file attached as `row_order::index` or an index-ordered file attached as `row_order::dataset` fails at a witness.

With `io_mode::buffered` or `io_mode::direct` the index keeps its descriptors for its lifetime (with `io_mode::buffered`, one per reader thread; see `io_mode`), and a search gathers the rows of its exact-level pairs from the file (sorted, deduplicated, coalesced into 4 KiB-aligned reads) through pinned staging buffers, once for the whole call (its internal batches share rows); it synchronizes its stream to do so. The index may be searched from several host threads at once (each with its own resources). With `io_mode::pinned` the rows are read into pinned host memory the index owns (`size() * dim() * sizeof(T)` bytes, plus less than 12 KiB), the file is closed, and a search reads them as host rows (`rows()`).

Memory (buffered and direct): a call's rows are read in chunks of at most 256 MiB of pinned staging, two at a time (one chunk is read while the previous one is copied and compared), plus 8 bytes per distinct row for the row ids. The pinned buffers come from pinned memory the row file owns; it keeps up to 1 GiB of released buffers for later searches and frees the rest. On the device, the call's exact-level pairs take about 64 bytes each and their queries `4 * padded_dim() + 24` bytes each, together up to a quarter of the free workspace, their buffers' capacities too, except that one internal batch's own pairs may pass it (past the quarter, the pairs so far are decided first, and a row they share with later pairs is read again). While a buffer grows, its old and new allocations coexist for the copy. The queries' buffers grow inside the batch's out-of-memory retry; the pairs' buffers grow after the batch's scan, where an allocation failure fails the call. The two chunks in flight take at most a quarter of the free workspace (each chunk at most 256 MiB).

No `update_rows` overload may run while a search of the index runs (a search keeps the row file it started with, but replacing the index's rows races with the search reading them).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `file` | in | [`const row_file&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-row-file) | the row file |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-bitplane-index-rows-order"></a>
### neighbors::ivf_rabitq::bitplane_index::rows_order

The order of the attached rows (see `row_order`).

```cpp
[[nodiscard]] auto rows_order() const noexcept -> row_order;
```

**Returns**

[`row_order`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-row-order)

<a id="neighbors-ivf-rabitq-bitplane-index-update-levels"></a>
### neighbors::ivf_rabitq::bitplane_index::update_levels

Attach the refine levels beyond `device_levels()` from a level file (see `level_file`): its `host_levels` into pinned host memory, the levels after them read from the file.

```cpp
void update_levels(raft::resources const& res, const level_file& file);
```

The file is opened read-only and checked before the index changes: its header must describe this index (its shape, level schedule and record layout, and the level-0 codes of sampled positions, which tell the build apart), and sampled records of every level past `device_levels()` must match the header's hashes. `io_mode` must be `io_mode::buffered` or `io_mode::direct`, and `host_levels` at most `n_levels() - device_levels()`.

The index then drops the levels it held past `device_levels()` (its pinned levels and an attached level file), allocates pinned host memory for exactly the `host_levels` levels and reads them into it, in one pass with `O_DIRECT` where the file system supports it (where it does not, the read goes through the page cache, which counts against a memory cgroup's limit while it runs). If the allocation or the read fails the levels are dropped, and a search fails until a later attach. The peak of pinned memory is the larger of the old and the new levels, not their sum. The levels after the `host_levels` stay on the file, and the index keeps its descriptors (with `io_mode::buffered`, one per reader thread; see `io_mode`): before each refine level that reads a level from the file, a search gathers the records of the level's undecided pairs (their distinct positions, as 4 KiB pages, sorted and coalesced) through pinned staging into device memory, and synchronizes its stream to do so. A later level reuses the records an earlier level gathered for its pairs. Every placement gives the same answers.

Memory (buffered and direct), in device memory, per refine level of an internal batch: the records it gathers (one per distinct position of its pairs, for every level it reads from the file), with a position and a slot each, and about 64 bytes per pair for the gather; the records stay until the batch's last refine level, which reuses them. When a level's gather would take more than a quarter of the free workspace, the level runs on ranges of consecutive queries whose pairs fit (each range gathered on its own; later levels then gather their records again). Pinned staging: two buffers of at most 64 MiB, one of pages and one of the records they hold (copied to the device a chunk at a time), from a pool the level file owns.

Must not run while a search of the index runs: synchronize the streams of its searches first (the pinned levels are freed at once). Levels in device memory stay there.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `file` | in | [`const level_file&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-level-file) | the level file |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-bitplane-index-pinned-bytes"></a>
### neighbors::ivf_rabitq::bitplane_index::pinned_bytes

Bytes of pinned host memory the index holds: the `host_levels()` refine levels after

```cpp
[[nodiscard]] auto pinned_bytes() const noexcept -> uint64_t;
```

`device_levels()` (and 4 KiB for their alignment), a host id map, the rows of an `io_mode::pinned` row file. The staging pools of row and level files are not included.

**Returns**

`uint64_t`

<a id="neighbors-ivf-rabitq-bitplane-index-level-file-data"></a>
### neighbors::ivf_rabitq::bitplane_index::level_file_data

The attached level file, if any (used by the search; an implementation detail).

```cpp
[[nodiscard]] auto level_file_data() const noexcept
-> std::shared_ptr<detail::bitplane::level_file_source>;
```

**Returns**

`std::shared_ptr<detail::bitplane::level_file_source>`

<a id="neighbors-ivf-rabitq-bitplane-index-row-file-data"></a>
### neighbors::ivf_rabitq::bitplane_index::row_file_data

The attached row file, if any (an implementation detail).

```cpp
[[nodiscard]] auto row_file_data() const noexcept
-> std::shared_ptr<detail::bitplane::row_file_source>;
```

The search keeps this reference for the whole call.

**Returns**

`std::shared_ptr<detail::bitplane::row_file_source>`

<a id="neighbors-ivf-rabitq-bitplane-index-row-fingerprint"></a>
### neighbors::ivf_rabitq::bitplane_index::row_fingerprint

The rows of the build dataset that attached rows (a row file or a view) are checked against.

```cpp
[[nodiscard]] auto row_fingerprint() const noexcept -> const std::vector<row_sample>&;
```

Recorded at build time: 16 evenly spaced dataset rows, then two order witnesses. The witnesses come from the first position `q` whose row in the index's order (dataset row `indices()[q]`) has other bytes than dataset row `q`: they are the row `indices()[q]` (record `q` in the index's order) and the row `q` (record `q` in dataset order). Record `q` of a file in the other order holds the other row, so a file in the wrong order always fails the check (up to a 64-bit hash collision), duplicated rows or not. The build records no witnesses only when no such position exists: then both orders are the same file, byte for byte.

**Returns**

[`const std::vector<row_sample>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-row-sample)

<a id="neighbors-ivf-rabitq-bitplane-index-set-row-fingerprint"></a>
### neighbors::ivf_rabitq::bitplane_index::set_row_fingerprint

For the build and the deserializer only: an empty fingerprint disables the check.

```cpp
void set_row_fingerprint(std::vector<row_sample> fingerprint);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `fingerprint` |  | [`std::vector<row_sample>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-row-sample) |  |

**Returns**

`void`

## IVF-RaBitQ bit-plane index memory

<a id="neighbors-ivf-rabitq-level-placement"></a>
### neighbors::ivf_rabitq::level_placement

Where a code level of a bit-plane index is while searching (see `bitplane_memory`).

```cpp
enum class level_placement : uint8_t {
  device = 0,
  host = 1,
  file = 2
};
```

**Values**

| Name | Value |
| --- | --- |
| `device` | `0` |
| `host` | `1` |
| `file` | `2` |

<a id="neighbors-ivf-rabitq-bitplane-memory-estimate"></a>
### neighbors::ivf_rabitq::bitplane_memory_estimate

The memory a bit-plane index takes (see `bitplane_memory`).

```cpp
struct bitplane_memory_estimate {
  uint64_t device_bytes;
  uint64_t host_bytes;
  uint64_t file_bytes;
  uint64_t row_bytes;
  std::optional<search_workspace> search;
  std::vector<level> levels;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `device_bytes` | `uint64_t` | Device memory of the index: levels in device memory (codes, factors and record padding), lists, centroids, rotation. |
| `host_bytes` | `uint64_t` | Pinned host memory of the index: the refine levels in pinned host memory (with their record padding), and the id map there. |
| `file_bytes` | `uint64_t` | The refine levels read from a level file while searching (their arrays, with record padding): the bytes of the file a search can read. 0 without a level file. |
| `row_bytes` | `uint64_t` | The rows the exact level reads, wherever they are attached (`n_rows * dim * row_size`). |
| `search` | [`std::optional<search_workspace>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-memory-estimate-search-workspace) | The search workspace, when estimated for search parameters (the second `bitplane_memory` overload). Not included: the staged pairs, 16 bytes per slot while searching (at most the output capacity and half the free workspace at 20 bytes per pair; with `best`, at most `band_capacity` pairs per query, automatic or given, and half the free workspace at 32 bytes per pair, whatever the capacity) and, with `best`, 12 more per slot while sorting them into rows; the caller-owned form's output arrays are the caller's, and the owning form's outputs are its `owning_bytes`. |
| `levels` | [`std::vector<level>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-memory-estimate-level) |  |

<a id="neighbors-ivf-rabitq-bitplane-memory-estimate-level"></a>
### neighbors::ivf_rabitq::bitplane_memory_estimate::level

One code level.

```cpp
struct level {
  uint64_t padding_bytes;
  uint32_t record_bytes;
  level_placement placement;
  uint32_t bits;
  uint64_t code_bytes;
  uint64_t factor_bytes;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `padding_bytes` | `uint64_t` | Levels after the first: the rest of their records (the padding of every record and the tails of the 4 KiB blocks; see `bitplane_index::level_record_bytes`). 0 for level 0. With 2-bit levels and 128 padded dimensions (65 to 128 dimensions) it is a third of the codes and factors (`n_rows * 16` bytes per level). |
| `record_bytes` | `uint32_t` | Bytes per row: `padded_dim * bits / 8` for level 0, the record size for later levels (see `bitplane_index_params::refine_records`). |
| `placement` | [`level_placement`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-level-placement) | Where the level is: device memory, pinned host memory or a level file. |
| `bits` | `uint32_t` |  |
| `code_bytes` | `uint64_t` |  |
| `factor_bytes` | `uint64_t` |  |

<a id="neighbors-ivf-rabitq-bitplane-memory-estimate-search-workspace"></a>
### neighbors::ivf_rabitq::bitplane_memory_estimate::search_workspace

Device workspace of one internal batch of a range search.

```cpp
struct search_workspace {
  uint64_t owning_bytes;
  int64_t batch;
  uint32_t group;
  uint64_t band_bytes;
  uint64_t plan_bytes;
  uint64_t query_bytes;
  uint64_t regroup_bytes;
  uint64_t total_bytes;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `owning_bytes` | `uint64_t` | The owning form's outputs, not in `total_bytes`: those of its first search over the `n_queries` queries, 12 bytes per slot and 25 bytes per query (33 under a cap with `range_select::best`), and those of one later search of some of them, which can run while the first search's rows wait in its slots (while queries that lost candidates are searched again): at most one call's staging of slots (under a cap, `max_k` per query), 12 bytes each, and per query those 25 (33) bytes, 8 more and the query, radius and margin it gathers (4 `dim` + 8 bytes). The first search's slots: under a cap, `max_k` per query; else `capacity_hint`, by default 65536 per query. Except an explicit `capacity_hint`, at most the pairs one call stages with 4 GiB of free workspace (4 GiB less the first search's per-query bytes and 3088, over 52 bytes per pair, 76 with `best`), which is also one call's staging here. While queries that lost candidates are searched again, the rows of every later search until the result is sized are held too (at most 24 bytes per pair, except a sparse search whose copy cannot be allocated, which keeps its slots), beyond the one later search counted here: size the workspace with headroom for them. Past this estimate, a workspace with a limit (the default: a limiting resource) packs the later searches into what is left, in more and smaller searches, or, when what is left cannot hold one query's pairs, stops with that error ("increase the workspace"; with `best` under a cap a query's pairs are clipped to what is left, so it stops only when that is at most `max_k` pairs), while a workspace on a pool without a limit that grows on demand grows past it. See "Owning output" in `cuvs/neighbors/range_search.hpp`. |
| `batch` | `int64_t` |  |
| `group` | `uint32_t` |  |
| `band_bytes` | `uint64_t` |  |
| `plan_bytes` | `uint64_t` |  |
| `query_bytes` | `uint64_t` |  |
| `regroup_bytes` | `uint64_t` |  |
| `total_bytes` | `uint64_t` |  |

<a id="neighbors-ivf-rabitq-bitplane-memory"></a>
### neighbors::ivf_rabitq::bitplane_memory

The memory a bit-plane index of `n_rows` rows of `dim` dimensions takes with `params`.

```cpp
auto bitplane_memory(int64_t n_rows,
uint32_t dim,
const bitplane_index_params& params,
size_t row_size                     = sizeof(half),
std::optional<uint32_t> host_levels = std::nullopt)
-> bitplane_memory_estimate;
```

Example: 10^9 rows of D = 768 in 2^16 lists, `level_bits = {1, 2, 3}`, fp16 level-0 factors, level 0 in device memory and levels 1 and 2 in host memory (`device_levels = 1`):

- level 0: 96 GB of codes + 8 GB of factors (device);
- level 1: 192 GB + 16 GB + 19.6 GB of record padding (224-byte records, 18 to a 4 KiB block); level 2: 288 GB + 16 GB + 37.3 GB (320-byte records, 12 to a block) (host);
- lists and centroids: about 0.4 GB (device); the id map: 4 GB (device, or host with `id_map = memory_placement::host`);
- fp16 rows: 1.5 TB (attached with `update_rows`).

The same 10^9 rows at D = 96 with `level_bits = {2, 2, 2}`: level 0 takes 32 + 16 GB, and each refine level 32 + 16 GB of codes and factors plus 16 GB of record padding (64-byte records), 128 GB for both instead of 96 GB; with `refine_records = record_layout::packed`, 0.19 GB of padding per level (48-byte records, 85 to a 4 KiB block), 96.4 GB for both.

With `host_levels`, the placement of a search with a level file (see `level_file`): the first `host_levels` refine levels after `device_levels` in pinned host memory (`host_bytes`), the others read from the file (`file_bytes`). At 10^9 rows of D = 96, `level_bits = {1, 3, 2}` packed and `device_levels = 1`: `host_levels = 1` keeps 64 GB of level 1 in pinned host memory and reads level 2's 48.2 GB from the file; 0 reads both from it.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `n_rows` | in | `int64_t` | number of rows (at most 2^31 - 1, as for `build`) |
| `dim` | in | `uint32_t` | dimensionality |
| `params` | in | [`const bitplane_index_params&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index-params) | build parameters |
| `row_size` | in | `size_t` | bytes per element of the rows (2 for half, 4 for float)<br />Default: `sizeof(half)`. |
| `host_levels` | in | `std::optional<uint32_t>` | optional: the refine levels after `device_levels` in pinned host memory, in [0, n_levels - device_levels], the rest on a level file; default: all of them in pinned host memory, as built<br />Default: `std::nullopt`. |

**Returns**

[`bitplane_memory_estimate`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-memory-estimate)

**Additional overload:** `neighbors::ivf_rabitq::bitplane_memory`

The memory of a bit-plane index (see the other overload) and the device workspace of one internal batch of a range search with `search` over `n_queries` queries (assuming a GPU with the tensor-core scan, i.e. sm_80 or newer).

```cpp
auto bitplane_memory(int64_t n_rows,
uint32_t dim,
const bitplane_index_params& params,
const range_search_params& search,
int64_t n_queries,
size_t row_size                     = sizeof(half),
std::optional<uint32_t> host_levels = std::nullopt)
-> bitplane_memory_estimate;
```

The default band capacity is computed for a workspace with 4 GiB free (a search with less free workspace has smaller default buffers).

`search_workspace::regroup_bytes` is the exact level's regroup by row (see `range_search_params::exact_regroup`): with `exact_regroup`, an uncapped `range_select::any` and batches of at least 64 queries, 8 bytes per slot of one undecided-pair buffer when the index has no refine levels (with refine levels the regroup takes a buffer they have consumed) and 16 bytes per 512 rows, rounded up to 256 bytes each; else 0. It assumes rows in device memory and a stream that is not being captured into a CUDA graph (otherwise there is no regroup). The workspace is allocated whenever these hold, also for a batch whose exact level the device then decides query by query.

Example: 10^9 rows of D = 128 in 2^16 lists and the default search parameters: batches of 1024 queries (the lists probed by more than 16 of them in groups of 32) take about 1.1 GB of band buffers and 3.6 GB of probe plan; with `max_batch = 128`, 1.1 GB (a larger share of the band budget per query) and 0.45 GB.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `n_rows` | in | `int64_t` | number of rows |
| `dim` | in | `uint32_t` | dimensionality |
| `params` | in | [`const bitplane_index_params&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index-params) | build parameters |
| `search` | in | [`const range_search_params&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-range-search-params) | search parameters |
| `n_queries` | in | `int64_t` | queries per call |
| `row_size` | in | `size_t` | bytes per element of the rows (2 for half, 4 for float)<br />Default: `sizeof(half)`. |
| `host_levels` | in | `std::optional<uint32_t>` | optional: the refine levels after `device_levels` in pinned host memory (see the other overload); default: all of them<br />Default: `std::nullopt`. |

**Returns**

[`bitplane_memory_estimate`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-memory-estimate)

## IVF-RaBitQ bit-plane index build

<a id="neighbors-ivf-rabitq-build"></a>
### neighbors::ivf_rabitq::build

Build a bit-plane index from a dataset in device memory, and attach it as the index's rows.

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>;
```

Usage example:

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index_params&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index-params) | build parameters |
| `dataset` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | a row-major matrix [n_rows, dim] on device; it must outlive the index's searches (or be replaced with `update_rows`) |

**Returns**

[`cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index)

**Additional overload:** `neighbors::ivf_rabitq::build`

Build a bit-plane index from half-precision device rows (see the float overload).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
raft::device_matrix_view<const half, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index_params&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index-params) |  |
| `dataset` |  | `raft::device_matrix_view<const half, int64_t, raft::row_major>` |  |

**Returns**

[`cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index)

**Additional overload:** `neighbors::ivf_rabitq::build`

Build a bit-plane index from a dataset in host memory (for example an mmap of a file).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
raft::host_matrix_view<const float, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>;
```

The dataset is read once in order for the labels and once for the codes (twice with fp16 level-0 factors), in batches of `params.batch_size` rows staged through pinned buffers; only the codes and factors are kept. No rows are attached: call `update_rows` before searching. The levels past `device_levels` are pinned host memory during the build (see `level_file` for that build-host requirement).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index_params&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index-params) | build parameters |
| `dataset` | in | `raft::host_matrix_view<const float, int64_t, raft::row_major>` | a row-major matrix [n_rows, dim] on host |

**Returns**

[`cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index)

**Additional overload:** `neighbors::ivf_rabitq::build`

Build a bit-plane index from half-precision host rows (see the float overload).

```cpp
auto build(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
raft::host_matrix_view<const half, int64_t, raft::row_major> dataset)
-> cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index_params&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index-params) |  |
| `dataset` |  | `raft::host_matrix_view<const half, int64_t, raft::row_major>` |  |

**Returns**

[`cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index)

## IVF-RaBitQ bit-plane index serialize

<a id="neighbors-ivf-rabitq-serialize"></a>
### neighbors::ivf_rabitq::serialize

Write a bit-plane index to a stream. The attached rows are not written.

```cpp
void serialize(raft::resources const& res,
std::ostream& os,
const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index);
```

An index whose refine levels past `device_levels` are not in memory is refused before anything is written: levels read from a level file (`update_levels` with fewer `host_levels` than the refine levels past `device_levels`), never attached (`allocate_host_levels = false`), or dropped by a failed attach. Attach the level file with `host_levels = n_levels - device_levels` first.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `os` | out | `std::ostream&` | the output stream |
| `index` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::serialize`

Write a bit-plane index with half-precision rows to a stream.

```cpp
void serialize(raft::resources const& res,
std::ostream& os,
const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `os` |  | `std::ostream&` |  |
| `index` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::serialize`

Write a bit-plane index to a file. The attached rows are not written.

```cpp
void serialize(raft::resources const& res,
const std::string& filename,
const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index);
```

An index whose refine levels are not in memory is refused before the file is opened, so an existing file is left as it is (see the stream overload).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `filename` | in | `const std::string&` | the file to write |
| `index` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the index |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::serialize`

Write a bit-plane index with half-precision rows to a file.

```cpp
void serialize(raft::resources const& res,
const std::string& filename,
const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-deserialize"></a>
### neighbors::ivf_rabitq::deserialize

Read a bit-plane index from a stream written by `serialize`. Attach its rows with `update_rows` before searching.

```cpp
void deserialize(raft::resources const& res,
std::istream& is,
cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>* index,
std::optional<uint32_t> device_levels   = std::nullopt,
std::optional<memory_placement> id_map  = std::nullopt,
const std::optional<level_file>& levels = std::nullopt);
```

With `levels`, the refine levels past `device_levels` come from that level file (see `level_file`) instead of the stream: their arrays in the stream are skipped (their headers checked, their bytes seeked over, or read and dropped where the stream cannot seek), the index allocates no memory for them, and the file is then attached and checked as `bitplane_index::update_levels(res, *levels)` does (its `host_levels` are read from the level file into pinned host memory, at most `n_levels - device_levels` with the `device_levels` used here). A host that cannot pin the refine levels loads an index this way (`pinned_bytes()` then holds only the `host_levels`).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `is` | in | `std::istream&` | the input stream |
| `index` | out | [`cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the index |
| `device_levels` | in | `std::optional<uint32_t>` | optional: the number of leading levels to keep in device memory (the others in pinned host memory, or as `levels` places them); default: as serialized<br />Default: `std::nullopt`. |
| `id_map` | in | [`std::optional<memory_placement>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-memory-placement) | optional: placement of the id map; default: as serialized<br />Default: `std::nullopt`. |
| `levels` | in | [`const std::optional<level_file>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-level-file) | optional: the level file of the index's refine levels past `device_levels` (there must be at least one)<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::deserialize`

Read a bit-plane index with half-precision rows from a stream.

```cpp
void deserialize(raft::resources const& res,
std::istream& is,
cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>* index,
std::optional<uint32_t> device_levels   = std::nullopt,
std::optional<memory_placement> id_map  = std::nullopt,
const std::optional<level_file>& levels = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `is` |  | `std::istream&` |  |
| `index` |  | [`cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |
| `device_levels` |  | `std::optional<uint32_t>` | Default: `std::nullopt`. |
| `id_map` |  | [`std::optional<memory_placement>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-memory-placement) | Default: `std::nullopt`. |
| `levels` |  | [`const std::optional<level_file>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-level-file) | Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::deserialize`

Read a bit-plane index from a file written by `serialize` (see the stream overload).

```cpp
void deserialize(raft::resources const& res,
const std::string& filename,
cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>* index,
std::optional<uint32_t> device_levels   = std::nullopt,
std::optional<memory_placement> id_map  = std::nullopt,
const std::optional<level_file>& levels = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `filename` | in | `const std::string&` | the file to read |
| `index` | out | [`cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the index |
| `device_levels` | in | `std::optional<uint32_t>` | optional: the number of leading levels to keep in device memory (the others in pinned host memory, or as `levels` places them); default: as serialized<br />Default: `std::nullopt`. |
| `id_map` | in | [`std::optional<memory_placement>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-memory-placement) | optional: placement of the id map; default: as serialized<br />Default: `std::nullopt`. |
| `levels` | in | [`const std::optional<level_file>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-level-file) | optional: the level file of the index's refine levels past `device_levels` (there must be at least one)<br />Default: `std::nullopt`. |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::deserialize`

Read a bit-plane index with half-precision rows from a file.

```cpp
void deserialize(raft::resources const& res,
const std::string& filename,
cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>* index,
std::optional<uint32_t> device_levels   = std::nullopt,
std::optional<memory_placement> id_map  = std::nullopt,
const std::optional<level_file>& levels = std::nullopt);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `filename` |  | `const std::string&` |  |
| `index` |  | [`cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |
| `device_levels` |  | `std::optional<uint32_t>` | Default: `std::nullopt`. |
| `id_map` |  | [`std::optional<memory_placement>`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-memory-placement) | Default: `std::nullopt`. |
| `levels` |  | [`const std::optional<level_file>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-level-file) | Default: `std::nullopt`. |

**Returns**

`void`

## IVF-RaBitQ bit-plane index row files

<a id="neighbors-ivf-rabitq-reorder-rows"></a>
### neighbors::ivf_rabitq::reorder_rows

Write the rows of a dataset-order row file in the index's order (`row_order::index`).

```cpp
void reorder_rows(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index,
const cuvs::neighbors::ivf_rabitq::row_file& in,
const std::string& out_path,
uint64_t buffer_bytes = 0);
```

The rows of `in` (in `row_order::dataset`; checked against the build's fingerprint) go to `out_path` as a cuvs-bench binary file: a header of two `uint32` (rows, dim), then the rows of positions 0, 1, ... (what `bitplane_index_params::row_file_path` writes at build). Attach it with `row_file{out_path, 8, io_mode, row_order::index}`. `out_path` is written as `out_path + ".tmp"`, synced and renamed, so it is either complete or untouched. An `out_path` that would replace or truncate the input (`out_path` or `out_path + ".tmp"` is the file of `in.path`: the same device and inode, also through a link) throws before anything is written.

Memory and reads: the output is assembled in a host buffer of `floor(buffer_bytes / row bytes)` rows (at least one, at most all of them), one range of positions at a time, and the input is read in order once per range, 64 MiB at a time (with `O_DIRECT` unless `in.io_mode` is `buffered`). On top of the buffer: the 64 MiB input block and a host copy of the id map's inverse (8 bytes per row). The default buffer is a quarter of the host memory available at the call (`MemAvailable`), at least 256 MiB and at most a quarter of the host's memory; pass `buffer_bytes` to bound it further (each halving doubles the passes over the input). An index with refine levels in pinned host memory leaves that much less for the buffer: to reorder the rows of a large index, pass its serialized file instead (the overload below), which reads only the id map.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `index` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the index built from the rows |
| `in` | in | [`const cuvs::neighbors::ivf_rabitq::row_file&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-row-file) | the dataset-order row file |
| `out_path` | in | `const std::string&` | the file to write |
| `buffer_bytes` | in | `uint64_t` | bytes of the output buffer; 0: a quarter of the available host memory (at least 256 MiB, at most a quarter of the host's memory)<br />Default: `0`. |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::reorder_rows`

Write a half-precision dataset-order row file in the index's order.

```cpp
void reorder_rows(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index,
const cuvs::neighbors::ivf_rabitq::row_file& in,
const std::string& out_path,
uint64_t buffer_bytes = 0);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `index` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |
| `in` |  | [`const cuvs::neighbors::ivf_rabitq::row_file&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-row-file) |  |
| `out_path` |  | `const std::string&` |  |
| `buffer_bytes` |  | `uint64_t` | Default: `0`. |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::reorder_rows`

Write a dataset-order row file in the order of a serialized index, without loading it.

```cpp
void reorder_rows(raft::resources const& res,
const std::string& index_path,
const cuvs::neighbors::ivf_rabitq::row_file& in,
const std::string& out_path,
uint64_t buffer_bytes = 0);
```

As `reorder_rows` above, for the index serialized at `index_path` (float or half rows, as its file says): its shape, row fingerprint and id map are read, so no level of the index takes device or host memory, and the default buffer is a quarter of the host memory available without them. With wiki_all's 88M rows of 768 dimensions (1,536-byte half rows) on a host with 64 GB of RAM, an index whose two refine levels take 39 GB of pinned memory leaves a buffer of 5.4 GB (25 passes over the 134.5 GB input); its file leaves 15.8 GB (9 passes). On top of the buffer and the 64 MiB input block, the id map and its inverse take 12 bytes per row of host memory (1.06 GB at 88M rows).

The file is read up to the header of the level-0 codes, which follow the id map, so a file cut before them is refused. The other fields before the id map are skipped, not checked, and damage past that header is not detected (`deserialize` refuses such a file). An `out_path` that would replace the index file (as the input file above) is refused too, and so is an id map that is not a permutation of the positions, before anything is written.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `index_path` | in | `const std::string&` | a file written by `serialize` |
| `in` | in | [`const cuvs::neighbors::ivf_rabitq::row_file&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-row-file) | the dataset-order row file of the rows the index was built from |
| `out_path` | in | `const std::string&` | the file to write |
| `buffer_bytes` | in | `uint64_t` | bytes of the output buffer; 0: a quarter of the available host memory (at least 256 MiB, at most a quarter of the host's memory)<br />Default: `0`. |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-write-level-file"></a>
### neighbors::ivf_rabitq::write_level_file

Write the refine levels of an index to a level file (see `level_file`).

```cpp
void write_level_file(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index,
const std::string& path);
```

Every refine level is written, so the file serves any `device_levels`. The levels must be in memory (device or pinned host memory, not on a level file). `path` is written as `path + ".tmp"`, synced and renamed, so it is either complete or untouched. Attach it with `bitplane_index::update_levels`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `index` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the index |
| `path` | in | `const std::string&` | the file to write |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::write_level_file`

Write the refine levels of an index with half-precision rows to a level file.

```cpp
void write_level_file(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index,
const std::string& path);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `index` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |
| `path` |  | `const std::string&` |  |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-row-positions"></a>
### neighbors::ivf_rabitq::row_positions

The index positions of dataset ids: where their rows are in an index-ordered row file.

```cpp
void row_positions(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index,
raft::device_vector_view<const int64_t, int64_t> ids,
raft::device_vector_view<int64_t, int64_t> positions);
```

`positions[i]` is the position `p` with `indices()[p] == ids[i]`, or -1 if `ids[i]` is not in the index. One pass over the id map (after a sort of `ids`), on the stream of `res`.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `index` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the index |
| `ids` | in | `raft::device_vector_view<const int64_t, int64_t>` | dataset ids [n] (device-accessible) |
| `positions` | out | `raft::device_vector_view<int64_t, int64_t>` | [n] (device-accessible) |

**Returns**

`void`

**Additional overload:** `neighbors::ivf_rabitq::row_positions`

The index positions of dataset ids (half-precision rows).

```cpp
void row_positions(raft::resources const& res,
const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index,
raft::device_vector_view<const int64_t, int64_t> ids,
raft::device_vector_view<int64_t, int64_t> positions);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `index` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |
| `ids` |  | `raft::device_vector_view<const int64_t, int64_t>` |  |
| `positions` |  | `raft::device_vector_view<int64_t, int64_t>` |  |

**Returns**

`void`

## IVF-RaBitQ bit-plane range search

<a id="neighbors-ivf-rabitq-calibrate-range"></a>
### neighbors::ivf_rabitq::calibrate_range

Calibrate the probe margins of a bit-plane index on tuning queries.

```cpp
auto calibrate_range(raft::resources const& res,
const cuvs::neighbors::range_calibration_params& params,
const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index,
raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
raft::device_vector_view<const int64_t, int64_t> gt_offsets,
raft::device_vector_view<const int64_t, int64_t> gt_indices,
raft::device_vector_view<const float, int64_t> gt_distances)
-> cuvs::neighbors::range_calibration;
```

See `cuvs::neighbors::range_calibration_params` for the rule (a split-conformal margin per calibration radius, for a share-of-queries recall target, not a per-query guarantee). The ground truth holds every tuning query's true neighbors within the least selective calibration radius (or beyond), as CSR rows with distances.

Memory: besides 4 B per row of the index (the list of every row) and buffers of the queries (centroid scores of up to 1024 queries at a time), the device workspace (`raft::resource::get_workspace_resource`) the calibration takes does not grow with the number of ground-truth pairs: it walks the tuning queries in chunks whose pairs fit half of the workspace still free, at 20 B per pair (the pair's list, its distance and gaps); a query with more pairs than a chunk holds is processed alone in several chunks. The ground truth itself may stay in device-accessible host memory (pinned or managed, e.g. when it does not fit on the device next to the index): the views below may point to it, and every chunk is read from it in place. The result does not depend on the workspace size. Host memory: 8 B per tuning query, and 4 B per tuning query and calibration point (the per-query margins); none per pair.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `params` | in | [`const cuvs::neighbors::range_calibration_params&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration-params) | calibration parameters |
| `index` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the bit-plane index |
| `queries` | in | `raft::device_matrix_view<const float, int64_t, raft::row_major>` | tuning queries [n_queries, dim] on device |
| `gt_offsets` | in | `raft::device_vector_view<const int64_t, int64_t>` | ground-truth CSR row offsets [n_queries + 1], on the device or in device-accessible host memory |
| `gt_indices` | in | `raft::device_vector_view<const int64_t, int64_t>` | ground-truth dataset indices [gt_offsets[n_queries]], on the device or in device-accessible host memory |
| `gt_distances` | in | `raft::device_vector_view<const float, int64_t>` | ground-truth distances [gt_offsets[n_queries]], on the device or in device-accessible host memory |

**Returns**

[`cuvs::neighbors::range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

**Additional overload:** `neighbors::ivf_rabitq::calibrate_range`

Calibrate the probe margins of a bit-plane index with half-precision rows.

```cpp
auto calibrate_range(raft::resources const& res,
const cuvs::neighbors::range_calibration_params& params,
const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index,
raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
raft::device_vector_view<const int64_t, int64_t> gt_offsets,
raft::device_vector_view<const int64_t, int64_t> gt_indices,
raft::device_vector_view<const float, int64_t> gt_distances)
-> cuvs::neighbors::range_calibration;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `params` |  | [`const cuvs::neighbors::range_calibration_params&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration-params) |  |
| `index` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |
| `queries` |  | `raft::device_matrix_view<const float, int64_t, raft::row_major>` |  |
| `gt_offsets` |  | `raft::device_vector_view<const int64_t, int64_t>` |  |
| `gt_indices` |  | `raft::device_vector_view<const int64_t, int64_t>` |  |
| `gt_distances` |  | `raft::device_vector_view<const float, int64_t>` |  |

**Returns**

[`cuvs::neighbors::range_calibration`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration)

<a id="neighbors-ivf-rabitq-is-calibration-of"></a>
### neighbors::ivf_rabitq::is_calibration_of

Whether a calibration was computed for this index (same metric, lists, dimension and centroids; a calibration with a zero fingerprint fits any index). Reduces over the centroids and synchronizes the stream.

```cpp
bool is_calibration_of(raft::resources const& res,
const cuvs::neighbors::range_calibration& calibration,
const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `calibration` | in | [`const cuvs::neighbors::range_calibration&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration) | the calibration (see `calibrate_range`) |
| `index` | in | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) | the bit-plane index |

**Returns**

`bool`

whether `calibration` fits `index`

**Additional overload:** `neighbors::ivf_rabitq::is_calibration_of`

Whether a calibration was computed for this index (half-precision rows).

```cpp
bool is_calibration_of(raft::resources const& res,
const cuvs::neighbors::range_calibration& calibration,
const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` |  | `raft::resources const&` |  |
| `calibration` |  | [`const cuvs::neighbors::range_calibration&`](/api-reference/cpp-api-neighbors-range-search#neighbors-range-calibration) |  |
| `index` |  | [`const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>&`](/api-reference/cpp-api-neighbors-ivf-rabitq-bitplane#neighbors-ivf-rabitq-bitplane-index) |  |

**Returns**

`bool`

## IVF-RaBitQ bit-plane index helpers

<a id="neighbors-ivf-rabitq-helpers-bitplane-codepacker-pack"></a>
### neighbors::ivf_rabitq::helpers::bitplane_codepacker::pack

Pack per-dimension RaBitQ codes into most-significant-first code levels.

```cpp
void pack(raft::resources const& res,
raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> codes,
const std::vector<uint32_t>& level_bits,
raft::device_vector_view<uint8_t, int64_t> levels);
```

`codes` is the layout `cuvs::preprocessing::quantize::rabitq::transform_residuals` writes: one byte per padded dimension holding a `sum(level_bits)`-bit value. Level `k` holds the next `level_bits[k]` bits below the levels before it, as a little-endian bit stream per row (dimension `d` at bits `[d b, d b + b)`, `b = level_bits[k]`), all levels concatenated in level order.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `codes` | in | `raft::device_matrix_view<const uint8_t, int64_t, raft::row_major>` | per-dimension codes [n_rows, padded_dim] on device (`padded_dim` a multiple of 32, data 4-byte aligned) |
| `level_bits` | in | `const std::vector<uint32_t>&` | bits of every level (each in [1, 8], summing to at most 8) |
| `levels` | out | `raft::device_vector_view<uint8_t, int64_t>` | [n_rows * padded_dim * sum(level_bits) / 8] on device |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-helpers-bitplane-codepacker-unpack"></a>
### neighbors::ivf_rabitq::helpers::bitplane_codepacker::unpack

Unpack the leading `n_levels` levels into per-dimension code prefixes (the inverse of `pack` when `n_levels` is every level).

```cpp
void unpack(raft::resources const& res,
raft::device_vector_view<const uint8_t, int64_t> levels,
const std::vector<uint32_t>& level_bits,
uint32_t n_levels,
raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | `raft::resources const&` | raft resources |
| `levels` | in | `raft::device_vector_view<const uint8_t, int64_t>` | packed levels as `pack` writes them, on device |
| `level_bits` | in | `const std::vector<uint32_t>&` | bits of every level of `levels` |
| `n_levels` | in | `uint32_t` | number of leading levels to unpack |
| `codes` | out | `raft::device_matrix_view<uint8_t, int64_t, raft::row_major>` | [n_rows, padded_dim] on device: the prefix of each code (the top `sum(level_bits[0..n_levels))` bits, as an integer) |

**Returns**

`void`

<a id="neighbors-ivf-rabitq-helpers-range-failure-probability"></a>
### neighbors::ivf_rabitq::helpers::range_failure_probability

One-sided failure probability of a code-level decision at error multiplier `eps0`, under a Haar-random rotation.

```cpp
auto range_failure_probability(double eps0, int64_t padded_dim) -> double;
```

The estimation error of a pair divided by its bound term is at most `sqrt(D - 1) * z`, where `z` is one coordinate of a uniformly random unit vector in `R^(D - 1)`. This returns `P(sqrt(D - 1) z > eps0) = I_{1 - eps0^2 / (D - 1)}((D - 2) / 2, 1 / 2) / 2` (a regularized incomplete beta function).

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `eps0` | in | `double` | error multiplier |
| `padded_dim` | in | `int64_t` | code dimensionality D |

**Returns**

`double`

the probability

<a id="neighbors-ivf-rabitq-helpers-range-error-multiplier"></a>
### neighbors::ivf_rabitq::helpers::range_error_multiplier

The smallest error multiplier whose one-sided failure probability is at most `probability` (the inverse of `range_failure_probability`, rounded up to 1e-3).

```cpp
auto range_error_multiplier(double probability, int64_t padded_dim) -> double;
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `probability` | in | `double` | failure probability per decision side, in (0, 0.5) |
| `padded_dim` | in | `int64_t` | code dimensionality D |

**Returns**

`double`

eps0
