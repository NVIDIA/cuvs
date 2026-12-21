# Range Search

A range search returns, for every query, *every* indexed vector within the query's radius, instead of the `k` nearest. The size of the answer is then a property of the data and the query: on real embedding datasets it varies by orders of magnitude between queries, so a fixed `k` either misses matches on the large answers or wastes work on the small ones. Typical uses are thresholded retrieval, near-duplicate detection, entity matching and vector joins.

cuVS has exact epsilon-neighborhood searches (`epsilon_neighborhood`, `ball_cover::eps_nn`). The range searches on this page work on IVF indexes: they scan only the inverted lists that can reach the radius, which makes them approximate in what they probe but much cheaper for small batches.

| Index | What is returned | Probing |
| --- | --- | --- |
| [IVF-Flat](/user-guide/api-guides/indexing-guide/ivf-flat) | every in-range vector of the probed lists, with its exact distance | every list by default; a probe margin per query |
| IVF-RaBitQ bit-plane index | the in-range vectors of the probed lists, decided from RaBitQ codes with a per-pair failure budget, uncertain pairs re-checked exactly; an exact mode re-checks every accepted pair | the certified rule by default; a probe margin per query |

## The contract

The same contract applies to every index that supports range search.

**Radius per metric.** A pair is in range when its distance is at least as good as the radius:

| Metric | In range when |
| --- | --- |
| `L2Expanded` | squared distance `<= radius` (as `epsilon_neighborhood`) |
| `L2SqrtExpanded` | distance `<= radius` |
| `CosineExpanded` | `1 - cos <= radius` |
| `InnerProduct` | inner product `>= radius` |

The radius is the `float` value: "in range" is evaluated against the radius promoted to double, so a pair whose distance lies between `float(t)` and a nominal double `t` follows the float. A NaN radius matches nothing. Radii are given as a device vector with one radius per query, or one radius for the whole batch; there is also an overload taking one host `float`.

**Order.** Within a row, neighbors are sorted by increasing dataset index. A query's answer does not depend on the batch it is searched in.

**Distances** are optional, and they are `float` (fp32) values for both indexes. IVF-Flat computes distances, and decides pairs on them, in single precision for floating-point data (`half` data is accumulated in fp32 with fp32 queries); for integer data it decides on the exact integer accumulator and only the returned distance is rounded to fp32. The bit-plane index decides every pair it compares against its row exactly against the radius promoted to double (an fp32 pass with a rigorous rounding margin, fp64 for the pairs within that margin), but returns that pair's distance as an fp32 value; for pairs it accepts from their codes it returns the code estimate. In exact mode every returned pair has been compared against its row.

### Caller-owned output

The caller passes `row_offsets` (`n_queries + 1` elements), `indices` and optionally `distances` (both of the same capacity), a device scalar `n_neighbors`, and optionally one `range_status` byte per query. This is the convention of the reduced-precision epsilon-neighborhood overloads, plus CSR row offsets:

- `n_neighbors` is read as the first free slot and increased by the number of pairs found, so several batches can be appended to one CSR matrix. `row_offsets` are absolute.
- Slots at or past the capacity are never written. A query whose row extends past it gets status `overflow`: its offsets, and so its count, are exact, but its pairs are not written. A capacity equal to the starting slot is a count-only pass, which returns exact offsets and the total.
- The bit-plane index can also report `incomplete`: an internal buffer of undecided pairs overflowed for that query. Its row is not written, as an `overflow` row's, and its count is a lower bound, which may vary between runs (which candidates were decided before the buffer overflowed depends on the order of their appends). The owning form searches such a query again.
- The search is stream-ordered and does not synchronize with the host for device and pinned-host placements. It can be captured in a CUDA graph after a warm-up call, with a stream-ordered workspace memory resource (for example `rmm::mr::cuda_async_memory_resource`), probe margins on the device, and no file-backed rows.

### Owning output

An overload fills a `raft::device_csr_matrix<float, int64_t, int64_t, int64_t>` (values are distances, column indices are dataset ids), sizing it itself. It searches once, reads the count and the status bytes, and searches again only the queries that need it: `overflow` rows with an exact-size buffer, and `incomplete` rows with a larger internal buffer.

```cpp
#include <cuvs/neighbors/ivf_flat.hpp>
#include <raft/core/device_csr_matrix.hpp>

using namespace cuvs::neighbors;

raft::device_resources res;
auto index = ivf_flat::build(res, index_params, dataset);

ivf_flat::range_search_params params;
auto result = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(
  res, queries.extent(0), index.size());
// Every vector of the probed lists with inner product >= 0.8 (every list is probed).
ivf_flat::range_search(res, params, index, queries, 0.8f, std::nullopt, result);
auto structure = result.structure_view();  // get_indptr(), get_indices(), get_nnz()
```

## Probing: the gap and the margin

An IVF range search probes list `L` for query `q` when the list's *gap* to the radius is within the query's probe margin. The gap measures how far the list's centroid `c_L` is from reaching the radius:

| Metric | Gap of list `L` |
| --- | --- |
| `InnerProduct` | `radius - <q, c_L> / ‖c_L‖` |
| `CosineExpanded` | the same on the normalized query, with the similarity threshold `1 - radius` |
| `L2Expanded` | `‖q - c_L‖ - sqrt(radius)` |
| `L2SqrtExpanded` | `‖q - c_L‖ - radius` |

Margins are an optional device vector with one margin per query or one for all; `+inf` probes every list. Without margins, IVF-Flat probes every list, which is exact. The bit-plane index stores the largest residual norm of every list and, without margins, probes a list only if the exact bound says it can reach the radius, which does not reduce recall.

### Calibrated margins

A margin trades recall for speed, and the right value depends on the data and the radius. `calibrate_range` sets one margin per calibration radius from tuning queries and their true answers, and `compute_probe_margins` turns a calibration into per-query margins for a batch of radii:

- for each tuning query with at least one match, it finds the smallest margin at which the probed lists hold at least `coverage` of the query's matches;
- the margin used at search time is the split-conformal quantile of these per-query margins at level `alpha` (by default `coverage = 0.995`, `alpha = 0.008`); with too few tuning queries for that quantile it is `+inf`.

This gives a *marginal* guarantee, stated at the calibration radii: about `1 - alpha` of the queries drawn like the tuning queries have at least `coverage` of their matches in the probed lists. It is not a guarantee for any single query. Between two calibration radii the larger of the two margins is used, which is a heuristic; outside the calibrated range every list is probed. Conformal calibration of IVF probing was proposed by ConANN [6]; PQR-Search [5] argues for per-query guarantees instead. A calibration records the index it was computed for (lists, dimension, metric and a checksum of the centers), and should be recomputed after a rebuild or when the data drifts.

## IVF-RaBitQ bit-plane index

The bit-plane index stores the RaBitQ codes of cuVS's quantizer (`cuvs::preprocessing::quantize::rabitq`) [1, 2, 4] in a different layout: most-significant bits first, in code levels of 1 to 4 bits each (`level_bits`, for example {2, 2, 2} or {1, 3, 2}; level 0, the scanned level, has 1, 2 or 4 bits). Levels `0..k` together are a valid shorter code, so the first level can decide most pairs and only the undecided pairs read more bits. Extended RaBitQ [2] already splits off the most-significant bit plane, and SAQ [7] refines bit prefixes progressively; since a multi-bit prefix of an extended-RaBitQ code is not the code that width would produce, every prefix level stores its own correction factors and its bound uses them.

Each candidate's code gives an estimate of its distance and an error bound, so the test against the radius has three outcomes: in, out, or undecided. Undecided pairs move to the next plane, and pairs still undecided after the last plane are compared against their row exactly. Because the radius is fixed, every pair is decided on its own: there is no heap and no dependency on a moving k-th distance.

### The per-pair failure budget

Under a Haar-random rotation, the estimator error of a pair, divided by its bound term, is at most `sqrt(D - 1) z`, where `z` is one coordinate of a uniform unit vector in `R^(D-1)`. The probability that a decision at slack `eps0` is wrong on its side is therefore the exact one-sided tail

```
delta(eps0, D) = 1/2 · I_{1 - eps0^2/(D-1)}((D - 2)/2, 1/2)
```

(a regularized incomplete beta function), not a loose constant. `range_search_params::failure_probability` is this budget per pair and per decision side; with `L` code levels in use, each level gets `failure_probability / L` (a union bound), and `eps0` is found by inverting the tail at the padded dimension. The probability is over the rotation drawn once at build: for a given index the failing pairs are fixed and may be correlated. What is checked empirically is the recall of held-out queries and the precision. The default rotator is a dense Haar rotation; for the fast Hadamard-and-Kac rotator the same value is the Haar-model budget, checked empirically. PQR-Search [5] computes per-pair failure probabilities from the exact error distribution in the same way.

### Exact mode

With `exact = true`, every pair accepted from its codes is also compared against its row, so every returned pair is a true match: precision is 1 against float64 distances between the fp32 query and the stored rows, at the float radius. Only "out" decisions remain probabilistic. It costs the row reads of the accepted pairs.

### Placement

The planes, their factors, the id map and the rows can be placed independently:

- the leading planes in device memory (the first scan reads them), the next in pinned host memory, read over PCIe by the refine levels, and the rest in a level file (`write_level_file`, attached with `update_levels`, its `host_levels` and an `io_mode`), from which a refine level gathers the records of its undecided pairs before it runs;
- the rows the exact level reads in device memory, pinned host memory, or a file of raw row-major rows starting at an offset (for example a cuvs-bench `.fbin` / `.f16bin` file after its header; the file is not copied or rewritten). A row file's `io_mode` says how a search gets its rows: `buffered` (the default) reads them through the page cache, `direct` with `O_DIRECT` where the file system supports it, and `pinned` reads the whole file into pinned host memory the index owns when it is attached. File rows are read into pinned staging buffers by at most `io_threads` threads, each with one read in flight: the searching thread and threads that the file's reader starts on its first gather and keeps.
- the id map (index position to dataset row) in device memory or pinned host memory (`id_map`), 4 bytes per row (an index holds at most 2^31 - 1 rows): half the 8 bytes of an int64 map, 4 GB less at a billion rows. On Deep-1B (one GPU, batches of 128, the rows in pinned host memory) that lets the index keep its id map in device memory on one 32 GB GPU (26,946 MiB for the index, a peak of 31,711 MiB of the GPU's 32,623 MiB), and costs no measurable speed: 1.01x the queries per second of an int64 map on the same lists at about 10 and about 1,000 neighbors per query (full passes, 2 runs each; 95% intervals [0.993, 1.028] and [0.986, 1.035]), with identical answers.

The Deep-100M measurements in this section were taken on an AWS g7.4xlarge instance: one NVIDIA RTX PRO 4500 Blackwell GPU (32 GB), with the rows on the instance's local NVMe drive, which sustains at most about 250,000 reads per second (4 KiB and 8 KiB reads alike). The Deep-1B measurements were taken on an AWS g7.24xlarge instance, on one of its four GPUs of the same type, with the rows on its local NVMe drive.

`buffered` serves the rows the page cache holds from RAM instead of the drive, so it is fastest when queries share rows: repeated queries, or the queries of a batch whose answers overlap. Readahead is off (`POSIX_FADV_RANDOM`), so a cold `buffered` search reads the same device bytes as `direct`: with the kernel's default readahead, the same searches read 12-35% more from the drive and took as much more page cache, for no speed-up. On Deep-100M (96-dimensional fp16 rows on one NVMe drive, levels {2,2,2}, batches of 128 queries), uncapped searches, whose row reads dominate their time, ran 1.5-3x faster `buffered` than `direct` from a cold page cache (the queries of a batch share pages) and 4-7x faster warm; best-k searches and single queries gained 5-26% warm. The cost is the RAM the page cache takes (up to the file's size, reclaimable and shared with every other process) and about a microsecond of CPU per 4 KiB page copied from it. `direct` takes as long cold as warm and uses no page cache: use it for predictable cold latency, when other processes need the RAM, or to measure the drive's worst case. `pinned` holds the whole file in pinned RAM and reads nothing during a search. Every mode gives the same answers. Report a measurement with its mode and, for `buffered`, whether the page cache was cold (dropped before the run) or warm.

Rows can be attached in dataset order (`row_order::dataset`, the default: row `i` is the dataset's row `i`, as in a cuvs-bench base file) or in the index's order (`row_order::index`: row `p` is the row at index position `p`, so each list's rows are contiguous). Both give the same answers. In the index's order the rows a batch takes from a list share pages and coalesce into fewer reads, so with rows much smaller than a page a search reads fewer pages: on Deep-100M (192-byte rows, levels {2,2,2}, batches of 128, `direct`) uncapped searches ran 2.3-2.5x faster `direct` and 2.3-2.8x `buffered` from a cold page cache, reading 27-30% and 48-56% fewer bytes from the drive, and best-k searches, which read few rows, gained 2-3%. It pays when rows are much smaller than a page and a batch takes many rows from each list it reads. `build` writes an index-ordered file when `row_file_path` is set, and `reorder_rows` writes one from a dataset-order file, reading it in order once per range of positions that fits its host buffer (by default a quarter of the available host memory; pass `buffer_bytes` to bound it further). Both write `path.tmp` and rename it when complete. The file is a cuvs-bench `.fbin` / `.f16bin` file whose row `p` is the row at position `p`, so ids computed from it are positions. Attaching a file checks its order: the build records two rows whose records differ between the orders, so a file attached in the wrong order is rejected, even with duplicated rows. The index-ordered file can then be the only copy of the rows; a caller that reads rows by dataset id finds them with `row_positions`. The index has no `extend`, so positions do not change after the build.

A level file holds every refine level of one index (a 4 KiB header, then each level's records in position order, one 4 KiB page per record read) and serves any `device_levels`. The levels are placed in level order: `device_levels` in device memory, the next `host_levels` (a `level_file` field) read from the file into pinned host memory when it is attached, and the rest read from the file while searching, `buffered` or `direct`. The index frees the pinned host memory of the levels on the file: at a billion rows with levels {2,2,2}, levels 1 and 2 take about 128 GB of pinned memory. `host_levels` makes the file a middle tier: the leading refine levels stay pinned and only the later ones, which see fewer pairs, are read from the drive. A refine level then reads one page for each distinct position its pairs need, and these reads are not pruned, so a level file is a capacity option, not a speed option: use it when the refine levels do not fit in host RAM. On Deep-100M {2,2,2} (batches of 128 queries, rows read `direct` in the index's order), a level file read `direct` ran at 0.26-0.28x the speed of pinned levels uncapped and 0.06x for best-k 100, at the drive's ceilings of reads per second and bandwidth; read `buffered` from a warm page cache it ran at 0.67-0.86x, and it freed the 12.8 GB of pinned levels. At a billion rows (Deep-1B, levels {1,3,2} with packed records, level 0 in device memory, batches of 128 queries, one GPU, the process limited to 128 GiB of host memory, the rows and the level file read `buffered`), `host_levels` = 1 (level 1 pinned, level 2 on the file) ran 2.40x the queries per second of every refine level on the file at a radius of about 1,000 neighbors per query (2 runs) and about 3.5x at about 10 (3.47x and 3.52x in two runs; full passes over 4,992 queries), with the same recall and 72-75% fewer reads from the file per query. Locking level 1's records in the page cache instead (`mlock`, with every refine level still read through the file's reader) gained at most 13%. The attach checks the file against the index (its shape, level schedule, record layout and sampled level-0 codes) and its sampled records against the hashes in its header. The build pins the refine levels either way, so the build host must hold them; a search host that cannot loads the index with `deserialize(..., level_file{...})`, which skips the levels' arrays in the index file and allocates only its `host_levels`.

A search with file rows synchronizes once per call. To overlap the reads of one batch with the GPU work of the next, run two host threads, each with its own `raft::resources` and stream, on the same `const` index; cuvs-bench does this in throughput mode with `--threads=2`. RaBitQ-SSD [3] keeps a code prefix in DRAM to prune SSD reads for top-k search.

## Benchmarking

[cuvs-bench](/user-guide/benchmarking-guide/cu-vs-bench-tool) has a range search mode with tie-tolerant range metrics; see [Range search benchmarks](/user-guide/benchmarking-guide/cu-vs-bench-tool/range-search).

## References

1. Jianyang Gao and Cheng Long. *RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical Error Bound for Approximate Nearest Neighbor Search.* SIGMOD 2024. arXiv:2405.12497.
2. Jianyang Gao, Yutong Gou, Yuexuan Xu, Yongyi Yang, Cheng Long and Raymond Chi-Wing Wong. *Practical and Asymptotically Optimal Quantization of High-Dimensional Vectors in Euclidean Space for Approximate Nearest Neighbor Search.* SIGMOD 2025. arXiv:2409.09913.
3. Yuexuan Xu, Jianyang Gao, Michael Norris, Alibek Zhakubayev, Pankaj Singh, Junjie Qi, Matthijs Douze and Cheng Long. *RaBitQ-SSD: Split Codes and Pipelined I/O for SSD-Resident Vector Search.* arXiv:2610.02652, 2026.
4. Jifan Shi, Jianyang Gao, James Xia, Tamás Béla Fehér and Cheng Long. *GPU-Native Approximate Nearest Neighbor Search with IVF-RaBitQ: Fast Index Build and Search.* PVLDB 19(11), 2026. arXiv:2602.23999.
5. Woong-Kee Loh and Suan Lee. *Per-Query Recall Guarantees for Approximate Nearest Neighbor Search in Dynamic Vector Databases.* arXiv:2611.07579, 2026.
6. S. Horchidan, F. Zeiher, H. Boström and P. Carbone. *ConANN: Conformal Approximate Nearest Neighbor Search.* PVLDB 19(1):29–42, 2025.
7. Hui Li, Shiyuan Deng, Xiao Yan, Xiangyu Zhi and James Cheng. *SAQ: Pushing the Limits of Vector Quantization through Code Adjustment and Dimension Segmentation.* SIGMOD 2026. arXiv:2509.12086.
