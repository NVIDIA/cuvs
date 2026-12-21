# Range Search Benchmarks

cuvs-bench can benchmark [range search](/user-guide/api-guides/indexing-guide/range-search): for every query, every indexed vector within the query's radius. Range mode uses the same tool, configuration files, build step, throughput and latency modes, and CSV export as top-k search; what changes is the ground truth, the search call and the metrics.

## Running a range benchmark

A dataset is ready for range search when its entry in `datasets.yaml` has a `range` block (below). Pass the name of one of its radii with `--range-radius`:

```bash
python -m cuvs_bench.run --dataset wiki_all_10M-inner --dataset-path datasets/ \
    --algorithms cuvs_ivf_flat --groups range --range-radius r10 \
    -k 10 --batch-size 128 --search-mode throughput
```

`-k` (`--count`) is not used in range mode. The build step is unchanged. Algorithms with a range search of their own (`cuvs_ivf_flat`, `cuvs_ivf_rabitq_bitplane`) use it; every GPU top-k algorithm can also run in range mode through the [top-k path](#top-k-algorithms-in-range-mode). Search results are written as `<algo>,<group>,<radius>,bs<batch size>.json` (and the exported `.csv` files), next to a `.latencies.jsonl` file with the latency of every batch.

## The `range` block of a dataset

```yaml
- name: wiki_all_10M-inner
  dims: 768
  base_file: wiki_all_10M-inner/base.f16bin
  query_file: wiki_all_10M-inner/queries.f16bin      # top-k mode
  distance: inner_product
  range:
    tie_tolerance: 0.0001
    query_file: wiki_all_10M-inner/range/queries.test.fbin          # range mode queries
    tune_query_file: wiki_all_10M-inner/range/queries.tune.fbin     # for calibration at build time
    tune_groundtruth_file: wiki_all_10M-inner/range/groundtruth.range.r10k.tune.bin
    radii:
      - name: r10
        radius: 0.6824
        groundtruth_file: wiki_all_10M-inner/range/groundtruth.range.r10.test.bin
      - name: knn100
        radii_file: wiki_all_10M-inner/range/radii.knn100.test.fbin   # one radius per query
        groundtruth_file: wiki_all_10M-inner/range/groundtruth.range.knn100.test.bin
```

| Key | Meaning |
| --- | --- |
| `tie_tolerance` | Pairs within this distance of the radius count either way (see the metrics below). |
| `query_file` | Queries of range mode, if not the dataset's `query_file`. Range mode searches `half` datasets with float queries, so float queries can be kept at full precision here. |
| `tune_query_file`, `tune_groundtruth_file` | Tuning queries and their ground truth at the loosest radius, for algorithms that calibrate their probe margins when the index is built. Keep them disjoint from the queries that are evaluated. |
| `radii` | Named radii: a fixed `radius`, or a `radii_file` with one radius per query (a `[n_queries, 1]` float32 `.fbin`), and the `groundtruth_file` of the queries at that radius. |

`cuvs_bench.generate_groundtruth` writes this block for the files it generates to `range_dataset.yaml` in its `--output` directory. Its paths are relative to the benchmark's `--dataset-path`, as the paths of `datasets.yaml` are (`wiki_all_10M-inner/range/queries.test.fbin`), so the block can be added to `datasets.yaml` as it is; the generator's `--dataset-path` option gives that directory (see its options below).

The radius uses the dataset's distance: the inner product for `inner_product` (a pair is in range when its inner product is at least the radius), the squared distance for `euclidean` (in range when at most the radius).

## Metrics

Range mode reports these counters, computed from one untimed pass over every full batch of the query set after the timed loop (in the first of the runs Google Benchmark makes of a benchmark; later runs report the same counters):

| Counter | Definition |
| --- | --- |
| `Recall` | Tie-tolerant pair recall: found must-find pairs over all must-find pairs. It keeps the meaning of the x-axis of the Pareto plots. |
| `recall_mean`, `recall_p01` | Mean and 1st percentile of the per-query tie-tolerant recall. A query with nothing to find counts as recall 1. |
| `share_q_recall_ge_0.99` | Share of queries whose tie-tolerant recall is at least 0.99, and `meets_target` = whether this share is at least 0.99. |
| `precision` | Tie-tolerant precision: share of returned pairs that are within the radius widened by the tolerance. |
| `pair_recall_strict`, `precision_strict` | The same with no tie tolerance. |
| `answer_mean`, `answer_max`, `returned_mean` | True answer sizes and returned answer sizes. |
| `Latency_p50`, `Latency_p99` | Percentiles of the per-batch latency (with the default per-iteration synchronization). |
| `GPU_p50`, `GPU_p99` | Percentiles of the per-batch GPU time, from events recorded on the algorithm's stream around each call. |
| `Latency_all_mean`, `Latency_all_p50`, `Latency_all_p99`, `GPU_all_p50`, `GPU_all_p99` | The same over the quality pass, which searches every full batch of the query set once (the timed loop repeats the first batches it reaches in its time budget). |
| `rerun_queries`, `rerun_overflow`, `rerun_incomplete` | Queries searched a second time in the timed loop: in all, because their output did not fit (`overflow`), and because an internal buffer of the algorithm did not fit (`incomplete`). |
| `probe_rule` | Calibrated probe margins: the rule calibration chose, `0` the gap rule, `1` the list-adaptive cap rule (IVF-Flat). |
| `answers_<lo>_<hi>_n`, `_p50`, `_p99` | The quality pass's batch latencies by answer size (true pairs per query of the batch: 0, 1–99, 100–999, 1k–10k, 10k–100k, ≥ 100k): how many batches, and their median and 99th-percentile latency, so that typical queries and the heavy tail are reported apart. |
| `duplicate_share` | Share of the returned pairs that repeat a pair of the same query; repeated pairs count once in the recall and precision. |
| `truncated_share` | Top-k path only: share of queries whose `topk` candidates are all in range, so the answer may have been cut at `topk`. |
| `page_cache_share_start` | A search that reads files (see `cache` below): the share of the files' pages in the page cache when the timing starts (0 after a cold eviction). |
| `files_o_direct` | A search that reads files: 1 if it reads every file with `O_DIRECT` as it takes effect, 0 if it reads any through the page cache (`buffered`, or `direct` on a file system without `O_DIRECT`, where the reads fall back to the page cache). |

With radius `r` and tolerance `tol`, a pair is *must-find* if it is inside the radius by more than `tol`, and *acceptable* if it is inside the radius widened by `tol`; a returned pair within `tol` of the radius on either side is therefore neither a miss nor a false positive. Radii are compared as float32 values.

A search parameter `timed_queries: N` makes the timed loop cycle over the first `N` queries only (in whole batches), for example to time the same queries as another benchmark; the quality counters always cover every query.

**Page cache.** A search that reads files while it searches (bit-plane `rows: file` with `io_mode` `buffered` or `direct`: the base file, or the index-ordered file with `row_order: index`; bit-plane refine levels on a level file, `host_levels` below the refine levels past `device_levels`, read `buffered` or `direct`: the level file) must state its page-cache protocol, `cache: cold` or `cache: warm`; a run without it fails. Every number of such a run is a cold or a warm number:

- `cold`: the files' pages are evicted from the page cache before every timed call and every call of the quality pass, and once before an open-loop experiment (outside the timing, `posix_fadvise(POSIX_FADV_DONTNEED)` on these files only: no privileges needed, no other file touched). A call still shares the pages it reads itself. `DONTNEED` cannot evict pages that another process has mapped, nor dirty pages; `page_cache_share_start` (0 after a full eviction) is the check.
- `warm`: every timed query is searched once before the timed loop, so that the pages they read are in the page cache as far as memory allows.

With `io_mode: direct` the reads bypass the page cache, so a warm run is the cold run (the packaged constraint drops it); `direct` numbers are the worst case to publish next to `buffered` ones. For a search that reads no file the key is ignored. With more than one search thread (`--search-mode throughput`), one thread's eviction would drop pages that another thread is reading in the middle of its call: `buffered` with `cache: cold` needs one search thread, and fails with more. Files read `direct` are evicted once before the timed loop and once before the quality pass, with any number of threads. That holds where `O_DIRECT` takes effect: on a file system without it the reads fall back to the page cache, and the run is treated as `buffered` (evicted before every call, one search thread), with `files_o_direct` 0. `buffered` with `cache: cold` also needs the per-batch synchronization (no `--no-lap-sync`).

The output buffers of every batch are sized from the ground truth (the largest answer of any batch, with room for false positives). An algorithm whose answer does not fit searches the affected queries again into its own storage; this is timed and counted in `rerun_queries`.

To run the range search benchmarks on public datasets end to end, see [Reproducing the Range Search Benchmarks](/user-guide/benchmarking-guide/cu-vs-bench-tool/reproducing-the-range-search-benchmarks).

`--search-mode throughput --search-threads 2` runs two host threads, each with its own resources and CUDA stream, on one index, so the work of two batches overlaps (for example the file reads of one batch with the GPU work of the other).

## Ground truth

The ground truth of a radius uses the big-ann-benchmarks range result layout (the format of the SSNPP range-track ground truth), little-endian:

```
int32 n_queries, int32 total, int32 counts[n_queries], int32 ids[total], float32 distances[total]
```

`counts` holds the number of pairs of every query (the CSR row offsets are its prefix sums). For answers or datasets past `INT32_MAX` there is a 64-bit variant, `int64 n_queries, int64 total, int64 counts[n_queries], int64 ids[total], float32 distances[total]`; as for the `.fbin` headers, the layout is detected from the file size. The file of a radius holds every pair within the radius widened by the tie tolerance, so that the tie-tolerant metrics are exact.

`generate_groundtruth` writes it:

```bash
python -m cuvs_bench.generate_groundtruth datasets/wiki_all_10M-inner/base.f16bin \
    --queries=datasets/wiki_all_10M-inner/queries.fbin \
    --output=datasets/wiki_all_10M-inner/range --metric=inner_product \
    --range-radii=r10=0.6824,r100=0.6252,r1k=0.5593,r10k=0.4785 \
    --range-per-query-k=knn100=100
```

| Option | Meaning |
| --- | --- |
| `--range-radii` | Fixed radii, `NAME=VALUE` pairs. |
| `--range-radii-from-k` | Radii at the median, over the tuning queries, of the k-th neighbor's distance, rounded to four decimals, `NAME=K` pairs. |
| `--range-per-query-k` | Per-query radii at each query's exact k-th neighbor distance, `NAME=K` pairs. |
| `--range-tie-tolerance` | The tie tolerance (default `1e-4`). |
| `--range-tune-fraction`, `--range-split-seed` | The tune / test split of the queries (default half, seed 5757; `0` disables the split). |
| `--row-range START:END` | Scan only these rows (ids stay global), to shard the ground truth of a large dataset over GPUs or hosts. Needs fixed radii (`--range-radii`). |
| `--range-merge SHARD_DIR ...` | Merge the outputs of `--row-range` runs into `--output`. A range answer is the union of its answers on the row ranges, so the merged files are the files of one run over every row. |
| `--dataset-path` | The `--dataset-path` of the benchmark runs: the paths written to `range_dataset.yaml` are relative to it. Default: the parent of the dataset file's directory, which is the `<dataset-path>/<name>/` layout of cuvs-bench; with `--range-merge`, the parent of the `--output` directory's parent. |

It scans the whole dataset with float32 products, keeps every pair whose float32 distance can be within the loosest bound given its rounding error, and re-scores in float64 every pair whose float32 distance is that close to a decision bound, so the in-range decisions are exact for the float32 radii. It writes the ground truth of every radius for all queries and for each split, the split query files, the per-query radii, a `range_groundtruth.json` with the answer-size statistics, and a `range_dataset.yaml` with the `range` block to add to `datasets.yaml`.

To search by cosine with `inner_product`, make unit-normalized copies first:

```bash
python -m cuvs_bench.get_dataset.normalize_bin base.fbin base.f16bin
```

## Top-k algorithms in range mode

A search parameter `topk` runs any GPU top-k algorithm in range mode, as many systems serve range queries today: search the `topk` nearest candidates of every query, optionally score them exactly against the dataset rows, and keep the candidates within the radius. The whole pipeline is timed.

| Search parameter | Meaning |
| --- | --- |
| `topk` | Number of candidates of the top-k search. It caps the answer of every query; `truncated_share` reports the queries that hit the cap. |
| `refine` | `true`: score the candidates exactly (fp32 accumulation on the GPU, against the dataset rows placed by `refine_rows`) before the cut. `false` (default): cut on the algorithm's own distances. With `refine: true`, the algorithm's `refine_ratio` above 1 is rejected: this re-score replaces the algorithm's own refine, and can move the rows that refine would read. |
| `refine_rows` | With `refine: true`, where the re-score reads the dataset rows: `device` (a copy in GPU memory), `host` (pinned host memory, read over PCIe; moving the rows there frees their GPU copy, and it is rejected for an algorithm whose search reads its base set from GPU memory) or `auto` (default). `auto` is `device`, except for `cuvs_cagra` and `cuvs_ivf_pq` (whose own refine this re-score replaces) with one search thread: when the GPU copy leaves too little memory for the untimed set-up (the copy itself, the output buffers or one untimed search), the rows move to pinned host memory, the move is logged with its reason, and the later runs of the configuration keep them there (as do the later configurations of the same index when the copy itself did not fit). Otherwise a refine whose GPU copy does not fit fails with "refine does not fit". The counter `refine_rows_host` is 1 when the re-score read the rows from pinned host memory, 0 when it read them from GPU memory. |

The other search parameters are the algorithm's. `topk` and `refine` are grid parameters like any other: the `range_topk` groups of `cuvs_ivf_pq`, `cuvs_cagra`, `cuvs_ivf_flat`, `cuvs_brute_force` and `cuvs_ivf_rabitq` sweep `topk` up to 262,144 with refine on and off. The direction of an algorithm's distances (for example a negated inner product) is detected from its first batch and reported as `distance_sign`.

## Result cap

The native range searches take a per-query cap, `max_k` (IVF-Flat and the bit-plane index; not with `shards` yet). See "Result cap" in `cuvs/neighbors/range_search.hpp` for the contract:

- A query returns at most `max_k` of its in-range pairs. With `select: any` (the default) these are any `max_k` of them, not the nearest, sorted by dataset id; with `select: best`, the `max_k` nearest, sorted from the nearest (ties by the smaller dataset id). A query with more is reported `truncated`. A row of at most `max_k` pairs is the uncapped answer.
- Bit-plane `exact_totals` (default `false`): a query that holds `max_k` decided pairs stops resolving its other candidates (no refine levels, exact level or file reads for it), so its count is a lower bound. With `true`, every candidate is decided, the counts are exact, and the reads are those of the uncapped search. IVF-Flat counts are always exact, and IVF-Flat still scans every probed row.
- `max_k: 0` is the uncapped search (the reference row of a cap grid).

The top-k path at `topk = k` is the stock counterpart: its rows also hold at most k pairs (the nearest k within the radius, as far as its top-k search finds them). `select` applies to the native searches only; the shards do not take `select: best` yet, and a grid keeps `any` without a cap (`max_k: 0`, where `best` would only sort the full answer).

**Caps from the answer sizes.** A `max_k` or `topk` value `median_x<N>` is resolved when the run starts:
- It is N times the median answer size of the tuning queries at the run's radius (counted in the dataset's `tune_groundtruth_file`), rounded up, at least 1.
- A value whose k exceeds the largest answer of the evaluation queries is dropped, because the cap would cut nothing. A repeated k runs once.
- The grid (median, every k, the values dropped) is written to `result/search/cap_grid,<radius>.json`, and every result records `max_k_median_multiple` and `tune_median_answer`.
- It needs a fixed radius (not per-query radii).

**Counters of a capped run** (a `max_k` above 0, or the top-k path):

| Counter | Meaning |
| --- | --- |
| `truncated_share` | Queries reported `truncated` (the top-k path: rows that hold `topk` pairs). |
| `total_lower_bound_share` | Truncated queries whose count is a lower bound (the bit-plane index without `exact_totals`). |
| `capped_recall`, `capped_recall_mean`, `capped_share_q_recall_ge_0.99`, `capped_meets_target` | Quality against the capped truth. A query whose stored ground truth (within the radius widened by the tie tolerance) has at most k pairs must return it whole, and is scored as without a cap. Any other query must return min(k, its pairs within the tightened radius) pairs within the widened radius: \|returned ∩ truth\| / min(k, \|truth\|). |
| `best_recall`, `best_recall_mean`, `best_share_q_recall_ge_0.99`, `best_meets_target` | `select: best` and the top-k path: quality against the nearest pairs within the radius. A query whose stored ground truth has at most k pairs is scored as above. Any other query must return pairs within the widened radius at least as near as its k-th nearest stored pair (widened by the tie tolerance on both sides, the same tolerance as the capped truth): \|returned ∩ those\| / min(k, \|truth\|), with \|truth\| the pairs within the radius tightened by the tolerance, at most 1. Ties at the k-th distance can make that set larger than k; the returned pairs need only be a subset of it. |
| `precision`, `precision_strict` | Subset correctness: the returned pairs within the radius (with and without the tie tolerance). |
| `file_reads_per_query`, `file_bytes_per_query` | With `rows: file`: the process's read calls and storage bytes over the quality pass, per query (one read per row; `O_DIRECT` reads count their whole blocks). |

The uncapped counters (`Recall`, `share_q_recall_ge_0.99`, `meets_target`) still compare with the full answer, so a capped row meets the target when `capped_meets_target` is 1 (`best_meets_target` against the nearest pairs). In the exported CSV files, parameters with text values (such as `select`) are in the `search_label` column, and `max_k_median_multiple` gives a cap as a multiple of the median answer. The answer-size buckets (`answers_*`) show the heavy-tail queries' latency, capped against uncapped.

The packaged cap groups: `range_cap` and `range_file_cap` (bit-plane), `range_cap` (IVF-Flat), and `range_topk_cap` (`cuvs_ivf_flat`, `cuvs_ivf_pq`, `cuvs_brute_force`, `cuvs_cagra`, `cuvs_ivf_rabitq`). They use `max_k` / `topk` in {0 (native only), `median_x1`, `median_x10`, `median_x100`}.

## Algorithms

| Algorithm | Range groups | Parameters |
| --- | --- | --- |
| `cuvs_ivf_flat` | `range`, `range_all_lists`, `range_calibrated`, `range_cap` (its range search); `range_topk`, `range_topk_cap` | search: `max_k` and `select` (see [Result cap](#result-cap)), `cuda_graph` (replay each batch size's call from a CUDA graph, captured after a warm-up call with a stream-ordered workspace), `probe_margin` (probe a list when its gap to the radius is at most this margin; omitted, every list is probed) or `calibrated: true`; build: `calibrate: true`, `calib_coverage`, `calib_alpha` |
| `cuvs_ivf_rabitq_bitplane` | `range`, `range_file`, `range_file_order`, `range_levels_file`, `range_large`, `range_records`, `range_scan_kernels`, `range_shards`, `range_cap`, `range_file_cap` | see [The bit-plane index](#the-bit-plane-index) |
| `cuvs_ivf_pq`, `cuvs_cagra`, `cuvs_brute_force`, `cuvs_ivf_rabitq` | `range_topk`, `range_topk_cap` | the algorithm's search parameters, `topk`, `refine` (`cuvs_cagra` without `itopk`: the range mode's configuration sets `itopk` to `topk` when `topk` is above CAGRA's default of 64; top-k runs are unchanged) |

Calibration at build time uses the dataset's `tune_query_file` and `tune_groundtruth_file`, at every fixed radius of the dataset, and is saved next to the index file (`<index>.range_calibration`).

GPU memory: cuvs-bench allocates through an RMM pool on every device (one per device for the multi-GPU shards), created with a fixed 1 GiB initial size and no maximum. When the pool needs more, it grows by the larger of the request and its current size, so it can reserve well beyond what the index uses: a 14 GB bit-plane shard (the size `bitplane_memory()` reports, which the load matches exactly) left a 22 GB pool (1 + 2 + 8 + 11 GB), and the free part then serves the search workspace. For an index close to the GPU's memory, the run needs a sized initial pool or capped growth. cuvs-bench has no option for either: the pool is created in `cpp/bench/ann/src/cuvs/cuvs_ann_bench_utils.h` (and `cuvs_ivf_rabitq_bitplane_shards.h` for the shards), so changing it means changing that code.

### The bit-plane index

The bit-plane index does not store its rows: the benchmark attaches the base set to it before searching, placed as the search key `rows` says. The packaged groups of `config/algos/cuvs_ivf_rabitq_bitplane.yaml`:

| Group | What it measures |
| --- | --- |
| `range` | Everything in GPU memory: `bits_per_dim` 2 / 4 / 6 with balanced and Lloyd lists, calibrated; calibrated and certified probing, exact off and on, CUDA graphs off and on, the level-0 scans `auto` and `mma` (`mma` with the group size chosen, 16 or 32 queries per group), and the exact level regrouped by row and not (`exact_regroup`, batches of at least 64 queries without CUDA graphs). |
| `range_file` | Level 0 in GPU memory, the refine levels in pinned host memory, the rows read from the base file in place (`rows: file`): an index larger than GPU memory. Lloyd and balanced lists; rows read `buffered` (cold and warm) and `direct`. |
| `range_file_order` | The rows on file in the index's order against dataset order (`row_order: index` and `dataset`), on one index with Lloyd lists whose build also writes the index-ordered file; rows read `buffered` (cold and warm) and `direct`. |
| `range_large` | A billion rows on one 32 GB GPU: a 1-bit level 0 with fp16 factors in GPU memory; the refine levels, their factors and the id map in pinned host memory; rows from the file or from pinned host memory. |
| `range_records` | The refine-record layouts against each other (`refine_records: aligned` and `packed`), with the refine levels in pinned host memory. |
| `range_levels_file` | The refine levels on a level file against pinned host memory (`host_levels` 2, 1 and 0: the refine levels all pinned, level 1 pinned with level 2 on the file, all on the file), on one Lloyd index whose build writes the index-ordered row file and the level file; rows read `direct` in the index's order throughout; the level file read `direct`, and `buffered` cold and warm; uncapped and at `max_k` 100 (`select: any` and `best`). |
| `range_scan_kernels` | The level-0 scan kernels (`dp4a`, `mma`) against each other, with a 1-bit and a 2-bit level 0. |
| `range_shards` | One index per GPU over row ranges (`shards: 4`); see [Shards](#shards). |
| `range_cap`, `range_file_cap` | The result cap: Lloyd lists, without a cap and at 1, 10 and 100 times the median answer, with and without exact totals; in GPU memory, and with the rows read from the base file. See [Result cap](#result-cap). |

Build keys:

| Key | Values (default) | Meaning |
| --- | --- | --- |
| `nlist` | (1024) | Number of IVF lists. |
| `bits_per_dim` | (6) | Code bits per padded dimension. |
| `level_bits` | `"1,3,2"` or `[1, 3, 2]` (2-bit levels) | The bits of every code level, most significant first; they sum to `bits_per_dim`. Level 0, the scanned level, has 1, 2 or 4 bits; later levels 1 to 4. |
| `level0_factors` | `float32`, `float16` (`float32`) | Storage of level 0's correction factors; `float16` takes 8 bytes per row and keeps the decisions rigorous. |
| `refine_records` | `aligned`, `packed` (`aligned`) | The padding of each row's record in the refine levels: to a multiple of 32 bytes, the sector the GPU reads (`aligned`: a record starts a sector, the fastest reads), or of 16 bytes (`packed`: almost no memory over the codes and factors, slightly slower reads). It matters with the refine levels in pinned host memory (`device_levels`); with every level in GPU memory both layouts search as fast. |
| `device_levels` | (0: all) | The leading code levels kept in GPU memory; the rest in pinned host memory. |
| `id_map` | `device`, `host` (`device`) | Where the position-to-id map lives. |
| `kmeans_type` | `balanced`, `lloyd` (`balanced`) | The k-means that trains the lists. |
| `niter` | (20) | k-means iterations. |
| `max_train_points_per_cluster` | (256) | k-means training rows per list. |
| `rotation` | `haar`, `fht_kac` (`haar`) | The random rotation; the failure probabilities hold for `haar`. |
| `fast_quantize` | (`true`) | One pre-estimated scaling factor per vector (faster build). |
| `seed` | | Seed of the rotation and the k-means. |
| `encode_batch_size` | | Rows encoded per batch at build time. |
| `calibrate`, `calib_coverage`, `calib_alpha` | | Calibrate the probe margins at build time, as for IVF-Flat. |
| `row_file_path` | | A file of the rows in the index's order, for `row_order: index`: a cuvs-bench binary file whose row `p` is the row at the index's position `p`, so a list's rows are contiguous. A relative path is taken from the base file's directory. The build writes it (`.tmp`, synced, renamed), and the build time includes the write; give each build its own file. It must not be the base file (the build fails). Not with `shards`. |
| `level_file_path` | | A file of the refine levels (the levels past level 0; see `level_file` in `cuvs/neighbors/ivf_rabitq_bitplane.hpp`), for `host_levels` below the refine levels past `device_levels`. Relative to the base file's directory; the build writes it after the index is built (the build time includes the write). It needs `device_levels` of at least 1. A saved index with a level file is loaded without its refine levels (no pinned host memory for them), and each search attaches them as it asks: it reads its `host_levels` into pinned host memory. It must not be the base file or the row file. Not with `shards`. |
| `reorder` | (`false`) | Write `row_file_path` with the library's `reorder_rows` from the base file once the index is built, instead of in the build (the same bytes; it reads the whole base file, so not with a subset). |
| `shards` | (1) | One index per GPU over row ranges; see [Shards](#shards). |

Search keys:

| Key | Values (default) | Meaning |
| --- | --- | --- |
| `calibrated` | (`false`) | Probe by the margins calibrated at build time. |
| `probe_margin` | | Probe a list when its bound can come within this margin of the radius. Without `calibrated` or `probe_margin`, the certified rule probes every list whose bound can reach the radius. |
| `failure_probability` | (1e-5) | Per-pair, per-side failure probability of the code levels' bounds. |
| `exact` | (`false`) | Compare every pair accepted by a code level with its row, so that every returned pair is in range. |
| `band_capacity` | (0: automatic) | Per-query capacity of the buffers of undecided pairs between the levels; a query that overflows is searched again. |
| `max_batch` | (0: automatic) | The most queries planned and scanned at once; smaller batches take less workspace. |
| `kernel` | `auto`, `dp4a`, `mma` (`auto`) | The level-0 scan kernel; every choice returns the same answer. `auto`: chosen per list by the number of the batch's queries probing it (dp4a up to 4 queries, 16-query tensor-core groups up to 16, 32-query groups above when the batch has more than 16 queries); an explicit kernel or group applies to every list. |
| `scan_group_size` | (0: chosen per list with the automatic kernel (see above), from the batch size with an explicit kernel) | Queries per work group of the level-0 scan: 1, 2, 4 or 8 with `dp4a`, 16, 32 or 64 with `mma`. In a grid the search constraint keeps each non-zero size with its kernel (`auto` with a non-zero size runs that size's kernel, so only the named pair is kept); 0 is valid with every kernel. |
| `rows` | `device`, `host`, `file`, `mapped` (`device`) | The rows the exact level reads: copied to GPU memory once (`device`); a pinned host copy read over PCIe (`host`); read in place from the dataset's base file (`file`); the base file's mapping registered read-only and read over PCIe (`mapped`: no copy, but the registration pins every page of the file in host memory, the footprint of `host`, and needs a GPU and driver that support read-only registration). |
| `io_mode` | `pinned`, `buffered`, `direct` (`buffered`) | `rows: file`: how the rows are read. `pinned` loads the whole file range into pinned memory the index owns when the rows are attached (no file reads while searching; the footprint of `host`). `buffered` reads through the page cache: rows read before come from memory, at the cost of page-cache memory (reclaimable, shared with other processes) and one more copy into pinned staging. `direct` reads with `O_DIRECT` where the file system supports it: no page cache, the same latency cold and warm. |
| `io_threads` | (0: four times the hardware threads, 16 to 64) | `rows: file`: the most `pread` threads of one search call. |
| `row_order` | `dataset`, `index` (`dataset`) | `rows: file`: the order of the rows read. `dataset` reads the base file; `index` reads the build's `row_file_path`, where the rows a batch takes from a list share pages and coalesce into fewer reads (it gains where rows are much smaller than a page). Both give the same answers; the index checks the file against the rows it was built from, so a file in the wrong order fails. `index` without `row_file_path`, or without `rows: file`, is an error. Not with `shards`. |
| `host_levels` | 0 to the refine levels past `device_levels` (all of them) | The refine levels past `device_levels` kept in pinned host memory; the levels after them are read from the build's `level_file_path` while searching (with 0, every refine level is). With a level file the pinned levels are read from it when the search attaches them, and again when `host_levels` changes (or, with levels on the file, `levels_io_mode` or `io_threads`). A value below the refine levels without `level_file_path`, or above them, is an error. Below the refine levels: not with `cuda_graph`; not with `shards`. |
| `levels_io_mode` | `buffered`, `direct` (`buffered`) | Refine levels on the level file: how it is read while searching, as `io_mode` reads a row file (`host_levels` gives the levels in pinned host memory); the reads use `io_threads`. A level file is a capacity option: the search reads far more than the rows alone. |
| `cache` | `cold`, `warm` | `rows: file`, or refine levels on the level file, read `buffered` or `direct`: the page-cache protocol, required; see [Page cache](#metrics). |
| `cuda_graph` | (`false`) | Replay each batch size's call from a CUDA graph, captured after a warm-up call; not with `rows: file`, refine levels on the level file or `shards`. |
| `max_k` | (0: no cap) | At most `max_k` pairs per query; see [Result cap](#result-cap). Not with `shards` yet. |
| `select` | `any`, `best` (`any`) | With `max_k`: which pairs a capped row holds, any `max_k` or the `max_k` nearest; see [Result cap](#result-cap). Not with `shards` yet. |
| `exact_totals` | (`false`) | With `max_k`: decide every candidate, so that the counts are exact. |
| `exact_regroup` | (`false`) | Regroup the exact level's pairs by row (the same answer): with rows in device memory, no `max_k`, `select: any`, batches of at least 64 queries and no `cuda_graph`. In open-loop mode a server's batch holds the queries waiting when it starts, often fewer than `--batch-size`: its batches of fewer than 64 queries take the plain exact level (`open_loop_batches_<n>` gives their approximate sizes, in power-of-two buckets of `n` to `2n - 1` queries: the buckets below 64 are these batches). |

The bit-plane parser warns about a key it does not know: a misspelt key would otherwise have no effect.

### Shards

`shards: N` (a benchmark option, not a library feature) splits the rows into N ranges and builds one bit-plane index per GPU: shard `s` holds rows `[s n / N, (s + 1) n / N)` on GPU `s`, counted from the current device.

- N is between 1 and the number of GPUs, at most 8.
- Each shard is calibrated on the tuning queries' matches in its rows at miscoverage `calib_alpha / N`, so that by the union bound a query's matches are covered in every shard, and hence overall, except for a share `calib_alpha` of the queries. The tuning files are read once and split by row range. Each shard logs its miscoverage, pair count, and queries and margin per radius, and warns about a non-finite margin (which probes every list). A shard whose calibration fails is saved without margins, as a single index is, and a calibrated search then reports them missing.
- A search sends the queries to every shard; each query's answer is the concatenation of the shards' answers in shard order, which is sorted by dataset id. The latency is the slowest shard's plus the gather and the concatenation on the first GPU.
- Peer access is enabled between the first GPU and every shard's GPU where the hardware allows it; one log line lists the GPUs with peer access on and off. Without it, the query broadcast and the answer gather are staged through host memory, and the latency includes that.
- Each shard's output, and its copy on the first GPU, hold about `capacity / N` pairs (`capacity / N + capacity / 4N + 1024`, at most the capacity). A shard re-searches only its queries whose answer overflowed that output or whose band was incomplete, through the owning form, as a single index does. `rerun_queries`, `rerun_overflow` and `rerun_incomplete` count each query once over the shards (incomplete if any shard reports it incomplete, otherwise overflow).
- One benchmark thread only (the shards' threads are shared): throughput mode with `--threads` above 1, and open-loop mode with `--search-threads` above 1, fail. `cuda_graph` is not supported.
- With `rows: file`, each shard reads its row range of the base file in place. With `rows: mapped`, the base file is registered once and every GPU must support read-only registration.
- The `GPU_*` counters time the first GPU's stream, which waits for the other shards: they include the gather.

## Pareto plots

Every range run exports, next to the usual CSV files, the Pareto frontiers against the share of queries with recall at least 0.99 (`<mode>_share.csv`). `cuvs_bench.plot` draws either, for one radius and batch size:

```bash
python -m cuvs_bench.plot --dataset wiki_all_10M-inner --dataset-path datasets/ --search \
    --groups range,range_calibrated,range_topk --range-radius r10 -bs 128 \
    --x-metric share --mode throughput --x-start 0.8
```

`--x-metric recall` plots against the pair recall instead. The directory of `--output-filepath` must exist (`mkdir -p` it first).

## Open-loop serving

`--search-mode open_loop` measures latency under load. One thread offers Poisson arrivals of single queries, in the order of the query file, at `--arrival-rate` queries per second, and `--search-threads` servers (each with its own resources and CUDA stream) take every waiting query, up to `--batch-size` (the largest batch), as one batch, without waiting for more. A batch is a contiguous slice of the queries, so no gather is needed. The latency of a query runs from its scheduled arrival to the end of its batch, so a generator that wakes up late does not hide queueing delay; its lag is reported. The first `--warmup` seconds (default 2) are not measured and `--duration` seconds (default 10) are; `--arrival-seed` fixes the arrival process. Each experiment runs once (Google Benchmark's warm-up is not used). The rate and the duration must be positive and the warm-up not negative, with at most 2^24 arrivals per experiment; these options are rejected outside this mode. With `cuda_graph: true`, the servers' warm-up replays every batch size once, so that no graph is captured in the measured window. Probe margins are computed per call (the slices differ), as a server would.

```bash
python -m cuvs_bench.run --search --dataset wiki_all_10M-inner --dataset-path datasets/ \
    --algorithms cuvs_ivf_rabitq_bitplane --groups range --range-radius r10 -k 10 \
    --search-mode open_loop --arrival-rate 3000 --batch-size 128 --search-threads 2
```

| Counter | Meaning |
| --- | --- |
| `open_loop_offered_qps`, `open_loop_achieved_qps` | Offered and served rates over the measured queries. |
| `Latency`, `Latency_p50`, `Latency_p99`, `Latency_p999` | Mean and percentiles of the arrival-to-completion latency, always reported. |
| `open_loop_overloaded` | `1` if the servers fell behind: the backlog grew over the measured window by more than the servers take in one round plus three standard deviations of the arrival count (`open_loop_backlog_growth`), or queries were still waiting when the drain deadline (max(1 s, duration) after the last arrival) passed (`open_loop_unserved`). The percentiles of an overloaded run mostly measure waiting. |
| `open_loop_generator_lag_p99`, `open_loop_generator_lag_max` | How late the generator issued arrivals, in seconds (the latencies already count from the scheduled times). |
| `open_loop_batches_<n>` | Measured batches by size (`n`: power-of-two buckets). |
| `open_loop_max_backlog`, `open_loop_queries`, `open_loop_servers`, `open_loop_max_batch` | Largest queue length, measured queries, the configuration. |

Results are written as `<algo>,<group>,<radius>-open<rate>x<servers>,bs<max batch>.json`, and the latency of every measured query to the `.latencies.jsonl` file next to them, one JSON object per experiment: `name`, `radius`, `mode` (`open_loop`), `offered_qps` (the arrival rate), `servers`, `max_batch` (`--batch-size`), `overloaded` (`true` when `open_loop_overloaded` is 1), `unserved` (measured queries still waiting at the drain deadline) and `query_latency_s` (the arrival-to-completion latency of every served measured query, in seconds, in arrival order). The quality counters are not computed in this mode (they are those of the latency mode).

## Per-batch latencies

With `--range-radius`, every search writes the latency of every batch to `<result>.latencies.jsonl`, one JSON object per run of a benchmark: `name`, `radius`, `n_queries` (the batch size), `threads`, `iterations`, `latencies_s` (the wall-clock latency of every timed batch of the first search thread, in seconds) and, for a GPU algorithm, `gpu_latencies_s` (the same batches' GPU times, from events recorded on the algorithm's stream). Google Benchmark runs a benchmark several times to choose its iteration count; the last object of each name is the measured run. These are the inputs of serving simulations, for example the maximum throughput under a p99 latency target with a dynamic batcher. The C++ executables write the same file with `--latency_log=<file>`.

## Per-query quality log

`--range-query-log` (the C++ executables: `--range_query_log=<file>`) writes one JSON line per benchmark to `<result>.queries.jsonl`, rewritten by every run, for analyses of single queries: `name`, `radius`, `batch_size`, `n_queries` (the queries of the quality pass, in whole batches), and per query:

| Field | Meaning |
| --- | --- |
| `query` | Index in the query set. |
| `n_true` | Ground-truth pairs within the radius. |
| `n_hard` | Ground-truth pairs within the radius tightened by the tie tolerance. |
| `tp_hard` | Returned pairs within the tightened radius. |
| `returned`, `unique` | Pairs returned, with and without duplicates. |
| `recall` | `tp_hard / n_hard` (1 when `n_hard` is 0), the recall the `share_q_recall_ge_0.99` counter uses. |
