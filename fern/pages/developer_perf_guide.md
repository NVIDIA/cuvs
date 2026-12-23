---
slug: developer-guide/developer-performance-guide
---

# Developer Performance Guide

This page defines the performance validation and benchmarking procedure for changes to NVIDIA cuVS algorithm implementations, CUDA kernels, and internal primitives.

## Scope

Use this guide when developing, optimizing, or reviewing performance-sensitive changes inside cuVS. It complements the User Guide's [Benchmarking Guide](/user-guide/benchmarking-guide):

- **User [Benchmarking Guide](/user-guide/benchmarking-guide)**: evaluating and selecting indexes, and running reproducible sweeps or parameter tuning through the `cuvs_bench` Python wrapper.
- **Developer Performance Guide (this page)**: validating implementation changes (new algorithms, kernel optimizations, and primitive changes) with tight, reproducible before/after comparisons using the C++ `ANN_BENCH` executable directly.

## When to Benchmark

Attach benchmark results and plots to the pull request so reviewers have a clear audit trail.

- **New ANN algorithm**: compare the new algorithm against other algorithms in the same class (for example, IVF or graph-based indexes) and/or against the current state-of-the-art cuVS algorithm.
- **Any other cuVS modification** (kernels, primitives, quantization, clustering, distance computation, graph construction stages, IVF sub-components, and similar changes): provide **both**:
  1. A microbenchmark reporting the before/after time difference in milliseconds or seconds.
  2. Before/after end-to-end ANN plots (following the rules below) for the relevant ANN algorithm or pipeline that exercises the modified code during index build or search. Showing such plots is necessary to understand the relevance of the change for cuVS as a whole.
- **Multi-GPU changes**: include multi-GPU scaling measurements whenever a change affects communication, partitioning, synchronization, or resource use across ranks.

## How to Compare Algorithms

Always evaluate ANN search quality and speed together using **QPS-Recall** plots:

- **Axes**: put `QPS` (queries per second) on the Y axis and `recall` on the X axis, with a dynamic lower bound that fits the plotted curves up to `1.0`.
- **Curve coverage**: every QPS-Recall curve must contain **at least 5 points**, preferably spanning a recall spread of **at least 0.2** on the X axis.
- **High-recall coverage**: preferably include **at least 2 points — but not all points — above 0.95 recall**.
- **Build-time comparison**: whenever compared configurations or algorithms do not share the same index build, include **build-time bar plots** placed **side by side** with the QPS-Recall plots, using **matching colors** for each configuration across both build and search plots.

## How to Benchmark with `ANN_BENCH`

Run algorithm benchmarks directly with the `ANN_BENCH` executable (build it from source with `./build.sh bench-ann --cmake-args=\"-DCUVS_ANN_BENCH_SINGLE_EXE=ON\"`, or build individual `*_ANN_BENCH` targets with `./build.sh bench-ann`; see [Build from Source](/user-guide/benchmarking-guide/cu-vs-bench-tool/installation#build-from-source)).

Follow these conventions when invoking `ANN_BENCH`:

- **Output JSON logs**: always use `--benchmark_out_format=json` and `--benchmark_out=<file>.json`. Avoid relying on CSV output, because CSV logs can drop columns when configurations expose different parameters.
- **Search in latency mode (`--search --mode=latency`)**: this is the default mode. Use at least `--benchmark_min_time=3s` (for example, `3s` to `10s`) and `--benchmark_min_warmup_time=0.1`. Consider whether benchmarking small batch sizes (`n_queries=1`), large batch sizes (`n_queries=10000`), or both is relevant.
- **Search in throughput mode (`--search --mode=throughput --threads=<min>:<max>`)**: this mode is relevant when benchmarking concurrency under the assumption that multiple threads call the same index search independently. Typically, this means small batch sizes (`n_queries=1`). Include this benchmark when your changes affect dynamic batching, persistent kernels, or CPU algorithms. Use an iteration-based minimum time (`--benchmark_min_time=<N>x`, such as `1000x`, together with `--benchmark_min_warmup_time=0.1`) rather than time-based `<N>s`, because wall time is counted inaccurately in `<N>s` mode during multi-threaded throughput runs.
- **Build runs (`--build`)**: measure the build time. Since build times can be long, it is fine to use `--benchmark_min_time=1x` and `--benchmark_min_warmup_time=0`.
- **Memory placement**: configure `query_memory_type`, `dataset_memory_type`, and any algorithm-specific memory types (such as `graph_memory_type` or `internal_dataset_memory_type`) appropriately for the algorithm and workload. Supported values are `host`, `mmap`, `pinned`, `device`, and `managed`. Common caveats:
  - `mmap` is useful when the data does not fit in host RAM, but it can introduce severe slowdowns on slow drives or network filesystems.
  - `managed` is useful when the data does not fit in GPU memory, but it can introduce unexpected slowdowns in some conditions (for example, when little memory is left for UVM).
  - Choose `device` or `pinned` memory for queries depending on the scenario being tested.
- **Parameter sweeps via `--override_kv`**: use `--override_kv=<key:val1:val2:...>` to complement a base JSON config instead of duplicating JSON files. Passing `--override_kv` multiple times evaluates the Cartesian product of the overridden keys.

### Typical `ANN_BENCH` Commands

```bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1

DATA=/path/to/dataset
CONF=$DATA/conf/algo.json
ANN_BENCH=./cpp/build/bench/ann/ANN_BENCH
STAMP=$(date +%Y%m%d-%H%M%S)

# Index build (pass --force to overwrite an existing index in $INDEX_DIR)
"$ANN_BENCH" --build \
  --benchmark_min_time=1x \
  --benchmark_min_warmup_time=0 \
  --benchmark_out_format=json \
  --benchmark_counters_tabular=true \
  --benchmark_out="$DATA/result/algo-build-${STAMP}.json" \
  --data_prefix="$DATA" \
  --index_prefix="$DATA/index" \
  "$CONF"

# Search in latency mode (default; time-based min time >= 3s)
"$ANN_BENCH" --search \
  --mode=latency \
  --benchmark_min_time=3s \
  --benchmark_min_warmup_time=0.1 \
  --benchmark_out_format=json \
  --benchmark_counters_tabular=true \
  --benchmark_out="$DATA/result/algo-latency-${STAMP}.json" \
  --data_prefix="$DATA" \
  --index_prefix="$DATA/index" \
  --override_kv=persistent:false \
  --override_kv=query_memory_type:\"pinned\":\"device\" \
  --override_kv=n_queries:1:2:4:8:16:32:64:128:256:512:1024:2048 \
  "$CONF"

# Optional: search in throughput mode (iteration-based min time)
"$ANN_BENCH" --search \
  --mode=throughput --threads=1:2048 \
  --benchmark_min_time=1000x \
  --benchmark_min_warmup_time=0.1 \
  --benchmark_out_format=json \
  --benchmark_counters_tabular=true \
  --benchmark_out="$DATA/result/algo-throughput-${STAMP}.json" \
  --data_prefix="$DATA" \
  --index_prefix="$DATA/index" \
  --override_kv=persistent:true \
  --override_kv=query_memory_type:\"pinned\":\"device\" \
  "$CONF"
```

## Which Datasets to Use

- **At least two datasets**: benchmark on at least two datasets, preferably with different sizes and dimensionalities chosen to match what is being evaluated.
- **Preferred real datasets**: use datasets available in your workspace; prefer real datasets actively used in cuVS (or their subsets) — in particular **Deep**, **OpenAI**, **Wiki**, and **LAION**. See [Benchmark Datasets](/user-guide/benchmarking-guide/cu-vs-bench-tool/datasets) and [Wiki-all Dataset](/user-guide/benchmarking-guide/cu-vs-bench-tool/wiki-all-dataset) for formats and download details.
- **Synthetic fallback**: when real datasets are unavailable, generate synthetic datasets using the Python utilities in this repository:
  - `python -m cuvs_bench.synthesize_dataset` (`fit`, `verify`, `generate`) for realistic clustered synthetic datasets with queries and ground truth at target scale (see [Synthetic Dataset Generation](/user-guide/benchmarking-guide/cu-vs-bench-tool/synthetic-dataset-generation)).
  - `python -m cuvs_bench.get_dataset` to download built-in datasets or generate quick synthetic test data with `--dataset test-data`.
  - `python -m cuvs_bench.generate_groundtruth` to generate queries and exact ground truth for dataset subsets.
