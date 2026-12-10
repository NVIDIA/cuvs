# Benchmark Datasets

cuVS Bench datasets provide the vectors to index, the queries to search, and the exact nearest neighbors used to measure recall. This page explains the expected file layout, supported binary formats, built-in dataset helpers, ground-truth generation, and the YAML descriptors used for custom datasets.

## Dataset files

Most datasets contain four binary files:

| File | Purpose |
| --- | --- |
| `base.fbin` | Database vectors used to build the index |
| `query.fbin` | Query vectors used during search |
| `groundtruth.neighbors.ibin` | Exact nearest-neighbor ids |
| `groundtruth.distances.fbin` | Exact nearest-neighbor distances |

The vector files are used for build and search. Ground-truth files are tied to a distance metric and are used only for evaluation.

## Binary format

Dataset suffixes describe the stored type:

| Suffix | Type |
| --- | --- |
| `.fbin` | `float32` |
| `.f16bin` | `float16` |
| `.ibin` | `int32` |
| `.u8bin` | `uint8` |
| `.i8bin` | `int8` |

All binary files are little-endian. The first 8 bytes store `num_vectors` and `num_dimensions` as `uint32_t` values. The remaining bytes store `num_vectors * num_dimensions` values in row-major order.

Some implementations can use `float16` vectors for better performance. Convert `float32` files with:

```bash
python/cuvs_bench/cuvs_bench/get_dataset/fbin_to_f16bin.py input.fbin output.f16bin
```

## Built-in datasets

Use `cuvs_bench.get_dataset` to download and prepare common benchmark datasets. Files are stored under `RAPIDS_DATASET_ROOT_DIR` when set, or under a local `datasets` directory otherwise.

```bash
python -m cuvs_bench.get_dataset --dataset deep-image-96-angular --normalize
```

Common built-in datasets include:

| Dataset name | Train rows | Columns | Test rows | Distance |
| --- | --- | --- | --- | --- |
| `deep-image-96-angular` | 10M | 96 | 10K | Angular |
| `fashion-mnist-784-euclidean` | 60K | 784 | 10K | Euclidean |
| `glove-50-angular` | 1.1M | 50 | 10K | Angular |
| `glove-100-angular` | 1.1M | 100 | 10K | Angular |
| `mnist-784-euclidean` | 60K | 784 | 10K | Euclidean |
| `nytimes-256-angular` | 290K | 256 | 10K | Angular |
| `sift-128-euclidean` | 1M | 128 | 10K | Euclidean |

These datasets include ground truth for 100 neighbors, so benchmark `k` must be 100 or smaller.

## Dataset sources

Million-scale datasets are available from [ann-benchmarks](https://github.com/erikbern/ann-benchmarks#data-sets). Convert the HDF5 files to cuVS Bench binaries with:

```bash
python/cuvs_bench/cuvs_bench/get_dataset/hdf5_to_fbin.py [-n] <input>.hdf5
```

Use `-n` to normalize base and query vectors, which is useful when measuring angular datasets as inner-product search.

Billion-scale datasets are available from [big-ann-benchmarks](http://big-ann-benchmarks.com). Split their combined ground-truth files before benchmarking:

```bash
python -m cuvs_bench.split_groundtruth --groundtruth deep_new_groundtruth.public.10K.bin
```

This produces `groundtruth.neighbors.ibin` and `groundtruth.distances.fbin`.

The `wiki-all` dataset contains 88M 768-dimensional vectors, plus 1M and 10M subsets, for realistic RAG/LLM-scale benchmarking. See the [Wiki-all Dataset Guide](/user-guide/benchmarking-guide/cu-vs-bench-tool/wiki-all-dataset) to download it.

## Generate ground truth

If a dataset does not include ground truth, generate it with `cuvs_bench.generate_groundtruth`:

```bash
# With an existing query file
python -m cuvs_bench.generate_groundtruth --dataset /dataset/base.fbin --output=groundtruth_dir --queries=/dataset/query.public.10K.fbin

# With randomly generated queries
python -m cuvs_bench.generate_groundtruth --dataset /dataset/base.fbin --output=groundtruth_dir --queries=random --n_queries=10000

# With random queries selected from a subset of the dataset
python -m cuvs_bench.generate_groundtruth --dataset /dataset/base.fbin --nrows=2000000 --output=groundtruth_dir --queries=random-choice --n_queries=10000
```

For billion-scale sources that provide ground truth for only the first 10M or 100M base vectors, use `subset_size` in the dataset configuration so the benchmark uses the matching prefix of the base file.

## Dataset configurations

Each benchmark dataset needs a YAML descriptor with file names and basic properties. Common descriptors are available in [datasets.yaml](https://github.com/NVIDIA/cuvs/blob/branch-25.04/python/cuvs_bench/cuvs_bench/config/datasets/datasets.yaml).

The default `${CUVS_HOME}/python/cuvs_bench/cuvs_bench/config/datasets/datasets.yaml` includes entries like:

```yaml
- name: sift-128-euclidean
  base_file: sift-128-euclidean/base.fbin
  query_file: sift-128-euclidean/query.fbin
  groundtruth_neighbors_file: sift-128-euclidean/groundtruth.neighbors.ibin
  dims: 128
  distance: euclidean
```

For a new dataset, create a descriptor such as `mydataset.yaml`:

```yaml
- name: mydata-1M
  base_file: mydata-1M/base.100M.u8bin
  subset_size: 1000000
  dims: 128
  query_file: mydata-10M/queries.u8bin
  groundtruth_neighbors_file: mydata-1M/groundtruth.neighbors.ibin
  distance: euclidean
```

Choose any `name` and pass it as `--dataset`. File paths are relative to `--dataset-path`. The optional `subset_size` uses the first `subset_size` vectors, which lets you benchmark subsets without duplicating base files. Generate separate ground truth for each subset.

Run the custom dataset with:

```bash
python -m cuvs_bench.run --dataset mydata-1M --dataset-path=/path/to/data/folder --dataset-configuration=mydataset.yaml --algorithms=cuvs_cagra
```

## Per-query filters

A dataset can give every query its own filter: a set of base rows the query may return. Two files describe the filters, and the ground truth must hold the exact answers under them:

| Key | Shape | Content |
| --- | --- | --- |
| `filters_file` | `F x ceil(N / 32)` `uint32` | One bitset per filter over the `N` base rows. Row `r` passes filter `f` if bit `r % 32` of word `r / 32` of row `f` is set. |
| `query_filter_file` | `Q x 1` `uint32` | Query `i` is searched under filter `map[i]`. |
| `groundtruth_neighbors_file` | `Q x K` `int32` | The exact `K` nearest rows of each query among the rows its filter passes. A query whose filter passes fewer than `K` rows pads its row with `-1`. |

Both files use the binary format above. The two keys go together; they can't be combined with `subset_size` or with the C++ `filtering_rate` key. Only the filters the map uses are loaded onto the GPU, so `filters_file` can hold a large pool of filters.

```yaml
- name: mydata-1M-filtered
  base_file: mydata-1M/base.fbin
  query_file: mydata-1M/queries.fbin
  groundtruth_neighbors_file: mydata-1M/filtered/groundtruth.neighbors.ibin
  filters_file: mydata-1M/filtered/filters.u32bin
  query_filter_file: mydata-1M/filtered/query_filter.u32bin
  distance: euclidean
```

Different maps cover the common ways queries share filters:

| Case | Map |
| --- | --- |
| All queries share one filter | Every entry is the same. |
| Each search call uses one filter | Entries are equal within each batch of `batch_size` queries. |
| Every query has its own filter | One entry per query, any filters. |

Only `cuvs_cagra` supports per-query filters; other algorithms stop with an error. It builds one cuVS `bitset_filter` per search call, which applies one filter to the whole call, so it needs a batch size of 1 or a map that is uniform within each batch. It can't be combined with `dynamic_batching`, `refine_ratio > 1`, or a multi-split index with `merge_type: LOGICAL`. With `persistent: true`, all queries must share one filter, since the persistent kernel restarts whenever the filter changes.

All filter preparation happens before the timed searches: the filtering rates and one filter object per search call. The measured throughput and latency therefore cover the search only, not the cost of building a filter, which an application pays whenever its filters change.

With per-query filters, the search results gain these counters:

| Counter | Meaning |
| --- | --- |
| `RecallMean` | Mean of the per-query recall over queries with a non-empty ground truth. |
| `RecallMin` | The lowest per-query recall among them. |
| `Short` | Queries with fewer valid results than `min(k, ground truth size)`. An id outside the base set counts as no result. |
| `Failing` | Returned rows that fail the query's filter. It should be 0. |
| `EmptyTruth` | Queries whose filter passes no row. They are left out of `RecallMean` and `RecallMin`. |

In throughput mode, the counters are averaged over the benchmark threads, like `Recall`. If a ground-truth neighbor fails its query's filter, the ground truth doesn't match the map, and the benchmark stops with an error instead of reporting a recall.

## Summary

cuVS Bench expects a small set of binary vector and ground-truth files plus a YAML descriptor that tells the benchmark runner where those files live. Built-in helpers can download common datasets, convert HDF5 sources, split ground truth, and generate exact neighbors when needed. For custom datasets, prepare the files, write a descriptor, and pass it with `--dataset-configuration`.
