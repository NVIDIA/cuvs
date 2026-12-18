# Usage

This page shows how to configure algorithms, run cuVS Bench from the command line, use Docker containers, and read the build and search results. The command-line runner uses the cuVS Bench orchestrator and the default `cpp_gbench` backend, so the end-to-end workflow can stay fully CLI-based. For dataset formats, built-in datasets, custom dataset descriptors, and ground-truth generation, see [Benchmark Datasets](/user-guide/benchmarking-guide/cu-vs-bench-tool/datasets).

## Creating and customizing algorithm configurations

Algorithm YAML files define the build and search parameter sweeps for each algorithm. Dataset YAML files are covered in [Benchmark Datasets](/user-guide/benchmarking-guide/cu-vs-bench-tool/datasets#dataset-configurations).

Algorithm configs live in `${CUVS_HOME}/python/cuvs_bench/cuvs_bench/config/algos`. A `cuvs_cagra` config looks like this:

```yaml
name: cuvs_cagra
constraints:
  build: cuvs_bench.config.algos.constraints.cuvs_cagra_build
  search: cuvs_bench.config.algos.constraints.cuvs_cagra_search
groups:
  base:
    build:
      graph_degree: [32, 64, 96, 128]
      intermediate_graph_degree: [32, 64, 96, 128]
      graph_build_algo: ["NN_DESCENT"]
    search:
      itopk: [32, 64, 128, 256, 512]
      search_width: [1, 2, 4, 8, 16, 32, 64]

  test:
    build:
      graph_degree: [32]
      intermediate_graph_degree: [32]
      graph_build_algo: ["NN_DESCENT"]
    search:
      itopk: [32]
      search_width: [1, 2]

  persistent:
    build:
      graph_degree: [32, 64, 96]
      intermediate_graph_degree: [128]
      graph_build_algo: ["IVF_PQ"]
    search:
      persistent: [true]
      persistent_device_usage: [0.95]
      algo: ["single_cta"]
      itopk: [32, 64, 128, 256, 512]
      max_iterations: [0, 16]
      search_width: [1, 2, 4, 8]
```

Each config has three main fields:

| Field | Purpose |
| --- | --- |
| `name` | Algorithm name. |
| `constraints` | Optional Python functions that reject invalid build or search parameter combinations. |
| `groups` | Named parameter sweeps. Each group expands the cross product of its `build` and `search` values. |

Create a custom YAML file with a `base` group to override the default benchmark parameters. For parameter guidance, see the [ANN Algorithm Parameter Tuning Guide](/user-guide/benchmarking-guide/cu-vs-bench-tool/cu-vs-bench-parameter-tuning-guide).

| Library | Algorithms |
| --- | --- |
| FAISS_GPU | `faiss_gpu_flat`, `faiss_gpu_ivf_flat`, `faiss_gpu_ivf_pq`, `faiss_gpu_cagra`, `faiss_gpu_cagra_hnsw` |
| FAISS_CPU | `faiss_cpu_flat`, `faiss_cpu_ivf_flat`, `faiss_cpu_ivf_pq`, `faiss_cpu_hnsw_flat` |
| GGNN | `ggnn` |
| HNSWLIB | `hnswlib` |
| DiskANN | `diskann_memory`, `diskann_ssd` |
| NVIDIA cuVS | `cuvs_brute_force`, `cuvs_cagra`, `cuvs_ivf_flat`, `cuvs_ivf_pq`, `cuvs_cagra_hnswlib`, `cuvs_vamana` |

### Multi-GPU algorithms

cuVS Bench includes single-node multi-GPU versions of IVF-Flat, IVF-PQ, and CAGRA.

| Index type | Multi-GPU algo name |
| --- | --- |
| IVF-Flat | `cuvs_mg_ivf_flat` |
| IVF-PQ | `cuvs_mg_ivf_pq` |
| CAGRA | `cuvs_mg_cagra` |

## K-means benchmarks

Use `cuvs_bench.run_cluster` to measure GPU fit time for Lloyd K-means (`cuvs_kmeans`) and balanced hierarchical K-means (`cuvs_kmeans_balanced`). Both accept `float32` vectors (`.fbin`). Balanced K-means also accepts `float16`, `int8`, and `uint8` vectors. A clustering dataset needs a `base_file` entry in the [dataset configuration](/user-guide/benchmarking-guide/cu-vs-bench-tool/datasets#dataset-configurations).

From a source checkout, build the clustering executable and use it with the Python package from the same checkout. Follow the [installation guide](/user-guide/benchmarking-guide/cu-vs-bench-tool/installation) to set up the build environment.

```bash
./build.sh bench-cluster -n
python -m cuvs_bench.get_dataset --dataset sift-128-euclidean
python -m cuvs_bench.run_cluster \
  --dataset sift-128-euclidean \
  --groups test \
  --subset-size 10000 \
  --executable-dir cpp/build/bench/cluster
```

The built-in `test` group runs one configuration per algorithm. Omit `--executable-dir` if the executable is installed under `$CONDA_PREFIX/bin/cluster`. Use `--dry-run` to preview the generated command and configuration.

To sweep cluster counts and training sample sizes, save a configuration such as `cluster.yaml`:

```yaml
name: cuvs_kmeans_balanced
groups:
  sweep:
    fit:
      n_clusters: [16, 64]
      n_iters: [20]
      ratio: [1, 4]
```

Pass `--configuration cluster.yaml --algorithms cuvs_kmeans_balanced --groups sweep` to select this grid. `--subset-size` limits the rows loaded from the base file. `ratio: 4` fits on a random quarter of those rows, with a minimum of `n_clusters` training rows when available.

The runner writes one Google Benchmark JSON file and one CSV per algorithm and group to `<dataset-path>/<dataset>/result/cluster/`. `time` in the CSV is wall-clock fit time in milliseconds, and `n_rows` is the number of rows used for fitting. For `float32` and `float16` input, `inertia` is the sum of squared Euclidean distances to the nearest final centroid over all loaded rows, computed after timing. The scoring pass converts `float16` rows to `float32` in batches. Use `--force` to rerun an existing result.

### Super K-means

Select the experimental Super K-means method explicitly with `--algorithms cuvs_superkmeans`. Its `test` group fits 320 clusters for two iterations. Use a custom dataset configured with a compatible base file.

```bash
python -m cuvs_bench.run_cluster \
  --dataset embeddings --dataset-configuration datasets.yaml \
  --algorithms cuvs_superkmeans --groups test \
  --executable-dir cpp/build/bench/cluster
```

- **Input and metric.** Use `float32` (`.fbin`) or `float16` (`.f16bin`) with the Euclidean metric. Vectors must have more than 1,024 dimensions. The row stride must be a multiple of 16 bytes, so the dimension must be divisible by 4 for `float32` or by 8 for `float16`. The fit requires more than 256 clusters and at least as many training rows as clusters after subsampling.
- **GPU support.** The cuVS build must include the cuTile pruning kernel for the GPU. The first iteration uses full nearest-centroid assignment. Later iterations prune candidates and can miss the true nearest centroid. The inertia pass evaluates the final centroids with full nearest-centroid assignment.
- **Batch size and memory.** The method automatically chooses the internal row batch size for pruned assignment. It starts from a limit of 524,288 rows per batch and can reduce the batch size to fit the available workspace. This is a per-batch limit. All loaded rows still reside on the GPU. Use `--subset-size` to reduce the number of rows loaded or `ratio` in the `fit` grid to reduce the training sample. The CLI does not expose an internal batch-size override.

## Smaller-scale benchmarks (&lt;1M to 10M vectors)

Use `cuvs_bench.get_dataset` to prepare a built-in dataset. By default, datasets are stored under `RAPIDS_DATASET_ROOT_DIR` when that environment variable is set, or under a local `datasets` directory otherwise.

```bash
# (1) Prepare dataset.
python -m cuvs_bench.get_dataset --dataset deep-image-96-angular --normalize

# (2) Build and search index.
python -m cuvs_bench.run --dataset deep-image-96-inner --algorithms cuvs_cagra --batch-size 10 -k 10 --build --search

# (3) Export data.
python -m cuvs_bench.run --data-export --dataset deep-image-96-inner

# (4) Plot results.
python -m cuvs_bench.plot --dataset deep-image-96-inner
```

For available built-in datasets and ground-truth details, see [Benchmark Datasets](/user-guide/benchmarking-guide/cu-vs-bench-tool/datasets#built-in-datasets).

## Large-scale benchmarks (>10M vectors)

`cuvs_bench.get_dataset` does not download billion-scale datasets. Prepare large datasets first using [Benchmark Datasets](/user-guide/benchmarking-guide/cu-vs-bench-tool/datasets#dataset-sources), then run the same build, search, export, and plot workflow. Datasets at this scale are best suited to large-memory GPUs such as A100 or H100.

The following example prepares ground truth for the Yandex Deep-1B dataset and then runs benchmarks on a 100M-vector subset:

```bash
mkdir -p datasets/deep-1B

# (1) Prepare dataset.
# Download the Yandex DEEP "Ground Truth" file manually.
# Suppose the file name is deep_new_groundtruth.public.10K.bin.
python -m cuvs_bench.split_groundtruth --groundtruth datasets/deep-1B/deep_new_groundtruth.public.10K.bin

# The split step creates groundtruth.neighbors.ibin and groundtruth.distances.fbin.
```

```bash
# (2) Build and search index.
python -m cuvs_bench.run --dataset deep-1B --algorithms cuvs_cagra --batch-size 10 -k 10 --build --search

# (3) Export data.
python -m cuvs_bench.run --data-export --dataset deep-1B

# (4) Plot results.
python -m cuvs_bench.plot --dataset deep-1B
```

Use `python -m cuvs_bench.split_groundtruth --help` to see the full CLI help for the ground-truth split command.

## Building on a GPU host and searching on a CPU-only host

`faiss_gpu_cagra_hnsw` builds a CAGRA graph on the GPU and saves it as a Faiss `IndexHNSWCagra`, which is a CPU index. The saved index can be copied to a CPU-only host and searched there with `faiss_cpu_hnsw_flat`. The CPU-only host only needs the CPU package (`cuvs-bench-cpu`).

### (1) Build on the GPU host

Build as usual:

```bash
export DATASET_PATH=/path/to/datasets

python -m cuvs_bench.get_dataset --dataset sift-128-euclidean --dataset-path $DATASET_PATH
python -m cuvs_bench.run --dataset sift-128-euclidean --dataset-path $DATASET_PATH \
  --algorithms faiss_gpu_cagra_hnsw --groups base --search-mode latency \
  --build -k 10 --batch-size 10
```

This writes one index file per build configuration to `index/` and the build times to `result/build/faiss_gpu_cagra_hnsw,base.csv`. `-k`, `--batch-size`, and `--search-mode` do not affect the build; they are passed only so `cuvs_bench.run` does not prompt for them.

### (2) Copy the files to the CPU-only host

Keep the same layout under the dataset directory. `base.fbin` is not needed, because each index file contains the vectors.

```text
sift-128-euclidean/
├── query.fbin
├── groundtruth.neighbors.ibin
├── index/
└── result/build/
```

### (3) Search on the CPU-only host

Pass the same algorithm and configuration as the build, and add `--search-device cpu`:

```bash
export DATASET_PATH=/path/to/datasets

OMP_NUM_THREADS=1 python -m cuvs_bench.run --dataset sift-128-euclidean --dataset-path $DATASET_PATH \
  --algorithms faiss_gpu_cagra_hnsw --groups base --search-mode latency \
  --search --search-device cpu -k 10 --batch-size 10
python -m cuvs_bench.plot --dataset sift-128-euclidean --dataset-path $DATASET_PATH \
  --algorithms faiss_gpu_cagra_hnsw -k 10 --batch-size 10
```

With `--search-device cpu`, `cuvs_bench.run` searches the saved indexes with `faiss_cpu_hnsw_flat`, so no GPU is needed. It generates the same index names from the configuration's build parameters, so it finds the copied files, and each row of `result/search/faiss_gpu_cagra_hnsw,base,k10,bs10,raw.csv` includes the build time and build parameters from the GPU host.

- `OMP_NUM_THREADS` sets the search thread count. Without it, Faiss uses all cores. The thread count is not recorded in the results.
- Pass `cuvs_bench.plot` the same `-k` and `--batch-size` as the search.
- Results are written under the `faiss_gpu_cagra_hnsw` name. A regular search of `faiss_gpu_cagra_hnsw` into the same dataset folder replaces them.
- The search finds the index files by names generated from the configuration's group and build parameters. If you build with a custom `--configuration`, pass a file on the CPU-only host with the same name, groups, and build parameters, or a subset of them. Its `search` parameters can differ from the build host's, so you can sweep new search parameters without rebuilding.

## Running with Docker containers

Docker images can run the full workflow or open a shell for manual commands. See [Installation](/user-guide/benchmarking-guide/cu-vs-bench-tool/installation#docker) for image and tag guidance.

### End-to-end run on GPU

Set `DATA_FOLDER` to a local directory. Datasets are stored in `$DATA_FOLDER/datasets` and results in `$DATA_FOLDER/result`.

```bash
export DATA_FOLDER=path/to/store/datasets/and/results
docker run --gpus all --rm -it -u $(id -u)                      \
    -v $DATA_FOLDER:/data/benchmarks                            \
    rapidsai/cuvs-bench:26.06a-cuda12-py3.13              \
    "--dataset deep-image-96-angular"                           \
    "--normalize"                                               \
    "--algorithms cuvs_cagra,cuvs_ivf_pq --batch-size 10 -k 10" \
    ""
```

| Argument | Description |
| --- | --- |
| `rapidsai/cuvs-bench:26.06a-cuda12-py3.13` | Image to use. See [Installation](/user-guide/benchmarking-guide/cu-vs-bench-tool/installation#docker) for available tags. |
| `"--dataset deep-image-96-angular"` | Dataset name. |
| `"--normalize"` | Normalizes the dataset before benchmarking. |
| `"--algorithms cuvs_cagra,hnswlib --batch-size 10 -k 10"` | Arguments passed to the benchmark run script. |
| `""` | Optional arguments passed to the plot script. |

The `-u $(id -u)` flag lets the container user match the host user, so files written to the mounted volume keep usable permissions.

### End-to-end run on CPU

Use the CPU image and omit `--gpus all` on systems without a GPU.

```bash
export DATA_FOLDER=path/to/store/datasets/and/results
docker run  --rm -it -u $(id -u)                  \
    -v $DATA_FOLDER:/data/benchmarks              \
    rapidsai/cuvs-bench-cpu:26.06a-py3.13     \
     "--dataset deep-image-96-angular"            \
     "--normalize"                                \
     "--algorithms hnswlib --batch-size 10 -k 10" \
     ""
```

### Manual container workflow

All `cuvs-bench` images include the Conda packages. Start a shell when you want to run individual commands yourself:

```bash
export DATA_FOLDER=path/to/store/datasets/and/results
docker run --gpus all --rm -it -u $(id -u)          \
    --entrypoint /bin/bash                          \
    --workdir /data/benchmarks                      \
    -v $DATA_FOLDER:/data/benchmarks                \
    rapidsai/cuvs-bench:26.06a-cuda12-py3.13
```

Inside the container, run the same Python modules directly:

```bash
(base) root@00b068fbb862:/data/benchmarks# python -m cuvs_bench.get_dataset --dataset deep-image-96-angular --normalize
```

Containers can also run in detached mode.

## Evaluating results

Build benchmarks report:

| Name | Description |
| --- | --- |
| Benchmark | Name that identifies the benchmark instance. |
| Time | Wall time spent training the index. |
| CPU | CPU time spent training the index. |
| Iterations | Number of iterations, usually 1. |
| GPU | GPU time spent building. |
| index_size | Number of vectors used to train the index. |

Search benchmarks report:

| Name | Description |
| --- | --- |
| Benchmark | Name that identifies the benchmark instance. |
| Time | Wall time for a single batch divided by the number of threads. |
| CPU | Average CPU time, not including idle time while waiting for GPU synchronization. |
| Iterations | Total number of batches, equal to `total_queries / n_queries`. |
| GPU | GPU latency for a single batch. In throughput mode, this is averaged across threads. |
| Latency | Batch latency from wall-clock time. In throughput mode, this is averaged across threads. |
| Recall | Fraction of returned neighbors that match ground truth. Present only when ground truth is configured. |
| items_per_second | Total throughput, or queries per second, approximately `total_queries / end_to_end`. |
| k | Number of neighbors requested per query. |
| end_to_end | Total time to run all batches across all iterations. |
| n_queries | Number of query vectors in each batch. |
| total_queries | Total query count, equal to `iterations * n_queries`. |

`Time` and `end_to_end` are measured differently, so `end_to_end = Time * Iterations` is only approximate. Output tables may also include the hyper-parameters for each benchmarked configuration. Recall can fluctuate when fewer queries are processed than the benchmark contains, because processed query count depends on iteration count.

## Summary

cuVS Bench usage has three main steps: configure datasets and algorithm sweeps, run build and search through Python or Docker, and compare the reported build and search measurements. Start with built-in datasets for smaller tests, prepare large datasets separately for scale testing, and use the result tables to compare quality, latency, throughput, build time, and resource behavior across parameter settings.
