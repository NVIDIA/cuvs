# HNSW to CAGRA with Faiss

Start with your HNSW build settings and decide where the index will serve queries. Both paths build a CAGRA graph on the GPU.

| Search target | Index used for queries | Parameters to sweep |
| --- | --- | --- |
| CPU | Copy the graph to `faiss.IndexHNSWCagra` | `efSearch` for each choice of `base_level_only` |
| GPU | Keep `faiss.GpuIndexCagra` | `itopk_size` and `search_width`, optionally `max_iterations` |

The examples use dense float32 vectors on one GPU, the [cuVS 26.12 heuristic](https://github.com/NVIDIA/cuvs/blob/v26.12.00/cpp/src/neighbors/cagra.cpp) also used in 27.02 development, and the [Faiss 1.16.1 API](https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/gpu/GpuIndexCagra.h) built with GPU and cuVS support. The Bench examples target the [27.02 development wrapper](https://github.com/NVIDIA/cuvs/blob/ae75e4e9a00d652f131bcbdd8b72202956b56532/cpp/bench/ann/src/faiss/faiss_gpu_wrapper.h).

## Choose a starting graph

HNSW typically reserves up to `2*M` links at level zero. CAGRA first builds an intermediate graph of degree `IGD` and prunes it to an output degree `GD`. For `M=64` and `efConstruction=512`, the C++ helper `cagra::index_params::from_hnsw_params` gives these settings.

| Goal | GD | IGD | Pruning |
| --- | --- | --- | --- |
| `SIMILAR_SEARCH_PERFORMANCE` | 64 | 192 | Fixed degree. Tries to approximate the HNSW search curve after conversion. |
| `SAME_GRAPH_FOOTPRINT` | 128 | 192 | Reserves twice M and sets `variable_graph_degree_fraction=0.35` for conversion to HNSW. |

The [26.10 implementation](https://github.com/NVIDIA/cuvs/blob/v26.10.00/cpp/src/neighbors/cagra.cpp) used `2 + (2*M)//3` for the first goal, giving **44/192**. The second gave **128/192** with fixed degree. Use GD 44 to reproduce that earlier degree choice.

**Variable degree is for HNSW conversion only.** The [cuVS C++ parameter](https://github.com/NVIDIA/cuvs/blob/v26.12.00/cpp/include/cuvs/neighbors/cagra.hpp) permits unused slots with sentinel IDs. Do not use those graphs for native CAGRA search. Neither Faiss 1.16.1 nor its Bench wrapper exposes this parameter. Their GD 128 builds below have fixed degree and approximate only the link budget. Compare actual memory and serialized sizes.

## Calculate the build settings

Run the Python blocks in order. The first block prints both plans without allocating GPU memory. Use `"l2"` for squared Euclidean distance or `"ip"` for inner product. For cosine similarity, normalize base and query vectors before using inner product. Keep the same preprocessing and metric for all indexes and ground truth.

```python
import math
from time import perf_counter

import faiss
import numpy as np


def build_plan(m, ef_construction, rows, dim, metric, footprint=False):
    if metric not in ("l2", "ip") or min(m, ef_construction, rows, dim) <= 0:
        raise ValueError("Use positive sizes and either l2 or ip")
    quality = ef_construction // 16
    gd = 2 * m if footprint else m
    igd = 3 * m if footprint else m + m * ef_construction // 256
    plan = dict(metric=metric, graph_degree=gd, intermediate_graph_degree=igd,
                variable_graph_degree_fraction=0.35 if footprint else 1.0)
    if rows < 1_000_000:
        return dict(plan, builder="NN_DESCENT", nn_descent_niter=5 + quality)
    lists = max(1, rows // 2000)
    fraction = min(1.0, max(32 * lists / rows, 1 / math.sqrt(rows * 1e-5)))
    if dim <= 32:
        blocks, bits = 16, 8
    else:
        bits = 4
        if dim <= 192:
            blocks = 32 if dim <= 64 else 64 if dim <= 128 else 96
        else:
            blocks = 128 * ((dim // 2 + 127) // 128)
    # std::round rounds positive ties upward.
    probes = math.floor(2 + math.sqrt(lists) / 20 + quality + 0.5)
    return dict(plan, builder="IVF_PQ", n_lists=lists, n_probes=probes,
                kmeans_n_iters=10, kmeans_trainset_fraction=fraction,
                pq_dim=blocks, pq_bits=bits, refine_rate=1.0)


def gpu_config(plan):
    cfg = faiss.GpuIndexCagraConfig()
    cfg.graph_degree = plan["graph_degree"]
    cfg.intermediate_graph_degree = plan["intermediate_graph_degree"]
    if plan["builder"] == "NN_DESCENT":
        cfg.build_algo = faiss.graph_build_algo_NN_DESCENT
        cfg.nn_descent_niter = plan["nn_descent_niter"]
    else:
        cfg.build_algo = faiss.graph_build_algo_IVF_PQ
        build = faiss.IVFPQBuildCagraConfig()
        for name in ("n_lists", "kmeans_n_iters", "kmeans_trainset_fraction",
                     "pq_dim", "pq_bits"):
            setattr(build, name, plan[name])
        search = faiss.IVFPQSearchCagraConfig()
        search.n_probes = plan["n_probes"]
        search.lut_dtype = faiss.CUDA_R_16F
        search.max_internal_batch_size = 131072
        cfg.ivf_pq_params = build
        cfg.ivf_pq_search_params = search
        cfg.refine_rate = plan["refine_rate"]
    return cfg


for footprint in (False, True):
    print(build_plan(64, 512, 1_000_000, 128, "l2", footprint))
```

The row count selects the builder. With the HNSW settings above, `efConstruction // 16` is 32.

- **Below one million rows**, NN-Descent builds the 192-neighbor intermediate graph with an internal degree of 288 (`1.5 * IGD`) and up to 37 iterations. Its [defaults](https://github.com/NVIDIA/cuvs/blob/v26.12.00/cpp/include/cuvs/neighbors/nn_descent.hpp) include a 0.001 termination threshold and automatic distance precision. Faiss exposes the iteration limit. The nested NN-Descent degrees follow IGD.
- **At one million rows and above**, [IVF-PQ](https://github.com/NVIDIA/cuvs/blob/v26.12.00/cpp/include/cuvs/neighbors/ivf_pq.hpp) supplies the intermediate neighbors. For 1,000,000 rows of dimension 128, use 500 lists, 10 k-means iterations, a training fraction of about 0.316228, 64 subspaces, 4 bits per code, per-subspace codebooks, 35 probes and refinement rate 1. Leave forced random rotation and conservative allocation off. These probes affect graph construction, independently of the final search sweep.

The cuVS heuristic requests FP16 lookup tables, internal distances and coarse search with an internal batch cap of 131,072. [Faiss 1.16.1](https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/gpu/GpuIndexCagra.cu) forwards the table type and batch cap. Its single-GPU path does not forward `internal_distance_dtype` and exposes no coarse-search type, so both stay at the underlying FP32 defaults.

## Build and compare both search paths

This small example exercises NN-Descent. Substitute your own contiguous float32 matrices to test another size. In [Faiss 1.16.1](https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/python/class_wrappers.py), CAGRA takes a `Dataset` and builds the entire graph during `train`. The padded device dataset also supplies the vectors for GPU search. Keep it and the GPU resources alive. A host-only training dataset requires `updateDataset` with populated, compatible device storage before GPU search.

```python
m, ef_construction, k = 64, 512, 10
rng = np.random.default_rng(7)
xb = rng.random((10_000, 128), dtype=np.float32)
xq = rng.random((100, 128), dtype=np.float32)
plan = build_plan(m, ef_construction, *xb.shape, "l2")
metric = {"l2": faiss.METRIC_L2, "ip": faiss.METRIC_INNER_PRODUCT}[plan["metric"]]
dim = xb.shape[1]
exact = faiss.IndexFlat(dim, metric)
exact.add(xb)
_, truth = exact.search(xq, k)


def measure(index, params, label):
    index.search(xq, k, params=params)  # Warm up.
    start = perf_counter()
    for _ in range(5):
        _, ids = index.search(xq, k, params=params)
    seconds = (perf_counter() - start) / 5
    hits = sum(len(set(a) & set(b)) for a, b in zip(ids, truth))
    print(label, "recall@k", hits / truth.size, "queries/s", len(xq) / seconds)


def cpu_sweep(index, label):
    for ef in (32, 64, 128, 256):
        params = faiss.SearchParametersHNSW()
        params.efSearch = ef
        measure(index, params, (label, ef))


baseline = faiss.IndexHNSWFlat(dim, m, metric)
baseline.hnsw.efConstruction = ef_construction
baseline.add(xb)
cpu_sweep(baseline, "HNSW")

res = faiss.StandardGpuResources()
data = faiss.Dataset.makeDevicePadded(res, faiss.Dataset.viewHost(xb), 0)
gpu = faiss.GpuIndexCagra(res, dim, metric, gpu_config(plan))
gpu.train(data)
assert gpu.isSearchReady()

for base_only in (True, False):
    cpu = faiss.IndexHNSWCagra()
    cpu.base_level_only = base_only
    gpu.copyTo(cpu)
    cpu_sweep(cpu, "level 0" if base_only else "hierarchical")

for topk in (64, 128, 256):
    for width in (1, 2, 4):
        params = faiss.SearchParametersCagra()
        params.itopk_size = topk
        params.search_width = width
        measure(gpu, params, ("GPU", topk, width))
```

[Faiss conversion](https://github.com/facebookresearch/faiss/blob/v1.16.1/faiss/gpu/GpuIndexCagra.cu) derives the CPU HNSW parameter M from half the output degree. GD 64 therefore gives M 32 on export. Set `base_level_only` **before** `copyTo`. True searches the imported base layer. False builds upper levels for hierarchical CPU search. Both CPU runs reuse the GPU-built base graph. For native GPU search, keep `itopk_size` at least as large as `k`. Tune the maximum iteration count separately if you need an explicit search limit.

## Reproduce the sweep in cuVS Bench

Use the full `sift-128-euclidean` dataset for the one-million-row IVF-PQ example. Save the next two files in an otherwise empty `migration/` directory. Each tests the two fixed-degree choices. Use a separate group for each GD/IGD pair when both degrees vary, because Bench expands lists as a Cartesian product.

**`migration/gpu.yaml`**

```yaml
name: faiss_gpu_cagra
constraints:
  build: cuvs_bench.config.algos.constraints.cuvs_cagra_build
  search: cuvs_bench.config.algos.constraints.cuvs_cagra_search
groups:
  migration:
    build:
      graph_degree: [64, 128]
      intermediate_graph_degree: [192]
      cagra_build_algo: [IVF_PQ]
      b_nlist: [500]
      b_niter: [10]
      b_ratio: [3.1622776601683795]
      ratio: [3.1622776601683795]
      b_pq_dim: [64]
      b_pq_bits: [4]
      s_nprobe: [35]
      s_smemLutDtype: [half]
    search:
      itopk: [64, 128, 256]
      search_width: [1, 2, 4]
```

**`migration/cpu.yaml`**

```yaml
name: faiss_gpu_cagra_hnsw
constraints:
  build: cuvs_bench.config.algos.constraints.cuvs_cagra_build
groups:
  migration:
    build:
      graph_degree: [64, 128]
      intermediate_graph_degree: [192]
      cagra_build_algo: [IVF_PQ]
      b_nlist: [500]
      b_niter: [10]
      b_ratio: [3.1622776601683795]
      ratio: [3.1622776601683795]
      b_pq_dim: [64]
      b_pq_bits: [4]
      s_nprobe: [35]
      s_smemLutDtype: [half]
      base_level_only: [true, false]
    search:
      efSearch: [32, 64, 128, 256]
```

The [Bench parameter parser](https://github.com/NVIDIA/cuvs/blob/ae75e4e9a00d652f131bcbdd8b72202956b56532/cpp/bench/ann/src/faiss/faiss_gpu_benchmark.cu) checks for `b_ratio` but reads `ratio` to compute the reciprocal training fraction. Supply both as shown. The wrapper fixes refinement at 1 and leaves the Faiss internal batch cap at 4,096. The same precision limitations as in Python apply. For fewer than one million rows, replace the IVF-PQ builder and all its `b_`, `s_` and `ratio` settings with `cagra_build_algo: [NN_DESCENT]` and `nn_descent_niter: [37]` for this example.

Set `DATASET_PATH` to the dataset root. Use a [cuVS Bench build](/user-guide/benchmarking-guide/cu-vs-bench-tool/introduction) that includes both Faiss GPU benchmarks.

```bash
python -m cuvs_bench.get_dataset --dataset sift-128-euclidean --dataset-path "$DATASET_PATH"
python -m cuvs_bench.run --dataset sift-128-euclidean --dataset-path "$DATASET_PATH" \
  --configuration migration --groups migration \
  --algorithms faiss_gpu_cagra,faiss_gpu_cagra_hnsw \
  --build --search --search-mode throughput --search-threads 1 -k 10 --batch-size 100
```

Use one search thread for the combined run. The Faiss GPU wrapper rejects multiple benchmark threads because they would share the same GPU resources. To sweep thread counts for the converted CPU index, run `faiss_gpu_cagra_hnsw` separately.

To search the converted indexes on another host, follow the [CPU-only search workflow](/user-guide/benchmarking-guide/cu-vs-bench-tool/usage#building-on-a-gpu-host-and-searching-on-a-cpu-only-host). Keep the build parameters and group name unchanged so Bench can find the saved indexes.

## Pick a configuration at matched recall

Use held-out queries with exact top-k neighbors for the same base vectors. Compute recall@k as the mean fraction of those IDs retrieved per query. Choose a target recall, discard runs below it, and compare latency or queries per second at that target. Keep the batch size, thread count and hardware fixed within each comparison. The Python example times warm searches with host inputs and outputs. Report build time, conversion time and memory separately. Equal search parameter values do not guarantee equal recall.
