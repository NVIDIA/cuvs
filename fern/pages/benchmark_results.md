---
slug: user-guide/benchmarking-guide/benchmark-results
---

# Benchmark Results

Select a GPU, then choose a dataset and a query batch size. Read the search curves at
the same recall and neighbor count. The fastest build and the fastest search may use
different index parameters.

<Tabs>
<Tab title="H100">

## Faiss with cuVS

NVIDIA compared IVF-Flat and IVF-PQ with the original Faiss GPU implementations, and
CAGRA with CPU HNSW on an Intel Xeon Platinum 8480CL. The online charts pair average
build times with latency frontiers. The offline charts report throughput for batches
of 10,000 queries.

| Dataset | Vectors × dimensions | Index | Build time and online latency | Batch throughput |
| --- | --- | --- | --- | --- |
| DEEP images | 100M × 96 | IVF-Flat, IVF-PQ | [Figure 1a](https://developer.nvidia.com/blog/enhancing-gpu-accelerated-vector-search-in-faiss-with-nvidia-cuvs/#ivf_cuvs_versus_faiss_gpu_classic) | [Figure 2, left](https://developer.nvidia.com/blog/enhancing-gpu-accelerated-vector-search-in-faiss-with-nvidia-cuvs/#batch_offline_throughput) |
| Text embeddings | 5M × 1,536 | IVF-Flat, IVF-PQ | [Figure 1b](https://developer.nvidia.com/blog/enhancing-gpu-accelerated-vector-search-in-faiss-with-nvidia-cuvs/#ivf_cuvs_versus_faiss_gpu_classic) | [Figure 2, right](https://developer.nvidia.com/blog/enhancing-gpu-accelerated-vector-search-in-faiss-with-nvidia-cuvs/#batch_offline_throughput) |
| DEEP images | 100M × 96 | CAGRA | [Figure 3a](https://developer.nvidia.com/blog/enhancing-gpu-accelerated-vector-search-in-faiss-with-nvidia-cuvs/#graph-based_indexes_cuvs_cagra_versus_faiss_hnsw_cpu) | [Figure 4, left](https://developer.nvidia.com/blog/enhancing-gpu-accelerated-vector-search-in-faiss-with-nvidia-cuvs/#graph-based_indexes_cuvs_cagra_versus_faiss_hnsw_cpu) |
| Text embeddings | 5M × 1,536 | CAGRA | [Figure 3b](https://developer.nvidia.com/blog/enhancing-gpu-accelerated-vector-search-in-faiss-with-nvidia-cuvs/#graph-based_indexes_cuvs_cagra_versus_faiss_hnsw_cpu) | [Figure 4, right](https://developer.nvidia.com/blog/enhancing-gpu-accelerated-vector-search-in-faiss-with-nvidia-cuvs/#graph-based_indexes_cuvs_cagra_versus_faiss_hnsw_cpu) |

For GPU search, follow the CAGRA curve. The HNSW search of a GPU-built graph runs
on the CPU. See the [experiment setup](https://developer.nvidia.com/blog/enhancing-gpu-accelerated-vector-search-in-faiss-with-nvidia-cuvs/#benchmarking_faiss_with_cuvs) for the datasets and baselines.

</Tab>
<Tab title="A100">

## CAGRA scaling study

The [original CAGRA study](https://arxiv.org/abs/2308.15136) reports graph construction
times for three subsets of DEEP. Figures 15 and 16 compare CAGRA on an NVIDIA A100
with HNSW on an AMD EPYC 7742 CPU. These historical results describe the research
implementation. Use them to explore scaling within that experiment.

| Dataset | CAGRA graph construction | Search throughput at recall@10 and recall@100 |
| --- | ---: | --- |
| DEEP-1M | 14.6 s | [Figure 16, left](https://arxiv.org/pdf/2308.15136#page=12) |
| DEEP-10M | 130.4 s | [Figure 16, center](https://arxiv.org/pdf/2308.15136#page=12) |
| DEEP-100M | 1,305.6 s | [Figure 16, right](https://arxiv.org/pdf/2308.15136#page=12) |

[Figure 15](https://arxiv.org/pdf/2308.15136#page=11) breaks construction into the
initial k-nearest-neighbor graph and graph optimization. Figure 16 uses 10,000 queries
per batch. Compare the FP16 and FP32 curves separately.

</Tab>
</Tabs>

## Measure your workload

The two studies use different implementations and baselines, so their results cannot
isolate the effect of changing GPUs. Use [cuVS Bench](/user-guide/benchmarking-guide/cu-vs-bench-tool)
to rerun a common dataset and parameter sweep. Record the software versions, GPU, metric,
neighbor count, batch size and build parameters. Use the
[comparison methodology](/user-guide/benchmarking-guide/methodologies) to select
a configuration that meets your recall target and build-time budget.
