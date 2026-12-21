# Reproducing the Range Search Benchmarks

This page regenerates the range search results on public datasets, on one GPU, with cuvs-bench commands only: the native range searches (IVF-Flat, the IVF-RaBitQ bit-plane index) and the stock top-k algorithms run as top-k + refine + cut (IVF-PQ, CAGRA, IVF-Flat, brute force, IVF-RaBitQ), in GPU memory on deep-10M, BigANN-10M, Text2Image-10M and wiki_all 10M, their precision, the Pareto plots, and wiki_all 88M with its rows on NVMe. Every dataset is a unit-normalized copy searched by inner product (the cosine similarity), with float16 rows and float32 queries.

The recall target is that at least 99% of the held-out queries reach a tie-tolerant recall of at least 0.99 (`meets_target` in the results). The queries of every dataset are split once, with a fixed seed, into tuning queries (used to calibrate probe margins) and held-out test queries (used for every reported metric).

Section 4 reproduces the headline numbers of deep-10M in about 45 minutes once the build and the data are ready; sections 5 to 9 run the full sweeps.

## 1. Environment and build

The published numbers were measured on NVIDIA RTX PRO 4500 Blackwell GPUs (32 GB) with driver 595.112.13 (CUDA 13.2), on AWS g7 instances, from builds with the CUDA 12.9 toolkit: the environment of `conda/environments/all_cuda-129_arch-x86_64.yaml` with the cuvs-bench Python packages added. `conda/environments/bench_ann_cuda-129_arch-x86_64.yaml` has the same toolkit and those packages. The packages came from the `conda-forge` and `rapidsai-nightly` channels, at these versions:

| Package | Version |
| --- | --- |
| `cuda-version` | 12.9 |
| `cuda-nvcc` | 12.9.86 |
| `cuda-cudart` | 12.9.79 |
| `libcublas` | 12.9.3.13 |
| `nccl` | 2.32.7.1 |
| `libraft` | 27.02.00a29 (nightly) |
| `librmm` | 27.02.00a19 (nightly) |

The remaining packages (`rmm`, `pylibraft`, `ucxx`, the compilers, CMake, Ninja and Python) came from the same channels on the same day.

Nightly packages move: these nightly builds may no longer be on the channel, and a later nightly of the same release can perform differently. On another host, a build with the CUDA 13.4 environment (`bench_ann_cuda-134_arch-x86_64.yaml`) reproduced the headline values of section 4 within about 5%, with identical answers. On one host, on deep-10M at about 10 matches per query, the queries per second of the CUDA 13.4 build over those of the CUDA 12.9 build (12 runs of each in ABBA order, 95% confidence intervals, the same recall in both) are 1.040 [1.036, 1.044] uncapped at batch size 1 and 0.984 [0.983, 0.986] at batch size 128; capped at the median answer, at batch size 128, 1.016 [1.015, 1.017] with `select: any` and 0.972 [0.971, 0.973] with `select: best`, so `best` runs at 0.752 of `any` with CUDA 13.4 and at 0.786 with CUDA 12.9. At batch size 128 the difference is in the exact level, whose kernel takes about 1.21 times as long per launch with CUDA 13.4 at the same register count, while the scan kernels run faster; at batch size 1 the kernels take 1.9% less time per query, and the rest of the gain is outside them (launch and runtime overhead). To pin an environment, create it from the file, fix the versions that matter (while the channel still has them), and record what you measured with:

```bash
conda env create -n cuvs_bench -f conda/environments/bench_ann_cuda-129_arch-x86_64.yaml
conda install -n cuvs_bench -c rapidsai-nightly -c conda-forge pip "cuda-nvcc=12.9.86" "librmm=27.02.00a19" "libraft=27.02.00a29"
conda activate cuvs_bench
conda list --explicit > cuvs_bench.lock    # an exact list to recreate the environment from
```

Then build cuVS and the benchmark executables from the root of a source checkout (see [Installation](/user-guide/benchmarking-guide/cu-vs-bench-tool/installation)):

```bash
export PARALLEL_LEVEL=14
./build.sh libcuvs bench-ann --no-nvtx --limit-bench-ann="CUVS_IVF_FLAT_ANN_BENCH;CUVS_IVF_RABITQ_BITPLANE_ANN_BENCH;\
CUVS_IVF_PQ_ANN_BENCH;CUVS_CAGRA_ANN_BENCH;CUVS_BRUTE_FORCE_ANN_BENCH;CUVS_IVF_RABITQ_ANN_BENCH"
export PYTHONPATH=$PWD/python/cuvs_bench   # an absolute path: run this from the root of the checkout
```

- `--no-nvtx`: the published numbers were measured without NVTX ranges, as the conda packages are built.
- The build installs the libraries and the executables (in `$CONDA_PREFIX/bin/ann`). Its install step builds every target, so `--limit-bench-ann` does not shorten it. With `-n` (no install step) only the listed executables are built, in `cpp/build/bench/ann`, and nothing is installed: pass `--executable-dir $PWD/cpp/build/bench/ann` to every `cuvs_bench.run` command. These executables look for `libcuvs.so` in the environment's `lib` directory before the build directory, so the environment must not hold another `libcuvs` (such as a `libcuvs` package).
- The last step of the build installs `python/cuvs_bench` with pip. In an environment without pip it fails, and the build exits with status 1, after the libraries and the executables are installed: the `PYTHONPATH` above makes that step unnecessary (or install pip, as above).
- The build takes about 28 minutes on 16 vCPUs with `PARALLEL_LEVEL=14` (a g7.4xlarge, 60 GiB of RAM), with a peak of about 15 GB of RAM. Each parallel compile job can take over 1 GB: on a host without swap, keep `PARALLEL_LEVEL` below the free memory in GB, since a build that runs out of memory is stopped.

Use a pool memory resource (the cuvs-bench default) so that per-call allocations do not distort small-batch latencies.

## 2. Datasets

All sources are public. `D` is the dataset directory (`--dataset-path`); set it to an absolute path before the commands of this page:

```bash
export D=$PWD/datasets
```

| Dataset | Rows, dim | Base | Queries |
| --- | --- | --- | --- |
| `deep-10M-inner` | 10M, 96 | first 10M rows of `https://storage.yandexcloud.net/yandex-research/ann-datasets/DEEP/base.1B.fbin` | `.../DEEP/query.public.10K.fbin` |
| `bigann-10M-inner` | 10M, 128 | first 10M rows of `https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks/bigann/base.1B.u8bin` | `.../bigann/query.public.10K.u8bin` |
| `text2image-10M-inner` | 10M, 200 | first 10M rows of `https://storage.yandexcloud.net/yandex-research/ann-datasets/T2I/base.1B.fbin` | first 10K rows of `.../T2I/query.public.100K.fbin` |
| `wiki_all_10M-inner` | 10M, 768 | first 10M rows of wiki_all 88M | wiki_all queries |
| `wiki_all_88M-inner` | 88M, 768 | [wiki_all 88M](/user-guide/benchmarking-guide/cu-vs-bench-tool/wiki-all-dataset) | wiki_all queries |

The first rows of the billion-scale files can be downloaded with HTTP range requests (8 header bytes plus `rows × dim × itemsize`); `normalize_bin` accepts such a partial file when `--rows` is given:

```bash
YDX=https://storage.yandexcloud.net/yandex-research/ann-datasets
FB=https://dl.fbaipublicfiles.com/billion-scale-ann-benchmarks
C="curl -fSL --retry 5"
mkdir -p raw $D/deep-10M-inner $D/bigann-10M-inner $D/text2image-10M-inner $D/wiki_all_10M-inner $D/wiki_all_88M-inner

$C -r 0-3840000007 $YDX/DEEP/base.1B.fbin -o raw/deep.base.fbin          # 8 + 10M x 96 x 4
$C $YDX/DEEP/query.public.10K.fbin -o raw/deep.query.fbin
$C -r 0-1280000007 $FB/bigann/base.1B.u8bin -o raw/bigann.base.u8bin     # 8 + 10M x 128
$C $FB/bigann/query.public.10K.u8bin -o raw/bigann.query.u8bin
$C -r 0-8000000007 $YDX/T2I/base.1B.fbin -o raw/t2i.base.fbin            # 8 + 10M x 200 x 4
$C -r 0-8000007 $YDX/T2I/query.public.100K.fbin -o raw/t2i.query.fbin    # 8 + 10K x 200 x 4
# wiki_all 88M: see the wiki_all page (10 parts, ~251 GB); base.88M.fbin and queries.fbin
ls -l raw
```

`ls -l raw` should show these sizes in bytes; a shorter file is an interrupted download (run its command again):

| File | Bytes |
| --- | --- |
| `deep.base.fbin` | 3,840,000,008 |
| `deep.query.fbin` | 3,840,008 |
| `bigann.base.u8bin` | 1,280,000,008 |
| `bigann.query.u8bin` | 1,280,008 |
| `t2i.base.fbin` | 8,000,000,008 |
| `t2i.query.fbin` | 8,000,008 |

```bash
N="python -m cuvs_bench.get_dataset.normalize_bin"
for s in deep:deep-10M-inner:10000000:10000 bigann:bigann-10M-inner:10000000:10000 \
         t2i:text2image-10M-inner:10000000:10000; do
  IFS=: read src name rows nq <<< "$s"
  b=$(ls raw/$src.base.*); q=$(ls raw/$src.query.*)
  $N $b $D/$name/base.f16bin --rows $rows
  $N $q $D/$name/queries.fbin --rows $nq
  $N $q $D/$name/queries.f16bin --rows $nq
done
$N wiki_all_88M/base.88M.fbin $D/wiki_all_88M-inner/base.f16bin
$N wiki_all_88M/base.88M.fbin $D/wiki_all_10M-inner/base.f16bin --rows 10000000
for name in wiki_all_88M-inner wiki_all_10M-inner; do
  $N wiki_all_88M/queries.fbin $D/$name/queries.fbin
  $N wiki_all_88M/queries.fbin $D/$name/queries.f16bin
done
```

The `*-inner` entries of `datasets.yaml` point at these files.

## 3. Ground truth

The radii are, for every 10M set, the median over the tuning queries of the distance of the 10th, 100th, 1,000th and 10,000th neighbor, rounded to four decimals. Pass them explicitly to reproduce the same files (or use `--range-radii-from-k=r10=10,r100=100,r1k=1000,r10k=10000`, which recomputes them):

| Dataset | `r10` | `r100` | `r1k` | `r10k` | other |
| --- | --- | --- | --- | --- | --- |
| `deep-10M-inner` | 0.7989 | 0.7553 | 0.6974 | 0.6120 | |
| `bigann-10M-inner` | 0.8886 | 0.8623 | 0.8283 | 0.7816 | |
| `text2image-10M-inner` | 0.5150 | 0.4846 | 0.4444 | 0.3895 | |
| `wiki_all_10M-inner` | 0.6824 | 0.6252 | 0.5593 | 0.4785 | `knn100`: per query, the 100th neighbor |
| `wiki_all_88M-inner` | 0.76 | | 0.63 | 0.56 | `knn100eq`: 0.6945 |

```bash
G="python -m cuvs_bench.generate_groundtruth --metric=inner_product --range-split-seed=5757 --range-tune-fraction=0.5"
$G $D/deep-10M-inner/base.f16bin --queries=$D/deep-10M-inner/queries.fbin --output=$D/deep-10M-inner/range \
   --range-radii=r10=0.7989,r100=0.7553,r1k=0.6974,r10k=0.6120
$G $D/bigann-10M-inner/base.f16bin --queries=$D/bigann-10M-inner/queries.fbin --output=$D/bigann-10M-inner/range \
   --range-radii=r10=0.8886,r100=0.8623,r1k=0.8283,r10k=0.7816
$G $D/text2image-10M-inner/base.f16bin --queries=$D/text2image-10M-inner/queries.fbin \
   --output=$D/text2image-10M-inner/range --range-radii=r10=0.5150,r100=0.4846,r1k=0.4444,r10k=0.3895
$G $D/wiki_all_10M-inner/base.f16bin --queries=$D/wiki_all_10M-inner/queries.fbin --output=$D/wiki_all_10M-inner/range \
   --range-radii=r10=0.6824,r100=0.6252,r1k=0.5593,r10k=0.4785 --range-per-query-k=knn100=100
$G $D/wiki_all_88M-inner/base.f16bin --queries=$D/wiki_all_88M-inner/queries.fbin --output=$D/wiki_all_88M-inner/range \
   --range-radii=r10=0.76,knn100eq=0.6945,r1k=0.63,r10k=0.56
```

A 10M set takes a few minutes on one GPU (deep-10M: about 5 minutes); wiki_all 88M streams its 134.5 GB of rows once.

The packaged `datasets.yaml` already holds the `range` blocks of these datasets. Each run also writes `range_dataset.yaml` into its `--output` directory: the `range` block for a new dataset, with its paths relative to the benchmark's `--dataset-path` (`deep-10M-inner/range/queries.test.fbin`), as the paths of `datasets.yaml` are, so the block pastes into `datasets.yaml` as it is. `generate_groundtruth --dataset-path` sets that directory; by default it is the parent of the dataset file's directory, `D` for the commands above.

## 4. Headline numbers in about 45 minutes

This section reproduces the five deep-10M headline cells at about 10 matches per query (`r10`): the bit-plane index at batch 1, 16 and 128, the best stock configuration at batch 1, and the capped search at batch 128. It needs the build (section 1) and deep-10M's files and ground truth, which these commands make (the deep-10M lines of sections 2 and 3; about 10 minutes after the download, which is 3.8 GB). The ground truth is generated at all four radii: calibration at build time reads the `r10k` tuning ground truth.

```bash
export D=$PWD/datasets
YDX=https://storage.yandexcloud.net/yandex-research/ann-datasets
mkdir -p raw $D/deep-10M-inner
curl -fSL --retry 5 -r 0-3840000007 $YDX/DEEP/base.1B.fbin -o raw/deep.base.fbin   # 3,840,000,008 bytes
curl -fSL --retry 5 $YDX/DEEP/query.public.10K.fbin -o raw/deep.query.fbin         # 3,840,008 bytes
N="python -m cuvs_bench.get_dataset.normalize_bin"
$N raw/deep.base.fbin $D/deep-10M-inner/base.f16bin --rows 10000000
$N raw/deep.query.fbin $D/deep-10M-inner/queries.fbin --rows 10000
$N raw/deep.query.fbin $D/deep-10M-inner/queries.f16bin --rows 10000
python -m cuvs_bench.generate_groundtruth $D/deep-10M-inner/base.f16bin --queries=$D/deep-10M-inner/queries.fbin \
  --output=$D/deep-10M-inner/range --metric=inner_product --range-split-seed=5757 --range-tune-fraction=0.5 \
  --range-radii=r10=0.7989,r100=0.7553,r1k=0.6974,r10k=0.6120
```

**How a headline value is computed.** Every value is in GPU memory, in latency mode (closed loop, one search thread, one batch in flight), the throughput of the timed loop (`items_per_second`, `throughput` in the CSV files) over the held-out test queries. For each configuration, take the median over 3 runs; a configuration counts only if all its runs meet the target (`meets_target`, or `capped_meets_target` for a capped row). The value of a cell is the best such configuration: for the bit-plane index, over its `range` group (`range_cap` for capped rows); for "stock", over the five `range_topk` groups (`range_topk_cap` for capped rows) of IVF-PQ, CAGRA, IVF-Flat, brute force and IVF-RaBitQ, with their refine configurations. IVF-Flat's native range search (`range_calibrated`) is reported as a row of its own, apart from both.

The best configuration of these cells is the 2-bit index with Lloyd lists, so the bit-plane runs here use the packaged `range` and `range_cap` groups restricted to that index (the packaged `range` group also builds 4- and 6-bit and balanced-list indexes). Passed with `--configuration`, the file replaces the packaged configuration of `cuvs_ivf_rabitq_bitplane` (so it repeats the `constraints` line):

```bash
mkdir -p headline
cat > headline/cuvs_ivf_rabitq_bitplane.yaml << 'EOF'
name: cuvs_ivf_rabitq_bitplane
constraints:
  search: cuvs_bench.config.algos.constraints.cuvs_ivf_rabitq_bitplane_search
groups:
  range:
    build: {nlist: [16384], bits_per_dim: [2], kmeans_type: [lloyd], niter: [20], calibrate: [true],
            calib_coverage: [0.995], calib_alpha: [0.008]}
    search: {calibrated: [true, false], exact: [false, true], failure_probability: [1.0e-5],
             cuda_graph: [false, true], kernel: [auto, mma], scan_group_size: [0, 16, 32], exact_regroup: [false, true]}
  range_cap:
    build: {nlist: [16384], bits_per_dim: [2], kmeans_type: [lloyd], niter: [20], calibrate: [true],
            calib_coverage: [0.995], calib_alpha: [0.008]}
    search: {calibrated: [true], exact: [false], failure_probability: [1.0e-5],
             max_k: [0, median_x1, median_x10, median_x100], exact_totals: [false, true], select: [any, best]}
EOF
BP="--algorithms cuvs_ivf_rabitq_bitplane --configuration headline"
STOCK="cuvs_ivf_pq cuvs_cagra cuvs_ivf_flat cuvs_brute_force cuvs_ivf_rabitq"
R="python -m cuvs_bench.run --dataset deep-10M-inner --range-radius r10 -k 10 --search-mode latency"

# Indexes (about 3 minutes)
for g in range range_cap; do $R --build --dataset-path $D $BP --groups $g --batch-size 1; done
for a in $STOCK; do $R --build --dataset-path $D --algorithms $a --groups range_topk --batch-size 1; done

# Three runs (about 14 minutes each); runs 2 and 3 use their own dataset directories (see section 5)
for n in 1 2 3; do
  P=$D; [ $n = 1 ] || P=$D-run$n
  if [ $n != 1 ]; then
    mkdir -p $P/deep-10M-inner/result
    for f in $D/deep-10M-inner/*; do [ "${f##*/}" = result ] || ln -sfn "$f" $P/deep-10M-inner/; done
    cp -r $D/deep-10M-inner/result/build $P/deep-10M-inner/result/
  fi
  $R --search --dataset-path $P $BP --groups range --batch-size 1                                 # 1: bit-plane, batch 1
  for a in $STOCK; do $R --search --dataset-path $P --algorithms $a --groups range_topk --batch-size 1; done   # 2: stock, batch 1
  $R --search --dataset-path $P $BP --groups range --batch-size 16                                # 3: bit-plane, batch 16
  $R --search --dataset-path $P $BP --groups range --batch-size 128                               # 4: bit-plane, batch 128
  $R --search --dataset-path $P $BP --groups range_cap --batch-size 128                           # 5: capped, batch 128
done
```

The rule above, applied to the three runs' CSV files:

```python
import os
import pandas as pd

D = os.environ["D"]
RUNS = [D, D + "-run2", D + "-run3"]
STOCK = ["cuvs_ivf_pq", "cuvs_cagra", "cuvs_ivf_flat", "cuvs_brute_force", "cuvs_ivf_rabitq"]
PARAMS = ["nprobe", "topk", "refine", "calibrated", "exact", "cuda_graph", "scan_group_size", "exact_regroup",
          "max_k", "exact_totals", "search_label"]


def cell(algo_group, bs, target="meets_target", rows=None):
    runs = [pd.read_csv(f"{r}/deep-10M-inner/result/search/{algo_group},r10,bs{bs},raw.csv") for r in RUNS]
    # The rows of the three runs are the same configurations in the same order.
    assert all(run["index_name"].tolist() == runs[0]["index_name"].tolist() for run in runs), algo_group
    keep = rows(runs[0]) if rows else pd.Series(True, index=runs[0].index)
    ok = pd.concat([run[target] == 1 for run in runs], axis=1).all(axis=1) & keep
    qps = pd.concat([run["throughput"] for run in runs], axis=1)[ok].median(axis=1)
    if qps.empty:
        return 0, "none meets the target"
    i = qps.idxmax()
    params = " ".join(f"{c}={runs[0].loc[i, c]}" for c in PARAMS if c in runs[0] and pd.notna(runs[0].loc[i, c]))
    return round(float(qps[i])), runs[0].loc[i, "index_name"], params


def capped_any_x1(df):
    return (df["max_k_median_multiple"] == 1) & df["search_label"].str.contains('select="any"', na=False)


print("1 bit-plane b1  ", cell("cuvs_ivf_rabitq_bitplane,range", 1))
print("2 stock b1      ", max((cell(f"{a},range_topk", 1) for a in STOCK), key=lambda c: c[0]))
print("3 bit-plane b16 ", cell("cuvs_ivf_rabitq_bitplane,range", 16))
print("4 bit-plane b128", cell("cuvs_ivf_rabitq_bitplane,range", 128))
print("5 capped b128   ", cell("cuvs_ivf_rabitq_bitplane,range_cap", 128, "capped_meets_target", capped_any_x1))
```

The published values (queries/s). Expect each within about 5% on another host of the same type, with either CUDA toolkit: hosts differ by about 3% with the same build, and a CUDA 13.4 build on another host measured -3.5% to +4.9%. The answers (`Recall`, `precision`) and the winning configurations should be the same:

| Cell | Published | Winning configuration |
| --- | --- | --- |
| 1: bit-plane, batch 1 | 9,603 | 2-bit Lloyd index; `calibrated: true`, `exact: false`, `kernel: auto`, `scan_group_size: 0`, no CUDA graph, no regroup |
| 2: best stock, batch 1 | 2,067 | IVF-PQ `range_topk`: `pq_dim: 96`, `nprobe: 512`, `topk: 65536`, `refine: true` |
| 3: bit-plane, batch 16 | 39,252 | as cell 1 |
| 4: bit-plane, batch 128 | 103,261 | as cell 1; p99 about 1.5 ms, so also the fastest of these batch sizes within a p99 of 2 ms |
| 5: capped, `select: any`, k = 1x the median answer, batch 128 | 127,970 | `max_k` = 10 (the median), `exact_totals: false` |

The `precision` of cells 1, 3 and 4 is 0.9999998.

## 5. In GPU memory: every engine, every radius, every batch size

Each engine runs with the range group of its packaged configuration (`config/algos/<algo>.yaml`): a parameter grid like the other groups of that file. The native range searches have their own groups; the stock algorithms run through the [top-k path](/user-guide/benchmarking-guide/cu-vs-bench-tool/range-search#top-k-algorithms-in-range-mode) with `topk` up to 262,144 and refine on and off. `--search-mode` is given to the build commands too: without it, `cuvs_bench.run` asks for it on the terminal (and stops where there is none).

```bash
ENGINES="cuvs_ivf_rabitq_bitplane.range cuvs_ivf_flat.range_calibrated cuvs_ivf_flat.range_topk \
         cuvs_ivf_pq.range_topk cuvs_cagra.range_topk cuvs_brute_force.range_topk cuvs_ivf_rabitq.range_topk"
for ds in deep-10M-inner bigann-10M-inner text2image-10M-inner wiki_all_10M-inner; do
  for e in $ENGINES; do         # build every index once
    python -m cuvs_bench.run --build --dataset $ds --dataset-path $D --algorithms ${e%%.*} --groups ${e#*.} \
      --range-radius r10 -k 10 --batch-size 1 --search-mode latency
  done
  for b in 1 16 128 1024; do
    for r in r10 r100 r1k r10k; do
      for e in $ENGINES; do
        python -m cuvs_bench.run --search --dataset $ds --dataset-path $D --algorithms ${e%%.*} \
          --groups ${e#*.} --range-radius $r -k 10 --batch-size $b --search-mode latency
      done
    done
  done
done
```

Every run writes its CSV files (raw results and Pareto frontiers) next to its JSON results. Configurations whose memory does not fit the GPU (for example the largest `topk` at the largest batch) report an error and the sweep goes on. The pool behind these allocations starts at 1 GiB and grows, with no cap, by the larger of the request and its current size, so an index close to the GPU's memory can fail to load or search even though it fits; cuvs-bench has no option to size or cap the pool ([GPU memory](/user-guide/benchmarking-guide/cu-vs-bench-tool/range-search#algorithms)). In the exported CSV files a configuration meets the target when `meets_target` is 1; section 4 gives how a headline value is computed, and `truncated_share` shows where a top-k pipeline is capped by its `topk`.

**Run time.** On deep-10M at `r10`, building the seven groups' indexes took about 3 minutes, and one search loop over the seven groups about 24 minutes at batch 1 (18 of them for the bit-plane `range` grid), 12 at 16 and 17 at 128. A whole dataset (four radii, four batch sizes) takes several hours on one GPU of this class; larger radii, and the 200- and 768-dimension sets, take longer.

**Grids by dimension.** A grid point that does not apply is skipped by the configuration's constraints: IVF-PQ's `pq_dim: 384` runs only where it is at most the dataset's dimension (wiki_all, D = 768; deep-10M, BigANN-10M and Text2Image-10M run `pq_dim: 96` only), and CAGRA's `itopk` must be at least `topk`, so 6 of its 8 `range_topk` configurations run on every dataset.

**Repeated runs.** A run writes `<algo>,<group>,<radius>,bs<batch size>.json` and its CSV files, so running it again replaces them. To keep repeats side by side, give each repeat its own dataset path: links to the dataset's files and indexes, its own results, and a copy of the build results:

```bash
for n in 2 3; do
  P=$D-run$n; mkdir -p $P/deep-10M-inner/result
  for f in $D/deep-10M-inner/*; do [ "${f##*/}" = result ] || ln -sfn "$f" $P/deep-10M-inner/; done
  cp -r $D/deep-10M-inner/result/build $P/deep-10M-inner/result/
done
# then the search loop above with --dataset-path $D-run2, and again with $D-run3
```

**Throughput under a latency bound.** In latency mode each timed call is one batch, and a query's latency is its batch's: `Latency_p99` is the 99th percentile over the timed batches (in seconds), closed loop, with one batch in flight. The best throughput under a p99 bound at a batch size is that of the fastest target-meeting configuration whose `Latency_p99` is within the bound; the best over batch sizes is the answer for that bound. For 2 ms at batch 16:

```python
import os
import pandas as pd

df = pd.read_csv(f'{os.environ["D"]}/deep-10M-inner/result/search/cuvs_ivf_rabitq_bitplane,range,r10,bs16,raw.csv')
ok = df[(df["meets_target"] == 1) & (df["Latency_p99"] <= 2e-3)]
print(ok.sort_values("throughput").tail(1)[["index_name", "search_label", "throughput", "Latency_p99"]])
```

To run one configuration again (for example the one found this way), write a group with that single configuration (one value per parameter) into a file named after the algorithm, in a directory of its own, and pass the directory with `--configuration`: the file replaces the algorithm's packaged configuration, as in section 4 (keep its `name` and `constraints` lines). Open-loop latency under load is in section 8.

## 6. Pareto plots and precision

One plot per dataset, radius and batch size, against the share of queries with recall at least 0.99 (and against the pair recall with `--x-metric recall`). The output directory must exist:

```bash
mkdir -p plots
for ds in deep-10M-inner bigann-10M-inner text2image-10M-inner wiki_all_10M-inner; do
  for r in r10 r100 r1k r10k; do
    for b in 1 16 128 1024; do
      python -m cuvs_bench.plot --dataset $ds --dataset-path $D --output-filepath plots --search \
        --groups range,range_calibrated,range_topk --range-radius $r -bs $b \
        --x-metric share --mode throughput --x-start 0.5
    done
  done
done
```

The `precision` and `precision_strict` columns of the same results are the share of returned pairs that are true matches, with and without the tie tolerance. The bit-plane index can return a pair accepted from its codes that is not a true match (with the per-pair failure probability of its `failure_probability` parameter); its configurations with `exact: true` return only true matches.

## 7. wiki_all 88M with rows on NVMe

cuvs-bench stops a build or search run of a benchmark executable after `--timeout` seconds for each index of the run, an hour by default. An out-of-core run can take longer (for example many `cold` or `direct` configurations, which read the rows from the drive): give it a larger `--timeout`, or `--timeout 0` for no limit.

The `range_file` group keeps the first code level in GPU memory, the other levels in pinned host memory and reads the rows from the dataset file itself (`base.f16bin`, after its header). It builds two indexes, with Lloyd and with balanced lists (`kmeans_type: [lloyd, balanced]`); the reference configuration for wiki_all 88M (b = 1 and b = 128 here, and the open-loop points of section 8) is `kmeans_type: lloyd`, whose index and result names contain `kmeans_typelloyd`. Its searches read the rows through the page cache (`io_mode: buffered`) cold and warm, and with `O_DIRECT` (`io_mode: direct`, the worst case); with `cache: cold` the bench itself evicts the base file's pages before every timed call, so that the rows are read from the drive and not from memory (no privileges needed; see the page-cache paragraph of [Range Search](/user-guide/benchmarking-guide/cu-vs-bench-tool/range-search#metrics)):

```bash
for r in r10 knn100eq r1k; do
  for b in 1 128; do
    python -m cuvs_bench.run --dataset wiki_all_88M-inner --dataset-path $D --algorithms cuvs_ivf_rabitq_bitplane \
      --groups range_file --range-radius $r -k 10 --batch-size $b --search-mode latency
  done
done
# Two batches in flight (file reads of one batch overlap the GPU work of the other). A throughput run writes the
# same result file as the latency run of the same algorithm, group, radius and batch size (cuvs-bench does the same
# for top-k results: the search mode is not in the file name), so it gets its own dataset path: the dataset's files
# and indexes, without its results. With two search threads the `buffered` `cold` configurations fail (an eviction
# before every call would drop the other thread's pages): the run gives the `direct` and the warm numbers.
T=$D-throughput; mkdir -p $T/wiki_all_88M-inner
for f in $D/wiki_all_88M-inner/*; do [ "${f##*/}" = result ] || ln -sfn "$f" $T/wiki_all_88M-inner/; done
python -m cuvs_bench.run --search --dataset wiki_all_88M-inner --dataset-path $T --algorithms cuvs_ivf_rabitq_bitplane \
  --groups range_file --range-radius r10 -k 10 --batch-size 128 --search-mode throughput --search-threads 2
```

The `range_file_order` group runs the same searches on one Lloyd index with the rows in dataset order and in the index's order (`row_order: dataset` and `index`, the same answers). Its build also writes the index-ordered file, `range_file_order.rows.bin` next to the base file (as large as the base file's rows: 135 GB for wiki_all 88M). Run the loop above with `--groups range_file_order`.

The `range_levels_file` group places the refine levels of one Lloyd index (`level_bits: "2,2,2"`, `device_levels: 1`) with `host_levels`: the refine levels all pinned (`2`), level 1 pinned with level 2 on the level file (`1`), or all on the file (`0`); the rows are read with `O_DIRECT` in the index's order. Its build writes `range_levels_file.rows.bin` and `range_levels_file.levels.bin` next to the base file. Run the loop above with `--groups range_levels_file`. The published comparisons of pinned refine levels against refine levels on the level file are this group's `host_levels: 2` and `host_levels: 0` configurations.

## 8. Latency under load (open loop)

`--search-mode open_loop` measures the latency under load: it offers Poisson arrivals of single queries at `--arrival-rate` queries per second, and `--search-threads` servers take them. Each server takes every query that is waiting, up to `--batch-size`, as one batch, without waiting for more. The latency of a query runs from its scheduled arrival to the end of its batch. The first `--warmup` seconds are not measured; `--duration` seconds are; each experiment runs once. For wiki_all 88M with its rows on NVMe (the `range_file` group of section 7, whose reference configuration is `kmeans_type: lloyd`), at 100, 300 and 500 queries per second, batches of at most 128, with one and two servers:

```bash
for qps in 100 300 500; do
  for servers in 1 2; do
    python -m cuvs_bench.run --search --dataset wiki_all_88M-inner --dataset-path $D \
      --algorithms cuvs_ivf_rabitq_bitplane --groups range_file --range-radius r10 -k 10 \
      --search-mode open_loop --arrival-rate $qps --batch-size 128 --search-threads $servers \
      --warmup 5 --duration 30
  done
done
```

The results (`<algo>,<group>,r10-open<qps>x<servers>,bs128.json`) report the offered and achieved rates, the mean, p50, p99 and p99.9 latency (`Latency`, `Latency_p50`, `Latency_p99`, `Latency_p999`), the batches by size (`open_loop_batches_<n>`, power-of-two buckets) and the largest backlog. The percentiles are always reported; a load the servers cannot keep up with is also flagged `open_loop_overloaded: 1` (the backlog grew over the measured window), and its percentiles then mostly measure waiting. The `.latencies.jsonl` file next to the results holds every measured query's latency.

## 9. Result cap

The cap groups sweep `max_k` (and the stock pipelines' `topk`) over 1, 10 and 100 times the tuning queries' median answer size at each radius, next to the uncapped run (see [Result cap](/user-guide/benchmarking-guide/cu-vs-bench-tool/range-search#result-cap)). The grid of every radius is written to `result/search/cap_grid,<radius>.json`. In GPU memory:

```bash
CAP="cuvs_ivf_rabitq_bitplane.range_cap cuvs_ivf_flat.range_cap cuvs_ivf_flat.range_topk_cap \
     cuvs_ivf_pq.range_topk_cap cuvs_cagra.range_topk_cap cuvs_brute_force.range_topk_cap cuvs_ivf_rabitq.range_topk_cap"
for ds in deep-10M-inner wiki_all_10M-inner; do
  for e in $CAP; do
    python -m cuvs_bench.run --build --dataset $ds --dataset-path $D --algorithms ${e%%.*} --groups ${e#*.} \
      --range-radius r10 -k 10 --batch-size 1 --search-mode latency
  done
  for r in r10 r100 r1k r10k; do
    for b in 1 128; do
      for e in $CAP; do
        python -m cuvs_bench.run --search --dataset $ds --dataset-path $D --algorithms ${e%%.*} \
          --groups ${e#*.} --range-radius $r -k 10 --batch-size $b --search-mode latency
      done
    done
  done
done
```

A capped row's target is on the capped recall: it meets it when `capped_meets_target` is 1 (`meets_target` still compares with the full answer, which a capped row does not return), and `max_k_median_multiple` gives its k as a multiple of the median answer. In the CSV files, parameters with text values (`select` here; `kernel`, `io_mode` and the like elsewhere) are in the `search_label` column, not in columns of their own. Compare `capped_share_q_recall_ge_0.99`, `truncated_share`, the latency counters and the answer-size buckets of each k with the `max_k: 0` row. The `select: best` rows (the `max_k` nearest pairs) also report `best_share_q_recall_ge_0.99`, as the stock top-k rows do: compare those two at the same k. For the out-of-core index, run the `range_file_cap` group as in section 7 (`cache: cold`): `file_reads_per_query` and `file_bytes_per_query` show the reads that the cap saves without exact totals. Latency under load works as in section 8 with `--groups range_cap`: every configuration of the group (every k, with and without exact totals) is one open-loop experiment.
