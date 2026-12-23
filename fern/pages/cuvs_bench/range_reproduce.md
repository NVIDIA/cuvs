# Reproducing the Range Search Benchmarks

This page regenerates the range search results on public datasets, on one GPU, with cuvs-bench commands only: the native range searches (IVF-Flat, the IVF-RaBitQ bit-plane index) and the stock top-k algorithms run as top-k + refine + cut (IVF-PQ, CAGRA, IVF-Flat, brute force, IVF-RaBitQ), in GPU memory on deep-10M, BigANN-10M, Text2Image-10M and wiki_all 10M, their precision, the Pareto plots, and wiki_all 88M with its rows on NVMe. Every dataset is a unit-normalized copy searched by inner product (the cosine similarity), with float16 rows and float32 queries.

The recall target is that at least 99% of the held-out queries reach a tie-tolerant recall of at least 0.99 (`meets_target` in the results); section 10 also uses the recall levels 0.95 and 0.90. The queries of every dataset are split once, with a fixed seed, into tuning queries (used to calibrate probe margins) and held-out test queries (used for every reported metric).

Section 4 reproduces the headline numbers of deep-10M in about 45 minutes once the build and the data are ready; sections 5 to 9 run the full sweeps; section 10 repeats the in-memory cells at the recall targets 0.95 and 0.90, and at recall 1.0 for every query.

The comparison with the epsilon-neighborhood search proposed in cuVS pull request #3189 (fp16 brute force, at its commit 9ffe74cd) was measured outside cuvs-bench with that pull request's own kernels; this page does not cover it.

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

Nightly packages move: these nightly builds may no longer be on the channel, and a later nightly of the same release can perform differently. To pin an environment, create it from the file, fix the versions that matter (while the channel still has them), and record what you measured with:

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
- The build installs the libraries and the executables (in `$CONDA_PREFIX/bin/ann`). Its install step builds every target, so `--limit-bench-ann` does not shorten it. With `-n` (no install step) only the listed executables are built, in `cpp/build/bench/ann`, and nothing is installed: pass `--executable-dir $PWD/cpp/build/bench/ann` to every `cuvs_bench.run` command. These executables look for `libcuvs.so` in the environment's `lib` directory before the build directory, so the environment must not hold another `libcuvs` (such as a `libcuvs` package). The `bench_ann_*` environments install the `libcuvs` and `cuvs` packages: with `-n`, remove them first (`conda remove --force libcuvs cuvs`) or use the `all_*` environment.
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

The first rows of these files can be downloaded with HTTP range requests (8 header bytes plus `rows x dim x itemsize`); `normalize_bin` accepts such a partial file when `--rows` is given:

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

Once the capped run has written `cap_grid,r10.json`, each run's CSV export prints `Error processing file cap_grid,r10.json: 'benchmarks'. Skipping...` with a traceback; that is harmless (section 9). The rule above, applied to the three runs' CSV files:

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

The published values (queries/s). Expect each within a few percent on another host of the same type with the CUDA 12.9 build: on these runs, the same build on two hosts of the same type measured 0.8% apart (section 10's bit-plane anchor arm, `anchor_ours`, re-run on the second host in 6 cells: deep-10M and wiki_all 10M at `r10` batch 1, `r100` batch 16 and `r1k` batch 128). The answers (`recall` and `precision` in the CSV files; `Recall` in the JSON results) and the winning configurations should be the same, except where two configurations run within noise of each other (at batch 1 the `exact: true` variant of cell 1's configuration runs within 0.3% of it, and in cells 3 and 4 the same configuration with CUDA graphs on runs within about 1%):

| Cell | Published | Winning configuration |
| --- | --- | --- |
| 1: bit-plane, batch 1 | 9,662 | 2-bit Lloyd index; `calibrated: true`, `exact: false`, `kernel: auto`, `scan_group_size: 0`, no CUDA graph, no regroup |
| 2: best stock, batch 1 | 2,067 | IVF-PQ `range_topk`: `pq_dim: 96`, `nprobe: 512`, `topk: 65536`, `refine: true` |
| 3: bit-plane, batch 16 | 39,485 | as cell 1 |
| 4: bit-plane, batch 128 | 104,790 | as cell 1; p99 about 1.5 ms, so also the fastest of these batch sizes within a p99 of 2 ms |
| 5: capped, `select: any`, k = 1x the median answer, batch 128 | 124,877 | `max_k` = 10 (the median), `exact_totals: false` |

Cells 1, 3 and 4 are the runs of section 10's anchor arm (cell 1's configuration alone); the commands above take the maximum over the whole group, which picks the same configuration or one within noise of it, and cell 5 comes from the runs of the packaged `range_cap` group of section 9.

The `precision` of cells 1, 3 and 4 is 0.9999998.

## 5. In GPU memory: every engine, every radius, every batch size

Each engine runs with the range group of its packaged configuration (`config/algos/<algo>.yaml`): a parameter grid like the other groups of that file. The native range searches have their own groups; the stock algorithms run through the [top-k path](/user-guide/benchmarking-guide/cu-vs-bench-tool/range-search#top-k-algorithms-in-range-mode) with `topk` up to 262,144 (CAGRA: up to 1,024) and refine on and off (IVF-RaBitQ: refine on; brute force is exact). `--search-mode` is given to the build commands too: without it, `cuvs_bench.run` asks for it on the terminal (and stops where there is none).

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

**Batch sizes 2 to 64.** The latency-bound figure also uses batch sizes 2, 4, 8, 32 and 64. Its bit-plane points come from one sweep of the anchor configuration and its CUDA-graph twin (`sla_ours`, section 10) at batch 1, 2, 4, 8, 16, 32, 64, 128 and 1,024 at every radius; the bit-plane runs of this section give none of its values. The stock top-k groups ran at 1, 16, 128 and 1024, and at the five other sizes only each radius's pick: the configuration of the five `range_topk` groups with the highest median queries per second at batch 128 among those that meet the target in all 3 runs (ties: the lower median `Latency_p99`), run alone as at the end of this section. CAGRA was never a pick, so it ran at 1, 16, 128 and 1024 only. The picks, from the three runs' CSV files at batch 128 (`range_topk` uncapped, `range_topk_cap` capped, section 9); write each printed configuration as a one-configuration group, as at the end of this section, and run it at 2, 4, 8, 32 and 64:

```python
import os
import pandas as pd

D = os.environ["D"]
RUNS = [D, D + "-run2", D + "-run3"]
STOCK = ["cuvs_ivf_flat", "cuvs_ivf_pq", "cuvs_cagra", "cuvs_brute_force", "cuvs_ivf_rabitq"]
TARGET = {"range_topk": "meets_target", "range_topk_cap": "capped_meets_target"}
PARAMS = ["nprobe", "topk", "refine", "itopk", "max_k", "max_k_median_multiple", "search_label"]


def pick(ds, radius, group):
    best = None
    for algo in STOCK:
        files = [f"{r}/{ds}/result/search/{algo},{group},{radius},bs128,raw.csv" for r in RUNS]
        if not all(os.path.exists(f) for f in files):
            continue
        runs = [pd.read_csv(f) for f in files]
        cols = ["index_name", TARGET[group], "throughput", "Latency_p99"]
        if not all(c in run for run in runs for c in cols):
            continue    # every configuration failed (the export then has the benchmark's own columns)
        assert all(run["index_name"].tolist() == runs[0]["index_name"].tolist() for run in runs), algo
        ok = pd.concat([run[TARGET[group]] == 1 for run in runs], axis=1).all(axis=1)
        qps = pd.concat([run["throughput"] for run in runs], axis=1).median(axis=1)
        p99 = pd.concat([run["Latency_p99"] for run in runs], axis=1).median(axis=1)
        for i in ok[ok].index:
            key = (qps[i], -p99[i])    # the highest median q/s; ties: the lower median p99
            if best is None or key > best[0]:
                best = (key, algo, runs[0].loc[i])
    if best is None:
        return "none meets the target"
    (q, p), algo, row = best
    params = " ".join(f"{c}={row[c]}" for c in PARAMS if c in row and pd.notna(row[c]))
    return f"{algo} {row['index_name']} {params}: {q:.0f} q/s, p99 {-p * 1e3:.2f} ms"


for ds in ["deep-10M-inner", "bigann-10M-inner", "text2image-10M-inner", "wiki_all_10M-inner"]:
    for radius in ["r10", "r100", "r1k", "r10k"]:
        for group in TARGET:
            print(ds, radius, group, pick(ds, radius, group))
```

In the figure of every method in GPU memory, a method's marker is its fastest target-meeting configuration by the rule of section 4, and its light markers are the 2nd and 3rd fastest target-meeting configurations of each method by the same rule.

Every run writes its CSV files (raw results and Pareto frontiers) next to its JSON results. Configurations whose memory does not fit the GPU (for example the largest `topk` at the largest batch) report an error and the sweep goes on. The pool behind these allocations starts at 1 GiB and grows, with no cap, by the larger of the request and its current size, so an index close to the GPU's memory can fail to load or search even though it fits; cuvs-bench has no option to size or cap the pool ([GPU memory](/user-guide/benchmarking-guide/cu-vs-bench-tool/range-search#algorithms)). In the exported CSV files a configuration meets the target when `meets_target` is 1; section 4 gives how a headline value is computed, and `truncated_share` shows where a top-k pipeline is capped by its `topk`.

**Run time.** On deep-10M at `r10`, building the seven groups' indexes took about 3 minutes, and one search loop over the seven groups about 24 minutes at batch 1 (18 of them for the bit-plane `range` grid), 12 at 16 and 17 at 128. A whole dataset (four radii, four batch sizes) takes several hours on one GPU of this class; larger radii, and the 200- and 768-dimension sets, take longer.

**Grids by dimension.** A grid point that does not apply is skipped by the configuration's constraints: IVF-PQ's `pq_dim: 384` runs only where it is at most the dataset's dimension (wiki_all, dimension 768; deep-10M, BigANN-10M and Text2Image-10M run `pq_dim: 96` only), and CAGRA's `itopk` must be at least `topk`, so 6 of its 8 `range_topk` configurations run on every dataset.

**Repeated runs.** A run writes `<algo>,<group>,<radius>,bs<batch size>.json` and its CSV files, so running it again replaces them. To keep repeats side by side, give each repeat its own dataset path: links to the dataset's files and indexes, its own results, and a copy of the build results:

```bash
for n in 2 3; do
  P=$D-run$n; mkdir -p $P/deep-10M-inner/result
  for f in $D/deep-10M-inner/*; do [ "${f##*/}" = result ] || ln -sfn "$f" $P/deep-10M-inner/; done
  cp -r $D/deep-10M-inner/result/build $P/deep-10M-inner/result/
done
# then the search loop above with --dataset-path $D-run2, and again with $D-run3
```

**Throughput under a latency bound.** In latency mode each timed call is one batch, and a query's latency is its batch's: `Latency_p99` is the 99th percentile over the timed batches (in seconds), closed loop, with one batch in flight. The best throughput under a p99 bound at a batch size is that of the fastest target-meeting configuration whose `Latency_p99` is within the bound; the best over batch sizes is the answer for that bound. For 2 ms at batch 16, in one run of the `sla_ours` sweep (section 10):

```python
import pandas as pd

df = pd.read_csv("rt-out/deep-10M-inner/sla_ours/r10_b16/run1/cuvs_ivf_rabitq_bitplane,range,r10,bs16,raw.csv")
ok = df[(df["meets_target"] == 1) & (df["Latency_p99"] <= 2e-3)]
print(ok.sort_values("throughput").tail(1)[["index_name", "search_label", "throughput", "Latency_p99"]])
```

The latency-bound figure applies this rule over the batch sizes: per bound and method, the maximum over batch sizes of the fastest target-meeting configuration's median queries per second, at each batch size, among the configurations whose median `Latency_p99` over the 3 runs is within the bound. Its bit-plane points use the 3 runs of the `sla_ours` sweep, and its stock points the runs of this section. A 20 ms bound uses the same runs and rule; at Text2Image-10M `r1k` its bit-plane points also use batch 256 and 512 (section 10).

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

The `precision` and `precision_strict` columns of the same results are the share of returned pairs that are true matches, with and without the tie tolerance. The bit-plane index can return a pair accepted from its codes that is not a true match (with the per-pair failure probability of its `failure_probability` parameter); its configurations with `exact: true` return only true matches. Over every run of the plotted bit-plane configurations (the 2-bit Lloyd index of section 5, the configurations that meet the target), the lowest `precision` is 0.9999998.

## 7. wiki_all 88M with rows on NVMe

cuvs-bench stops a build or search run of a benchmark executable after `--timeout` seconds for each index of the run, an hour by default. An out-of-core run can take longer (for example many `cold` or `direct` configurations, which read the rows from the drive): give it a larger `--timeout`, or `--timeout 0` for no limit, as the loop below does.

The `range_file` group keeps the first code level in GPU memory, the other levels in pinned host memory and reads the rows from the dataset file itself (`base.f16bin`, after its header). It builds two indexes, with Lloyd and with balanced lists (`kmeans_type: [lloyd, balanced]`); its `kmeans_type: lloyd` configuration (index and result names with `kmeans_typelloyd`) has the same build parameters as the `range_file_order` index below (a separate index, whose build also writes an index-ordered row file), the index of the published 88M points and of the open-loop points of section 8. Its searches read the rows through the page cache (`io_mode: buffered`) cold and warm, and with `O_DIRECT` (`io_mode: direct`, the worst case); with `cache: cold` the bench itself evicts the base file's pages before every timed call, so that the rows are read from the drive and not from memory (no privileges needed; see the page-cache paragraph of [Range Search](/user-guide/benchmarking-guide/cu-vs-bench-tool/range-search#metrics)):

```bash
for r in r10 knn100eq r1k; do
  for b in 1 128; do
    python -m cuvs_bench.run --dataset wiki_all_88M-inner --dataset-path $D --algorithms cuvs_ivf_rabitq_bitplane \
      --groups range_file --range-radius $r -k 10 --batch-size $b --search-mode latency --timeout 0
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

The published 88M points come from the `range_file_order` group's four fresh-query configurations: `/0` (buffered, cold, dataset order), `/2` (direct, cold, dataset order), `/3` (buffered, cold, index order) and `/5` (direct, cold, index order); the warm ones repeat queries whose rows exceed the host's RAM. A configuration's value is its full pass: `b / Latency_all_mean` queries per second, with `Latency_all_p99` as its p99, the median of 3 runs. The pick is the fastest of the four by that median, but only if its range over the 3 runs does not overlap the runner-up's; otherwise the bench default `/0` is shown. At `r10`, batch 1, that is `/0`: 478.1 queries per second, a mean and p99 latency of 2.09 and 5.68 ms (the fastest of the four, `/2` at 520.6, overlaps the runner-up `/5` over the 3 runs).

The `range_file_order` group runs the same searches on one Lloyd index with the rows in dataset order and in the index's order (`row_order: dataset` and `index`, the same answers). Its build also writes the index-ordered file, `range_file_order.rows.bin` next to the base file (as large as the base file's rows: 135 GB for wiki_all 88M). Run the loop above with `--groups range_file_order`.

The `range_levels_file` group places the refine levels of one Lloyd index (`level_bits: "2,2,2"`, `device_levels: 1`) with `host_levels`: the refine levels all pinned (`2`), level 1 pinned with level 2 on the level file (`1`), or all on the file (`0`); the rows are read with `O_DIRECT` in the index's order. Its build writes `range_levels_file.rows.bin` and `range_levels_file.levels.bin` next to the base file. Run the loop above with `--groups range_levels_file`. The links of `$T` are made once: after the `range_file_order` or `range_levels_file` build, run its `ln` loop again before a throughput run of that group, so that `$T` also links the files the build wrote (`*.rows.bin`, `*.levels.bin`). The published comparisons of pinned refine levels against refine levels on the level file are this group's `host_levels: 2` and `host_levels: 0` configurations.

## 8. Latency under load (open loop)

`--search-mode open_loop` measures the latency under load: it offers Poisson arrivals of single queries at `--arrival-rate` queries per second, and `--search-threads` servers take them. Each server takes every query that is waiting, up to `--batch-size`, as one batch, without waiting for more. The latency of a query runs from its scheduled arrival to the end of its batch. The first `--warmup` seconds are not measured; `--duration` seconds are; each experiment runs once. For wiki_all 88M with its rows on NVMe (the `range_file_order` group of section 7), at 100, 300 and 500 queries per second, with one server, the published points ran two ways, 3 runs each: one query per batch (`--batch-size 1`, 2 s of warm-up and 10 s measured, every configuration of the group in one run), and batches of at most 128 (`--batch-size 128`, 5 s and 30 s, one configuration per run: cold, dataset order, direct and buffered):

```bash
O="python -m cuvs_bench.run --search --dataset wiki_all_88M-inner --dataset-path $D \
   --algorithms cuvs_ivf_rabitq_bitplane --groups range_file_order --range-radius r10 -k 10 \
   --search-mode open_loop --search-threads 1"
R=$D/wiki_all_88M-inner/result/search/cuvs_ivf_rabitq_bitplane,range_file_order,r10
for io in direct buffered; do
  mkdir -p open-$io
  cat > open-$io/cuvs_ivf_rabitq_bitplane.yaml << EOF
name: cuvs_ivf_rabitq_bitplane
constraints:
  search: cuvs_bench.config.algos.constraints.cuvs_ivf_rabitq_bitplane_search
groups:
  range_file_order:
    build: {nlist: [16384], bits_per_dim: [6], level_bits: ["2,2,2"], device_levels: [1], kmeans_type: [lloyd],
            niter: [20], calibrate: [true], calib_coverage: [0.995], calib_alpha: [0.008],
            row_file_path: [range_file_order.rows.bin]}
    search: {calibrated: [true], exact: [false], failure_probability: [1.0e-5], rows: [file], row_order: [dataset],
             io_mode: [$io], cache: [cold]}
EOF
done
mkdir -p open
for n in 1 2 3; do
  for qps in 100 300 500; do
    $O --arrival-rate $qps --batch-size 1 --warmup 2 --duration 10
    cp $R-open${qps}x1,bs1.json open/b1.$qps.run$n.json
    for io in direct buffered; do
      $O --configuration open-$io --arrival-rate $qps --batch-size 128 --warmup 5 --duration 30
      cp $R-open${qps}x1,bs128.json open/b128.$io.$qps.run$n.json
    done
  done
done
```

The published values are those of the `direct` cold configurations, which no page cache helps: with one query per batch, `/2` and `/5` together, the p99 the median over their runs: 7.2, 15.4 and 233.9 ms at 100, 300 and 500 queries per second; with batches of at most 128, `direct` in dataset order, the median of its 3 runs: 7.75, 13.72 and 21.19 ms. At 500 queries per second one query per batch is near the about 520 queries per second that one query in flight sustains with direct reads (section 7: `/2` 520.6, `/5` 519.7), so queueing sets that p99. Each run of the buffered configurations drops the page cache once, before its first arrival, and with 5 s and 30 s its arrivals repeat the 5,000 queries from 300 queries per second on (with 2 s and 10 s, at 500 only), so its later reads find pages of the earlier ones.

The results (`<algo>,<group>,r10-open<qps>x<servers>,bs<batch size>.json`) report the offered and achieved rates, the mean, p50, p99 and p99.9 latency (`Latency`, `Latency_p50`, `Latency_p99`, `Latency_p999`), the batches by size (`open_loop_batches_<n>`, power-of-two buckets) and the largest backlog. The percentiles are always reported; a load the servers cannot keep up with is also flagged `open_loop_overloaded: 1` (the backlog grew over the measured window), and its percentiles then mostly measure waiting. The `.latencies.jsonl` file next to the results holds every measured query's latency.

## 9. Result cap

The cap groups sweep `max_k` (and the stock pipelines' `topk`) over 1, 10 and 100 times the tuning queries' median answer size at each radius, next to the uncapped run (see [Result cap](/user-guide/benchmarking-guide/cu-vs-bench-tool/range-search#result-cap)). The grid of every radius is written to `result/search/cap_grid,<radius>.json`. The CSV export after every later run reads every JSON file there, and for these grid files, which hold no `benchmarks`, it prints `Error processing file cap_grid,<radius>.json: 'benchmarks'. Skipping...` with a traceback: that is harmless, and the results are exported. In GPU memory:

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

The capped batch-sweep figure runs `r10` at every batch size: the bit-plane and IVF-Flat `range_cap` groups at 1, 2, 4, 8, 16, 32, 64, 128 and 1024, the stock `range_topk_cap` groups at 1, 16, 128 and 1024, and at the five other sizes only the capped pick, chosen as in section 5 with `capped_meets_target` (the picks of section 5's snippet, every one a configuration capped at 1x the median answer, `max_k: median_x1`; at `r10` they were CAGRA on deep-10M and brute force on wiki_all 10M, and IVF-PQ and IVF-RaBitQ were never picks, so they ran at 1, 16, 128 and 1024 only):

```bash
for ds in deep-10M-inner wiki_all_10M-inner; do
  for b in 2 4 8 16 32 64 1024; do
    for e in cuvs_ivf_rabitq_bitplane.range_cap cuvs_ivf_flat.range_cap; do
      python -m cuvs_bench.run --search --dataset $ds --dataset-path $D --algorithms ${e%%.*} \
        --groups ${e#*.} --range-radius r10 -k 10 --batch-size $b --search-mode latency
    done
  done
  for b in 16 1024; do
    for e in cuvs_ivf_flat cuvs_ivf_pq cuvs_cagra cuvs_brute_force cuvs_ivf_rabitq; do
      python -m cuvs_bench.run --search --dataset $ds --dataset-path $D --algorithms $e \
        --groups range_topk_cap --range-radius r10 -k 10 --batch-size $b --search-mode latency
    done
  done
done
```

A capped row's target is on the capped recall: it meets it when `capped_meets_target` is 1 (`meets_target` still compares with the full answer, which a capped row does not return), and `max_k_median_multiple` gives its k as a multiple of the median answer. In the CSV files, parameters with text values (`select` here; `kernel`, `io_mode` and the like elsewhere) are in the `search_label` column, not in columns of their own. Compare `capped_share_q_recall_ge_0.99`, `truncated_share`, the latency counters and the answer-size buckets of each k with the `max_k: 0` row. The `select: best` rows (the `max_k` nearest pairs) also report `best_share_q_recall_ge_0.99`, as the stock top-k rows do: compare those two at the same k. For the out-of-core index, run the `range_file_cap` group as in section 7 (`cache: cold`): `file_reads_per_query` and `file_bytes_per_query` show the reads that the cap saves without exact totals. Latency under load works as in section 8 with `--groups range_cap`: every configuration of the group (every k, with and without exact totals) is one open-loop experiment.

## 10. Lower recall targets and recall 1.0 for every query

This section repeats the in-memory cells at two lower targets: at least 99% of the held-out test queries reach a tie-tolerant recall of at least R, for R = 0.95 and R = 0.90. Only the per-query level R changes; the share (99%), the query split, the radii, the ground truth and the tie tolerance are those of sections 3 to 5. The cells are those of the published tables: deep-10M, BigANN-10M, Text2Image-10M and wiki_all 10M at `r10`, `r100` and `r1k`, at batch 1, 16, 128 and 1,024 (IVF-Flat is shown at batch 1, 16 and 128). The two native range searches, the bit-plane index and IVF-Flat (`range_calibrated`), are calibrated, built and run again at each target; the stock pipelines are picked again from the runs of section 5. A third target asks for every query at recall 1.0, with exact arms of both native searches.

**The target in the results.** `meets_target` and `share_q_recall_ge_0.99` compare with 0.99 only. At a lower target, use `recall_p01`, the 1st percentile of the per-query recall by nearest rank: with m test queries, the recall of rank floor(0.01 (m - 1)) + 1 from the lowest, the 50th of the 5,000 test queries of each set. At batch 16 and 128 the quality pass evaluates whole batches only, 4,992 of the 5,000 test queries (all 5,000 at batch 1); the rank is the 50th there too. `recall_p01` of at least R means that at most 49 of them are below R (99.02% reach it), and a configuration meets the target when that holds in all 3 runs. At 0.99 this is one query stricter than `meets_target` (a share of at least 0.99: at most 50 queries below), which the 0.99 values of the other sections use. At batch 1,024 the quality pass evaluates 4,096 test queries (4 whole batches): the rank is the 41st, at most 40 of them are below R (99.02% reach it), and at 0.99 both rules allow 40.

**Calibration per target.** The bit-plane index probes by margins calibrated at build time for a per-query coverage (`calib_coverage`) at a share `calib_alpha` of the tuning queries ([Calibrated margins](/user-guide/api-guides/indexing-guide/range-search#calibrated-margins)), and its code levels wrongly reject a true match with probability at most `failure_probability`, over the rotation drawn at build time ([The per-pair failure budget](/user-guide/api-guides/indexing-guide/range-search#the-per-pair-failure-budget)). A query falls below R only if its probed lists hold less than `calib_coverage` of its matches or the code levels lose more than `calib_coverage` - R of them, so a query drawn like the tuning queries falls below R with probability at most `calib_alpha` + `failure_probability` / (`calib_coverage` - R) (Markov's inequality for the second). The 0.99 runs spend 0.008 + 1e-5 / 0.005 = 0.010. Each lower target keeps `calib_alpha` and `failure_probability` and moves `calib_coverage` to R + 0.005, so the bound stays 0.010. IVF-Flat's native range search (`range_calibrated`) is calibrated the same way; it has no code levels, so its bound is `calib_alpha` alone, and it takes the same `calib_coverage` as the bit-plane index at each target:

| Target R | `calib_coverage` | `calib_alpha` | `failure_probability` (bit-plane) |
| --- | --- | --- | --- |
| 0.99 (every other section) | 0.995 | 0.008 | 1e-5 |
| 0.95 | 0.955 | 0.008 | 1e-5 |
| 0.90 | 0.905 | 0.008 | 1e-5 |

**The configurations.** The bit-plane index runs the group of its published picks: the 2- and 4-bit indexes with Lloyd lists, calibrated, approximate, with CUDA graphs off and on (the constraints drop `scan_group_size: 32` with `kernel: auto`, so 4 configurations run), and IVF-Flat its packaged `range_calibrated` group; at each target only `calib_coverage` changes. At the lower targets only this group runs, not the full packaged `range` group. Each arm is one yaml file, passed with `--configuration` (the file replaces the packaged configuration of its algorithm, section 4):

| Arm | Algorithm and group | Build | Search |
| --- | --- | --- | --- |
| `cal_0.955`, `cal_0.905` | `cuvs_ivf_rabitq_bitplane`, `range` | its own, at `calib_coverage` 0.955 or 0.905 | calibrated margins |
| `ivf_0.955`, `ivf_0.905` | `cuvs_ivf_flat`, `range_calibrated` | its own, at `calib_coverage` 0.955 or 0.905 | calibrated margins |
| `anchor_ours`, `anchor_ivf` | as above | its own, at 0.995: the published 0.99 configurations | calibrated margins, CUDA graphs off |
| `e1` | `cuvs_ivf_rabitq_bitplane`, `range` | that of `cal_0.955` (the same index files) | `calibrated: false`, `exact: true` at `failure_probability` 1e-5 |
| `e1b` | `cuvs_ivf_rabitq_bitplane`, `range` | that of `cal_0.955` (the same index files) | as `e1`, at `failure_probability` 1e-12 |
| `e2` | `cuvs_ivf_flat`, `range_all_lists` | its own (the packaged group, no calibration) | every list probed (`calibrated` false by default) |

The 0.99 values are measured alongside the lower targets on the same host: the anchor arms run one configuration each, alone (the 2-bit index with CUDA graphs off, the configuration of section 4's picks, and IVF-Flat's `range_calibrated` with CUDA graphs off), and their runs are the published 0.99 values: the uncapped 0.99 values of the bit-plane index in section 4 (cells 1, 3 and 4) and those of both native range searches in the pull request's tables (36 cells each, at batch 1, 16 and 128; the bit-plane's batch 1,024 and `r10k` are below).

**Every query at recall 1.0.** A cell meets this target when `recall_mean` is exactly 1.0 in every run: a query below 1.0 has a tie-tolerant recall of at most 1 - 1/`n_hard` (`tp_hard / n_hard` with `tp_hard` < `n_hard`), so the mean is 1.0 only if every evaluated query is at 1.0; `recall_p01` = 1.0 is reported alongside. The exact arms are E1 and E1b, the bit-plane index's certified rule with `exact: true` at `failure_probability` 1e-5 (E1) or 1e-12 (E1b), whose code-level rejections stay probabilistic (each true match is rejected with probability at most `failure_probability`, over the rotation), and E2, IVF-Flat's search of every list (its packaged `range_all_lists` group), which is deterministic for this tie-tolerant metric on the datasets' fp16 rows. The exact arms run with `--range-query-log`: it writes every query's counts (answer sizes, pairs returned, recall) to `<result>.queries.jsonl` next to the results, collected in the quality pass and written after it, so the timed loop is unaffected.

**Runs.** The runs use a dataset path of their own (`$RT`: links to the dataset's files, its own indexes and results). Every search is one process, run with an empty `result/search`, and its results are then copied to `rt-out/<dataset>/<arm>/<radius>_b<batch>/run<n>/`, so that arms with the same group name do not replace each other's results. The six calibrated arms run interleaved in every cell and run, then the exact arms. A missing `--configuration` path is not an error in cuvs-bench (it falls back to the packaged configuration with a warning), so a check of the files comes before the runs and stops them if one is missing:

```bash
mkdir -p rt
cat > rt/cal_0.955.yaml << 'EOF'
name: cuvs_ivf_rabitq_bitplane
constraints: {search: cuvs_bench.config.algos.constraints.cuvs_ivf_rabitq_bitplane_search}
groups:
  range:
    build: {nlist: [16384], bits_per_dim: [2, 4], kmeans_type: [lloyd], niter: [20], calibrate: [true],
            calib_coverage: [0.955], calib_alpha: [0.008]}
    search: {calibrated: [true], exact: [false], failure_probability: [1.0e-5], cuda_graph: [false, true],
             kernel: [auto], scan_group_size: [0, 32]}
EOF
cat > rt/anchor_ours.yaml << 'EOF'
name: cuvs_ivf_rabitq_bitplane
constraints: {search: cuvs_bench.config.algos.constraints.cuvs_ivf_rabitq_bitplane_search}
groups:
  range:
    build: {nlist: [16384], bits_per_dim: [2], kmeans_type: [lloyd], niter: [20], calibrate: [true],
            calib_coverage: [0.995], calib_alpha: [0.008]}
    search: {calibrated: [true], exact: [false], failure_probability: [1.0e-5], cuda_graph: [false],
             kernel: [auto], scan_group_size: [0]}
EOF
cat > rt/ivf_0.955.yaml << 'EOF'
name: cuvs_ivf_flat
constraints: {search: cuvs_bench.config.algos.constraints.cuvs_ivf_flat_search}
groups:
  range_calibrated:
    build: {nlist: [16384], ratio: [10], niter: [20], calibrate: [true], calib_coverage: [0.955], calib_alpha: [0.008]}
    search: {calibrated: [true], cuda_graph: [false, true]}
EOF
sed 's/calib_coverage: \[0\.955\]/calib_coverage: [0.905]/' rt/cal_0.955.yaml > rt/cal_0.905.yaml
sed 's/calib_coverage: \[0\.955\]/calib_coverage: [0.905]/' rt/ivf_0.955.yaml > rt/ivf_0.905.yaml
sed -e 's/calib_coverage: \[0\.955\]/calib_coverage: [0.995]/' -e 's/cuda_graph: \[false, true\]/cuda_graph: [false]/' \
  rt/ivf_0.955.yaml > rt/anchor_ivf.yaml
sed -e 's/calibrated: \[true\]/calibrated: [false]/' -e 's/exact: \[false\]/exact: [true]/' rt/cal_0.955.yaml > rt/e1.yaml
sed 's/failure_probability: \[1\.0e-5\]/failure_probability: [1.0e-12]/' rt/e1.yaml > rt/e1b.yaml
cat > rt/e2.yaml << 'EOF'
name: cuvs_ivf_flat
constraints: {search: cuvs_bench.config.algos.constraints.cuvs_ivf_flat_search}
groups:
  range_all_lists:
    build: {nlist: [16384], ratio: [10], niter: [20]}
    search: {}
EOF

DS="deep-10M-inner bigann-10M-inner text2image-10M-inner wiki_all_10M-inner"
ARMS="cal_0.955 cal_0.905 ivf_0.955 ivf_0.905 anchor_ours anchor_ivf"
RT=$D-rt
arm() {    # an arm, then the options of one build or search
  local a=$1 g="--algorithms cuvs_ivf_rabitq_bitplane --groups range"; shift
  case $a in
    ivf_*|anchor_ivf) g="--algorithms cuvs_ivf_flat --groups range_calibrated" ;;
    e2) g="--algorithms cuvs_ivf_flat --groups range_all_lists" ;;
  esac
  python -m cuvs_bench.run --dataset-path $RT --configuration rt/$a.yaml $g -k 10 --search-mode latency "$@"
}
missing=0; for f in "rt/cal_0.955.yaml" "rt/cal_0.905.yaml" "rt/ivf_0.955.yaml" "rt/ivf_0.905.yaml" "rt/anchor_ours.yaml" \
  "rt/anchor_ivf.yaml" "rt/e1.yaml" "rt/e1b.yaml" "rt/e2.yaml"; do
  test -f "$f" || { echo "missing: $f" >&2; missing=1; }; done
test "$missing" = 0 && for ds in $DS; do
  mkdir -p $RT/$ds/result
  for f in $D/$ds/*; do case "${f##*/}" in index|result) ;; *) ln -sfn "$f" $RT/$ds/ ;; esac; done
  for a in $ARMS e2; do arm $a --build --dataset $ds --range-radius r10 --batch-size 1; done    # e1, e1b: cal_0.955's
  for r in r10 r100 r1k; do
    for b in 1 16 128; do
      for n in 1 2 3; do
        for a in $ARMS; do
          rm -rf $RT/$ds/result/search
          arm $a --search --dataset $ds --range-radius $r --batch-size $b
          O=rt-out/$ds/$a/${r}_b$b/run$n; mkdir -p $O; cp -r $RT/$ds/result/search/. $O/
        done
      done
    done
  done
  for a in e1 e1b e2; do    # the exact arms, with the per-query log
    for r in r10 r100 r1k; do
      for b in 1 16 128; do
        for n in 1 2 3; do
          rm -rf $RT/$ds/result/search
          arm $a --search --dataset $ds --range-radius $r --batch-size $b --range-query-log
          O=rt-out/$ds/$a/${r}_b$b/run$n; mkdir -p $O; cp -r $RT/$ds/result/search/. $O/
        done
      done
    done
  done
done
```

The published runs ran one dataset per GPU, in this order; E1 and E1b ran on a second host of the same type with the same binaries, searching copies of the same index files, and E1b at batch 128 ran there in a later session. As a bridge between the hosts, the bit-plane anchor arm (`anchor_ours`) also ran there, 3 runs of 6 cells: deep-10M and wiki_all 10M at `r10` batch 1, `r100` batch 16 and `r1k` batch 128.

**Batch 1,024 and about 10,000 matches.** The pull request's tables also give the bit-plane's 0.99 values at batch 1,024 (`r10`, `r100`, `r1k`) and at `r10k` (batch 1, 16, 128 and 1,024), and the tables below give its batch-1,024 values at the lower targets and at recall 1.0. These cells run the arms' files above as they are: the radius and the batch are run options, and every calibration already holds an `r10k` margin (it reads the `r10k` tuning ground truth, section 3). The bit-plane's 0.99 values there are those of its anchor configuration in the latency-bound sweep (section 5), which runs it with its CUDA-graph twin in one process, on the anchor's index, at every radius and at batch 1, 2, 4, 8, 16, 32, 64, 128 and 1,024, and at Text2Image-10M `r1k` also at 256 and 512 (`sla_ours`: the build of `anchor_ours`, CUDA graphs off and on; the twin is the slower in every published cell):

```bash
sed -e 's/bits_per_dim: \[2, 4\]/bits_per_dim: [2]/' -e 's/calib_coverage: \[0\.955\]/calib_coverage: [0.995]/' \
  rt/cal_0.955.yaml > rt/sla_ours.yaml    # the anchor's build: no new index
test -f rt/sla_ours.yaml && for ds in $DS; do
  for n in 1 2 3; do
    for r in r10 r100 r1k r10k; do    # the latency-bound sweep, with the 0.99 values at batch 1,024 and r10k
      for b in 1 2 4 8 16 32 64 128 1024; do
        rm -rf $RT/$ds/result/search
        arm sla_ours --search --dataset $ds --range-radius $r --batch-size $b
        O=rt-out/$ds/sla_ours/${r}_b$b/run$n; mkdir -p $O; cp -r $RT/$ds/result/search/. $O/
      done
    done
    if [ $ds = text2image-10M-inner ]; then    # the latency-bound sweep at r1k, batch 256 and 512
      for b in 256 512; do
        rm -rf $RT/$ds/result/search
        arm sla_ours --search --dataset $ds --range-radius r1k --batch-size $b
        O=rt-out/$ds/sla_ours/r1k_b$b/run$n; mkdir -p $O; cp -r $RT/$ds/result/search/. $O/
      done
    fi
    for a in cal_0.955 cal_0.905 e1b; do    # the lower targets and recall 1.0
      log=; case $a in e1b) log=--range-query-log ;; esac
      for r in r10 r100 r1k; do
        rm -rf $RT/$ds/result/search
        arm $a --search --dataset $ds --range-radius $r --batch-size 1024 $log
        O=rt-out/$ds/$a/${r}_b1024/run$n; mkdir -p $O; cp -r $RT/$ds/result/search/. $O/
      done
    done
  done
done
```

Near the GPU memory limit, a `cuda_graph` configuration that runs after graphs-off configurations on the same index can run out of memory: cuvs-bench's per-index RMM pool keeps their workspace, and a captured graph takes its memory from CUDA's graph memory pool. Run graph configurations first, or in their own process.

The published runs of these cells ran the same binaries. The latency-bound sweep (`sla_ours`), and with it the bit-plane's 0.99 values at batch 1,024 and `r10k`, ran on the first two hosts. The lower targets and recall 1.0 at batch 1,024 ran on a third host of the same type, which rebuilt the 0.905 builds and searched copies of the first host's 0.955 indexes (`cal_0.955` and E1b). Bridges between the hosts ran first, 3 runs a cell: the anchor on the first host's index at `r10`, `r100` and `r1k`, batch 128 (12 cells: offset 1.016, every cell within 1.8% of it), and the rebuilt 0.905 builds at `r100` batch 128 (one cell a set: ratios 0.993 to 1.021). The `sla_ours` runs at Text2Image-10M `r1k`, batch 256 and 512 (section 10), ran later on a fourth host of the same type, one GPU, after a bridge at batch 128 on the same index (3 runs: ratio 1.004 to the published value). An offset is the geometric mean of a bridge's ratios to the first host's published values; it is stated, not applied to any value.

**Warm-up.** Every command of this section, as those of sections 4 and 5, runs with the harness's default warm-up, 1.0 s (`cuvs_bench.run` passes `--benchmark_min_warmup_time=1.0` to the benchmark executable), as the published runs did.

The stock pipelines have no calibration: at a lower target their grid is that of section 5, and their picks come from section 5's 3 runs with the lower threshold, so no stock run is repeated.

**Picks.** A method's value at target R is the highest median throughput over 3 runs among its candidate configurations that meet the target in all 3 runs: `recall_p01` of at least R below 0.99, and `meets_target` at 0.99, as in the other sections. For the two native range searches the candidates at R = 0.95 and 0.90 are the configurations of the target's own build (`calib_coverage` R + 0.005) and of the anchor, which meets a lower target too, so the target's own build is not assumed to win. The other target's build is not a candidate at either target (the 0.905 build at 0.95, the 0.955 build at 0.90), even where its test queries meet R: each target compares its own build with the anchor. For "stock" the candidates are the five `range_topk` groups of section 5. At batch 1,024 the target's pick and the anchor are compared within 3%: a difference within 3% is a tie, and a tie goes to the anchor, so that row shows the cell's 0.99 value. At recall 1.0 the pick is per arm, with `recall_mean` 1.0 in every run: each column (E1b, E1, E2) is its own arm's fastest configuration that meets it, and the column of this PR's IVF-RaBitQ bit-plane is E1b, the exact arm at the smallest `failure_probability`:

```python
import os
import pandas as pd

D = os.environ["D"]
DS = ["deep-10M-inner", "bigann-10M-inner", "text2image-10M-inner", "wiki_all_10M-inner"]
STOCK = ["cuvs_ivf_flat", "cuvs_ivf_pq", "cuvs_cagra", "cuvs_brute_force", "cuvs_ivf_rabitq"]
RUNS_099 = [D, D + "-run2", D + "-run3"]    # section 5
PARAMS = ["nprobe", "topk", "refine", "itopk", "calibrated", "probe_margin", "exact", "failure_probability",
          "cuda_graph", "scan_group_size", "search_label"]


def meets(run, target):
    """The target in one run: every query at recall 1.0; meets_target at 0.99 (the other sections); recall_p01 below."""
    if target == 1.0:
        return run["recall_mean"] == 1.0
    if target == 0.99:
        return run["meets_target"] == 1
    return run["recall_p01"] >= target - 1e-12


def fastest(sources, target):
    """The fastest configuration meeting the target in all 3 runs, as (q/s, text); sources: (algorithm, 3 CSV files)."""
    need = {1.0: "recall_mean", 0.99: "meets_target"}.get(target, "recall_p01")
    best, ran = None, False
    for algo, files in sources:
        if not all(os.path.exists(f) for f in files):
            continue
        ran = True
        runs = [pd.read_csv(f) for f in files]
        if not all(need in run for run in runs):
            continue    # every configuration failed (the export then has the benchmark's own columns)
        assert all(run["index_name"].tolist() == runs[0]["index_name"].tolist() for run in runs), files[0]
        ok = pd.concat([meets(run, target) for run in runs], axis=1).all(axis=1)
        qps = pd.concat([run["throughput"] for run in runs], axis=1)[ok].median(axis=1)
        if not qps.empty and (best is None or qps.max() > best[0]):
            i = qps.idxmax()
            best = (qps[i], algo, runs[0].loc[i])
    if best is None:
        return 0.0, "none meets the target" if ran else "not run"
    q, algo, row = best
    params = " ".join(f"{c}={row[c]}" for c in PARAMS if c in row and pd.notna(row[c]))
    return q, f"{algo} {row['index_name']} {params}: {q:.0f} q/s, recall_p01 {row['recall_p01']}"


def pick(sources, target, anchor=None):
    """With anchor (batch 1,024 at 0.95 / 0.90): the faster of sources and anchor; within 3% is a tie, the anchor's."""
    if anchor is None:
        return fastest(sources, target)[1]
    (qa, ta), (qo, to) = fastest(anchor, target), fastest(sources, target)
    return to if qo > 1.03 * qa else ta


def rt(arms, algo, group, ds, radius, bs):
    name = f"{algo},{group},{radius},bs{bs},raw.csv"
    return [(algo, [f"rt-out/{ds}/{a}/{radius}_b{bs}/run{n}/{name}" for n in (1, 2, 3)]) for a in arms]


def stock(ds, radius, bs):
    return [(a, [f"{p}/{ds}/result/search/{a},range_topk,{radius},bs{bs},raw.csv" for p in RUNS_099]) for a in STOCK]


BP, FLAT = "cuvs_ivf_rabitq_bitplane", "cuvs_ivf_flat"
CELLS = [(r, b) for r in ["r10", "r100", "r1k"] for b in [1, 16, 128, 1024]] + [("r10k", b) for b in [1, 16, 128, 1024]]
for target in [0.99, 0.95, 0.90, 1.0]:
    for ds in DS:
        for radius, bs in CELLS:
            if radius == "r10k" and target != 0.99:
                continue    # r10k: 0.99 only
            cell = (ds, radius, bs)
            own = {0.95: "0.955", 0.90: "0.905"}.get(target)    # the target's own build, and the anchor
            large = bs == 1024 or radius == "r10k"
            anchor = "sla_ours" if large else "anchor_ours"    # the bit-plane anchor arm
            # at 1.0 the calibrated anchors do not reach (by design); the table uses E1b and E2
            if own and bs == 1024:
                arms = {"this PR: IVF-RaBitQ bit-plane": pick(rt([f"cal_{own}"], BP, "range", *cell), target,
                                                              rt([anchor], BP, "range", *cell))}
            else:
                arms = {"this PR: IVF-RaBitQ bit-plane": pick(
                    rt([anchor] + ([f"cal_{own}"] if own else []), BP, "range", *cell), target)}
            if not large:    # IVF-Flat: batch 1, 16 and 128
                arms["this PR: IVF-Flat"] = pick(
                    rt(["anchor_ivf"] + ([f"ivf_{own}"] if own else []), FLAT, "range_calibrated", *cell), target)
            arms["stock"] = pick(stock(*cell), target)
            if target == 1.0:
                arms["E1b, exact at 1e-12"] = pick(rt(["e1b"], BP, "range", *cell), target)
                if not large:
                    arms["E1, exact at 1e-5"] = pick(rt(["e1"], BP, "range", *cell), target)
                    arms["E2, IVF-Flat every list"] = pick(rt(["e2"], FLAT, "range_all_lists", *cell), target)
            print(target, ds, radius, bs, " | ".join(f"{arm}: {value}" for arm, value in arms.items()))
```

**Published values.** Queries/s, the median of 3 runs; each cell: this PR: IVF-RaBitQ bit-plane / this PR: IVF-Flat / the best existing method (named: the stock pipeline re-picked at the target from the runs of section 5, or #3189 fp16 from the pull request's tables, measured outside cuvs-bench as the introduction says, whichever is faster); at recall 1.0, the exact arms (E1b, E1, E2); at batch 1,024, this PR's IVF-RaBitQ bit-plane and the best existing method. A method that misses a target is labelled "not reached in the tested grid (...)" when none of its tested configurations meets it, or "does not reach (by design)" when the method cannot. At recall 1.0 the labels are:

- **Guaranteed** (deterministic by construction): this PR's IVF-Flat range search with every list probed (E2), which scans all lists and computes in fp32; its worst-case error, at most 4.6e-5, is inside the tie tolerance of 1e-4 for these datasets (dimension at most 768).
- **Measured:** E1b (the column of this PR's IVF-RaBitQ bit-plane) and E1 (`exact: true` at `failure_probability` 1e-12 and 1e-5; the code levels' rejections stay probabilistic); #3189 (fp16: a half-precision query, tensor-core fp32 accumulation, no rescore near the radius); stock brute force where it reaches 1.0.
- **Not reached in the tested grid:** brute force (top-k + filter with k up to 262,144; for half data the stock top-k path takes the query cast to fp16), IVF-Flat top-k (`nprobe` up to 1,024 of 16,384 lists, k up to 262,144, a half-precision query and half-precision accumulation), IVF-PQ and IVF-RaBitQ (`nprobe` up to 512, k up to 262,144) and CAGRA (k, and `itopk`, up to 1,024).
- **Does not reach (by design):** the calibrated arms of this PR's IVF-RaBitQ bit-plane and of this PR's IVF-Flat range search, whose coverage targets 99% of the queries.

At R = 0.95 (each cell: this PR: IVF-RaBitQ bit-plane / this PR: IVF-Flat / best existing; at batch 1,024: this PR: IVF-RaBitQ bit-plane / best existing):

| Dataset | Batch | `r10` | `r100` | `r1k` |
| --- | --- | --- | --- | --- |
| deep-10M | 1 | 9,662 / 5,243 / 2,067 (IVF-PQ) | 8,123 / 4,018 / 759 (IVF-PQ) | 6,173 / 2,752 / 649 (IVF-RaBitQ) |
| deep-10M | 16 | 40,442 / 13,109 / 5,987 (IVF-PQ) | 28,397 / 9,955 / 3,725 (#3189 fp16) | 18,399 / 7,407 / 3,686 (#3189 fp16) |
| deep-10M | 128 | 105,470 / 45,243 / 26,429 (#3189 fp16) | 69,596 / 37,911 / 25,592 (#3189 fp16) | 39,320 / 26,674 / 23,810 (#3189 fp16) |
| deep-10M | 1,024 | 183,219 / 31,097 (#3189 fp16) | 93,543 / 29,695 (#3189 fp16) | 35,430 / 25,604 (#3189 fp16) |
| BigANN-10M | 1 | 9,362 / 3,977 / 877 (IVF-PQ) | 7,738 / 2,703 / 850 (IVF-PQ) | 5,820 / 1,905 / 237 (#3189 fp16) |
| BigANN-10M | 16 | 35,499 / 8,315 / 3,755 (#3189 fp16) | 24,147 / 6,322 / 3,709 (#3189 fp16) | 15,696 / 5,094 / 3,668 (#3189 fp16) |
| BigANN-10M | 128 | 87,232 / 32,003 / 26,163 (#3189 fp16) | 57,571 / 26,542 / 25,174 (#3189 fp16) | 33,426 / 19,738 / 23,183 (#3189 fp16) |
| BigANN-10M | 1,024 | 104,647 / 30,930 (#3189 fp16) | 50,318 / 28,807 (#3189 fp16) | 22,662 / 25,067 (#3189 fp16) |
| Text2Image-10M | 1 | 5,082 / 1,109 / 2,475 (CAGRA) | 4,301 / 1,052 / 121 (brute force) | 3,447 / 826 / 120 (#3189 fp16) |
| Text2Image-10M | 16 | 14,832 / 3,231 / 20,905 (CAGRA) | 12,561 / 3,156 / 1,981 (#3189 fp16) | 9,595 / 2,927 / 1,971 (#3189 fp16) |
| Text2Image-10M | 128 | 49,961 / 9,798 / 27,723 (CAGRA) | 38,684 / 9,404 / 13,807 (#3189 fp16) | 21,471 / 7,799 / 13,624 (#3189 fp16) |
| Text2Image-10M | 1,024 | 86,827 / 30,389 (CAGRA) | 49,885 / 15,725 (#3189 fp16) | 22,239 / 15,477 (#3189 fp16) |
| wiki_all 10M | 1 | 3,044 / 567 / 264 (IVF-Flat) | 1,966 / 287 / 44 (brute force) | 1,306 / 184 / 44 (brute force) |
| wiki_all 10M | 16 | 8,162 / 1,150 / 723 (#3189 fp16) | 5,588 / 856 / 722 (#3189 fp16) | 4,173 / 769 / 721 (#3189 fp16) |
| wiki_all 10M | 128 | 27,001 / 4,329 / 5,172 (#3189 fp16) | 20,720 / 2,683 / 5,162 (#3189 fp16) | 13,439 / 1,908 / 5,149 (#3189 fp16) |
| wiki_all 10M | 1,024 | 64,883 / 7,076 (#3189 fp16) | 31,146 / 7,052 (#3189 fp16) | 13,737 / 6,976 (#3189 fp16) |

At R = 0.90 (each cell: this PR: IVF-RaBitQ bit-plane / this PR: IVF-Flat / best existing; at batch 1,024: this PR: IVF-RaBitQ bit-plane / best existing):

| Dataset | Batch | `r10` | `r100` | `r1k` |
| --- | --- | --- | --- | --- |
| deep-10M | 1 | 9,868 / 5,577 / 2,067 (IVF-PQ) | 8,202 / 4,455 / 943 (IVF-Flat) | 6,459 / 3,067 / 902 (IVF-Flat) |
| deep-10M | 16 | 40,724 / 14,082 / 9,391 (IVF-RaBitQ) | 28,839 / 10,949 / 3,725 (#3189 fp16) | 19,456 / 7,964 / 3,686 (#3189 fp16) |
| deep-10M | 128 | 105,621 / 46,612 / 26,429 (#3189 fp16) | 70,065 / 40,670 / 25,592 (#3189 fp16) | 40,651 / 29,354 / 23,810 (#3189 fp16) |
| deep-10M | 1,024 | 183,219 / 31,097 (#3189 fp16) | 96,576 / 29,695 (#3189 fp16) | 36,512 / 25,604 (#3189 fp16) |
| BigANN-10M | 1 | 9,578 / 4,148 / 877 (IVF-PQ) | 7,992 / 3,039 / 850 (IVF-PQ) | 6,151 / 2,405 / 237 (#3189 fp16) |
| BigANN-10M | 16 | 36,894 / 9,098 / 3,755 (#3189 fp16) | 25,672 / 6,884 / 3,709 (#3189 fp16) | 16,832 / 5,792 / 3,668 (#3189 fp16) |
| BigANN-10M | 128 | 89,480 / 32,720 / 26,163 (#3189 fp16) | 59,430 / 28,629 / 25,174 (#3189 fp16) | 34,659 / 23,795 / 23,183 (#3189 fp16) |
| BigANN-10M | 1,024 | 109,382 / 30,930 (#3189 fp16) | 51,246 / 28,807 (#3189 fp16) | 23,365 / 25,067 (#3189 fp16) |
| Text2Image-10M | 1 | 6,153 / 1,589 / 2,475 (CAGRA) | 5,518 / 1,344 / 501 (IVF-Flat) | 4,157 / 1,260 / 120 (#3189 fp16) |
| Text2Image-10M | 16 | 18,217 / 3,881 / 20,905 (CAGRA) | 15,785 / 3,537 / 1,981 (#3189 fp16) | 11,193 / 3,409 / 1,971 (#3189 fp16) |
| Text2Image-10M | 128 | 57,228 / 13,370 / 27,723 (CAGRA) | 44,285 / 11,707 / 13,807 (#3189 fp16) | 23,683 / 11,136 / 13,624 (#3189 fp16) |
| Text2Image-10M | 1,024 | 111,964 / 30,389 (CAGRA) | 62,376 / 15,725 (#3189 fp16) | 24,958 / 15,477 (#3189 fp16) |
| wiki_all 10M | 1 | 3,284 / 620 / 752 (IVF-RaBitQ) | 2,295 / 421 / 260 (IVF-Flat) | 1,762 / 238 / 44 (brute force) |
| wiki_all 10M | 16 | 8,871 / 1,207 / 1,456 (IVF-RaBitQ) | 6,294 / 986 / 722 (#3189 fp16) | 4,939 / 815 / 721 (#3189 fp16) |
| wiki_all 10M | 128 | 28,195 / 4,570 / 5,172 (#3189 fp16) | 22,082 / 3,549 / 5,162 (#3189 fp16) | 15,413 / 2,387 / 5,149 (#3189 fp16) |
| wiki_all 10M | 1,024 | 70,003 / 7,076 (#3189 fp16) | 35,296 / 7,052 (#3189 fp16) | 16,273 / 6,976 (#3189 fp16) |

At recall 1.0 for every query (each cell: this PR: IVF-RaBitQ bit-plane, E1b at `failure_probability` 1e-12 / this PR: IVF-Flat, every list (E2) / best existing; then E1 at 1e-5; at batch 1,024: this PR: IVF-RaBitQ bit-plane, E1b / best existing):

| Dataset | Batch | `r10` | `r100` | `r1k` |
| --- | --- | --- | --- | --- |
| deep-10M | 1 | 1,614 / 366 / existing: not reached [a]; E1 1,619 | 1,426 / 365 / existing: not reached [a]; E1 1,434 | 1,287 / 364 / existing: not reached [a]; E1 1,305 |
| deep-10M | 16 | 10,562 / 3,846 / existing: not reached [a]; E1 10,789 | 9,693 / 3,845 / existing: not reached [a]; E1 10,088 | 8,245 / 3,823 / existing: not reached [a]; E1 8,967 |
| deep-10M | 128 | 17,612 / 4,546 / existing: not reached [a]; E1 17,864 | 14,645 / 4,539 / existing: not reached [a]; E1 15,366 | 11,287 / 4,523 / existing: not reached [a]; E1 12,636 |
| deep-10M | 1,024 | 18,001 / existing: not reached [a] | 13,861 / existing: not reached [a] | 9,033 / existing: not reached [a] |
| BigANN-10M | 1 | 1,370 / 281 / existing: not reached [a]; E1 1,374 | 1,307 / 280 / existing: not reached [a]; E1 1,316 | 1,231 / 279 / existing: not reached [a]; E1 1,251 |
| BigANN-10M | 16 | 9,932 / 3,179 / existing: not reached [a]; E1 10,133 | 9,053 / 3,187 / existing: not reached [a]; E1 9,482 | 7,458 / 3,160 / existing: not reached [a]; E1 8,261 |
| BigANN-10M | 128 | 15,135 / 3,758 / existing: not reached [a]; E1 15,268 | 13,137 / 3,751 / existing: not reached [a]; E1 13,818 | 10,052 / 3,729 / existing: not reached [a]; E1 11,484 |
| BigANN-10M | 1,024 | 14,263 / existing: not reached [a] | 11,384 / existing: not reached [a] | 7,319 / existing: not reached [a] |
| Text2Image-10M | 1 | 834 / 182 / 122 (#3189 fp16); E1 837 | 798 / 182 / 120 (#3189 fp16); E1 811 | 749 / 181 / 120 (#3189 fp16); E1 not reached [b] |
| Text2Image-10M | 16 | 7,281 / 1,732 / 2,000 (#3189 fp16); E1 7,694 | 6,529 / 1,735 / 1,981 (#3189 fp16); E1 7,354 | 4,646 / 1,737 / 1,971 (#3189 fp16); E1 not reached [b] |
| Text2Image-10M | 128 | 11,657 / 2,089 / 13,907 (#3189 fp16); E1 12,107 | 9,654 / 2,088 / 13,807 (#3189 fp16); E1 11,370 | 5,776 / 2,086 / 13,624 (#3189 fp16); E1 not reached [b] |
| Text2Image-10M | 1,024 | 11,623 / 15,791 (#3189 fp16) | 9,524 / 15,725 (#3189 fp16) | 3,850 / 15,477 (#3189 fp16) |
| wiki_all 10M | 1 | 333 / 49 / 44 (brute force); E1 333 | 329 / 49 / 44 (brute force); E1 329 | 322 / 49 / 42 (#3189 fp16); E1 324 |
| wiki_all 10M | 16 | 3,090 / 482 / 723 (#3189 fp16); E1 3,126 | 3,064 / 484 / 722 (#3189 fp16); E1 3,087 | 2,771 / 484 / 721 (#3189 fp16); E1 2,866 |
| wiki_all 10M | 128 | 6,813 / 558 / 5,172 (#3189 fp16); E1 6,625 | 6,341 / 557 / 5,162 (#3189 fp16); E1 6,395 | 5,225 / 559 / 5,149 (#3189 fp16); E1 5,634 |
| wiki_all 10M | 1,024 | 7,055 / 7,076 (#3189 fp16) | 6,413 / 7,052 (#3189 fp16) | 4,948 [c] / 6,976 (#3189 fp16) |

- [a] no existing method reaches the target here: the stock pipelines are not reached in the tested grid (the grids listed above), and #3189 fp16 is below recall 1.0 for some queries in the published runs.
- [b] not reached in the tested grid (`exact: true` at `failure_probability` 1e-5: each configuration is one pair short in 1 or 2 queries; E1b reaches it).
- [c] one of the four configurations (4-bit, CUDA graphs) ran out of GPU memory at batch 1,024, after the other configurations in the same process; the pick is the fastest of the other three.
- The calibrated arms of this PR's IVF-RaBitQ bit-plane and of this PR's IVF-Flat range search: does not reach (by design) at recall 1.0; the rows above use the exact arms (E1b, E2).

**Run time.** One dataset per GPU. The builds of the arms' indexes took 2.8 minutes (deep-10M), 3.1 (BigANN-10M), 3.4 (Text2Image-10M) and 7.3 (wiki_all 10M): each calibrated bit-plane arm (two indexes, 2- and 4-bit) 49-59 s (wiki_all 125 s), the anchor 25-30 s (63 s), each IVF-Flat arm 11-15 s (31-33 s); E1 and E1b search `cal_0.955`'s indexes. One run of an arm over its 9 cells (minutes; the three runs agree within 0.2 minutes), on the first host:

| arm | deep-10M | BigANN-10M | Text2Image-10M | wiki_all 10M |
| --- | --- | --- | --- | --- |
| `cal_0.955` / `cal_0.905` | 3.3 / 3.3 | 4.0 / 4.0 | 2.8 / 2.8 | 4.1 / 3.9 |
| `ivf_0.955` / `ivf_0.905` | 2.1 / 2.1 | 2.6 / 2.6 | 2.3 / 2.1 | 4.5 / 4.0 |
| `anchor_ours` / `anchor_ivf` | 1.2 / 1.4 | 1.4 / 1.7 | 1.1 / 1.8 | 1.6 / 3.4 |
| `e2` | 2.1 | 2.5 | 2.8 | 7.5 |

and on the second host:

| arm | deep-10M | BigANN-10M | Text2Image-10M | wiki_all 10M |
| --- | --- | --- | --- | --- |
| `e1` | 4.0 | 4.8 | 3.8 | 6.8 |
| `e1b`, batch 1 and 16 (6 cells) | 2.9 | 3.4 | 3.0 | 5.6 |
| `e1b`, batch 128 (3 cells; a later session) | 1.1 | 1.3 | 0.9 | 1.2 |

With 3 runs, builds included, that is about 0.8 h (deep-10M), 1.0 h (BigANN-10M), 0.8 h (Text2Image-10M) and 1.6 h (wiki_all 10M) per GPU on the first host, and 0.4, 0.5, 0.4 and 0.7 h on the second, which builds nothing (it searches copies of the first host's index files; E1b at batch 128 included).

On the third host one run of an arm over its 3 batch-1,024 cells took 0.8 to 1.2 minutes (`cal_0.955`, `cal_0.905`) and 1.1 to 1.4 minutes (E1b), index load included; the 0.905 builds took 48 to 123 s.
