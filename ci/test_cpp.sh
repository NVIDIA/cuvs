#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

# Usage: ci/test_cpp.sh [SHARD NUM_SHARDS]
# With SHARD and NUM_SHARDS (1 <= SHARD <= NUM_SHARDS), only every NUM_SHARDS-th libcuvs test is
# run, starting from test number SHARD, so the tests can be split across several CI jobs.
SHARD=${1:-1}
NUM_SHARDS=${2:-1}

. /opt/conda/etc/profile.d/conda.sh

rapids-logger "Configuring conda strict channel priority"
conda config --set channel_priority strict

CPP_CHANNEL=$(rapids-download-from-github "$(rapids-artifact-name conda_cpp libcuvs cuvs --cuda "$RAPIDS_CUDA_VERSION")")

rapids-logger "Generate C++ testing dependencies"
rapids-dependency-file-generator \
  --output conda \
  --file-key test_cpp \
  --matrix "cuda=${RAPIDS_CUDA_VERSION%.*};arch=$(arch)" \
  --prepend-channel "${CPP_CHANNEL}" \
  | tee env.yaml

rapids-mamba-retry env create --yes -f env.yaml -n test

# Temporarily allow unbound variables for conda activation.
set +u
conda activate test
set -u

RAPIDS_TESTS_DIR=${RAPIDS_TESTS_DIR:-"${PWD}/test-results"}/
mkdir -p "${RAPIDS_TESTS_DIR}"

# CI provides CUDA_CACHE_PATH through the reusable workflow's cache-environment input.
# So that we can re-use the CUDA driver's on-disk JIT cache between runs.
CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-.cache/cuda-jit}"
if [[ "${CUDA_CACHE_PATH}" != /* ]]; then
  CUDA_CACHE_PATH="$(realpath -m "${CUDA_CACHE_PATH}")"
fi
export CUDA_CACHE_PATH
mkdir -p "${CUDA_CACHE_PATH}"
echo "CUDA JIT cache ${CUDA_CACHE_PATH}: $(find "${CUDA_CACHE_PATH}" -type f | wc -l) files before the tests"

rapids-print-env

rapids-logger "Check GPU usage"
nvidia-smi

# RAPIDS_DATASET_ROOT_DIR is used by test scripts
RAPIDS_DATASET_ROOT_DIR=${RAPIDS_TESTS_DIR}/dataset
export RAPIDS_DATASET_ROOT_DIR
./ci/get_test_data.sh --NEIGHBORS_ANN_VAMANA_TEST

EXITCODE=0
trap "EXITCODE=1" ERR
set +e

# [DO NOT MERGE] Aggressive flaky reproducer for dynamic_batching/cagra_F32.multi_cta/23 and AnnHNSWTest/AnnHNSW_H.AnnHNSW/33
GT="$CONDA_PREFIX"/bin/gtests/libcuvs
export KVIKIO_COMPAT_MODE=ON

rapids-logger "Repro Flake 3a: dynamic_batching/cagra_F32.multi_cta/23 x 200"
"${GT}/NEIGHBORS_DYNAMIC_BATCHING_TEST" \
  --gtest_filter='dynamic_batching/cagra_F32.multi_cta/23' \
  --gtest_repeat=200 > "${RAPIDS_TESTS_DIR}/db_23.log" 2>&1 || true
python3 - "${RAPIDS_TESTS_DIR}/db_23.log" << 'PY'
import re, sys
txt = open(sys.argv[1]).read()
rows = [(float(a), float(b), float(c)) for a, b, c in re.findall(r"recall upstream=([\d.]+), batched=([\d.]+), ratio=([\d.]+)", txt)]
fails = [r for r in rows if r[2] < 0.95]
rs = sorted(r[2] for r in rows)
print(f"DB23_SOLO N={len(rows)} fails(<0.95)={len(fails)} ups=[{min(r[0] for r in rows):.4f}..{max(r[0] for r in rows):.4f}] dyn=[{min(r[1] for r in rows):.4f}..{max(r[1] for r in rows):.4f}] ratio=[{rs[0]:.4f}..{rs[-1]:.4f}] mean={sum(rs)/len(rs):.4f} p01={rs[max(0,len(rs)//100)]:.4f}")
for f in fails[:20]:
    print("  FAIL:", f)
PY

rapids-logger "Repro Flake 3b: dynamic_batching/cagra_F32.multi_cta/* x 10 (single-graph reuse like CI)"
"${GT}/NEIGHBORS_DYNAMIC_BATCHING_TEST" \
  --gtest_filter='dynamic_batching/cagra_F32.multi_cta/*' \
  --gtest_repeat=10 > "${RAPIDS_TESTS_DIR}/db_all.log" 2>&1 || true
grep -E "FAILED|Expected:|batched recall" "${RAPIDS_TESTS_DIR}/db_all.log" | head -n 40 || true
python3 - "${RAPIDS_TESTS_DIR}/db_all.log" << 'PY'
import re, sys
txt = open(sys.argv[1]).read()
by_case = {}
for name, nq, k, u, d, rt, req in re.findall(r"dynamic batching (\S+) \(n_queries=(\d+), k=(\d+), conservative_dispatch=\d+\): recall upstream=([\d.]+), batched=([\d.]+), ratio=([\d.]+) \(required >= ([\d.]+)\)", txt):
    by_case.setdefault((name, int(nq), int(k), float(req)), []).append((float(u), float(d), float(rt)))
for (name, nq, k, req), vals in sorted(by_case.items(), key=lambda kv: min(x[2] for x in kv[1]))[:12]:
    rs = sorted(x[2] for x in vals)
    nf = sum(x[2] < req for x in vals)
    print(f"DB_ALL {name:16s} nq={nq:4d} k={k:3d} req={req:.3f} n={len(vals)} fails={nf} min_ratio={rs[0]:.4f} mean={sum(rs)/len(rs):.4f}")
PY

for nt in default 1; do
  rapids-logger "Repro Flake 4 (OMP=${nt}): AnnHNSWTest/AnnHNSW_H.AnnHNSW/33 x 400"
  if [[ "${nt}" == "default" ]]; then
    "${GT}/NEIGHBORS_HNSW_TEST" \
      --gtest_filter='AnnHNSWTest/AnnHNSW_H.AnnHNSW/33' \
      --gtest_repeat=400 > "${RAPIDS_TESTS_DIR}/hnsw_${nt}.log" 2>&1 || true
  else
    OMP_NUM_THREADS="${nt}" "${GT}/NEIGHBORS_HNSW_TEST" \
      --gtest_filter='AnnHNSWTest/AnnHNSW_H.AnnHNSW/33' \
      --gtest_repeat=400 > "${RAPIDS_TESTS_DIR}/hnsw_${nt}.log" 2>&1 || true
  fi
  python3 - "${RAPIDS_TESTS_DIR}/hnsw_${nt}.log" "${nt}" << 'PY'
import re, sys
txt = open(sys.argv[1]).read()
nt = sys.argv[2]
recs = [float(x) for x in re.findall(r"Recall = ([\d.]+)", txt)]
warns = len(re.findall(r"reducing it to", txt))
rs = sorted(recs)
fails = [r for r in rs if r < 0.98]
print(f"HNSW33 OMP={nt:7s} N={len(recs)} fails(<0.98)={len(fails)} small_warn={warns} min={rs[0]:.5f} p01={rs[max(0,len(rs)//100)]:.5f} p05={rs[len(rs)//20]:.5f} mean={sum(rs)/len(rs):.5f} max={rs[-1]:.5f}")
if fails:
    print("  FAILS:", [round(x, 5) for x in fails[:20]])
PY
done

# Every kernel that was not in the restored cache and had to be linked adds files.
echo "CUDA JIT cache ${CUDA_CACHE_PATH}: $(find "${CUDA_CACHE_PATH}" -type f | wc -l) files ($(du -sh "${CUDA_CACHE_PATH}" | cut -f1)) after the tests"

rapids-logger "Test script exiting with value: $EXITCODE"
exit ${EXITCODE}
