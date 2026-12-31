#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Every host control-flow simulation, on the CPU (Python 3, standard library only; no GPU).
#   usage: sh sim/run_all.sh [python] [output directory]
set -eu
py=${1:-python3}
here=$(cd "$(dirname "$0")" && pwd)
out=${2:-${TMPDIR:-/tmp}/range_search_sim}
mkdir -p "$out"
"$py" -I "$here/warp_aggregate_check.py" | tee "$out/warp_aggregate_check.out"
"$py" -I "$here/row_order_check.py" | tee "$out/row_order_check.out"
"$py" -I "$here/owning_staged_check.py" 100000 | tee "$out/owning_staged_check.out"
"$py" -I "$here/deferred_window_check.py" 50000 | tee "$out/deferred_window_check.out"
"$py" -I "$here/level_gather_check.py" 200000 | tee "$out/level_gather_check.out"
"$py" -I "$here/scan_bucket_check.py" 100000 | tee "$out/scan_bucket_check.out"
"$py" -I "$here/epilogue_dispatch_check.py" | tee "$out/epilogue_dispatch_check.out"
"$py" -I "$here/radix_finalize_check.py" 20261219 2000 | tee "$out/radix_finalize_check.out"
"$py" -I "$here/exact_regroup_check.py" 20261219 600 | tee "$out/exact_regroup_check.out"
"$py" -I "$here/best_staging_check.py" | tee "$out/best_staging_check.out"
