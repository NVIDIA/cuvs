#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Every floating-point cross-check, on the CPU (Python 3 with numpy; no GPU).
#   usage: sh fp/run_all.sh [python] [output directory]
set -eu
py=${1:-python3}
here=$(cd "$(dirname "$0")" && pwd)
out=${2:-${TMPDIR:-/tmp}/range_search_fp}
mkdir -p "$out"
"$py" -I "$here/test_fp32.py"
"$py" -I "$here/margin_check.py" | tee "$out/margin_check.out"
"$py" -I "$here/radix_select_check.py" 20000 20261218 | tee "$out/radix_select_check.out"
"$py" -I "$here/failure_prob_check.py" | tee "$out/failure_prob_check.out"
"$py" -I "$here/exact_level_check.py" 30 20261218 | tee "$out/exact_level_check.seed20261218.out"
"$py" -I "$here/exact_level_check.py" 30 4242 | tee "$out/exact_level_check.seed4242.out"
"$py" -I "$here/bitplane_certified_check.py" | tee "$out/bitplane_certified_check.out"
"$py" -I "$here/center_scale_check.py" | tee "$out/center_scale_check.out"
"$py" -I "$here/probe_gap_fma_check.py" | tee "$out/probe_gap_fma_check.out"
"$py" -I "$here/eta_decide_check.py" 20000 20261230 | tee "$out/eta_decide_check.out"
# the eta = 0 thresholds over all 2^32 radii, the eta check over all 2^32 patterns, and
# exact checks of the eta > 0 thresholds: about 3 minutes with 8 processes
"$py" -I "$here/eta_threshold_check.py" --workers 8 | tee "$out/eta_threshold_check.out"
# all 2^32 binary32 patterns: about 4 minutes and 2 GB
"$py" -I "$here/float_order_exhaustive.py" | tee "$out/float_order_exhaustive.out"
