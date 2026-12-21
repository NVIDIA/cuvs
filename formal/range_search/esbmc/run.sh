#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The host-arithmetic checks: an exhaustive C enumeration and the ESBMC harnesses (ESBMC 8.9).
#   usage: sh esbmc/run.sh <path to esbmc> [output directory]
set -eu
esbmc=${1:?path to esbmc}
here=$(cd "$(dirname "$0")" && pwd)
out=${2:-${TMPDIR:-/tmp}/range_search_esbmc}
mkdir -p "$out"
${CC:-cc} -O2 -o "$out/plan_groups_exhaustive" "$here/plan_groups_exhaustive.c"
"$out/plan_groups_exhaustive" | tee "$out/plan_groups_exhaustive.out"
# the refine-level records, both record layouts (aligned: 32 bytes, packed: 16)
for a in 32 16; do
  ${CC:-cc} -O2 -DALIGN="$a" -o "$out/record_layout_exhaustive_$a" "$here/record_layout_exhaustive.c"
  "$out/record_layout_exhaustive_$a" | tee "$out/record_layout_exhaustive_$a.out"
done
"$esbmc" "$here/staging_quick.c" --overflow-check --unwind 3 --bitwuzla | tee "$out/staging_quick.out"
# The next one did not finish within 30 minutes on a 64-core aarch64 machine (64-bit symbolic
# divisions); its properties are proved in lean/RangeVerify/HostArith.lean. Set RUN_SLOW=1 to try.
if [ "${RUN_SLOW:-0}" = 1 ]; then
  "$esbmc" "$here/staging_harness.c" --overflow-check --unwind 5 --boolector | tee "$out/staging.out"
fi
