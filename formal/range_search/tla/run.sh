#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Every TLC model check (TLA+ tools v1.8.0, Java 11 or newer).
#   usage: sh tla/run.sh <path to tla2tools.jar> [output directory]
# RUN_SLOW=1 adds the five larger BestRerunRetry configurations (about 1 hour more with 8 workers).
set -eu
jar=${1:?path to tla2tools.jar}
here=$(cd "$(dirname "$0")" && pwd)
out=${2:-${TMPDIR:-/tmp}/range_search_tla}
mkdir -p "$out"
cd "$here"
check() {  # module, config, heap, workers
  java -XX:+UseParallelGC -Xmx"$3" -cp "$jar" tlc2.TLC -workers "$4" -deadlock \
    -config "$2.cfg" -metadir "$out/meta-$2" "$1.tla" > "$out/$2.out" 2>&1 || true
  echo "$2: $(grep -E 'No error|is violated' "$out/$2.out" | head -n 1)"
}
for c in BestRerun_k1b2 BestRerun_k1b3 BestRerun_k1b3_distinct BestRerun_k2b3 \
         BestRerun_k2b3_distinct BestRerun_k2b3band2 BestRerun_k2b4 BestRerun_k2b4_distinct; do
  check BestRerun "$c" 12g 8
done
for c in StatusAny StatusAny_amended StatusAny_totals; do
  check StatusAny "$c" 1g 2
done
for c in RowLease RowLease_concurrent RowLease_before_fix; do
  check RowLease "$c" 2g 2
done
for c in RowIoMode RowIoMode_samefiles RowIoMode_nosync RowIoMode_concurrent; do
  check RowIoMode "$c" 2g 2
done
# the reader's per-thread descriptors; _naive (the lazy per-slot open), _cas_noclose, _once_keep,
# _cas_nolease and _once_nolease are expected to report a violation (a design not chosen; mutations)
for c in ReaderFds_once ReaderFds_once_full ReaderFds_once_c3s2 ReaderFds_once_c2s3 ReaderFds_once_c3s3 \
         ReaderFds_cas ReaderFds_cas_c3s2 ReaderFds_cas_c2s3 ReaderFds_naive ReaderFds_cas_noclose \
         ReaderFds_once_keep ReaderFds_cas_nolease ReaderFds_once_nolease; do
  check ReaderFds "$c" 3g 2
done
# the memory retries and the driver's packing to what a call got; _stable_nolearn and _mut are
# expected to report a violation (the stall that the packing removes; a mutation)
for c in BestRerunRetry_k2b3_off BestRerunRetry_k1b3 BestRerunRetry_k2b3 BestRerunRetry_k1b3_stable_learn \
         BestRerunRetry_k2b3_stable_learn BestRerunRetry_k1b3_stable_nolearn \
         BestRerunRetry_k2b3_stable_nolearn BestRerunRetry_k2b3_mut; do
  check BestRerunRetry "$c" 12g 8
done
if [ "${RUN_SLOW:-0}" = 1 ]; then
  for c in BestRerunRetry_k2b4 BestRerunRetry_k2b4_stable_learn BestRerunRetry_k1b3_any_learn \
           BestRerunRetry_k2b3_any_learn BestRerunRetry_k1b3_lo1; do
    check BestRerunRetry "$c" 12g 8
  done
fi
