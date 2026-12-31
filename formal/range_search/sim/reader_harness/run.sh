#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Host stress of file_record_reader's descriptors (no GPU). $1: a data directory (a file system with
# O_DIRECT for the direct mode; elsewhere the reader reads buffered and the mode still checks it),
# $2: the repository root (default: the checkout holding this folder). Needs clang++ with
# ThreadSanitizer (the std::thread team path) and AddressSanitizer + UBSan with OpenMP (the OpenMP
# team path and the nested fallback).
D=${1:?data dir}
H=$(cd "$(dirname "$0")" && pwd)
R=${2:-$(cd "$H/../../../.." && pwd)}
B=$(mktemp -d)
python3 -I "$H/extract.py" "$R" "$B/reader_tu.cpp" || exit 1
W="-Wl,--wrap=open,--wrap=openat,--wrap=close,--wrap=pread,--wrap=posix_fadvise,--wrap=dup"
build() {  # output, extra flags...
  o=$1; shift
  clang++ -std=c++20 -O1 -g -U_FORTIFY_SOURCE -I"$H" -I"$B" -DREADER_TU='"reader_tu.cpp"' "$@" \
    "$H/stress.cpp" "$H/syscall_wrap.cpp" "$W" -o "$B/$o"
}
build stress_tsan -fsanitize=thread || exit 1
build stress_omp -fopenmp -fsanitize=address,undefined || exit 1
rc=0
# a trailing "+noproc" runs the mode as without /proc mounted (opens of /proc/self/fd/N fail with ENOENT),
# "+proceperm" as with a security module refusing them (EPERM)
for e in stress single io1 eperm realeperm openfail direct replaced unlinked stress+noproc replaced+noproc \
         unlinked+noproc openfail+noproc stress+proceperm replaced+proceperm eperm+proceperm; do
  m=${e%+noproc}; m=${m%+proceperm}; unset NOPROC PROCEPERM
  case $e in *+noproc) NOPROC=1; export NOPROC ;; *+proceperm) PROCEPERM=1; export PROCEPERM ;; esac
  TSAN_OPTIONS="halt_on_error=0 report_signal_unsafe=0" "$B/stress_tsan" "$m" "$D" > "$B/tsan_$e.out" 2> "$B/tsan_$e.err"
  r=$?; w=$(grep -c 'WARNING: ThreadSanitizer' "$B/tsan_$e.err")
  echo "tsan $e rc=$r tsan_warnings=$w: $(tail -n 1 "$B/tsan_$e.out")"; [ $r -ne 0 ] || [ "$w" -ne 0 ] && rc=1
done
unset NOPROC PROCEPERM
for m in stress single nested eperm openfail; do
  "$B/stress_omp" "$m" "$D" > "$B/omp_$m.out" 2> "$B/omp_$m.err"
  r=$?; w=$(grep -cE 'ERROR: AddressSanitizer|runtime error' "$B/omp_$m.err")
  echo "omp+asan $m rc=$r asan_ubsan=$w: $(tail -n 1 "$B/omp_$m.out")"; [ $r -ne 0 ] || [ "$w" -ne 0 ] && rc=1
done
echo "outputs: $B"
exit $rc
