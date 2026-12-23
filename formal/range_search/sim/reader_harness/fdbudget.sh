#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# The descriptor budget (no GPU). fdbudget: one reader's first buffered read under soft RLIMIT_NOFILE
# headrooms 32 / 297 / 2000 above the descriptors in use, io_threads 64, 16 and 1. fdrace: readers whose
# first reads start together (16 x in use + 400, 32 x + 300, 4 x + 400, 16 x + 1200). Pass: the team
# descriptors stay within min(io_threads, soft - in use - max(256, soft / 4)), taken together, the
# reserve stays free, a new reader constructs and open("/dev/null") succeeds.
# $1: data dir, $2: repository root (default: the checkout holding this folder)
D=${1:?data dir}
H=$(cd "$(dirname "$0")" && pwd)
R=${2:-$(cd "$H/../../../.." && pwd)}
B=$(mktemp -d)
python3 -I "$H/extract.py" "$R" "$B/reader_tu.cpp" || exit 1
clang++ -std=c++20 -O1 -g -I"$H" -I"$B" -DREADER_TU='"reader_tu.cpp"' "$H/fdbudget.cpp" -o "$B/fdbudget" || exit 1
clang++ -std=c++20 -O1 -g -I"$H" -I"$B" -DREADER_TU='"reader_tu.cpp"' -pthread "$H/fdrace.cpp" -o "$B/fdrace" || exit 1
rc=0
for cfg in 64:32 64:297 64:2000 16:32 16:297 1:297; do
  "$B/fdbudget" "$D" "${cfg%%:*}" "${cfg##*:}" 2> "$B/budget_${cfg%%:*}_${cfg##*:}.txt" || rc=1
done
for cfg in 16:400:5 32:300:3 4:400:3 16:1200:3; do
  r=${cfg%%:*}; rest=${cfg#*:}; sl=${rest%%:*}; tr=${rest##*:}
  "$B/fdrace" "$D" "$r" 64 "$sl" "$tr" 2> "$B/race_${r}_${sl}.txt" || rc=1
done
exit $rc
