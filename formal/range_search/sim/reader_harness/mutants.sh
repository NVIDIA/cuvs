#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Mutants of the per-thread descriptor code, each expected to FAIL the stress test:
#   nofadv: no POSIX_FADV_RANDOM on the team descriptors (stress: buffered preads without advice)
#   leakreject: a descriptor on another inode is released instead of closed (replaced+noproc: a leak)
#   earlyclose: the team descriptors close after every read (stress: ThreadSanitizer reports close
#     racing pread)
#   noidentity: no inode check (replaced+noproc: reads the replacement file)
# $1: data dir, $2: repository root (default: the checkout holding this folder)
D=${1:?data dir}
H=$(cd "$(dirname "$0")" && pwd)
R=${2:-$(cd "$H/../../../.." && pwd)}
B=$(mktemp -d)
python3 -I "$H/extract.py" "$R" "$B/base.cpp" || exit 1
W="-Wl,--wrap=open,--wrap=openat,--wrap=close,--wrap=pread,--wrap=posix_fadvise,--wrap=dup"
caught=0
mut() {  # name, edit "old=>new" of the source, mode, noproc
  python3 -I - "$B/base.cpp" "$B/$1.cpp" "$2" <<'PY' || { echo "mutant $1: edit did not apply"; return; }
import sys
src, dst, edit = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
old, new = edit.split("=>")
old = old.replace("\\n", "\n"); new = new.replace("\\n", "\n")
assert old in s, old
open(dst, "w").write(s.replace(old, new, 1))
PY
  clang++ -std=c++20 -O1 -g -U_FORTIFY_SOURCE -I"$H" -I"$B" -DREADER_TU="\"$1.cpp\"" -fsanitize=thread \
    "$H/stress.cpp" "$H/syscall_wrap.cpp" "$W" -o "$B/$1" || return
  if [ -n "$4" ]; then NOPROC=1; export NOPROC; else unset NOPROC; fi
  # a mutant that hangs (ThreadSanitizer can stall after the races earlyclose makes) is stopped after
  # 5 minutes and counts as caught
  TSAN_OPTIONS="halt_on_error=0" timeout 300 "$B/$1" "$3" "$D" 8 4 60 > "$B/$1.out" 2> "$B/$1.err"
  r=$?; w=$(grep -c 'WARNING: ThreadSanitizer' "$B/$1.err")
  if [ $r -ne 0 ] || [ "$w" -ne 0 ]; then caught=$((caught + 1)); v=caught; else v=MISSED; fi
  echo "mutant $1 ($3${4:++noproc}) rc=$r tsan=$w: $v"
  unset NOPROC
}
mut nofadv '(void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);=>(void)0;' stress ""
mut leakreject 'path_.c_str());\n        return;\n      }\n      // as the reader=>path_.c_str());\n        (void)owned.release();\n        return;\n      }\n      // as the reader' replaced 1
mut earlyclose 'gathers_.fetch_add(1, std::memory_order_relaxed);=>gathers_.fetch_add(1, std::memory_order_relaxed);\n    if (!direct_) { own_fds_.clear(); }' stress ""
mut noidentity 'got.st_dev != want.st_dev || got.st_ino != want.st_ino=>false' replaced 1
echo "$caught of 4 mutants caught; outputs: $B"
[ "$caught" -eq 4 ]
