# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the source files the proofs and models transcribe with verified-code.txt.

For every file listed in verified-code.txt, the SHA-256 of its code (C and C++ comments and
blank lines removed, whitespace collapsed) and of its bytes are compared with the recorded ones:
  "unchanged"     both match;
  "comments only" the code matches, the bytes do not (comments or layout changed);
  "CODE CHANGED"  the code does not match: re-check the models of this file;
  "missing"       the file is not there.
The exit status is 0 when no file has a code change, 1 otherwise. No commit or tree id is
needed, so the check works on any checkout of the code, whatever its history.

usage: python3 -I reverify.py [--record] [commit]
  commit    read the files from this commit (with git) instead of the working tree
  --record  rewrite the hashes in verified-code.txt from the files read, after re-checking them
"""

import hashlib
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = os.path.join(HERE, "verified-code.txt")


def code_of(src):
    """The source without C and C++ comments, one whitespace-collapsed line per code line."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            while i < n and src[i] != "\n":
                i += 1
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append("\n" * src.count("\n", i, j))
            i = j
        elif src.startswith('R"', i) and re.match(
            r'R"([^ ()\\]{0,16})\(', src[i:]
        ):
            d = re.match(r'R"([^ ()\\]{0,16})\(', src[i:]).group(1)
            j = src.find(")" + d + '"', i)
            j = n if j < 0 else j + len(d) + 2
            out.append(src[i:j])
            i = j
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c and src[j] != "\n":
                j += 2 if src[j] == "\\" else 1
            out.append(src[i : j + 1])
            i = j + 1
        else:
            out.append(c)
            i += 1
    lines = (" ".join(line.split()) for line in "".join(out).split("\n"))
    return "\n".join(line for line in lines if line) + "\n"


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def root():
    r = subprocess.run(
        ["git", "-C", HERE, "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
    )
    if r.returncode == 0:
        return r.stdout.strip()
    return os.path.normpath(os.path.join(HERE, "..", ".."))


def read(top, commit, path):
    if commit is None:
        p = os.path.join(top, path)
        if not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            return f.read()
    r = subprocess.run(
        ["git", "-C", top, "show", f"{commit}:{path}"],
        capture_output=True,
    )
    return r.stdout.decode("utf-8") if r.returncode == 0 else None


def main():
    args = sys.argv[1:]
    record = "--record" in args
    args = [a for a in args if a != "--record"]
    commit = args[0] if args else None
    with open(LIST, encoding="utf-8") as f:
        lines = f.read().splitlines()
    head = [line for line in lines if line.startswith("#")]
    entries = [
        line.split() for line in lines if line and not line.startswith("#")
    ]
    top = root()
    changed, out = 0, []
    for code_h, bytes_h, path in entries:
        src = read(top, commit, path)
        if src is None:
            print(f"missing: {path}")
            changed += 1
            out.append((code_h, bytes_h, path))
            continue
        c, b = sha256(code_of(src)), sha256(src)
        if c != code_h:
            state = "CODE CHANGED"
            changed += 1
        elif b != bytes_h:
            state = "comments only"
        else:
            state = "unchanged"
        print(f"{state}: {path}")
        out.append((c, b, path))
    if record:
        with open(LIST, "w", encoding="utf-8") as f:
            f.write("\n".join(head) + "\n")
            for c, b, path in out:
                f.write(f"{c} {b} {path}\n")
        print(f"recorded {len(out)} files in verified-code.txt")
        return 0
    if changed == 0:
        print("every modeled file's code is unchanged: all results carry over")
        return 0
    print(f"{changed} modeled files changed: re-check their models")
    return 1


if __name__ == "__main__":
    sys.exit(main())
