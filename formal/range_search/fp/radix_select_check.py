# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bit-exact CPU replica of prune_kernel's radix selection (cpp/src/neighbors/ivf_rabitq/bitplane/search.cuh).

Checks, on random and adversarial inputs (duplicates, +-0, +-inf, NaN, subnormals, fewer than k
accepted entries, k = 1 and k = count), that the kernel's B equals the k-th largest lower bound of
the accepted entries (lower >= t_in, NaN never accepted), and that it reports "no pruning" exactly
when fewer than k entries are accepted. The property the soundness proof uses
(RangeVerify/Prune.lean, `hW`) is: at least k accepted entries have lower >= B.

Usage: python3 -I radix_select_check.py [trials] [seed]
"""

import sys

import numpy as np


def order(bits):
    """The kernel's `order` lambda on uint32 bit patterns (largest float first = smallest key)."""
    bits = bits.astype(np.uint32)
    neg = (bits & np.uint32(0x80000000)) != 0
    asc = np.where(neg, ~bits, bits | np.uint32(0x80000000)).astype(np.uint32)
    return (~asc).astype(np.uint32)


def kernel_select(lo, t_in, k):
    """Returns (ok, B) as the kernel computes them."""
    lo = lo.astype(np.float32)
    acc = lo >= np.float32(
        t_in
    )  # !(lo >= t_in) skips NaN and the not accepted
    keys = order(lo.view(np.uint32))
    prefix, mask, rank = np.uint32(0), np.uint32(0), int(k)
    for shift in (24, 16, 8, 0):
        sel = acc & ((keys & mask) == prefix)
        digits = ((keys[sel] >> np.uint32(shift)) & np.uint32(255)).astype(
            np.int64
        )
        hist = np.bincount(digits, minlength=256)
        below, d = 0, 0
        while d < 256 and below + hist[d] < rank:
            below += hist[d]
            d += 1
        if d == 256:
            return False, None
        rank -= below
        prefix = np.uint32(prefix | (np.uint32(d) << np.uint32(shift)))
        mask = np.uint32(mask | (np.uint32(255) << np.uint32(shift)))
    kb = np.uint32(~prefix)
    bits = (
        (kb & np.uint32(0x7FFFFFFF))
        if (kb & np.uint32(0x80000000))
        else np.uint32(~kb)
    )
    return True, np.array([bits], dtype=np.uint32).view(np.float32)[0]


def reference(lo, t_in, k):
    a = lo[lo >= np.float32(t_in)]
    if len(a) < k:
        return False, None
    return True, np.sort(a)[::-1][k - 1]


def main():
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261218
    rng = np.random.default_rng(seed)
    specials = np.array(
        [
            0.0,
            -0.0,
            np.inf,
            -np.inf,
            np.nan,
            1e-45,
            -1e-45,
            1e-38,
            3.4e38,
            -3.4e38,
        ],
        dtype=np.float32,
    )
    bad = 0
    for it in range(trials):
        m = int(rng.integers(1, 600))
        kind = it % 4
        if kind == 0:
            lo = rng.normal(size=m).astype(np.float32)
        elif kind == 1:  # heavy duplicates
            lo = rng.integers(-3, 4, size=m).astype(np.float32) * np.float32(
                0.5
            )
        elif kind == 2:  # specials mixed in
            lo = rng.normal(size=m).astype(np.float32) * np.float32(
                10.0 ** rng.integers(-40, 38)
            )
            idx = rng.integers(0, m, size=max(1, m // 5))
            lo[idx] = rng.choice(specials, size=len(idx))
        else:  # random bit patterns
            lo = (
                rng.integers(0, 2**32, size=m, dtype=np.uint64)
                .astype(np.uint32)
                .view(np.float32)
            )
        t_in = np.float32(
            rng.choice([-np.inf, -1.0, 0.0, -0.0, 0.5, rng.normal()])
        )
        k = int(rng.choice([1, 2, 7, max(1, m // 2), m, m + 1]))
        ok, B = kernel_select(lo, t_in, k)
        rok, rB = reference(lo, t_in, k)
        if ok != rok or (ok and not (B == rB)):
            bad += 1
            if bad <= 5:
                print("mismatch", it, m, k, t_in, ok, B, rok, rB)
        if ok:
            # the property used by the proof: at least k accepted entries have lower >= B
            cnt = int(np.sum((lo >= t_in) & (lo >= B)))
            if cnt < k:
                bad += 1
                print("property fails", it)
    print(f"seed {seed}, {trials} trials, mismatches: {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
