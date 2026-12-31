# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exhaustive check, over all 2^32 binary32 bit patterns, of the finalize's float order maps
(pair_sink.cu: float_order, float_of_order; pair_sink.cuh: best_rank).

1. float_of_order(float_order(b)) == b for every b (a bijection; Lean Keys.lean proves it too).
2. Walking the orders o = 0, 1, ..., 2^32 - 1, the floats float_of_order(o) are numerically
   non-decreasing over the non-NaN ones, strictly increasing except for the single step
   -0 -> +0; NaNs sit only at the two ends (negative NaNs below -inf, positive above +inf).
   So best_rank (float_order, complemented for a similarity) is a strict total order on bit
   patterns consistent with "smaller distance first" (larger first for a similarity), with
   -0 before +0 and NaNs by their bits.

Processes chunks of 2^27 patterns (about 2 GB peak). Usage: python3 -I float_order_exhaustive.py
"""

import sys

import numpy as np

CH = 1 << 27


def float_order(b):
    neg = (b & np.uint32(0x80000000)) != 0
    return np.where(neg, ~b, b | np.uint32(0x80000000)).astype(np.uint32)


def float_of_order(o):
    hi = (o & np.uint32(0x80000000)) != 0
    return np.where(hi, o & np.uint32(0x7FFFFFFF), ~o).astype(np.uint32)


def main():
    bad = 0
    prev_val = None  # last non-NaN value seen (float64 for exact comparisons)
    prev_bits = None
    steps_equal = 0
    seen_nonnan = False
    nan_after_nonnan_then_nonnan = False
    in_tail_nan = False
    for start in range(0, 1 << 32, CH):
        o = np.arange(start, start + CH, dtype=np.uint64).astype(np.uint32)
        b = float_of_order(o)
        if not np.array_equal(float_order(b), o):
            bad += 1
            print("float_order(float_of_order(o)) != o in chunk", start)
        bb = np.arange(start, start + CH, dtype=np.uint64).astype(np.uint32)
        if not np.array_equal(float_of_order(float_order(bb)), bb):
            bad += 1
            print("float_of_order(float_order(b)) != b in chunk", start)
        v = b.view(np.float32).astype(np.float64)
        nan = np.isnan(v)
        # NaN placement: only a prefix (negative NaNs) and a suffix (positive NaNs) overall
        if seen_nonnan and nan.any():
            first_nan = int(np.argmax(nan))
            if (~nan[first_nan:]).any():
                nan_after_nonnan_then_nonnan = True
            in_tail_nan = True
        elif in_tail_nan and (~nan).any():
            nan_after_nonnan_then_nonnan = True
        vv = v[~nan]
        bits = b[~nan]
        if vv.size:
            if prev_val is not None:
                vv_ext = np.concatenate(([prev_val], vv))
                bits_ext = np.concatenate(([prev_bits], bits))
            else:
                vv_ext, bits_ext = vv, bits
            d = np.diff(vv_ext)
            if (d < 0).any():
                bad += 1
                print("order decreases in chunk", start)
            eq = np.nonzero(d == 0)[0]
            for i in eq:
                pair = (int(bits_ext[i]), int(bits_ext[i + 1]))
                if pair != (0x80000000, 0x00000000):
                    bad += 1
                    print(
                        "equal neighbours other than -0, +0:",
                        hex(pair[0]),
                        hex(pair[1]),
                    )
                steps_equal += 1
            prev_val, prev_bits = vv[-1], bits[-1]
            seen_nonnan = True
    if nan_after_nonnan_then_nonnan:
        bad += 1
        print("NaNs are not confined to the two ends")
    print(
        f"2^32 patterns: bijection checked both ways; equal neighbour steps: {steps_equal} "
        f"(expected 1: -0 -> +0); violations: {bad}"
    )
    return 1 if bad or steps_equal != 1 else 0


if __name__ == "__main__":
    sys.exit(main())
