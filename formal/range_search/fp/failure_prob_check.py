# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cross-check of the failure budget's numerics (failure_budget.hpp).

1. A line-by-line Python port of `regularized_incomplete_beta` (DLMF 8.17.22, modified Lentz),
   `failure_probability(eps0, D)` and `error_multiplier(p, D)`.
2. An independent evaluation of the same tail, P(sqrt(D - 1) z > eps0) for z one coordinate of a
   uniform unit vector in R^(D-1), by composite Simpson integration of the density
   (1 - z^2)^((D - 4) / 2) / B(1/2, (D - 2) / 2) on [eps0 / sqrt(D - 1), 1].
3. Checks: the two agree (relative 1e-9); error_multiplier's eps0 satisfies
   delta(eps0) <= p by the independent evaluation, and eps0 - 1e-3 does not (it is the smallest
   on the 1e-3 grid); the documented values; search.cuh's per-level split p / n_levels.
"""

import math
import sys

import numpy as np


def ibeta(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - ibeta(b, a, 1.0 - x)
    tiny, tol = 1e-300, 1e-15
    value, c, d = 1.0, 1.0, 0.0
    for j in range(1, 20001):
        m = float(j // 2)
        if j % 2 == 0:
            dj = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m))
        else:
            dj = (
                -(a + m)
                * (a + b + m)
                * x
                / ((a + 2.0 * m) * (a + 2.0 * m + 1.0))
            )
        d = 1.0 + dj * d
        if abs(d) < tiny:
            d = tiny
        c = 1.0 + dj / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = c * d
        value *= delta
        if abs(delta - 1.0) < tol:
            break
    lp = (
        a * math.log(x)
        + b * math.log1p(-x)
        - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
        - math.log(a)
    )
    return math.exp(lp) / value


def failure_probability(eps0, D):
    if not eps0 > 0.0:
        return 0.5
    a = eps0 / math.sqrt(D - 1)
    if a >= 1.0:
        return 0.0
    return 0.5 * ibeta(0.5 * (D - 2), 0.5, 1.0 - a * a)


def error_multiplier(p, D):
    lo, hi = 0.0, math.sqrt(D - 1)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if failure_probability(mid, D) > p:
            lo = mid
        else:
            hi = mid
    eps0 = math.ceil(hi * 1000.0) / 1000.0
    while failure_probability(eps0, D) > p:
        eps0 += 1e-3
    return eps0


def tail_independent(eps0, D, n=2_000_001):
    a = eps0 / math.sqrt(D - 1)
    if a >= 1:
        return 0.0
    z = np.linspace(a, 1.0, n)
    e = (D - 4) / 2.0  # (N - 3) / 2 with N = D - 1
    with np.errstate(divide="ignore"):
        f = np.exp(e * np.log1p(-z * z)) if e > 0 else np.power(1 - z * z, e)
    f[-1] = 0.0 if e > 0 else f[-1]
    h = (1.0 - a) / (n - 1)
    simpson = (
        h
        / 3.0
        * (f[0] + f[-1] + 4.0 * f[1:-1:2].sum() + 2.0 * f[2:-1:2].sum())
    )
    log_norm = (
        math.lgamma(0.5)
        + math.lgamma((D - 2) / 2.0)
        - math.lgamma((D - 1) / 2.0)
    )
    return simpson / math.exp(log_norm)


def main():
    bad = 0
    print("delta(eps0, D): code port vs independent integration")
    for D in (64, 128, 192, 320, 768, 1024, 4096):
        for eps0 in (1.0, 2.5, 3.33, 4.26, 4.48, 5.0, 6.0):
            c = failure_probability(eps0, D)
            r = tail_independent(eps0, D)
            rel = abs(c - r) / r if r > 0 else abs(c - r)
            if rel > 1e-9:
                bad += 1
                print(f"  MISMATCH D={D} eps0={eps0}: {c:.12e} vs {r:.12e}")
    print(
        "  agreement within 1e-9 relative"
        if bad == 0
        else "  mismatches above"
    )
    print("design values:")
    print(
        f"  delta(4.26, 768) = {failure_probability(4.26, 768):.4e} (expected 9.29e-6)"
    )
    print(
        f"  delta(4.26, 64)  = {failure_probability(4.26, 64):.4e} (expected ~2.4e-6)"
    )
    print(
        f"  eps0(1e-5 / 3, 768) = {error_multiplier(1e-5 / 3, 768):.3f} (expected ~4.48)"
    )
    print(
        "error_multiplier(p / n_levels, D): delta(eps0) <= p / n_levels, and minimal on the 1e-3 grid"
    )
    for D in (64, 128, 768, 4096):
        for p in (1e-5, 1e-3, 0.05, 0.2, 0.45):
            for L in (1, 2, 3, 4, 8):
                pl = p / L
                e = error_multiplier(pl, D)
                ind = tail_independent(e, D)
                ind_prev = tail_independent(e - 1e-3, D) if e > 1e-3 else 0.5
                ok = ind <= pl * (1 + 1e-9) and ind_prev > pl * (1 - 1e-9)
                if not ok:
                    bad += 1
                    print(
                        f"  FAIL D={D} p={p} L={L}: eps0={e} delta={ind:.6e} prev={ind_prev:.6e}"
                    )
    print("  all hold" if bad == 0 else "  failures above")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
