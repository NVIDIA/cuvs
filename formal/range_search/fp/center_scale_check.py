# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact-rounding check of the planner's center scale (integer IVF-Flat indexes).

The planner computes the centroid scores and center norms on the stored centers c' (k-means
units, rows / s with s = 128 for int8 and 256 for uint8), then multiplies both by s before the
gap rule (probe_plan.cu skinny_scores / plan_probe). The calibration scales the centers first
(c = s c') and computes scores and norms on them. Every operation is simulated with one exact
binary32 rounding (fp32.py), in the kernels' order: the scores as one fmaf chain over the
dimensions, the norms as 32 lane sums (dimension d to lane d % 32) and a halving tree, then
sqrtf.

T1  L2 gap and cap rules: planner (post-scaled) == calibration (pre-scaled), bit for bit, with
    and without FMA contraction of the gap's d2, for centers that are fp32 means of integer rows.
T2  InnerProduct / CosineExpanded: the gap inputs (cs / cn, cs / (qn cn)) are bit-identical to
    those of unscaled centers (the scale cancels).
T3  The hypothesis is needed: a center coordinate below 2^-63 makes a squared term subnormal, and
    the post-scaled norm differs from the norm of the scaled center by one ulp.
T4  Why the scale is needed (FINDINGS.md, CA-1): with unscaled centers the L2 gap is not the
    raw-unit gap.
"""

import math
import random
import sys
from fractions import Fraction

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fp32 import add32, fma32, mul32, round32, sub32  # noqa: E402


def sqrt32(a):
    """Correctly rounded sqrtf of a nonnegative binary32 value."""
    if a == 0:
        return Fraction(0)
    ea = a.numerator.bit_length() - a.denominator.bit_length()
    scale = max(0, (120 - ea) // 2 + 1)
    n = a * Fraction(2) ** (2 * scale)
    r = math.isqrt(n.numerator // n.denominator)
    lo, hi = round32(Fraction(r, 2**scale)), round32(Fraction(r + 1, 2**scale))
    if lo == hi:
        return lo
    mid = (lo + hi) / 2
    return hi if mid * mid < a else lo


def div32(a, b):
    """Correctly rounded a / b in binary32."""
    return round32(Fraction(a) / Fraction(b))


def score(q, c):
    """Centroid score <q, c>: one fmaf chain over the dimensions."""
    acc = Fraction(0)
    for qd, cd in zip(q, c):
        acc = fma32(qd, cd, acc)
    return acc


def row_norm(c):
    """|c| as row_norms / skinny_scores: lane sums d % 32, a halving tree, sqrtf."""
    sn = [Fraction(0)] * 32
    for d, cd in enumerate(c):
        sn[d % 32] = fma32(cd, cd, sn[d % 32])
    o = 16
    while o > 0:
        for j in range(o):
            sn[j] = add32(sn[j], sn[j + o])
        o //= 2
    return sqrt32(sn[0])


def sqnorm(q):
    """|q|^2 of the (identical) query, any fixed order."""
    s = Fraction(0)
    for qd in q:
        s = fma32(qd, qd, s)
    return s


def gap_l2(cs, cn, qsq, radius, sqrt_metric, contract):
    """probe_gap for the L2 metrics (d2 with or without FMA contraction)."""
    if contract:
        d2 = fma32(Fraction(-2), cs, fma32(cn, cn, qsq))
    else:
        d2 = sub32(add32(qsq, mul32(cn, cn)), mul32(Fraction(2), cs))
    d2 = max(d2, Fraction(0))
    r = radius if sqrt_metric else sqrt32(radius)
    return sub32(sqrt32(d2), r)


def mean_center(rng, dim, lo, hi, s, n_rows):
    """Return a k-means mean of integer rows in mapped units: sum of x / s, then / n (fp32)."""
    c = []
    for _ in range(dim):
        acc = Fraction(0)
        for _ in range(n_rows):
            acc = add32(acc, round32(Fraction(rng.randint(lo, hi), s)))
        c.append(div32(acc, n_rows))
    return c


def main():
    """Run T1-T4."""
    fails = 0
    t1 = t2 = 0
    flips = total = 0
    for name, s, lo, hi in (("int8", 128, -128, 127), ("uint8", 256, 0, 255)):
        rng = random.Random(20261218 + s)
        S = Fraction(s)
        for _ in range(1500):
            dim = rng.randint(1, 40)
            cp = mean_center(rng, dim, lo, hi, s, rng.randint(1, 9))
            if (
                rng.random() < 0.3
            ):  # an adjusted center: c + (x - c) / 16 (balanced k-means)
                x = [
                    round32(Fraction(rng.randint(lo, hi), s))
                    for _ in range(dim)
                ]
                cp = [
                    add32(cd, mul32(Fraction(1, 16), sub32(xd, cd)))
                    for cd, xd in zip(cp, x)
                ]
            q = [Fraction(rng.randint(lo, hi)) for _ in range(dim)]
            radius = round32(Fraction(rng.randint(1, 4 * 255 * 255 * dim), 3))
            cs_p, cn_p = score(q, cp), row_norm(cp)
            c = [mul32(S, cd) for cd in cp]
            assert all(
                cd == S * cdp for cd, cdp in zip(c, cp)
            )  # the scaling is exact
            cs_raw, cn_raw = score(q, c), row_norm(c)
            qsq = sqnorm(q)
            spread = round32(Fraction(rng.randint(1, 10**6), 997))
            for sqrt_metric in (False, True):
                for contract in (False, True):
                    g_plan = gap_l2(
                        mul32(S, cs_p),
                        mul32(S, cn_p),
                        qsq,
                        radius,
                        sqrt_metric,
                        contract,
                    )
                    g_cal = gap_l2(
                        cs_raw, cn_raw, qsq, radius, sqrt_metric, contract
                    )
                    if g_plan != g_cal or div32(g_plan, spread) != div32(
                        g_cal, spread
                    ):
                        fails += 1
                    t1 += 1
            # T2: InnerProduct / CosineExpanded inputs, scaled ("new") vs unscaled ("old")
            if cn_p > 0:
                qn = sqrt32(qsq)
                same = div32(mul32(S, cs_p), mul32(S, cn_p)) == div32(
                    cs_p, cn_p
                )
                if qn > 0:
                    same &= div32(
                        mul32(S, cs_p), mul32(qn, mul32(S, cn_p))
                    ) == div32(cs_p, mul32(qn, cn_p))
                fails += 0 if same else 1
                t2 += 1
            # T4: the L2 gap of unscaled centers ("old") against the raw-unit one, margin 0
            old = gap_l2(cs_p, cn_p, qsq, radius, False, True)
            new = gap_l2(cs_raw, cn_raw, qsq, radius, False, True)
            flips += (old <= 0) != (new <= 0)
            total += 1
        print(
            f"{name}: T1 {t1} gap comparisons, T2 {t2} IP/cos inputs, failures so far {fails}"
        )
    # T3: a coordinate below 2^-63
    t = (1 + Fraction(1, 2**23)) * Fraction(1, 2**70)
    post = mul32(Fraction(256), row_norm([t]))
    pre = row_norm([mul32(Fraction(256), t)])
    print(
        f"T3 coordinate (1 + 2^-23) 2^-70, s = 256: post-scaled norm {float(post)!r}, norm of"
    )
    print(
        f"   the scaled center {float(pre)!r}, equal: {post == pre} (expected False)"
    )
    if post == pre:
        fails += 1
    print(
        f"T4 unscaled L2 gap: probe decision at margin 0 differs from the raw-unit gap in {flips}"
    )
    print(f"   of {total} (query, center) pairs")
    print(f"failures: {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
