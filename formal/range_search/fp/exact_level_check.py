# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Empirical cross-check of the exact level's fp32 arithmetic against exact rational arithmetic.

A bit-exact CPU replica of exact_kernel / exact_decide (search_kernels.cuh): per lane an
fmaf chain over dimensions l, l + 32, ..., a 5-level xor butterfly; the binary64 decision with
the a-priori margin; the fp64 re-score inside the margin; the returned fp32 distance. Every fp32
operation is emulated with exact rounding (fmaf: one rounding of the exact a b + c); the
non-FMA variant rounds the product separately. The exact references use Python Fractions.

Checked per sample (inner product, squared L2, cosine):
  (1) |s32 - S| <= gamma_{K+5} sum|t| (FMA) / gamma_{K+6} (no FMA) / gamma_{K+7} relative (L2):
      the bound proved in RangeVerify/FPSum.lean;
  (2) the returned distance of an in-range pair is within e_needed <= e_code of the true one
      (e_code = the prune margin of prune_kernel; fp/MARGIN.md);
  (3) the exact level's decision (fp32 with margin, fp64 inside it) agrees with the fp64 reference
      and with the exact decision whenever the latter two agree, for radii placed at the exact
      distance and a few ulps around it.

Inputs: Gaussian, cancellation (large terms of both signs, small sum), wide dynamic range,
constant rows (all terms equal), rows next to the query (tiny L2 distances), at D in
{1, 2, 3, 31, 32, 33, 64, 100, 128, 768, 1536, 4096}. Seeded.

Usage: python3 -I exact_level_check.py [samples_per_case] [seed]
"""

import math
import random
import sys
from fractions import Fraction as F

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fp32 import U32, U64, gamma, round32, round64  # noqa: E402

F32 = np.float32


def fma32(a, b, c):
    """Correctly rounded fmaf for binary32 inputs given as Python floats."""
    p = a * b  # exact in binary64 (48-bit significands)
    s = p + c
    # TwoSum: p + c = s + err exactly
    bb = s - p
    err = (p - (s - bb)) + (c - bb)
    if err == 0 and math.isfinite(s):
        return float(F32(s))  # single rounding of the exact value
    return float(round32(F(a) * F(b) + F(c)))


def add32(a, b):
    return float(F32(a) + F32(b))


def mul32(a, b):
    return float(F32(a) * F32(b))


def sub32(a, b):
    return float(F32(a) - F32(b))


def warp_sum(terms_fn, D, fma=True):
    """Lane-0 value of: s = fmaf(a_i, b_i, s) over i = l, l + 32, ...; then the xor butterfly."""
    lanes = []
    for lane in range(32):
        s = 0.0
        for i in range(lane, D, 32):
            a, b = terms_fn(i)
            s = fma32(a, b, s) if fma else add32(mul32(a, b), s)
        lanes.append(s)
    for o in (16, 8, 4, 2, 1):
        lanes = [add32(lanes[i], lanes[i ^ o]) for i in range(32)]
    return lanes[0]


def warp_sum64(terms_fn, D):
    """The fp64 re-score: per lane d += a * b in binary64 (Python floats), xor butterfly."""
    lanes = []
    for lane in range(32):
        s = 0.0
        for i in range(lane, D, 32):
            a, b = terms_fn(i)
            s += a * b
        lanes.append(s)
    for o in (16, 8, 4, 2, 1):
        lanes = [lanes[i] + lanes[i ^ o] for i in range(32)]
    return lanes[0]


def fp32_gamma(n):
    nu = n * 2.0**-24
    return nu / (1.0 - nu)


def code_constants(D):
    gamma_dim = fp32_gamma(D) + 2.0**-23
    g_ex = gamma_dim + 2.0**-22
    g_pr = gamma_dim + 2.0**-22 + 8.0 * 2.0**-24
    return gamma_dim, g_ex, g_pr


def frac_sqrt_bounds(x):
    """Rational lower / upper bounds of sqrt(x) within 2^-120 relative."""
    if x == 0:
        return F(0), F(0)
    ea = x.numerator.bit_length() - x.denominator.bit_length()
    sc = max(0, (300 - ea) // 2 + 1)
    n = x * F(4) ** sc
    r = math.isqrt(n.numerator // n.denominator)
    return F(r, 2**sc), F(r + 1, 2**sc)


def make_case(kind, D, rng):
    g = rng.gauss
    if kind == "gauss":
        q = [g(0, 1) for _ in range(D)]
        x = [g(0, 1) for _ in range(D)]
    elif kind == "cancel":
        q = [1.0 + 2.0**-20 * rng.random() for _ in range(D)]
        x = [
            (1 if i % 2 == 0 else -1) * (1e3 + rng.random()) for i in range(D)
        ]
    elif kind == "wide":
        q = [g(0, 1) * 2.0 ** rng.randint(-40, 40) for _ in range(D)]
        x = [g(0, 1) * 2.0 ** rng.randint(-40, 40) for _ in range(D)]
    elif kind == "const":
        c = 1.0 + 2.0**-23 * rng.randint(1, 100)
        q = [c] * D
        x = [1.0 - 2.0**-24 * rng.randint(1, 100)] * D
    elif kind == "near":
        q = [g(0, 1) for _ in range(D)]
        x = [qi + g(0, 1) * 2.0**-18 for qi in q]
    else:
        raise ValueError(kind)
    q = [float(F32(v)) for v in q]
    x = [float(F32(v)) for v in x]
    return q, x


def check_ip(q, x, D, stats, fails, tag):
    K = -(-D // 32)
    gamma_dim, g_ex, g_pr = code_constants(D)
    S = sum(F(a) * F(b) for a, b in zip(q, x))
    A = sum(abs(F(a) * F(b)) for a, b in zip(q, x))
    for fma in (True, False):
        s32 = warp_sum(lambda i: (q[i], x[i]), D, fma)
        sa32 = warp_sum(lambda i: (abs(q[i]), abs(x[i])), D, fma)
        bound = gamma(K + 5 if fma else K + 6) * A
        err = abs(F(s32) - S)
        stats.setdefault(("ip-sum", fma), []).append(
            float(err / bound) if bound else 0.0
        )
        if err > bound:
            fails.append((tag, "ip-sum", fma, D, float(err), float(bound)))
        # (2) the prune margin, units |q| |x| (xmax >= |x|)
        qq = sum(F(a) * F(a) for a in q)
        xx = sum(F(b) * F(b) for b in x)
        qhi = frac_sqrt_bounds(qq)[1]
        xhi = frac_sqrt_bounds(xx)[1]
        e_code = F(g_pr) * qhi * xhi
        d64 = warp_sum64(lambda i: (q[i], x[i]), D)
        for ret in (F(s32), F(float(F32(d64)))):
            stats.setdefault(("ip-ret/e_code", fma), []).append(
                float(abs(ret - S) / e_code) if e_code else 0.0
            )
            if abs(ret - S) > e_code:
                fails.append(
                    (tag, "ip-ret", fma, D, float(abs(ret - S)), float(e_code))
                )
        # (3) decisions at radii around the exact value
        for r in radii_around(S, s32, g_ex * sa32):
            for contract in (True, False):
                mg = g_ex * sa32
                lo = (
                    float(round64(F(s32) - F(g_ex) * F(sa32)))
                    if contract
                    else s32 - mg
                )
                hi = (
                    float(round64(F(s32) + F(g_ex) * F(sa32)))
                    if contract
                    else s32 + mg
                )
                dcs = 1 if lo >= r else (-1 if hi < r else 0)
                ref64 = d64 >= r
                exact = S >= F(r)
                if dcs == 0:
                    dec = ref64
                else:
                    dec = dcs > 0
                    if dec != ref64 or dec != exact:
                        fails.append((tag, "ip-decide", fma, contract, D, r))
                stats.setdefault(("ip-decided-fp32", fma), []).append(
                    1.0 if dcs != 0 else 0.0
                )


def check_l2(q, x, D, stats, fails, tag):
    K = -(-D // 32)
    gamma_dim, g_ex, g_pr = code_constants(D)
    S = sum((F(b) - F(a)) ** 2 for a, b in zip(q, x))
    for fma in (True, False):
        df = [sub32(x[i], q[i]) for i in range(D)]
        s32 = warp_sum(lambda i: (df[i], df[i]), D, fma)
        bound = gamma(K + 7 if fma else K + 8) * S
        err = abs(F(s32) - S)
        stats.setdefault(("l2-sum", fma), []).append(
            float(err / bound) if bound else 0.0
        )
        if err > bound:
            fails.append((tag, "l2-sum", fma, D, float(err), float(bound)))
        d64 = warp_sum64(lambda i: (x[i] - q[i], x[i] - q[i]), D)
        for r in radii_around(S, s32, (g_ex + 4.0 * 2.0**-24) * s32):
            for contract in (True, False):
                m = g_ex + 4.0 * 2.0**-24
                if contract:
                    lo = float(round64(F(s32) - F(m) * F(s32)))
                    hi = float(round64(F(s32) + F(m) * F(s32)))
                else:
                    mg = m * s32
                    lo, hi = s32 - mg, s32 + mg
                dcs = 1 if hi <= r else (-1 if lo > r else 0)
                ref64 = d64 <= r
                exact = S <= F(r)
                dec = ref64 if dcs == 0 else dcs > 0
                if dcs != 0 and (dec != ref64 or dec != exact):
                    fails.append((tag, "l2-decide", fma, contract, D, r))
                # (2) the prune margin for an in-range pair, units r: e = g r
                if dec and r > 0:
                    ret = F(s32) if dcs != 0 else F(float(F32(d64)))
                    e_code = F(g_pr) * F(r)
                    stats.setdefault(("l2-ret/e_code", fma), []).append(
                        float(abs(ret - S) / e_code)
                    )
                    if abs(ret - S) > e_code:
                        fails.append(
                            (
                                tag,
                                "l2-ret",
                                fma,
                                D,
                                float(abs(ret - S)),
                                float(e_code),
                            )
                        )


def check_cos(q, x, D, stats, fails, tag):
    K = -(-D // 32)
    gamma_dim, g_ex, g_pr = code_constants(D)
    # prepare_queries_kernel: s = sum x^2 in double (lane order), scale = float(1 / sqrt(s))
    s = warp_sum64(lambda i: (q[i], q[i]), D)
    if not s > 0:
        return
    scale = float(F32(1.0 / math.sqrt(s)))
    qh = [mul32(v, scale) for v in q]
    xq = sum(F(a) * F(b) for a, b in zip(q, x))
    qq = sum(F(a) * F(a) for a in q)
    xx = sum(F(b) * F(b) for b in x)
    lo2, hi2 = frac_sqrt_bounds(qq * xx)
    if lo2 == 0:
        return
    # the true cosine C = xq / sqrt(qq xx), bracketed
    C_lo = xq / hi2 if xq >= 0 else xq / lo2
    C_hi = xq / lo2 if xq >= 0 else xq / hi2
    for fma in (True, False):
        s32 = warp_sum(lambda i: (qh[i], x[i]), D, fma)
        xx32 = warp_sum(lambda i: (x[i], x[i]), D, fma)
        if not xx32 > 0:
            continue
        dist = float(F32(1.0 - s32 / math.sqrt(xx32)))
        # returned distance against the true one 1 - C, e_code = 4 g
        err = max(abs(F(dist) - (1 - C_lo)), abs(F(dist) - (1 - C_hi)))
        e_code = 4 * F(g_pr)
        stats.setdefault(("cos-ret/e_code", fma), []).append(
            float(err / e_code)
        )
        if err > e_code:
            fails.append((tag, "cos-ret", fma, D, float(err), float(e_code)))
        # the bound of fp/MARGIN.md section 3 (needed), checked too
        gs = gamma(K + 5 if fma else K + 6)
        theta = U32 + gamma(K + 6, U64) + 4 * U64
        e_need = (
            ((1 + theta) * (1 + U32) / (1 - gs) - 1)
            + (1 + theta) * (U32 + gs * (1 + U32)) / (1 - gs)
            + 11 * U64
            + F(21, 10) * U32
        )
        stats.setdefault(("cos-ret/e_need", fma), []).append(
            float(err / e_need)
        )
        if err > e_need:
            fails.append((tag, "cos-need", fma, D, float(err), float(e_need)))


def radii_around(S, center=None, half=None):
    """Return fp32 radii around the exact value and the margin edges.

    At the exact value and 4 ulps around it, and (with the fp32 sum `center`
    and the code's margin `half`) at the edges of the fp32 decision region.
    """
    r0 = float(F32(float(S)))
    out = {r0}
    if center is not None and half is not None and half > 0:
        for f in (0.5, 0.9, 0.99, 0.999, 1.0, 1.001, 1.01, 1.1):
            for sgn in (-1, 1):
                v = F32(center + sgn * half * f)
                if np.isfinite(v):
                    out.add(float(v))
    a = F32(r0)
    up, dn = a, a
    for _ in range(4):
        up = np.nextafter(up, F32(np.inf))
        dn = np.nextafter(dn, F32(-np.inf))
        out.add(float(up))
        out.add(float(dn))
    return sorted(out)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261218
    rng = random.Random(seed)
    dims = (1, 2, 3, 31, 32, 33, 64, 100, 128, 768, 1536, 4096)
    kinds = ("gauss", "cancel", "wide", "const", "near")
    stats, fails = {}, []
    count = 0
    for D in dims:
        for kind in kinds:
            reps = n if D <= 1536 else max(1, n // 3)
            for rep in range(reps):
                q, x = make_case(kind, D, rng)
                tag = f"{kind}/D={D}/rep={rep}"
                check_ip(q, x, D, stats, fails, tag)
                check_l2(q, x, D, stats, fails, tag)
                check_cos(q, x, D, stats, fails, tag)
                count += 1
    print(f"seed {seed}, {count} (q, x) samples x 3 metrics x (FMA, no FMA)")
    print(f"{'quantity':24s} {'FMA':>5s} {'n':>6s} {'max':>10s} {'mean':>10s}")
    for (name, fma), v in sorted(stats.items()):
        print(
            f"{name:24s} {str(fma):>5s} {len(v):6d} {max(v):10.4f} {sum(v) / len(v):10.4f}"
        )
    if fails:
        print(f"FAILURES: {len(fails)}")
        for f in fails[:30]:
            print(" ", f)
        return 1
    print(
        "no failures: observed errors within the proved bounds and the code's margins; every fp32"
    )
    print("decision agrees with the fp64 reference and the exact decision")
    return 0


if __name__ == "__main__":
    sys.exit(main())
