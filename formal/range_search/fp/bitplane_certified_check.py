# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact-rounding check of the bit-plane certified probe rule (prep_kernels.cuh).

Transcribed: certified_probe_kernel and make_pair_terms (search_kernels.cuh), with every fp32
directed intrinsic (__fadd_ru, __fmul_ru, __fmul_rd, __fsub_rd, __fsqrt_rd), every double
operation (round to nearest) and every __double2float_ru / _rd evaluated exactly:

  m     = gamma_dim |q| |c| 1.0001 + 1e-30            (double)
  c_hi  = cq + m, c_lo = cq - m                      (an additive bound: no division)
  IP / cosine: reach = ru(up(c_hi) + ru(qn R_L)); slack = up(kappa (R_L + |c|)(qn + uq))
  L2:   d2_lo = max(qn2 - 2 c_hi + cn_lo^2, 0)(1 - 1e-12); gap = max(rd(rd_sqrt(-up(-d2_lo)) - R_L), 0)
        reach = -rd(gap gap); slack = up(kappa (R_L^2 + 2 (R_L + |c|)(uq + qn + |c|)))
  probe iff ru(reach + slack) >= t_out, t_out = down(t) with t = r (IP), 1 - r (cosine) or -r
  (L2) in binary64; eta does not move it.

No division by a bounded quantity appears, so no sign-of-numerator issue can arise;
this script checks the bound itself on tight constructions, including negative <q, c> and
centers nearly antipodal to the query. Inputs as the kernels form them: cq an fmaf chain (the shared
centroid-score kernel), qn2 a double sum, qn = ru(sqrt(qn2)), |c| the fp32 norm, R_L =
ru(sqrt(double sum of the fp32 residuals^2)) (identity rotation; kappa at its floor 2^-22, below
every measured rotation error). The row is placed on the triangle-inequality extreme and the
radius set at its exact score, so a list must be probed.
"""

import math
import random
import sys
from fractions import Fraction as F

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fp32 import fma32, round32, round64, sqrt64  # noqa: E402


def r32(x, mode="n"):
    """Round a rational (or float) to binary32 with the given mode."""
    return round32(F(x), mode)


def ulp(x):
    """Return the binary32 ulp of x (the spacing above |x|)."""
    x = abs(F(x))
    if x == 0:
        return F(1, 2**149)
    e = x.numerator.bit_length() - x.denominator.bit_length()
    if F(2) ** e > x:
        e -= 1
    return F(2) ** max(e - 23, -149)


def sqrt32(a, mode):
    """Correctly rounded fp32 sqrt in direction `mode` ('d' or 'u')."""
    a = F(a)
    if a == 0:
        return F(0)
    ea = a.numerator.bit_length() - a.denominator.bit_length()
    sc = max(0, (160 - ea) // 2 + 1)
    n = a * F(2) ** (2 * sc)
    r = math.isqrt(n.numerator // n.denominator)
    lo, hi = F(r, 2**sc), F(r + 1, 2**sc)
    if mode == "d":
        v = r32(lo, "d")
        up = v + ulp(v)
        return up if up * up <= a else v
    v = r32(hi, "u")
    dn = v - ulp(v - ulp(v) / 2)
    return dn if dn > 0 and dn * dn >= a else v


def dot32(a, b):
    """Return an fmaf chain over the dimensions (the shared centroid-score kernel)."""
    s = F(0)
    for x, y in zip(a, b):
        s = fma32(F(x), F(y), s)
    return s


def d64(x):
    """Round a rational to binary64 (nearest)."""
    return round64(F(x))


def fp32_gamma(n):
    """Return fp32_gamma(n) = n u / (1 - n u), u = 2^-24, in double."""
    nu = F(n, 2**24)
    return d64(nu / (1 - nu))


def certified(metric, cq, qn2, qn, cn, rmax, kappa, gamma_dim, t_out):
    """Transcription of certified_probe_kernel's decision."""
    cnd = F(cn)
    m = d64(d64(d64(d64(gamma_dim * qn) * cnd) * F(10001, 10000)) + F(1e-30))
    c_hi, c_lo = d64(cq + m), d64(cq - m)
    cn_lo = d64(cnd * (1 - F(1, 2**23)))
    d2_hi = d64(
        d64(d64(qn2 - d64(2 * c_lo)) + d64(cnd * cnd)) * (1 + F(1e-12))
    )
    d2_lo = d64(
        max(d64(d64(qn2 - d64(2 * c_hi)) + d64(cn_lo * cn_lo)), F(0))
        * (1 - F(1e-12))
    )
    uq = r32(sqrt64(max(d2_hi, F(0))), "u")
    if metric == "l2":
        a_hi = r32(-d2_lo, "u")
        slack = r32(
            d64(
                kappa
                * d64(
                    d64(rmax * rmax)
                    + d64(2 * d64(d64(rmax + cnd) * d64(uq + qn + cnd)))
                )
            ),
            "u",
        )
        dist_lo = sqrt32(max(-a_hi, F(0)), "d")
        gap = max(r32(dist_lo - rmax, "d"), F(0))
        reach = -r32(gap * gap, "d")
    else:
        a_hi = r32(c_hi, "u")
        slack = r32(d64(d64(kappa * d64(rmax + cnd)) * d64(qn + uq)), "u")
        reach = r32(a_hi + r32(qn * rmax, "u"), "u")
    return r32(reach + slack, "u") >= t_out


def norm2_double(v):
    """Return a double sum of squares of fp32 values (lane order does not matter at this size)."""
    s = F(0)
    for x in v:
        s = d64(s + d64(F(x) * F(x)))
    return s


def unit32(v):
    """Return v normalized in fp32 (as the build and prepare_queries do, to ~u)."""
    n = math.sqrt(sum(float(x) ** 2 for x in v))
    return [r32(float(x) / n) for x in v]


def trial(rng, metric, dim, antipodal, hard=False):
    """Return (row in range, probed) for one tight construction."""

    def g():
        return [rng.gauss(0, 1) for _ in range(dim)]

    kappa = F(1, 2**22)
    gamma_dim = d64(fp32_gamma(dim) + F(1, 2**23))
    if metric == "cos":
        q = unit32(g())
        # x near q, c = x - R q: <q, c> = <q, x> - R < 0, nearly -1 as R -> 2 cos(q, x)
        cphi = (
            rng.uniform(0.3, 0.999)
            if not antipodal
            else rng.uniform(0.995, 0.99999)
        )
        e = g()
        proj = sum(a * float(b) for a, b in zip(e, q))
        w = [a - proj * float(b) for a, b in zip(e, q)]
        nw = math.sqrt(sum(a * a for a in w))
        sphi = math.sqrt(1 - cphi * cphi)
        x = unit32([cphi * float(b) + sphi * a / nw for a, b in zip(w, q)])
        rr = (
            rng.uniform(0.5, 1.0) * 2 * cphi
            if antipodal
            else rng.uniform(0.1, 2 * cphi)
        )
        c = [r32(float(a) - rr * float(b)) for a, b in zip(x, q)]
    elif metric == "ip":
        q = [r32(v) for v in g()]
        nq = math.sqrt(sum(float(v) ** 2 for v in q))
        if hard:
            # a large center nearly orthogonal to q: fl(<q, c>) carries an error that the ru
            # steps of the bound do not cover
            e = g()
            proj = sum(a * float(b) for a, b in zip(e, q)) / (nq * nq)
            c = [r32(100.0 * (a - proj * float(b))) for a, b in zip(e, q)]
        elif antipodal:
            c = [
                r32(-rng.uniform(0.5, 3) * float(v) + 0.01 * rng.gauss(0, 1))
                for v in q
            ]
        else:
            c = [r32(v) for v in g()]
        rr = rng.uniform(0.001, 0.01) if hard else rng.uniform(0.1, 3.0)
        x = [r32(float(b) + rr * float(a) / nq) for a, b in zip(q, c)]
    else:
        q = [r32(v) for v in g()]
        c = [r32(v) for v in g()]
        t = rng.uniform(0.2, 0.8)
        x = [r32(float(a) + t * (float(b) - float(a))) for a, b in zip(q, c)]
    cq = dot32(q, c)
    qn2 = norm2_double(q)
    qn = r32(sqrt64(qn2), "u")
    cn = r32(math.sqrt(sum(float(v) ** 2 for v in c)))
    res = [r32(F(a) - F(b)) for a, b in zip(x, c)]
    rmax = r32(sqrt64(norm2_double(res)), "u")
    if metric == "cos":
        xs = sum(F(a) * F(b) for a, b in zip(x, q))
        xn = math.sqrt(sum(float(a) ** 2 for a in x))
        score = F(float(xs) / xn)  # <x, q^> / |x| (the exact level's cosine)
        radius = r32(1 - score, "u")  # the row in range: 1 - cos <= radius
        inside = 1 - score <= radius
        t_out = r32(d64(1 - F(radius)), "d")
    elif metric == "ip":
        score = sum(F(a) * F(b) for a, b in zip(x, q))
        radius = r32(score, "d")
        inside = score >= radius
        t_out = r32(d64(F(radius)), "d")  # down(t), t = r
    else:
        score = sum((F(a) - F(b)) ** 2 for a, b in zip(x, q))
        radius = r32(score, "u")
        inside = score <= radius
        t_out = r32(d64(-F(radius)), "d")  # down(t), t = -r
    probed = certified(metric, cq, qn2, qn, cn, rmax, kappa, gamma_dim, t_out)
    neg = cq < 0
    return inside, probed, neg


def main():
    """Run the sweeps."""
    rng = random.Random(20261219)
    total = 0
    for metric in ("ip", "cos", "l2"):
        for antipodal in (False, True) if metric != "l2" else (False,):
            n = viol = neg = 0
            for _ in range(1500):
                dim = rng.choice([2, 3, 8, 24, 64])
                inside, probed, isneg = trial(rng, metric, dim, antipodal)
                n += 1
                neg += isneg
                viol += inside and not probed
            tag = "near-antipodal" if antipodal else "random"
            print(
                f"{metric} ({tag}): {n} tight trials ({neg} with <q, c> < 0), "
                f"skipped lists with an in-range row: {viol}"
            )
            total += viol
    n = viol = 0
    for _ in range(1500):
        inside, probed, _ = trial(rng, "ip", 64, False, hard=True)
        n += 1
        viol += inside and not probed
    print(
        f"ip (large center orthogonal to q, dim 64): {n} tight trials, skipped lists: {viol}"
    )
    total += viol
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
