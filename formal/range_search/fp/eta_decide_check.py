# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bit-exact CPU replica of a code level's decision with the eta band (search_kernels.cuh decide).

Every fp32 operation of `decide` is evaluated exactly (fp32.py) with IEEE special values (inf,
NaN, signed zeros):

  xh  = __fmul_ru(fx, dhi)                      xl  = __fmul_rd(fx, dlo)
  ehi = __fadd_ru(__fadd_ru(a_hi, fy), xh)      elo = __fadd_rd(__fadd_rd(a_lo, fy), xl)
  fr  = __fmul_ru(2^-22, __fadd_ru(|fy|, fmaxf(|xh|, |xl|)))
  hw  = ru(ru(ru(ru(eps0 fz) uq) + extra) + slack) + fr)
  est = 0.5f * (ehi + elo)
  hw not < inf: 0;  [lo, hi] = [__fsub_rd(elo, hw), __fadd_ru(ehi, hw)]
  eta rule: lo >= t_in ? (t_reject > t_in && !(hi >= t_reject) ? (est >= t_strict ? 1 : -1) : 1)
                       : (hi >= t_reject ? 0 : -1)
  rule without eta: lo >= t_in ? 1 : (hi >= t_out ? 0 : -1)

with the thresholds of quantize_queries_kernel (eta_threshold_check.thresholds_exact).

D1  at eta = 0 (+0 and -0) the eta rule with its thresholds gives the decision of the rule without
    eta with the thresholds without eta, on every input (also inf / NaN factors and terms);
D2  for eta > 0, on every input: a 1 has lo >= t_in, a -1 has !(hi >= t_reject);
D3  for eta > 0, on inputs in the code's domain (fx >= 0, dlo <= dhi, a_lo <= a_hi, finite fy,
    a_lo, a_hi, dlo, dhi, fx; eps0, fz, uq, extra, slack >= 0 or +inf): in the both-band branch
    lo, hi and est are never NaN, and lo <= hi; est is in [lo, hi] unless ehi + elo overflows
    (either decision keeps the contract there: Lean `Eta.level_sound`).

usage: python3 -I eta_decide_check.py [cases] [seed]
"""

import math
import random
import sys
from fractions import Fraction as Fr

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from eta_threshold_check import thresholds_exact  # noqa: E402
from fp32 import round32  # noqa: E402

INF = math.inf
NAN = math.nan
F32MAX = 3.4028234663852886e38


def to_f(x):
    """A round32 result (Fraction or +-inf) as a Python float."""
    return x if isinstance(x, float) else float(x)


def zero_sum_sign(a, b, mode):
    """Return the IEEE 754 zero of an exact zero sum a + b.

    Two zeros of one sign keep it; otherwise (opposite zeros, or x + -x) the
    sum is +0, or -0 when rounding down.
    """
    if a == 0 and b == 0 and math.copysign(1, a) == math.copysign(1, b):
        return a
    return -0.0 if mode == "d" else 0.0


def add(a, b, mode="n"):
    if math.isnan(a) or math.isnan(b):
        return NAN
    if math.isinf(a) or math.isinf(b):
        if math.isinf(a) and math.isinf(b) and a != b:
            return NAN
        return a if math.isinf(a) else b
    x = Fr(a) + Fr(b)
    if x == 0:
        return zero_sum_sign(a, b, mode)
    return to_f(round32(x, mode))


def mul(a, b, mode="n"):
    if math.isnan(a) or math.isnan(b):
        return NAN
    neg = (math.copysign(1, a) < 0) != (math.copysign(1, b) < 0)
    if math.isinf(a) or math.isinf(b):
        if a == 0 or b == 0:
            return NAN
        return -INF if neg else INF
    x = Fr(a) * Fr(b)
    if x == 0:
        return -0.0 if neg else 0.0
    r = to_f(round32(x, mode))
    # a product that underflows to zero keeps its sign
    return math.copysign(r, -1.0) if r == 0 and neg else r


def fmaxf(a, b):
    if math.isnan(a):
        return b
    if math.isnan(b):
        return a
    return max(a, b)


def interval(fx, fy, fz, a_lo, a_hi, uq, slack, dhi, dlo, eps0, extra):
    xh = mul(fx, dhi, "u")
    xl = mul(fx, dlo, "d")
    ehi = add(add(a_hi, fy, "u"), xh, "u")
    elo = add(add(a_lo, fy, "d"), xl, "d")
    fr = mul(2.0**-22, add(abs(fy), fmaxf(abs(xh), abs(xl)), "u"), "u")
    hw = add(
        add(add(mul(mul(eps0, fz, "u"), uq, "u"), extra, "u"), slack, "u"),
        fr,
        "u",
    )
    est = mul(0.5, add(ehi, elo, "n"), "n")
    if not (hw < INF):
        return None, est, ehi, elo
    return (add(elo, -hw, "d"), add(ehi, hw, "u")), est, ehi, elo


def ge(a, b):
    """Return a >= b in IEEE arithmetic (false with a NaN)."""
    return (not math.isnan(a)) and (not math.isnan(b)) and a >= b


def decide_eta(iv, est, t_in, t_rej, t_strict):
    if iv is None:
        return 0, False
    lo, hi = iv
    if ge(lo, t_in):
        if ge(t_rej, t_in) and t_rej != t_in and not ge(hi, t_rej):
            return (1 if ge(est, t_strict) else -1), True
        return 1, False
    if ge(hi, t_rej):
        return 0, False
    return -1, False


def decide_old(iv, t_in, t_out):
    if iv is None:
        return 0
    lo, hi = iv
    if ge(lo, t_in):
        return 1
    if ge(hi, t_out):
        return 0
    return -1


def f32(x):
    if math.isnan(x) or math.isinf(x):
        return x
    r = round32(Fr(x))
    return to_f(r)


SPECIAL = [
    0.0,
    -0.0,
    2.0**-149,
    -(2.0**-149),
    1.0,
    -1.0,
    F32MAX,
    -F32MAX,
    INF,
    -INF,
    NAN,
]


def draw(rng, domain):
    """One input of decide; `domain`: in the code's domain (see D3)."""

    def val(lo=-4.0, hi=4.0, special=0.15):
        if not domain and rng.random() < special:
            return rng.choice(SPECIAL)
        if rng.random() < 0.1:
            return f32(
                math.copysign(
                    2.0 ** rng.uniform(-140, 120), rng.choice((-1, 1))
                )
            )
        return f32(rng.uniform(lo, hi))

    def nonneg(special=0.15):
        if rng.random() < special:
            return rng.choice(
                [0.0, 2.0**-149, F32MAX, INF] if domain else SPECIAL
            )
        return f32(abs(rng.uniform(0, 0.5)))

    fx = abs(val()) if domain else val()
    fy = val()
    a = sorted([val(), val()]) if domain else [val(), val()]
    d = (
        sorted([val(-64, 64), val(-64, 64)])
        if domain
        else [val(-64, 64), val(-64, 64)]
    )
    return dict(
        fx=fx,
        fy=fy,
        fz=nonneg(),
        a_lo=a[0],
        a_hi=a[1],
        uq=nonneg(),
        slack=nonneg(0.05),
        dhi=d[1],
        dlo=d[0],
        eps0=nonneg(0.05),
        extra=nonneg(0.05),
    )


def radius_for(metric, t):
    """A float radius whose score threshold is near t."""
    if metric == "ip":
        return f32(t)
    if metric == "l2":
        return f32(-t)
    return f32(1.0 - t)


def main():
    cases = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    rng = random.Random(int(sys.argv[2]) if len(sys.argv) > 2 else 20261230)
    d1 = d2 = d3 = 0
    both = est_out = n0 = n1 = 0
    for i in range(cases):
        domain = i % 2 == 0
        x = draw(rng, domain)
        iv, est, ehi, elo = interval(**x)
        lo, hi = iv if iv is not None else (0.0, 0.0)
        finite_iv = iv is not None and all(math.isfinite(v) for v in iv)
        for metric in ("ip", "cosine", "l2"):
            # thresholds near the interval: its midpoint, an end, or anywhere
            if finite_iv and rng.random() < 0.7:
                t = rng.choice(
                    [
                        0.5 * lo + 0.5 * hi,
                        lo,
                        hi,
                        lo + (hi - lo) * rng.random(),
                    ]
                )
            else:
                t = rng.uniform(-4, 4)
            r = radius_for(metric, t)
            if not math.isfinite(r):
                continue
            # eta = 0 and -0: the rule without eta
            p_in, p_out, _ = thresholds_exact(metric, r, 0.0, "prev")
            for z in (0.0, -0.0):
                c_in, c_rej, _ = thresholds_exact(metric, r, z, "code")
                if math.isinf(to_f(c_in)) or math.isinf(to_f(c_rej)):
                    continue
                strict = to_f(c_in)  # up(t) = t_in at eta 0
                dn, _ = decide_eta(iv, est, to_f(c_in), to_f(c_rej), strict)
                do = decide_old(iv, to_f(p_in), to_f(p_out))
                n0 += 1
                d1 += dn != do
            # eta > 0: around the interval's width, and random
            w = (hi - lo) if finite_iv else 1.0
            for eta in (
                f32(abs(w)),
                f32(abs(w) * rng.random()),
                f32(2.0 ** rng.uniform(-30, 2)),
            ):
                if not (0 < eta < INF):
                    continue
                t_in, t_rej, _ = thresholds_exact(metric, r, eta, "code")
                t_s, _, _ = thresholds_exact(metric, r, 0.0, "code")
                t_in, t_rej, t_s = to_f(t_in), to_f(t_rej), to_f(t_s)
                if math.isinf(t_in) or math.isinf(t_rej):
                    continue
                d, band = decide_eta(iv, est, t_in, t_rej, t_s)
                n1 += 1
                if d == 1 and not ge(iv[0], t_in):
                    d2 += 1
                if d == -1 and iv is not None and ge(iv[1], t_rej):
                    d2 += 1
                if band:
                    both += 1
                    if domain:
                        if (
                            math.isnan(iv[0])
                            or math.isnan(iv[1])
                            or math.isnan(est)
                        ):
                            d3 += 1
                        elif not iv[0] <= iv[1]:
                            d3 += 1
                        elif not (iv[0] <= est <= iv[1]):
                            if math.isfinite(add(ehi, elo, "n")):
                                d3 += 1
                            else:
                                est_out += 1
    print(
        f"{cases} inputs (half in the code's domain), {n0} eta = 0 and {n1} eta > 0 decisions"
    )
    print(f"  D1 eta = 0 rule = the rule without eta: {d1} failures")
    print(
        f"  D2 a 1 has lo >= t_in, a -1 has !(hi >= t_reject): {d2} failures"
    )
    print(
        f"  D3 both-band branch taken {both} times; NaN, lo > hi or est outside [lo, hi] "
        f"without overflow: {d3} failures; est outside after an overflow of ehi + elo: {est_out}"
    )
    ok = d1 == 0 and d2 == 0 and d3 == 0 and both > 0
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
