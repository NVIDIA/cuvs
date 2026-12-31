# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check of the eta band's decision thresholds (prep_kernels.cuh, quantize_queries_kernel).

Transcribed, per metric, for a float radius r and the double eta (a float, checked finite and
>= 0 by search.cuh check_search_inputs):

  t        = l2 ? -(double) r : cosine ? 1.0 - (double) r : r          (binary64, nearest)
  t_up     = cosine ? __dsub_ru(1.0, r) : t     t_dn = cosine ? __dsub_rd(1.0, r) : t
  t_strict = up(t)     t_out = down(t)           (up / down: __double2float_ru / _rd)
  code:      t_in = eta > 0 ? up(__dsub_ru(t_up, eta)) : up(t - eta)
             t_reject = eta > 0 ? down(__dadd_rd(t_dn, eta)) : down(t + eta)
  previous:  t_in = up(t - eta), t_reject = down(t + eta)        (the code before the ET-1 fix)
  no eta:    l2: t_in = t_out = -r; ip: t_in = t_out = r; cosine: up(1 - r), down(1 - r)

The real threshold is T = -r, r or 1 - r (exact). A lower bound lo (a float) is in when
lo >= t_in, so "every in has lo >= T - eta" holds iff t_in >= T - eta; an upper bound hi (a float)
is out when hi < t_reject, so "every out has hi < T + eta" holds iff the float before t_reject
is below T + eta.

Part 1, exhaustive over all 2^32 float radius patterns, the three metrics, eta = +0 and -0, with
numpy: binary64 operations are the hardware's (nearest), conversions are rounded to nearest and
then stepped with nextafter, and every comparison with T is exact (1 - r as a binary64 sum plus
its exact two-sum error):
  E1  the code's four thresholds are bit-identical to the previous code's (NaN radii: NaN in both);
  E2  they equal the thresholds without eta (as values; bit differences only for a zero's sign);
  E3  t_in = t_strict >= T, and the float before t_reject = t_out is below T, for every radius
      whose T is finite: the eta = 0 rule is sound for every float lo and hi, except exactly the
      cosine radii -2^-53 <= r < 0, r <= -2^53 and r > 2^53 (FINDINGS ET-2, all outside the
      cosine distance's range [0, 2]), where fl(1 - r) rounds onto a float below 1 - r;
  E4  a finite radius gives four finite thresholds;
  E5  the eta check accepts exactly +0, -0 and the positive finite floats (all 2^32 patterns).
Part 2, exact rational arithmetic (fp32.py), adversarial and random (r, eta) with eta > 0:
  F1  the code: t_in >= T - eta and t_reject <= T + eta, exactly (Lean `Eta.thresholds_inward`);
      where |T| + eta <= FLT_MAX, the slack s = (t_in - (T - eta)) + ((T + eta) - t_reject) is at
      most (2^-22 + 2^-49)(|T| + eta) + 2^-148, so t_reject - t_in >= 2 eta minus that bound
      (Lean `Eta.decides_within_rounded_band`). Derivation: with y = RU64(t_up - eta),
      t_in - (T - eta) = (up(y) - y) + (y - (t_up - eta)) + (t_up - T), at most
      2^-23 |y| + 2^-149, 2^-52 |t_up - eta| and 2^-52 |T|; with |y| <= (|T| + eta)(1 + 2^-51) the
      sum is at most (2^-23 + 2^-50)(|T| + eta) + 2^-149, and the same holds for t_reject;
  F2  the previous code: the cases where t_in < T - eta, with the deficit at most 2^-51 (|T| + eta)
      (FINDINGS ET-1), and its t_reject sound for every float hi;
  F3  a threshold is infinite only at the float range's edge and on the sound side (t_in = +inf
      where T - eta >= FLT_MAX (1 - 2^-50), t_reject = -inf where T + eta <= -FLT_MAX (1 - 2^-50));
      for an infinite radius t -+ eta = t (every eta).

usage: python3 -I eta_threshold_check.py [--quick] [--workers N]
  (--quick: 2^20 radius patterns in part 1; N worker processes for part 1, default 8)
"""

import concurrent.futures
import math
import random
import sys
from fractions import Fraction as Fr

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fp32 import round32, round64  # noqa: E402

F32MAX = float(np.finfo(np.float32).max)


# ---------------------------------------------------------------------------------------------
# part 1: numpy, every float radius
# ---------------------------------------------------------------------------------------------


def up32(d):
    """__double2float_ru on a float64 array (nearest, then one step up if below)."""
    with np.errstate(over="ignore", invalid="ignore"):
        f = d.astype(np.float32)
        m = f.astype(np.float64) < d
    f[m] = np.nextafter(f[m], np.float32(np.inf))
    return f


def down32(d):
    """__double2float_rd on a float64 array."""
    with np.errstate(over="ignore", invalid="ignore"):
        f = d.astype(np.float32)
        m = f.astype(np.float64) > d
    f[m] = np.nextafter(f[m], np.float32(-np.inf))
    return f


def two_sum(a, b):
    """Return s = fl(a + b) and the exact error e (a + b = s + e), elementwise."""
    s = a + b
    bb = s - a
    e = (a - (s - bb)) + (b - bb)
    return s, e


def dir_sub(a, b, up):
    """__dsub_ru / __dsub_rd: a - b rounded up / down in binary64 (exact via two-sum)."""
    s, e = two_sum(a, -b)
    if up:
        m = e > 0
        s[m] = np.nextafter(s[m], np.inf)
    else:
        m = e < 0
        s[m] = np.nextafter(s[m], -np.inf)
    return s


def bits(f):
    return f.view(np.uint32)


def part1_chunk(args):
    """E1-E4 on the radius patterns start, start + step, ... (count of them); partial counts."""
    start, count, step = args
    fails = {k: 0 for k in ("E1", "E2", "E3", "E4")}
    zero_sign = 0
    nan_r = 0
    e3_cos_outside = 0
    e3_neg = [math.inf, -math.inf]
    e3_pos_min = [math.inf]
    checked = {"ip": 0, "cosine": 0, "l2": 0}
    pat = np.arange(start, start + count * step, step, dtype=np.uint64).astype(
        np.uint32
    )
    r32 = pat.view(np.float32)
    r = r32.astype(np.float64)
    isnan = np.isnan(r)
    finite_r = np.isfinite(r)
    nan_r += int(isnan.sum())
    for metric in ("ip", "cosine", "l2"):
        if metric == "l2":
            t = -r
            T_hi, T_lo = t, np.zeros_like(t)  # T = t exactly
            pre_in = (-r32).astype(np.float32)
            pre_out = pre_in
            t_up = t_dn = t
        elif metric == "ip":
            t = r.copy()
            T_hi, T_lo = t, np.zeros_like(t)
            pre_in = r32.copy()
            pre_out = r32.copy()
            t_up = t_dn = t
        else:
            one = np.ones_like(r)
            with np.errstate(invalid="ignore", over="ignore"):
                t, err = two_sum(one, -r)  # 1 - r = t + err exactly
                T_hi, T_lo = t, err
                t_up = dir_sub(one, r, True)
                t_dn = dir_sub(one, r, False)
            pre_in = up32(t)
            pre_out = down32(t)
        with np.errstate(invalid="ignore", over="ignore"):
            strict = up32(t)
            out = down32(t)
            for eta in (0.0, -0.0):
                e = np.float64(eta)
                # the previous code
                prev_in = up32(t - e)
                prev_rej = down32(t + e)
                # the code: eta > 0 is false for both zeros
                if e > 0:
                    code_in = up32(dir_sub(t_up, np.full_like(t, e), True))
                    code_rej = down32(
                        -dir_sub(-t_dn, np.full_like(t, e), True)
                    )
                else:
                    code_in = up32(t - e)
                    code_rej = down32(t + e)
                # E1: bit-identical to the previous code (NaN radii: NaN in both)
                same = (bits(code_in) == bits(prev_in)) & (
                    bits(code_rej) == bits(prev_rej)
                )
                both_nan = np.isnan(code_in) & np.isnan(prev_in)
                fails["E1"] += int((~same & ~both_nan).sum())
                # E2: the values of the rule without eta
                ok_in = (code_in == pre_in) | (
                    np.isnan(code_in) & np.isnan(pre_in)
                )
                ok_out = (code_rej == pre_out) | (
                    np.isnan(code_rej) & np.isnan(pre_out)
                )
                ok_s = (strict == pre_in) | (
                    np.isnan(strict) & np.isnan(pre_in)
                )
                ok_o = (out == pre_out) | (np.isnan(out) & np.isnan(pre_out))
                fails["E2"] += int((~(ok_in & ok_out & ok_s & ok_o)).sum())
                for a, b in ((code_in, pre_in), (code_rej, pre_out)):
                    zero_sign += int(
                        ((a == b) & (bits(a) != bits(b)) & ~np.isnan(a)).sum()
                    )
                # E3: soundness for every float lo and hi, exactly (T = T_hi + T_lo)
                fin = np.isfinite(T_hi)
                ci = code_in.astype(np.float64)
                # code_in >= T  <=>  code_in - T_hi >= T_lo (the difference is exact: both
                # are within a float ulp of each other)
                d_in = ci - T_hi
                bad_in = fin & ~(d_in >= T_lo)
                prev = np.nextafter(code_rej, np.float32(-np.inf)).astype(
                    np.float64
                )
                d_out = prev - T_hi
                bad_out = fin & ~(d_out < T_lo)
                bad = bad_in | bad_out
                if metric == "cosine":
                    # ET-2: the radii where fl(1 - r) rounds onto a float below 1 - r, all outside
                    # the cosine distance's range [0, 2]: -2^-53 <= r < 0 (1 - r rounds to 1),
                    # r <= -2^53 and r > 2^53. Exactly these fail (t_in = t_strict below 1 - r);
                    # every other radius must pass
                    outside = np.isfinite(r) & (
                        ((r < 0) & (r >= -(2.0**-53)))
                        | (r <= -(2.0**53))
                        | (r > 2.0**53)
                    )
                    e3_cos_outside += int((bad & outside).sum())
                    # each of them does fail
                    fails["E3"] += int((outside & ~bad_in).sum())
                    neg = bad & (r < 0)
                    if neg.any():
                        e3_neg[0] = min(e3_neg[0], float(r[neg].min()))
                        e3_neg[1] = max(e3_neg[1], float(r[neg].max()))
                    pos = bad & (r >= 0)
                    if pos.any():
                        e3_pos_min[0] = min(e3_pos_min[0], float(r[pos].min()))
                    bad = bad & ~outside
                fails["E3"] += int(bad.sum())
                # E4: finite radius -> finite thresholds
                allfin = (
                    np.isfinite(code_in)
                    & np.isfinite(code_rej)
                    & np.isfinite(strict)
                    & np.isfinite(out)
                )
                fails["E4"] += int((finite_r & ~allfin).sum())
        checked[metric] += len(r)
    return (
        fails,
        checked,
        zero_sign,
        nan_r,
        e3_cos_outside,
        e3_neg,
        e3_pos_min[0],
    )


def part1(n_patterns, workers):
    """E1-E4 over n_patterns radius patterns (all 2^32 by default), E5 over all eta patterns."""
    ch = 1 << 20  # small chunks: the arrays are reused instead of mapped anew
    step = max(1, (1 << 32) // n_patterns)
    jobs = [
        (s0, min(ch, ((1 << 32) - s0 + step - 1) // step), step)
        for s0 in range(0, 1 << 32, ch * step)
    ]
    fails = {k: 0 for k in ("E1", "E2", "E3", "E4", "E5")}
    checked = {"ip": 0, "cosine": 0, "l2": 0}
    zero_sign = nan_r = e3_cos_outside = 0
    e3_neg = [math.inf, -math.inf]
    e3_pos = math.inf
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
        for f, c, z, nn, co, neg, pos in ex.map(
            part1_chunk, jobs, chunksize=4
        ):
            for k in f:
                fails[k] += f[k]
            for k in c:
                checked[k] += c[k]
            zero_sign += z
            nan_r += nn
            e3_cos_outside += co
            e3_neg = [min(e3_neg[0], neg[0]), max(e3_neg[1], neg[1])]
            e3_pos = min(e3_pos, pos)
    # E5: the eta check, std::isfinite(eta) && eta >= 0, over every eta pattern
    accepted = 0
    for start in range(0, 1 << 32, 1 << 20):
        e = np.arange(start, start + (1 << 20), dtype=np.uint32).view(
            np.float32
        )
        with np.errstate(invalid="ignore"):
            acc = np.isfinite(e) & (e >= 0)
        accepted += int(acc.sum())
        pos = e[acc]
        if not (np.all(pos >= 0) and np.all(np.isfinite(pos))):
            fails["E5"] += 1
    expected = 0x7F7FFFFF + 2  # the positive finite floats, +0 and -0
    if accepted != expected:
        fails["E5"] += 1
    e3 = (e3_cos_outside, e3_neg, e3_pos)
    return fails, checked, zero_sign, nan_r, accepted, e3


# ---------------------------------------------------------------------------------------------
# part 2: exact rationals
# ---------------------------------------------------------------------------------------------


def f32(x):
    return float(np.float32(x))


def thresholds_exact(metric, r, eta, version):
    """Return (t_in, t_reject, T) as Fractions, for a finite radius r and eta >= 0.

    version "code" (with the ET-1 fix) or "prev" (the code before it).
    """
    R, E = Fr(r), Fr(eta)
    if metric == "l2":
        T = -R
        t = t_up = t_dn = T
    elif metric == "ip":
        T = R
        t = t_up = t_dn = T
    else:
        T = 1 - R
        t = round64(T)
        t_up = round64(T, "u")
        t_dn = round64(T, "d")
    if version == "code" and eta > 0:
        t_in = round32(round64(t_up - E, "u"), "u")
        t_rej = round32(round64(t_dn + E, "d"), "d")
    else:
        t_in = round32(round64(t - E), "u")
        t_rej = round32(round64(t + E), "d")
    return t_in, t_rej, T


def prev_float(x):
    """The float before the float x (a Fraction or +-inf), as a Fraction or -inf."""
    f = np.float32(float(x))
    with np.errstate(over="ignore"):
        p = float(np.nextafter(f, np.float32(-np.inf)))
    return p if math.isinf(p) else Fr(p)


def radii_set(rng):
    rs = [
        0.0,
        -0.0,
        1e-30,
        -1e-30,
        2.0**-100,
        2.0**-60,
        2.0**-48 - 2.0**-60,
        2.0**-30,
        1e-10,
    ]
    rs += [
        2.0**-149,
        2.0**-126,
        1e-3,
        0.005,
        0.25,
        0.5,
        0.56,
        0.6345,
        1.0 - 2.0**-24,
        1.0,
    ]
    rs += [
        1.0 + 2.0**-23,
        1.5,
        2.0,
        3.0,
        2.0**24,
        2.0**53,
        2.0**60 + 2.0**37,
        F32MAX,
        -F32MAX,
    ]
    rs += [-1.0, -0.5, -(2.0**-100)]
    # cosine cases of ET-1: a deficit of 2^-52 (|t| + eta), and |t| and eta only 2^7 apart
    rs += [-(2.0**-52 + 2.0**-53 - 2.0**-75), 2.0**-31 - 2.0**-55]
    for _ in range(400):
        rs.append(f32(rng.uniform(-2, 2)))
        rs.append(
            f32(
                math.copysign(
                    2.0 ** rng.uniform(-149, 127), rng.choice((-1, 1))
                )
            )
        )
    return [x for x in rs if math.isfinite(f32(x))]


def etas_set(rng, r):
    es = [
        2.0**-149,
        2.0**-126,
        1e-6,
        1e-3,
        0.005,
        2.0**-24 - 2.0**-48,
        0.01,
        0.5,
        1.0,
        2.0,
    ]
    es += [2.0**30, 2.0**100, F32MAX, 2.0**-53 + 2.0**-76, 2.0**-7 - 2.0**-31]
    a = abs(f32(r))
    if a > 0:
        es += [
            a,
            float(np.nextafter(np.float32(a), np.float32(np.inf))),
            a * 0.5,
            a * 2,
        ]
    es += [f32(2.0 ** rng.uniform(-149, 127)) for _ in range(6)]
    return [f32(e) for e in es if 0 < f32(e) < math.inf]


def inf_justified(t_in, t_rej, T, E):
    """Check that an infinite threshold is at the float range's edge, on the sound side.

    t_in = +inf where T - eta >= FLT_MAX (1 - 2^-50), t_reject = -inf where
    T + eta <= -FLT_MAX (1 - 2^-50).
    """
    edge = Fr(F32MAX) * (1 - Fr(1, 2**50))
    ok = True
    if t_in in (math.inf, -math.inf):
        ok = ok and t_in == math.inf and T - E >= edge
    if t_rej in (math.inf, -math.inf):
        ok = ok and t_rej == -math.inf and T + E <= -edge
    return ok


def part2(rng):
    """F1-F3 on adversarial and random (radius, eta) pairs."""
    fails = {"F1": 0, "F2_out": 0, "F3": 0}
    prev_in_bad, worst_deficit, worst_slack, n, n_inf, n_sat = (
        0,
        0.0,
        0.0,
        0,
        0,
        0,
    )
    examples = []
    for metric in ("ip", "cosine", "l2"):
        for r in radii_set(rng):
            for eta in etas_set(rng, r):
                n += 1
                E = Fr(eta)
                t_in, t_rej, T = thresholds_exact(metric, r, eta, "code")
                p_in, p_rej, _ = thresholds_exact(metric, r, eta, "prev")
                if any(
                    x in (math.inf, -math.inf)
                    for x in (t_in, t_rej, p_in, p_rej)
                ):
                    n_inf += 1
                    if not (inf_justified(t_in, t_rej, T, E)):
                        fails["F3"] += 1
                    continue
                if not (t_in >= T - E and t_rej <= T + E):
                    fails["F1"] += 1
                slack = (t_in - (T - E)) + ((T + E) - t_rej)
                bound = (Fr(1, 2**22) + Fr(1, 2**49)) * (abs(T) + E) + Fr(
                    1, 2**148
                )
                if abs(T) + E <= Fr(F32MAX):
                    if slack > bound:
                        fails["F1"] += 1
                    worst_slack = max(worst_slack, float(slack / bound))
                else:
                    n_sat += 1  # T - eta or T + eta past the float range: saturated, still inward
                # the previous code
                if p_in < T - E:
                    prev_in_bad += 1
                    deficit = (T - E) - p_in
                    worst_deficit = max(
                        worst_deficit, float(deficit / (abs(T) + E))
                    )
                    if len(examples) < 4:
                        examples.append(
                            (metric, r, eta, float(p_in), float(deficit))
                        )
                if not prev_float(p_rej) < T + E:
                    fails["F2_out"] += 1
    # F3, non-finite radii: inf - eta, -inf + eta and NaN stay as they are in every rounding
    for r in (math.inf, -math.inf):
        for eta in (2.0**-149, 1.0, F32MAX):
            for metric in ("ip", "cosine", "l2"):
                t = (
                    -r
                    if metric == "l2"
                    else (1.0 - r if metric == "cosine" else r)
                )
                if not (t - eta == t and t + eta == t):
                    fails["F3"] += 1
    return (
        fails,
        n,
        prev_in_bad,
        worst_deficit,
        worst_slack,
        examples,
        n_inf,
        n_sat,
    )


def main():
    quick = "--quick" in sys.argv[1:]
    workers = 8
    if "--workers" in sys.argv[1:]:
        workers = int(sys.argv[sys.argv.index("--workers") + 1])
    n_patterns = 1 << 20 if quick else 1 << 32
    fails1, checked, zero_sign, nan_r, accepted, e3 = part1(
        n_patterns, workers
    )
    print(
        f"part 1: {n_patterns} radius patterns x 3 metrics x eta in {{+0, -0}} "
        f"({checked}); NaN radius patterns {nan_r}"
    )
    for k in ("E1", "E2", "E3", "E4"):
        print(f"  {k}: {fails1[k]} failures")
    print(f"  E2: bit differences that are only a zero's sign: {zero_sign}")
    print(
        f"  E3, ET-2: exactly the cosine radii -2^-53 <= r < 0, r <= -2^53 and r > 2^53 have "
        f"t_strict = t_in < 1 - r: {e3[0]} (radius, eta) cases, negative r in "
        f"[{e3[1][0]!r}, {e3[1][1]!r}], positive r from {e3[2]!r}"
    )
    print(
        f"  E5: the eta check accepts {accepted} of 2^32 patterns, {fails1['E5']} failures"
    )
    rng = random.Random(20261230)
    fails2, n, prev_bad, worst_def, worst_slack, ex, n_inf, n_sat = part2(rng)
    print(
        f"part 2: {n} (metric, radius, eta) cases, exact rationals ({n_inf} with an infinite "
        f"threshold, {n_sat} with |T| + eta past the float range)"
    )
    print(
        f"  F1 (code inward; slack within the bound where |T| + eta <= FLT_MAX): "
        f"{fails2['F1']} failures; largest slack / bound {worst_slack:.4f}"
    )
    print(
        f"  F2 previous code: t_in < T - eta in {prev_bad} cases (ET-1), largest deficit "
        f"{worst_def:.3e} x (|T| + eta) (bound 2^-51 = {2.0**-51:.3e}); "
        f"t_reject unsound for a float hi: {fails2['F2_out']}"
    )
    for m, r, e, pi, x in ex:
        print(
            f"    e.g. {m} r={r!r} eta={e!r}: previous t_in={pi!r}, below T - eta by {x!r}"
        )
    print(
        f"  F3 (finite thresholds, non-finite radii): {fails2['F3']} failures"
    )
    bad = sum(fails1.values()) + fails2["F1"] + fails2["F2_out"] + fails2["F3"]
    bad += 0 if worst_def <= 2.0**-51 else 1
    print("RESULT:", "PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
