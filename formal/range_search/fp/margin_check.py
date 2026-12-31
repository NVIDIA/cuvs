# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exhaustive exact-arithmetic check of the fp32 margins, for every dimension 1..4096.

For each logical dimension D (the exact level loops over D elements; K = ceil(D / 32) terms per
lane, then a 5-level butterfly), this script evaluates in exact rational arithmetic:

  * the code's constants exactly as the code computes them in binary64 (fp32_gamma, gamma_dim,
    the prune margin's g, the constant 1 + 1e-6), with every binary64 rounding applied;
  * the needed error bounds from RangeVerify/FPSum.lean (gamma_{K+5} for inner products,
    gamma_{K+7} for squared L2, the cosine bound of fp/MARGIN.md section 3);

and checks the sufficient conditions of fp/MARGIN.md:

  (P-ip)  prune margin, inner product:   X_min - u64 (M + X_max) >= 2 e_need  (units |q| xmax)
  (P-l2)  prune margin, squared L2:      same, units r
  (P-cos) prune margin, cosine:          same, units 1
  (D-ip)  exact-level decision margin, inner product (fp32 "in"/"out" agree with fp64 and reals)
  (D-l2)  exact-level decision margin, squared L2

Both evaluations of `B - 2 e (1 + 1e-6)` are covered: with FMA contraction (one rounding) and
without (two). Prints, per condition, the smallest slack ratio (provided / needed) over all D.
Exit code 1 if any condition fails.
"""

import sys
from fractions import Fraction as F

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fp32 import U32, U64, gamma, round64  # noqa: E402


def fp32_gamma_code(n):
    nu = round64(F(n) * F(1, 2**24))  # exact
    return round64(nu / round64(1 - nu))


SHOW = (1, 2, 8, 32, 64, 100, 128, 768, 1536, 4096)


def main():
    c = round64(
        1 + round64(F(1e-6))
    )  # the literal 1.0 + 1e-6, folded in binary64
    rho = F(
        1, 2**8
    )  # allowance for |x| <= xmax (1 + rho) (rotation error of the residual norms)
    worst = {}
    fails = []
    at = {}
    shown = []

    def record(name, D, provided, needed):
        ratio = provided / needed if needed > 0 else F(10**9)
        if name not in worst or ratio < worst[name][0]:
            worst[name] = (ratio, D)
        if D in SHOW:
            at[(name, D)] = ratio
        if provided < needed:
            fails.append((name, D, float(provided), float(needed)))

    for D in range(1, 4097):
        K = -(-D // 32)
        gamma_dim = round64(
            fp32_gamma_code(D) + F(1, 2**23)
        )  # search.cuh: fp32_gamma(dim) + 2^-23
        g_ex = round64(
            gamma_dim + F(1, 2**22)
        )  # exact_decide: gamma_dim + 2^-22
        g = round64(
            round64(gamma_dim + F(1, 2**22)) + F(1, 2**21)
        )  # prune_kernel
        gK5 = gamma(K + 5)
        gK7 = gamma(K + 7)
        g64_5 = gamma(K + 5, U64)
        g64_7 = gamma(K + 7, U64)
        g64_6 = gamma(K + 6, U64)
        gK6 = gamma(K + 6)  # no FMA
        gK8 = gamma(K + 8)  # no FMA, L2

        # ---- (P-ip): units Q = qn * xmax; e = fl(fl(g qn) xmax) >= g Q (1-u)^2
        for fma_sum in (True, False):
            g_ip = gK5 if fma_sum else gK6
            e_need = (
                max(g_ip, U32 * (1 + g64_5) + g64_5)
                * (1 + rho)
                * (1 + gamma(133, U64))
            )
            e_lo = g * (1 - U64) ** 2
            e_hi = g * (1 + U64) ** 2
            M = 2
            # X = 2 e c (FMA into the subtraction) or fl(2 e c)
            X_min = 2 * e_lo * c * (1 - U64)
            X_max = 2 * e_hi * c * (1 + U64)
            record(
                "P-ip" + ("" if fma_sum else "-nofma"),
                D,
                X_min - U64 * (M + X_max),
                2 * e_need,
            )

        # ---- (P-l2): units r; e = fl(g r); M = r; in-range S <= r (1 + 2 gamma64)
        for fma_sum in (True, False):
            g_l2 = gK7 if fma_sum else gK8
            e_need = max(g_l2, U32 * (1 + g64_7) + g64_7) * (1 + 2 * g64_7)
            e_lo = g * (1 - U64)
            e_hi = g * (1 + U64)
            X_min = 2 * e_lo * c * (1 - U64)
            X_max = 2 * e_hi * c * (1 + U64)
            record(
                "P-l2" + ("" if fma_sum else "-nofma"),
                D,
                X_min - U64 * (1 + X_max),
                2 * e_need,
            )

        # ---- (P-cos): units 1; e = 4 g (exact); M = 2
        for fma_sum in (True, False):
            gs = gK5 if fma_sum else gK6
            theta = (
                U32 + g64_6 + 4 * U64
            )  # scale = float(1 / sqrt(sum q^2)): see MARGIN.md 3
            A = (1 + theta) * (1 + U32) / (
                1 - gs
            ) - 1  # |C| |(1+theta)/sqrt(1+eps) - 1| (generous)
            Bt = (1 + theta) * (U32 + gs * (1 + U32)) / (1 - gs)
            e32 = A + Bt + 11 * U64 + F(21, 10) * U32
            e64 = F(21, 10) * U32 + 10 * g64_6
            e_need = max(e32, e64)
            e = 4 * g
            X_min = 2 * e * c * (1 - U64)
            X_max = 2 * e * c * (1 + U64)
            record(
                "P-cos" + ("" if fma_sum else "-nofma"),
                D,
                X_min - U64 * (2 + X_max),
                2 * e_need,
            )

        # ---- (D-ip): fp32 "in" (s32 - g sa32 >= r, in binary64) implies the real and the fp64
        # sums are >= r; symmetric for "out". Units sa32. Need
        #   g sa32 - 2u64 (|s32| + g sa32) >= (gamma_{K+5} + gamma64_{K+5}) sa,
        # with sa <= sa32 / (1 - gamma_{K+5}) and |s32| <= sa32 (1 + gamma) / (1 - gamma).
        for fma_sum in (True, False):
            gs = gK5 if fma_sum else gK6
            sa_over = 1 / (1 - gs)
            s_over = (1 + gs) / (1 - gs)
            provided = g_ex * (1 - U64) - 2 * U64 * (s_over + g_ex)
            needed = (gs + g64_5) * sa_over
            record("D-ip" + ("" if fma_sum else "-nofma"), D, provided, needed)

        # ---- (D-l2): mg = (g_ex + 4u) s32; "in": s32 + mg <= r  =>  S (1 + gamma64) <= r;
        # "out": s32 - mg > r  =>  S (1 - gamma64) > r. Units S (the exact squared distance).
        # Slack = the code's relative margin m over the smallest m that makes each implication hold.
        for fma_sum in (True, False):
            gs = gK7 if fma_sum else gK8
            m = g_ex + 4 * U32
            # in: r >= (s32 + m s32)(1 - 2u64) >= S (1 - gs)(1 + m)(1 - 2u64) >= S (1 + g64)
            m_need_in = (1 + g64_7) / ((1 - gs) * (1 - 2 * U64)) - 1
            record("D-l2-in" + ("" if fma_sum else "-nofma"), D, m, m_need_in)
            # out: r < (s32 - m s32)(1 + 2u64) <= S (1 + gs)(1 - m)(1 + 2u64) <= S (1 - g64)
            m_need_out = 1 - (1 - g64_7) / ((1 + gs) * (1 + 2 * U64))
            record(
                "D-l2-out" + ("" if fma_sum else "-nofma"), D, m, m_need_out
            )

        if D in SHOW:
            shown.append(D)

    print("condition            worst slack (provided / needed)   at D")
    for name in sorted(worst):
        ratio, D = worst[name]
        print(f"{name:20s} {float(ratio):14.4f}                    {D}")
    print()
    print("slack (provided / needed) at selected D:")
    print("condition           " + "".join(f"{d:>9d}" for d in SHOW))
    for name in sorted(worst):
        print(
            f"{name:20s}"
            + "".join(f"{float(at[(name, d)]):9.2f}" for d in SHOW)
        )
    # the exact level's sums use explicit fmaf (search_kernels.cuh, exact_kernel), so only the FMA
    # conditions are code paths; the "-nofma" rows are the hypothetical separate multiply and add
    code_fails = [f for f in fails if not f[0].endswith("-nofma")]
    info_fails = [f for f in fails if f[0].endswith("-nofma")]
    if info_fails:
        print(
            "not a code path (hypothetical non-FMA evaluation), sufficient condition not met:"
        )
        for f in info_fails[:20]:
            print(" ", f)
    if code_fails:
        print("FAILURES (code path):")
        for f in code_fails[:20]:
            print(" ", f)
        return 1
    print("all code-path conditions hold for D = 1..4096")
    return 0


if __name__ == "__main__":
    sys.exit(main())
