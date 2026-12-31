# The fp32 margins of the bit-plane exact level and of best-k pruning

The code is the verified code of `../verified-code.txt`.

This note derives worst-case rounding bounds for three things:
- the exact level's returned distances (`exact_kernel`);
- its fp32-with-margin decision (`exact_decide`);
- the pruning threshold of `prune_kernel`.

It then checks the code's margins against those bounds. The proofs of the general lemmas are in
`../lean/RangeVerify/FPSum.lean` and `../lean/RangeVerify/Prune.lean`. The per-dimension numeric
conditions are checked in exact rational arithmetic by `margin_check.py`, and the bounds are
cross-checked on a bit-exact CPU replica by `exact_level_check.py`.

## 0. Model and assumptions

- **Rounding model.**
  - Every IEEE binary32 operation rounded to nearest returns `fl(x op y) = (x op y)(1 + d)`, with
    `|d| <= u = 2^-24`. Binary64 uses `u64 = 2^-53`.
  - `fmaf(a, b, c)` rounds the exact `a*b + c` once.
  - Directed intrinsics (`__fadd_ru`, `__fmul_rd`, `__double2float_rd`, ...) satisfy `rd(x) <= x <= ru(x)`.
- **No overflow, and no underflow below the normal range** in the sums: the γ model holds for normal
  results.
  - Subnormal partial sums add an absolute error of at most `2^-150` per operation, i.e. about
    `(K + 5) 2^-150` in total.
  - That is far below every margin unless the scores themselves are below about `2^-120`. Gradual
    underflow is not modeled.
- **Build flags.**
  - cuVS compiles with nvcc defaults (cpp/cmake/modules/ConfigureCUDA.cmake): `--fmad=true`,
    `--ftz=false`, `--prec-div=true`, `--prec-sqrt=true`.
  - Every fp32 sum on the exact level is an explicit `fmaf`, and every code-level bound uses explicit
    directed intrinsics, so FMA contraction cannot change them.
  - Contraction can only touch the binary64 expressions (`s - g*sa`, `B - 2*e*(1 + 1e-6)`, the double
    terms of make_pair_terms). Both evaluations are covered below: one rounding, or two.
  - The non-FMA evaluation of the fp32 sums, which is not a code path, is covered too, as `-nofma`.
- **Inputs.**
  - The stored rows are the build data: fp32, or fp16 converted exactly.
  - `qn >= |q| (1 - 2^-46)` (prep_kernels.cuh: `up(sqrt(qn2))` of a binary64 sum of exact squares).
  - `xmax = max_L ru(|c_L| + R_L) >= |x| / (1 + rho)` for every row `x`. Here `R_L = ru(|fp32 rotated
    residual|)` (codes.cuh) and `|c_L| = ru(norm)` (build.cuh). `rho` is the relative error of the
    fp32 rotation, which `measure_rotation_error` bounds by about 1e-6. `margin_check.py` allows
    `rho = 2^-8`.

## 1. The exact level's fp32 sums (Lean `FPSum.warp_fma_sum_error`)

- **The tree.** Lane `l` accumulates dimensions `l, l + 32, ...` (at most `K = ceil(D / 32)` terms) with
  `s = fmaf(a_i, b_i, s)`. Then a 5-level xor butterfly runs, a balanced tree of `fl(+)`. Every term
  passes through at most `K + 5` roundings.
- **The bound.** `tree_error` (proved by induction on the tree) gives
  `|s32 - S| <= γ_{K+5} Σ|a_i b_i|`, with `γ_n = n u / (1 - n u)`. Without FMA it is `γ_{K+6}`.
- **Squared L2.** The terms are `df_i^2` with `df_i = fl(x_i - q_i)`. With `l2_sum_error` and
  `sq_rounding` this gives `|s32 - S| <= γ_{K+7} S`, where `S = Σ (x_i - q_i)^2` (`γ_{K+8}` without FMA).
- **Inside the margin.** The fp64 re-score has the same tree in binary64: `γ64_{K+5}`, or `γ64_{K+7}`
  for L2. Its returned distance is then rounded to fp32, which adds `u |d64|`.

## 2. The exact level's decision (`exact_decide`, target 2)

`g_ex = fl64(gamma_dim + 2^-22)`, with `gamma_dim = fl64(fp32_gamma(dim) + 2^-23)`.

- **Inner product.** In range is `s32 - g_ex sa32 >= r` (in binary64), out of range is `s32 + g_ex sa32 < r`.
  - Sufficient condition (D-ip):
    `g_ex sa32 - 2 u64 (|s32| + g_ex sa32) >= (γ_{K+5} + γ64_{K+5}) sa`, with
    `sa <= sa32 / (1 - γ_{K+5})` and `|s32| <= sa32 (1 + γ) / (1 - γ)`.
  - Under it, an fp32 "in" implies that both the real sum and the fp64 sum are `>= r`, and "out"
    implies both are `< r`. So the fp32 decision always equals the fp64 reference's.
- **Squared L2.** The margin is `m = g_ex + 4u`, relative to `s32`.
  - "In" needs `(1 - γ_{K+7})(1 + m)(1 - 2u64) >= 1 + γ64_{K+7}`.
  - "Out" needs `(1 + γ_{K+7})(1 - m)(1 + 2u64) <= 1 - γ64_{K+7}`.
  - These are D-l2-in and D-l2-out.
- **Cosine.** The decision is checked on the replica (section 5), not derived.

`margin_check.py` evaluates these conditions exactly for every D in 1..4096. The worst slack
(provided / needed) is at D = 1: 1.17 for IP and 1.38 for L2. From D = 64 on it is 8–31×.

## 3. The prune margin `e` (`prune_kernel`, target 1)

The code computes:

```
g   = fl64(fl64(gamma_dim + 2^-22) + 2^-21)                 // = γ_dim + 14u, then rounded
e   = fl64(g * r)                                           // squared L2 (r = the radius)
e   = 4 g                                                   // cosine
e   = fl64(fl64(g * qn) * xmax)                             // inner product
tau = rd32( fl64(B - fl64(2 e (1 + 1e-6))) )                // or one rounding if contracted
prune an entry when hi < tau
```

**What `e` must bound** (Lean `Prune.pruned_has_k_better`, hypotheses `herr`, `hmargin`): the error
`|σ - s|` of the score form of the *returned* distance of any in-range pair, plus the fp64-reference
slack `η <= e`. The theorem needs `tau + 2 e_need <= B`. `Prune.tau_margin` reduces this to
`2 e_need <= X - u64 (M + X)`, with `X` the subtracted amount and `|B| <= M`.

- **Squared L2** (units `r`).
  - An in-range pair has `S <= r (1 + 2 γ64)`.
  - Its returned distance is `s32` (decided in fp32) or `fl32(d64)` (decided in fp64).
  - So `e_need = max(γ_{K+7}, u (1 + γ64) + γ64) · r (1 + 2 γ64)`.
  - `M = r`, since `B` lies in `[t_strict, 0] = [-r, 0]` under the bound hypothesis (`prune_kernel`
    accepts at `t_strict`, the threshold without eta).
  - The code has `e = g r`, with `g >= γ_dim + 14u`.
- **Inner product** (units `Q = qn · xmax`).
  - `e_need = max(γ_{K+5}, u (1 + γ64) + γ64) Σ|q_i x_i|`, with
    `Σ|q_i x_i| <= |q| |x| <= Q (1 + rho)(1 + 2^-46)`.
  - `M = 2Q`. Under the hypothesis `B <= s <= |q||x|`; and if `B < -Q(1 + rho)`, no entry can be
    pruned, because `hi >= s >= -|q||x|`.
- **Cosine** (units 1). The returned distance is `fl32(1 - s32 / sqrt(xx32))`.
  - `s32` is the fp32 FMA sum of `q̂_i x_i`, where `q̂_i = fl32(q_i · fl32(1 / sqrt(fl64 Σ q_i^2)))`.
    So `q̂_i = (q_i / |q|)(1 + θ)(1 + δ_i)`, with `|θ| <= u + γ64_{K+6} + 4u64` and `|δ_i| <= u`.
  - `xx32 = |x|^2 (1 + ε)`, with `|ε| <= γ_{K+5}`.
  - Collecting the terms (`|C| <= 1`, Cauchy–Schwarz):
    `|s32/sqrt(xx32) - C| <= ((1+θ)(1+u)/(1-γ) - 1) + (1+θ)(u + γ(1+u))/(1-γ)`.
  - The binary64 sqrt, division and subtraction add `11 u64`, and the final fp32 rounding of a
    distance `<= 2 + o(1)` adds `2.1 u`.
  - The fp64 path's error is smaller: `2.1u + 10 γ64_{K+6}`.
  - `M = 2`, and the code has `e = 4g`.

**Result** (`margin_check.py`, every D in 1..4096, both evaluations of `B - X`):

| condition | worst slack | at D = 64 | at D = 768 | at D = 4096 |
|---|---|---|---|---|
| P-l2 (FMA sums, the code path) | 1.88 (D = 1) | 8.7 | 25.2 | 30.5 |
| P-ip | 2.49 (D = 1) | 11.1 | 26.9 | 30.8 |
| P-cos | 3.51 (D = 1) | 16.3 | 49.6 | 60.7 |
| P-l2 / P-ip / P-cos without FMA (not a code path) | 1.67 / 2.13 / 3.14 | | | |

The code's margin is valid with a factor of at least 1.88 for every dimension, and of 8–60× for
practical dimensions. It is conservative because it uses `γ_dim` where the sum's depth is only
`ceil(D/32) + 5`. Allowing a rotation error of `rho = 2^-8` costs nothing visible.

**Not a code path, noted for completeness.** D-ip without FMA at D = 1 has a slack of 0.99999 under
the conservative depth bound, because it counts 5 butterfly roundings that are in fact exact
additions of 0. The exact level uses `fmaf`, so it is not reachable.

## 4. The code-level intervals (`decide`, target 2)

Lean `Decide.interval_sound` proves that the computed `[lo, hi]` contains the true score under these
hypotheses: the bound hypothesis `|s - (A + Fy + Fx Y)| <= eps0 Fe U + slack`; `A in [a_lo, a_hi]`;
the dot-product error within `extra`; the factor rounding within `fr`; `Fe <= fz`, `U <= uq`. The only
fact about rounding it uses is `rd(x) <= x <= ru(x)`. `fx >= 0` holds by construction (codes.cuh:
`f_rescale = |r|^2 / <r, y>` with `<r, y> > 0`, else `f_error = inf`, which leaves the pair undecided).
`lo <= hi` holds for the same reason; `Prune.pruning_failure_needs_bound_failure` uses it.

The pieces that feed `extra` and `fr` are not re-derived here: the query quantization `qe`, computed
exactly in binary64; the refine level's `γ_padded f.w qn`; the fp16 level-0 factor rounding
(`load_factors0`); `make_pair_terms`' binary64 bounds with `(1 ± 1e-12)` and `1.0001` safety factors.
They are listed as hypotheses of `interval_sound`. Their binary64 arithmetic has relative slack of
1e-12 or more against `u64`-level errors.

## 5. Empirical cross-check (`exact_level_check.py`)

- **The replica.** It is bit-exact per lane:
  - `fmaf` is emulated as one correctly rounded operation (TwoSum, or an exact Fraction fallback);
  - the fp32 add and multiply use numpy float32 (IEEE, round to nearest);
  - binary64 uses Python floats, and the contracted variants use exact Fractions;
  - the references are exact rationals.
- **Inputs.** Gaussian, cancellation, wide exponent range (`2^±40`), constant rows, and rows next to
  the query, for D in {1, 2, 3, 31, 32, 33, 64, 100, 128, 768, 1536, 4096}.
- **Radii.** At the exact value, ±4 ulps around it, and at the edges of the fp32 decision region.
- **Results** for seeds 20261218 and 4242, 1,700 vectors each, × 3 metrics × FMA / no FMA:
  - largest observed `|s32 - S| / (γ_{K+5} Σ|t|)`: 0.42;
  - returned error / `e_code`: 0.17 (L2), 0.10 (IP), 0.04 (cosine);
  - cosine error / its derived bound: 0.17;
  - no fp32 decision disagreed with the fp64 reference or with the exact decision.
- **Outputs:** `exact_level_check.seed*.out`.

## 6. Other fp checks in this directory

- `radix_select_check.py`: a bit-exact replica of prune_kernel's 4×8-bit radix select, including
  the order key and its decode. 20,000 trials with duplicates, ±0, ±inf, NaN, subnormals and random
  bit patterns gave 0 mismatches against sorting. "At least k accepted entries have lower >= B" holds.
- `float_order_exhaustive.py`: all 2^32 binary32 patterns. float_order is a bijection with inverse
  float_of_order. Along the order the values are non-decreasing, with exactly one equal step
  (-0 → +0), and NaNs sit at the ends.
- `failure_prob_check.py`: a line-by-line port of failure_budget.hpp against an independent
  integration of the same tail. They agree to 1e-9 relative. `error_multiplier` returns the smallest
  eps0 on the 1e-3 grid with `δ <= p / n_levels`. The design values check out: δ(4.26, 768) = 9.29e-6,
  δ(4.26, 64) = 2.42e-6, eps0(1e-5/3, 768) = 4.479.
