-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib

/-!
# Target 2: three-way decisions, multi-level consistency and the failure budget

## 2a. One code level (`decide`, cpp/src/neighbors/ivf_rabitq/bitplane/search_kernels.cuh)

The kernel computes, with directed rounding (`ru` rounds up, `rd` rounds down; the only property
used is `rd x ≤ x ≤ ru x`):

    xh  = ru(fx * dhi)           xl  = rd(fx * dlo)
    ehi = ru(ru(a_hi + fy) + xh) elo = rd(rd(a_lo + fy) + xl)
    hw  = ru(ru(ru(ru(ru(eps0 * fz) * uq) + extra) + slack) + fr)
    lo  = rd(elo - hw)           hi  = ru(ehi + hw)
    in  if lo ≥ t_in;  undecided if hi ≥ t_out;  out otherwise.

This is the rule at `eta = 0` (`range_search_params::eta`): the code compares `hi` with
`t_reject`, which then equals `t_out`, and its both-band branch cannot fire. With `eta > 0` a
pair in both bands is decided by the level's estimate; `RangeVerify/Eta.lean` models that rule and
shows it equals this one when `t_reject ≤ t_in` (`Eta.zero_same_rule`).

Hypotheses (the estimator model; the probabilistic part is `hest`):
* `hA`    : the per-(query, list) term `A` lies in `[a_lo, a_hi]` (make_pair_terms);
* `hfx`   : `fx ≥ 0` (codes.cuh: f_rescale = |r|^2 / <r, y> with <r, y> > 0, or 0 with f_error = ∞);
* `hY`    : the level's dot product bounds: `fx * dlo - xe ≤ fx * Y ≤ fx * dhi + xe`, where `Y` is
            the exact `<y, P q>` and `xe` the query-side error (quantization or fp32 sum);
* `hfac`  : the stored factors' rounding: `|(Fy + Fx Y) - (fy + fx Y)| ≤ fe`;
* `hcov`  : the computed widths cover the exact ones: `xe + fe ≤ extra + fr`, `Fe ≤ fz`,
            `U ≤ uq`, `slack_true ≤ slack`, `0 ≤ uq`, `0 ≤ eps0`;
* `hest`  (**the probabilistic bound H, an explicit hypothesis**): the true score `s` satisfies
            `|s - (A + Fy + Fx Y)| ≤ eps0 * Fe * U + slack_true`.
-/

namespace RangeVerify.Decide

section OneLevel

variable (ru rd : ℝ → ℝ) (hru : ∀ x, x ≤ ru x) (hrd : ∀ x, rd x ≤ x)

/-- The interval of `decide`. -/
noncomputable def interval (fx fy fz a_lo a_hi dlo dhi eps0 uq extra slack fr : ℝ) : ℝ × ℝ :=
  let xh := ru (fx * dhi)
  let xl := rd (fx * dlo)
  let ehi := ru (ru (a_hi + fy) + xh)
  let elo := rd (rd (a_lo + fy) + xl)
  let hw := ru (ru (ru (ru (ru (eps0 * fz) * uq) + extra) + slack) + fr)
  (rd (elo - hw), ru (ehi + hw))

include hru hrd in
/-- **The interval contains the true score** whenever the hypotheses (incl. H) hold. -/
theorem interval_sound (fx fy fz a_lo a_hi dlo dhi eps0 uq extra slack fr : ℝ)
    (A Fy Fx Y Fe U xe fe slack_true s : ℝ)
    (hA : a_lo ≤ A ∧ A ≤ a_hi)
    (hY : fx * dlo - xe ≤ fx * Y ∧ fx * Y ≤ fx * dhi + xe)
    (hfac : |(Fy + Fx * Y) - (fy + fx * Y)| ≤ fe)
    (hcov : xe + fe ≤ extra + fr) (hFe : Fe ≤ fz) (hU : U ≤ uq) (hsl : slack_true ≤ slack)
    (huq : 0 ≤ uq) (heps : 0 ≤ eps0) (hU0 : 0 ≤ U) (hFe0 : 0 ≤ Fe)
    (hest : |s - (A + Fy + Fx * Y)| ≤ eps0 * Fe * U + slack_true) :
    (interval ru rd fx fy fz a_lo a_hi dlo dhi eps0 uq extra slack fr).1 ≤ s ∧
      s ≤ (interval ru rd fx fy fz a_lo a_hi dlo dhi eps0 uq extra slack fr).2 := by
  simp only [interval]
  -- hw ≥ eps0 fz uq + extra + slack + fr ≥ the true half-width + (xe + fe)
  have h1 : eps0 * fz ≤ ru (eps0 * fz) := hru _
  have h2 : ru (eps0 * fz) * uq ≤ ru (ru (eps0 * fz) * uq) := hru _
  have h3 := hru (ru (ru (eps0 * fz) * uq) + extra)
  have h4 := hru (ru (ru (ru (eps0 * fz) * uq) + extra) + slack)
  have h5 := hru (ru (ru (ru (ru (eps0 * fz) * uq) + extra) + slack) + fr)
  have hfzuq : eps0 * Fe * U ≤ eps0 * fz * uq := by
    have : Fe * U ≤ fz * uq := mul_le_mul hFe hU hU0 (le_trans hFe0 hFe)
    exact by
      have := mul_le_mul_of_nonneg_left this heps
      linarith [mul_assoc eps0 Fe U, mul_assoc eps0 fz uq]
  have hm : eps0 * fz * uq ≤ ru (eps0 * fz) * uq := mul_le_mul_of_nonneg_right h1 huq
  set hw := ru (ru (ru (ru (ru (eps0 * fz) * uq) + extra) + slack) + fr)
  have hhw : eps0 * Fe * U + slack_true + xe + fe ≤ hw := by linarith
  have hx1 := hru (fx * dhi)
  have hx2 := hrd (fx * dlo)
  have he1 := hru (a_hi + fy)
  have he2 := hru (ru (a_hi + fy) + ru (fx * dhi))
  have he3 := hrd (a_lo + fy)
  have he4 := hrd (rd (a_lo + fy) + rd (fx * dlo))
  have hl := hrd (rd (rd (a_lo + fy) + rd (fx * dlo)) - hw)
  have hh := hru (ru (ru (a_hi + fy) + ru (fx * dhi)) + hw)
  have hest' := abs_le.mp hest
  have hfac' := abs_le.mp hfac
  constructor <;> linarith [hA.1, hA.2, hY.1, hY.2]

/-- The three-way decision. -/
noncomputable def decision (lo hi t_in t_out : ℝ) : Int :=
  if t_in ≤ lo then 1 else if t_out ≤ hi then 0 else -1

/-- **Decided pairs are decided correctly** when the interval contains the true score and the
thresholds bracket the real threshold `t` (`t_out ≤ t ≤ t_in`; prep_kernels.cuh: `t_in = up(t)` and
`t_out = down(t)` at `eta = 0`, exact for L2 and IP, `1 - r` rounded to binary64 for cosine). For
cosine radii below about 2^-54, `1 - r` rounds up to 1 and `t_out = 1 > t`; the decision stays
correct because `hi` is a float (no float lies in `[t, 1)`), which fp/eta_threshold_check.py checks
for every radius and `Eta.lean` takes as its hypothesis. For the cosine radii `-2^-53 ≤ r < 0`,
`r ≤ -2^53` and `r > 2^53` (outside the cosine distance's range), `t ≤ t_in` fails (FINDINGS
ET-2). -/
theorem decision_sound (lo hi t_in t_out t s : ℝ) (hs : lo ≤ s ∧ s ≤ hi)
    (ht : t_out ≤ t ∧ t ≤ t_in) :
    (decision lo hi t_in t_out = 1 → t ≤ s) ∧ (decision lo hi t_in t_out = -1 → s < t) := by
  unfold decision
  constructor
  · intro h
    split_ifs at h with h1 h2 <;> first | omega | linarith [hs.1, ht.2]
  · intro h
    split_ifs at h with h1 h2 <;> first | omega | (push Not at h1 h2; linarith [hs.2, ht.1])

end OneLevel

/-!
## 2b. Several levels and the exact level

A pair is examined by levels `0, 1, ...` (at most `L = n_levels` code levels; with
`range_select::best` under a cap the code levels also refine accepted pairs, still at most `L`
levels) and, if no level decided it (or in exact mode), by the exact level. We model the
pipeline as a list of level outcomes; the final decision is the first decided level's, or the
exact level's. In exact mode (and with `best`), an "in" decision of a code level is not final:
the exact level re-decides the pair.
-/

/-- The final decision of a pair: `levels` are the code levels' decisions in order (`1` in,
`0` undecided, `-1` out); `exactMode` sends code-accepted pairs to the exact level; `ex` is the
exact level's decision. -/
def final (exactMode : Bool) (ex : Bool) : List Int → Bool
  | [] => ex
  | d :: rest =>
      if d = 1 then (if exactMode then ex else true)
      else if d = -1 then false
      else final exactMode ex rest

/-- With the exact level correct (`ex = (t ≤ s)`, see fp/margin_check.py and
fp/exact_level_check.py for the fp32/fp64 margin) and every decision a level makes correct,
the final decision is correct. -/
theorem final_correct (exactMode : Bool) (s t : ℝ) (ex : Bool) (hex : ex = decide (t ≤ s))
    (levels : List Int) (hlev : ∀ d ∈ levels, (d = 1 → t ≤ s) ∧ (d = -1 → s < t)) :
    final exactMode ex levels = decide (t ≤ s) := by
  induction levels with
  | nil => simpa [final] using hex
  | cons d rest ih =>
      have hd := hlev d (by simp)
      have hrest : ∀ d ∈ rest, (d = 1 → t ≤ s) ∧ (d = -1 → s < t) :=
        fun d' h' => hlev d' (by simp [h'])
      simp only [final]
      by_cases h1 : d = 1
      · simp only [h1, ite_true]
        cases exactMode
        · simp [hd.1 h1]
        · simpa using hex
      · by_cases h2 : d = -1
        · simp [h1, h2, not_le.mpr (hd.2 h2)]
        · simp only [h1, h2, ite_false]
          exact ih hrest

/-- In exact mode, an "in" decision of a code level is never final, so the final decision can be
wrong only through an "out" decision of some level: wrong "in" decisions (lower-bound failures)
are harmless. -/
theorem exact_mode_only_out_errors (s t : ℝ) (ex : Bool) (hex : ex = decide (t ≤ s))
    (levels : List Int) (hlev : ∀ d ∈ levels, d = -1 → s < t) :
    final true ex levels = decide (t ≤ s) := by
  induction levels with
  | nil => simpa [final] using hex
  | cons d rest ih =>
      have hrest : ∀ d ∈ rest, d = -1 → s < t := fun d' h' => hlev d' (by simp [h'])
      simp only [final]
      by_cases h1 : d = 1
      · simpa [h1] using hex
      · by_cases h2 : d = -1
        · simp [h1, h2, not_le.mpr (hlev d (by simp) h2)]
        · simp only [h1, h2, ite_false, ite_true]
          exact ih hrest

/-!
## 2c. The failure budget (union bound)

`search.cuh`: `eps0 = error_multiplier(failure_probability / n_levels, padded_dim)`, the same at
every level, so each level's one-sided failure probability is at most
`δ = failure_probability / n_levels` (the probabilistic hypothesis, per level and side). A pair is
examined by at most `n_levels` code levels. Its misclassification event is contained in the union
of the per-level failure events of the side that matters, so its probability is at most
`n_levels · δ = failure_probability`.
-/

open MeasureTheory

/-- **Union bound over the code levels.** `E j` is the event that level `j`'s bound fails on
the relevant side (probability at most `p / L` each, the hypothesis); a misclassification `M`
requires one of them (from `final_correct`). Then `P(M) ≤ p`. -/
theorem failure_budget {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (L : ℕ) (hL : 0 < L)
    (p : ENNReal) (E : Fin L → Set Ω) (hE : ∀ j, μ (E j) ≤ p / L) (M : Set Ω)
    (hM : M ⊆ ⋃ j, E j) : μ M ≤ p := by
  calc μ M ≤ μ (⋃ j, E j) := measure_mono hM
    _ ≤ ∑ j, μ (E j) := measure_iUnion_fintype_le μ E
    _ ≤ ∑ _j : Fin L, p / L := Finset.sum_le_sum (fun j _ => hE j)
    _ = L * (p / L) := by simp
    _ = p := by
        have hL' : (L : ENNReal) ≠ 0 := by exact_mod_cast hL.ne'
        rw [ENNReal.mul_div_cancel hL' (ENNReal.natCast_ne_top L)]

/-- The misclassification event of a pair is inside the union of the level failure events: if no
examined level's bound failed (every decision correct), the final decision is correct. -/
theorem misclassified_needs_failure (exactMode : Bool) (s t : ℝ) (ex : Bool)
    (hex : ex = decide (t ≤ s)) (levels : List Int)
    (hwrong : final exactMode ex levels ≠ decide (t ≤ s)) :
    ∃ d ∈ levels, (d = 1 ∧ s < t) ∨ (d = -1 ∧ t ≤ s) := by
  by_contra hno
  push Not at hno
  exact hwrong (final_correct exactMode s t ex hex levels hno)

end RangeVerify.Decide
