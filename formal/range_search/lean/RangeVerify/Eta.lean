-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib
import RangeVerify.Decide

/-!
# Target 13: the decision band `eta` of the bit-plane range search

`range_search_params::eta` (cpp/include/cuvs/neighbors/ivf_rabitq_bitplane.hpp:262-282) widens the
code levels' decisions around the score threshold `t` (score form, larger = closer: `-r` for
squared L2, `1 - r` for cosine, `r` for the inner product). Line numbers are those of the commit
that rounds both eta thresholds inward in binary64 (prep_kernels.cuh); the other files are as in
the commit before it.

**The thresholds** (cpp/src/neighbors/ivf_rabitq/bitplane/prep_kernels.cuh:130-141,
`quantize_queries_kernel`; `up` / `down` are `__double2float_ru` / `_rd`,
search_kernels.cuh:178-179):

    t        = l2 ? -r : cosine ? 1 - r : r                (binary64, nearest)
    t_up     = cosine ? __dsub_ru(1, r) : t                (>= the real t)
    t_dn     = cosine ? __dsub_rd(1, r) : t                (<= the real t)
    t_strict = up(t)          t_out = down(t)
    t_in     = eta > 0 ? up(__dsub_ru(t_up, eta)) : up(t - eta)
    t_reject = eta > 0 ? down(__dadd_rd(t_dn, eta)) : down(t + eta)

A zero-norm cosine query sets all four to +inf (:138-141), for every eta. `eta` is checked
finite and `>= 0` (search.cuh:99-100) and passed as a double (search.cuh:1626,
prep_kernels.cuh:93). The list probe compares with `t_out` (prep_kernels.cuh:192), which does not
depend on eta.

**The decision** (search_kernels.cuh:220-258, `decide`): with the interval `[lo, hi]`
(`interval.x`, `interval.y`, :246) and the estimate `est = 0.5f * (ehi + elo)` (:239), after the
early `return 0` when the half-width is not finite (:241-245):

    if (lo >= t_in) {
      if (t_reject > t_in && !(hi >= t_reject)) return est >= t_strict ? 1 : -1;
      return 1;
    }
    if (hi >= t_reject) return 0;
    return -1;

**The exact stage** (`exact_decide`, search_kernels.cuh:1187) compares the pair's row with the
radius, strictly at `t`; its correctness, `ex = decide (t ≤ s)`, is target 2's hypothesis
(checked by fp/margin_check.py and fp/exact_level_check.py). The pipeline of levels is
`Decide.final`; the per-level `ε0` is `error_multiplier(failure_probability / n_levels)`
(search.cuh:1571).

Model: the values are reals; a float comparison of finite values is the real comparison. For a
finite radius and a query that is not a zero-norm cosine query, a threshold is infinite only at the
float range's edge, on the sound side (`t_in = +inf`, `t_reject = -inf`), where it compares as a
real beyond every finite float would (fp/eta_threshold_check.py); the zero-norm cosine query and an
infinite radius give the thresholds without eta. The rounding functions are abstract, with only
their direction used: `x ≤ up32 x`, `down32 x ≤ x`, `x ≤ ru64 x`, `rd64 x ≤ x`.
`s` is the pair's true score; the code bound `lo ≤ s ≤ hi` of a level is the probabilistic
hypothesis H of target 2 (one-sided failure probability `failure_probability / n_levels` per level
and side).

Threshold hypotheses. The core theorems take, for a level's `lo` and `hi`,
`t_in ≤ lo → t - eta ≤ lo` and `hi < t_reject → hi < t + eta`. For `eta > 0` they follow from the
real inequalities `t - eta ≤ t_in` and `t_reject ≤ t + eta`, which `thresholds_inward` proves for
the code's thresholds from the rounding directions and `t_dn ≤ t ≤ t_up` (the code's `1 - r` rounded
down and up for cosine, the exact `-r` or `r` otherwise). For `eta = 0` (the nearest-rounded form,
the same as without eta) fp/eta_threshold_check.py checks them for every float `lo` and `hi`, for
all 2^32 float radii and the three metrics, except the cosine radii `-2^-53 ≤ r < 0`, `r ≤ -2^53`
and `r > 2^53` (outside the cosine distance's range), where `t_in` is below `1 - r`
(FINDINGS ET-2).
-/

namespace RangeVerify.Eta

open RangeVerify.Decide

/-! ## The code's thresholds and decision -/

/-- `t_in` for `eta > 0` (prep_kernels.cuh:136): `up(__dsub_ru(t_up, eta))`. -/
noncomputable def tIn (up32 ru64 : ℝ → ℝ) (t_up eta : ℝ) : ℝ := up32 (ru64 (t_up - eta))

/-- `t_reject` for `eta > 0` (prep_kernels.cuh:137): `down(__dadd_rd(t_dn, eta))`. -/
noncomputable def tReject (down32 rd64 : ℝ → ℝ) (t_dn eta : ℝ) : ℝ := down32 (rd64 (t_dn + eta))

/-- The decision of `decide` (search_kernels.cuh:241-257): `ok` is `hw < inf` (:241); `1` in,
`0` undecided, `-1` out. -/
noncomputable def decideEta (ok : Bool) (lo hi est t_in t_reject t_strict : ℝ) : Int :=
  if ok then
    if t_in ≤ lo then
      (if t_in < t_reject ∧ ¬ t_reject ≤ hi then (if t_strict ≤ est then 1 else -1) else 1)
    else if t_reject ≤ hi then 0 else -1
  else 0

/-- The thresholds `quantize_queries_kernel` gives for `eta > 0` are rounded inward:
`t - eta ≤ t_in` and `t_reject ≤ t + eta`, from `t ≤ t_up`, `t_dn ≤ t` (exact for squared L2
and the inner product, `1 - r` rounded up and down for cosine) and the rounding directions. -/
theorem thresholds_inward (up32 down32 ru64 rd64 : ℝ → ℝ) (hup : ∀ x, x ≤ up32 x)
    (hdown : ∀ x, down32 x ≤ x) (hru : ∀ x, x ≤ ru64 x) (hrd : ∀ x, rd64 x ≤ x)
    (t t_up t_dn eta : ℝ) (htu : t ≤ t_up) (htd : t_dn ≤ t) :
    t - eta ≤ tIn up32 ru64 t_up eta ∧ tReject down32 rd64 t_dn eta ≤ t + eta := by
  unfold tIn tReject
  constructor
  · linarith [hup (ru64 (t_up - eta)), hru (t_up - eta)]
  · linarith [hdown (rd64 (t_dn + eta)), hrd (t_dn + eta)]

/-! ## (a) One level is sound for the band contract -/

/-- **(a)** With `s` in `[lo, hi]`, a level's "in" implies `s ≥ t - eta` and its "out" implies
`s < t + eta`, in every branch of `decide` (the both-band estimate included). -/
theorem level_sound (ok : Bool) (lo hi est t_in t_reject t_strict t eta s : ℝ)
    (hs : lo ≤ s ∧ s ≤ hi) (hin : t_in ≤ lo → t - eta ≤ lo)
    (hrej : hi < t_reject → hi < t + eta) :
    (decideEta ok lo hi est t_in t_reject t_strict = 1 → t - eta ≤ s) ∧
      (decideEta ok lo hi est t_in t_reject t_strict = -1 → s < t + eta) := by
  unfold decideEta
  constructor
  · intro h
    split_ifs at h with h0 h1 h2 h3 h4 <;> first | omega | linarith [hin h1, hs.1]
  · intro h
    split_ifs at h with h0 h1 h2 h3 h4
    all_goals first
      | omega
      | (have := hrej (lt_of_not_ge h2.2); linarith [hs.2])
      | (have := hrej (lt_of_not_ge h4); linarith [hs.2])

/-- **(a) for the code** (for `eta > 0`): with the thresholds of `quantize_queries_kernel`, the
rounding directions and `t_dn ≤ t ≤ t_up` (the code's `1 - r` rounded down and up for cosine, the
exact `-r` or `r` otherwise), every "in" of a level has `s ≥ t - eta` and every "out" has
`s < t + eta`, whenever `s` is in the level's `[lo, hi]`; no other hypothesis on the thresholds. -/
theorem level_sound_code (up32 down32 ru64 rd64 : ℝ → ℝ) (hup : ∀ x, x ≤ up32 x)
    (hdown : ∀ x, down32 x ≤ x) (hru : ∀ x, x ≤ ru64 x) (hrd : ∀ x, rd64 x ≤ x)
    (t t_up t_dn eta t_strict : ℝ) (htu : t ≤ t_up) (htd : t_dn ≤ t)
    (ok : Bool) (lo hi est s : ℝ) (hs : lo ≤ s ∧ s ≤ hi) :
    (decideEta ok lo hi est (tIn up32 ru64 t_up eta) (tReject down32 rd64 t_dn eta) t_strict = 1 →
        t - eta ≤ s) ∧
      (decideEta ok lo hi est (tIn up32 ru64 t_up eta) (tReject down32 rd64 t_dn eta) t_strict =
          -1 → s < t + eta) := by
  obtain ⟨h1, h2⟩ :=
    thresholds_inward up32 down32 ru64 rd64 hup hdown hru hrd t t_up t_dn eta htu htd
  exact level_sound ok lo hi est _ _ t_strict t eta s hs (fun h => le_trans h1 h)
    (fun h => lt_of_lt_of_le h h2)

/-! ## (b) Both bands: the estimate's errors lie within eta of t -/

/-- **(b)** A decision that differs from the exact rule at `t` (an "in" with `s < t`, or an "out"
with `s ≥ t`), in particular one the estimate takes for a pair in both bands, is of a pair with
`t - eta ≤ s < t + eta`. -/
theorem errors_within_band (ok : Bool) (lo hi est t_in t_reject t_strict t eta s : ℝ)
    (heta : 0 ≤ eta) (hs : lo ≤ s ∧ s ≤ hi) (hin : t_in ≤ lo → t - eta ≤ lo)
    (hrej : hi < t_reject → hi < t + eta) :
    let d := decideEta ok lo hi est t_in t_reject t_strict
    (d = 1 ∧ s < t) ∨ (d = -1 ∧ t ≤ s) → t - eta ≤ s ∧ s < t + eta := by
  intro d h
  obtain ⟨ha, hb⟩ := level_sound ok lo hi est t_in t_reject t_strict t eta s hs hin hrej
  rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · exact ⟨ha h1, by linarith⟩
  · exact ⟨by linarith, hb h1⟩

/-- **(b), the estimate** In both bands (`t_in ≤ lo`, `hi < t_reject`), with `t - eta ≤ t_in` and
`t_reject ≤ t + eta`: the bracket is narrower than `2 eta`; an estimate in `[lo, hi]` lies in
`[t - eta, t + eta)`; and the bracket's midpoint is within `eta` of `s`. -/
theorem both_band_estimate (lo hi est t_in t_reject t eta s : ℝ) (hs : lo ≤ s ∧ s ≤ hi)
    (hlo : t_in ≤ lo) (hhi : hi < t_reject) (hin : t - eta ≤ t_in) (hrej : t_reject ≤ t + eta) :
    hi - lo < 2 * eta ∧ (lo ≤ est ∧ est ≤ hi → t - eta ≤ est ∧ est < t + eta) ∧
      |s - (lo + hi) / 2| < eta := by
  refine ⟨by linarith, fun he => ⟨by linarith [he.1], by linarith [he.2]⟩, ?_⟩
  rw [abs_lt]
  constructor <;> linarith [hs.1, hs.2]

/-! ## (c) Never on the wrong side of the band -/

/-- **(c)** A pair with `s ≥ t + eta` is never declared out by a level. -/
theorem never_out_above (ok : Bool) (lo hi est t_in t_reject t_strict t eta s : ℝ)
    (hhi : s ≤ hi) (hrej : hi < t_reject → hi < t + eta) (hs : t + eta ≤ s) :
    decideEta ok lo hi est t_in t_reject t_strict ≠ -1 := by
  intro h
  unfold decideEta at h
  split_ifs at h with h0 h1 h2 h3 h4
  all_goals first
    | omega
    | (have := hrej (lt_of_not_ge h2.2); linarith)
    | (have := hrej (lt_of_not_ge h4); linarith)

/-- **(c)** A pair with `s < t - eta` is never declared in by a level. -/
theorem never_in_below (ok : Bool) (lo hi est t_in t_reject t_strict t eta s : ℝ)
    (hlo : lo ≤ s) (hin : t_in ≤ lo → t - eta ≤ lo) (hs : s < t - eta) :
    decideEta ok lo hi est t_in t_reject t_strict ≠ 1 := by
  intro h
  unfold decideEta at h
  split_ifs at h with h0 h1 h2 h3 h4 <;> first | omega | linarith [hin h1]

/-- **(c)** The exact stage, strict at `t`: it returns a pair with `s ≥ t + eta` and excludes one
with `s < t - eta`. -/
theorem exact_stage_strict (t eta s : ℝ) (ex : Bool) (heta : 0 ≤ eta) (hex : ex = decide (t ≤ s)) :
    (t + eta ≤ s → ex = true) ∧ (s < t - eta → ex = false) := by
  subst hex
  constructor
  · intro h; simp only [decide_eq_true_eq]; linarith
  · intro h; simp only [decide_eq_false_iff_not, not_le]; linarith

/-- A code level: `ok` (a finite half-width), the interval `[lo, hi]` and the estimate. -/
structure Level where
  ok : Bool
  lo : ℝ
  hi : ℝ
  est : ℝ

/-- The levels' decisions with the query's thresholds. -/
noncomputable def decisions (t_in t_reject t_strict : ℝ) (ls : List Level) : List Int :=
  ls.map (fun l => decideEta l.ok l.lo l.hi l.est t_in t_reject t_strict)

/-- **(c), the pipeline** A pair with `s ≥ t + eta` whose levels' upper bounds hold is returned
(`Decide.final`, in exact mode or not). -/
theorem final_returns_above (exactMode : Bool) (ex : Bool) (t_in t_reject t_strict t eta s : ℝ)
    (heta : 0 ≤ eta) (hex : ex = decide (t ≤ s)) (hs : t + eta ≤ s) (ls : List Level)
    (hhi : ∀ l ∈ ls, s ≤ l.hi) (hrej : ∀ l ∈ ls, l.hi < t_reject → l.hi < t + eta) :
    final exactMode ex (decisions t_in t_reject t_strict ls) = true := by
  have hext : ex = true := (exact_stage_strict t eta s ex heta hex).1 hs
  induction ls with
  | nil => simpa [decisions, final] using hext
  | cons l rest ih =>
      have hno := never_out_above l.ok l.lo l.hi l.est t_in t_reject t_strict t eta s
        (hhi l (by simp)) (hrej l (by simp)) hs
      have ih' := ih (fun l' h' => hhi l' (by simp [h'])) (fun l' h' => hrej l' (by simp [h']))
      simp only [decisions, List.map_cons, final] at ih' ⊢
      by_cases h1 : decideEta l.ok l.lo l.hi l.est t_in t_reject t_strict = 1
      · simp only [h1, ite_true]; cases exactMode <;> simp [hext]
      · simp only [h1, ite_false, hno, ite_false]; exact ih'

/-- **(c), the pipeline** A pair with `s < t - eta` whose levels' lower bounds hold is not
returned. -/
theorem final_excludes_below (exactMode : Bool) (ex : Bool) (t_in t_reject t_strict t eta s : ℝ)
    (heta : 0 ≤ eta) (hex : ex = decide (t ≤ s)) (hs : s < t - eta) (ls : List Level)
    (hlo : ∀ l ∈ ls, l.lo ≤ s) (hin : ∀ l ∈ ls, t_in ≤ l.lo → t - eta ≤ l.lo) :
    final exactMode ex (decisions t_in t_reject t_strict ls) = false := by
  have hexf : ex = false := (exact_stage_strict t eta s ex heta hex).2 hs
  induction ls with
  | nil => simpa [decisions, final] using hexf
  | cons l rest ih =>
      have hni := never_in_below l.ok l.lo l.hi l.est t_in t_reject t_strict t eta s
        (hlo l (by simp)) (hin l (by simp)) hs
      have ih' := ih (fun l' h' => hlo l' (by simp [h'])) (fun l' h' => hin l' (by simp [h']))
      simp only [decisions, List.map_cons, final] at ih' ⊢
      simp only [hni, ite_false]
      by_cases h2 : decideEta l.ok l.lo l.hi l.est t_in t_reject t_strict = -1
      · simp [h2]
      · simp only [h2, ite_false]; exact ih'

/-! ## (d) A narrow bracket always decides -/

/-- **(d), exact reals** With `t_in = t - eta` and `t_reject = t + eta`, a bracket narrower than
`2 eta` (with a finite half-width) is always decided. -/
theorem decides_when_narrow (lo hi est t_strict t eta : ℝ) (hw : hi - lo < 2 * eta) :
    decideEta true lo hi est (t - eta) (t + eta) t_strict ≠ 0 := by
  unfold decideEta
  split_ifs with h0 h1 h2 h3 <;> first | omega | exact absurd rfl h0 | (push Not at h1; linarith)

/-- **(d), rounded thresholds** With any thresholds, a bracket with `hi - lo ≤ t_reject - t_in` is
always decided; so with `t_reject - t_in ≥ 2 eta - σ` (σ the rounding slack bounded in
fp/eta_threshold_check.py), every bracket with `hi - lo ≤ 2 eta - σ` is. -/
theorem decides_within_rounded_band (lo hi est t_in t_reject t_strict eta σ : ℝ)
    (hslack : 2 * eta - σ ≤ t_reject - t_in) (hw : hi - lo ≤ 2 * eta - σ) :
    decideEta true lo hi est t_in t_reject t_strict ≠ 0 := by
  unfold decideEta
  split_ifs with h0 h1 h2 h3 <;> first | omega | exact absurd rfl h0 | (push Not at h1; linarith)

/-! ## (e) eta = 0 is the rule without eta -/

/-- **(e)** At `eta = 0` the thresholds keep the nearest-rounded form: with `t - 0` and `t + 0`
both exactly `t` (a binary64 value, so its nearest rounding is itself), `t_reject ≤ t_in`, so no
pair is in both bands. -/
theorem zero_no_band (up32 down32 rn64 : ℝ → ℝ) (hup : ∀ x, x ≤ up32 x)
    (hdown : ∀ x, down32 x ≤ x) (t : ℝ) (hrn : rn64 t = t) :
    down32 (rn64 (t + 0)) ≤ up32 (rn64 (t - 0)) := by
  simp only [add_zero, sub_zero, hrn]
  exact le_trans (hdown t) (hup t)

/-- **(e)** When `t_reject ≤ t_in` (so at `eta = 0`), every decision of `decide` is that of the
rule without eta (`Decide.decision`, with `t_out := t_reject`), whatever the estimate. -/
theorem zero_same_rule (lo hi est t_in t_reject t_strict : ℝ) (h : t_reject ≤ t_in) :
    decideEta true lo hi est t_in t_reject t_strict = decision lo hi t_in t_reject := by
  unfold decideEta decision
  have : ¬ (t_in < t_reject ∧ ¬ t_reject ≤ hi) := fun h' => absurd h (not_le.mpr h'.1)
  simp only [ite_true, this, ite_false]

/-! ## (f) Per pair: each guarantee with probability at least `1 - δ` -/

/-- **(f)** A returned pair with `s < t - eta` needs a level whose lower bound failed. -/
theorem lower_failure_needs_bound_failure (exactMode : Bool) (ex : Bool)
    (t_in t_reject t_strict t eta s : ℝ) (heta : 0 ≤ eta) (hex : ex = decide (t ≤ s))
    (ls : List Level) (hin : ∀ l ∈ ls, t_in ≤ l.lo → t - eta ≤ l.lo)
    (hret : final exactMode ex (decisions t_in t_reject t_strict ls) = true) (hs : s < t - eta) :
    ∃ l ∈ ls, s < l.lo := by
  by_contra hno
  push Not at hno
  have := final_excludes_below exactMode ex t_in t_reject t_strict t eta s heta hex hs ls hno hin
  rw [hret] at this
  exact absurd this (by decide)

/-- **(f)** A pair with `s ≥ t + eta` left out needs a level whose upper bound failed. -/
theorem upper_failure_needs_bound_failure (exactMode : Bool) (ex : Bool)
    (t_in t_reject t_strict t eta s : ℝ) (heta : 0 ≤ eta) (hex : ex = decide (t ≤ s))
    (ls : List Level) (hrej : ∀ l ∈ ls, l.hi < t_reject → l.hi < t + eta)
    (hout : final exactMode ex (decisions t_in t_reject t_strict ls) = false) (hs : t + eta ≤ s) :
    ∃ l ∈ ls, l.hi < s := by
  by_contra hno
  push Not at hno
  have := final_returns_above exactMode ex t_in t_reject t_strict t eta s heta hex hs ls hno hrej
  rw [hout] at this
  exact absurd this (by decide)

open MeasureTheory

/-- **(f), the union bound** The levels are random (the rotation, `ω`); `L` levels each fail a
side with probability at most `δ / L` (`ε0` at `failure_probability / n_levels`, the hypothesis).
Then each guarantee fails with probability at most `δ`: a returned pair has `s ≥ t - eta`, and a
pair with `s ≥ t + eta` is returned. -/
theorem guarantees_failure_budget {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (L : ℕ)
    (hL : 0 < L) (δ : ENNReal) (lev : Fin L → Ω → Level) (exactMode : Bool) (ex : Bool)
    (t_in t_reject t_strict t eta s : ℝ) (heta : 0 ≤ eta) (hex : ex = decide (t ≤ s))
    (hin : ∀ ω j, t_in ≤ (lev j ω).lo → t - eta ≤ (lev j ω).lo)
    (hrej : ∀ ω j, (lev j ω).hi < t_reject → (lev j ω).hi < t + eta)
    (hlo_fail : ∀ j, μ {ω | s < (lev j ω).lo} ≤ δ / L)
    (hhi_fail : ∀ j, μ {ω | (lev j ω).hi < s} ≤ δ / L) :
    μ {ω | final exactMode ex (decisions t_in t_reject t_strict
          (List.ofFn (fun j => lev j ω))) = true ∧ s < t - eta} ≤ δ ∧
      μ {ω | t + eta ≤ s ∧ final exactMode ex (decisions t_in t_reject t_strict
          (List.ofFn (fun j => lev j ω))) = false} ≤ δ := by
  constructor
  · refine failure_budget μ L hL δ (fun j => {ω | s < (lev j ω).lo}) hlo_fail _ ?_
    intro ω ⟨hret, hs⟩
    obtain ⟨l, hl, hsl⟩ := lower_failure_needs_bound_failure exactMode ex t_in t_reject t_strict
      t eta s heta hex _ (fun l hl => by
        obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hl
        exact hin ω j) hret hs
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hl
    exact Set.mem_iUnion.mpr ⟨j, hsl⟩
  · refine failure_budget μ L hL δ (fun j => {ω | (lev j ω).hi < s}) hhi_fail _ ?_
    intro ω ⟨hs, hout⟩
    obtain ⟨l, hl, hsl⟩ := upper_failure_needs_bound_failure exactMode ex t_in t_reject t_strict
      t eta s heta hex _ (fun l hl => by
        obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hl
        exact hrej ω j) hout hs
    obtain ⟨j, rfl⟩ := List.mem_ofFn.mp hl
    exact Set.mem_iUnion.mpr ⟨j, hsl⟩

/-- **(f), as a probability** For a probability measure and a failure event of (outer)
probability at most `δ` (`guarantees_failure_budget`), the guarantee holds with probability at
least `1 - δ`, the form of the band's documented promise. -/
theorem holds_with_prob {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (A : Set Ω) (δ : ENNReal) (h : μ A ≤ δ) : 1 - δ ≤ μ Aᶜ := by
  have hu : (1 : ENNReal) ≤ μ A + μ Aᶜ := by
    calc (1 : ENNReal) = μ Set.univ := measure_univ.symm
      _ ≤ μ A + μ Aᶜ := measure_univ_le_add_compl A
  calc 1 - δ ≤ 1 - μ A := tsub_le_tsub_left h 1
    _ ≤ μ Aᶜ := tsub_le_iff_left.mpr hu

/-! ## (g) The list probe at t covers the band -/

/-- **(g)** The probe stays at `t` (`t_out`, prep_kernels.cuh:192). If it covers every pair with
`s ≥ t`, it covers every pair with `s ≥ t + eta`, for every `eta ≥ 0`. -/
theorem probe_covers_band {ι : Type*} (score : ι → ℝ) (probed : ι → Prop) (t eta : ℝ)
    (heta : 0 ≤ eta) (hcov : ∀ x, t ≤ score x → probed x) :
    ∀ x, t + eta ≤ score x → probed x :=
  fun x hx => hcov x (by linarith)

end RangeVerify.Eta
