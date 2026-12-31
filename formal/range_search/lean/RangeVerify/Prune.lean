-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib

/-!
# Target 1: soundness of best-k pruning before the bit-plane exact level

Model of `prune_kernel` (cpp/src/neighbors/ivf_rabitq/bitplane/search.cuh) and of the exact level
that follows it, for one query.

* `C`      : the query's entries in the exact level's buffer (the last code level's output).
* `lo, hi` : each entry's score interval from the last code level (score form: larger is better).
* `s`      : the true score of the pair (real arithmetic, stored row against the query).
* `σ`      : the score form of the distance the exact level returns for the pair.
* `inR`    : the exact level decides the pair in range.
* `idx`    : the tie-break (dataset index; smaller first).
* `B`      : any value such that at least `k` accepted entries (`tin ≤ lo`) have `B ≤ lo`
             (the kernel's radix selection returns the k-th largest accepted lower bound, which
             has this property; see `RangeVerify/Keys.lean` and fp/radix_select_check.py).
             `tin` is the kernel's `qp[q].t_strict` (search.cuh:618), the threshold without the
             decision band `range_search_params::eta` (not the `η` below); with `eta > 0` a pair
             a level accepted below it is not a witness, which these theorems allow (the
             witnesses need only `tin ≤ lo`).
* `keep`   : the entries the kernel keeps; every entry it drops has `hi < tau`.

Hypotheses (all explicit, no axioms beyond Lean/Mathlib's):

* `hbounds` (the probabilistic code-bound hypothesis H, for this query's entries):
  `lo x ≤ s x ≤ hi x`.
* `herr`    : the exact level's returned score of an in-range pair is within `e` of its true
              score (certified per metric in fp/MARGIN.md and `RangeVerify/FPSum.lean`).
* `hin_lo`, `hin_hi` : the exact level's decision agrees with the real threshold `t` up to `η`
              (its fp64 reference), with `η ≤ e`.
* `hmargin` : `tau + 2 e ≤ B` (the kernel's `tau = rd(B - 2 e (1 + 1e-6))`, see fp/MARGIN.md).
-/

namespace RangeVerify.Prune

open Finset
open scoped Classical

variable {ι : Type*}

/-- `before σ idx x y`: pair `x` ranks strictly before pair `y` in the best-first order. -/
def before (σ : ι → ℝ) (idx : ι → ℤ) (x y : ι) : Prop :=
  σ y < σ x ∨ (σ x = σ y ∧ idx x < idx y)

theorem before_trans (σ : ι → ℝ) (idx : ι → ℤ) {x y z : ι}
    (h1 : before σ idx x y) (h2 : before σ idx y z) : before σ idx x z := by
  unfold before at *
  rcases h1 with h1 | ⟨h1, h1'⟩ <;> rcases h2 with h2 | ⟨h2, h2'⟩
  · left; linarith
  · left; linarith
  · left; linarith
  · right; exact ⟨h1.trans h2, h1'.trans h2'⟩

theorem before_irrefl (σ : ι → ℝ) (idx : ι → ℤ) (x : ι) : ¬ before σ idx x x := by
  unfold before; rintro (h | ⟨_, h⟩) <;> exact lt_irrefl _ h

/-- `y` is among the `k` best of `S` (fewer than `k` pairs of `S` rank strictly before it). -/
def inTopK (S : Finset ι) (σ : ι → ℝ) (idx : ι → ℤ) (k : ℕ) (y : ι) : Prop :=
  (S.filter (fun x => before σ idx x y)).card < k

section
variable (C : Finset ι) (lo hi s σ : ι → ℝ) (idx : ι → ℤ) (inR keep : ι → Prop)
  (k : ℕ) (t tin B tau e η : ℝ)

/-- The witnesses: accepted entries whose lower bound is at least `B`. -/
noncomputable def witnesses : Finset ι := C.filter (fun x => tin ≤ lo x ∧ B ≤ lo x)

/-- Every witness is kept, decided in range, and ranks strictly before a pruned in-range pair. -/
theorem witness_props
    (hbounds : ∀ x ∈ C, lo x ≤ s x ∧ s x ≤ hi x)
    (hkeep : ∀ x ∈ C, ¬ keep x → hi x < tau)
    (hmargin : tau + 2 * e ≤ B) (hηe : η ≤ e)
    (herr : ∀ x ∈ C, inR x → |σ x - s x| ≤ e)
    (hin_lo : ∀ x ∈ C, inR x → t - η ≤ s x)
    (hin_hi : ∀ x ∈ C, t + η ≤ s x → inR x)
    (p : ι) (hpC : p ∈ C) (hp : ¬ keep p) (hpin : inR p)
    (a : ι) (ha : a ∈ witnesses C lo tin B) :
    inR a ∧ keep a ∧ before σ idx a p := by
  simp only [witnesses, mem_filter] at ha
  obtain ⟨haC, -, hBa⟩ := ha
  have hpt := hkeep p hpC hp
  obtain ⟨hlop, hsp⟩ := hbounds p hpC
  obtain ⟨hloa, hsa⟩ := hbounds a haC
  have hep := herr p hpC hpin
  have he0 : 0 ≤ e := le_trans (abs_nonneg _) hep
  have hpl := hin_lo p hpC hpin
  -- the witness is far above the threshold, hence decided in range
  have hain : inR a := hin_hi a haC (by linarith)
  refine ⟨hain, ?_, ?_⟩
  · by_contra hk
    have := hkeep a haC hk
    linarith
  · left
    have hea := herr a haC hain
    have h1 : σ p ≤ s p + e := by
      have := (abs_le.mp hep).2; linarith
    have h2 : s a - e ≤ σ a := by
      have := (abs_le.mp hea).1; linarith
    linarith

/-- **Pruning soundness.** A pruned pair that the exact level would decide in range has at least
`k` kept, in-range pairs ranking strictly before it, so it is not among the `k` best. -/
theorem pruned_has_k_better
    (hbounds : ∀ x ∈ C, lo x ≤ s x ∧ s x ≤ hi x)
    (hkeep : ∀ x ∈ C, ¬ keep x → hi x < tau)
    (hW : k ≤ (witnesses C lo tin B).card)
    (hmargin : tau + 2 * e ≤ B) (hηe : η ≤ e)
    (herr : ∀ x ∈ C, inR x → |σ x - s x| ≤ e)
    (hin_lo : ∀ x ∈ C, inR x → t - η ≤ s x)
    (hin_hi : ∀ x ∈ C, t + η ≤ s x → inR x)
    (p : ι) (hpC : p ∈ C) (hp : ¬ keep p) (hpin : inR p) :
    k ≤ (C.filter (fun x => inR x ∧ keep x ∧ before σ idx x p)).card := by
  refine le_trans hW (card_le_card ?_)
  intro a ha
  have hw := witness_props C lo hi s σ idx inR keep t tin B tau e η hbounds hkeep hmargin hηe
    herr hin_lo hin_hi p hpC hp hpin a ha
  have haC : a ∈ C := (mem_filter.mp ha).1
  exact mem_filter.mpr ⟨haC, hw⟩

/-- A pruned pair is not among the `k` best of the in-range pairs. -/
theorem pruned_not_topk
    (hbounds : ∀ x ∈ C, lo x ≤ s x ∧ s x ≤ hi x)
    (hkeep : ∀ x ∈ C, ¬ keep x → hi x < tau)
    (hW : k ≤ (witnesses C lo tin B).card)
    (hmargin : tau + 2 * e ≤ B) (hηe : η ≤ e)
    (herr : ∀ x ∈ C, inR x → |σ x - s x| ≤ e)
    (hin_lo : ∀ x ∈ C, inR x → t - η ≤ s x)
    (hin_hi : ∀ x ∈ C, t + η ≤ s x → inR x)
    (p : ι) (hpC : p ∈ C) (hp : ¬ keep p) (hpin : inR p) :
    ¬ inTopK (C.filter inR) σ idx k p := by
  unfold inTopK
  have h := pruned_has_k_better C lo hi s σ idx inR keep k t tin B tau e η hbounds hkeep hW
    hmargin hηe herr hin_lo hin_hi p hpC hp hpin
  have hsub : (C.filter (fun x => inR x ∧ keep x ∧ before σ idx x p)) ⊆
      ((C.filter inR).filter (fun x => before σ idx x p)) := by
    intro x hx
    simp only [mem_filter] at hx ⊢
    exact ⟨⟨hx.1, hx.2.1⟩, hx.2.2.2⟩
  have := card_le_card hsub
  omega

/-- **Equivalence with the unpruned search.** For every in-range pair `y`, `y` is among the
`k` best of all in-range pairs iff it is kept and among the `k` best of the kept in-range pairs.
So the best-k rows with pruning (ranked from the kept pairs) equal those without. -/
theorem topk_preserved
    (hbounds : ∀ x ∈ C, lo x ≤ s x ∧ s x ≤ hi x)
    (hkeep : ∀ x ∈ C, ¬ keep x → hi x < tau)
    (hW : k ≤ (witnesses C lo tin B).card)
    (hmargin : tau + 2 * e ≤ B) (hηe : η ≤ e)
    (herr : ∀ x ∈ C, inR x → |σ x - s x| ≤ e)
    (hin_lo : ∀ x ∈ C, inR x → t - η ≤ s x)
    (hin_hi : ∀ x ∈ C, t + η ≤ s x → inR x)
    (y : ι) (hyC : y ∈ C) (hyin : inR y) :
    inTopK (C.filter inR) σ idx k y ↔
      (keep y ∧ inTopK (C.filter (fun x => inR x ∧ keep x)) σ idx k y) := by
  constructor
  · intro htop
    have hky : keep y := by
      by_contra hk
      exact pruned_not_topk C lo hi s σ idx inR keep k t tin B tau e η hbounds hkeep hW hmargin
        hηe herr hin_lo hin_hi y hyC hk hyin htop
    refine ⟨hky, ?_⟩
    unfold inTopK at *
    refine lt_of_le_of_lt (card_le_card ?_) htop
    intro x hx
    simp only [mem_filter] at hx ⊢
    exact ⟨⟨hx.1.1, hx.1.2.1⟩, hx.2⟩
  · rintro ⟨_, htop⟩
    unfold inTopK at *
    -- every in-range pair before y is kept: a pruned one would have k kept pairs before it,
    -- hence before y
    have heq : ((C.filter inR).filter (fun x => before σ idx x y)) =
        ((C.filter (fun x => inR x ∧ keep x)).filter (fun x => before σ idx x y)) := by
      ext x
      simp only [mem_filter]
      constructor
      · rintro ⟨⟨hxC, hxin⟩, hxy⟩
        refine ⟨⟨hxC, hxin, ?_⟩, hxy⟩
        by_contra hk
        have h := pruned_has_k_better C lo hi s σ idx inR keep k t tin B tau e η hbounds hkeep hW
          hmargin hηe herr hin_lo hin_hi x hxC hk hxin
        have hsub : (C.filter (fun z => inR z ∧ keep z ∧ before σ idx z x)) ⊆
            ((C.filter (fun z => inR z ∧ keep z)).filter (fun z => before σ idx z y)) := by
          intro z hz
          simp only [mem_filter] at hz ⊢
          exact ⟨⟨hz.1, hz.2.1, hz.2.2.1⟩, before_trans σ idx hz.2.2.2 hxy⟩
        have := card_le_card hsub
        omega
      · rintro ⟨⟨hxC, hxin, _⟩, hxy⟩
        exact ⟨⟨hxC, hxin⟩, hxy⟩
    rw [heq]; exact htop

/-- **The pushed pairs cover the row (first call, no bound).** If the kernel drops at least one
accepted entry (which it then counts as in range), then at least `k` kept entries are decided in
range, so they are pushed. Hence `min(found, k) ≤ passed` for
`found = #pushed + #(dropped accepted)` and `passed = #pushed`: the finalize's
`need >= cnt` holds and the written row never reads past its ranked pairs. -/
theorem pushed_cover
    (hbounds : ∀ x ∈ C, lo x ≤ s x ∧ s x ≤ hi x)
    (hkeep : ∀ x ∈ C, ¬ keep x → hi x < tau)
    (hW : k ≤ (witnesses C lo tin B).card)
    (hmargin : tau + 2 * e ≤ B) (he0 : 0 ≤ e) (hηe : η ≤ e) (htin : t ≤ tin)
    (hin_hi : ∀ x ∈ C, t + η ≤ s x → inR x) :
    min ((C.filter (fun x => inR x ∧ keep x)).card +
          (C.filter (fun x => tin ≤ lo x ∧ ¬ keep x)).card) k ≤
      (C.filter (fun x => inR x ∧ keep x)).card := by
  by_cases hnone : (C.filter (fun x => tin ≤ lo x ∧ ¬ keep x)).card = 0
  · rw [hnone]; simp
  · obtain ⟨p, hp⟩ := card_ne_zero.mp hnone
    simp only [mem_filter] at hp
    obtain ⟨hpC, hpacc, hpk⟩ := hp
    have hpt := hkeep p hpC hpk
    obtain ⟨hlop, hsp⟩ := hbounds p hpC
    have : k ≤ (C.filter (fun x => inR x ∧ keep x)).card := by
      refine le_trans hW (card_le_card ?_)
      intro a ha
      simp only [witnesses, mem_filter] at ha ⊢
      obtain ⟨haC, -, hBa⟩ := ha
      obtain ⟨hloa, hsa⟩ := hbounds a haC
      refine ⟨haC, hin_hi a haC (by linarith), ?_⟩
      by_contra hk
      have := hkeep a haC hk
      linarith
    exact le_trans (min_le_right _ _) this

end

/-- Failure accounting of pruning (a characterization, not a guarantee of the code): if the kept
in-range pairs ranking before a pruned in-range pair `p` number fewer than `k`, then either `p`'s
upper bound failed or some witness's lower bound failed. So the event "the row differs from the
unpruned one" is contained in the union, over the query's buffer, of the last level's lower-bound
failures, plus the upper-bound failures of the pruned pairs. -/
theorem pruning_failure_needs_bound_failure {ι : Type*} (C : Finset ι) (lo hi s σ : ι → ℝ)
    (idx : ι → ℤ) (inR keep : ι → Prop) (k : ℕ) (t tin B tau e η : ℝ)
    (hord : ∀ x ∈ C, lo x ≤ hi x)
    (hkeep : ∀ x ∈ C, ¬ keep x → hi x < tau)
    (hW : k ≤ (witnesses C lo tin B).card)
    (hmargin : tau + 2 * e ≤ B) (hηe : η ≤ e)
    (herr : ∀ x ∈ C, inR x → |σ x - s x| ≤ e)
    (hin_lo : ∀ x ∈ C, inR x → t - η ≤ s x)
    (hin_hi : ∀ x ∈ C, t + η ≤ s x → inR x)
    (p : ι) (hpC : p ∈ C) (hp : ¬ keep p) (hpin : inR p)
    (hfew : (C.filter (fun x => inR x ∧ keep x ∧ before σ idx x p)).card < k) :
    hi p < s p ∨ ∃ a ∈ witnesses C lo tin B, s a < lo a := by
  by_contra hno
  push Not at hno
  obtain ⟨hup, hlow⟩ := hno
  -- restrict the bound hypothesis to what the proof uses: p's upper bound, witnesses' lower bound
  have hpt := hkeep p hpC hp
  have hep := herr p hpC hpin
  have he0 : 0 ≤ e := le_trans (abs_nonneg _) hep
  have hpl := hin_lo p hpC hpin
  have hsub : witnesses C lo tin B ⊆ C.filter (fun x => inR x ∧ keep x ∧ before σ idx x p) := by
    intro a ha
    have hla := hlow a ha
    have ha' := ha
    simp only [witnesses, mem_filter] at ha'
    obtain ⟨haC, -, hBa⟩ := ha'
    have hain : inR a := hin_hi a haC (by linarith)
    refine mem_filter.mpr ⟨haC, hain, ?_, ?_⟩
    · by_contra hk
      have := hkeep a haC hk
      -- hi a < tau ≤ B ≤ lo a contradicts lo ≤ hi (decide() rounds lo down and hi up from
      -- ordered ends, with a nonnegative half-width)
      have := hord a haC
      linarith
    · left
      have hea := herr a haC hain
      have h1 : σ p ≤ s p + e := by have := (abs_le.mp hep).2; linarith
      have h2 : s a - e ≤ σ a := by have := (abs_le.mp hea).1; linarith
      linarith
  have := card_le_card hsub
  omega

/-- **The kernel's `tau` meets `hmargin`.** prune_kernel computes
`tau = rd(fl64(B - X))` with `X = 2 e (1 + 1e-6)` (rounded, or contracted into the subtraction).
With `v = fl64(B - X)`, `|v - (B - X)| ≤ u64 |B - X|` and `|B| ≤ M`, the sufficient condition
`2 e_need ≤ X - u64 (M + X)` (checked for every dimension in fp/margin_check.py) gives
`tau + 2 e_need ≤ B`, i.e. `hmargin` with `e := e_need`. -/
theorem tau_margin (B X v tau u M en : ℝ) (hu : 0 ≤ u) (hB : |B| ≤ M) (hX0 : 0 ≤ X)
    (hv : |v - (B - X)| ≤ u * |B - X|) (ht : tau ≤ v) (hsuff : 2 * en ≤ X - u * (M + X)) :
    tau + 2 * en ≤ B := by
  have h1 : |B - X| ≤ M + X := by
    have := abs_sub B X
    rw [abs_of_nonneg hX0] at this
    linarith
  have h2 : u * |B - X| ≤ u * (M + X) := mul_le_mul_of_nonneg_left h1 hu
  have h3 := (abs_le.mp hv).2
  linarith

end RangeVerify.Prune
