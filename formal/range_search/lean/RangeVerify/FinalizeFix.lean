-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib

/-!
# BK-1: the best-row write rule of finalize_rows / finalize_best_rows

Code: cpp/src/neighbors/detail/range/pair_sink.cu (`finalize_rows`, `finalize_best_rows`); for
contrast, the same rule without its `need < cnt` check (FINDINGS.md, BK-1).

Per query `q` of a best-k call:
* `found q` (`query_counts`, which counts the pairs best-k pruning drops as accepted), `passed q`
  (pairs that passed the bound and were pushed), `kept q ≤ passed q` (staged),
  `cnt q = min(found q, K)`, `need q = passed q`;
* the row's ranked pairs occupy `[stage q, stage q + own q)` of the copy, `stage` the exclusive
  prefix sum of `own` (`own q = need q` for a written row, `kept q` for a rank-only row, else 0);
* a written row reads its first `cnt q` (without the check) or `min(cnt q, own q)` (the code)
  entries.

Without the check a row is written when `kept q ≥ need q` (and it fits), even with
`need q < cnt q`: it then reads past its own region (`old_rule_reads_past`). The code does not
write a best row with `need q < cnt q` (`incomplete`, need 0), and every written row reads only its
own, fully scattered entries (`written_reads_own`, `scatter_covers`).
-/

namespace RangeVerify.FinalizeFix

open Finset

/-- The exclusive prefix sum `stage q = Σ_{p < q} own p`. -/
def stage (own : ℕ → ℕ) (q : ℕ) : ℕ := ∑ p ∈ range q, own p

theorem stage_succ (own : ℕ → ℕ) (q : ℕ) : stage own (q + 1) = stage own q + own q := by
  unfold stage; rw [sum_range_succ]

theorem stage_mono (own : ℕ → ℕ) {p q : ℕ} (h : p ≤ q) : stage own p ≤ stage own q := by
  unfold stage; exact sum_le_sum_of_subset (range_subset_range.mpr h)

/-- **Ownership.** A position inside `[stage q, stage q + own q)` belongs to no other row's region. -/
theorem region_disjoint (own : ℕ → ℕ) (q p i : ℕ) (hi : i < own q) (hp : p ≠ q) :
    ¬ (stage own p ≤ stage own q + i ∧ stage own q + i < stage own p + own p) := by
  rintro ⟨h1, h2⟩
  rcases Nat.lt_or_gt_of_ne hp with hpq | hpq
  · -- p < q: p's region ends at stage (p + 1) ≤ stage q
    have := stage_mono own (Nat.succ_le_of_lt hpq)
    rw [stage_succ] at this
    omega
  · -- q < p: q's region ends at stage (q + 1) ≤ stage p
    have := stage_mono own (Nat.succ_le_of_lt hpq)
    rw [stage_succ] at this
    omega

/-- The write rule without the BK-1 check, for a best row that fits within the capacity. -/
def oldWrite (lost : Bool) (cnt kept need : ℕ) : Prop := ¬ lost ∧ (cnt = 0 ∨ need ≤ kept)

/-- The code's write rule: `unranked = need < cnt` makes the row lost (BK-1). -/
def newWrite (lost : Bool) (cnt kept need : ℕ) : Prop := ¬ (lost ∨ need < cnt) ∧ (cnt = 0 ∨ need ≤ kept)

/-- The BK-1 trace (FINDINGS.md): found = 2 (one pushed, one pruned and counted), passed = 1,
kept = 1, K = 2. The rule without the check writes a row of 2 that has 1 ranked pair. -/
theorem old_rule_reads_past :
    let found := 2; let passed := 1; let kept := 1; let K := 2
    let cnt := min found K
    oldWrite false cnt kept passed ∧ passed < cnt := by
  simp [oldWrite]

/-- The code's rule never writes that row. -/
theorem new_rule_rejects :
    let found := 2; let passed := 1; let kept := 1; let K := 2
    let cnt := min found K
    ¬ newWrite false cnt kept passed := by
  simp [newWrite]

/-- **A written row reads only its own ranked region.** Its `own` is `need`, and
`cnt ≤ need`, so `min(cnt, own) = cnt` and the entries `stage q + i`, `i < cnt`, lie in row
`q`'s region and in no other row's. -/
theorem written_reads_own (own : ℕ → ℕ) (q : ℕ) (lost : Bool) (cnt kept need : ℕ)
    (hw : newWrite lost cnt kept need) (hown : own q = need) :
    min cnt (own q) = cnt ∧
      ∀ i < cnt, ∀ p ≠ q, ¬ (stage own p ≤ stage own q + i ∧ stage own q + i < stage own p + own p) := by
  have hc : cnt ≤ need := by
    by_contra h
    exact hw.1 (Or.inr (Nat.lt_of_not_le h))
  refine ⟨by rw [hown]; exact min_eq_left hc, ?_⟩
  intro i hi p hp
  exact region_disjoint own q p i (by omega) hp

/-- **The scatter initializes the entries a written row reads.** The row's `own` pairs are split
into buckets of sizes `c j` (in key order, summing to `own`); a bucket is dropped when the pairs of
the earlier buckets (`before j`) number at least `cnt`; the kept buckets are scattered to
`[stage, stage + Σ_{kept} c j)`. If `cnt ≤ own` then the kept buckets cover the first `cnt`
entries. -/
theorem scatter_covers (c : ℕ → ℕ) (B cnt : ℕ) (hcnt : cnt ≤ ∑ j ∈ range B, c j) :
    cnt ≤ ∑ j ∈ (range B).filter (fun j => (∑ i ∈ range j, c i) < cnt), c j := by
  induction B with
  | zero => simpa using hcnt
  | succ B ih =>
      by_cases hB : (∑ i ∈ range B, c i) < cnt
      · -- every bucket starts before cnt: none is dropped
        have hall : (range (B + 1)).filter (fun j => (∑ i ∈ range j, c i) < cnt) = range (B + 1) := by
          apply filter_true_of_mem
          intro j hj
          have hj' : j ≤ B := by simp only [mem_range] at hj; omega
          have : (∑ i ∈ range j, c i) ≤ ∑ i ∈ range B, c i :=
            sum_le_sum_of_subset (range_subset_range.mpr hj')
          omega
        rw [hall]; exact hcnt
      · -- the first B buckets already cover cnt entries; the filter over range (B + 1) contains
        -- the filter over range B
        push Not at hB
        have := ih hB
        refine le_trans this (sum_le_sum_of_subset ?_)
        intro j hj
        simp only [mem_filter, mem_range] at hj ⊢
        exact ⟨by omega, hj.2⟩

end RangeVerify.FinalizeFix
