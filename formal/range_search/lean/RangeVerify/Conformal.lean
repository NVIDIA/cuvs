-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib

/-!
# Target 5: the split-conformal probe margin (cpp/src/neighbors/detail/range/calibration.cu)

Code:
* per tuning query with matches: `d_q` = the `margin_rank`-th smallest gap of its matches'
  lists, `margin_rank = max(1, ceil(fma(coverage, n_q, -1e-9)))` (`margin_rank`, `pick_margins`);
* the deployed margin: `k = ceil((n + 1)(1 - alpha) - 1e-12)` over the `n` tuning queries with
  matches; `margin = nextafter(d_(k), +inf)` (the k-th smallest, `nth_element(.., k - 1)`), or
  `+inf` if `k < 1` or `k > n` (the `conformal` order statistic of `calibrate_margins`).

**Theorem (finite-sample marginal coverage).** If the `n` tuning scores and the test query's
score are exchangeable, the test query is covered (`d_test ≤ margin`, i.e. its probed lists hold
at least `margin_rank` of its matches) with probability at least `k / (n + 1)`, and
`k / (n + 1) ≥ 1 - alpha - 1e-12 / (n + 1)` (exactly `≥ 1 - alpha` when `(n + 1)(1 - alpha)` is
not within `1e-12` above an integer).

Formalized here: the deterministic core (`count_covered`: in every realization of the `n + 1`
scores, at least `k` of the `n + 1` indices would be covered if they were the test point), the
order-statistic characterization the code relies on (`le_kth_iff`), and the index arithmetic
(`k_ge`). The probabilistic step is the standard one and is an explicit modeling assumption:
exchangeability means that, given the multiset of the `n + 1` scores, the test point is a uniformly
random one of them, so `P(covered) = E[#covered / (n + 1)] ≥ k / (n + 1)`.
-/

namespace RangeVerify.Conformal

open Finset
open scoped Classical

variable {ι : Type*}

/-- `v` is a `k`-th smallest value of `d` over `S`. -/
def IsKth (S : Finset ι) (d : ι → ℝ) (k : ℕ) (v : ℝ) : Prop :=
  (S.filter (fun j => d j < v)).card < k ∧ k ≤ (S.filter (fun j => d j ≤ v)).card

/-- `x ≤ d_(k)` iff fewer than `k` values are below `x`. -/
theorem le_kth_iff (S : Finset ι) (d : ι → ℝ) (k : ℕ) (v : ℝ) (hv : IsKth S d k v) (x : ℝ) :
    x ≤ v ↔ (S.filter (fun j => d j < x)).card < k := by
  constructor
  · intro hx
    refine lt_of_le_of_lt (card_le_card ?_) hv.1
    intro j hj; simp only [mem_filter] at hj ⊢; exact ⟨hj.1, lt_of_lt_of_le hj.2 hx⟩
  · intro h
    by_contra hx
    push Not at hx
    have : (S.filter (fun j => d j ≤ v)).card ≤ (S.filter (fun j => d j < x)).card := by
      apply card_le_card
      intro j hj; simp only [mem_filter] at hj ⊢; exact ⟨hj.1, lt_of_le_of_lt hj.2 hx⟩
    have := hv.2
    omega

/-- **The counting core of split-conformal coverage.** Over any `n + 1` scores, at least
`min(k, n + 1)` indices `i` have fewer than `k` scores strictly below theirs; by `le_kth_iff`
these are exactly the indices whose score is at most the `k`-th smallest of the others (the
others' count below `d i` equals the whole set's, since `d i < d i` is false). -/
theorem count_covered (S : Finset ι) (d : ι → ℝ) (k : ℕ) (hk : k ≤ S.card) :
    k ≤ (S.filter (fun i => (S.filter (fun j => d j < d i)).card < k)).card := by
  rcases Nat.eq_zero_or_pos k with rfl | hk0
  · exact Nat.zero_le _
  have hSne : S.Nonempty := by
    rw [← card_pos]; omega
  -- T: indices with at least k scores at or below theirs (nonempty: the largest score)
  set T := S.filter (fun i => k ≤ (S.filter (fun j => d j ≤ d i)).card) with hT
  have hTne : T.Nonempty := by
    obtain ⟨M, hM, hmax⟩ := S.exists_max_image d hSne
    refine ⟨M, mem_filter.mpr ⟨hM, ?_⟩⟩
    have : S.filter (fun j => d j ≤ d M) = S := by
      ext j; simp only [mem_filter, and_iff_left_iff_imp]; exact hmax j
    rw [this]; exact hk
  obtain ⟨m, hm, hmin⟩ := T.exists_min_image d hTne
  have hmS : m ∈ S := (mem_filter.mp hm).1
  have hmk : k ≤ (S.filter (fun j => d j ≤ d m)).card := (mem_filter.mp hm).2
  -- fewer than k scores are strictly below d m
  have hbelow : (S.filter (fun j => d j < d m)).card < k := by
    by_contra hc
    push Not at hc
    have hne : (S.filter (fun j => d j < d m)).Nonempty := by
      rw [← card_pos]; omega
    obtain ⟨w, hw, hwmax⟩ := (S.filter (fun j => d j < d m)).exists_max_image d hne
    have hwS : w ∈ S := (mem_filter.mp hw).1
    have hwm : d w < d m := (mem_filter.mp hw).2
    have hwT : w ∈ T := by
      refine mem_filter.mpr ⟨hwS, le_trans hc (card_le_card ?_)⟩
      intro j hj
      simp only [mem_filter] at hj ⊢
      exact ⟨hj.1, hwmax j (mem_filter.mpr hj)⟩
    have := hmin w hwT
    linarith
  -- every index with score at most d m is covered
  refine le_trans hmk (card_le_card ?_)
  intro i hi
  simp only [mem_filter] at hi ⊢
  refine ⟨hi.1, lt_of_le_of_lt (card_le_card ?_) hbelow⟩
  intro j hj
  simp only [mem_filter] at hj ⊢
  exact ⟨hj.1, lt_of_lt_of_le hj.2 hi.2⟩

/-- The covered fraction, for any realization: at least `k / (n + 1)`. -/
theorem covered_fraction (S : Finset ι) (d : ι → ℝ) (k : ℕ) (hk : k ≤ S.card) (hS : 0 < S.card) :
    (k : ℝ) / S.card ≤
      ((S.filter (fun i => (S.filter (fun j => d j < d i)).card < k)).card : ℝ) / S.card := by
  apply div_le_div_of_nonneg_right _ (by exact_mod_cast hS.le)
  exact_mod_cast count_covered S d k hk

/-- **The index formula.** For the code's `k = ceil(X - tol)` with `X` the computed
`(n + 1)(1 - alpha)` (`|X - (n+1)(1-alpha)| ≤ err`), `k / (n + 1) ≥ 1 - alpha - (tol + err) / (n + 1)`.
With `tol = 1e-12` and `err ≤ 2^-52 (n + 1)` (two binary64 roundings) the deficit is below
`1e-12 / (n + 1) + 2^-52`; without the tolerance and the rounding, `k = ceil((n+1)(1-alpha))`
gives exactly `k / (n + 1) ≥ 1 - alpha`. -/
theorem k_ge (n : ℕ) (alpha X tol err : ℝ) (hX : |X - (n + 1) * (1 - alpha)| ≤ err) :
    1 - alpha - (tol + err) / (n + 1) ≤ (⌈X - tol⌉ : ℝ) / (n + 1) := by
  have hn : (0 : ℝ) < n + 1 := by positivity
  have hc : X - tol ≤ (⌈X - tol⌉ : ℝ) := Int.le_ceil _
  have hX' := (abs_le.mp hX).1
  have h1 : (n + 1) * (1 - alpha) - (tol + err) ≤ (⌈X - tol⌉ : ℝ) := by linarith
  have h2 := div_le_div_of_nonneg_right h1 hn.le
  have h3 : ((n + 1) * (1 - alpha) - (tol + err)) / (n + 1) = 1 - alpha - (tol + err) / (n + 1) := by
    field_simp
  rw [h3] at h2
  exact h2

/-- Exactly, without tolerance or rounding: `ceil((n+1)(1-alpha)) / (n+1) ≥ 1 - alpha`. -/
theorem k_exact (n : ℕ) (alpha : ℝ) :
    1 - alpha ≤ (⌈(n + 1) * (1 - alpha)⌉ : ℝ) / (n + 1) := by
  have hn : (0 : ℝ) < n + 1 := by positivity
  rw [le_div_iff₀ hn]
  have := Int.le_ceil ((n + 1) * (1 - alpha))
  linarith

/-- `k > n` (the margin is `+inf`, every query covered) iff `(n + 1) alpha < 1`, i.e.
`n < 1 / alpha - 1` (fewer than 124 queries at alpha = 0.008). -/
theorem k_gt_n_iff (n : ℕ) (alpha : ℝ) :
    (n : ℝ) < (n + 1) * (1 - alpha) ↔ (n + 1) * alpha < 1 := by
  constructor <;> intro h <;> nlinarith

end RangeVerify.Conformal
