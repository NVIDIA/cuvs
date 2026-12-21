-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib

/-!
# Target 3: the best-k staging bound and the owning form's re-runs

Code: pair_sink.cuh (`gate_key`, `bound_key`, `passes`), pair_sink.cu (`finalize_best_rows`
lowers `best_bounds` to the `bound_key` of a ranked row's max_k-th pair), owning.cuh
(`range_search_owning`: re-runs, the stall check `kMaxStalledPasses = 2`).

A pair's true best-first key is `(rank, id)` in lexicographic order, `rank : ℕ` (the 32-bit
`best_rank` of its distance, see `RangeVerify/Keys.lean`) and `id : ℤ` (the int64 dataset index,
signed order). The packed 64-bit keys are

    gate  = rank * 2^32 + (id if 0 ≤ id < 2^32 else 0)
    bound = rank * 2^32 + (id if 0 ≤ id < 2^32 else 2^32 - 1)

and a pair is staged only if `gate ≤ b` for its query's bound `b`.
-/

namespace RangeVerify.Rerun

open Finset
open scoped Classical

def W : ℕ := 2 ^ 32

/-- The index half of `gate_key`. -/
def gLow (id : ℤ) : ℕ := if 0 ≤ id ∧ id < (W : ℤ) then id.toNat else 0
/-- The index half of `bound_key`. -/
def hLow (id : ℤ) : ℕ := if 0 ≤ id ∧ id < (W : ℤ) then id.toNat else W - 1

def gate (rank : ℕ) (id : ℤ) : ℕ := rank * W + gLow id
def bound (rank : ℕ) (id : ℤ) : ℕ := rank * W + hLow id

theorem gLow_lt (id : ℤ) : gLow id < W := by
  unfold gLow W; split_ifs with h
  · have := h.2; omega
  · norm_num

theorem hLow_lt (id : ℤ) : hLow id < W := by
  unfold hLow W; split_ifs with h
  · have := h.2; omega
  · norm_num

theorem gLow_le_hLow (id : ℤ) : gLow id ≤ hLow id := by
  unfold gLow hLow W; split_ifs <;> omega

/-- **Key lemma.** If `(r1, i1) ≤ (r2, i2)` lexicographically then `gate r1 i1 ≤ bound r2 i2`. -/
theorem gate_le_bound {r1 r2 : ℕ} {i1 i2 : ℤ} (h : r1 < r2 ∨ (r1 = r2 ∧ i1 ≤ i2)) :
    gate r1 i1 ≤ bound r2 i2 := by
  unfold gate bound
  have g1 := gLow_lt i1
  rcases h with h | ⟨rfl, h⟩
  · have : r1 * W + W ≤ r2 * W := by nlinarith
    omega
  · apply Nat.add_le_add_left
    unfold gLow hLow W at *
    split_ifs with h1 h2 h2 <;> omega

/-- Contrapositive: a gate above a pair's bound means a strictly larger true key. -/
theorem gate_gt_bound {r1 r2 : ℕ} {i1 i2 : ℤ} (h : bound r2 i2 < gate r1 i1) :
    r2 < r1 ∨ (r2 = r1 ∧ i2 < i1) := by
  by_contra hc
  push Not at hc
  have : r1 < r2 ∨ (r1 = r2 ∧ i1 ≤ i2) := by
    rcases Nat.lt_or_ge r1 r2 with h1 | h1
    · exact Or.inl h1
    · right
      have hr : r1 = r2 := by
        rcases Nat.eq_or_lt_of_le h1 with h2 | h2
        · exact h2.symm
        · exact absurd h2 (not_lt.mpr (hc.1))
      exact ⟨hr, hc.2 hr.symm⟩
  exact absurd h (not_lt.mpr (gate_le_bound this))

section Queries

variable {ι : Type*} (rank : ι → ℕ) (idx : ι → ℤ)

/-- Strictly before in the true best-first order. -/
def lt (x y : ι) : Prop := rank x < rank y ∨ (rank x = rank y ∧ idx x < idx y)

/-- `y` is among the `k` best of `S`. -/
def inTopK (S : Finset ι) (k : ℕ) (y : ι) : Prop := (S.filter (fun x => lt rank idx x y)).card < k

theorem lt_trans' {x y z : ι} (h1 : lt rank idx x y) (h2 : lt rank idx y z) : lt rank idx x z := by
  unfold lt at *; omega

/-- **Gate soundness.** `b` is the bound key of a pair `a` of the query such that `k` pairs of
the query (a set `Wt`) have keys at most `a`'s. Then a pair whose gate exceeds `b` has at least
`k` pairs strictly before it: it is not among the `k` best, so staging only the pairs that pass
the gate loses none of the best. -/
theorem gate_sound (All Wt : Finset ι) (k : ℕ) (a : ι) (hWt : Wt ⊆ All) (hk : k ≤ Wt.card)
    (hle : ∀ w ∈ Wt, rank w < rank a ∨ (rank w = rank a ∧ idx w ≤ idx a))
    (x : ι) (hx : bound (rank a) (idx a) < gate (rank x) (idx x)) :
    ¬ inTopK rank idx All k x := by
  unfold inTopK
  have hax := gate_gt_bound hx
  have hsub : Wt ⊆ All.filter (fun w => lt rank idx w x) := by
    intro w hw
    refine mem_filter.mpr ⟨hWt hw, ?_⟩
    unfold lt
    rcases hle w hw with h | ⟨h1, h2⟩ <;> omega
  have := card_le_card hsub
  omega

/-- Every pair among the `k` best passes the gate. -/
theorem topk_passes (All Wt : Finset ι) (k : ℕ) (a : ι) (hWt : Wt ⊆ All) (hk : k ≤ Wt.card)
    (hle : ∀ w ∈ Wt, rank w < rank a ∨ (rank w = rank a ∧ idx w ≤ idx a))
    (x : ι) (hx : inTopK rank idx All k x) : gate (rank x) (idx x) ≤ bound (rank a) (idx a) := by
  by_contra h
  exact gate_sound rank idx All Wt k a hWt hk hle x (not_le.mp h) hx

/-- **The staged subset ranks like the whole answer.** If every pair among the `k` best of `All`
is in `P ⊆ All` (the pairs that pass the gate, all staged when the row is written), then the `k`
best of `P` are those of `All`. -/
theorem topk_of_superset (All P : Finset ι) (k : ℕ) (hP : P ⊆ All)
    (hT : ∀ y ∈ All, inTopK rank idx All k y → y ∈ P) (y : ι) (hy : y ∈ P) :
    inTopK rank idx P k y ↔ inTopK rank idx All k y := by
  unfold inTopK
  constructor
  · intro hPk
    by_contra hAk
    push Not at hAk
    -- a pair of All before y that is not in P, with the smallest key
    have hex : ∃ x ∈ All, lt rank idx x y ∧ x ∉ P := by
      by_contra hno
      push Not at hno
      have : All.filter (fun x => lt rank idx x y) ⊆ P.filter (fun x => lt rank idx x y) := by
        intro x hx
        simp only [mem_filter] at hx ⊢
        exact ⟨hno x hx.1 hx.2, hx.2⟩
      have := card_le_card this
      omega
    let bad := All.filter (fun x => lt rank idx x y ∧ x ∉ P)
    have hbad : bad.Nonempty := by
      obtain ⟨x, hx1, hx2, hx3⟩ := hex
      exact ⟨x, mem_filter.mpr ⟨hx1, hx2, hx3⟩⟩
    obtain ⟨m, hm, hmin⟩ := bad.exists_min_image (fun x => toLex (rank x, idx x)) hbad
    simp only [bad, mem_filter] at hm
    obtain ⟨hmA, hmy, hmP⟩ := hm
    -- m is not among the k best (else it would be in P): k pairs of All precede it
    have hmT : ¬ (All.filter (fun x => lt rank idx x m)).card < k := fun h => hmP (hT m hmA h)
    push Not at hmT
    -- they all precede y and, by minimality of m, they are in P
    have hsub : All.filter (fun x => lt rank idx x m) ⊆ P.filter (fun x => lt rank idx x y) := by
      intro z hz
      simp only [mem_filter] at hz ⊢
      refine ⟨?_, lt_trans' rank idx hz.2 hmy⟩
      by_contra hzP
      have hzbad : z ∈ bad := mem_filter.mpr ⟨hz.1, lt_trans' rank idx hz.2 hmy, hzP⟩
      have hle := hmin z hzbad
      rw [Prod.Lex.toLex_le_toLex] at hle
      have hzm := hz.2
      unfold lt at hzm
      omega
    have := card_le_card hsub
    omega
  · intro hAk
    refine lt_of_le_of_lt (card_le_card ?_) hAk
    intro x hx
    simp only [mem_filter] at hx ⊢
    exact ⟨hP hx.1, hx.2⟩

/-- **Progress of a re-run.** The re-run with bound `b` kept the set `S` (all passed the gate,
`gate ≤ b`), with more than `k` pairs of distinct keys and indices in `[0, 2^32)`. The new bound
is the bound key of the `k`-th ranked kept pair `a` (`#{x ∈ S | key x ≤ key a} ≤ k`). Then the
new bound is strictly below `b`. -/
theorem rerun_lowers_bound (S : Finset ι) (k : ℕ) (b : ℕ)
    (hpass : ∀ x ∈ S, gate (rank x) (idx x) ≤ b)
    (hrange : ∀ x ∈ S, 0 ≤ idx x ∧ idx x < (W : ℤ))
    (hmore : k < S.card) (a : ι) (ha : a ∈ S)
    (hrank : (S.filter (fun x => ¬ lt rank idx a x)).card ≤ k) :
    bound (rank a) (idx a) < b := by
  -- a kept pair strictly after a exists
  have hex : ∃ y ∈ S, lt rank idx a y := by
    by_contra hno
    push Not at hno
    have : S.filter (fun x => ¬ lt rank idx a x) = S := by
      ext x; simp only [mem_filter, and_iff_left_iff_imp]; exact hno x
    rw [this] at hrank
    omega
  obtain ⟨y, hyS, hay⟩ := hex
  have hy := hpass y hyS
  obtain ⟨ha0, haW⟩ := hrange a ha
  obtain ⟨hy0, hyW⟩ := hrange y hyS
  have hba : bound (rank a) (idx a) = rank a * W + (idx a).toNat := by
    unfold bound hLow; simp [ha0, haW]
  have hgy : gate (rank y) (idx y) = rank y * W + (idx y).toNat := by
    unfold gate gLow; simp [hy0, hyW]
  have hWpos : (0 : ℕ) < W := by unfold W; norm_num
  have haWn : (idx a).toNat < W := by omega
  unfold lt at hay
  rcases hay with h | ⟨h1, h2⟩
  · have : rank a * W + W ≤ rank y * W := by nlinarith
    omega
  · rw [hba, h1]; omega


/-- With distinct keys, the `k`-th ranked kept pair (exactly `k - 1` kept pairs before it)
satisfies `rerun_lowers_bound`'s rank condition. Without distinct keys (copies of one pair, or
indices outside `[0, 2^32)` sharing a packed key) it can fail: see `no_progress_with_ties`. -/
theorem kth_rank_ok (S : Finset ι) (k : ℕ) (a : ι) (ha : a ∈ S)
    (hdistinct : ∀ x ∈ S, ∀ y ∈ S, rank x = rank y → idx x = idx y → x = y)
    (hk : (S.filter (fun x => lt rank idx x a)).card + 1 = k) :
    (S.filter (fun x => ¬ lt rank idx a x)).card ≤ k := by
  have hsub : S.filter (fun x => ¬ lt rank idx a x) ⊆ insert a (S.filter (fun x => lt rank idx x a)) := by
    intro x hx
    simp only [mem_filter] at hx
    rw [mem_insert, mem_filter]
    by_cases hxa : x = a
    · exact Or.inl hxa
    · right
      refine ⟨hx.1, ?_⟩
      have hn := hx.2
      unfold lt at hn ⊢
      by_contra hc
      apply hxa
      apply hdistinct x hx.1 a ha <;> omega
  calc (S.filter (fun x => ¬ lt rank idx a x)).card
      ≤ (insert a (S.filter (fun x => lt rank idx x a))).card := card_le_card hsub
    _ ≤ (S.filter (fun x => lt rank idx x a)).card + 1 := card_insert_le _ _
    _ = k := hk

/-- The residual case, as a counterexample to progress without distinct keys: with `k + 1` copies
of one key at the bound, the new bound equals the old one (the driver's stall check then fails the
search; see tla/BestRerun.tla). Likewise for indices outside `[0, 2^32)` tied at one rank, whose
bound keys are all `rank * 2^32 + 2^32 - 1`. -/
theorem no_progress_with_ties (r : ℕ) (i : ℤ) (hi : ¬ (0 ≤ i ∧ i < (W : ℤ))) (i' : ℤ)
    (hi' : ¬ (0 ≤ i' ∧ i' < (W : ℤ))) : bound r i = bound r i' ∧ gate r i' ≤ bound r i := by
  have e1 : hLow i = W - 1 := by unfold hLow; rw [if_neg hi]
  have e2 : hLow i' = W - 1 := by unfold hLow; rw [if_neg hi']
  have e3 : gLow i' = 0 := by unfold gLow; rw [if_neg hi']
  unfold bound gate
  rw [e1, e2, e3]
  omega

end Queries

/-!
## Termination of the driver loop

Each pass of `range_search_owning` either makes progress (a query completes, an incomplete
query's candidate capacity grows, or an overflowed query's bound strictly lowers) or stalls;
the driver throws at the second consecutive stalled pass. Progress strictly decreases a natural
measure (pending queries, the sum of the 64-bit bounds, the capacity headroom below the index's
largest candidate capacity), and a stalled pass does not increase it. Then the loop runs at most
`2 μ₀ + 2` passes.
-/

/-- **Termination.** Passes `0 .. N-1`; `prog i` says pass `i` made progress. Progress drops the
measure, a stall does not raise it, and no two consecutive passes stall (the driver throws at the
second). Then `N ≤ 2 μ(0) + 1`. -/
theorem passes_bounded (μ : ℕ → ℕ) (prog : ℕ → Bool) (N : ℕ)
    (hprog : ∀ i < N, prog i = true → μ (i + 1) < μ i)
    (hstall : ∀ i < N, prog i = false → μ (i + 1) ≤ μ i)
    (hnd : ∀ i, i + 1 < N → prog i = true ∨ prog (i + 1) = true) :
    N ≤ 2 * μ 0 + 1 := by
  have step2 : ∀ i, i + 2 ≤ N → μ (i + 2) < μ i := by
    intro i hi
    rcases hnd i (by omega) with h | h
    · have a := hprog i (by omega) h
      have b : μ (i + 2) ≤ μ (i + 1) := by
        cases hb : prog (i + 1)
        · exact hstall (i + 1) (by omega) hb
        · exact le_of_lt (hprog (i + 1) (by omega) hb)
      omega
    · have b : μ (i + 2) < μ (i + 1) := hprog (i + 1) (by omega) h
      have a : μ (i + 1) ≤ μ i := by
        cases ha : prog i
        · exact hstall i (by omega) ha
        · exact le_of_lt (hprog i (by omega) ha)
      omega
  have key : ∀ j, 2 * j ≤ N → μ (2 * j) + j ≤ μ 0 := by
    intro j
    induction j with
    | zero => intro; simp
    | succ j ih =>
        intro hj
        have h1 := ih (by omega)
        have h2 := step2 (2 * j) (by omega)
        have e : 2 * (j + 1) = 2 * j + 2 := by ring
        rw [e]
        omega
  have := key (N / 2) (by omega)
  omega

end RangeVerify.Rerun
