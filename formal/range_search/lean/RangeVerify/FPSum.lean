-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib

/-!
# Floating-point summation bound used by the margin certificates (targets 1 and 2)

Standard rounding model: every rounded operation returns `w` with `|w - v| ≤ u |v|`, where `v`
is the exact result of the operation on its (already rounded) operands; no overflow, and no
underflow below the normal range (gradual underflow would add an absolute term; see fp/MARGIN.md).

A computation is a binary tree: leaves are exact terms, `add` is an exact addition of two
computed values, and `rnd` is one rounding. Then `fl(a + b) = rnd (add a b)`,
`fmaf(a, b, c) = rnd (add (leaf (a b)) c)` (the product is exact inside an FMA) and, without
FMA, `fl(fl(a b) + c) = rnd (add (rnd (leaf (a b))) c)`.

`tree_error`: if every leaf passes through at most `n` roundings, the computed value is within
`γ_n · Σ |leaves|` of the exact value, `γ_n = n u / (1 - n u)` (Higham, Lemma 3.1 / 3.3 style).

The exact level's warp sum (search_kernels.cuh, exact_kernel) is, for lane 0: per lane an FMA
chain over dimensions `l, l + 32, ...` (at most `K = ceil(dim / 32)` terms), then a 5-level xor
butterfly, a balanced binary tree of `rnd (add _ _)` over the 32 lane sums. So every term passes
through at most `K + 5` roundings with FMA (`K + 6` with separate multiply and add).
-/

namespace RangeVerify.FP

inductive RTree where
  | leaf : ℝ → RTree
  | add : RTree → RTree → RTree
  | rnd : RTree → RTree

namespace RTree

/-- The exact value. -/
noncomputable def ex : RTree → ℝ
  | leaf a => a
  | add a b => ex a + ex b
  | rnd a => ex a

/-- The sum of the absolute values of the leaves. -/
noncomputable def absSum : RTree → ℝ
  | leaf a => |a|
  | add a b => absSum a + absSum b
  | rnd a => absSum a

/-- The largest number of roundings on a path from a leaf to the root. -/
def depth : RTree → ℕ
  | leaf _ => 0
  | add a b => max (depth a) (depth b)
  | rnd a => depth a + 1

theorem abs_ex_le (t : RTree) : |ex t| ≤ absSum t := by
  induction t with
  | leaf a => simp [ex, absSum]
  | add a b iha ihb =>
      simp only [ex, absSum]
      exact le_trans (abs_add_le _ _) (add_le_add iha ihb)
  | rnd a iha => simpa [ex, absSum] using iha

theorem absSum_nonneg (t : RTree) : 0 ≤ absSum t := le_trans (abs_nonneg _) (abs_ex_le t)

end RTree

open RTree

/-- The values a computation may return under the rounding model with unit roundoff `u`. -/
inductive Computes (u : ℝ) : RTree → ℝ → Prop where
  | leaf (a : ℝ) : Computes u (.leaf a) a
  | add {a b : RTree} {va vb : ℝ} :
      Computes u a va → Computes u b vb → Computes u (.add a b) (va + vb)
  | rnd {a : RTree} {va w : ℝ} :
      Computes u a va → |w - va| ≤ u * |va| → Computes u (.rnd a) w

/-- `γ_n = n u / (1 - n u)`. -/
noncomputable def gam (u : ℝ) (n : ℕ) : ℝ := n * u / (1 - n * u)

theorem gam_nonneg {u : ℝ} {n : ℕ} (hu : 0 ≤ u) (h : (n : ℝ) * u < 1) : 0 ≤ gam u n := by
  unfold gam
  apply div_nonneg (mul_nonneg (Nat.cast_nonneg n) hu)
  linarith

theorem gam_step {u : ℝ} {m : ℕ} (hu : 0 ≤ u) (h : ((m + 1 : ℕ) : ℝ) * u < 1) :
    u + gam u m * (1 + u) ≤ gam u (m + 1) := by
  unfold gam
  push_cast at h ⊢
  have h1 : 0 < 1 - (m : ℝ) * u := by nlinarith
  have h2 : 0 < 1 - ((m : ℝ) + 1) * u := by linarith
  rw [div_mul_eq_mul_div, ← sub_nonneg]
  have key : ((m:ℝ) + 1) * u / (1 - ((m:ℝ) + 1) * u) - (u + (m:ℝ) * u * (1 + u) / (1 - (m:ℝ) * u))
      = ((m:ℝ) + 1) * u * u / ((1 - ((m:ℝ) + 1) * u) * (1 - (m:ℝ) * u)) := by
    field_simp
    ring
  rw [key]
  apply div_nonneg
  · have : (0:ℝ) ≤ (m:ℝ) + 1 := by positivity
    positivity
  · exact le_of_lt (mul_pos h2 h1)

theorem gam_mono {u : ℝ} {m n : ℕ} (hu : 0 ≤ u) (hmn : m ≤ n) (h : (n : ℝ) * u < 1) :
    gam u m ≤ gam u n := by
  unfold gam
  have hmn' : (m : ℝ) ≤ n := by exact_mod_cast hmn
  have hm : (m : ℝ) * u ≤ n * u := mul_le_mul_of_nonneg_right hmn' hu
  have h1 : 0 < 1 - (n : ℝ) * u := by linarith
  have h2 : 0 < 1 - (m : ℝ) * u := by linarith
  rw [div_le_div_iff₀ h2 h1]
  nlinarith [mul_nonneg (Nat.cast_nonneg m) hu]

/-- **The summation bound.** -/
theorem tree_error {u : ℝ} (hu : 0 ≤ u) {t : RTree} {v : ℝ} (hc : Computes u t v) :
    ∀ n : ℕ, depth t ≤ n → (n : ℝ) * u < 1 → |v - ex t| ≤ gam u n * absSum t := by
  induction hc with
  | leaf a =>
      intro n _ hn
      simp only [ex, sub_self, abs_zero]
      exact mul_nonneg (gam_nonneg hu hn) (absSum_nonneg _)
  | @add a b va vb _ _ iha ihb =>
      intro n hd hn
      simp only [depth, max_le_iff] at hd
      have h1 := iha n hd.1 hn
      have h2 := ihb n hd.2 hn
      simp only [ex, absSum]
      calc |va + vb - (ex a + ex b)| = |(va - ex a) + (vb - ex b)| := by ring_nf
        _ ≤ |va - ex a| + |vb - ex b| := abs_add_le _ _
        _ ≤ gam u n * absSum a + gam u n * absSum b := add_le_add h1 h2
        _ = gam u n * (absSum a + absSum b) := by ring
  | @rnd a va w _ hw iha =>
      intro n hd hn
      simp only [depth] at hd
      obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
      have hm : depth a ≤ m := by omega
      have hmu : (m : ℝ) * u < 1 := by
        have : (m : ℝ) ≤ ((m + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.le_succ m
        nlinarith
      have ih := iha m hm hmu
      have hex := abs_ex_le a
      have hA := absSum_nonneg a
      have hg := gam_nonneg hu hmu
      have hva : |va| ≤ absSum a + gam u m * absSum a := by
        have : |va| ≤ |va - ex a| + |ex a| := by
          have := abs_add_le (va - ex a) (ex a); simpa using this
        linarith
      simp only [ex, absSum]
      calc |w - ex a| = |(w - va) + (va - ex a)| := by ring_nf
        _ ≤ |w - va| + |va - ex a| := abs_add_le _ _
        _ ≤ u * |va| + gam u m * absSum a := add_le_add hw ih
        _ ≤ u * (absSum a + gam u m * absSum a) + gam u m * absSum a := by
            have := mul_le_mul_of_nonneg_left hva hu; linarith
        _ = (u + gam u m * (1 + u)) * absSum a := by ring
        _ ≤ gam u (m + 1) * absSum a :=
            mul_le_mul_of_nonneg_right (gam_step hu hn) hA

/-! ## The exact level's warp sum -/

/-- A lane's FMA chain `s = fmaf(a_j, b_j, s)` from `s = 0` (terms are the exact products). -/
def fmaChain : List ℝ → RTree
  | [] => .leaf 0
  | a :: rest => .rnd (.add (.leaf a) (fmaChain rest))

/-- The same chain without FMA: the product is rounded, then the sum. -/
def mulAddChain : List ℝ → RTree
  | [] => .leaf 0
  | a :: rest => .rnd (.add (.rnd (.leaf a)) (mulAddChain rest))

theorem depth_fmaChain (l : List ℝ) : depth (fmaChain l) = l.length := by
  induction l with
  | nil => rfl
  | cons a rest ih => simp [fmaChain, depth, ih]

theorem depth_mulAddChain (l : List ℝ) : depth (mulAddChain l) ≤ l.length + 1 := by
  induction l with
  | nil => simp [mulAddChain, depth]
  | cons a rest ih => simp [mulAddChain, depth]; omega

theorem absSum_fmaChain (l : List ℝ) : absSum (fmaChain l) = (l.map (fun a => |a|)).sum := by
  induction l with
  | nil => simp [fmaChain, absSum]
  | cons a rest ih => simp [fmaChain, absSum, ih]

theorem ex_fmaChain (l : List ℝ) : ex (fmaChain l) = l.sum := by
  induction l with
  | nil => simp [fmaChain, ex]
  | cons a rest ih => simp [fmaChain, ex, ih]

theorem absSum_mulAddChain (l : List ℝ) :
    absSum (mulAddChain l) = (l.map (fun a => |a|)).sum := by
  induction l with
  | nil => simp [mulAddChain, absSum]
  | cons a rest ih => simp [mulAddChain, absSum, ih]

theorem ex_mulAddChain (l : List ℝ) : ex (mulAddChain l) = l.sum := by
  induction l with
  | nil => simp [mulAddChain, ex]
  | cons a rest ih => simp [mulAddChain, ex, ih]

/-- A balanced tree of `rnd (add _ _)` over the lanes `f 0, ..., f (2^j - 1)`: the shape of a
`j`-level butterfly reduction (the xor butterfly pairs other lanes first; any pairing order gives
the same depth and the same multiset of leaves). -/
def bal : ℕ → (ℕ → RTree) → RTree
  | 0, f => f 0
  | j + 1, f => .rnd (.add (bal j f) (bal j (fun i => f (i + 2 ^ j))))

theorem depth_bal (j : ℕ) (f : ℕ → RTree) (K : ℕ) (hK : ∀ i, depth (f i) ≤ K) :
    depth (bal j f) ≤ K + j := by
  induction j generalizing f with
  | zero => simpa [bal] using hK 0
  | succ j ih =>
      simp only [bal, depth]
      have h1 := ih f hK
      have h2 := ih (fun i => f (i + 2 ^ j)) (fun i => hK _)
      omega

theorem absSum_bal (j : ℕ) (f : ℕ → RTree) :
    absSum (bal j f) = ∑ i ∈ Finset.range (2 ^ j), absSum (f i) := by
  induction j generalizing f with
  | zero => simp [bal]
  | succ j ih =>
      simp only [bal, absSum, ih, pow_succ, mul_two]
      rw [Finset.sum_range_add]
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      rw [add_comm]

theorem ex_bal (j : ℕ) (f : ℕ → RTree) :
    ex (bal j f) = ∑ i ∈ Finset.range (2 ^ j), ex (f i) := by
  induction j generalizing f with
  | zero => simp [bal]
  | succ j ih =>
      simp only [bal, ex, ih, pow_succ, mul_two]
      rw [Finset.sum_range_add]
      congr 1
      apply Finset.sum_congr rfl
      intro i _
      rw [add_comm]

/-- **The exact level's fp32 dot product** (inner product: terms `q_i x_i`; squared L2: terms
`df_i^2`; the cosine row norm: `x_i^2`): with at most `K` terms per lane and FMA, the computed
lane-0 value is within `γ_{K+5} Σ |terms|` of the exact sum. -/
theorem warp_fma_sum_error {u : ℝ} (hu : 0 ≤ u) (lanes : ℕ → List ℝ) (K : ℕ)
    (hK : ∀ l, (lanes l).length ≤ K) (hn : ((K + 5 : ℕ) : ℝ) * u < 1) (v : ℝ)
    (hc : Computes u (bal 5 (fun l => fmaChain (lanes l))) v) :
    |v - ∑ l ∈ Finset.range 32, (lanes l).sum| ≤
      gam u (K + 5) * ∑ l ∈ Finset.range 32, ((lanes l).map (fun a => |a|)).sum := by
  have hd : depth (bal 5 (fun l => fmaChain (lanes l))) ≤ K + 5 :=
    depth_bal 5 _ K (fun i => by rw [depth_fmaChain]; exact hK i)
  have := tree_error hu hc (K + 5) hd hn
  rw [ex_bal, absSum_bal] at this
  simpa [ex_fmaChain, absSum_fmaChain] using this

/-- The same without FMA (separate rounded multiply and add): `γ_{K+6}`. -/
theorem warp_mul_add_sum_error {u : ℝ} (hu : 0 ≤ u) (lanes : ℕ → List ℝ) (K : ℕ)
    (hK : ∀ l, (lanes l).length ≤ K) (hn : ((K + 6 : ℕ) : ℝ) * u < 1) (v : ℝ)
    (hc : Computes u (bal 5 (fun l => mulAddChain (lanes l))) v) :
    |v - ∑ l ∈ Finset.range 32, (lanes l).sum| ≤
      gam u (K + 6) * ∑ l ∈ Finset.range 32, ((lanes l).map (fun a => |a|)).sum := by
  have hd : depth (bal 5 (fun l => mulAddChain (lanes l))) ≤ K + 6 := by
    have := depth_bal 5 (fun l => mulAddChain (lanes l)) (K + 1)
      (fun i => le_trans (depth_mulAddChain _) (by have := hK i; omega))
    omega
  have := tree_error hu hc (K + 6) hd hn
  rw [ex_bal, absSum_bal] at this
  simpa [ex_mulAddChain, absSum_mulAddChain] using this

/-- `(1 + γ_a)(1 + γ_b) ≤ 1 + γ_{a+b}` (combining two error factors). -/
theorem gam_compose {u : ℝ} {a b : ℕ} (hu : 0 ≤ u) (h : ((a + b : ℕ) : ℝ) * u < 1) :
    gam u a + gam u b + gam u a * gam u b ≤ gam u (a + b) := by
  unfold gam
  push_cast at h ⊢
  have ha : (0:ℝ) ≤ a * u := mul_nonneg (Nat.cast_nonneg a) hu
  have hb : (0:ℝ) ≤ b * u := mul_nonneg (Nat.cast_nonneg b) hu
  set x := (a : ℝ) * u
  set y := (b : ℝ) * u
  have hxy : ((a : ℝ) + b) * u = x + y := by ring
  rw [hxy] at h ⊢
  have h1 : 0 < 1 - x := by linarith
  have h2 : 0 < 1 - y := by linarith
  have h3 : 0 < 1 - (x + y) := by linarith
  rw [← sub_nonneg]
  have key : (x + y) / (1 - (x + y)) - (x / (1 - x) + y / (1 - y) + x / (1 - x) * (y / (1 - y)))
      = x * y / ((1 - (x + y)) * (1 - x) * (1 - y)) := by
    field_simp
    ring
  rw [key]
  apply div_nonneg (mul_nonneg ha hb)
  positivity

/-- **Squared L2 terms.** With `df_i = fl(x_i - q_i) = d_i (1 + δ_i)`, `|δ_i| ≤ u`, the fp32 sum
of the `df_i^2` (a tree of depth `m`) is within `γ_{m+2}` (relative) of `Σ d_i^2`. -/
theorem l2_sum_error {u : ℝ} (hu : 0 ≤ u) (m : ℕ) (hn : ((m + 2 : ℕ) : ℝ) * u < 1)
    (S S' v : ℝ) (hS : 0 ≤ S) (hS' : |S' - S| ≤ gam u 2 * S) (hv : |v - S'| ≤ gam u m * S') :
    |v - S| ≤ gam u (m + 2) * S := by
  have hm : ((m : ℕ) : ℝ) * u < 1 := by
    have : ((m : ℕ) : ℝ) ≤ ((m + 2 : ℕ) : ℝ) := by exact_mod_cast (by omega : m ≤ m + 2)
    nlinarith
  have h2 : ((2 : ℕ) : ℝ) * u < 1 := by
    have : ((2 : ℕ) : ℝ) ≤ ((m + 2 : ℕ) : ℝ) := by exact_mod_cast (by omega : 2 ≤ m + 2)
    nlinarith
  have g2 := gam_nonneg hu h2
  have gm := gam_nonneg hu hm
  have hc := gam_compose (a := m) (b := 2) hu hn
  have hS'le : S' ≤ S + gam u 2 * S := by have := (abs_le.mp hS').2; linarith
  calc |v - S| = |(v - S') + (S' - S)| := by ring_nf
    _ ≤ |v - S'| + |S' - S| := abs_add_le _ _
    _ ≤ gam u m * S' + gam u 2 * S := add_le_add hv hS'
    _ ≤ gam u m * (S + gam u 2 * S) + gam u 2 * S := by
        have := mul_le_mul_of_nonneg_left hS'le gm; linarith
    _ = (gam u m + gam u 2 + gam u m * gam u 2) * S := by ring
    _ ≤ gam u (m + 2) * S := mul_le_mul_of_nonneg_right hc hS

/-- `(1 + δ)^2` with `|δ| ≤ u` is within `γ_2` of 1 (the squared rounded difference). -/
theorem sq_rounding {u δ : ℝ} (hu : 0 ≤ u) (h2 : 2 * u < 1) (hδ : |δ| ≤ u) :
    |(1 + δ) ^ 2 - 1| ≤ gam u 2 := by
  unfold gam
  push_cast
  have h1 : 0 < 1 - 2 * u := by linarith
  rw [le_div_iff₀ h1]
  have hd := abs_le.mp hδ
  have e : (1 + δ) ^ 2 - 1 = δ * (2 + δ) := by ring
  rw [e, abs_mul]
  have : |2 + δ| ≤ 2 + u := by rw [abs_le]; constructor <;> linarith
  have hb : |δ| * |2 + δ| ≤ u * (2 + u) :=
    mul_le_mul hδ this (abs_nonneg _) hu
  have hb2 := mul_le_mul_of_nonneg_right hb (le_of_lt h1)
  have h3 : u * (2 + u) * (1 - 2 * u) ≤ 2 * u := by
    nlinarith [mul_nonneg hu hu, mul_nonneg (mul_nonneg hu hu) hu]
  linarith

end RangeVerify.FP
