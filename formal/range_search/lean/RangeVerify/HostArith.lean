-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib

/-!
# Target 6: host arithmetic (the planner's int32 unit bound, staging and owning-driver sizes)

Over ℕ / ℤ (unbounded); the int64 / uint64 no-overflow conclusions follow from the explicit
bounds proved here (every intermediate below 2^62 or 2^63).

## The planner (scan_planner.hpp `plan_batch`, probe_plan.cuh `checked_unit_capacity`)

`g n` is the group of the last bucket of the plan `plan_scan_kernel` gives a batch of `n` queries
(`last_queries_per_unit`, a fixed configuration), `c n = ceil(n / g n)`; it equals
`max_list_groups(n)`, the most query groups of one list, which plan_batch's loop tests (E1). Facts
E1, F1 and F3 about the transcribed `plan_scan_kernel` and `max_list_groups` are checked
exhaustively over every configuration in `esbmc/plan_groups_exhaustive.c` (17,408 configurations,
n ≤ 524,280 = plan_batch's cap); they are hypotheses here.
-/

namespace RangeVerify.HostArith

def M : ℕ := 2 ^ 31 - 1

/-- Query groups of a batch. -/
def c (g : ℕ → ℕ) (n : ℕ) : ℕ := (n + g n - 1) / g n

/-- plan_batch's loop (3 iterations), from `m0` (its first three caps applied), with
`F = M / per_grp`: shrink to `g m * F` while `m > g m * F`. -/
def loop (g : ℕ → ℕ) (F : ℕ) : ℕ → ℕ → ℕ
  | 0, m => max 1 m
  | i + 1, m => if m ≤ g m * F then max 1 m else loop g F i (max 1 (g m * F))

/-- Under the documented bounds (`n_rows < 2^31`, `n_lists ≤ 2^24`), `per_grp ≤ 2^25` and
`F = M / per_grp ≥ 63`. -/
theorem F_ge_63 (n_rows n_lists : ℕ) (h1 : n_rows < 2 ^ 31) (h2 : n_lists ≤ 2 ^ 24)
    (h3 : 1 ≤ n_lists) :
    let per_grp := (n_rows + 127) / 128 + n_lists
    per_grp ≤ 2 ^ 25 ∧ 63 ≤ M / per_grp ∧ 0 < per_grp := by
  intro per_grp
  have ha : (n_rows + 127) / 128 ≤ 2 ^ 24 := by
    rw [Nat.div_le_iff_le_mul_add_pred (by norm_num)]; norm_num; omega
  have hp : per_grp ≤ 2 ^ 25 := by show (n_rows + 127) / 128 + n_lists ≤ 2 ^ 25; omega
  have hpos : 0 < per_grp := by show 0 < (n_rows + 127) / 128 + n_lists; omega
  refine ⟨hp, ?_, hpos⟩
  calc 63 = M / 2 ^ 25 := by norm_num [M]
    _ ≤ M / per_grp := Nat.div_le_div_left hp hpos

theorem c_le_of_le_mul (g : ℕ → ℕ) (F m : ℕ) (hg : 0 < g m) (h : m ≤ g m * F) : c g m ≤ F := by
  unfold c
  rw [Nat.div_le_iff_le_mul_add_pred hg]
  have : m ≤ F * g m := by rw [mul_comm]; exact h
  omega

/-- **The planner bound.** If `F ≥ 63` (`F_ge_63`), every group is positive, and
F1: `c b ≤ max 16 (c m)` for `b ≤ m` (the group count of a smaller batch is at most 16 or that of
the larger), F3: `g n ≥ g n0` whenever `n ≥ 63 g n0`, then the loop's result `m` satisfies, for
every batch `b ≤ m`: `c b ≤ F`, so `c b * per_grp ≤ M` (`checked_unit_capacity` passes). -/
theorem plan_bound (g : ℕ → ℕ) (F m0 : ℕ) (hF : 63 ≤ F) (hg : ∀ n, 0 < g n)
    (F1 : ∀ b m, 1 ≤ b → b ≤ m → c g b ≤ max 16 (c g m))
    (F3 : ∀ n0 n, 63 * g n0 ≤ n → g n0 ≤ g n) (hm0 : 1 ≤ m0) :
    ∀ b, 1 ≤ b → b ≤ loop g F 3 m0 → c g b ≤ F := by
  -- the loop stops by its second iteration with m ≤ g m * F
  have key : loop g F 3 m0 ≤ g (loop g F 3 m0) * F ∧ 1 ≤ loop g F 3 m0 := by
    simp only [loop]
    by_cases h0 : m0 ≤ g m0 * F
    · simp only [h0, if_true]
      rw [max_eq_right hm0]; exact ⟨h0, hm0⟩
    · simp only [h0, if_false]
      have hm1 : 1 ≤ g m0 * F := by have := hg m0; nlinarith
      rw [max_eq_right hm1]
      have hge : g m0 ≤ g (g m0 * F) := F3 m0 _ (by nlinarith)
      have h1 : g m0 * F ≤ g (g m0 * F) * F := Nat.mul_le_mul_right F hge
      simp only [h1, if_true]
      rw [max_eq_right hm1]
      exact ⟨h1, hm1⟩
  intro b hb hbm
  have hcm := c_le_of_le_mul g F _ (hg _) key.1
  have := F1 b _ hb hbm
  omega

/-!
## Staging and the owning driver (pair_sink.cuh, owning.cuh)
-/

/-- `staging_capacity(res, capacity, n_queries, max_k)`: with a cap,
`k > c / nq ? c : min(c, nq * k)`; the product is formed only when `k ≤ c / nq`, so `nq * k ≤ c`
(no overflow), and the result is at most `c` and at most `nq * k`. -/
theorem staging_cap (cap nq k : ℕ) (hnq : 0 < nq) :
    let r := if k > cap / nq then cap else min cap (nq * k)
    r ≤ cap ∧ r ≤ nq * k ∨ (k > cap / nq ∧ r = cap ∧ cap < nq * k) := by
  intro r
  by_cases h : k > cap / nq
  · right
    refine ⟨h, if_pos h, ?_⟩
    have : cap / nq < k := h
    rw [Nat.div_lt_iff_lt_mul hnq] at this
    rw [mul_comm]; exact this
  · left
    have hr : r = min cap (nq * k) := if_neg h
    rw [hr]
    exact ⟨min_le_left _ _, min_le_right _ _⟩

theorem staging_product_fits (cap nq k : ℕ) (hnq : 0 < nq) (h : ¬ k > cap / nq) : nq * k ≤ cap := by
  push Not at h
  calc nq * k ≤ nq * (cap / nq) := Nat.mul_le_mul_left nq h
    _ ≤ cap := Nat.mul_div_le cap nq

/-- `stage_count`: a push of `n` pairs to a query that had `old` stages
`old ≥ k ? 0 : min(n, k - old)`; at most `k` pairs are ever staged per query. -/
theorem stage_count_le (old n k : ℕ) :
    let s := if old ≥ k then 0 else (if k - old < n then k - old else n)
    s ≤ n ∧ (old < k → old + s ≤ k) := by
  intro s
  by_cases h : old ≥ k
  · have : s = 0 := if_pos h
    omega
  · have hs : s = (if k - old < n then k - old else n) := if_neg h
    split_ifs at hs <;> omega

/-- Owning driver: the first capped call reserves `nq * k` slots only when `k ≤ budget / nq`,
so the product is at most the budget (`budget ≤ 2^62` in the code). -/
theorem first_call_fits (budget nq k : ℕ) (hnq : 0 < nq) (h : k ≤ budget / nq) :
    nq * k ≤ budget := staging_product_fits budget nq k hnq (by omega)

/-- Owning driver: the budget is at most the staging capacity of the free workspace
(`free / 2 / 20` pairs, `free < 2^64` bytes), hence below `2^59`; an incomplete query's next size
`max(c, min(2c + 64, budget))` and the chunk sums `total + pairs` (each at most the budget) then stay
far below `2^63`: no int64 overflow. -/
theorem rerun_sizes (free c budget total pairs : ℕ) (hfree : free < 2 ^ 64)
    (hb : budget ≤ free / 2 / 20) (hc : c < 2 ^ 40) (ht : total ≤ budget) (hp : pairs ≤ budget) :
    budget < 2 ^ 59 ∧ max c (min (2 * c + 64) budget) < 2 ^ 63 ∧ total + pairs < 2 ^ 63 := by
  have hb59 : budget < 2 ^ 59 := by
    have : free / 2 / 20 < 2 ^ 59 := by omega
    omega
  refine ⟨hb59, ?_, by omega⟩
  have : min (2 * c + 64) budget ≤ budget := min_le_right _ _
  rcases le_total c (min (2 * c + 64) budget) with h | h
  · rw [max_eq_right h]; omega
  · rw [max_eq_left h]; omega

/-- finalize_rows' row ends: `n_in + Σ_{q < r} min(count_q, k)` fits int64 whenever
`n_in + n_queries · min(n_rows, k) < 2^63` (each count is at most `n_rows`). Without that
precondition the sum can reach `2^63` only with about 2^63 pairs found (FINDINGS.md, HA-1). -/
theorem row_end_fits (n_in nq n_rows k : ℕ) (counts : ℕ → ℕ) (hcnt : ∀ q, counts q ≤ n_rows)
    (hpre : n_in + nq * min n_rows k < 2 ^ 63) (r : ℕ) (hr : r ≤ nq) :
    n_in + ∑ q ∈ Finset.range r, min (counts q) k < 2 ^ 63 := by
  have h1 : ∑ q ∈ Finset.range r, min (counts q) k ≤ r * min n_rows k := by
    calc ∑ q ∈ Finset.range r, min (counts q) k ≤ ∑ _q ∈ Finset.range r, min n_rows k :=
          Finset.sum_le_sum (fun q _ => min_le_min (hcnt q) (le_refl k))
      _ = r * min n_rows k := by simp
  have h2 : r * min n_rows k ≤ nq * min n_rows k := Nat.mul_le_mul_right _ hr
  omega

/-- The index-owned pinned allocations (bitplane_index.cu: `pinned_arrays::allocate(n)`,
`bytes = n * sizeof(V)`, with `n` from `code_bytes` and `fp32_factor_levels(..) * n_rows * 4`): for
`n_rows < 2^31`, padded dim `≤ 4096`, at most 8 levels of at most 8 bits, the code bytes stay below
`2^47` and the factor bytes below `2^39`, far inside int64 and size_t (no overflow in the int64
products of code_bytes either: `n_rows · pd · bits < 2^46`). -/
theorem pinned_alloc_sizes (n_rows pd : ℕ) (bits : Fin 8 → ℕ) (h1 : n_rows < 2 ^ 31)
    (h2 : pd ≤ 4096) (h3 : ∀ k, bits k ≤ 8) (levels : ℕ) (hl : levels ≤ 8) :
    (∀ k, n_rows * pd * bits k < 2 ^ 46) ∧
      (∑ k : Fin 8, n_rows * pd * bits k / 8) < 2 ^ 47 ∧ levels * n_rows * 4 * 4 < 2 ^ 39 := by
  have hk : ∀ k, n_rows * pd * bits k < 2 ^ 46 := by
    intro k
    have hb := h3 k
    have : n_rows * pd ≤ n_rows * 4096 := Nat.mul_le_mul_left _ h2
    have : n_rows * pd * bits k ≤ n_rows * 4096 * 8 :=
      Nat.mul_le_mul (by assumption) hb
    omega
  refine ⟨hk, ?_, ?_⟩
  · have : ∀ k : Fin 8, n_rows * pd * bits k / 8 < 2 ^ 43 := by
      intro k; have := hk k; omega
    calc (∑ k : Fin 8, n_rows * pd * bits k / 8) ≤ ∑ _k : Fin 8, (2 ^ 43 - 1) :=
          Finset.sum_le_sum (fun k _ => by have := this k; omega)
      _ < 2 ^ 47 := by simp
  · have : levels * n_rows ≤ 8 * n_rows := Nat.mul_le_mul_right _ hl
    omega

/-! ## The probe plan's unit capacity with buckets (probe_plan.cuh / probe_plan.cu)

A list `l` probed by `c l` queries, of `s l` rows, has `cdiv (s l) rpu` row tiles and
`cdiv (c l) qpu_l` query groups, `qpu_l` the group of the list's bucket (`queries_per_unit` for
bucket 0, `bucket_queries_per_unit[k - 1]` for bucket `k`, the buckets chosen by the list's count);
its units are tiles times groups (`plan_scan`, `plan_fill`). `units_le_capacity` bounds them by the
bucket-0 sizing `cdiv n qpu * (cdiv total_rows rpu + n_lists)`, given groups that do not decrease
from bucket 0 on (which `checked_unit_capacity` requires); `units_le_capacity_groups` bounds them
by the sizing the code uses, `max_list_groups(n) * (cdiv total_rows rpu + n_lists)`.-/

/-- Ceiling division as the code computes it (`div_rounding_up`, or the shift for a power of two). -/
def cdiv (a b : ℕ) : ℕ := (a + b - 1) / b

theorem cdiv_le_div_succ (a b : ℕ) (hb : 0 < b) : cdiv a b ≤ a / b + 1 := by
  unfold cdiv
  have h1 : (a + b - 1) / b ≤ (a + b) / b := Nat.div_le_div_right (by omega)
  have h2 : (a + b) / b = a / b + 1 := Nat.add_div_right a hb
  omega

theorem le_mul_cdiv (a q : ℕ) (hq : 0 < q) : a ≤ cdiv a q * q := by
  unfold cdiv
  have := Nat.lt_div_mul_add (a := a + q - 1) hq
  omega

/-- More queries per unit never means more groups. -/
theorem cdiv_anti (a q d : ℕ) (hq : 0 < q) (hqd : q ≤ d) : cdiv a d ≤ cdiv a q := by
  have hd : 0 < d := lt_of_lt_of_le hq hqd
  have h1 := le_mul_cdiv a q hq
  have h2 : cdiv a q * q ≤ cdiv a q * d := Nat.mul_le_mul_left _ hqd
  unfold cdiv at *
  rw [Nat.div_le_iff_le_mul_add_pred hd]
  have : a + d - 1 ≤ (a + q - 1) / q * d + (d - 1) := by omega
  rw [mul_comm d]; exact this

theorem cdiv_mono (a a' q : ℕ) (h : a ≤ a') : cdiv a q ≤ cdiv a' q := by
  unfold cdiv; exact Nat.div_le_div_right (by omega)

/-- The row tiles of all lists: at most `cdiv total_rows rpu + n_lists`. -/
theorem sum_tiles_le {ι : Type*} (L : Finset ι) (s : ι → ℕ) (r : ℕ) (hr : 0 < r) :
    ∑ l ∈ L, cdiv (s l) r ≤ cdiv (∑ l ∈ L, s l) r + L.card := by
  have h1 : ∑ l ∈ L, cdiv (s l) r ≤ ∑ l ∈ L, (s l / r + 1) :=
    Finset.sum_le_sum (fun l _ => cdiv_le_div_succ (s l) r hr)
  have h2 : ∑ l ∈ L, (s l / r + 1) = (∑ l ∈ L, s l / r) + L.card := by
    rw [Finset.sum_add_distrib]; simp
  have h3 : (∑ l ∈ L, s l / r) ≤ (∑ l ∈ L, s l) / r := by
    rw [Nat.le_div_iff_mul_le hr, Finset.sum_mul]
    exact Finset.sum_le_sum (fun l _ => Nat.div_mul_le_self (s l) r)
  have h4 : (∑ l ∈ L, s l) / r ≤ cdiv (∑ l ∈ L, s l) r := by
    unfold cdiv; exact Nat.div_le_div_right (by omega)
  omega

/-- **Unit capacity, bucket-0 sizing.** With two groups, the units of the lists in the bucket with
the larger group (`dense`) and of the others together are at most the capacity computed with the
smaller group, when every list is probed by at most `n` queries (the batch). The capacity the code
computes for any number of buckets is bounded by `units_le_capacity_groups` below. -/
theorem units_le_capacity {ι : Type*} (L : Finset ι) (c s : ι → ℕ) (dense : ι → Prop)
    [DecidablePred dense] (n qpu dqpu rpu : ℕ) (hq : 0 < qpu) (hqd : qpu ≤ dqpu) (hr : 0 < rpu)
    (hc : ∀ l ∈ L, c l ≤ n) :
    ∑ l ∈ L, cdiv (s l) rpu * cdiv (c l) (if dense l then dqpu else qpu) ≤
      cdiv n qpu * (cdiv (∑ l ∈ L, s l) rpu + L.card) := by
  have hterm : ∀ l ∈ L, cdiv (s l) rpu * cdiv (c l) (if dense l then dqpu else qpu) ≤
      cdiv (s l) rpu * cdiv n qpu := by
    intro l hl
    apply Nat.mul_le_mul_left
    have hg : cdiv (c l) (if dense l then dqpu else qpu) ≤ cdiv (c l) qpu := by
      split_ifs
      · exact cdiv_anti (c l) qpu dqpu hq hqd
      · exact le_refl _
    exact le_trans hg (cdiv_mono (c l) n qpu (hc l hl))
  calc ∑ l ∈ L, cdiv (s l) rpu * cdiv (c l) (if dense l then dqpu else qpu)
      ≤ ∑ l ∈ L, cdiv (s l) rpu * cdiv n qpu := Finset.sum_le_sum hterm
    _ = (∑ l ∈ L, cdiv (s l) rpu) * cdiv n qpu := by rw [Finset.sum_mul]
    _ ≤ (cdiv (∑ l ∈ L, s l) rpu + L.card) * cdiv n qpu :=
        Nat.mul_le_mul_right _ (sum_tiles_le L s rpu hr)
    _ = cdiv n qpu * (cdiv (∑ l ∈ L, s l) rpu + L.card) := by ring

/-! ### The bucketed plan's unit capacity (probe_plan.cuh `max_list_groups`)

With buckets, `checked_unit_capacity` sizes the unit arrays with `G = max_list_groups(n)`, the most
query groups of one list: bucket `k`'s lists are probed by at most `upper_k` queries
(`bucket_above[k]`, and `n` for the last bucket), in groups of `qpu_k`, and
`G = max_k cdiv (min n upper_k) qpu_k`. A list of `s l` rows in bucket `k` has `cdiv (s l) rpu`
tiles of `cdiv (c l) qpu_k` groups each (`plan_scan`, `plan_fill`). -/

/-- A list of bucket `k`, probed by `c ≤ n` queries and by at most `upper` (the bucket's bound), has
at most `cdiv (min n upper) qpu` groups: no more than `max_list_groups` gives its bucket. -/
theorem bucket_groups_le (c n upper qpu : ℕ) (hn : c ≤ n) (hu : c ≤ upper) :
    cdiv c qpu ≤ cdiv (min n upper) qpu :=
  cdiv_mono c (min n upper) qpu (le_min hn hu)

/-- The units of a plan whose every list has at most `G` groups fit `G * (cdiv rows rpu + n_lists)`,
the capacity `checked_unit_capacity` computes from `max_list_groups` (any assignment of the lists to
buckets, any group sizes). -/
theorem units_le_capacity_groups {ι : Type*} (L : Finset ι) (s g : ι → ℕ) (G rpu : ℕ)
    (hr : 0 < rpu) (hg : ∀ l ∈ L, g l ≤ G) :
    ∑ l ∈ L, cdiv (s l) rpu * g l ≤ G * (cdiv (∑ l ∈ L, s l) rpu + L.card) := by
  calc ∑ l ∈ L, cdiv (s l) rpu * g l
      ≤ ∑ l ∈ L, cdiv (s l) rpu * G :=
        Finset.sum_le_sum (fun l hl => Nat.mul_le_mul_left _ (hg l hl))
    _ = (∑ l ∈ L, cdiv (s l) rpu) * G := by rw [Finset.sum_mul]
    _ ≤ (cdiv (∑ l ∈ L, s l) rpu + L.card) * G :=
        Nat.mul_le_mul_right _ (sum_tiles_le L s rpu hr)
    _ = G * (cdiv (∑ l ∈ L, s l) rpu + L.card) := by ring

end RangeVerify.HostArith
