-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib

/-!
# Target 4: the best-first key order of the finalize (cpp/src/neighbors/detail/range/pair_sink.cu, pair_sink.cuh)

Bit-level definitions, transcribed from the code:

    float_order(b)    = (b & 0x80000000) ? ~b : b | 0x80000000          (pair_sink.cu)
    float_of_order(o) = (o & 0x80000000) ? o & 0x7fffffff : ~o           (pair_sink.cu)
    best_rank(d, sim) = sim ? ~float_order(d) : float_order(d)          (pair_sink.cuh)
    id_key(id)        = (uint64) id ^ (1 << 63)                          (pair_sink.cu)
    best_key(d,id)    = (best_rank(d) << 32) | (id_key(id) >> 32)        (upper 64 of 96 bits)
    best_item: hi = (int64)(best_key ^ (1 << 63)), lo = float_of_order(low 32 of id_key)
    item_less(a, b)   = a.hi < b.hi (signed) || (a.hi == b.hi && float_order(a.lo) < float_order(b.lo))

Proved with `bv_decide` (Lean's SAT-based bit-blaster). Its LRAT certificates are checked by
compiled code, which each proof trusts through the `..._native.bv_decide.ax_*` axioms that
`#print axioms` lists.

The float side is IEEE 754's `totalOrder` predicate on the binary32 encoding (sign-magnitude):
negative before positive, by increasing magnitude bits for positive patterns and decreasing for
negative ones. For non-NaN encodings it agrees with numerical `<`, except that it orders
`-0 < +0` (numerically equal); that last step is the IEEE encoding property, checked for all
2^32 patterns in fp/float_order_exhaustive.py.
-/

namespace RangeVerify.Keys

def floatOrder (b : BitVec 32) : BitVec 32 :=
  if b.msb then ~~~b else b ||| 0x80000000#32

def floatOfOrder (o : BitVec 32) : BitVec 32 :=
  if o.msb then o &&& 0x7fffffff#32 else ~~~o

def bestRank (b : BitVec 32) (sim : Bool) : BitVec 32 :=
  if sim then ~~~(floatOrder b) else floatOrder b

def idKey (id : BitVec 64) : BitVec 64 := id ^^^ 0x8000000000000000#64

/-- IEEE 754 totalOrder (strict) on binary32 encodings. -/
def totalOrderLt (a b : BitVec 32) : Prop :=
  (a.msb ∧ ¬ b.msb) ∨ (¬ a.msb ∧ ¬ b.msb ∧ a < b) ∨ (a.msb ∧ b.msb ∧ b < a)

instance (a b : BitVec 32) : Decidable (totalOrderLt a b) := by unfold totalOrderLt; infer_instance

theorem floatOfOrder_floatOrder (b : BitVec 32) : floatOfOrder (floatOrder b) = b := by
  unfold floatOfOrder floatOrder; bv_decide

theorem floatOrder_floatOfOrder (o : BitVec 32) : floatOrder (floatOfOrder o) = o := by
  unfold floatOfOrder floatOrder; bv_decide

/-- `float_order` is an order isomorphism from totalOrder to unsigned order. -/
theorem floatOrder_lt_iff (a b : BitVec 32) :
    floatOrder a < floatOrder b ↔ totalOrderLt a b := by
  unfold floatOrder totalOrderLt; bv_decide

/-- Smaller distance first (`sim = false`), larger first for a similarity (`sim = true`). -/
theorem bestRank_lt_iff (a b : BitVec 32) (sim : Bool) :
    bestRank a sim < bestRank b sim ↔ (if sim then totalOrderLt b a else totalOrderLt a b) := by
  cases sim
  · simp only [bestRank, Bool.false_eq_true, if_false]; exact floatOrder_lt_iff a b
  · simp only [bestRank, if_true]
    rw [← floatOrder_lt_iff b a]
    unfold floatOrder; bv_decide

/-- `id_key` maps the signed order of the indices to the unsigned order. -/
theorem idKey_lt_iff (i j : BitVec 64) : idKey i < idKey j ↔ i.slt j := by
  unfold idKey; bv_decide

/-- The sort item of a pair (best_item). -/
def itemHi (d : BitVec 32) (id : BitVec 64) (sim : Bool) : BitVec 64 :=
  ((bestRank d sim).zeroExtend 64 <<< 32 ||| (idKey id >>> 32)) ^^^ 0x8000000000000000#64

def itemLo (id : BitVec 64) : BitVec 32 := floatOfOrder ((idKey id).truncate 32)

/-- The comparison the index sort applies to sort items (item_less): signed `hi`, then the
`float_order` of the `lo` float. -/
def itemLess (h1 : BitVec 64) (l1 : BitVec 32) (h2 : BitVec 64) (l2 : BitVec 32) : Prop :=
  h1.slt h2 ∨ (h1 = h2 ∧ floatOrder l1 < floatOrder l2)

/-- **The 96-bit best-first key.** The index sort, applied to best items, orders pairs by
`(best_rank, id_key)` lexicographically, i.e. by distance (best first), then by signed index. -/
theorem itemLess_iff (d1 d2 : BitVec 32) (i1 i2 : BitVec 64) (sim : Bool) :
    itemLess (itemHi d1 i1 sim) (itemLo i1) (itemHi d2 i2 sim) (itemLo i2) ↔
      (bestRank d1 sim < bestRank d2 sim ∨ (bestRank d1 sim = bestRank d2 sim ∧ i1.slt i2)) := by
  unfold itemLess itemHi itemLo
  rw [floatOrder_floatOfOrder, floatOrder_floatOfOrder]
  generalize bestRank d1 sim = r1
  generalize bestRank d2 sim = r2
  unfold idKey
  bv_decide

/-- best_pair inverts best_item: the decoded index and rank are the pair's (so the bound a ranked
row sets is the bound_key of an actual kept pair). -/
def decodeId (hi : BitVec 64) (lo : BitVec 32) : BitVec 64 :=
  (((hi ^^^ 0x8000000000000000#64) <<< 32) ||| (floatOrder lo).zeroExtend 64) ^^^
    0x8000000000000000#64

def decodeRank (hi : BitVec 64) : BitVec 32 := ((hi ^^^ 0x8000000000000000#64) >>> 32).truncate 32

theorem decode_item (d : BitVec 32) (id : BitVec 64) (sim : Bool) :
    decodeId (itemHi d id sim) (itemLo id) = id ∧
      decodeRank (itemHi d id sim) = bestRank d sim := by
  unfold decodeId decodeRank itemHi itemLo
  rw [floatOrder_floatOfOrder]
  generalize bestRank d sim = r
  unfold idKey
  constructor <;> bv_decide

/-- The distance decoded from the rank (`float_of_order(sim ? ~rank : rank)`) is the pair's. -/
theorem decode_distance (d : BitVec 32) (sim : Bool) :
    floatOfOrder (if sim then ~~~(bestRank d sim) else bestRank d sim) = d := by
  cases sim <;> simp [bestRank, floatOfOrder_floatOrder]

/-!
## Dropping buckets (finalize_buckets) and the output slots

A row's pairs are split into buckets by `bucket = (key - lo) >> shift` (monotone in the key);
buckets whose first position (`before`, the pairs of the row in earlier buckets) is at or past
the row's length `cnt = min(count, max_k)` are dropped. A pair in such a bucket has at least `cnt`
pairs strictly before it, so it is not among the row's first `cnt` pairs.
-/

open Finset
open scoped Classical

theorem dropped_bucket_safe {ι α : Type*} [LinearOrder α] (S : Finset ι) (key : ι → α)
    (bucket : ι → ℕ) (hmono : ∀ x y, key x ≤ key y → bucket x ≤ bucket y) (cnt : ℕ) (j : ℕ)
    (hbefore : cnt ≤ (S.filter (fun y => bucket y < j)).card) (x : ι) (hx : j ≤ bucket x) :
    cnt ≤ (S.filter (fun y => key y < key x)).card := by
  refine le_trans hbefore (card_le_card ?_)
  intro y hy
  simp only [mem_filter] at hy ⊢
  refine ⟨hy.1, ?_⟩
  by_contra h
  push Not at h
  have := hmono x y h
  omega

/-- The bucket index is monotone in the key and below the row's bucket count. -/
theorem bucket_index (lo key key' range bits lg : ℕ) (hlo : lo ≤ key) (hk : key ≤ key')
    (hr : key' - lo ≤ range) (hbits : range < 2 ^ bits) :
    let shift := if bits > lg then bits - lg else 0
    (key - lo) / 2 ^ shift ≤ (key' - lo) / 2 ^ shift ∧ (key' - lo) / 2 ^ shift < 2 ^ lg := by
  intro shift
  constructor
  · exact Nat.div_le_div_right (by omega)
  · rw [Nat.div_lt_iff_lt_mul (by positivity)]
    by_cases h : bits > lg
    · have hs : shift = bits - lg := if_pos h
      rw [hs, ← pow_add]
      have : lg + (bits - lg) = bits := by omega
      rw [this]; omega
    · have hs : shift = 0 := if_neg h
      rw [hs]
      simp only [pow_zero, mul_one]
      have : 2 ^ bits ≤ 2 ^ lg := Nat.pow_le_pow_right (by norm_num) (by omega)
      omega

/-- The output slots: rows of `min(count, max_k)` pairs, prefix sums from `n_in`; the last offset
is `n_in + Σ min(count, max_k)`, so that many slots hold every row (and `n_in + n·max_k` bound it). -/
theorem slots_suffice (n_in k : ℕ) (counts : List ℕ) :
    (counts.map (fun c => min c k)).sum ≤ counts.length * k ∧
      n_in + (counts.map (fun c => min c k)).sum ≤ n_in + counts.length * k := by
  have h : (counts.map (fun c => min c k)).sum ≤ counts.length * k := by
    induction counts with
    | nil => simp
    | cons c rest ih =>
        simp only [List.map_cons, List.sum_cons, List.length_cons]
        have := min_le_right c k
        nlinarith
  exact ⟨h, by omega⟩

end RangeVerify.Keys
