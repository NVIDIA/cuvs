-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib

/-!
# Refine-level records: offsets and allocation sizes

Transcribed from cpp/src/neighbors/ivf_rabitq/bitplane/common.cuh (`record_bytes`,
`records_per_block`, `row_offset`, `record_level_bytes`) and bitplane_build.cu (`bitplane_memory`
padding). The first part treats a general record stride `s` (which every layout below satisfies) and
a factors-first record (`recBytes`: not the code's layout, but for an alignment that is a multiple
of 16 the same size as `record_bytes`); the final part, "The final layout", is the record the code
builds (`recBytes2`). Over ℕ (unbounded); the int64 / uint64 conclusions follow from the explicit
bounds below.

* `A` is a record alignment (the code's `record_alignment` is 32 aligned, 16 packed), `s` a record
  stride, `q = 4096 / s` the records per 4 KiB block.
* `rowOff s p` is the block form `p / q * 4096 + p % q * s`. `row_offset` takes the plain form
  `p * s` when `s ∣ 4096` (`records_per_block = 0`); `rowOff_plain` shows the two agree.
* `levelBytes s n = ceil(n / q) * 4096` is `record_level_bytes`.

The finite facts about the kernels (the record copy into shared memory, the reads, the shared
memory bound) are checked exhaustively in `esbmc/record_layout_exhaustive.c`.
-/

namespace RangeVerify.Records

/-- A factors-first record: 16 bytes of factors, then the codes, rounded up to a multiple of `A`
(for `16 ∣ A` the size of `record_bytes`, `recBytes2` below). -/
def recBytes (A pd b : ℕ) : ℕ := (16 + pd * b / 8 + A - 1) / A * A

/-- `row_offset` (block form). -/
def rowOff (s p : ℕ) : ℕ := p / (4096 / s) * 4096 + p % (4096 / s) * s

/-- `record_level_bytes`: whole blocks. -/
def levelBytes (s n : ℕ) : ℕ := (n + 4096 / s - 1) / (4096 / s) * 4096

lemma q_pos {s : ℕ} (hs : 0 < s) (hs' : s ≤ 4096) : 0 < 4096 / s :=
  Nat.div_pos hs' hs

lemma q_mul_le (s : ℕ) : 4096 / s * s ≤ 4096 := Nat.div_mul_le_self 4096 s

/-- A record lies inside one block. -/
theorem rec_in_block {s : ℕ} (hs : 0 < s) (hs' : s ≤ 4096) (p : ℕ) :
    p % (4096 / s) * s + s ≤ 4096 := by
  have hq := q_pos hs hs'
  have hm : p % (4096 / s) + 1 ≤ 4096 / s := Nat.mod_lt _ hq
  calc p % (4096 / s) * s + s = (p % (4096 / s) + 1) * s := by ring
    _ ≤ 4096 / s * s := Nat.mul_le_mul_right _ hm
    _ ≤ 4096 := q_mul_le s

/-- The block of a record does not cross 4 KiB: `rowOff s p % 4096 + s ≤ 4096`. -/
theorem rec_no_straddle {s : ℕ} (hs : 0 < s) (hs' : s ≤ 4096) (p : ℕ) :
    rowOff s p % 4096 + s ≤ 4096 := by
  have h1 := rec_in_block hs hs' p
  have h2 : p % (4096 / s) * s < 4096 := by omega
  have h3 : (p / (4096 / s) * 4096 + p % (4096 / s) * s) % 4096 = p % (4096 / s) * s := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt h2]
  unfold rowOff
  rw [h3]
  exact h1

/-- Every record of a level of `n` rows ends inside the level's array. -/
theorem rec_fits {s : ℕ} (hs : 0 < s) (hs' : s ≤ 4096) {p n : ℕ} (hp : p < n) :
    rowOff s p + s ≤ levelBytes s n := by
  have hq := q_pos hs hs'
  have h1 := rec_in_block hs hs' p
  set q := 4096 / s with hqdef
  have h2 : p / q + 1 ≤ (n + q - 1) / q := by
    have : p / q + 1 = (p + q) / q := by
      rw [Nat.add_div_right _ hq]
    rw [this]
    exact Nat.div_le_div_right (by omega)
  unfold rowOff levelBytes
  rw [← hqdef]
  calc p / q * 4096 + p % q * s + s ≤ p / q * 4096 + 4096 := by omega
    _ = (p / q + 1) * 4096 := by ring
    _ ≤ (n + q - 1) / q * 4096 := Nat.mul_le_mul_right _ h2

/-- The block form is increasing by a whole record (`q` records of `s` bytes per block of `B`). -/
lemma blk_disjoint {B q s p p' : ℕ} (hq : 0 < q) (hqs : q * s ≤ B) (h : p < p') :
    p / q * B + p % q * s + s ≤ p' / q * B + p' % q * s := by
  have hm : p % q + 1 ≤ q := Nat.mod_lt _ hq
  have hin : (p % q + 1) * s ≤ q * s := Nat.mul_le_mul_right _ hm
  rw [Nat.add_mul, one_mul] at hin
  have hdiv : p / q ≤ p' / q := Nat.div_le_div_right h.le
  rcases Nat.lt_or_ge (p / q) (p' / q) with hlt | hgeq
  · have h3 : (p / q + 1) * B ≤ p' / q * B := Nat.mul_le_mul_right _ hlt
    rw [Nat.add_mul, one_mul] at h3
    have h0 := Nat.zero_le (p' % q * s)
    omega
  · have heq : p / q = p' / q := le_antisymm hdiv hgeq
    have hp := Nat.div_add_mod p q
    have hp' := Nat.div_add_mod p' q
    have hmod : p % q < p' % q := by
      rw [heq] at hp
      omega
    rw [heq]
    have h4 : (p % q + 1) * s ≤ p' % q * s := Nat.mul_le_mul_right _ hmod
    rw [Nat.add_mul, one_mul] at h4
    omega

/-- Records of increasing positions are disjoint and increasing. -/
theorem rec_disjoint {s : ℕ} (hs : 0 < s) (hs' : s ≤ 4096) {p p' : ℕ} (h : p < p') :
    rowOff s p + s ≤ rowOff s p' := by
  unfold rowOff
  exact blk_disjoint (q_pos hs hs') (q_mul_le s) h

/-- When the stride divides the block, the plain form `p * s` (records_per_block = 0) is the
block form. -/
theorem rowOff_plain {s : ℕ} (hd : s ∣ 4096) (p : ℕ) : rowOff s p = p * s := by
  obtain ⟨k, hk⟩ := hd
  rcases Nat.eq_zero_or_pos s with h0 | hpos
  · subst h0; simp at hk
  have hq : 4096 / s = k := by
    rw [hk, Nat.mul_div_cancel_left _ hpos]
  unfold rowOff
  rw [hq, hk]
  have := Nat.div_add_mod p k
  calc p / k * (s * k) + p % k * s = (k * (p / k) + p % k) * s := by ring
    _ = p * s := by rw [this]

/-- The array holds all its records: `n * s ≤ levelBytes s n` (`padding_bytes ≥ 0`, no uint64
wrap in `bitplane_memory`). -/
theorem rec_pad {s : ℕ} (hs : 0 < s) (hs' : s ≤ 4096) (n : ℕ) : n * s ≤ levelBytes s n := by
  have hq := q_pos hs hs'
  set q := 4096 / s with hqdef
  unfold levelBytes
  rw [← hqdef]
  have hmod : (n + q - 1) % q < q := Nat.mod_lt _ hq
  have hd := Nat.div_add_mod (n + q - 1) q
  have hn : n ≤ (n + q - 1) / q * q := by
    rw [Nat.mul_comm]
    omega
  calc n * s ≤ (n + q - 1) / q * q * s := Nat.mul_le_mul_right _ hn
    _ = (n + q - 1) / q * (q * s) := by ring
    _ ≤ (n + q - 1) / q * 4096 := Nat.mul_le_mul_left _ (q_mul_le s)

/-- No spare block: the last record ends in the last block. -/
theorem rec_no_spare {s : ℕ} (hs : 0 < s) (hs' : s ≤ 4096) {n : ℕ} (hn : 0 < n) :
    levelBytes s n < rowOff s (n - 1) + s + 4096 := by
  have hq := q_pos hs hs'
  set q := 4096 / s with hqdef
  unfold levelBytes rowOff
  rw [← hqdef]
  have h : (n + q - 1) / q = (n - 1) / q + 1 := by
    have : n + q - 1 = (n - 1) + q := by omega
    rw [this, Nat.add_div_right _ hq]
  rw [h, Nat.add_mul, one_mul]
  omega

/-- 16-byte alignment of every record (`float4` and `uint4` loads). -/
theorem rec_aligned {s : ℕ} (h16 : 16 ∣ s) (p : ℕ) : 16 ∣ rowOff s p := by
  unfold rowOff
  exact dvd_add (dvd_mul_of_dvd_right (by norm_num) _) (dvd_mul_of_dvd_right h16 _)

/-- A record holds its factors and codes, is a multiple of `A`, and fits a block for every valid
index (`padded_dim ≤ 4096`, a refine level of at most 4 bits, `A ≤ 2032`). -/
theorem recBytes_bounds {A pd b : ℕ} (hA : 0 < A) (hA' : A ≤ 2032) (hpd : pd ≤ 4096)
    (hb : b ≤ 4) :
    16 + pd * b / 8 ≤ recBytes A pd b ∧ A ∣ recBytes A pd b ∧ recBytes A pd b ≤ 4096 := by
  unfold recBytes
  set u := 16 + pd * b / 8 with hu
  have hc : pd * b / 8 ≤ 2048 := by
    have : pd * b ≤ 4096 * 4 := Nat.mul_le_mul hpd hb
    omega
  have hmod := Nat.mod_lt (u + A - 1) hA
  have hd := Nat.div_add_mod (u + A - 1) A
  refine ⟨?_, dvd_mul_left _ _, ?_⟩
  · have : u + A - 1 - (u + A - 1) % A = (u + A - 1) / A * A := by
      rw [Nat.mul_comm]; omega
    omega
  · have : (u + A - 1) / A * A ≤ u + A - 1 := Nat.div_mul_le_self _ _
    omega

/-- With the 16-byte vectors of `set_refine_slots`, the slot of a record holds exactly
`ceil16(16 + codes)` bytes, inside the record (`A` a multiple of 16). -/
theorem slot_within_record {A pd b : ℕ} (hA : 0 < A) (h16 : 16 ∣ A) :
    16 + pd * b / 8 ≤ (16 + pd * b / 8 + 15) / 16 * 16 ∧
      (16 + pd * b / 8 + 15) / 16 * 16 ≤ recBytes A pd b := by
  unfold recBytes
  set u := 16 + pd * b / 8
  have hd := Nat.div_add_mod (u + 15) 16
  have hm := Nat.mod_lt (u + 15) (show 0 < 16 by norm_num)
  constructor
  · omega
  · -- the multiple of 16 above u is at most the multiple of A above u
    have hAm := Nat.div_add_mod (u + A - 1) A
    have hAl := Nat.mod_lt (u + A - 1) hA
    set m := (u + A - 1) / A * A with hmdef
    have hum : u ≤ m := by
      have : u + A - 1 - (u + A - 1) % A = m := by rw [hmdef, Nat.mul_comm]; omega
      omega
    have h16m : 16 ∣ m := dvd_mul_of_dvd_right h16 _
    obtain ⟨t, ht⟩ := h16m
    have : (u + 15) / 16 ≤ t := by
      rw [Nat.div_le_iff_le_mul_add_pred (by norm_num)]
      omega
    calc (u + 15) / 16 * 16 ≤ t * 16 := Nat.mul_le_mul_right _ this
      _ = m := by rw [ht]; ring

/-- No int64 overflow: with fewer than 2^48 rows, `padded_dim ≤ 4096`, at most 4 bits at level 0
and at most 7 refine levels of strides in (0, 4096], level 0's codes plus the record arrays stay
below 2^63 (the constructor's `levels_bytes`). -/
theorem levels_total_lt {n pd b0 : ℕ} (ss : List ℕ) (hn : n < 2 ^ 48) (hpd : pd ≤ 4096)
    (hb0 : b0 ≤ 4) (hlen : ss.length ≤ 7) (hs : ∀ s ∈ ss, 0 < s ∧ s ≤ 4096) :
    n * pd * b0 / 8 + (ss.map (fun s => levelBytes s n)).sum < 2 ^ 63 := by
  have hlev : ∀ s ∈ ss, levelBytes s n ≤ n * 4096 := by
    intro s hmem
    obtain ⟨hs0, hs1⟩ := hs s hmem
    have hq := q_pos hs0 hs1
    set q := 4096 / s
    unfold levelBytes
    apply Nat.mul_le_mul_right
    rw [Nat.div_le_iff_le_mul_add_pred hq]
    have := Nat.le_mul_of_pos_left n hq
    omega
  have hsum : (ss.map (fun s => levelBytes s n)).sum ≤ ss.length * (n * 4096) := by
    have := List.sum_le_length_nsmul (ss.map (fun s => levelBytes s n)) (n * 4096)
      (by intro x hx; obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hx; exact hlev s hs)
    simpa using this
  have h0 : n * pd * b0 / 8 ≤ n * 2048 := by
    have : n * pd * b0 ≤ n * 4096 * 4 := by
      rw [Nat.mul_assoc, Nat.mul_assoc]
      exact Nat.mul_le_mul_left _ (Nat.mul_le_mul hpd hb0)
    omega
  have h7 : ss.length * (n * 4096) ≤ 7 * (n * 4096) := Nat.mul_le_mul_right _ hlen
  have : n * 2048 + 7 * (n * 4096) < 2 ^ 63 := by
    have : n * 2048 + 7 * (n * 4096) = n * 30720 := by ring
    rw [this]
    have : (2 : ℕ) ^ 63 = 2 ^ 48 * 2 ^ 15 := by norm_num
    rw [this]
    calc n * 30720 < 2 ^ 48 * 30720 := Nat.mul_lt_mul_of_pos_right hn (by norm_num)
      _ ≤ 2 ^ 48 * 2 ^ 15 := by norm_num
  omega

/-- HA-2: past the dimension limit, at `dim = 8192` a 4-bit refine level has a stride past one
block, and `record_level_bytes` divides by `4096 / stride = 0` (`bitplane_memory` checks the
dimension before any record arithmetic). -/
theorem estimator_stride_past_block :
    recBytes 16 8192 4 = 4112 ∧ 4096 / recBytes 16 8192 4 = 0 ∧
      recBytes 64 8192 4 = 4160 ∧ 4096 / recBytes 64 8192 4 = 0 := by
  decide

/-- The smallest dimension where it happens (16-byte records): `padded_dim = 8192`, 4 bits. -/
theorem estimator_first_bad_dim :
    (∀ pd, pd ≤ 8128 → ∀ b, b ≤ 4 → recBytes 16 pd b ≤ 4096) ∧ 4096 < recBytes 16 8192 4 := by
  refine ⟨fun pd hpd b hb => ?_, by decide⟩
  unfold recBytes
  have : pd * b ≤ 8128 * 4 := Nat.mul_le_mul hpd hb
  have : (16 + pd * b / 8 + 16 - 1) / 16 * 16 ≤ 16 + pd * b / 8 + 16 - 1 :=
    Nat.div_mul_le_self _ _
  omega

/-! ### The final layout (the record the code builds)

The codes first, the float4 factors at `round16(codes)`, the record padded to `A`
(`record_alignment`: 32 aligned, 16 packed). -/

/-- `record_factor_offset`. -/
def factorOff (c : ℕ) : ℕ := (c + 15) / 16 * 16

/-- `record_bytes`. -/
def recBytes2 (A pd b : ℕ) : ℕ := (factorOff (pd * b / 8) + 16 + A - 1) / A * A

/-- The codes end before the factors, the factors are 16-aligned and end inside the record, the
record is a multiple of `A` and fits a block (`padded_dim ≤ 4096`, at most 4 bits, `A ≤ 2032`). -/
theorem recBytes2_bounds {A pd b : ℕ} (hA : 0 < A) (hA' : A ≤ 2032) (hpd : pd ≤ 4096)
    (hb : b ≤ 4) :
    pd * b / 8 ≤ factorOff (pd * b / 8) ∧ 16 ∣ factorOff (pd * b / 8) ∧
      factorOff (pd * b / 8) + 16 ≤ recBytes2 A pd b ∧ A ∣ recBytes2 A pd b ∧
        recBytes2 A pd b ≤ 4096 := by
  have hc : pd * b / 8 ≤ 2048 := by
    have : pd * b ≤ 4096 * 4 := Nat.mul_le_mul hpd hb
    omega
  set c := pd * b / 8 with hcdef
  have hf1 := Nat.div_add_mod (c + 15) 16
  have hf2 := Nat.mod_lt (c + 15) (show 0 < 16 by norm_num)
  have hfo : c ≤ factorOff c ∧ factorOff c ≤ c + 15 := by
    unfold factorOff; constructor <;> omega
  set u := factorOff c + 16 with hu
  have hmod := Nat.mod_lt (u + A - 1) hA
  have hd := Nat.div_add_mod (u + A - 1) A
  refine ⟨hfo.1, ⟨(c + 15) / 16, by unfold factorOff; ring⟩, ?_, dvd_mul_left _ _, ?_⟩
  · unfold recBytes2
    rw [← hcdef, ← hu]
    have : u + A - 1 - (u + A - 1) % A = (u + A - 1) / A * A := by rw [Nat.mul_comm]; omega
    omega
  · unfold recBytes2
    rw [← hcdef, ← hu]
    have : (u + A - 1) / A * A ≤ u + A - 1 := Nat.div_mul_le_self _ _
    have hh : factorOff c = (c + 15) / 16 * 16 := rfl
    omega

/-- The constructor's domain (`make_level_layout`: a refine level of up to 7 bits, level 0 taking
at least one of the 8): the final record still fits a block for `A ≤ 496` (32 aligned, 16 packed),
as the static_assert next to `kMaxDim` states. -/
theorem recBytes2_le_block7 {A pd b : ℕ} (hA : 0 < A) (hA' : A ≤ 496) (hpd : pd ≤ 4096)
    (hb : b ≤ 7) : recBytes2 A pd b ≤ 4096 := by
  have hc : pd * b / 8 ≤ 3584 := by
    have : pd * b ≤ 4096 * 7 := Nat.mul_le_mul hpd hb
    omega
  unfold recBytes2
  set c := pd * b / 8
  have hh : factorOff c = (c + 15) / 16 * 16 := rfl
  have hf1 := Nat.div_add_mod (c + 15) 16
  have hf2 := Nat.mod_lt (c + 15) (show 0 < 16 by norm_num)
  have : (factorOff c + 16 + A - 1) / A * A ≤ factorOff c + 16 + A - 1 := Nat.div_mul_le_self _ _
  omega

/-- The static_assert's value: `record_bytes(4096, 7, 32) = 3616`. -/
theorem recBytes2_max : recBytes2 32 4096 7 = 3616 ∧ recBytes2 16 4096 4 = 2064 := by decide

end RangeVerify.Records
