-- SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

import Mathlib

/-!
# Pinned row-file load: allocation size (`bitplane_index::update_rows` with `io_mode::pinned`)

`bitplane_index::update_rows(row_file)` with `io_mode::pinned` reads the aligned extent
`[lo, hi)`, `lo = floor(offset / A) A`, `hi = ceil((offset + N) / A) A` (`A = 4096`,
`N = size() * dim() * sizeof(T)`), into a pinned allocation of `hi - lo + A` bytes (the extra `A`
aligns the buffer for O_DIRECT). The header documents the memory as "`N` bytes, plus less than
12 KiB" (`alloc_lt`); "up to 8 KiB" does not hold (`doc_bound_exceeded`, FINDINGS.md HA-3).
-/

namespace RangeVerify.RowFileArith

def lo (A off : ℕ) : ℕ := off / A * A
def hi (A off N : ℕ) : ℕ := (off + N + A - 1) / A * A
/-- The bytes `update_rows` allocates. -/
def alloc (A off N : ℕ) : ℕ := hi A off N - lo A off + A

/-- The allocation is below `N + 3 A`. -/
theorem alloc_lt {A : ℕ} (hA : 0 < A) (off N : ℕ) : alloc A off N < N + 3 * A := by
  unfold alloc hi lo
  have h1 : off / A * A ≤ off := Nat.div_mul_le_self off A
  have h2 : off < off / A * A + A := by
    have := Nat.lt_div_mul_add (a := off) hA
    linarith
  have h3 : (off + N + A - 1) / A * A ≤ off + N + A - 1 := Nat.div_mul_le_self _ A
  omega

/-- The extent covers the rows: `lo ≤ offset` and `offset + N ≤ hi`. -/
theorem extent_covers {A : ℕ} (hA : 0 < A) (off N : ℕ) :
    lo A off ≤ off ∧ off + N ≤ hi A off N := by
  unfold lo hi
  refine ⟨Nat.div_mul_le_self off A, ?_⟩
  have hd := Nat.div_add_mod (off + N + A - 1) A
  have hm := Nat.mod_lt (off + N + A - 1) hA
  rw [Nat.mul_comm] at hd
  omega

/-- "Up to 8 KiB" fails: float rows of 1026 dimensions (4104 bytes), one row, offset 4092 (a
multiple of 4): 16384 bytes are allocated, 12280 more than the row, not at most 8 KiB more. -/
theorem doc_bound_exceeded :
    alloc 4096 4092 4104 = 16384 ∧ alloc 4096 4092 4104 - 4104 = 12280 ∧
      4104 + 8192 < alloc 4096 4092 4104 := by
  decide

end RangeVerify.RowFileArith
