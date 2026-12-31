/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * The division-free parts of staging_harness.c (S2, S4), which the SMT solvers close quickly;
 * transcribed from pair_sink.cuh (stage_count) and owning.cuh (re-run sizes, chunk sums; budget =
 * min(staging capacity of the free workspace, 2^62), at least the code's owning_staging_capacity).
 */
#include <stdint.h>
uint64_t nondet_uint64(void);
int64_t nondet_int64(void);
static int64_t min64(int64_t a, int64_t b) { return a < b ? a : b; }
static int64_t max64(int64_t a, int64_t b) { return a > b ? a : b; }
int main(void)
{
  /* S2: stage_count(q, n) */
  const uint64_t old = nondet_uint64(), n = nondet_uint64(), k = nondet_uint64();
  __ESBMC_assume(n >= 1 && n <= 32 && old < ((uint64_t)1 << 62) && k > 0 && k < ((uint64_t)1 << 62));
  const uint64_t staged = old >= k ? 0ull : (k - old < n ? k - old : n);
  __ESBMC_assert(staged <= n, "S2: at most the pushed pairs");
  __ESBMC_assert(old >= k || old + staged <= k, "S2: at most max_k staged per query");
  /* S4: budget, re-run sizes, chunk sums */
  const uint64_t free_ws = nondet_uint64();  /* any 64-bit free workspace */
  for (int best = 0; best <= 1; best++) {
    const uint64_t b0 = free_ws / 2 / (best ? 32u : 20u);
    const int64_t budget = (int64_t)(b0 < ((uint64_t)1 << 62) ? b0 : ((uint64_t)1 << 62));
    const int64_t found = nondet_int64();
    __ESBMC_assume(found >= 0 && found < ((int64_t)1 << 40));
    int64_t pairs = max64(found, min64(2 * found + 64, budget));
    if (best) { pairs = min64(pairs, budget); }
    __ESBMC_assert(pairs >= 0, "S4: re-run size");
    const int64_t total = nondet_int64(), p = nondet_int64();
    __ESBMC_assume(total >= 0 && total <= budget && p >= 0 && p <= budget);
    __ESBMC_assert(total + p >= total, "S4: chunk sum does not overflow");
  }
  return 0;
}
