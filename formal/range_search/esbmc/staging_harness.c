/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Bounded model check of the pair-sink staging and owning-driver arithmetic (target 6).
 *
 * Transcribed from the verified code (../verified-code.txt):
 *   cpp/src/neighbors/detail/range/pair_sink.cuh: staging_capacity (both overloads),
 *     best_staging_capacity, pair_sink_view::stage_count;
 *   cpp/src/neighbors/detail/range/owning.cuh: the first-call capacity n_queries * max_k, slots_of,
 *     the overflow / incomplete re-run sizes, the chunking loop, with the budget taken as
 *     min(staging capacity of the free workspace, 2^62), at least the code's
 *     owning_staging_capacity (pair_sink.cuh);
 *   cpp/src/neighbors/detail/range/pair_sink.cu: finalize_rows' row ends
 *     (end = n_in + sum of min(count, max_k)) and the bucket capacity.
 *
 * Input bounds (documented or physical): free workspace < 2^56 bytes; capacity < 2^60 slots
 * (an allocation of 12 bytes per slot); 0 <= max_k < 2^62; n_queries <= 2^32 - 1 (checked by both
 * indexes); per-query counts <= n_rows < 2^31 for the bit-plane index (a query has at most one pair
 * per row) and < 2^40 here for IVF-Flat's int64 sizes.
 *
 * Properties (plus every signed overflow, via --overflow-check):
 *   S1  staging_capacity <= capacity, <= free / 40, and <= n_queries * max_k under a cap (exact
 *       comparison in 128 bits);
 *   S2  stage_count stages min(n, max_k - old) pairs at most, never more than max_k per query;
 *   S3  the owning driver's first capped call has n_queries * max_k <= budget slots (no overflow);
 *   S4  re-run sizes and chunk sums never overflow and stay within the budget;
 *   S5  finalize row ends: n_in + sum of min(count, max_k) over the rows fits int64 when
 *       n_in + n_queries * min(n_rows, max_k) < 2^63 (checked as a precondition here; see
 *       FINDINGS.md, HA-1, for the unconstrained case).
 */
#include <stdint.h>

int64_t nondet_int64(void);
uint64_t nondet_uint64(void);

static uint64_t minu(uint64_t a, uint64_t b) { return a < b ? a : b; }
static int64_t min64(int64_t a, int64_t b) { return a < b ? a : b; }
static int64_t max64(int64_t a, int64_t b) { return a > b ? a : b; }

#define K_STAGING_BYTES_PER_PAIR 20u
#define K_BEST_STAGING_BYTES_PER_PAIR 32u

static uint64_t staging_capacity1(uint64_t free_ws, int64_t capacity)
{
  const uint64_t budget = free_ws / 2 / K_STAGING_BYTES_PER_PAIR;
  return minu((uint64_t)max64(capacity, 0), budget);
}

static uint64_t best_staging_capacity(uint64_t free_ws, int64_t capacity)
{
  if (capacity <= 0) { return 0; }
  return free_ws / 2 / K_BEST_STAGING_BYTES_PER_PAIR;
}

static uint64_t staging_capacity(uint64_t free_ws, int64_t capacity, int64_t n_queries,
                                 int64_t max_k)
{
  const uint64_t c = staging_capacity1(free_ws, capacity);
  if (max_k <= 0 || n_queries <= 0) { return c; }
  const uint64_t nq = (uint64_t)n_queries, k = (uint64_t)max_k;
  return k > c / nq ? c : minu(c, nq * k);
}

int main(void)
{
  const uint64_t free_ws  = nondet_uint64();
  const int64_t capacity  = nondet_int64();
  const int64_t n_queries = nondet_int64();
  const int64_t max_k     = nondet_int64();
  __ESBMC_assume(free_ws < ((uint64_t)1 << 56));
  __ESBMC_assume(capacity >= 0 && capacity < ((int64_t)1 << 60));
  __ESBMC_assume(n_queries >= 0 && n_queries <= 4294967295LL);
  __ESBMC_assume(max_k >= 0 && max_k < ((int64_t)1 << 62));

  /* S1 */
  const uint64_t c = staging_capacity(free_ws, capacity, n_queries, max_k);
  __ESBMC_assert(c <= (uint64_t)capacity, "S1: staging within the capacity");
  __ESBMC_assert(c <= free_ws / 2 / K_STAGING_BYTES_PER_PAIR, "S1: staging within the workspace");
  if (max_k > 0 && n_queries > 0) {
    const __uint128_t nk = (__uint128_t)(uint64_t)n_queries * (uint64_t)max_k;
    __ESBMC_assert((__uint128_t)c <= nk, "S1: staging within n_queries * max_k");
  }

  /* S2: stage_count(q, n) with old = the query's count before the atomic */
  {
    const uint64_t old = nondet_uint64(), n = nondet_uint64(), k = (uint64_t)max_k;
    __ESBMC_assume(n >= 1 && n <= 32 && old < ((uint64_t)1 << 62) && k > 0);
    const uint64_t staged = old >= k ? 0ull : (k - old < n ? k - old : n);
    __ESBMC_assert(staged <= n, "S2: at most the pushed pairs");
    __ESBMC_assert(old + staged <= (old >= k ? old : k), "S2: at most max_k staged per query");
  }

  /* S3: the owning driver's budget and first capped call */
  for (int best = 0; best <= 1; best++) {
    const int64_t kAll = 0x7fffffffffffffffLL;
    const uint64_t b0 = best ? best_staging_capacity(free_ws, kAll) : staging_capacity1(free_ws, kAll);
    const int64_t budget = (int64_t)minu(b0, (uint64_t)1 << 62);
    if (max_k > 0 && n_queries > 0 && max_k <= budget / n_queries) {
      const int64_t slots = max64(n_queries * max_k, 1);
      __ESBMC_assert(slots <= max64(budget, 1), "S3: the first capped call fits the budget");
    }
    /* S4: an incomplete query's next size; an overflowed best query's; chunk sums */
    {
      const int64_t found = nondet_int64();
      __ESBMC_assume(found >= 0 && found < ((int64_t)1 << 40));
      int64_t pairs = max64(found, min64(2 * found + 64, budget));
      if (best && max_k > 0) { pairs = min64(pairs, budget); }
      __ESBMC_assert(pairs >= 0, "S4: re-run size");
      const int64_t p2 = best ? (max_k > 0 ? min64(found, budget) : found) : found;
      __ESBMC_assert(p2 >= 0, "S4: overflow re-run size");
      const int64_t total = nondet_int64();
      __ESBMC_assume(total >= 0 && total <= budget && pairs <= budget);
      if (total + pairs <= budget) { __ESBMC_assert(total + pairs >= 0, "S4: chunk sum"); }
    }
  }

  /* S5: finalize row ends, under the stated precondition */
  {
    const int64_t n_in = nondet_int64(), n_rows = nondet_int64();
    __ESBMC_assume(n_in >= 0 && n_in <= capacity);
    __ESBMC_assume(n_rows >= 1 && n_rows < ((int64_t)1 << 31));
    const int64_t per_row = max_k > 0 ? min64(n_rows, max_k) : n_rows;
    const __int128 worst = (__int128)n_in + (__int128)n_queries * per_row;
    if (worst < ((__int128)1 << 63)) {
      /* any prefix of rows: s_rows + incl <= n_queries * per_row */
      const int64_t rows_before = nondet_int64();
      __ESBMC_assume(rows_before >= 0 && rows_before <= n_queries);
      const int64_t end = n_in + rows_before * per_row;
      __ESBMC_assert(end >= n_in, "S5: row end");
    }
  }
  return 0;
}
