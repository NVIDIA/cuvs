# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exhaustive check of the bit-plane `select = best` staging size (search.cuh best_staging_slots).

Transcribed (scan_planner.hpp: band_budget, band_per_query, kBandBytesPerPair, the default band
capacity's clamp [2^14, 2^20]; pair_sink.cuh: best_staging_capacity; search.cuh: best_staging_slots,
the staging computed before the sink, and in range_search and trace_range_search_impl the band
budget and per-query capacity computed from the free workspace the sink leaves, and the
out-of-memory halving of that budget):

- staging = min(best_staging_capacity(F), n_queries * pq_max), pq_max = band_per_query(params,
  n_queries, band_budget(F)), F the free workspace before the sink;
- after the sink takes S >= 0 bytes, pq = band_per_query(params, n_queries, band_budget(F - S)),
  then halvings of the budget (budget /= 2, no floor; pq only lowers);
- a call of no query stages none (n_queries is taken as max(n_queries, 0)), and an output of no
  slot (capacity <= 0) none. The unit tests' staging control (search.cuh
  best_staging_test_control) is not modeled: it is unarmed (pq = 0) outside the tests, and then
  the staging is the one above.

With `best` every pair the call stages comes from the exact level, which reads one check buffer of
pq pairs per query (a query whose candidates overflow it is incomplete), so a call stages at most
n_queries * pq pairs. Checked over every shape (n_queries, band_capacity, max_batch, free
workspace, sink bytes, halvings, output slots) of a grid around the thresholds:

P1: pq <= pq_max (the bound computed before the sink covers the capacity the call gets);
P2: n_queries * pq <= staging or staging = best_staging_capacity(F), so the bound never makes the
    sink smaller than what the call can stage: a call that overflows the bounded sink overflowed
    the unbounded one too (no new `overflow` status, no new re-run);
P3: a call of no query stages none.

Mutations (must fail): pq_max from the budget after the sink, the explicit band_capacity ignored,
the default share's lower clamp used as the bound, a call of no query staging the whole budget.
"""

import itertools
import sys

BYTES_PER_PAIR = 24  # kBandBytesPerPair: three buffers of 8-byte keys
MIN_DEFAULT = 1 << 14  # kMinDefaultBandCapacity
MAX_DEFAULT = 1 << 20  # kMaxDefaultBandCapacity
BEST_BYTES_PER_PAIR = 32  # kBestStagingBytesPerPair


def band_budget(free):
    """scan_planner.hpp band_budget."""
    return max(free // 4, BYTES_PER_PAIR * MIN_DEFAULT)


def band_per_query(band_capacity, max_batch, n_queries, budget):
    """scan_planner.hpp band_per_query (an explicit band_capacity as given)."""
    if band_capacity > 0:
        return band_capacity
    full = max(1, min(n_queries, max_batch if max_batch > 0 else 1024))
    return min(
        max(budget // (BYTES_PER_PAIR * full), MIN_DEFAULT), MAX_DEFAULT
    )


def best_staging_capacity(free, capacity=1):
    """pair_sink.cuh best_staging_capacity."""
    if capacity <= 0:
        return 0
    return free // 2 // BEST_BYTES_PER_PAIR


def staging(free, n, bc, mb, mut=None, capacity=1):
    """search.cuh best_staging_slots: a call's staging with `best`, and its pq_max."""
    if mut == "after_sink":
        pq_max = band_per_query(
            bc, mb, n, band_budget(free - 16 * best_staging_capacity(free))
        )
    elif mut == "ignore_explicit":
        pq_max = band_per_query(0, mb, n, band_budget(free))
    elif mut == "min_clamp":
        pq_max = MIN_DEFAULT
    else:
        pq_max = band_per_query(bc, mb, n, band_budget(free))
    budget = best_staging_capacity(free, capacity)
    if mut == "empty_budget" and n <= 0:
        return budget, pq_max
    return min(budget, max(n, 0) * pq_max), pq_max


def main():
    """Enumerate the grid and the mutations."""
    ns = sorted(
        {
            0,
            1,
            2,
            3,
            15,
            16,
            17,
            63,
            64,
            65,
            127,
            128,
            129,
            1023,
            1024,
            1025,
            4096,
            100000,
        }
    )
    bcs = (
        0,
        1,
        MIN_DEFAULT - 1,
        MIN_DEFAULT,
        70000,
        MAX_DEFAULT,
        MAX_DEFAULT + 1,
        1 << 30,
    )
    mbs = (0, 1, 16, 63, 64, 1024, 4096)
    frees = sorted(
        {
            1 << 20,
            24 << 14,
            (24 << 14) * 4,
            1 << 30,
            8_422_457_344,
            12 << 30,
            64 << 30,
        }
    )
    sinks = (
        0.0,
        0.25,
        0.5,
        0.999,
    )  # share of the free workspace the sink (and its arrays) takes
    halvings = (0, 1, 5)
    capacities = (0, 1)  # an output of no slot, and of some
    ok = True
    muts = (None, "after_sink", "ignore_explicit", "min_clamp", "empty_budget")
    for mut in muts:
        shapes = bad1 = bad2 = bad3 = 0
        grid = itertools.product(
            ns, bcs, mbs, frees, sinks, halvings, capacities
        )
        for n, bc, mb, free, share, h, cap in grid:
            st, pq_max = staging(free, n, bc, mb, mut, cap)
            after = free - int(free * share)
            budget = band_budget(after)
            for _ in range(h):
                budget //= 2
            pq = band_per_query(bc, mb, n, budget)
            shapes += 1
            bad1 += pq > pq_max
            bad2 += not (
                n * pq <= st or st == best_staging_capacity(free, cap)
            )
            bad3 += n <= 0 and st != 0
        if mut is None:
            print(
                f"code: {shapes} shapes, P1 failures {bad1}, "
                f"P2 failures {bad2}, P3 failures {bad3}"
            )
            ok = ok and bad1 == 0 and bad2 == 0 and bad3 == 0
        else:
            print(
                f"mutation {mut}: P1 failures {bad1}, P2 failures {bad2}, "
                f"P3 failures {bad3}"
            )
            ok = ok and bad1 + bad2 + bad3 > 0
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
