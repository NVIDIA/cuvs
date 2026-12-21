# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check of the owning form's packing to a reported staging (owning.cuh range_search_owning).

Transcribed from owning.cuh range_search_owning (the pending loop: chunks packed to `budget`
pairs and `slot_budget` output slots, a chunk's first query always admitted; the round buffers
halved until they fit, lowering slot_budget; `budget` lowered to a reported staging; both counting
as progress; the per-query check against the workspace's staging; the stall check) for
range_select::any (exact counts, no bound; a query's row holds all its pairs, or max_k of them
under a cap), and from the searches (ivf_flat_range.cuh, bitplane search.cuh) the sink: staging =
staging_capacity(res, capacity) = min(the call's output slots, the workspace budget), halved by
make_pair_sink until the device holds it, and reported in `staged` only when it was halved. A call
keeps its pairs in any interleaving until its sink is full; a row is written if it ends within the
call's slots and the sink kept all its pairs; else it is `overflow` and searched again with its
exact count. The candidate capacity is assumed large enough (no `incomplete`).

O1: every call ends with every row equal to its answer, or with an error only when some query's
    row alone needs more than the device holds (staging or output slots). Checked for four
    variants on the same cases: "never" (no staging reported), "always" (the slot-bounded
    capacity always reported), "halved" (only a halved staging reported, the lowered budget a hard
    per-query limit: RR-2) and "halved+single" (the code: the per-query check is against the
    workspace's staging and a chunk's first query is always admitted). Only "halved+single" has no
    false error.
O2 (the code): a chunk of two or more queries never passes the latest budget (the staging last
    reported) or the slot budget; a chunk that passes them is a lone first query within the
    workspace's staging.
"""

import random
import sys

STALL = 2


def run(
    counts, max_k, budget0, dev_stage, dev_slots, report, rng, single=False
):
    """Run the owning driver; return ("done", rows) or ("error", reason)."""
    n = len(counts)
    budget = budget0
    slot_budget = float("inf")
    got = [None] * n

    def row_len(q):
        return min(counts[q], max_k) if max_k > 0 else counts[q]

    def call(subset, capacity):
        """One search call; return (statuses, the next-pass records, grew, error)."""
        nonlocal budget, slot_budget
        wanted = capacity
        while capacity > dev_slots:  # the round buffers' retry
            if capacity <= 1:
                return None, None, False, "round buffers"
            capacity //= 2
        grew = False
        if capacity < wanted and capacity < slot_budget:
            slot_budget = capacity
            grew = True
        staging = min(capacity, budget0)  # staging_capacity(res, capacity)
        cap = staging
        while cap > dev_stage:  # make_pair_sink
            if cap // 2 < 1:
                return None, None, False, "staging"
            cap //= 2
        if report == "never":  # variant "never": nothing reported
            staged = 0
        else:
            staged = cap if (report == "always" or cap < staging) else 0
        if 0 < staged < budget:
            budget = staged
            grew = True
        # the sink keeps `cap` of the call's pairs, in any interleaving
        # a sink under a cap keeps at most max_k pairs of a query (it refuses the rest)
        pool = [q for q in subset for _ in range(row_len(q))]
        rng.shuffle(pool)
        kept = {}
        for q in pool[:cap]:
            kept[q] = kept.get(q, 0) + 1
        nxt = []
        end = 0
        for q in subset:
            end += row_len(q)
            if end <= capacity and kept.get(q, 0) >= row_len(q):
                got[q] = row_len(q)
            else:
                pairs = row_len(q) if max_k > 0 else counts[q]
                nxt.append((q, pairs, row_len(q)))
        return True, nxt, grew, None

    pending = [
        (q, min(max_k, budget) if max_k > 0 else counts[q], row_len(q))
        for q in range(n)
    ]
    stalled = 0
    while pending:
        nxt_all = []
        grew_any = False
        i = 0
        while i < len(pending):
            # RAFT_EXPECTS(pairs <= budget): without `single` against the lowered budget (RR-2);
            # with `single` (the code) against the workspace's staging, so a lone query may pass
            # the lowered budget
            if pending[i][1] > (budget0 if single else budget):
                return "error", "more pairs than one call can stage"
            j = i
            total = slots = 0
            subset = []
            while (
                j < len(pending)
                and ((single and j == i) or total + pending[j][1] <= budget)
                and (j == i or slots + pending[j][2] <= slot_budget)
            ):
                total += pending[j][1]
                slots += pending[j][2]
                subset.append(pending[j][0])
                j += 1
            if len(subset) > 1 and (total > budget or slots > slot_budget):
                return (
                    "error",
                    "O2: a chunk of several queries past the budgets",
                )
            if len(subset) == 1 and total > (budget0 if single else budget):
                return "error", "O2: a lone query past the workspace staging"
            ok, nxt, grew, err = call(subset, max(slots, 1))
            if err:
                return "error", err
            nxt_all += nxt
            grew_any = grew_any or grew
            i = j
        stalled = (
            stalled + 1
            if (len(nxt_all) == len(pending) and not grew_any)
            else 0
        )
        if stalled >= STALL:
            return "error", "stalled"
        pending = nxt_all
    return "done", got


def main():
    """Run the four variants on the same random cases; exit 1 if the code as written fails O1."""
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    rng = random.Random(20261219)
    variants = [
        ("never", "never", False),
        ("always", "always", False),
        ("halved (RR-2)", "halved", False),
        ("halved+single (the code)", "halved", True),
    ]
    fails = {v[0]: 0 for v in variants}
    first = {}
    legit = 0
    for _ in range(trials):
        n = rng.randint(1, 6)
        counts = [rng.randint(0, 12) for _ in range(n)]
        max_k = rng.choice([0, 0, 3, 8])
        budget0 = rng.randint(1, 40)
        dev_stage = rng.choice(
            [budget0, max(1, budget0 // 2), rng.randint(1, budget0)]
        )
        dev_slots = rng.choice([10**9, rng.randint(1, 40)])
        rows = [min(c, max_k) if max_k > 0 else c for c in counts]
        # a query alone fits the device: its row's pairs within the workspace budget and the
        # device's staging, its row within the device's output slots
        fits = all(
            r <= min(budget0, dev_stage) and r <= dev_slots for r in rows
        )
        legit += 0 if fits else 1
        seed = rng.random()
        for name, report, single in variants:
            st, res = run(
                counts,
                max_k,
                budget0,
                dev_stage,
                dev_slots,
                report,
                random.Random(seed),
                single,
            )
            if (st == "error" and fits) or (st == "done" and res != rows):
                fails[name] += 1
                first.setdefault(
                    name, (counts, max_k, budget0, dev_stage, dev_slots, res)
                )
    print(
        f"{trials} calls ({legit} where some row cannot fit the device; errors allowed there)"
    )
    for name, _, _ in variants:
        print(f"O1 {name}: {fails[name]} failures; first: {first.get(name)}")
    ok = fails["halved+single (the code)"] == 0 and fails["halved (RR-2)"] > 0
    print(
        "RESULT:",
        "PASS (the code; the RR-2 variant reproduces its false errors)"
        if ok
        else "FAIL",
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
