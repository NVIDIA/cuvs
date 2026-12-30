# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check of the bit-plane deferred exact level's window bound (search.cuh deferred_exact).

Transcribed from search.cuh: deferred_exact (begin_batch, reserve, append, decide, note,
note_capacity, max_window_queries) and range_search's batch loop with cap_batch, in three versions:
"exact" (the window grows to `need` only), "geometric" (geometric growth up to max_window_queries)
and "capped" (the code; DW-4: growth capped at what the budget leaves next to the other buffer's
capacity, the other buffer shrunk to its content when the content needs it, a new window releasing
the old window's buffers). Sizes only: a prepared query takes query_bytes()
= 4 * padded_dim + sizeof(query_params) = 4 * padded_dim + 32 bytes (8 floats, search_kernels.cuh);
a pending pair 64 bytes as the budget counts it (kBytesPerPair), of which 12 are kept (rows, query
ids) and 52 are the gather's sort at a decide.

D1 (the documented logical bound): after every append, the window and the pairs of the batches
    before the current one take at most the budget (peak_share <= 1), and a one-batch window fits
    (the DW-3 cap).
D2 (allocated device bytes, reported): the window's buffers and the pair buffers by capacity, plus
    the sort at a decide, and the old and new buffers both held while one is copied.
D3 (capped only, asserted): the capacities as the budget counts them (window capacity x
    query_bytes + pair capacity x 64, i.e. peak_alloc_share) and the allocated bytes stay within
    the budget plus the current batch's own pairs (the documented exception) after every
    allocation and at every decide. The transient of a copy (old + new buffer) is reported apart.
"""

import random
import sys

# sizeof(query_params) (search_kernels.cuh): t_in, t_out, t_strict, t_reject, sq, qe, qn, radius
QUERY_PARAMS_BYTES = 32


class Deferred:
    """The size accounting of deferred_exact."""

    def __init__(self, budget, qb, version):
        """Set the budget (bytes), query_bytes() and the version transcribed."""
        self.budget = budget
        self.qb = qb
        self.version = version
        self.w0 = self.wq = self.m = 0
        self.qcap = 0  # qp.size()
        self.rcap = 0  # rows.size()
        self.own = 0  # the current batch's own pairs (on top of the bound)
        self.peak_share = 0.0
        self.peak_alloc = 0  # allocated bytes, steady and at decides
        self.peak_transient = 0  # including a copy's old and new buffers
        self.peak_excl_own = (
            0  # allocated, less the current batch's own pairs (64 B each)
        )
        self.d1 = []
        self.d3 = []

    def mwq(self):
        """max_window_queries: budget / query_bytes, at least 1."""
        return max(1, self.budget // self.qb)

    def alloc(self, extra=0):
        """Allocated bytes now (capacities), plus `extra`."""
        return self.qcap * self.qb + self.rcap * 12 + extra

    def counted(self):
        """Return the capacities as the budget counts them (note_capacity)."""
        return self.qcap * self.qb + self.rcap * 64

    def check_d3(self, where, value):
        """D3: within the budget plus the current batch's own pairs."""
        self.peak_excl_own = max(self.peak_excl_own, value - 64 * self.own)
        if self.version == "capped" and value > self.budget + 64 * self.own:
            self.d3.append((where, value / self.budget))

    def steady(self, where):
        """Record a steady state after an allocation."""
        self.peak_alloc = max(self.peak_alloc, self.alloc())
        self.peak_transient = max(self.peak_transient, self.alloc())
        self.check_d3(where + " counted", self.counted())

    def copy(self, extra):
        """Record a copy, which holds the old buffer and the new one (`extra` bytes) at once."""
        self.peak_transient = max(self.peak_transient, self.alloc(extra))

    def decide(self):
        """Decide the pending pairs: the gather's sort takes 52 bytes a pair on top."""
        if self.m == 0:
            return
        at = self.alloc(52 * self.m)
        self.peak_alloc = max(self.peak_alloc, at)
        self.peak_transient = max(self.peak_transient, at)
        self.check_d3("decide", at)
        self.m = 0

    def begin_batch(self, q0, b):
        """Begin_batch: a window that would pass the budget is decided and restarted."""
        # the previous batch's pairs stop counting on top: they fit with this batch's window, or
        # they are decided now
        own, self.own = self.own, 0
        if self.wq > 0:
            need = (q0 + b - self.w0) * self.qb + self.m * 64
            if need > self.budget:
                self.own = own  # still on top at this decide
                self.decide()
                self.own = 0
                self.wq = 0
                if self.version == "capped":
                    self.qcap = 0  # qs/qp resize(0) + shrink_to_fit
        if self.wq == 0:
            self.w0 = q0

    def reserve(self, q0, b):
        """Reserve the window's queries [w0, q0 + b)."""
        need = q0 + b - self.w0
        if self.qcap >= need:
            return
        if self.version == "exact":
            cap = need
        elif self.version == "geometric":
            cap = min(max(need, 2 * self.qcap), max(need, self.mwq()))
        else:
            if (
                need * self.qb + self.rcap * 64 > self.budget
                and self.rcap > self.m
            ):
                self.copy(self.m * 12)
                self.rcap = self.m
                self.steady("reserve shrink")
            left = max(0, self.budget - self.rcap * 64)
            cap = max(need, min(2 * self.qcap, left // self.qb))
        self.copy(cap * self.qb)
        self.qcap = cap
        self.steady("reserve")

    def append(self, q0, b, mb):
        """Append the batch's queries and its mb pairs."""
        self.wq = q0 + b - self.w0
        if mb == 0:
            return
        if self.m > 0 and self.wq * self.qb + (self.m + mb) * 64 > self.budget:
            self.decide()
        if self.rcap < self.m + mb:
            if self.version == "capped":
                if (
                    self.qcap * self.qb + (self.m + mb) * 64 > self.budget
                    and self.qcap > self.wq
                ):
                    self.copy(self.wq * self.qb)
                    self.qcap = self.wq
                    self.steady("append shrink")
                left = max(0, self.budget - self.qcap * self.qb)
                cap = max(self.m + mb, min(2 * self.rcap, left // 64))
            else:
                cap = max(self.m + mb, 2 * self.rcap)
            self.own = mb
            self.copy(cap * 12)
            self.rcap = cap
            self.steady("append")
        self.own = mb
        self.m += mb
        window = self.wq * self.qb
        prior = (self.m - mb) * 64
        share = (window + prior) / self.budget
        self.peak_share = max(self.peak_share, share)
        if share > 1:
            self.d1.append(("peak_share", q0, b, share))


def run_call(rng, budget, qb, bq_planner, n_queries, pair_gen, version):
    """Run one call's batch loop (range_search with cap_batch); return the model."""
    d = Deferred(budget, qb, version)
    bq = min(bq_planner, d.mwq())  # cap_batch
    q0 = 0
    while q0 < n_queries:
        b = min(bq, n_queries - q0)
        d.begin_batch(q0, b)
        d.reserve(q0, b)
        if d.wq == 0 and b * qb > budget and budget >= qb:
            d.d1.append(("one-batch window over the budget", q0, b))
        d.append(q0, b, pair_gen(rng, b))
        q0 += b
    d.decide()
    return d


VERSIONS = ("exact", "geometric", "capped")


def main():
    """Randomized sequences plus the DW-3 example; exit 1 if D1 or D3 fails."""
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 50000
    rng = random.Random(20261219)
    # DW-3's example: pd 4096, band_capacity 64, max_batch 4096, 64 MiB free
    qb = 4 * 4096 + QUERY_PARAMS_BYTES
    budget = (64 << 20) // 4
    d = run_call(rng, budget, qb, 4096, 4096 * 3, lambda r, b: 0, "capped")
    print(
        f"DW-3 example: max_window_queries {d.mwq()}, window {d.mwq() * qb} B of budget "
        f"{budget} B, D1 failures {len(d.d1)}"
    )
    bad = {v: 0 for v in VERSIONS}
    worst = {v: (0, None) for v in VERSIONS}
    worst_t = {v: (0, None) for v in VERSIONS}
    worst_excl = 0.0
    at_worst = {}  # every version's ratio on the call where "geometric" peaks
    for _ in range(trials):
        qb = 4 * rng.choice([32, 128, 1024, 4096]) + QUERY_PARAMS_BYTES
        budget = rng.choice([1 << 16, 1 << 20, 16 << 20, 256 << 20])
        bq_planner = rng.choice([1, 7, 64, 1024, 65536])
        n_queries = rng.randint(1, 20) * min(bq_planner, max(1, budget // qb))
        heavy = rng.random()
        scale = budget // 64

        def pairs(r, b, heavy=heavy, scale=scale):
            x = r.random()
            if x < heavy * 0.5:
                return 0
            return r.randint(0, max(1, int(scale * r.random() ** 3)))

        seed = rng.random()
        shape = (qb, budget, bq_planner, n_queries)
        ratios = {}
        for v in VERSIONS:
            d = run_call(
                random.Random(seed),
                budget,
                qb,
                bq_planner,
                n_queries,
                pairs,
                v,
            )
            ratios[v] = d.peak_transient / budget
            if v == "capped":
                worst_excl = max(worst_excl, d.peak_excl_own / budget)
            if d.d1 or d.d3:
                bad[v] += 1
                if v == "capped" and bad[v] <= 3:
                    print("FAIL", v, (d.d1 + d.d3)[:2], shape)
            r = d.peak_alloc / budget
            if r > worst[v][0]:
                worst[v] = (r, shape)
            t = d.peak_transient / budget
            if t > worst_t[v][0]:
                worst_t[v] = (t, shape)
        if ratios["geometric"] >= worst_t["geometric"][0]:
            at_worst = dict(ratios)
    print(
        f"D1 + D3 (capped, the code as written): {trials} calls, {bad['capped']} failures"
    )
    for v in VERSIONS:
        print(
            f"D2 {v}: allocated / budget at most {worst[v][0]:.3f} (with a copy's old and new "
            f"buffers {worst_t[v][0]:.3f}); worst at (query_bytes, budget, planner batch, "
            f"queries) = {worst[v][1]}"
        )
    print(
        "on the call where geometric peaks: "
        + ", ".join(f"{v} {at_worst.get(v, 0):.3f}" for v in VERSIONS)
        + " (allocated with copies / budget)"
    )
    print(
        f"capped: allocated less the current batch's own pairs, at most {worst_excl:.3f} of the "
        "budget (steady states and decides)"
    )
    ok = bad["capped"] == 0
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
