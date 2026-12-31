# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Randomized check of the warp-aggregated appends against the per-pair ones.

Models search_kernels.cuh warp_append (key sink) and warp_accept (pair sink,
capped and uncapped) in two forms: per-pair atomics (ops_old, the reference) and
the code's one atomic per same-query group per round j (ops_new). Atomics of
different warps interleave in a random order; a warp's rounds run in program order.

Checked per query, per-pair vs grouped:
  counts / query_counts equal; incomplete need (atomicMax) equal; written key
  slots are exactly 0..min(count, per_query)-1, each once, with keys of that
  query; staged pairs (cap) number min(count, max_k) and are pairs of the
  query; pair-sink slots are distinct.
"""

import random
import sys


def lanes_pairs(rng, n_q, m, w):
    """Pairs per lane of warp w: c <= m pairs, packed first, queries in 0..n_q-1."""
    out = []
    for lane in range(32):
        c = rng.randint(0, m)
        out.append([(rng.randrange(n_q), (w, lane, j)) for j in range(c)])
    return out


def ops_old(warp):
    """Per-pair ops of one warp, in program order (lanes of a round in any order)."""
    ops = []
    m = max(len(p) for p in warp)
    for j in range(m):
        rnd = [(warp[lane][j], 1) for lane in range(32) if j < len(warp[lane])]
        ops.append([[x] for x in rnd])
    return ops


def ops_new(warp):
    """Group the ops: per round j, one op per same-query group (lane order)."""
    ops = []
    m = max(len(p) for p in warp)
    for j in range(m):
        groups = {}
        for lane in range(32):
            if j < len(warp[lane]):
                q, pid = warp[lane][j]
                groups.setdefault(q, []).append(((q, pid), 1))
        ops.append(list(groups.values()))
    return ops


def run(warps, grouped, per_query, max_k, rng):
    """Execute the atomics of all warps in a random interleaving."""
    counts, need, keys = {}, {}, {}
    qcounts, staged = {}, {}
    seqs = [(ops_new if grouped else ops_old)(w) for w in warps]
    # flatten each warp's rounds; groups of a round in random order
    streams = []
    for s in seqs:
        flat = []
        for rnd in s:
            rnd = rnd[:]
            rng.shuffle(rnd)
            flat.extend(rnd)
        streams.append(flat)
    pos = [0] * len(streams)
    live = [i for i in range(len(streams)) if streams[i]]
    while live:
        i = rng.choice(live)
        grp = streams[i][pos[i]]
        pos[i] += 1
        if pos[i] == len(streams[i]):
            live.remove(i)
        q = grp[0][0][0]
        n = len(grp)
        # key sink (warp_append / append_one)
        base = counts.get(q, 0)
        counts[q] = base + n
        if base + n > per_query:
            need[q] = max(need.get(q, 0), base + n)
        for r, ((_, pid), _) in enumerate(grp):
            slot = base + r
            if slot < per_query:
                assert (q, slot) not in keys, "duplicate key slot"
                keys[(q, slot)] = pid
        # pair sink (warp_accept): stage_count(q, n)
        old = qcounts.get(q, 0)
        qcounts[q] = old + n
        st = n if max_k == 0 else (0 if old >= max_k else min(max_k - old, n))
        for r, ((_, pid), _) in enumerate(grp):
            if r < st:
                staged.setdefault(q, []).append(pid)
    return counts, need, keys, qcounts, staged


def check(rng, trials):
    """Compare grouped and per-pair runs; return the number of failures."""
    fails = 0
    for t in range(trials):
        n_q = rng.randint(1, 6)
        m = rng.randint(1, 4)
        n_w = rng.randint(1, 4)
        per_query = rng.randint(1, 40)
        max_k = rng.choice([0, rng.randint(1, 40)])
        warps = [lanes_pairs(rng, n_q, m, w) for w in range(n_w)]
        pq = {}
        for w in warps:
            for lane in w:
                for q, pid in lane:
                    pq.setdefault(q, set()).add(pid)
        a = run(warps, False, per_query, max_k, rng)
        b = run(warps, True, per_query, max_k, rng)
        ok = a[0] == b[0] and a[1] == b[1] and a[3] == b[3]
        for res in (a, b):
            counts, need, keys, qcounts, staged = res
            for q, pids in pq.items():
                c = len(pids)
                ok &= counts[q] == c and qcounts[q] == c
                ok &= need.get(q, 0) == (c if c > per_query else 0)
                slots = sorted(s for (qq, s) in keys if qq == q)
                ok &= slots == list(range(min(c, per_query)))
                ok &= all(keys[(q, s)] in pids for s in slots)
                kept = staged.get(q, [])
                ok &= len(kept) == (c if max_k == 0 else min(c, max_k))
                ok &= len(set(kept)) == len(kept) and set(kept) <= pids
        if not ok:
            fails += 1
            if fails <= 3:
                print("FAIL trial", t, file=sys.stderr)
    return fails


def main():
    """Run the trials for the given seeds."""
    total = 0
    for seed in (1, 2):
        rng = random.Random(seed)
        f = check(rng, 10000)
        print(f"seed {seed}: 10000 trials, failures: {f}")
        total += f
    sys.exit(1 if total else 0)


if __name__ == "__main__":
    main()
