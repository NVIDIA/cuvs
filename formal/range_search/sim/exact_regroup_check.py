# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check of the bit-plane exact level's regroup by row (range_search_params::exact_regroup).

Transcribed (the scan at 256 threads; the device gate regroup_taken and the capped regroup_grid; the count
and scatter blocks virtual, taken in turn by the cooperative grid's blocks; kRegroupGroups groups of 32 keys
per warp step; the static gate's exact_regroup, default off: off, there is no regroup launch, workspace or
estimate, so the checks below concern a search with it on):
- search.cuh: regroup_grid, regroup_count_kernel, regroup_scan_kernel, regroup_scatter_kernel,
  regroup_exact_pairs; the gate and the workspace in search_into_sink (step 6, rows in device
  memory); the batch loop's out-of-memory retry in range_search;
- search_kernels.cuh: exact_pairs (P from m and the warps; the flat read (query << 32 | position)
  against key_at_after), warp_push_any<false> (one atomic for the slots, per-query counts);
- scan_planner.hpp: make_regroup_layout; bitplane_scan.cu: bitplane_memory's regroup_bytes;
- pair_sink.cu: row_sizes_of / row_rule_of for an uncapped `any` (the row written iff it is not
  flagged and it is empty or ends within the capacity with all its pairs kept), the row's pairs in
  dataset-index order.

Parts:
A. The regroup is a permutation of the band's (query, position) pairs, non-decreasing by bucket,
   every slot of [0, m) written once, each bucket's cursor ending at its exclusive start + count.
   The grid as in regroup_grid, with its clamps (x 1024, y 65535) and scaled-down clamps so that
   both grid-stride loops run at small sizes; the scatter's warp steps in a random global order.
B. A pair's decision and distance are a function of (query, position) only, so the per-query and
   the regrouped exact level stage the same multiset of (query, id, distance) and the same counts;
   the finalization then gives the same CSR and statuses whenever the staging holds every pair.
   Under staging overflow the kept pairs depend on the push order: statuses can differ between the
   two paths, and also between two schedules of the per-query path alone (as without the regroup).
C. The batch loop with the regroup allocated last and freed before any other allocation: with a
   workspace whose allocations succeed iff the live bytes fit (a limiting adaptor, or no pool),
   every other allocation sees the same live bytes, so pq, the batch sizes, the retries and the
   flagged queries are the same with the regroup on, off or failing; a failed regroup never reaches
   the retry. With a growing pool that keeps its chunks (no release), a witness is searched where
   a later allocation's success differs (the scope of the claim, not a code defect).
G. The device gate selects exactly one exact kernel, the regroup kernels running exactly when
   the flat one decides; the gate's product fits 64 bits.
D. bitplane_memory's regroup_bytes is the allocation (the same make_regroup_layout call, own_pairs
   iff the index has no refine levels, the same static gate), over a grid of shapes.

Also S: the one-block scan's per-thread ranges tile [0, n_buckets) at 256 threads for every bucket
count up to 100,000 and at the 2^32-row maximum.

Mutations (must fail): the scan inclusive, the scan's ranges sized for 1024 threads at 256, the scatter rank inclusive, no grid.y loop, a wrong
grid.x stride, count and scatter with different shifts, one bucket too few, the pairs written over
the band they are read from, the query and position halves swapped in the flat read, a distance
that depends on the lane holding the pair.
"""

import random
import sys

SHIFT = 9
THREADS = 256
SCAN_THREADS = 256  # kRegroupScanThreads
MASK32 = 0xFFFFFFFF


class Fail(Exception):
    """A violated property."""


def up256(x):
    """Round up to 256 bytes (make_regroup_layout's `up`)."""
    return (x + 255) // 256 * 256


def make_regroup_layout(n_rows, per_query, n_queries, own_pairs):
    """scan_planner.hpp: make_regroup_layout."""
    n_buckets = (max(n_rows, 0) >> SHIFT) + 1
    pairs = up256(8 * per_query * n_queries) if own_pairs else 0
    counts = up256(8 * n_buckets)
    return {
        "n_buckets": n_buckets,
        "pairs": 0,
        "counts": pairs,
        "starts": pairs + counts,
        "bytes": pairs + 2 * counts,
    }


def regroup_grid(per_query, n_queries, xcap, ycap):
    """search.cuh: regroup_grid (the clamps as parameters; xcap None: max(1, 1024 / y))."""
    y = max(1, min(n_queries, ycap))
    x = (per_query + 8 * THREADS - 1) // (8 * THREADS)
    cap = max(1, 1024 // y) if xcap is None else xcap
    return max(1, min(x, cap)), y


def warp_steps(offsets, per_query, nq, gx, gy, mut, groups=1):
    """The (q, w) warp steps of the count and scatter kernels' two grid-stride loops; with `groups`
    (kRegroupGroups) a warp step takes `groups` groups of 32 consecutive keys from
    (bx * 256 + warp * 32) * groups, by gx * 256 * groups, each group one (q, w) step here (a group
    at or past n has no valid lane and issues nothing).
    """
    steps = []
    stride = (
        gx
        * (32 if mut == "stride" else THREADS)
        * (1 if mut == "ilp_stride" else groups)
    )
    for by in range(gy):
        q = by
        while q < nq:
            n = offsets[q + 1] - offsets[q]
            for bx in range(gx):
                for wi in range(THREADS // 32):
                    w = (bx * THREADS + wi * 32) * (
                        1 if mut == "ilp_base" else groups
                    )
                    while w < n:
                        for j in range(groups):
                            if w + 32 * j < n:
                                steps.append((q, w + 32 * j, n))
                        w += stride
            if mut == "no_yloop":
                break
            q += gy
    return steps


def warp_steps_virtual(offsets, per_query, nq, gx, gy, real):
    """B: the count / scatter blocks (bx, by) of regroup_grid are virtual, taken by the
    cooperative grid's `real` blocks in turn (vb = blockIdx.x, += gridDim.x; bx = vb % gx,
    by = vb / gx), each running the per-block loops.
    """
    steps = []
    n_blocks = gx * gy
    for rb in range(real):
        for vb in range(rb, n_blocks, real):
            bx, by = vb % gx, vb // gx
            q = by
            while q < nq:
                n = offsets[q + 1] - offsets[q]
                for wi in range(THREADS // 32):
                    w = bx * THREADS + wi * 32
                    while w < n:
                        steps.append((q, w, n))
                        w += gx * THREADS
                q += gy
    return steps


def check_virtual(rng):
    """The virtual blocks give every warp step of the regroup grid exactly once, for any real grid."""
    nq, pq = rng.randrange(1, 1500), rng.randrange(1, 3000)
    offsets = [0]
    for _ in range(nq):
        offsets.append(offsets[-1] + rng.randrange(pq + 1))
    gx, gy = regroup_grid(pq, nq, None, 65535)
    want = sorted(warp_steps(offsets, pq, nq, gx, gy, None))
    if len(set(want)) != len(want):
        raise Fail("a warp step twice in the regroup grid")
    for real in (1, 7, 528, rng.randrange(1, 3000)):
        if sorted(warp_steps_virtual(offsets, pq, nq, gx, gy, real)) != want:
            raise Fail(
                f"virtual blocks over {real} real blocks differ from the regroup grid"
            )


def lane_groups(buf, q, w, n, per_query, shift):
    """One warp step's lanes grouped by bucket (__match_any_sync), each group in lane order."""
    groups = {}
    for lane in range(32):
        if w + lane < n:
            pos = buf[q * per_query + w + lane] & MASK32  # key_position
            groups.setdefault(pos >> shift, []).append((lane, pos))
    return groups


def regroup(
    keys,
    offsets,
    per_query,
    nq,
    n_rows,
    rng,
    xcap=1024,
    ycap=65535,
    mut=None,
    groups=1,
):
    """regroup_exact_pairs: count, one-block scan, scatter; returns (pairs[0:m], counts, starts)."""
    lay = make_regroup_layout(n_rows, per_query, nq, True)
    nb = lay["n_buckets"] - (1 if mut == "nb_minus" else 0)
    counts = [0] * nb
    gx, gy = regroup_grid(per_query, nq, xcap, ycap)
    steps = warp_steps(offsets, per_query, nq, gx, gy, mut, groups)
    count_shift = SHIFT - 1 if mut == "shift" else SHIFT
    for q, w, n in steps:  # the count's atomics commute
        for b, g in lane_groups(keys, q, w, n, per_query, count_shift).items():
            counts[b] += len(
                g
            )  # one atomicAdd of __popc(same) by the group's leader
    # regroup_scan_kernel: one block of SCAN_THREADS threads, each a range of buckets
    starts = [0] * nb
    ranges = scan_ranges(
        nb, SCAN_THREADS, 1024 if mut == "scan_threads" else SCAN_THREADS
    )
    sums = [sum(counts[lo:hi]) for lo, hi in ranges]
    run = 0
    for t in range(len(ranges)):
        start = run + (
            sums[t] if mut == "inclusive" else 0
        )  # BlockScan ExclusiveSum
        lo, hi = ranges[t]
        run += sums[t]
        for i in range(lo, hi):
            starts[i] = start
            start += counts[i]
    excl = list(starts)
    m = offsets[nq]
    # the scatter: warp steps in a random global order; pairs into their own buffer, or (mutation)
    # into the band being read
    buf = keys if mut != "alias" else list(keys)
    out = buf if mut == "alias" else [None] * (nq * per_query)
    order = list(steps)
    rng.shuffle(order)
    written = [False] * len(out)
    for q, w, n in order:
        for b, g in lane_groups(buf, q, w, n, per_query, SHIFT).items():
            base = starts[b]
            starts[b] += len(
                g
            )  # the leader's atomicAdd, shuffled to the group
            for rank, (lane, pos) in enumerate(
                g
            ):  # __popc(same & ((1u << lane) - 1u))
                slot = base + rank + (1 if mut == "rank_incl" else 0)
                if not 0 <= slot < m:
                    raise Fail(f"slot {slot} outside [0, {m})")
                if written[slot] and mut != "alias":
                    raise Fail(f"slot {slot} written twice")
                written[slot] = True
                out[slot] = (q << 32) | pos
    return out[:m], counts, starts, excl


def scan_ranges(n, threads, per_threads):
    """regroup_scan_kernel's ranges: thread t takes [lo, hi), per = ceil(n / per_threads)."""
    per = (n + per_threads - 1) // per_threads
    out = []
    for t in range(threads):
        lo = t * per if t * per < n else n
        hi = lo + per if lo + per < n else n
        out.append((lo, hi))
    return out


def check_scan_cover(n, threads=SCAN_THREADS, per_threads=SCAN_THREADS):
    """The one-block scan's ranges tile [0, n) in thread order (so the block scan is the prefix)."""
    r = scan_ranges(n, threads, per_threads)
    if (
        r[0][0] != 0
        or r[-1][1] != n
        or any(r[t][1] != r[t + 1][0] for t in range(threads - 1))
    ):
        raise Fail(f"scan ranges do not tile [0, {n}) at {threads} threads")


def random_band(rng, nq, pq, n_rows):
    """A band: per-query counts (some 0, some full), runs of consecutive positions, list bits."""
    keys = [0] * (nq * pq)
    offsets = [0]
    for q in range(nq):
        r = rng.random()
        count = 0 if r < 0.15 else (pq if r < 0.3 else rng.randrange(pq + 1))
        pos = rng.randrange(n_rows)
        seen = set()
        j = 0
        while j < count and len(seen) < n_rows:
            pos = (
                rng.randrange(n_rows)
                if rng.random() < 0.15
                else (pos + 1) % n_rows
            )
            if pos in seen:
                pos = rng.randrange(n_rows)
                continue
            seen.add(pos)
            keys[q * pq + j] = (
                rng.randrange(1 << 16) << 32
            ) | pos  # the list part is not read
            j += 1
        offsets.append(offsets[-1] + j)
        for k in range(j, pq):
            keys[q * pq + k] = rng.getrandbits(
                64
            )  # slots past the count: garbage
    return keys, offsets


def check_regroup(rng, nq, pq, n_rows, xcap, ycap, mut=None, groups=1):
    """Part A on one band; returns the band and its regrouped pairs."""
    keys, offsets = random_band(rng, nq, pq, n_rows)
    pairs, counts, starts, excl = regroup(
        keys, offsets, pq, nq, n_rows, rng, xcap, ycap, mut, groups
    )
    want = sorted(
        (q, keys[q * pq + j] & MASK32)
        for q in range(nq)
        for j in range(offsets[q + 1] - offsets[q])
    )
    have = sorted((p >> 32, p & MASK32) for p in pairs)
    if have != want:
        raise Fail("not a permutation of the band's pairs")
    for i in range(1, len(pairs)):
        if (pairs[i - 1] & MASK32) >> SHIFT > (pairs[i] & MASK32) >> SHIFT:
            raise Fail(f"bucket order broken at {i}")
    for b, c in enumerate(counts):
        if starts[b] != excl[b] + c:
            raise Fail(f"bucket {b} cursor {starts[b]} != {excl[b]} + {c}")
    return keys, offsets, pairs


def pair_value(q, pos, salt, lane, mut):
    """The decision and fp32 distance of a pair: a function of (query, row) only."""
    h = (q * 0x9E3779B1 ^ pos * 0x85EBCA77 ^ salt) & MASK32
    h = (h ^ (h >> 15)) * 0x2C1B3C6D & MASK32
    d = (h % 100000) / 1024.0
    if mut == "lane_sum":
        d += lane / 4096.0
    return h % 3 != 0, d


def exact_level(pairs_of, m, n_warps, rng):
    """exact_pairs' work split: warp ww takes P consecutive pairs per step, the warps interleaved."""
    p = 1
    while p < 32 and 2 * p * n_warps <= m:
        p *= 2
    queues = []
    for ww in range(n_warps):
        steps = []
        w0 = ww * p
        while w0 < m:
            steps.append([pairs_of(w0 + pi) for pi in range(min(p, m - w0))])
            w0 += n_warps * p
        queues.append(steps)
    while any(queues):
        live = [s for s in queues if s]
        yield live[rng.randrange(len(live))].pop(0)


def stage(sink, pushes):
    """warp_push_any<false>: one atomic for the warp's slots, the count of every query."""
    if not pushes:
        return
    base = sink["total"]
    sink["total"] += len(pushes)
    for rank, (q, pid, d) in enumerate(pushes):
        sink["counts"][q] += 1
        if base + rank < sink["capacity"]:
            sink["slots"][base + rank] = (q, pid, d)


def finalize(sink, nq, flagged, out_capacity):
    """An uncapped `any` row: written iff not flagged and empty or within capacity, all kept."""
    overflowed = sink["total"] > sink["capacity"]
    kept = [0] * nq
    rows = [[] for _ in range(nq)]
    for s in sink["slots"][: min(sink["total"], sink["capacity"])]:
        kept[s[0]] += 1
        rows[s[0]].append((s[1], s[2]))
    result, end = [], 0
    for q in range(nq):
        cnt = sink["counts"][q]
        end += cnt
        kq = kept[q] if overflowed else cnt
        write = not flagged[q] and (
            cnt == 0 or (end <= out_capacity and kq >= cnt)
        )
        status = (
            "incomplete"
            if flagged[q]
            else ("complete" if write else "overflow")
        )
        result.append((status, tuple(sorted(rows[q])) if write else None))
    return result


def search_answer(
    keys,
    offsets,
    pq,
    nq,
    pairs,
    ids,
    pre,
    flagged,
    capacity,
    out_cap,
    salt,
    rng,
    flat,
    mut=None,
):
    """Code-level pushes, then the exact level (per query, or regrouped), then the finalization."""
    sink = {
        "total": 0,
        "capacity": capacity,
        "counts": [0] * nq,
        "slots": [None] * capacity,
    }
    for q, pos in rng.sample(
        pre, len(pre)
    ):  # the scan's and refine levels' accepted pairs
        stage(sink, [(q, ids[pos], pair_value(q, pos, salt, 0, None)[1])])
    m = offsets[nq]

    def per_query(w):  # key_at_after: the query of slot w, its key
        q = next(i for i in range(nq) if offsets[i] <= w < offsets[i + 1])
        return q, keys[q * pq + (w - offsets[q])] & MASK32

    def regrouped(w):
        p = pairs[w]
        if mut == "q_swap":
            return p & MASK32, p >> 32
        return p >> 32, p & MASK32

    n_warps = rng.randrange(1, 70)
    for step in exact_level(regrouped if flat else per_query, m, n_warps, rng):
        pushes = []
        for lane, (q, pos) in enumerate(step):
            if q >= nq or pos >= len(ids):
                raise Fail("pair outside the batch or the rows")
            acc, d = pair_value(q, pos, salt, lane, mut)
            if acc:
                pushes.append((q, ids[pos], d))
        stage(sink, pushes)
    return finalize(sink, nq, flagged, out_cap), sink["total"]


def part_b_case(rng, mut=None, tight=False):
    """Part B: per-query and regrouped exact levels on one batch; returns (overflowed, differ)."""
    nq, pq, n_rows = (
        rng.randrange(1, 24),
        rng.randrange(1, 120),
        rng.randrange(1, 3000),
    )
    keys, offsets, pairs = check_regroup(
        rng,
        nq,
        pq,
        n_rows,
        rng.choice((1, 2, 1024)),
        rng.choice((1, 3, 65535)),
    )
    ids = list(range(n_rows))
    rng.shuffle(ids)
    band = {
        (q, keys[q * pq + j] & MASK32)
        for q in range(nq)
        for j in range(offsets[q + 1] - offsets[q])
    }
    pre = list(
        {
            (rng.randrange(nq), rng.randrange(n_rows))
            for _ in range(rng.randrange(40))
        }
        - band
    )
    flagged = [rng.random() < 0.1 for _ in range(nq)]
    salt = rng.getrandbits(32)
    total_max = len(pre) + offsets[nq]
    capacity = (
        rng.randrange(1, max(2, total_max))
        if tight
        else total_max + rng.randrange(4)
    )
    out_cap = (
        rng.randrange(total_max + 2) if rng.random() < 0.3 else total_max + 1
    )
    seed = rng.getrandbits(32)
    a, total = search_answer(
        keys,
        offsets,
        pq,
        nq,
        pairs,
        ids,
        pre,
        flagged,
        capacity,
        out_cap,
        salt,
        random.Random(seed),
        False,
    )
    b, _ = search_answer(
        keys,
        offsets,
        pq,
        nq,
        pairs,
        ids,
        pre,
        flagged,
        capacity,
        out_cap,
        salt,
        random.Random(seed + 1),
        True,
        mut,
    )
    c, _ = search_answer(
        keys,
        offsets,
        pq,
        nq,
        pairs,
        ids,
        pre,
        flagged,
        capacity,
        out_cap,
        salt,
        random.Random(seed + 2),
        False,
    )
    overflowed = total > capacity
    if not overflowed and a != b:
        raise Fail("the regrouped exact level changes the answer")
    if overflowed:
        # still valid: every written row is the query's whole answer, flags kept
        truth = {}
        for q, pos in pre:  # accepted at a code level
            truth.setdefault(q, []).append(
                (ids[pos], pair_value(q, pos, salt, 0, None)[1])
            )
        for q, pos in sorted(band):
            acc, d = pair_value(q, pos, salt, 0, None)
            if acc:
                truth.setdefault(q, []).append((ids[pos], d))
        for res in (a, b):
            for q, (st, row) in enumerate(res):
                if (st == "incomplete") != flagged[q]:
                    raise Fail("incomplete status changed")
                if row is not None and row != tuple(sorted(truth.get(q, []))):
                    raise Fail("a written row is not the query's answer")
    return overflowed, a != b, a != c


class Alloc:
    """A workspace: a limit on live bytes, optionally over a growing pool that keeps its chunks."""

    def __init__(self, limit, device=None, pool0=0):
        self.limit, self.live, self.device = limit, 0, device
        self.chunks = (
            [[(pool0, None)]] if device is not None else []
        )  # blocks (size, owner)
        self.held = pool0
        self._sizes = {}

    def alloc(self, size, tag):
        if self.live + size > self.limit:
            raise MemoryError(tag)
        if self.device is not None:
            for ch in self.chunks:  # first fit over the free blocks
                for i, (s, o) in enumerate(ch):
                    if o is None and s >= size:
                        ch[i : i + 1] = [(size, tag)] + (
                            [(s - size, None)] if s > size else []
                        )
                        self.live += size
                        return
            if self.held + size > self.device:
                raise MemoryError(tag)
            self.chunks.append([(size, tag)])
            self.held += size
        self.live += size

    def free(self, tag):
        if self.device is not None:
            for ch in self.chunks:
                for i, (s, o) in enumerate(ch):
                    if o == tag:
                        ch[i] = (s, None)
                        j = 0
                        while j + 1 < len(ch):  # coalesce within the chunk
                            if ch[j][1] is None and ch[j + 1][1] is None:
                                ch[j : j + 2] = [
                                    (ch[j][0] + ch[j + 1][0], None)
                                ]
                            else:
                                j += 1
                        self.live -= s
                        return
        self.live -= self._sizes.pop(tag)

    def alloc_tracked(self, size, tag):
        """Alloc, remembering the size for a pool-less free."""
        self.alloc(size, tag)
        if self.device is None:
            self._sizes[tag] = size


def batch_loop(nq, ws, gathered, gate, force_oom):
    """range_search's batch loop: pq / batch from the budget, the retry before any pair is pushed."""
    budget = ws.limit // 4

    def pq_of(bud):
        return max(4, bud // 64)

    def bq_of(pq, bud):
        return max(1, min(nq, bud // (3 * pq)))

    pq = pq_of(budget)
    bq = bq_of(pq, budget)
    trace, q0, fallbacks, k = [], 0, 0, 0
    while q0 < nq:
        m = min(bq, nq - q0)
        scanning = False
        try:
            ws.alloc_tracked(3 * m * pq, "work")  # bands and queries
            ws.alloc_tracked(m * 2 + 8, "plan")
            scanning = True
            g = gathered[k % len(gathered)] * m
            ws.alloc_tracked(g, "gathered")  # levels on file, data-dependent
            if gate and m >= 2:
                try:
                    if force_oom:
                        raise MemoryError("simulated")
                    ws.alloc_tracked(m * pq + 4, "regroup")
                    ws.free("regroup")  # end of the exact level's block
                except MemoryError:
                    fallbacks += 1
            ws.free("gathered")
            ws.free("plan")
            ws.free("work")
        except MemoryError:
            for tag in ("gathered", "plan", "work"):
                try:
                    ws.free(tag)
                except (KeyError, ValueError):
                    pass
            if scanning or (bq == 1 and pq == pq_of(0)):
                trace.append(("error", q0))
                return trace, fallbacks
            budget //= 2
            pq = pq_of(budget)
            bq = bq_of(pq, budget)
            trace.append(("retry", q0, pq, bq))
            continue
        trace.append(("batch", q0, m, pq))
        q0 += m
        k += 1
    return trace, fallbacks


def random_loop(rng):
    """A batch-loop shape: queries, workspace limit, the gathered bytes per query of the batches."""
    return (
        rng.randrange(1, 40),
        rng.randrange(64, 4000),
        [rng.randrange(0, 30) for _ in range(rng.randrange(1, 4))],
    )


def part_c(rng, n_cases):
    """Part C on a live-bytes workspace: the regroup on, off and failing give the same batches."""
    for _ in range(n_cases):
        nq, limit, gathered = random_loop(rng)
        runs = {
            name: batch_loop(nq, Alloc(limit), gathered, gate, oom)
            for name, gate, oom in (
                ("off", False, False),
                ("on", True, False),
                ("oom", True, True),
            )
        }
        if not runs["off"][0] == runs["on"][0] == runs["oom"][0]:
            raise Fail(
                f"live-bytes workspace: the regroup changes the batches {runs}"
            )


def pool_witness(rng, tries):
    """Part C's note: a growing pool that keeps its chunks, where the regroup fails a later batch."""
    for _ in range(tries):
        nq, limit, gathered = random_loop(rng)
        device = rng.randrange(limit // 2, limit * 2)
        pool0 = rng.randrange(0, device + 1)
        off = batch_loop(
            nq, Alloc(limit, device, pool0), gathered, False, False
        )[0]
        on = batch_loop(
            nq, Alloc(limit, device, pool0), gathered, True, False
        )[0]
        if off != on and all(
            t[0] == "batch" for t in off
        ):  # it completes without the regroup, not with it
            return {
                "nq": nq,
                "limit": limit,
                "device": device,
                "pool0": pool0,
                "gathered": gathered,
                "off": off,
                "on": on,
            }
    return None


def part_d():
    """Part D: the estimate is the allocation, and the static gates agree."""
    n = 0
    for n_rows in (1, 511, 512, 513, 4097, 10**6, 10**7 + 3, 2**32 - 1):
        for pq in (1, 8, 4096, 685421):
            for b in (1, 63, 64, 128, 1024):
                for n_levels in (1, 2, 3, 4, 5):
                    n_refine = n_levels - 1
                    n_bands = (
                        0 if n_refine == 0 else (1 if n_refine == 1 else 2)
                    )
                    for select in ("any", "best"):
                        for max_k in (0, 5):
                            # bitplane_memory: select any, max_k 0, b >= 64; own_pairs: levels <= 1
                            est = (
                                make_regroup_layout(
                                    n_rows, pq, b, n_levels <= 1
                                )["bytes"]
                                if select == "any" and max_k == 0 and b >= 64
                                else 0
                            )
                            # search_into_sink: !refusing (max_k > 0 or a bound, set for best)
                            refusing = max_k > 0 or select == "best"
                            run = (
                                make_regroup_layout(
                                    n_rows, pq, b, n_bands == 0
                                )["bytes"]
                                if not refusing and b >= 64
                                else 0
                            )
                            if est != run:
                                raise Fail(
                                    f"estimate {est} != allocation {run}"
                                )
                            if est:
                                nb = n_rows // 512 + 1
                                doc = (
                                    up256(8 * pq * b) if n_levels == 1 else 0
                                ) + 2 * up256(8 * nb)
                                if est != doc:
                                    raise Fail(
                                        "the documented formula differs"
                                    )
                            n += 1
    return n


def part_g():
    """The device gate: every kernel evaluates regroup_taken from the same count, so for every m,
    row_bytes, min_bytes and flat_pairs exactly one exact kernel decides the pairs, and the regroup
    kernels run (and fill the pairs the flat kernel reads) exactly when it is the flat one.
    """
    n = 0
    big = (
        2**63 - 1
    ) // 2**14  # key_count below 2^49 (8-byte keys in memory) * 2^14 row bytes
    for m in (0, 1, 2, 1000, 2**30, big):
        for rb in (2, 4, 512, 16384):  # dim * sizeof(T), dim <= kMaxDim = 4096
            if m * rb >= 2**64:
                raise Fail("the gate's product overflows")
            for mb in {
                0,
                1,
                m * rb,
                m * rb + 1,
                max(0, m * rb - 1),
                128 << 20,
            }:
                for flat_set in (False, True):

                    def taken(m=m, rb=rb, mb=mb):
                        return (m * rb) % 2**64 >= mb

                    regroup_ran = (
                        flat_set and taken()
                    )  # clear / count / scan / scatter
                    flat_decides = flat_set and taken()
                    keys_decides = not (flat_set and taken())
                    if flat_decides == keys_decides:
                        raise Fail("not exactly one exact kernel")
                    if flat_decides and not regroup_ran:
                        raise Fail("flat pairs read without the regroup")
                    n += 1
    return n


def safe(fn, *args):
    """True iff fn passes (an IndexError or a Fail is a failure)."""
    try:
        fn(*args)
        return True
    except (Fail, IndexError, TypeError):
        return False


def main():
    """Run the parts and the mutations."""
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261219
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 600
    rng = random.Random(seed)
    ok = True
    # A: random bands, scaled-down clamps, then the real clamps with more than 65535 queries
    fails = 0
    for _ in range(trials):
        fails += not safe(
            check_regroup,
            rng,
            rng.randrange(1, 40),
            rng.randrange(1, 300),
            rng.randrange(1, 5000),
            rng.choice((1, 2, 1024)),
            rng.choice((1, 2, 3, 65535)),
        )
    fails += not safe(check_regroup, rng, 70001, 2, 4097, 1024, 65535)
    fails += not safe(check_regroup, rng, 3, 4500, 2**20, 1024, 65535)
    print(f"A regroup: {trials + 2} bands, {fails} failures")
    ok = ok and fails == 0
    # S: the scan's ranges tile every bucket count (1 .. 100000, the 2^32-row maximum and around it)
    big = (2**32 >> SHIFT) + 1
    sizes = list(range(1, 100001)) + [
        big - 1,
        big,
        2**23,
        2**23 + 255,
        2**23 + 257,
    ]
    fails = sum(not safe(check_scan_cover, n) for n in sizes)
    caught = sum(
        not safe(check_scan_cover, n, SCAN_THREADS, 1024) for n in sizes
    )
    print(
        f"S scan: {len(sizes)} bucket counts at {SCAN_THREADS} threads, {fails} failures; "
        f"ranges sized for 1024 threads: {caught} fail"
    )
    ok = ok and fails == 0 and caught > 0
    fails = 0
    for _ in range(trials):  # many buckets per thread
        fails += not safe(
            check_regroup,
            rng,
            rng.randrange(1, 6),
            rng.randrange(1, 400),
            rng.randrange(150000, 600000),
            1024,
            65535,
        )
    print(f"A regroup, 293..1172 buckets: {trials} bands, {fails} failures")
    ok = ok and fails == 0
    # A at the capped grid (x <= max(1, 1024 / y)), batches past 1024 queries included
    fails = 0
    for _ in range(trials // 3):
        fails += not safe(
            check_regroup,
            rng,
            rng.randrange(1, 1500),
            rng.randrange(1, 40),
            rng.randrange(1, 5000),
            None,
            65535,
        )
    fails += not safe(
        check_regroup, rng, 3, 9000, 4097, None, 65535
    )  # x capped at 341
    print(f"A regroup, capped grid: {trials // 3 + 1} bands, {fails} failures")
    ok = ok and fails == 0
    fails = 0
    for _ in range(trials // 2):  # kRegroupGroups 4 (and 2)
        fails += not safe(
            check_regroup,
            rng,
            rng.randrange(1, 60),
            rng.randrange(1, 3000),
            rng.randrange(1, 5000),
            rng.choice((None, 1, 2)),
            rng.choice((1, 3, 65535)),
            None,
            rng.choice((2, 4)),
        )
    fails += not safe(
        check_regroup, rng, 1100, 300, 4097, None, 65535, None, 4
    )  # x = 1 past 1024 queries
    print(
        f"A regroup, 4 (2) groups per warp step: {trials // 2 + 1} bands, {fails} failures"
    )
    ok = ok and fails == 0
    fails = sum(not safe(check_virtual, rng) for _ in range(trials // 6))
    print(
        f"V virtual blocks (B): {trials // 6} bands x 4 real grids, {fails} failures"
    )
    ok = ok and fails == 0
    try:
        print(
            f"G device gate: {part_g()} cases, exactly one exact kernel decides"
        )
    except Fail as e:
        print(f"G device gate: FAIL {e}")
        ok = False
    # B: answers without and with staging overflow
    fails = held = over = differ = rd_differ = 0
    for i in range(trials):
        tight = i % 3 == 0
        try:
            o, d, dc = part_b_case(rng, None, tight)
            over += o
            differ += d and o
            rd_differ += dc and o
            held += not o
        except Fail:
            fails += 1
    print(
        f"B answers: {trials} batches, {fails} failures; staging held every pair in {held} "
        f"(identical); overflowed in {over}: regrouped differs in {differ}, a second per-query "
        f"schedule differs in {rd_differ}"
    )
    ok = ok and fails == 0
    # C: the batch loop
    try:
        part_c(rng, trials)
        print(
            f"C batch loop: {trials} loops, a live-bytes workspace gives the same batches with the "
            "regroup on, off and failing"
        )
        witness = pool_witness(random.Random(seed + 3), 5000)
        print(f"C note, growing pool that keeps its chunks: {witness}")
    except Fail as e:
        print(f"C batch loop: FAIL {e}")
        ok = False
    # D: the estimate
    try:
        print(f"D estimate: {part_d()} shapes, the estimate is the allocation")
    except Fail as e:
        print(f"D estimate: FAIL {e}")
        ok = False
    # mutations
    for mut in (
        "inclusive",
        "rank_incl",
        "no_yloop",
        "stride",
        "shift",
        "nb_minus",
        "alias",
        "scan_threads",
    ):
        r = random.Random(seed + 7)
        rows = (
            (150000, 600000) if mut == "scan_threads" else (600, 5000)
        )  # > 256 buckets
        caught = sum(
            not safe(
                check_regroup,
                r,
                r.randrange(1, 40),
                r.randrange(1, 300),
                r.randrange(*rows),
                r.choice((1, 2)),
                r.choice((1, 2, 3)),
                mut,
            )
            for _ in range(trials // 6)
        )
        print(f"mutation {mut}: {caught} of {trials // 6} bands fail")
        ok = ok and caught > 0
    for mut in ("ilp_stride", "ilp_base"):
        r = random.Random(seed + 11)
        caught = sum(
            not safe(
                check_regroup,
                r,
                r.randrange(1, 40),
                r.randrange(200, 3000),
                r.randrange(600, 5000),
                r.choice((1, 2)),
                r.choice((1, 2, 3)),
                mut,
                4,
            )
            for _ in range(trials // 6)
        )
        print(f"mutation {mut}: {caught} of {trials // 6} bands fail")
        ok = ok and caught > 0
    for mut in ("q_swap", "lane_sum"):
        r = random.Random(seed + 9)
        caught = 0
        for _ in range(trials // 6):
            try:
                o, d, _ = part_b_case(r, mut, False)
                caught += d
            except (Fail, IndexError):
                caught += 1
        print(f"mutation {mut}: {caught} of {trials // 6} batches fail")
        ok = ok and caught > 0
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
