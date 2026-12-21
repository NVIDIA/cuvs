# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check of the bit-plane level-file gather and its query ranges (search.cuh, level_file.cuh).

Transcribed from search.cuh: the refine-level loop (search_into_sink, step 5), refine_from_file,
gather_file_levels (pair_rows, the sort, run heads, inclusive scan and scatter_slots; find_slots'
lower bound; read_level) and file_levels_bytes_per_pair; and from search_kernels.cuh: key_at over a
key_source (keys per query at q * per_query, offsets the exclusive scan of the kept counts) and the
refine kernel's record choice `levels.row(j, slots[j] ? slots[j][w] : pos)`.

A refine level keeps a subset of the previous level's pairs of each query (the bands; a query can
also lose all its pairs to stop_full_queries). A record is modeled as the token (level, position):
the file and the in-memory levels hold record (j, p) at position p.

G1: every pair of every refine level is refined exactly once, and every level j <= l it reads is
    the record of its own position (a slot lookup that misses, or a stale gather, reads another).
G2: a range of two or more queries takes at most a quarter of the free workspace at
    file_levels_bytes_per_pair (a single query may exceed it, as documented); the ranges cover the
    queries in order.
G3: the device bytes gather_file_levels allocates (modeled per buffer, the radix sort's temporary
    as 12 bytes a pair) peak at most m * file_levels_bytes_per_pair plus the records earlier levels
    already keep.

G4: level_file.cuh read_level_chunks, read_level_records and
    read_level_records_to_device, with the reader's make_plan (4 KiB records, coalesced extents)
    transcribed from file_io.cpp: every record lands at its place in order (host and device), a
    chunk's records fit the one compact buffer of min(kChunkBytes, U * stride) bytes, and every
    chunk makes progress. Over every record stride of a 4 KiB block layout, random sorted unique
    positions and chunks of 1..5 blocks (kChunkBytes scaled down; the code's is 16,384 blocks).

Randomized over shapes, pair subsets and budgets (every budget threshold of the level's prefix
sums, so each range split is reached), plus mutations that must be caught.
"""

import bisect
import collections
import random
import sys

COV = collections.Counter()


def per_pair_bytes(strides, first, lev):
    """file_levels_bytes_per_pair: 64, then a slot, a position and a record per file level."""
    b = 64
    for j in range(first, lev + 1):
        b += 4 + 8 + strides[j]
    return b


class Model:
    """The host control flow of the refine levels of one internal batch."""

    def __init__(self, strides, first, n_levels, per_query, mut=None):
        """Set the level schedule; `mut` names a mutation (None: the code as written)."""
        self.strides = strides
        self.first = first
        self.n_levels = n_levels
        self.per_query = per_query
        self.mut = mut
        self.gathered = [None] * n_levels  # (records, positions) per level
        self.errors = []
        self.decided = {}
        self.peak_excess = 0
        self.cov = COV

    def key_at(self, keys, offsets, base_q, nq, w):
        """Return (q, position) of flat pair w (search_kernels.cuh key_at)."""
        lo, hi = 0, nq
        while hi - lo > 1:
            mid = (lo + hi) >> 1
            if offsets[mid] <= w:
                lo = mid
            else:
                hi = mid
        idx = (base_q + lo) * self.per_query + (w - offsets[lo])
        if idx < 0 or idx >= len(keys) or keys[idx] is None:
            return lo, None
        return lo, keys[idx]

    def gather(self, lev, keys, offsets, base_q, nq, gathered):
        """Return the slots per level of the source's pairs (gather_file_levels)."""
        m = offsets[nq]
        rows = [self.key_at(keys, offsets, base_q, nq, w)[1] for w in range(m)]
        if any(r is None for r in rows):
            self.errors.append(("bad key", lev, base_q))
            return None, rows
        upos = sorted(set(rows))  # sort, run heads, inclusive scan, scatter
        slot_l = [bisect.bisect_left(upos, r) for r in rows]
        u = len(upos)
        # device bytes: rows 8m; sort phase: slot_l 4, upos 8, sorted 8, iota 4, order 4, rank 4,
        # tmp 12 (all per pair); then the slots, positions and records of the levels
        live = 8 * m + (4 + 8) * m
        peak = live + (8 + 4 + 4 + 4 + 12) * m
        slots = {}
        for j in range(self.first, lev):
            s = [0] * m
            live += 4 * m
            if gathered[j] is not None and self.mut != "slot_l_reuse":
                self.cov["find_slots reuse"] += 1
                pos = gathered[j][1]
                for w in range(m):
                    s[w] = bisect.bisect_left(
                        pos, rows[w]
                    )  # find_slots_kernel
            else:
                if gathered[j] is None:
                    self.cov["earlier level gathered again"] += 1
                    gathered[j] = ([(j, p) for p in upos], list(upos))
                    live += 8 * u + self.strides[j] * u
                s = list(slot_l)
            slots[j] = s
            peak = max(peak, live)
        gathered[lev] = ([(lev, p) for p in upos], list(upos))
        live += self.strides[lev] * u
        peak = max(peak, live)
        bound = m * per_pair_bytes(self.strides, self.first, lev)
        self.peak_excess = max(self.peak_excess, peak - bound)
        slots[lev] = slot_l
        return slots, rows

    def refine(self, lev, keys, offsets, base_q, nq, slots, gathered):
        """Launch_refine: each pair reads levels 1..l (the file levels through their slots)."""
        for w in range(offsets[nq]):
            q, pos = self.key_at(keys, offsets, base_q, nq, w)
            if pos is None:
                self.errors.append(("bad key", lev, base_q + q))
                continue
            gq = base_q + q
            k = (lev, gq, pos)
            self.decided[k] = self.decided.get(k, 0) + 1
            for j in range(1, lev + 1):
                if j >= self.first:
                    recs, _ = gathered[j]
                    s = slots[j][w]
                    rec = recs[s] if 0 <= s < len(recs) else None
                else:
                    rec = (j, pos)
                if rec != (j, pos):
                    self.errors.append(("wrong record", lev, gq, pos, j, rec))

    def refine_from_file(self, lev, keys, counts, free):
        """Run refine_from_file for level l; return the ranges (qa, qb) it used."""
        nq = len(counts)
        off = [0]
        for c in counts:
            off.append(off[-1] + min(c, self.per_query))
        per_pair = per_pair_bytes(self.strides, self.first, lev)
        budget = free // 4
        if off[nq] * per_pair <= budget or nq <= 1:
            self.cov["whole batch"] += 1
            slots, _ = self.gather(lev, keys, off, 0, nq, self.gathered)
            if slots is not None:
                self.refine(lev, keys, off, 0, nq, slots, self.gathered)
            return [(0, nq)]
        if self.mut != "no_reset":
            for j in range(self.first, lev + 1):
                self.gathered[j] = None
        self.cov["level on ranges"] += 1
        ranges = []
        qa = 0
        while qa < nq:
            qb = qa + 1
            hi = qb if self.mut == "range_one_more" else qb + 1
            while (
                qb < nq and (off[min(hi, nq)] - off[qa]) * per_pair <= budget
            ):
                qb += 1
                hi = qb if self.mut == "range_one_more" else qb + 1
            if self.mut == "no_shift":
                so = [off[qa + i] for i in range(qb - qa + 1)]
            else:
                so = [off[qa + i] - off[qa] for i in range(qb - qa + 1)]
            g = (
                self.gathered
                if self.mut == "global_gather"
                else [None] * self.n_levels
            )
            slots, _ = self.gather(lev, keys, so, qa, qb - qa, g)
            if slots is not None:
                self.refine(lev, keys, so, qa, qb - qa, slots, g)
            ranges.append((qa, qb))
            if qb - qa == 1 and (off[qb] - off[qa]) * per_pair > budget:
                self.cov["single query over budget"] += 1
            qa = qb + 1 if self.mut == "skip_query" else qb
        return ranges


def run_case(rng, mut=None):
    """One random batch; return a list of failures (empty: pass)."""
    n_levels = rng.randint(2, 5)
    first = rng.randint(1, n_levels - 1)
    strides = [0] + [
        rng.choice([16, 48, 112, 272, 528, 3616]) for _ in range(n_levels - 1)
    ]
    nq = rng.randint(1, 6)
    n_rows = rng.randint(1, 12)
    per_query = rng.randint(1, 8)
    # level 0's undecided pairs: distinct positions per query (a query sees a position once)
    pairs = []
    for _ in range(nq):
        k = rng.randint(0, min(n_rows, per_query + 2))
        pairs.append(rng.sample(range(n_rows), k))
    model = Model(strides, first, n_levels, per_query, mut)
    failures = []
    for lev in range(1, n_levels):
        # the band of level l - 1: kept keys per query (count may exceed per_query: the extra are
        # lost, as the sink's counts do)
        counts = [len(p) for p in pairs]
        keys = [None] * (nq * per_query)
        for q, p in enumerate(pairs):
            for i, pos in enumerate(p[:per_query]):
                keys[q * per_query + i] = pos
        kept = [p[:per_query] for p in pairs]
        if lev >= first:
            off_total = sum(min(c, per_query) for c in counts)
            pp = per_pair_bytes(strides, first, lev)
            # a budget at a random threshold of the prefix sums (or none / all)
            thresholds = [0, off_total * pp * 4 + 4]
            acc = 0
            for c in counts:
                acc += min(c, per_query)
                thresholds.append(acc * pp * 4)
            free = rng.choice(thresholds) + rng.choice([0, 3])
            ranges = model.refine_from_file(lev, keys, counts, free)
            # G2: the ranges cover the queries in order; a multi-query range fits the budget
            if len(ranges) > 1 or ranges[0] != (0, nq):
                flat = [q for a, b in ranges for q in range(a, b)]
                if flat != list(range(nq)):
                    failures.append(("ranges do not cover", ranges))
                off = [0]
                for c in counts:
                    off.append(off[-1] + min(c, per_query))
                for a, b in ranges:
                    if b - a >= 2 and (off[b] - off[a]) * pp > free // 4:
                        failures.append(("range over budget", a, b))
        else:
            for q, p in enumerate(kept):
                for pos in p:
                    k = (lev, q, pos)
                    model.decided[k] = model.decided.get(k, 0) + 1
        # G1: every kept pair refined exactly once
        for q, p in enumerate(kept):
            for pos in p:
                if model.decided.get((lev, q, pos), 0) != 1:
                    failures.append(
                        (
                            "decided",
                            lev,
                            q,
                            pos,
                            model.decided.get((lev, q, pos), 0),
                        )
                    )
        extra = [
            k for k in model.decided if k[0] == lev and k[2] not in kept[k[1]]
        ]
        if extra:
            failures.append(("refined a pair it does not hold", extra[:3]))
        # the next band: a subset of each query's kept pairs (stop_full_queries may empty a query)
        pairs = [
            [pos for pos in p if rng.random() < 0.7]
            if rng.random() < 0.9
            else []
            for p in kept
        ]
    failures.extend(model.errors)
    if model.peak_excess > 0:
        failures.append(("G3 peak over the per-pair bound", model.peak_excess))
    return failures


BLOCK = 4096


def row_offset(pos, stride, per_block):
    """common.cuh row_offset: records packed in 4 KiB blocks, none straddling a block."""
    return pos // per_block * BLOCK + pos % per_block * stride


def make_plan(blocks):
    """file_record_reader::make_plan for 4 KiB records at offset 0: coalesced extents."""
    offsets = []
    extents = []  # [file_offset, bytes, staging_offset]
    staging = 0
    for b in blocks:
        lo = b * BLOCK
        if extents and lo <= extents[-1][0] + extents[-1][1]:
            e = extents[-1]
            e[1] = max(e[1], lo + BLOCK - e[0])
        else:
            if extents:
                staging += extents[-1][1]
            extents.append([lo, BLOCK, staging])
        e = extents[-1]
        offsets.append(e[2] + (lo - e[0]))
    return offsets, extents


def read_level_chunks(
    file, first_block, stride, upos, max_blocks, emit, mut=None
):
    """level_file.cuh read_level_chunks (staging read through make_plan's extents)."""
    per_block = BLOCK // stride
    i = 0
    u = len(upos)
    while i < u:
        blocks = []
        j = i
        while j < u:
            b = first_block + row_offset(upos[j], stride, per_block) // BLOCK
            if not blocks or b != blocks[-1]:
                if len(blocks) == max_blocks and mut != "no_chunk_limit":
                    break
                blocks.append(b)
            j += 1
        offsets, extents = make_plan(blocks)
        staging = bytearray(sum(e[1] for e in extents))
        for foff, nb, so in extents:
            staging[so : so + nb] = file[foff : foff + nb]
        where = []
        bi = 0
        for t in range(i, j):
            off = row_offset(upos[t], stride, per_block)
            b = first_block + off // BLOCK
            while blocks[bi] != b:
                bi += 1
            where.append(offsets[bi] + off % BLOCK)
        emit(
            i,
            j,
            lambda t, i=i, where=where, staging=staging: bytes(
                staging[where[t - i] : where[t - i] + stride]
            ),
        )
        if j == i:
            return False  # no progress
        i = j
    return True


def g4_case(rng, mut=None):
    """One level read: return the failures of G4."""
    stride = rng.choice([16, 48, 112, 272, 304, 320, 528, 1040, 2064, 3616])
    per_block = BLOCK // stride
    n_rows = rng.randint(1, 60)
    first_block = rng.randint(
        1, 3
    )  # the level's offset in blocks (after the header)
    n_blocks = first_block + (n_rows + per_block - 1) // per_block
    file = bytearray(n_blocks * BLOCK)
    for p in range(n_rows):
        o = first_block * BLOCK + row_offset(p, stride, per_block)
        file[o : o + stride] = (p.to_bytes(4, "little") * (stride // 4 + 1))[
            :stride
        ]
    upos = sorted(rng.sample(range(n_rows), rng.randint(1, n_rows)))
    max_blocks = rng.randint(1, 5)
    chunk_bytes = max_blocks * BLOCK
    u = len(upos)
    failures = []
    # host: read_level_records
    host = bytearray(u * stride)

    def emit_host(t0, t1, record):
        for t in range(t0, t1):
            host[t * stride : (t + 1) * stride] = record(t)

    if not read_level_chunks(
        file, first_block, stride, upos, max_blocks, emit_host, mut
    ):
        failures.append(("no progress",))
    # device: read_level_records_to_device (one compact buffer, copied to its place)
    compact_bytes = min(chunk_bytes, u * stride)
    dev = bytearray(u * stride)

    def emit_dev(t0, t1, record):
        if (t1 - t0) * stride > compact_bytes:
            failures.append(
                ("compact overflow", t1 - t0, stride, compact_bytes)
            )
        compact = bytearray(max(compact_bytes, (t1 - t0) * stride))
        for t in range(t0, t1):
            compact[(t - t0) * stride : (t - t0 + 1) * stride] = record(t)
        dst = t0 if mut != "copy_to_chunk_start" else 0
        n = (t1 - t0) * stride
        dev[dst * stride : dst * stride + n] = compact[:n]

    read_level_chunks(
        file, first_block, stride, upos, max_blocks, emit_dev, mut
    )
    for t, p in enumerate(upos):
        o = first_block * BLOCK + row_offset(p, stride, per_block)
        want = bytes(file[o : o + stride])
        if bytes(host[t * stride : (t + 1) * stride]) != want:
            failures.append(("host record", t, p))
        if bytes(dev[t * stride : (t + 1) * stride]) != want:
            failures.append(("device record", t, p))
    return failures


def main():
    """Run the randomized cases and the mutations; exit 1 on an unexpected result."""
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 200000
    rng = random.Random(20261219)
    bad = 0
    for t in range(trials):
        f = run_case(rng)
        if f:
            bad += 1
            if bad <= 5:
                print("FAIL trial", t, f[:3])
    print(f"code as written: {trials} batches, {bad} failures")
    print("coverage:", dict(sorted(COV.items())))
    mutations = [
        "global_gather",
        "slot_l_reuse",
        "range_one_more",
        "no_shift",
        "skip_query",
        "no_reset",
    ]
    caught = {}
    for mut in mutations:
        rng = random.Random(7)
        n = 0
        first_fail = None
        for _ in range(20000):
            f = run_case(rng, mut)
            if f:
                n += 1
                if first_fail is None:
                    first_fail = f[0]
        caught[mut] = n
        print(f"mutation {mut}: {n}/20000 batches fail; first: {first_fail}")
    expect_caught = [m for m in mutations if m != "no_reset"]
    ok = (
        bad == 0
        and all(caught[m] > 0 for m in expect_caught)
        and caught["no_reset"] == 0
    )
    print(
        "no_reset is expected to pass: the reset frees memory only (earlier levels' records "
        "are a superset of later pairs)"
    )
    g4_bad = sum(1 for _ in range(trials // 10) if g4_case(rng))
    print(f"G4 chunked level reads: {trials // 10} reads, {g4_bad} failures")
    g4_caught = {}
    for mut in ["no_chunk_limit", "copy_to_chunk_start"]:
        r = random.Random(11)
        g4_caught[mut] = sum(1 for _ in range(5000) if g4_case(r, mut))
        print(f"G4 mutation {mut}: {g4_caught[mut]}/5000 reads fail")
    ok = ok and g4_bad == 0 and all(v > 0 for v in g4_caught.values())
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
