# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check of the finalization's radix path (pair_sink.cu: finalize_radix_rows, _counts, _pass, _starts, _out).

A transcription of the path's order logic, against the order of the per-row buckets (item_less: by
dataset index, then by the float_order of the distance bits; pairs equal in both are identical).

Transcribed, per call:
- the host gate (finalize_range_output): without `best`, more than one query (with a
  nonzero radix_min_pairs, as the call sites pass it, at least kRadixMinQueries = 64) and key_bits =
  id_bits + q_bits <= 32, else the per-row buckets (the reference itself); the key (query << id_bits |
  index) u32 (the only instantiation); positions = ceil(key_bits / 8). The random sinks take the forced
  gate (radix_min_pairs 0, as the unit tests do): the default only admits fewer calls, on the same path;
- radix_chunk_of(n, grid, c): whole tiles of kRadixTile pairs, `per` tiles per chunk;
- finalize_radix_rows: digit 0's counts per chunk, every digit's max and 255 - min (byte-wise), an
  index outside [0, 2^id_bits) (fallback), and the pass mask (pass 0 always; pass p if its digit
  takes more than one value);
- finalize_radix_counts / finalize_radix_pass: per chunk, tiles in order; in a tile, the item of
  thread (warp, j, lane) is memory item warp * 8 * 32 + j * 32 + lane, its rank among its digit's
  items is s_wcnt[warp][d] (earlier rounds of its warp) + lanes below it with the digit, the warps
  before it (exclusive over warps), the smaller digits of the tile (exclusive over digits); the
  position is s_run[d] (smaller digits overall + its digit in earlier chunks + earlier tiles) + rank;
  the ping-pong of buffers (the e-th pass that runs reads e odd ? second buffer : sink);
- finalize_radix_starts: the first sorted position of every query;
- finalize_radix_out: a written row's sorted pairs at row_offsets[q] + (p - kstart[q]), the index
  from the key, the distance from the sink slot; runs of equal keys sorted by float_order (in place
  up to kRadixShortRun, else as a finalize_sort bucket, item_less, which within a run is the same).

Not transcribed: the row rules (row_sizes_of / row_rule_of, shared with finalize_rows: which rows
are written and their lengths are an input here, every written row holding all its kept pairs).

Mutations (must fail): an unstable tile rank, a skipped pass that varies, the run tie-break dropped,
the gate without its key-width condition (the u32 kernel on a wider key).
"""

import random
import struct
import sys

K_TILE = 256 * 8  # kRadixTile
K_SHORT = 64  # kRadixShortRun


def float_order(bits):
    """float_order of a float's bits (pair_sink.cu)."""
    return (~bits) & 0xFFFFFFFF if bits & 0x80000000 else bits | 0x80000000


def chunk_of(n, grid, c):
    """radix_chunk_of."""
    tiles = (n + K_TILE - 1) // K_TILE
    per = (tiles + grid - 1) // grid
    b, e = c * per * K_TILE, c * per * K_TILE + per * K_TILE
    return min(b, n), min(e, n)


def radix_path(
    queries, ids, dists, n_queries, id_bits, grid, written, mut=None
):
    """The path's output: {query: [(index, distance bits), ...]} of the written rows, or None (fallback)."""
    n = len(queries)
    q_bits = 0
    while q_bits < 63 and (1 << q_bits) < n_queries:
        q_bits += 1
    key_bits = id_bits + q_bits
    positions = max(1, (key_bits + 7) // 8)
    mask_k = (1 << 32) - 1  # uint32_t keys only
    limit = 1 << id_bits
    # R
    if any(i < 0 or i >= limit for i in ids):
        return None
    keys = [((q << id_bits) | i) & mask_k for q, i in zip(queries, ids)]
    mx = [0] * 8
    nm = [0] * 8
    for k in keys:
        for p in range(8):
            d = (k >> (8 * p)) & 0xFF
            mx[p] = max(mx[p], d)
            nm[p] = max(nm[p], 255 - d)
    mask = 1
    for p in range(1, positions):
        if n > 0 and mx[p] + nm[p] != 255:
            mask |= 1 << p
    if mut == "skip_varying" and positions > 1:
        mask &= ~(1 << (positions - 1))  # wrongly skip the top digit
    # passes
    src_k, src_v = None, None
    e = 0
    for pos in range(positions):
        if not (mask >> pos) & 1:
            continue
        if e == 0:
            in_k, in_v = keys, list(range(n))
        else:
            in_k, in_v = src_k, src_v
        digit = [(k >> (8 * pos)) & 0xFF for k in in_k]
        hist = [[0] * 256 for _ in range(grid)]
        for c in range(grid):
            b, en = chunk_of(n, grid, c)
            for i in range(b, en):
                hist[c][digit[i]] += 1
        alls = [sum(hist[c][d] for c in range(grid)) for d in range(256)]
        base = [0] * 256
        acc = 0
        for d in range(256):
            base[d] = acc
            acc += alls[d]
        out_k, out_v = [0] * n, [0] * n
        for c in range(grid):
            b, en = chunk_of(n, grid, c)
            s_run = [
                base[d] + sum(hist[cc][d] for cc in range(c))
                for d in range(256)
            ]
            t0 = b
            while t0 < en:
                n_t = min(K_TILE, en - t0)
                wcnt = [[0] * 256 for _ in range(8)]
                lr = {}
                for warp in range(8):
                    for j in range(8):
                        seen = {}
                        lanes = []
                        for lane in range(32):
                            idx = warp * 256 + j * 32 + lane
                            if idx < n_t:
                                lanes.append((lane, idx, digit[t0 + idx]))
                        for lane, idx, d in lanes:
                            below = seen.get(d, 0)
                            if mut == "unstable":
                                below = sum(
                                    1
                                    for l2, _, d2 in lanes
                                    if d2 == d and l2 > lane
                                )
                            lr[idx] = wcnt[warp][d] + below
                            seen[d] = seen.get(d, 0) + 1
                        for d, cnt in seen.items():
                            wcnt[warp][d] += cnt
                tcnt = [0] * 256
                for d in range(256):
                    a2 = 0
                    for w in range(8):
                        cw = wcnt[w][d]
                        wcnt[w][d] = a2
                        a2 += cw
                    tcnt[d] = a2
                texcl = [0] * 256
                a3 = 0
                for d in range(256):
                    texcl[d] = a3
                    a3 += tcnt[d]
                tile = [None] * n_t
                for idx in range(n_t):
                    warp = idx // 256
                    d = digit[t0 + idx]
                    r = texcl[d] + wcnt[warp][d] + lr[idx]
                    tile[r] = (in_k[t0 + idx], in_v[t0 + idx])
                for r in range(n_t):
                    k, v = tile[r]
                    dk = (k >> (8 * pos)) & 0xFF
                    at = s_run[dk] + (r - texcl[dk])
                    out_k[at], out_v[at] = k, v
                for d in range(256):
                    s_run[d] += tcnt[d]
                t0 += K_TILE
        src_k, src_v = out_k, out_v
        e += 1
    # starts and out
    id_mask = (1 << id_bits) - 1
    kstart = {}
    for p in range(n):
        q = src_k[p] >> id_bits
        if p == 0 or (src_k[p - 1] >> id_bits) != q:
            kstart[q] = p
    rows = {q: [None] * len_q for q, len_q in written.items()}
    p = 0
    while p < n:
        k = src_k[p]
        q = k >> id_bits
        run = 1
        while p + run < n and src_k[p + run] == k:
            run += 1
        if q in rows:
            slot = p - kstart[q]
            items = [(k & id_mask, dists[src_v[p + j]]) for j in range(run)]
            if mut != "no_tiebreak":
                items.sort(
                    key=lambda t: float_order(t[1])
                )  # stable insertion / finalize_sort
            for j, it in enumerate(items):
                rows[q][slot + j] = it
        p += run
    return rows


def reference(queries, ids, dists, written):
    """The per-row buckets' rows: by index, then float_order of the distance bits."""
    rows = {}
    for q in written:
        prs = [(i, d) for qq, i, d in zip(queries, ids, dists) if qq == q]
        rows[q] = sorted(prs, key=lambda t: (t[0], float_order(t[1])))
    return rows


def rand_bits(rng):
    """Distance bits: ordinary floats, signed zeros, infinities, NaNs with payloads."""
    r = rng.random()
    if r < 0.05:
        return rng.choice([0x00000000, 0x80000000, 0x7F800000, 0xFF800000])
    if r < 0.10:
        return rng.choice([0x7FC00000, 0xFFC00000]) | rng.getrandbits(22)
    return struct.unpack("<I", struct.pack("<f", rng.uniform(-4, 4)))[0]


def case(rng, mut=None):
    """One random sink: returns (ok_or_none, details)."""
    n_queries = rng.choice([1, 2, 3, 7, 40, 300])
    id_bits = rng.choice([1, 4, 8, 12, 16, 20, 23, 24, 29, 31, 32])
    n = rng.choice([0, 1, 5, 100, 2047, 2048, 2049, 5000, 9000])
    grid = rng.choice([1, 2, 3, 7])
    queries, ids, dists = [], [], []
    style = rng.randrange(4)
    for _ in range(n):
        q = rng.randrange(n_queries)
        if style == 0:
            i = rng.randrange(1 << id_bits)
        elif style == 1:  # copies of few indices (runs)
            i = rng.randrange(min(3, 1 << id_bits))
        elif style == 2:  # indices of one byte (skipped passes)
            i = rng.randrange(min(256, 1 << id_bits))
        else:
            i = (1 << id_bits) - 1 - rng.randrange(min(5, 1 << id_bits))
        queries.append(q)
        ids.append(i)
        dists.append(rand_bits(rng))
    if mut == "gate_wide":
        n_queries = max(n_queries, 300)
        id_bits = 32
        ids = [rng.randrange(1 << 32) for _ in range(n)]
        queries = [rng.randrange(n_queries) for _ in range(n)]
    counts = {}
    for q in queries:
        counts[q] = counts.get(q, 0) + 1
    written = {q: c for q, c in counts.items() if rng.random() < 0.8}
    if not gate(n_queries, id_bits, mut):
        return None  # the per-row buckets: the reference
    got = radix_path(
        queries, ids, dists, n_queries, id_bits, grid, written, mut
    )
    if got is None:
        return True
    return got == reference(queries, ids, dists, written)


RADIX_MIN_QUERIES = 64  # kRadixMinQueries (pair_sink.cuh)
RADIX_MIN_PAIRS = 1 << 17  # kRadixMinPairs, the call sites' radix_min_pairs


def gate(n_queries, id_bits, mut=None, radix_min_pairs=0):
    """finalize_range_output's host gate (without `best`; the sink size conditions do not order).

    radix_min_pairs 0 is the forced gate (the unit tests); nonzero also needs RADIX_MIN_QUERIES.
    """
    q_bits = 0
    while q_bits < 63 and (1 << q_bits) < n_queries:
        q_bits += 1
    batch = radix_min_pairs == 0 or n_queries >= RADIX_MIN_QUERIES
    return (
        n_queries > 1
        and batch
        and (id_bits + q_bits <= 32 or mut == "gate_wide")
    )


def safe_case(rng, mut=None):
    """case(), with an exception (an out-of-row slot) counted as a failure; None: the buckets."""
    try:
        return case(rng, mut)
    except IndexError:
        return False


def main():
    """Run the check and the mutations."""
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 20261219
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
    rng = random.Random(seed)
    res = [safe_case(rng) for _ in range(trials)]
    fails = sum(1 for r in res if r is False)
    radix = sum(1 for r in res if r is not None)
    print(
        f"code: {trials} random sinks, {radix} through the radix path, {fails} failures"
    )
    ok = fails == 0
    # the gate's boundary: every call it admits has its largest key, (n - 1) << id_bits | (2^id_bits
    # - 1), below 2^32 (the u32 kernel loses no admitted call); the id_bits check is [1, 32]
    shapes = bad = 0
    for rmp in (0, RADIX_MIN_PAIRS):
        for e in range(0, 33):
            for n_q in {(1 << e) - 1, 1 << e, (1 << e) + 1}:
                for id_bits in range(1, 33):
                    if n_q >= 1 and gate(n_q, id_bits, radix_min_pairs=rmp):
                        shapes += 1
                        bad += (
                            ((n_q - 1) << id_bits) | ((1 << id_bits) - 1)
                        ) >= 1 << 32
    print(
        f"gate: {shapes} admitted (queries, id_bits, radix_min_pairs) shapes at the powers of two, "
        f"{bad} with a key over 32 bits"
    )
    ok = ok and bad == 0
    # the batch boundary at the default radix_min_pairs (GateBoundaries' cases), and the forced gate
    # on both sides of it; the default admits a subset of the forced gate's calls
    edge = (
        not gate(RADIX_MIN_QUERIES - 1, 20, radix_min_pairs=RADIX_MIN_PAIRS)
        and gate(RADIX_MIN_QUERIES, 20, radix_min_pairs=RADIX_MIN_PAIRS)
        and gate(RADIX_MIN_QUERIES - 1, 20)
        and gate(RADIX_MIN_QUERIES, 20)
        and not gate(1, 20)
    )
    subset = all(
        gate(n_q, b)
        for n_q in range(1, 600)
        for b in range(1, 33)
        if gate(n_q, b, radix_min_pairs=RADIX_MIN_PAIRS)
    )
    print(
        f"gate: batch boundary at {RADIX_MIN_QUERIES} queries {'holds' if edge else 'FAILS'}; "
        f"default within the forced gate: {subset}"
    )
    ok = ok and edge and subset
    for mut in ("unstable", "skip_varying", "no_tiebreak", "gate_wide"):
        rng = random.Random(seed + 1)
        caught = sum(
            1 for _ in range(trials // 4) if safe_case(rng, mut) is False
        )
        print(f"mutation {mut}: {caught} of {trials // 4} sinks fail")
        ok = ok and caught > 0
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
