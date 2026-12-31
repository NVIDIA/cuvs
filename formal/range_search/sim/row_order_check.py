# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check of the bit-plane row order's fingerprint witnesses and reorder (row_order.cuh).

Transcribed from row_order.cuh / row_file.hpp: fingerprint_row_ids, find_order_witness,
make_row_fingerprint (with row_positions), check_row_samples, scatter_index_ordered_rows. The hash is
modeled as collision-free (the code uses 64-bit FNV-1a).

W1: an attach of a file in the wrong order is rejected unless the two orders' files are byte-
    identical, and a file in the declared order is accepted; with the full fingerprint and with
    the two witnesses alone (no evenly spaced samples). Exhaustive over n <= 6 rows, every id map
    (permutation) and every dataset over a 2-letter alphabet; randomized for n up to 64.
W2: row_positions inverts the id map and the index-ordered file holds dataset row ids[p] at p.
W3: scatter_index_ordered_rows writes exactly that file for every range and block size.
"""

import itertools
import random
import sys


def fingerprint_row_ids(n):
    """Return the 16 evenly spaced dataset rows (first and last included)."""
    k = min(16, n)
    ids = []
    for i in range(k):
        r = 0 if k == 1 else i * (n - 1) // (k - 1)
        if not ids or r != ids[-1]:
            ids.append(r)
    return ids


def find_order_witness(data, ids):
    """Return the first p with ids[p] != p whose rows p and ids[p] differ, or -1."""
    for p, r in enumerate(ids):
        if r != p and data[p] != data[r]:
            return p
    return -1


def row_positions(ids, wanted):
    """Return the position of each wanted dataset id (the inverse of the id map)."""
    pos = {r: p for p, r in enumerate(ids)}
    return [pos.get(r, -1) for r in wanted]


def make_fingerprint(data, ids, samples=True):
    """Return the build's samples (id, position, row) with or without the 16 spaced rows."""
    want = fingerprint_row_ids(len(ids)) if samples else []
    q = find_order_witness(data, ids)
    if q >= 0:
        want = want + [ids[q], q]
    pos = row_positions(ids, want)
    return [(r, p, data[r]) for r, p in zip(want, pos)]


def accepts(fp, order, file_rows):
    """check_row_samples: every sample's record holds its row."""
    for r, p, row in fp:
        rec = p if order == "index" else r
        if file_rows[rec] != row:
            return False
    return True


def scatter(data, ids, rng_range, block):
    """Transcribe scatter_index_ordered_rows (dataset-order source, chunked)."""
    n = len(ids)
    pos_of_id = [0] * n
    for p, r in enumerate(ids):
        pos_of_id[r] = p
    out = [None] * n
    buf = [None] * min(rng_range, n)
    for p0 in range(0, n, rng_range):
        p1 = min(n, p0 + rng_range)
        for r0 in range(0, n, block):
            for i in range(min(block, n - r0)):
                p = pos_of_id[r0 + i]
                if p0 <= p < p1:
                    buf[p - p0] = data[r0 + i]
        out[p0:p1] = buf[: p1 - p0]
    return out


def check(data, ids):
    """Return the failures for one dataset and id map."""
    fails = 0
    d_file = list(data)
    i_file = [data[r] for r in ids]
    same = d_file == i_file
    files = {"dataset": d_file, "index": i_file}
    for samples in (True, False):
        fp = make_fingerprint(data, ids, samples)
        for actual in ("dataset", "index"):
            for declared in ("dataset", "index"):
                ok = accepts(fp, declared, files[actual])
                want = declared == actual or same
                fails += ok != want
    # W2
    pos = row_positions(ids, list(range(len(ids))))
    fails += any(i_file[pos[r]] != data[r] for r in range(len(ids)))
    return fails


def main():
    """Run W1-W3."""
    fails = cases = 0
    for n in range(1, 7):
        for ids in itertools.permutations(range(n)):
            for data in itertools.product("ab", repeat=n):
                fails += check(data, ids)
                cases += 1
    print(
        f"W1/W2 exhaustive n <= 6: {cases} (dataset, id map) cases, failures: {fails}"
    )
    rng = random.Random(20261219)
    rf = 0
    for _ in range(20000):
        n = rng.randint(7, 64)
        ids = list(range(n))
        rng.shuffle(ids)
        if (
            rng.random() < 0.5
        ):  # mostly fixed points: the witness is the only difference
            ids = list(range(n))
            i, j = rng.sample(range(n), 2)
            ids[i], ids[j] = ids[j], ids[i]
        data = [rng.choice("ab") for _ in range(n)]
        rf += check(data, ids)
    print(f"W1/W2 random n in [7, 64]: 20000 cases, failures: {rf}")
    sf = sc = 0
    for n in range(1, 7):
        for ids in itertools.permutations(range(n)):
            data = [f"r{i}" for i in range(n)]
            want = [data[r] for r in ids]
            for rr in range(1, n + 1):
                for bl in range(1, n + 1):
                    sf += scatter(data, ids, rr, bl) != want
                    sc += 1
    print(
        f"W3 scatter exhaustive n <= 6, every range and block: {sc} cases, failures: {sf}"
    )
    sys.exit(1 if fails + rf + sf else 0)


if __name__ == "__main__":
    main()
