#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""
Range-search ground truth files and range metrics for cuvs-bench.

File format
-----------
cuvs-bench uses the big-ann-benchmarks range result layout (the format of
the SSNPP range-track ground truth), all little-endian::

    int32 n_queries, int32 total,
    int32 counts[n_queries], int32 ids[total], float32 distances[total]

``counts`` holds the number of pairs of every query, so the CSR row offsets
are ``[0, cumsum(counts)]``. For answers or datasets past ``INT32_MAX``
there is a 64-bit extension with the same structure::

    int64 n_queries, int64 total,
    int64 counts[n_queries], int64 ids[total], float32 distances[total]

As for the ``.fbin`` headers (see :mod:`cuvs_bench._bin_format`), the
layout is detected from the file size: a file is read with the layout whose
size equation balances.

``distances`` holds the distance of the dataset's metric, as the search
returns it: the inner product for ``inner_product`` (larger is better) and
the squared distance for ``euclidean`` (smaller is better). The ground truth
of a radius holds every pair whose distance is within the radius widened by
the dataset's tie tolerance, or by the largest of its ``eta`` values when
that is larger, so that the tie-tolerant metrics, and the eta-tolerant
metrics for the listed ``eta`` values, are exact. A
per-query radius set is stored next to it as a ``[n_queries, 1]`` float32
``.fbin``.

Metrics
-------
For a query with radius ``r`` and tie tolerance ``tol``, a pair is

- *true* if it is within ``r``;
- *must-find* if it is within ``r`` tightened by ``tol``;
- *acceptable* if it is within ``r`` widened by ``tol``.

The tie-tolerant recall of a query is the share of its must-find pairs that
were returned (1 if it has none), and the tie-tolerant precision is the
share of returned pairs that are acceptable. Radii are compared as float32
values, promoted to float64, so a pair between ``float32(r)`` and a nominal
float64 ``r`` follows the float radius.
"""

import os
import struct
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

INT32_MAX = (1 << 31) - 1


@dataclass
class RangeGroundTruth:
    """A range ground truth as a CSR matrix with one row per query."""

    offsets: np.ndarray  # int64 [n_queries + 1]
    ids: np.ndarray  # int64 [total], sorted within each row
    distances: np.ndarray  # float32 [total]

    @property
    def n_queries(self) -> int:
        return int(self.offsets.shape[0] - 1)

    def row(self, q: int) -> Tuple[np.ndarray, np.ndarray]:
        b, e = int(self.offsets[q]), int(self.offsets[q + 1])
        return self.ids[b:e], self.distances[b:e]

    def subset(self, queries: np.ndarray) -> "RangeGroundTruth":
        """Ground truth of a subset of the queries, in the given order."""
        queries = np.asarray(queries, dtype=np.int64)
        counts = self.offsets[queries + 1] - self.offsets[queries]
        offsets = np.zeros(len(queries) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        if len(queries) == 0 or offsets[-1] == 0:
            return RangeGroundTruth(
                offsets, np.zeros(0, np.int64), np.zeros(0, np.float32)
            )
        starts = np.repeat(self.offsets[queries] - offsets[:-1], counts)
        idx = starts + np.arange(offsets[-1], dtype=np.int64)
        return RangeGroundTruth(offsets, self.ids[idx], self.distances[idx])


def _sort_rows(offsets, ids, distances):
    """Sort every CSR row by id (stable), keeping the distances aligned."""
    n = offsets.shape[0] - 1
    if ids.size == 0:
        return ids, distances
    row = np.repeat(np.arange(n, dtype=np.int64), np.diff(offsets))
    order = np.lexsort((ids, row))
    return ids[order], distances[order]


def write_range_groundtruth(
    path: str,
    offsets: np.ndarray,
    ids: np.ndarray,
    distances: np.ndarray,
    *,
    force_int64: bool = False,
) -> None:
    """Write a range ground truth in the big-ann-benchmarks range layout.

    The 64-bit layout is used when ``force_int64`` is set or when the
    number of queries, the total, or an id does not fit in an int32.

    Parameters
    ----------
    path : str
        Output file.
    offsets : numpy.ndarray
        CSR row offsets, ``[n_queries + 1]``, starting at 0.
    ids : numpy.ndarray
        Dataset ids, ``[total]``.
    distances : numpy.ndarray
        Distances, ``[total]``.
    force_int64 : bool
        Write the 64-bit layout even if the 32-bit one fits.
    """
    offsets = np.asarray(offsets, dtype=np.int64)
    ids = np.asarray(ids, dtype=np.int64)
    distances = np.asarray(distances, dtype=np.float32)
    nq = offsets.shape[0] - 1
    total = int(offsets[-1])
    if offsets[0] != 0 or ids.shape[0] != total or distances.shape[0] != total:
        raise ValueError("offsets, ids and distances are inconsistent")
    ids, distances = _sort_rows(offsets, ids, distances)
    counts = np.diff(offsets)
    wide = (
        force_int64
        or nq > INT32_MAX
        or total > INT32_MAX
        or (total > 0 and int(ids.max()) > INT32_MAX)
    )
    t = np.int64 if wide else np.int32
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    with open(path, "wb") as f:
        np.array([nq, total], dtype=t).tofile(f)
        counts.astype(t).tofile(f)
        ids.astype(t).tofile(f)
        distances.tofile(f)


def read_range_groundtruth(path: str) -> RangeGroundTruth:
    """Read a range ground truth (32-bit or 64-bit layout, from the size).

    Parameters
    ----------
    path : str
        Input file.

    Returns
    -------
    RangeGroundTruth
        The ground truth, with the ids of every row sorted.
    """
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(16)
    if len(head) < 8:
        raise ValueError(f"{path}: too small for a range ground truth")
    layout = None
    nq32, tot32 = struct.unpack("<ii", head[:8])
    if nq32 >= 0 and tot32 >= 0 and size == 8 + 4 * nq32 + 8 * tot32:
        layout = (np.int32, 8, nq32, tot32)
    elif len(head) == 16:
        nq64, tot64 = struct.unpack("<qq", head)
        if nq64 >= 0 and tot64 >= 0 and size == 16 + 8 * nq64 + 12 * tot64:
            layout = (np.int64, 16, nq64, tot64)
    if layout is None:
        raise ValueError(
            f"{path}: the file size {size:,} matches neither the 32-bit nor "
            "the 64-bit range ground-truth layout"
        )
    t, header, nq, total = layout
    isz = np.dtype(t).itemsize
    counts = np.fromfile(path, dtype=t, count=nq, offset=header)
    ids = np.fromfile(path, dtype=t, count=total, offset=header + isz * nq)
    distances = np.fromfile(
        path,
        dtype=np.float32,
        count=total,
        offset=header + isz * (nq + total),
    )
    offsets = np.zeros(nq + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    if offsets[-1] != total:
        raise ValueError(f"{path}: the counts do not add up to the total")
    ids, distances = _sort_rows(offsets, ids.astype(np.int64), distances)
    return RangeGroundTruth(offsets, ids, distances)


def write_radii(path: str, radii: np.ndarray) -> None:
    """Write per-query radii as a ``[n_queries, 1]`` float32 ``.fbin``."""
    radii = np.asarray(radii, dtype=np.float32).reshape(-1, 1)
    with open(path, "wb") as f:
        np.array(radii.shape, dtype=np.uint32).tofile(f)
        radii.tofile(f)


def read_radii(path: str) -> np.ndarray:
    """Read per-query radii written by :func:`write_radii`."""
    n, d = np.fromfile(path, dtype=np.uint32, count=2)
    if d != 1:
        raise ValueError(f"{path}: radii must be a [n_queries, 1] .fbin")
    return np.fromfile(path, dtype=np.float32, count=int(n), offset=8)


def _within(distances, radii, larger_is_better, slack):
    d = distances.astype(np.float64)
    r = radii.astype(np.float32).astype(np.float64)
    if larger_is_better:
        return d >= r - slack
    return d <= r + slack


def range_metrics(
    gt: RangeGroundTruth,
    radii: np.ndarray,
    result_offsets: np.ndarray,
    result_ids: np.ndarray,
    *,
    larger_is_better: bool,
    tie_tolerance: float = 0.0,
    queries: Optional[np.ndarray] = None,
) -> dict:
    """Range metrics of a search result against its ground truth.

    Parameters
    ----------
    gt : RangeGroundTruth
        Ground truth of all queries.
    radii : numpy.ndarray
        Radius of every query of ``gt`` (or a scalar).
    result_offsets : numpy.ndarray
        CSR row offsets of the result, one row per evaluated query.
    result_ids : numpy.ndarray
        Returned ids.
    larger_is_better : bool
        True for inner product, False for (squared) euclidean distances.
    tie_tolerance : float
        Pairs within this tolerance of the radius count either way.
    queries : numpy.ndarray, optional
        Ground-truth query of every result row (default: ``0..n-1``).

    Returns
    -------
    dict
        ``pair_recall``, ``recall_mean``, ``recall_p01``,
        ``share_q_recall_ge_0.99``, ``precision`` (tie-tolerant),
        ``pair_recall_strict``, ``precision_strict``, ``answer_mean``,
        ``answer_max``, ``returned_mean`` and ``n_queries``.
    """
    result_offsets = np.asarray(result_offsets, dtype=np.int64)
    result_ids = np.asarray(result_ids, dtype=np.int64)
    n = result_offsets.shape[0] - 1
    qs = np.arange(n) if queries is None else np.asarray(queries)
    radii = np.broadcast_to(
        np.asarray(radii, dtype=np.float32), (gt.n_queries,)
    )
    tol = float(tie_tolerance)
    recall = np.ones(n)
    tot = dict(ret=0, true=0, hard=0, tp=0, tp_hard=0, relaxed=0)
    answer_max = 0
    for i in range(n):
        q = int(qs[i])
        gids, gd = gt.row(q)
        rq = np.full(gd.shape, radii[q], dtype=np.float32)
        true = _within(gd, rq, larger_is_better, 0.0)
        hard = _within(gd, rq, larger_is_better, -tol)
        relaxed = _within(gd, rq, larger_is_better, tol)
        rid = result_ids[result_offsets[i] : result_offsets[i + 1]]
        pos = np.searchsorted(gids, rid)
        found = (pos < gids.size) & (
            gids[np.minimum(pos, max(gids.size - 1, 0))] == rid
            if gids.size
            else np.zeros(rid.shape, bool)
        )
        p = pos[found]
        n_hard = int(hard.sum())
        tp_hard = int(hard[p].sum())
        tot["ret"] += rid.size
        tot["true"] += int(true.sum())
        tot["hard"] += n_hard
        tot["tp"] += int(true[p].sum())
        tot["tp_hard"] += tp_hard
        tot["relaxed"] += int(relaxed[p].sum())
        answer_max = max(answer_max, int(true.sum()))
        if n_hard > 0:
            recall[i] = tp_hard / n_hard
    nq = max(n, 1)
    return {
        "n_queries": n,
        "pair_recall": tot["tp_hard"] / tot["hard"] if tot["hard"] else 1.0,
        "recall_mean": float(recall.mean()) if n else 1.0,
        "recall_p01": float(np.sort(recall)[int(np.floor(0.01 * (n - 1)))])
        if n
        else 1.0,
        "share_q_recall_ge_0.99": float((recall >= 0.99 - 1e-12).mean())
        if n
        else 1.0,
        "precision": tot["relaxed"] / tot["ret"] if tot["ret"] else 1.0,
        "pair_recall_strict": tot["tp"] / tot["true"] if tot["true"] else 1.0,
        "precision_strict": tot["tp"] / tot["ret"] if tot["ret"] else 1.0,
        "answer_mean": tot["true"] / nq,
        "answer_max": answer_max,
        "returned_mean": tot["ret"] / nq,
    }
