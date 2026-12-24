#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""
Exact range-search ground truth for cuvs-bench.

The ground truth of a radius holds, for every query, every dataset row whose
distance is within the radius widened by the largest of the tie tolerance
and the optional ``eta`` values (see :mod:`cuvs_bench._range_format`). It is
computed by a blockwise scan of the whole dataset with float32 matrix
products. A candidate is kept if its float32 distance can be within the
loosest bound of its query, given a bound on the float32 rounding error, and
every candidate whose float32 distance lies within that error of one of the
decision bounds (each radius, and the radius widened and tightened by the
tie tolerance and by every ``eta``) is re-scored in float64. The in-range
decisions and the tie-tolerant and eta-tolerant classes are therefore exact
for the float32 radii, up to the float32 storage of the distances: a pair
within half a float32 spacing of a bound can be stored on its other side.

Radii can be given explicitly, derived from the k-th nearest neighbor of the
tuning queries (the median over the tuning queries of the k-th distance,
rounded to four decimals), or set per query to the k-th neighbor's distance
(an exact k-NN expressed as a range query).
"""

import json
import os
import shutil
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .._range_format import (
    RangeGroundTruth,
    read_range_groundtruth,
    write_radii,
    write_range_groundtruth,
)
from .utils import write_bin

try:
    import cupy as cp
except ImportError:  # pragma: no cover - CPU fallback
    cp = None

#: float32 distances are re-scored in float64 in blocks of this many pairs.
_RESCORE_BLOCK = 1 << 18


def _xp():
    return cp if cp is not None else np


def _asnumpy(a):
    if cp is not None and isinstance(a, cp.ndarray):
        return cp.asnumpy(a)
    return np.asarray(a)


def split_queries(
    n_queries: int, tune_fraction: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Split the queries into sorted test and tune index sets.

    The split is a seeded permutation: its first ``n_queries - n_tune``
    entries are the test queries and the rest the tuning queries, with
    ``n_tune = round(n_queries * tune_fraction)``.
    """
    p = np.random.default_rng(seed).permutation(n_queries)
    n_tune = int(round(n_queries * tune_fraction))
    n_test = n_queries - n_tune
    return np.sort(p[:n_test]), np.sort(p[n_test:])


def _pairwise(xp, q, x, larger_is_better, qn, xn):
    """float32 distances between a query block and a row block."""
    s = q @ x.T
    if larger_is_better:
        return s
    return xp.maximum(qn[:, None] + xn[None, :] - 2.0 * s, 0.0)


def _rescore(xp, q, x, r, c, larger_is_better):
    """float64 distances of the (query r, row c) pairs, in blocks."""
    out = xp.empty(r.shape[0], dtype=xp.float64)
    for b in range(0, r.shape[0], _RESCORE_BLOCK):
        e = min(r.shape[0], b + _RESCORE_BLOCK)
        q64 = q[r[b:e]].astype(xp.float64)
        x64 = x[c[b:e]].astype(xp.float64)
        if larger_is_better:
            out[b:e] = (q64 * x64).sum(axis=1)
        else:
            diff = q64 - x64
            out[b:e] = (diff * diff).sum(axis=1)
    return out


def _rounding_bound(dim, qn, xn, larger_is_better):
    """Bound on |float32 distance - exact distance| for query / row norms.

    ``qn`` and ``xn`` are squared norms (float64 arrays that broadcast).
    """
    gamma = 2.0 * dim * 2.0**-24
    qx = (qn * xn) ** 0.5
    if larger_is_better:
        return gamma * qx
    return 2.0 * gamma * qx + 2.0**-22 * (qn + xn)


def knn_distances(
    dataset,
    queries,
    k: int,
    larger_is_better: bool,
    *,
    exact: bool,
    chunk_rows: int = 1 << 20,
    query_batch: int = 256,
) -> np.ndarray:
    """Distances of the k nearest neighbors of every query, best first.

    With ``exact``, the best ``2 k`` candidates of the float32 scan are
    re-scored in float64 (use for small k); otherwise the float32 distances
    are returned.
    """
    xp = _xp()
    n, dim = dataset.shape
    nq = queries.shape[0]
    kk = min(2 * k if exact else k, n)
    out = np.empty((nq, k), np.float64)
    for s in range(0, nq, query_batch):
        e = min(nq, s + query_batch)
        q = xp.asarray(np.ascontiguousarray(queries[s:e]), dtype=xp.float32)
        qn = (q * q).sum(axis=1)
        best_key, best_i = None, None
        for c0 in range(0, n, chunk_rows):
            c1 = min(n, c0 + chunk_rows)
            x = xp.asarray(
                np.ascontiguousarray(dataset[c0:c1]), dtype=xp.float32
            )
            xn = (x * x).sum(axis=1)
            d = _pairwise(xp, q, x, larger_is_better, qn, xn)
            key = -d if larger_is_better else d
            m = min(kk, c1 - c0)
            part = xp.argpartition(key, m - 1, axis=1)[:, :m]
            ck = xp.take_along_axis(key, part, axis=1)
            ci = part + c0
            if best_key is not None:
                ck = xp.concatenate([best_key, ck], axis=1)
                ci = xp.concatenate([best_i, ci], axis=1)
                m = min(kk, ck.shape[1])
                sel = xp.argpartition(ck, m - 1, axis=1)[:, :m]
                ck = xp.take_along_axis(ck, sel, axis=1)
                ci = xp.take_along_axis(ci, sel, axis=1)
            best_key, best_i = ck, ci
        if exact:
            ids = _asnumpy(best_i)
            uniq = np.unique(ids.reshape(-1))
            rows = xp.asarray(
                np.ascontiguousarray(dataset[uniq]), dtype=xp.float32
            )
            pos = xp.asarray(np.searchsorted(uniq, ids.reshape(-1)))
            rq = xp.repeat(xp.arange(e - s), ids.shape[1])
            d64 = _rescore(xp, q, rows, rq, pos, larger_is_better)
            best_key = (-d64 if larger_is_better else d64).reshape(ids.shape)
        best_key = xp.sort(best_key, axis=1)[:, :k]
        out[s:e] = _asnumpy(-best_key if larger_is_better else best_key)
    return out


def range_scan(
    dataset,
    queries,
    bounds: np.ndarray,
    larger_is_better: bool,
    *,
    chunk_rows: int = 1 << 20,
    query_batch: int = 256,
    log=print,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every pair within the loosest of each query's decision bounds.

    Parameters
    ----------
    bounds : numpy.ndarray
        ``[n_queries, n_bounds]`` float64 decision bounds of every query; a
        pair is kept if it is within the loosest one, and re-scored in
        float64 if its float32 distance is near any of them.

    Returns
    -------
    (offsets, ids, distances)
        The kept pairs as a CSR matrix sorted by id within every row, with
        float64 distances (exact for every pair near a bound).
    """
    xp = _xp()
    n, dim = dataset.shape
    nq = queries.shape[0]
    counts = np.zeros(nq, np.int64)
    ids_out: List[np.ndarray] = []
    dist_out: List[np.ndarray] = []
    loosest = bounds.min(axis=1) if larger_is_better else bounds.max(axis=1)
    for s in range(0, nq, query_batch):
        e = min(nq, s + query_batch)
        q = xp.asarray(np.ascontiguousarray(queries[s:e]), dtype=xp.float32)
        qn = (q * q).sum(axis=1)
        lo = xp.asarray(loosest[s:e], dtype=xp.float64)
        bq = xp.asarray(bounds[s:e], dtype=xp.float64)
        parts_q, parts_i, parts_d = [], [], []
        qn64 = qn.astype(xp.float64)
        for c0 in range(0, n, chunk_rows):
            c1 = min(n, c0 + chunk_rows)
            x = xp.asarray(
                np.ascontiguousarray(dataset[c0:c1]), dtype=xp.float32
            )
            xn = (x * x).sum(axis=1)
            xn64 = xn.astype(xp.float64)
            d = _pairwise(xp, q, x, larger_is_better, qn, xn)
            # Candidates, in float32 with a per-query bound on the rounding
            # error (using the largest row norm of the chunk) plus the
            # rounding of the bound itself.
            err_q = _rounding_bound(dim, qn64, xn64.max(), larger_is_better)
            slack = err_q + 2.0**-22 * xp.abs(lo)
            if larger_is_better:
                thr = (lo - slack).astype(xp.float32)
                cand = d >= thr[:, None]
            else:
                thr = (lo + slack).astype(xp.float32)
                cand = d <= thr[:, None]
            r, c = xp.nonzero(cand)
            del cand
            if r.size == 0:
                continue
            dc = d[r, c].astype(xp.float64)
            del d
            ec = _rounding_bound(dim, qn64[r], xn64[c], larger_is_better)
            near = xp.zeros(r.shape[0], dtype=bool)
            for j in range(bq.shape[1]):
                near |= xp.abs(dc - bq[r, j]) <= ec
            w = xp.nonzero(near)[0]
            if w.size:
                dc[w] = _rescore(xp, q, x, r[w], c[w], larger_is_better)
            keep = dc >= lo[r] if larger_is_better else dc <= lo[r]
            parts_q.append(r[keep])
            parts_i.append(c[keep].astype(xp.int64) + c0)
            parts_d.append(dc[keep])
        if parts_q:
            qq = xp.concatenate(parts_q)
            ii = xp.concatenate(parts_i)
            dd = xp.concatenate(parts_d)
            order = xp.lexsort(xp.stack([ii, qq]))
            counts[s:e] = _asnumpy(xp.bincount(qq[order], minlength=e - s))[
                : e - s
            ]
            ids_out.append(_asnumpy(ii[order]))
            dist_out.append(_asnumpy(dd[order]))
        log(
            f"range ground truth: {e}/{nq} queries, "
            f"{int(counts[:e].sum()):,} pairs"
        )
    offsets = np.zeros(nq + 1, np.int64)
    np.cumsum(counts, out=offsets[1:])
    ids = np.concatenate(ids_out) if ids_out else np.zeros(0, np.int64)
    dist = np.concatenate(dist_out) if dist_out else np.zeros(0, np.float64)
    return offsets, ids, dist


def _eta_values(eta) -> Tuple[float, ...]:
    """The distinct positive values of ``eta``, sorted.

    ``eta`` is a number or a flat sequence of numbers (not a bool); each
    must be finite and not negative. Each value is taken as a float64, so
    ``np.float32(0.05)`` and ``0.05`` are two different values.
    """
    bad = ValueError(
        f"eta must be a number or a sequence of numbers, not {eta!r}"
    )
    try:
        values = [eta] if np.ndim(eta) == 0 else list(eta)
    except ValueError:  # a ragged sequence
        raise bad from None
    out = []
    for v in values:
        if isinstance(v, (bool, np.bool_)):
            raise bad
        try:
            v = float(v)
        except (TypeError, ValueError):
            raise ValueError(
                f"eta must be a number or a sequence of numbers, not {eta!r}"
            ) from None
        if not (np.isfinite(v) and v >= 0):
            raise ValueError(f"eta must be finite and >= 0, not {v}")
        out.append(v)
    return tuple(sorted({v for v in out if v > 0}))


def _within(d64, radius_f32, larger_is_better, slack):
    r = np.asarray(radius_f32, dtype=np.float32).astype(np.float64)
    return d64 >= r - slack if larger_is_better else d64 <= r + slack


def _sizes(counts: np.ndarray) -> Dict[str, float]:
    c = np.asarray(counts)
    if c.size == 0:
        return {}
    return {
        "mean": float(c.mean()),
        "p50": float(np.percentile(c, 50)),
        "p99": float(np.percentile(c, 99)),
        "max": int(c.max()),
        "frac_empty": float((c == 0).mean()),
    }


def generate_range_groundtruth(
    dataset,
    queries,
    output: str,
    *,
    metric: str,
    radii: Optional[Dict[str, float]] = None,
    radii_from_k: Optional[Dict[str, int]] = None,
    per_query_k: Optional[Dict[str, int]] = None,
    tie_tolerance: float = 1e-4,
    eta: Union[float, Sequence[float]] = 0.0,
    tune_fraction: float = 0.5,
    split_seed: int = 5757,
    chunk_rows: int = 1 << 20,
    query_batch: int = 256,
    row_range: Optional[Tuple[int, int]] = None,
    log=print,
) -> dict:
    """Write range ground-truth files for a dataset and its queries.

    Parameters
    ----------
    dataset : array-like
        Base set ``[n, dim]`` (a memory map is fine; it is read in chunks).
    queries : numpy.ndarray
        Queries ``[n_queries, dim]``.
    output : str
        Output directory.
    metric : str
        ``"inner_product"`` or ``"sqeuclidean"``.
    radii : dict, optional
        Named fixed radii.
    radii_from_k : dict, optional
        Named radii set to the median, over the tuning queries, of the
        k-th neighbor's float32 distance, rounded to four decimals.
    per_query_k : dict, optional
        Named per-query radii: the exact distance of each query's k-th
        neighbor, as a float32 that keeps the k-th neighbor in range.
    tie_tolerance : float
        The stored pairs extend this far past the radius.
    eta : float or sequence of float
        Widening for eta-tolerant metrics, one value or several, in the
        metric's distance units (the units of the radius). The stored pairs
        extend the largest of the tie tolerance and every eta past the
        radius, and the radius plus and minus each eta are decision bounds
        re-scored in float64, so that
        :func:`cuvs_bench._range_format.range_metrics` with
        ``tie_tolerance`` set to any listed eta is exact (up to the float32
        storage of the distances, see above). One scan serves every listed
        eta. 0 (the default) stores the same pairs and files as without it.
        Each value is taken as a float64 (``np.float32(0.05)`` and ``0.05``
        are two different etas). Only the listed values are re-scored at
        their bounds; :func:`dataset_yaml_block` declares the widest one,
        the files' widening.
    tune_fraction : float
        Share of the queries used for tuning (0 disables the split).
    split_seed : int
        Seed of the tune / test permutation.
    row_range : tuple, optional
        ``(start, end)``: only scan the rows ``[start, end)`` (ids stay
        global), for ground truth sharded over GPUs or hosts; see
        :func:`merge_range_groundtruth`. Needs fixed radii.

    Returns
    -------
    dict
        The metadata, also written to ``range_groundtruth.json``.
    """
    if metric not in ("inner_product", "sqeuclidean"):
        raise ValueError(
            f"unsupported metric for range ground truth: {metric}"
        )
    larger_is_better = metric == "inner_product"
    n_rows = int(dataset.shape[0])
    start, end = 0, n_rows
    if row_range is not None:
        start, end = (int(x) for x in row_range)
        if not 0 <= start < end <= n_rows:
            raise ValueError(f"row range {start}:{end} outside 0:{n_rows}")
        if radii_from_k or per_query_k:
            raise ValueError(
                "a row range needs fixed radii (radii from k-th neighbors "
                "need every row)"
            )
    tol = float(tie_tolerance)
    etas = _eta_values(eta)
    widen = max((tol,) + etas)
    os.makedirs(output, exist_ok=True)
    queries = np.ascontiguousarray(np.asarray(queries, dtype=np.float32))
    nq = queries.shape[0]
    split = tune_fraction > 0
    if split:
        test, tune = split_queries(nq, tune_fraction, split_seed)
    else:
        test = tune = np.arange(nq)
    meta = {
        "metric": metric,
        "n_rows": n_rows,
        "dim": int(dataset.shape[1]),
        "n_queries": int(nq),
        "tie_tolerance": tol,
        "split": {
            "seed": split_seed,
            "tune_fraction": tune_fraction,
            "n_test": int(test.size),
            "n_tune": int(tune.size),
        },
        "radii": {},
        "method": "blockwise float32 scan; pairs near a decision bound "
        "re-scored in float64",
    }
    if etas:
        meta["eta"] = list(etas)
    fixed = {k: float(np.float32(v)) for k, v in (radii or {}).items()}
    per_query: Dict[str, np.ndarray] = {}
    for name, k in (radii_from_k or {}).items():
        log(f"{k}-NN pass for radius '{name}'")
        kth = knn_distances(
            dataset,
            queries[tune],
            k,
            larger_is_better,
            exact=False,
            chunk_rows=chunk_rows,
            query_batch=query_batch,
        )[:, k - 1]
        med = float(np.median(kth))
        fixed[name] = float(np.float32(round(med, 4)))
        meta["radii"][name] = {"k": k, "median_kth_tune": med}
    for name, k in (per_query_k or {}).items():
        log(f"exact {k}-NN pass for the per-query radii '{name}'")
        kth = knn_distances(
            dataset,
            queries,
            k,
            larger_is_better,
            exact=True,
            chunk_rows=chunk_rows,
            query_batch=query_batch,
        )[:, k - 1]
        r = kth.astype(np.float32)
        # The float radius must keep the k-th neighbor in range.
        if larger_is_better:
            bad = r.astype(np.float64) > kth
            r[bad] = np.nextafter(r[bad], np.float32(-np.inf))
        else:
            bad = r.astype(np.float64) < kth
            r[bad] = np.nextafter(r[bad], np.float32(np.inf))
        per_query[name] = r
        meta["radii"][name] = {"k": k, "per_query": True}
    if not fixed and not per_query:
        raise ValueError("no radius given")

    named = {n: np.full(nq, v, np.float32) for n, v in fixed.items()}
    named.update(per_query)
    cols = []
    for r in named.values():
        r64 = r.astype(np.float64)
        cols += [r64 - tol, r64, r64 + tol]
        for e in etas:
            cols += [r64 - e, r64 + e]
    if row_range is not None:
        meta["row_range"] = [start, end]
    offsets, ids, dist = range_scan(
        dataset[start:end] if row_range is not None else dataset,
        queries,
        np.stack(cols, axis=1),
        larger_is_better,
        chunk_rows=chunk_rows,
        query_batch=query_batch,
        log=log,
    )
    ids = ids + start
    q_of = np.repeat(np.arange(nq), np.diff(offsets))

    for name, r in named.items():
        keep = _within(dist, r[q_of], larger_is_better, widen)
        cs = np.zeros(keep.size + 1, np.int64)
        np.cumsum(keep, out=cs[1:])
        g = RangeGroundTruth(
            cs[offsets], ids[keep], dist[keep].astype(np.float32)
        )
        qk = q_of[keep]
        true = _within(dist[keep], r[qk], larger_is_better, 0.0)
        n_true = np.bincount(qk[true], minlength=nq)
        base = f"groundtruth.range.{name}"
        files = {"all": base + ".bin"}
        write_range_groundtruth(
            os.path.join(output, files["all"]), g.offsets, g.ids, g.distances
        )
        if name in per_query:
            files["radii"] = f"radii.{name}.fbin"
            write_radii(os.path.join(output, files["radii"]), r)
        if split:
            for part, qs in (("test", test), ("tune", tune)):
                sub = g.subset(qs)
                files[part] = f"{base}.{part}.bin"
                write_range_groundtruth(
                    os.path.join(output, files[part]),
                    sub.offsets,
                    sub.ids,
                    sub.distances,
                )
                if name in per_query:
                    files[f"radii_{part}"] = f"radii.{name}.{part}.fbin"
                    write_radii(
                        os.path.join(output, files[f"radii_{part}"]), r[qs]
                    )
        info = meta["radii"].setdefault(name, {})
        if name in fixed:
            info["radius"] = fixed[name]
        info.update(
            files=files,
            pairs_stored=int(g.offsets[-1]),
            pairs_true=int(n_true.sum()),
            sizes_test=_sizes(n_true[test]),
            sizes_tune=_sizes(n_true[tune]),
        )
        log(f"radius '{name}': {info['pairs_true']:,} pairs in range")
    if split:
        write_bin(os.path.join(output, "queries.test.fbin"), queries[test])
        write_bin(os.path.join(output, "queries.tune.fbin"), queries[tune])
        np.save(os.path.join(output, "split.test.npy"), test)
        np.save(os.path.join(output, "split.tune.npy"), tune)
    with open(os.path.join(output, "range_groundtruth.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def merge_range_groundtruth(shards, output: str, log=print) -> dict:
    """Merge range ground truth computed on row ranges of one dataset.

    The answer of a range query is the union of its answers on the row
    ranges, so every query's pairs are concatenated in row order (the rows
    stay sorted by id). The shards must cover the rows once and agree on
    the queries, metric, radii, tie tolerance, eta and split.

    Parameters
    ----------
    shards : list of str
        Output directories of :func:`generate_range_groundtruth` with
        ``row_range``.
    output : str
        Output directory of the merged files (the same layout).

    Returns
    -------
    dict
        The merged metadata, also written to ``range_groundtruth.json``.
    """
    metas = []
    for d in shards:
        with open(os.path.join(d, "range_groundtruth.json")) as f:
            metas.append((json.load(f), d))
    metas.sort(key=lambda m: m[0].get("row_range", [0, 0])[0])
    first = metas[0][0]
    keys = ("metric", "n_rows", "dim", "n_queries", "tie_tolerance", "split")
    pos = 0
    for m, d in metas:
        if "row_range" not in m:
            raise ValueError(f"{d} is not a row-range shard")
        if any(m[k] != first[k] for k in keys):
            raise ValueError(f"{d} does not match {metas[0][1]}")
        if m.get("eta", []) != first.get("eta", []):
            raise ValueError(f"{d} has another eta than {metas[0][1]}")
        if {n: r.get("radius") for n, r in m["radii"].items()} != {
            n: r.get("radius") for n, r in first["radii"].items()
        }:
            raise ValueError(f"{d} has other radii than {metas[0][1]}")
        if m["row_range"][0] != pos:
            raise ValueError(f"the shards do not cover the rows at {pos}")
        pos = m["row_range"][1]
    if pos != first["n_rows"]:
        raise ValueError(f"the shards end at row {pos} of {first['n_rows']}")
    os.makedirs(output, exist_ok=True)
    nq = first["n_queries"]
    larger_is_better = first["metric"] == "inner_product"
    split = first["split"]["tune_fraction"] > 0
    if split:
        test, tune = split_queries(
            nq, first["split"]["tune_fraction"], first["split"]["seed"]
        )
    else:
        test = tune = np.arange(nq)
    meta = {k: first[k] for k in keys}
    if first.get("eta"):
        meta["eta"] = first["eta"]
    meta.update(
        radii={},
        method=first["method"] + "; merged from row ranges",
        shards=[m["row_range"] for m, _ in metas],
    )
    for name, info0 in first["radii"].items():
        parts = [
            read_range_groundtruth(
                os.path.join(d, m["radii"][name]["files"]["all"])
            )
            for m, d in metas
        ]
        counts = np.sum([np.diff(p.offsets) for p in parts], axis=0)
        offsets = np.zeros(nq + 1, np.int64)
        np.cumsum(counts, out=offsets[1:])
        ids = np.empty(int(offsets[-1]), np.int64)
        dist = np.empty(int(offsets[-1]), np.float32)
        at = offsets[:-1].copy()
        for p in parts:
            n = np.diff(p.offsets)
            dst = np.repeat(at - p.offsets[:-1], n) + np.arange(
                int(p.offsets[-1])
            )
            ids[dst] = p.ids
            dist[dst] = p.distances
            at += n
        g = RangeGroundTruth(offsets, ids, dist)
        r = np.float32(info0["radius"])
        q_of = np.repeat(np.arange(nq), counts)
        true = _within(
            dist.astype(np.float64), np.float64(r), larger_is_better, 0.0
        )
        n_true = np.bincount(q_of[true], minlength=nq)
        files = dict(info0["files"])
        write_range_groundtruth(
            os.path.join(output, files["all"]), g.offsets, g.ids, g.distances
        )
        if split:
            for part, qs in (("test", test), ("tune", tune)):
                sub = g.subset(qs)
                write_range_groundtruth(
                    os.path.join(output, files[part]),
                    sub.offsets,
                    sub.ids,
                    sub.distances,
                )
        meta["radii"][name] = dict(
            radius=info0["radius"],
            files=files,
            pairs_stored=int(g.offsets[-1]),
            pairs_true=int(n_true.sum()),
            sizes_test=_sizes(n_true[test]),
            sizes_tune=_sizes(n_true[tune]),
        )
        log(
            f"radius '{name}': {meta['radii'][name]['pairs_true']:,} pairs in range"
        )
    if split:
        d0 = metas[0][1]
        for f in (
            "queries.test.fbin",
            "queries.tune.fbin",
            "split.test.npy",
            "split.tune.npy",
        ):
            shutil.copyfile(os.path.join(d0, f), os.path.join(output, f))
    with open(os.path.join(output, "range_groundtruth.json"), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def dataset_yaml_block(meta: dict, prefix: str) -> str:
    """The ``range:`` block of a datasets.yaml entry for generated files.

    Parameters
    ----------
    meta : dict
        The metadata returned by :func:`generate_range_groundtruth`.
    prefix : str
        Directory of the files, relative to the dataset path.
    """
    split = meta["split"]["tune_fraction"] > 0
    larger_is_better = meta["metric"] == "inner_product"
    loosest = None
    for name, r in meta["radii"].items():
        if "radius" not in r:
            continue
        if loosest is None or (
            r["radius"] < meta["radii"][loosest]["radius"]
            if larger_is_better
            else r["radius"] > meta["radii"][loosest]["radius"]
        ):
            loosest = name
    # positional, so that YAML reads a float (it reads 1e-05 as a string);
    # every tolerance of at least 1e-4 is written as Python's repr writes it
    tol = np.format_float_positional(meta["tie_tolerance"], trim="0")
    lines = ["  range:", f"    tie_tolerance: {tol}"]
    if meta.get("eta"):
        # the widest eta: the files' widening (the benchmark scores each
        # search's own eta, up to it); positional, so that YAML reads a
        # float (it reads 1e-05 as a string)
        eta = np.format_float_positional(max(meta["eta"]))
        lines.append(f"    eta: {eta}")
    if split:
        lines.append(f"    query_file: {prefix}/queries.test.fbin")
        lines.append(f"    tune_query_file: {prefix}/queries.tune.fbin")
        if loosest is not None:
            tune_gt = meta["radii"][loosest]["files"]["tune"]
            lines.append(f"    tune_groundtruth_file: {prefix}/{tune_gt}")
    lines.append("    radii:")
    for name, r in meta["radii"].items():
        files = r["files"]
        lines.append(f"      - name: {name}")
        if "radius" in r:
            lines.append(f"        radius: {r['radius']}")
        else:
            rf = files["radii_test"] if split else files["radii"]
            lines.append(f"        radii_file: {prefix}/{rf}")
        gt = files["test"] if split else files["all"]
        lines.append(f"        groundtruth_file: {prefix}/{gt}")
    return "\n".join(lines) + "\n"
