#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Tests of the eta widening of the range ground truth."""

import os

import numpy as np
import pytest

from cuvs_bench._range_format import range_metrics, read_range_groundtruth
from cuvs_bench.generate_groundtruth.range_truth import (
    generate_range_groundtruth,
    merge_range_groundtruth,
)

_RADIUS = {"inner_product": 0.5, "sqeuclidean": 1.0}
_ETA = {"inner_product": 0.05, "sqeuclidean": 0.1}


def _data(seed, n=2500, dim=16, nq=30):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, dim)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = rng.standard_normal((nq, dim)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return x, q


def _exact(x, q, larger):
    if larger:
        return q.astype(np.float64) @ x.astype(np.float64).T
    return ((q[:, None, :].astype(np.float64) - x[None]) ** 2).sum(-1)


def _kw(metric):
    return dict(
        metric=metric,
        radii={"r": _RADIUS[metric]},
        tie_tolerance=1e-4,
        tune_fraction=0.0,
        chunk_rows=700,
        query_batch=16,
        log=lambda *a: None,
    )


@pytest.mark.parametrize("metric", ["inner_product", "sqeuclidean"])
def test_eta_zero_writes_the_same_files(tmp_path, metric):
    """Zero eta writes the same files and metadata as a call without it."""
    x, q = _data(11)
    kw = dict(_kw(metric), tune_fraction=0.5)
    m0 = generate_range_groundtruth(x, q, str(tmp_path / "a"), **kw)
    m1 = generate_range_groundtruth(x, q, str(tmp_path / "b"), eta=0.0, **kw)
    assert m0 == m1 and "eta" not in m0
    files = sorted(os.listdir(tmp_path / "a"))
    assert files == sorted(os.listdir(tmp_path / "b"))
    for f in files:
        a = (tmp_path / "a" / f).read_bytes()
        assert a == (tmp_path / "b" / f).read_bytes(), f


@pytest.mark.parametrize("metric", ["inner_product", "sqeuclidean"])
def test_eta_widens_the_stored_pairs(tmp_path, metric):
    """With eta above the tie tolerance the ground truth holds every pair
    within the radius widened by eta; metrics at the tie tolerance are those
    of the unwidened ground truth, and metrics with tie_tolerance=eta are
    those of a float64 scan."""
    x, q = _data(13)
    larger = metric == "inner_product"
    r, eta = _RADIUS[metric], _ETA[metric]
    narrow = str(tmp_path / "narrow")
    wide = str(tmp_path / "wide")
    generate_range_groundtruth(x, q, narrow, **_kw(metric))
    meta = generate_range_groundtruth(x, q, wide, eta=eta, **_kw(metric))
    assert meta["eta"] == eta
    gn = read_range_groundtruth(
        os.path.join(narrow, "groundtruth.range.r.bin")
    )
    gw = read_range_groundtruth(os.path.join(wide, "groundtruth.range.r.bin"))
    exact = _exact(x, q, larger)
    r64 = np.float64(np.float32(r))
    for i in range(q.shape[0]):
        inside = exact[i] >= r64 - eta if larger else exact[i] <= r64 + eta
        ids, d = gw.row(i)
        np.testing.assert_array_equal(ids, np.nonzero(inside)[0])
        np.testing.assert_allclose(d, exact[i][ids], rtol=0, atol=1e-6)
    assert gw.offsets[-1] > gn.offsets[-1]

    # a result: most stored pairs of the wide ground truth, and a few others
    rng = np.random.default_rng(5)
    rows = []
    for i in range(q.shape[0]):
        ids, _ = gw.row(i)
        pick = ids[rng.random(ids.size) < 0.7]
        other = rng.choice(x.shape[0], 3, replace=False)
        rows.append(np.unique(np.concatenate([pick, other])))
    offsets = np.zeros(len(rows) + 1, np.int64)
    offsets[1:] = np.cumsum([row.size for row in rows])
    res = np.concatenate(rows)
    kw = dict(larger_is_better=larger)
    assert range_metrics(gn, r, offsets, res, tie_tolerance=1e-4, **kw) == (
        range_metrics(gw, r, offsets, res, tie_tolerance=1e-4, **kw)
    )
    m = range_metrics(gw, r, offsets, res, tie_tolerance=eta, **kw)
    # the float64 scan, classified as the metrics do (float32 distances)
    hard = tp_hard = ret = acceptable = 0
    for i, row in enumerate(rows):
        d = exact[i].astype(np.float32).astype(np.float64)
        must = d >= r64 + eta if larger else d <= r64 - eta
        ok = d >= r64 - eta if larger else d <= r64 + eta
        hard += int(must.sum())
        tp_hard += int(must[row].sum())
        ret += row.size
        acceptable += int(ok[row].sum())
    assert m["pair_recall"] == tp_hard / hard
    assert m["precision"] == acceptable / ret


def test_eta_shards_merge_to_the_same_files(tmp_path):
    """Row-range shards with eta merge into one run's files; shards of
    another eta do not merge."""
    x, q = _data(3)
    kw = dict(_kw("inner_product"), eta=0.05)
    generate_range_groundtruth(x, q, str(tmp_path / "full"), **kw)
    cuts = [0, 1000, 2500]
    shards = []
    for i in range(2):
        d = str(tmp_path / f"shard{i}")
        generate_range_groundtruth(
            x, q, d, row_range=(cuts[i], cuts[i + 1]), **kw
        )
        shards.append(d)
    meta = merge_range_groundtruth(shards, str(tmp_path / "merged"))
    assert meta["eta"] == 0.05
    for f in sorted(os.listdir(tmp_path / "full")):
        if f.endswith(".json"):
            continue
        a = (tmp_path / "full" / f).read_bytes()
        assert a == (tmp_path / "merged" / f).read_bytes(), f
    other = str(tmp_path / "other")
    generate_range_groundtruth(
        x, q, other, row_range=(1000, 2500), **dict(kw, eta=0.06)
    )
    with pytest.raises(ValueError):
        merge_range_groundtruth([shards[0], other], str(tmp_path / "bad"))


@pytest.mark.parametrize("eta", [-1e-3, float("nan"), float("inf")])
def test_eta_must_be_finite_and_not_negative(tmp_path, eta):
    x, q = _data(1, n=200, nq=4)
    with pytest.raises(ValueError):
        generate_range_groundtruth(
            x, q, str(tmp_path), eta=eta, **_kw("inner_product")
        )
