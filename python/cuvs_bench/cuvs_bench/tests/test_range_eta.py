#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Tests of the eta widening of the range ground truth."""

import json
import os
import sys

import numpy as np
import pytest

from cuvs_bench._range_format import range_metrics, read_range_groundtruth
from cuvs_bench.generate_groundtruth.range_truth import (
    dataset_yaml_block,
    generate_range_groundtruth,
    merge_range_groundtruth,
)
from cuvs_bench.generate_groundtruth.utils import write_bin

_RADIUS = {"inner_product": 0.5, "sqeuclidean": 1.0}
_ETA = {"inner_product": 0.05, "sqeuclidean": 0.1}
_GT = "groundtruth.range.r.bin"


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


def _kw(metric, radius=None):
    return dict(
        metric=metric,
        radii={"r": _RADIUS[metric] if radius is None else radius},
        tie_tolerance=1e-4,
        tune_fraction=0.0,
        chunk_rows=700,
        query_batch=16,
        log=lambda *a: None,
    )


def _bins(d):
    return {
        f: open(os.path.join(d, f), "rb").read()
        for f in sorted(os.listdir(d))
        if f.endswith(".bin")
    }


def _rows(nq, picks):
    """CSR of a result that returns ``picks[i]`` for query i, else nothing."""
    rows = [np.asarray(picks.get(i, []), np.int64) for i in range(nq)]
    offsets = np.zeros(nq + 1, np.int64)
    offsets[1:] = np.cumsum([r.size for r in rows])
    return offsets, np.concatenate(rows), rows


def _reference(exact, rows, r, eta, larger):
    """pair_recall and precision of a float64 scan at tie tolerance eta.

    The distances are classified as float32 values, as the metrics do.
    """
    r64 = np.float64(np.float32(r))
    hard = tp_hard = ret = acceptable = 0
    for i, row in enumerate(rows):
        d = exact[i].astype(np.float32).astype(np.float64)
        must = d >= r64 + eta if larger else d <= r64 - eta
        ok = d >= r64 - eta if larger else d <= r64 + eta
        hard += int(must.sum())
        tp_hard += int(must[row].sum())
        ret += row.size
        acceptable += int(ok[row].sum())
    recall = tp_hard / hard if hard else 1.0
    precision = acceptable / ret if ret else 1.0
    return recall, precision


@pytest.mark.parametrize("metric", ["inner_product", "sqeuclidean"])
def test_eta_zero_writes_the_same_files(tmp_path, metric):
    """Zero eta (or an empty list) writes the files of a call without it."""
    x, q = _data(11)
    kw = dict(_kw(metric), tune_fraction=0.5)
    m0 = generate_range_groundtruth(x, q, str(tmp_path / "a"), **kw)
    for i, eta in enumerate((0.0, [], [0.0])):
        out = tmp_path / f"b{i}"
        m1 = generate_range_groundtruth(x, q, str(out), eta=eta, **kw)
        assert m0 == m1 and "eta" not in m0
        assert "\n    eta:" not in dataset_yaml_block(m1, "ds")
        files = sorted(os.listdir(tmp_path / "a"))
        assert files == sorted(os.listdir(out))
        for f in files:
            a = (tmp_path / "a" / f).read_bytes()
            assert a == (out / f).read_bytes(), f


@pytest.mark.parametrize("metric", ["inner_product", "sqeuclidean"])
def test_eta_widens_the_stored_pairs(tmp_path, metric):
    """With eta above the tie tolerance the files hold every pair within the
    radius widened by eta.

    Metrics at the tie tolerance are those of the unwidened ground truth,
    and metrics with tie_tolerance=eta are those of a float64 scan.
    """
    x, q = _data(13)
    larger = metric == "inner_product"
    r, eta = _RADIUS[metric], _ETA[metric]
    narrow = str(tmp_path / "narrow")
    wide = str(tmp_path / "wide")
    generate_range_groundtruth(x, q, narrow, **_kw(metric))
    meta = generate_range_groundtruth(x, q, wide, eta=eta, **_kw(metric))
    assert meta["eta"] == [eta]
    gn = read_range_groundtruth(os.path.join(narrow, _GT))
    gw = read_range_groundtruth(os.path.join(wide, _GT))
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
    picks = {}
    for i in range(q.shape[0]):
        ids, _ = gw.row(i)
        pick = ids[rng.random(ids.size) < 0.7]
        other = rng.choice(x.shape[0], 3, replace=False)
        picks[i] = np.unique(np.concatenate([pick, other]))
    offsets, res, rows = _rows(q.shape[0], picks)
    kw = dict(larger_is_better=larger)
    m_narrow = range_metrics(gn, r, offsets, res, tie_tolerance=1e-4, **kw)
    m_wide = range_metrics(gw, r, offsets, res, tie_tolerance=1e-4, **kw)
    assert m_narrow == m_wide
    m = range_metrics(gw, r, offsets, res, tie_tolerance=eta, **kw)
    recall, precision = _reference(exact, rows, r, eta, larger)
    assert m["pair_recall"] == recall
    assert m["precision"] == precision


@pytest.mark.parametrize("metric", ["inner_product", "sqeuclidean"])
def test_eta_below_the_tie_tolerance_keeps_the_tie_set(tmp_path, metric):
    """An eta below the tie tolerance stores the tie-tolerance set.

    The stored pairs are those of eta = 0 (the extra bounds may re-score a
    few distances in float64); only the metadata records the eta. The
    radius puts a pair between eta and the tie tolerance past it, so that a
    widening by eta alone would drop it, for both metrics.
    """
    x, q = _data(17)
    larger = metric == "inner_product"
    exact = _exact(x, q, larger).ravel()
    s = exact[np.argmin(np.abs(exact - _RADIUS[metric]))]
    r = float(np.float32(s + 7.5e-5 if larger else s - 7.5e-5))
    past = r - exact if larger else exact - r
    assert ((past > 5e-5) & (past < 1e-4)).any()
    kw = _kw(metric, radius=r)
    m0 = generate_range_groundtruth(x, q, str(tmp_path / "a"), **kw)
    m1 = generate_range_groundtruth(x, q, str(tmp_path / "b"), eta=5e-5, **kw)
    assert m1["eta"] == [5e-5] and "eta" not in m0
    m1.pop("eta")
    assert m0 == m1
    ga = read_range_groundtruth(str(tmp_path / "a" / _GT))
    gb = read_range_groundtruth(str(tmp_path / "b" / _GT))
    np.testing.assert_array_equal(ga.offsets, gb.offsets)
    np.testing.assert_array_equal(ga.ids, gb.ids)
    np.testing.assert_allclose(ga.distances, gb.distances, rtol=0, atol=1e-6)


def _adversarial_eta(gt, exact, r, larger, side):
    """An eta whose bound sits between a stored float32 scan value and the
    exact distance of one stored pair.

    ``gt`` was written with a widening of 0.2 or more, so the stored pairs
    0.01 to 0.15 past or short of the radius are not near any of its bounds
    and keep their float32 scan values. ``side`` "must" places the bound on
    the must-find side of the radius (past it for inner products, short of
    it for squared distances), "acceptable" on the other side. Returns the
    eta, the query and the row of the pair.
    """
    r64 = np.float64(np.float32(r))
    best = None
    for i in range(exact.shape[0]):
        ids, d = gt.row(i)
        e = exact[i][ids]
        off = (e - r64) if larger else (r64 - e)
        if side == "acceptable":
            off = -off
        band = (off > 0.01) & (off < 0.15)
        f32 = e.astype(np.float32)
        gap = np.abs(d.astype(np.float64) - f32.astype(np.float64))
        ulp = np.spacing(np.abs(f32)).astype(np.float64)
        units = np.where(band, gap / ulp, 0)
        j = int(np.argmax(units))
        if best is None or units[j] > best[0]:
            best = (units[j], i, int(ids[j]), float(d[j]), float(e[j]))
    units, i, row, scan, ex = best
    # far enough apart that float32(exact) stays on the exact side
    assert units >= 2, "no pair with a scan value 2 ulps from float32(exact)"
    eta = abs((scan + ex) / 2 - r64)
    return eta, i, row


@pytest.mark.parametrize("metric", ["inner_product", "sqeuclidean"])
@pytest.mark.parametrize("side", ["must", "acceptable"])
def test_every_listed_eta_is_rescored(tmp_path, metric, side):
    """Every listed eta's bounds are re-scored in float64.

    A pair whose float32 scan value and exact distance straddle the bound of
    one listed eta is stored with its float64 distance, and the metrics at
    that eta are those of a float64 scan (the one-eta widening of the
    largest value alone does not give this).
    """
    larger = metric == "inner_product"
    rng = np.random.default_rng(25)
    x = rng.standard_normal((1500, 128)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = rng.standard_normal((8, 128)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    r = 0.05 if larger else 1.9
    kw = _kw(metric, radius=r)
    probe = str(tmp_path / "probe")
    generate_range_groundtruth(x, q, probe, eta=0.2, **kw)
    exact = _exact(x, q, larger)
    gp = read_range_groundtruth(os.path.join(probe, _GT))
    eta, i, row = _adversarial_eta(gp, exact, r, larger, side)

    out = str(tmp_path / "list")
    meta = generate_range_groundtruth(x, q, out, eta=[0.2, eta], **kw)
    assert meta["eta"] == sorted([0.2, eta])
    g = read_range_groundtruth(os.path.join(out, _GT))
    ids, d = g.row(i)
    j = int(np.nonzero(ids == row)[0][0])
    assert d[j] == np.float32(exact[i, row])

    offsets, res, rows = _rows(q.shape[0], {i: [row]})
    m = range_metrics(
        g, r, offsets, res, tie_tolerance=eta, larger_is_better=larger
    )
    recall, precision = _reference(exact, rows, r, eta, larger)
    assert m["pair_recall"] == recall
    assert m["precision"] == precision


def test_eta_list_order_and_repeats(tmp_path):
    """The eta list is a set: order, repeats and zeros do not matter."""
    x, q = _data(19)
    kw = _kw("inner_product")
    a = generate_range_groundtruth(
        x, q, str(tmp_path / "a"), eta=[0.01, 0.05], **kw
    )
    b = generate_range_groundtruth(
        x, q, str(tmp_path / "b"), eta=[0.05, 0.0, 0.01, 0.05], **kw
    )
    assert a == b and a["eta"] == [0.01, 0.05]
    # the yaml block declares the widest eta the files cover
    assert "\n    eta: 0.05\n" in dataset_yaml_block(a, "ds")
    assert _bins(tmp_path / "a") == _bins(tmp_path / "b")


def test_yaml_eta_reads_as_a_float(tmp_path):
    """A widest eta below 1e-4 is written so that YAML reads a float."""
    import textwrap

    import yaml

    x, q = _data(19, n=300, nq=4)
    kw = _kw("inner_product")
    m = generate_range_groundtruth(x, q, str(tmp_path), eta=[5e-6, 1e-5], **kw)
    block = dataset_yaml_block(m, "ds")
    assert "\n    eta: 0.00001\n" in block
    assert yaml.safe_load(textwrap.dedent(block))["range"]["eta"] == 1e-5


def test_yaml_tie_tolerance_reads_as_a_float(tmp_path):
    """The yaml block's tie tolerance reads as a float, below 1e-4 too.

    Every tolerance of at least 1e-4 is written as before (Python's repr),
    so the yaml block of a ground truth written so far is unchanged.
    """
    import textwrap

    import yaml

    x, q = _data(19, n=300, nq=4)
    kw = dict(_kw("inner_product"), tie_tolerance=1e-5)
    m = generate_range_groundtruth(x, q, str(tmp_path), **kw)
    block = dataset_yaml_block(m, "ds")
    assert "\n    tie_tolerance: 0.00001\n" in block
    loaded = yaml.safe_load(textwrap.dedent(block))
    assert loaded["range"]["tie_tolerance"] == 1e-5
    rng = np.random.default_rng(5)
    tols = [1e-4, 2e-4, 5e-4, 1e-3, 0.01, 0.05, 0.1, 1.0, 10.0]
    tols += [float(v) for v in np.logspace(-4, 3, 200)]
    tols += [float(v) for v in rng.uniform(1e-4, 1.0, 200)]
    for tol in tols:
        block = dataset_yaml_block(dict(m, tie_tolerance=tol), "ds")
        assert f"\n    tie_tolerance: {tol}\n" in block, tol


def test_eta_shards_merge_to_the_same_files(tmp_path):
    """Row-range shards with an eta list merge into one run's files.

    Shards of another eta list do not merge.
    """
    x, q = _data(3)
    kw = dict(_kw("inner_product"), eta=[0.02, 0.05])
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
    assert meta["eta"] == [0.02, 0.05]
    for f in sorted(os.listdir(tmp_path / "full")):
        if f.endswith(".json"):
            continue
        a = (tmp_path / "full" / f).read_bytes()
        assert a == (tmp_path / "merged" / f).read_bytes(), f
    for k, other_eta in enumerate(([0.05], [0.02, 0.06], [])):
        other = str(tmp_path / f"other{k}")
        generate_range_groundtruth(
            x, q, other, row_range=(1000, 2500), **dict(kw, eta=other_eta)
        )
        with pytest.raises(ValueError):
            merge_range_groundtruth([shards[0], other], str(tmp_path / "x"))


@pytest.mark.parametrize(
    "eta",
    [
        -1e-3,
        float("nan"),
        float("inf"),
        [0.01, -1e-3],
        [float("nan")],
        None,
        True,
        [0.01, [0.02, 0.03]],
    ],
)
def test_eta_must_be_finite_and_not_negative(tmp_path, eta):
    """A bad eta (None, a bool, a ragged list) is refused before any file."""
    x, q = _data(1, n=200, nq=4)
    out = tmp_path / "out"
    with pytest.raises(ValueError):
        generate_range_groundtruth(
            x, q, str(out), eta=eta, **_kw("inner_product")
        )
    assert not out.exists()


def test_cli_takes_an_eta_list(tmp_path, monkeypatch):
    """--range-eta takes a comma-separated list; the default is none."""
    from cuvs_bench.generate_groundtruth.__main__ import main

    ds = tmp_path / "data" / "toy"
    ds.mkdir(parents=True)
    x, q = _data(7, n=300, dim=8, nq=12)
    write_bin(str(ds / "base.fbin"), x)
    write_bin(str(ds / "queries.fbin"), q)
    argv = ["generate_groundtruth", str(ds / "base.fbin")]
    argv += [f"--queries={ds / 'queries.fbin'}", "--metric=inner_product"]
    argv += ["--range-radii=r=0.5", "--range-tune-fraction=0"]
    for extra, want in (
        (["--range-eta=0.01,0.002"], [0.002, 0.01]),
        ([], None),
    ):
        out = tmp_path / f"out{len(extra)}"
        monkeypatch.setattr(sys, "argv", argv + extra + [f"--output={out}"])
        main()
        with open(out / "range_groundtruth.json") as f:
            meta = json.load(f)
        assert meta.get("eta") == want
