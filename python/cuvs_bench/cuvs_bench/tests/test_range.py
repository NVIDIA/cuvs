#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Tests of the range-search ground truth format, metrics and generator."""

import os

import numpy as np
import pytest
import yaml

from cuvs_bench._range_format import (
    RangeGroundTruth,
    range_metrics,
    read_radii,
    read_range_groundtruth,
    write_radii,
    write_range_groundtruth,
)
from cuvs_bench.generate_groundtruth.range_truth import (
    dataset_yaml_block,
    generate_range_groundtruth,
    merge_range_groundtruth,
    split_queries,
)
from cuvs_bench.generate_groundtruth.utils import memmap_bin_file, write_bin
from cuvs_bench.get_dataset.normalize_bin import normalize_bin
from cuvs_bench.orchestrator.config_loaders import _resolve_range


def _csr(rows):
    offsets = np.zeros(len(rows) + 1, np.int64)
    offsets[1:] = np.cumsum([len(r) for r in rows])
    ids = np.array([i for r in rows for i, _ in r], np.int64)
    dist = np.array([d for r in rows for _, d in r], np.float32)
    return offsets, ids, dist


@pytest.mark.parametrize("force_int64", [False, True])
def test_range_groundtruth_round_trip(tmp_path, force_int64):
    """Both layouts round-trip, with every row sorted by id."""
    offsets, ids, dist = _csr([[(5, 0.9), (2, 0.8)], [], [(7, 0.75)]])
    path = str(tmp_path / "gt.bin")
    write_range_groundtruth(path, offsets, ids, dist, force_int64=force_int64)
    size = os.path.getsize(path)
    if force_int64:
        assert size == 16 + 8 * 3 + 12 * 3
    else:
        # The big-ann-benchmarks range layout.
        assert size == 8 + 4 * 3 + 8 * 3
        head = np.fromfile(path, np.int32, count=5)
        assert list(head) == [3, 3, 2, 0, 1]
    gt = read_range_groundtruth(path)
    assert gt.n_queries == 3
    assert list(gt.offsets) == [0, 2, 2, 3]
    # Rows are sorted by id on write and on read.
    assert list(gt.ids) == [2, 5, 7]
    np.testing.assert_array_equal(
        gt.distances, np.array([0.8, 0.9, 0.75], np.float32)
    )


def test_range_groundtruth_rejects_bad_size(tmp_path):
    """A size that matches neither layout is rejected."""
    path = str(tmp_path / "bad.bin")
    np.array([2, 3, 1], np.int32).tofile(path)
    with pytest.raises(ValueError):
        read_range_groundtruth(path)


def test_subset_and_radii(tmp_path):
    """`subset` keeps the given queries in order; radii round-trip."""
    offsets, ids, dist = _csr([[(1, 1.0)], [(2, 2.0), (3, 3.0)], [(4, 4.0)]])
    gt = RangeGroundTruth(offsets, ids, dist)
    sub = gt.subset(np.array([2, 1]))
    assert list(sub.offsets) == [0, 1, 3]
    assert list(sub.ids) == [4, 2, 3]
    path = str(tmp_path / "radii.fbin")
    write_radii(path, np.array([0.5, 0.25, 0.125]))
    np.testing.assert_array_equal(read_radii(path), [0.5, 0.25, 0.125])


def test_range_metrics_tie_tolerance():
    """Pairs in the tie band are neither misses nor false positives."""
    # One query, radius 0.8 on similarities, tolerance 0.01:
    # 0.9 must be found; 0.805 and 0.795 are in the tie band; 0.785 is
    # outside the widened radius.
    offsets, ids, dist = _csr([[(1, 0.9), (2, 0.805), (3, 0.795), (4, 0.785)]])
    gt = RangeGroundTruth(offsets, ids, dist)
    kw = dict(larger_is_better=True, tie_tolerance=0.01)
    # Returning only the must-find pair is recall 1 and precision 1.
    m = range_metrics(gt, 0.8, np.array([0, 1]), np.array([1]), **kw)
    assert m["pair_recall"] == 1.0 and m["precision"] == 1.0
    assert m["pair_recall_strict"] == 0.5
    # A tie-band pair returned is not a false positive; 4 is.
    m = range_metrics(gt, 0.8, np.array([0, 3]), np.array([1, 3, 4]), **kw)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["precision_strict"] == pytest.approx(1 / 3)
    # Missing the must-find pair is recall 0 for the query.
    m = range_metrics(gt, 0.8, np.array([0, 1]), np.array([2]), **kw)
    assert m["recall_mean"] == 0.0 and m["share_q_recall_ge_0.99"] == 0.0


def test_range_metrics_distance_direction_and_empty_queries():
    """Smaller-is-better radii, and an empty query counts as recall 1."""
    # Squared distances: smaller is better. Query 1 has nothing to find.
    offsets, ids, dist = _csr([[(1, 0.5), (2, 2.0)], []])
    gt = RangeGroundTruth(offsets, ids, dist)
    m = range_metrics(
        gt,
        np.array([1.0, 1.0]),
        np.array([0, 1, 1]),
        np.array([1]),
        larger_is_better=False,
    )
    assert m["pair_recall"] == 1.0
    assert m["share_q_recall_ge_0.99"] == 1.0  # the empty query counts as 1
    assert m["answer_mean"] == 0.5


def test_float_radius_decides():
    """In-range decisions use the radius rounded to float32."""
    # A pair between float32(r) and a nominal float64 r follows the float.
    r64 = 0.6245
    r32 = float(np.float32(r64))
    assert r32 < r64
    d = (r32 + r64) / 2
    offsets, ids, dist = _csr([[(1, d)]])
    gt = RangeGroundTruth(offsets, ids, dist.astype(np.float64))
    m = range_metrics(
        gt,
        r64,
        np.array([0, 0]),
        np.array([], np.int64),
        larger_is_better=True,
    )
    assert m["pair_recall_strict"] == 0.0  # in range at the float radius


@pytest.mark.parametrize("metric", ["inner_product", "sqeuclidean"])
def test_generate_range_groundtruth_matches_brute_force(tmp_path, metric):
    """Generated ground truth and its side files match a float64 scan."""
    rng = np.random.default_rng(7)
    x = rng.standard_normal((3000, 24)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = rng.standard_normal((40, 24)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    larger = metric == "inner_product"
    exact = (
        q.astype(np.float64) @ x.astype(np.float64).T
        if larger
        else ((q[:, None, :].astype(np.float64) - x[None]) ** 2).sum(-1)
    )
    radius = 0.5 if larger else 1.0
    meta = generate_range_groundtruth(
        x,
        q,
        str(tmp_path),
        metric=metric,
        radii={"r": radius},
        radii_from_k={"k10": 10},
        per_query_k={"knn5": 5},
        tie_tolerance=1e-4,
        tune_fraction=0.5,
        chunk_rows=700,
        query_batch=16,
        log=lambda *a: None,
    )
    gt = read_range_groundtruth(str(tmp_path / "groundtruth.range.r.bin"))
    r = np.float64(np.float32(radius))
    for i in range(q.shape[0]):
        lo = exact[i] >= r - 1e-4 if larger else exact[i] <= r + 1e-4
        ids, d = gt.row(i)
        np.testing.assert_array_equal(ids, np.nonzero(lo)[0])
        np.testing.assert_allclose(d, exact[i][ids], rtol=0, atol=1e-6)
    # Per-query radii keep exactly the k nearest (no ties in random data).
    knn = read_range_groundtruth(str(tmp_path / "groundtruth.range.knn5.bin"))
    radii = read_radii(str(tmp_path / "radii.knn5.fbin"))
    for i in range(q.shape[0]):
        order = np.argsort(-exact[i] if larger else exact[i])[:5]
        ids, d = knn.row(i)
        inside = d >= radii[i] if larger else d <= radii[i]
        assert set(ids[inside]) == set(order)
    # The split partitions the queries and the subsets match.
    test, tune = split_queries(40, 0.5, 5757)
    assert len(set(test) | set(tune)) == 40 and not set(test) & set(tune)
    sub = read_range_groundtruth(
        str(tmp_path / "groundtruth.range.r.test.bin")
    )
    assert sub.n_queries == test.size
    np.testing.assert_array_equal(sub.row(0)[0], gt.row(int(test[0]))[0])
    tq = memmap_bin_file(str(tmp_path / "queries.test.fbin"), None)
    np.testing.assert_array_equal(np.asarray(tq), q[test])
    assert "k10" in meta["radii"] and "radius" in meta["radii"]["k10"]
    # The dataset block parses and points at the generated files.
    block = yaml.safe_load("x:\n" + dataset_yaml_block(meta, "ds"))["x"]
    rng_conf = block["range"]
    names = [r["name"] for r in rng_conf["radii"]]
    assert set(names) == {"r", "k10", "knn5"}
    for r_conf in rng_conf["radii"]:
        assert os.path.exists(
            tmp_path / r_conf["groundtruth_file"].split("/", 1)[1]
        )


def test_normalize_bin_and_partial_file(tmp_path):
    """Rows come out unit-norm, zero rows stay zero, partial files work."""
    rng = np.random.default_rng(3)
    x = (rng.standard_normal((50, 8)) * 3).astype(np.float32)
    x[4] = 0
    src = str(tmp_path / "base.fbin")
    write_bin(src, x)
    dst = str(tmp_path / "base.f16bin")
    assert normalize_bin(src, dst) == 1
    y = np.asarray(memmap_bin_file(dst, None), np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    np.testing.assert_allclose(
        y, np.where(n > 0, x / np.maximum(n, 1e-30), 0), atol=1e-3
    )
    # The first rows of a file whose header counts more rows.
    part = str(tmp_path / "part.fbin")
    with open(src, "rb") as f, open(part, "wb") as g:
        g.write(np.array([1000, 8], np.uint32).tobytes())
        f.seek(8)
        g.write(f.read(20 * 8 * 4))
    out = str(tmp_path / "part.f16bin")
    normalize_bin(part, out, rows=20)
    assert np.asarray(memmap_bin_file(out, None)).shape == (20, 8)
    with pytest.raises(ValueError):
        normalize_bin(part, out, rows=30)


def test_resolve_range_paths():
    """A range block's file paths are resolved on a copy of the block."""
    conf = {
        "tie_tolerance": 1e-4,
        "query_file": "ds/q.fbin",
        "radii": [
            {"name": "a", "radius": 0.5, "groundtruth_file": "ds/a.bin"},
            {
                "name": "b",
                "radii_file": "ds/r.fbin",
                "groundtruth_file": "ds/b.bin",
            },
        ],
    }
    out = _resolve_range(conf, lambda p: "/data/" + p)
    assert out["query_file"] == "/data/ds/q.fbin"
    assert out["radii"][1]["radii_file"] == "/data/ds/r.fbin"
    assert out["radii"][0]["radius"] == 0.5
    assert conf["radii"][0]["groundtruth_file"] == "ds/a.bin"  # copied
    assert _resolve_range(None, str) is None


def _range_result(tmp_path, rows):
    """Write a range-mode search result (gbench JSON) for the export."""
    import json

    d = tmp_path / "ds" / "result" / "search"
    d.mkdir(parents=True)
    benchmarks = [
        {
            "name": f"cuvs_ivf_pq_range_topk.p{i}/{i}/process_time/real_time",
            "Recall": recall,
            "items_per_second": qps,
            "Latency": 1.0 / qps,
            "share_q_recall_ge_0.99": share,
            "topk": 4096,
        }
        for i, (recall, share, qps) in enumerate(rows)
    ]
    f = d / "cuvs_ivf_pq,range_topk,r10,bs1.json"
    f.write_text(json.dumps({"benchmarks": benchmarks}))
    return d


def test_range_export_and_plot_share_frontier(tmp_path):
    """Range results export and plot share and recall frontiers."""
    from cuvs_bench.plot.__main__ import load_all_results
    from cuvs_bench.run.data_export import convert_json_to_csv_search

    # (pair recall, share >= 0.99, QPS): the share frontier keeps 0 and 2,
    # the recall frontier keeps 1 and 2.
    d = _range_result(
        tmp_path,
        [(0.95, 0.90, 300.0), (0.99, 0.80, 200.0), (0.995, 0.99, 100.0)],
    )
    convert_json_to_csv_search("ds", str(tmp_path))
    names = sorted(os.listdir(d))
    for suffix in ("raw", "throughput", "latency", "throughput_share"):
        assert f"cuvs_ivf_pq,range_topk,r10,bs1,{suffix}.csv" in names
    res = load_all_results(
        str(tmp_path / "ds"),
        [],
        ["range_topk"],
        [],
        10,
        1,
        "search",
        "algo",
        False,
        "throughput",
        "s",
        range_radius="r10",
        x_column="share_q_recall_ge_0.99",
    )
    pts = sorted((p[2], p[3]) for p in res["cuvs_ivf_pq_range_topk"])
    assert pts == [(0.9, 300.0), (0.99, 100.0)]
    res = load_all_results(
        str(tmp_path / "ds"),
        [],
        ["range_topk"],
        [],
        10,
        1,
        "search",
        "algo",
        False,
        "throughput",
        "s",
        range_radius="r10",
    )
    pts = sorted((p[2], p[3]) for p in res["cuvs_ivf_pq_range_topk"])
    assert pts == [(0.95, 300.0), (0.99, 200.0), (0.995, 100.0)]
    # A dataset path without results raises FileNotFoundError.
    with pytest.raises(FileNotFoundError):
        load_all_results(
            str(tmp_path / "missing"),
            [],
            ["range_topk"],
            [],
            10,
            1,
            "search",
            "algo",
            False,
            "throughput",
            "s",
            range_radius="r1k",
        )


def test_row_range_shards_merge_to_the_same_files(tmp_path):
    """Row-range shards merge into the same files as one full run."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2500, 16)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    q = rng.standard_normal((30, 16)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    kw = dict(
        metric="inner_product",
        radii={"a": 0.5, "b": 0.3},
        chunk_rows=600,
        query_batch=8,
        log=lambda *a: None,
    )
    generate_range_groundtruth(x, q, str(tmp_path / "full"), **kw)
    cuts = [0, 1000, 1700, 2500]
    shards = []
    for i in range(3):
        d = str(tmp_path / f"shard{i}")
        generate_range_groundtruth(
            x, q, d, row_range=(cuts[i], cuts[i + 1]), **kw
        )
        shards.append(d)
    meta = merge_range_groundtruth(shards[::-1], str(tmp_path / "merged"))
    assert meta["shards"] == [[0, 1000], [1000, 1700], [1700, 2500]]
    for f in sorted(os.listdir(tmp_path / "full")):
        if f.endswith(".json"):
            continue
        a = (tmp_path / "full" / f).read_bytes()
        assert a == (tmp_path / "merged" / f).read_bytes(), f
    with pytest.raises(ValueError):
        merge_range_groundtruth(shards[:2], str(tmp_path / "bad"))
    with pytest.raises(ValueError):
        generate_range_groundtruth(
            x,
            q,
            str(tmp_path / "x"),
            row_range=(0, 10),
            radii_from_k={"k": 5},
            metric="inner_product",
        )
