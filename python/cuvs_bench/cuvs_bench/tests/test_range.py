#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""Tests of the range-search ground truth format, metrics and generator."""

import os
import sys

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


def test_range_dataset_yaml_is_relative_to_the_dataset_path(
    tmp_path, monkeypatch
):
    """range_dataset.yaml's paths are relative to --dataset-path."""
    from cuvs_bench.generate_groundtruth.__main__ import main

    ds = tmp_path / "data" / "toy"
    ds.mkdir(parents=True)
    x = np.random.default_rng(1).standard_normal((300, 8)).astype(np.float32)
    write_bin(str(ds / "base.fbin"), x)
    write_bin(str(ds / "queries.fbin"), x[:40])
    argv = ["generate_groundtruth", str(ds / "base.fbin"), "--range-radii=r=9"]
    argv += [f"--queries={ds / 'queries.fbin'}"]
    shards = [str(tmp_path / "shard0"), str(tmp_path / "shard1")]
    for rows, shard in zip(("0:100", "100:300"), shards):
        args = [f"--row-range={rows}", f"--output={shard}"]
        monkeypatch.setattr(sys, "argv", argv + args)
        main()
    # Default: the parent of the dataset file's directory, and with
    # --range-merge the parent of the output directory's parent.
    for extra, out, root in (
        ([], ds / "range", tmp_path / "data"),
        ([f"--dataset-path={tmp_path}"], ds / "range", tmp_path),
        (["--range-merge", *shards], tmp_path / "merged" / "range", tmp_path),
    ):
        monkeypatch.setattr(sys, "argv", argv + extra + [f"--output={out}"])
        main()
        text = (out / "range_dataset.yaml").read_text()
        conf = yaml.safe_load("x:\n" + text)["x"]["range"]
        files = [conf["query_file"], conf["tune_query_file"]]
        files += [r["groundtruth_file"] for r in conf["radii"]]
        for f in files:
            assert (root / f).parent == out and (root / f).exists()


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


def test_bitplane_scan_kernel_pairs():
    """The constraint keeps each non-zero scan group size with its kernel."""
    from cuvs_bench.config.algos.constraints import (
        cuvs_ivf_rabitq_bitplane_search as valid,
    )

    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "config",
        "algos",
        "cuvs_ivf_rabitq_bitplane.yaml",
    )
    with open(path) as f:
        conf = yaml.safe_load(f)
    assert conf["constraints"]["search"].endswith(valid.__name__)
    search = conf["groups"]["range"]["search"]
    pairs = {
        (k, g)
        for k in search["kernel"]
        for g in search["scan_group_size"]
        if valid({"kernel": k, "scan_group_size": g}, {}, 10, 1)
    }
    assert pairs == {("auto", 0), ("mma", 0), ("mma", 16), ("mma", 32)}
    assert valid({"kernel": "mma"}, {}, 10, 1)  # the library chooses
    assert valid({"kernel": "dp4a", "scan_group_size": 0}, {}, 10, 1)
    assert valid({"kernel": "dp4a", "scan_group_size": 8}, {}, 10, 1)
    assert not valid({"kernel": "dp4a", "scan_group_size": 16}, {}, 10, 1)
    assert not valid({"kernel": "auto", "scan_group_size": 16}, {}, 10, 1)


def test_bitplane_exact_regroup_grid():
    """`exact_regroup: true` is kept only where the regroup applies."""
    from cuvs_bench.backends._utils import expand_param_grid
    from cuvs_bench.config.algos.constraints import (
        cuvs_ivf_rabitq_bitplane_search as valid,
    )

    search = _bitplane_groups()["range"]["search"]
    assert search["exact_regroup"] == [False, True]
    # `true` is kept only where the regroup applies: no CUDA graph and
    # batches of at least 64 queries; `false` everywhere.
    for batch in (1, 64):
        kept = [
            c for c in expand_param_grid(search) if valid(c, {}, 10, batch)
        ]
        on = [c for c in kept if c["exact_regroup"]]
        off = [c for c in kept if not c["exact_regroup"]]
        assert off and not [c for c in on if c["cuda_graph"]]
        assert len(on) == (0 if batch == 1 else len(off) // 2)
    assert valid({"exact_regroup": True}, {}, 10, 64)
    assert valid({"exact_regroup": True, "max_batch": 128}, {}, 10, 1000)
    for other in (
        {"rows": "host"},
        {"rows": "file", "cache": "cold"},
        {"max_k": 10},
        {"cuda_graph": True},
        {"max_batch": 16},
    ):
        assert not valid({"exact_regroup": True, **other}, {}, 10, 64), other
        assert valid({"exact_regroup": False, **other}, {}, 10, 64), other
    assert not valid({"exact_regroup": True}, {}, 10, 63)


def test_bitplane_file_row_protocol():
    """File-reading groups state a cache protocol; `direct` has no warm."""
    from cuvs_bench.backends._utils import expand_param_grid
    from cuvs_bench.config.algos.constraints import (
        cuvs_ivf_rabitq_bitplane_search as valid,
    )

    groups = _bitplane_groups()
    # Every packaged group that reads the base file states its page-cache
    # protocol; `direct` (O_DIRECT) has no warm variant.
    for name, group in groups.items():
        if "file" in group["search"].get("rows", []):
            assert group["search"].get("cache"), name
    combos = [
        (c["io_mode"], c["cache"])
        for c in expand_param_grid(groups["range_file"]["search"])
        if valid(c, {}, 10, 1)
    ]
    assert combos == [
        ("buffered", "cold"),
        ("buffered", "warm"),
        ("direct", "cold"),
    ]


def _bitplane_groups():
    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "config",
        "algos",
        "cuvs_ivf_rabitq_bitplane.yaml",
    )
    with open(path) as f:
        return yaml.safe_load(f)["groups"]


def test_bitplane_refine_records():
    """Packaged `refine_records` values are the library's layout names."""
    groups = _bitplane_groups()
    # The build key's values are the library's record_layout names (the C++
    # parser rejects any other); `range_records` sweeps both.
    for name, group in groups.items():
        for v in group["build"].get("refine_records", []):
            assert v in ("aligned", "packed"), name
    build = groups["range_records"]["build"]
    assert build["refine_records"] == ["aligned", "packed"]
    assert build["device_levels"] == [1]


def test_bitplane_row_order():
    """`row_order: index` needs `rows: file` and a build that writes it."""
    from cuvs_bench.backends._utils import expand_param_grid
    from cuvs_bench.config.algos.constraints import (
        cuvs_ivf_rabitq_bitplane_search as valid,
    )

    groups = _bitplane_groups()
    # `row_order: index` reads the build's index-ordered file: only with
    # `rows: file` and a build that writes one (`row_file_path`, with or
    # without `reorder`), one file per build and none with shards.
    for name, group in groups.items():
        build, search = group["build"], group["search"]
        orders = search.get("row_order", [])
        assert set(orders) <= {"dataset", "index"}, name
        if "index" in orders:
            assert search.get("rows") == ["file"], name
            assert build.get("row_file_path"), name
        if any(build.get("reorder", [])):
            assert build.get("row_file_path"), name
        if "row_file_path" in build:
            assert len(expand_param_grid(build)) == 1, name
            assert "shards" not in build, name
    # One index, both orders, each with the file-row protocol.
    combos = [
        (c["row_order"], c["io_mode"], c["cache"])
        for c in expand_param_grid(groups["range_file_order"]["search"])
        if valid(c, {}, 10, 1)
    ]
    assert combos == [
        (order, io_mode, cache)
        for order in ("dataset", "index")
        for io_mode, cache in (
            ("buffered", "cold"),
            ("buffered", "warm"),
            ("direct", "cold"),
        )
    ]


def test_bitplane_level_file():
    """`host_levels` below the refine levels needs the build's level file."""
    from cuvs_bench.backends._utils import expand_param_grid
    from cuvs_bench.config.algos.constraints import (
        cuvs_ivf_rabitq_bitplane_search as valid,
    )

    groups = _bitplane_groups()
    # `host_levels` below the refine levels past device_levels reads the
    # build's level file, which holds the levels past device_levels: one file
    # per build, none with shards.
    for name, group in groups.items():
        build, search = group["build"], group["search"]
        assert "levels" not in search, name
        if "host_levels" in search:
            assert build.get("level_file_path"), name
        if "level_file_path" in build:
            assert len(expand_param_grid(build)) == 1, name
            assert "shards" not in build, name
            assert min(build["device_levels"]) >= 1, name
    # The refine levels all pinned; level 1 pinned with level 2 on the file;
    # all on the file. The file read through the page cache cold and warm, and
    # with O_DIRECT (no warm run); each uncapped and at max_k 100.
    build = expand_param_grid(groups["range_levels_file"]["build"])[0]
    kept = [
        (c["host_levels"], c["levels_io_mode"], c["cache"])
        for c in expand_param_grid(groups["range_levels_file"]["search"])
        if valid(c, build, 10, 1)
    ]
    assert sorted(set(kept)) == [
        (0, "buffered", "cold"),
        (0, "buffered", "warm"),
        (0, "direct", "cold"),
        (1, "buffered", "cold"),
        (1, "buffered", "warm"),
        (1, "direct", "cold"),
        (2, "buffered", "cold"),
    ]
    assert len(kept) == 21
    # The refine levels past device_levels come from the build: `level_bits`,
    # else 2-bit levels of `bits_per_dim`; none with every level in GPU memory.
    on_file = {"host_levels": 2, "levels_io_mode": "direct"}
    assert valid(on_file, {"level_bits": "1,1,2,2", "device_levels": 1}, 10, 1)
    assert valid(
        on_file, {"level_bits": [1, 1, 2, 2], "device_levels": 1}, 10, 1
    )
    assert valid(on_file, {"bits_per_dim": 8, "device_levels": 1}, 10, 1)
    for build in (
        {"level_bits": "1,3,2", "device_levels": 1},
        {"bits_per_dim": 6, "device_levels": 1},
        {"level_bits": "1,1,2,2", "device_levels": 0},
        {},
    ):
        assert not valid(on_file, build, 10, 1), build


def test_bitplane_build_files_are_not_base_files():
    """Packaged build-written file names are unique and not base files."""
    # The names are relative to the base file's directory.
    path = os.path.join(
        os.path.dirname(__file__), "..", "config", "datasets", "datasets.yaml"
    )
    with open(path) as f:
        bases = {os.path.basename(d["base_file"]) for d in yaml.safe_load(f)}
    names = [
        v
        for group in _bitplane_groups().values()
        for key in ("row_file_path", "level_file_path")
        for v in group["build"].get(key, [])
    ]
    assert names and not set(names) & bases
    assert len(names) == len(set(names))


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


def test_open_loop_cli_validation():
    """The CLI rejects incomplete or invalid open-loop options."""
    from click.testing import CliRunner

    from cuvs_bench.run.__main__ import main

    args = [
        "--dataset",
        "ds",
        "--dataset-path",
        "/nonexistent",
        "-k",
        "10",
        "-bs",
        "1",
        "--algorithms",
        "a",
        "--groups",
        "g",
        "--search",
        "--search-mode",
        "open_loop",
    ]
    res = CliRunner().invoke(main, args + ["--range-radius", "r10"])
    assert res.exit_code != 0 and "--arrival-rate" in res.output
    res = CliRunner().invoke(main, args + ["--arrival-rate", "300"])
    assert res.exit_code != 0 and "--range-radius" in res.output
    ok = args + ["--range-radius", "r10"]
    for bad in (
        ["--arrival-rate", "0"],
        ["--arrival-rate", "-5"],
        ["--arrival-rate", "300", "--duration", "0"],
        ["--arrival-rate", "300", "--warmup", "-1"],
        [
            "--arrival-rate",
            "1e9",
            "--duration",
            "10",
        ],  # more than 2^24 arrivals
    ):
        res = CliRunner().invoke(main, ok + bad)
        assert res.exit_code != 0, bad
    # The open-loop options are rejected outside the open-loop mode.
    latency = [a if a != "open_loop" else "latency" for a in args]
    res = CliRunner().invoke(main, latency + ["--duration", "5"])
    assert res.exit_code != 0 and "open_loop mode only" in res.output


def test_open_loop_result_names_and_command(tmp_path, capsys):
    """Open-loop runs get their own result names and command flags."""
    from cuvs_bench.backends import CppGoogleBenchmarkBackend
    from cuvs_bench.orchestrator.config_loaders import (
        IndexConfig,
        range_result_key,
    )

    open_loop = {
        "arrival_rate": 300.0,
        "duration": 5.0,
        "warmup": 1.0,
        "seed": 3,
        "servers": 2,
    }
    assert range_result_key("r10") == "r10"
    assert range_result_key("r10", open_loop) == "r10-open300x2"
    assert range_result_key(None, open_loop) is None

    exe = tmp_path / "bench"
    exe.write_text("")
    exe.chmod(0o755)

    def command(mode, extra):
        backend = CppGoogleBenchmarkBackend(
            {
                "name": "b",
                "executable_path": str(exe),
                "data_prefix": str(tmp_path),
                "dataset": "ds",
                "output_filename": ("a,g", "a,g,r10,bs128"),
                "range_radius": "r10",
                **extra,
            }
        )
        from cuvs_bench.backends.base import Dataset

        dataset = Dataset(
            name="ds",
            training_vectors=np.empty((0, 0)),
            query_vectors=np.empty((0, 0)),
            base_file="ds/base.fbin",
            query_file="ds/query.fbin",
        )
        index = IndexConfig(
            name="a.x",
            algo="a",
            build_param={},
            search_params=[{}],
            file=str(tmp_path / "ds" / "index" / "a.x"),
        )
        backend.search(
            dataset=dataset,
            indexes=[index],
            k=10,
            batch_size=128,
            mode=mode,
            dry_run=True,
        )
        out = capsys.readouterr().out
        return next(line for line in out.splitlines() if str(exe) in line)

    cmd = command("open_loop", {"open_loop": open_loop})
    for flag in (
        "--mode=open_loop",
        "--arrival_rate=300.0",
        "--duration=5.0",
        "--warmup=1.0",
        "--seed=3",
    ):
        assert flag in cmd.split(), (flag, cmd)
    assert "--benchmark_min_warmup_time" not in cmd  # the experiment runs once
    cmd = command("latency", {})
    assert any(
        f.startswith("--benchmark_min_warmup_time=") for f in cmd.split()
    )
    assert "--arrival_rate" not in cmd
    assert "--range_query_log" not in cmd
    # The per-query quality log is a flag; a stale log is removed first.
    stale = (
        tmp_path / "ds" / "result" / "search" / "a,g,r10,bs128.queries.jsonl"
    )
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_text("old\n")
    cmd = command("latency", {"range_query_log": True})
    assert f"--range_query_log={stale}" in cmd.split()
    assert not stale.exists()


def test_open_loop_results_export_raw_only(tmp_path):
    """Open-loop results without quality counters export raw only."""
    import json

    from cuvs_bench.run.data_export import convert_json_to_csv_search

    search = tmp_path / "ds" / "result" / "search"
    search.mkdir(parents=True)
    bench = {
        "name": "cuvs_ivf_flat_range.x/process_time/real_time",
        "real_time": 5000.0,
        "items_per_second": 299.0,
        "open_loop_offered_qps": 300.0,
        "open_loop_achieved_qps": 299.0,
        "open_loop_overloaded": 0.0,
        "Latency": 0.001,
        "Latency_p99": 0.002,
    }
    stem = "cuvs_ivf_flat,range,r10-open300x2,bs128"
    (search / f"{stem}.json").write_text(json.dumps({"benchmarks": [bench]}))
    convert_json_to_csv_search("ds", str(tmp_path))
    files = sorted(p.name for p in search.iterdir())
    assert f"{stem},raw.csv" in files
    # No quality counters: no Pareto frontiers.
    assert not [
        f for f in files if f.endswith(("throughput.csv", "_share.csv"))
    ]


def test_cap_grid_from_the_tuning_median(tmp_path):
    """`median_x<N>` caps resolve to k; no-op and repeated caps drop."""
    from cuvs_bench._range_format import write_range_groundtruth
    from cuvs_bench.config.algos.constraints import (
        cuvs_ivf_rabitq_bitplane_search as valid,
    )
    from cuvs_bench.orchestrator.cap_grid import answer_sizes, resolve_cap_grid

    def gt(path, sizes, inside):
        # Every query gets `inside` pairs within the radius 1.0 (L2) and the
        # rest at 2.0 (only within the larger tuning radius).
        rows = [
            np.array([1.0] * inside[q] + [2.0] * (sizes[q] - inside[q]))
            for q in range(len(sizes))
        ]
        offsets = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
        ids = np.concatenate([np.arange(len(r)) for r in rows]).astype(
            np.int64
        )
        write_range_groundtruth(
            path,
            offsets.astype(np.int64),
            ids,
            np.concatenate(rows).astype(np.float32),
        )

    tune, test = str(tmp_path / "tune.bin"), str(tmp_path / "test.bin")
    gt(tune, [10, 10, 10, 10, 10], [2, 4, 4, 6, 9])  # median 4 at radius 1
    gt(test, [30, 3], [30, 3])  # largest answer 30
    assert answer_sizes(tune, 1.0, False).tolist() == [2, 4, 4, 6, 9]
    assert answer_sizes(tune, 2.5, False).tolist() == [10] * 5
    range_conf = {
        "tune_groundtruth_file": tune,
        "radii": [{"name": "r", "radius": 1.0, "groundtruth_file": test}],
    }
    combos = [
        {"max_k": v, "exact_totals": e}
        for v in [0, "median_x1", "median_x10", "median_x100"]
        for e in (False, True)
    ]
    out, record = resolve_cap_grid(
        combos, range_conf, "r", False, record_dir=str(tmp_path)
    )
    # x1 -> 4, x10 -> 40 > 30 and x100 -> 400 are dropped.
    assert (
        record["tune_median_answer"] == 4 and record["test_max_answer"] == 30
    )
    assert record["values"] == {
        "median_x1": 4,
        "median_x10": 40,
        "median_x100": 400,
    }
    assert len(record["dropped"]) == 4
    assert [(c["max_k"], c["exact_totals"]) for c in out] == [
        (0, False),
        (0, True),
        (4, False),
        (4, True),
    ]
    assert (
        out[2]["max_k_median_multiple"] == 1
        and out[2]["tune_median_answer"] == 4
    )
    # exact_totals applies to a cap only.
    assert [valid(c, {}, 10, 1) for c in out] == [True, False, True, True]
    assert (tmp_path / "cap_grid,r.json").exists()
    # The top-k path's topk resolves the same way; no symbolic value: unchanged.
    out, _ = resolve_cap_grid([{"topk": "median_x1"}], range_conf, "r", False)
    assert out[0]["topk"] == 4
    same, record = resolve_cap_grid([{"topk": 10}], None, None, False)
    assert same == [{"topk": 10}] and record is None
    # A repeated k (tiny medians round up to 1) runs once.
    gt(tune, [10] * 3, [0, 0, 1])  # median 0 -> k = 1 for every multiple
    out, record = resolve_cap_grid(
        [{"max_k": "median_x1"}, {"max_k": "median_x10"}],
        range_conf,
        "r",
        False,
    )
    assert [c["max_k"] for c in out] == [1] and len(record["dropped"]) == 1


def test_range_select_grid():
    """`select: best` is kept only with a cap (`max_k` > 0)."""
    from cuvs_bench.backends._utils import expand_param_grid
    from cuvs_bench.config.algos import constraints

    root = os.path.join(os.path.dirname(__file__), "..", "config", "algos")
    for algo, check, n_any, n_best in [
        ("cuvs_ivf_flat", constraints.cuvs_ivf_flat_search, 4, 3),
        # bit-plane: 0, and 3 caps x 2 exact_totals, per select
        (
            "cuvs_ivf_rabitq_bitplane",
            constraints.cuvs_ivf_rabitq_bitplane_search,
            7,
            6,
        ),
    ]:
        with open(os.path.join(root, f"{algo}.yaml")) as f:
            conf = yaml.safe_load(f)
        assert conf["constraints"]["search"].endswith(check.__name__)
        kept = [
            c
            for c in expand_param_grid(conf["groups"]["range_cap"]["search"])
            if check(c, {}, 10, 1)
        ]
        # `best` without a cap would only sort the uncapped answer: dropped.
        assert sum(c["select"] == "any" for c in kept) == n_any, algo
        assert sum(c["select"] == "best" for c in kept) == n_best, algo
        assert not [
            c for c in kept if c["select"] == "best" and not c["max_k"]
        ]
    assert constraints.cuvs_ivf_flat_search({"nprobe": 10}, {}, 10, 1)


def test_ivf_flat_constraint_keeps_top_k_grids():
    """The IVF-Flat search constraint leaves every other group unchanged."""
    from cuvs_bench.backends._utils import expand_param_grid
    from cuvs_bench.config.algos.constraints import cuvs_ivf_flat_search

    path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "config",
        "algos",
        "cuvs_ivf_flat.yaml",
    )
    with open(path) as f:
        groups = yaml.safe_load(f)["groups"]
    # The search constraint (for `select` in `range_cap`) keeps every
    # configuration of every other group: the top-k groups (`base`, `test`)
    # and the other range groups expand exactly as without it.
    others = [g for g in groups if "select" not in groups[g].get("search", {})]
    assert {"base", "test"} <= set(others) and "range_cap" not in others
    for name in others:
        for build in expand_param_grid(groups[name].get("build", {})):
            search = expand_param_grid(groups[name].get("search", {}))
            for k, batch_size in [(10, 1), (100, 10000)]:
                kept = [
                    c
                    for c in search
                    if cuvs_ivf_flat_search(c, build, k, batch_size)
                ]
                assert kept == search, name


def test_cagra_range_topk_itopk():
    """Range top-k raises CAGRA's itopk to topk only when it must."""
    from cuvs_bench.config.algos.constraints import cuvs_cagra_search
    from cuvs_bench.orchestrator.config_loaders import range_topk_itopk

    combos = [{"topk": 10}, {"topk": 1000}, {"topk": 1000, "itopk": 256}]
    out = range_topk_itopk("cuvs_cagra", combos)
    # Raised only above the default internal top-k and only without itopk.
    assert out == [
        {"topk": 10},
        {"topk": 1000, "itopk": 1000},
        {"topk": 1000, "itopk": 256},
    ]
    assert [cuvs_cagra_search(c, {}, 10, 1) for c in out] == [
        True,
        True,
        False,
    ]
    assert combos[1] == {"topk": 1000}
    assert range_topk_itopk("cuvs_ivf_pq", combos) is combos
