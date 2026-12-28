#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import sys

import numpy as np
import pytest
import yaml

from cuvs_bench.generate_groundtruth import __main__ as gt


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.setattr(gt, "gpu_system", False)
    root = tmp_path / "vectors"
    root.mkdir()
    gt.write_bin(
        root / "base.fbin", np.array([[1, 0], [0, 2], [4, 4]], np.float32)
    )
    gt.write_bin(root / "query.fbin", np.array([[1, 2]], np.float32))
    entry = {
        "name": "sample",
        "base_file": "vectors/base.fbin",
        "query_file": "vectors/query.fbin",
        "groundtruth_neighbors_file": "results/sample.ibin",
        "groundtruth_distances_file": "results/scores.fbin",
        "distance": "inner_product",
        "dims": 2,
        "subset_size": 2,
    }
    path = tmp_path / "datasets.yaml"
    path.write_text(yaml.safe_dump([{"name": "other"}, entry]))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "generate_groundtruth",
            "--dataset-configuration",
            str(path),
            "--dataset",
            "sample",
            "--dataset-path",
            str(tmp_path),
            "-k",
            "2",
        ],
    )
    return path


def test_configured_groundtruth(config):
    gt.main()
    results = config.parent / "results"
    np.testing.assert_array_equal(
        gt.memmap_bin_file(results / "sample.ibin", None), [[1, 0]]
    )
    np.testing.assert_array_equal(
        gt.memmap_bin_file(results / "scores.fbin", None), [[4, 1]]
    )


def test_config_overrides(config, monkeypatch):
    config.write_text(config.read_text().replace("inner_product", "euclidean"))
    output = config.parent / "override"
    monkeypatch.setattr(
        sys,
        "argv",
        sys.argv
        + [
            "--rows",
            "3",
            "--output",
            str(output),
            "--metric",
            "inner_product",
        ],
    )
    gt.main()
    np.testing.assert_array_equal(
        gt.memmap_bin_file(output / "groundtruth.neighbors.ibin", None),
        [[2, 1]],
    )
    assert not (config.parent / "results").exists()


def test_config_euclidean(config, monkeypatch):
    config.write_text(config.read_text().replace("inner_product", "euclidean"))

    def search(dataset, queries, k, metric):
        assert metric == "sqeuclidean"
        return np.array([[2, 4]]), np.array([[1, 0]])

    monkeypatch.setattr(gt, "calc_truth", search)
    gt.main()


@pytest.mark.parametrize(
    "contents", ["[]", "name: sample", "- name: sample", "["]
)
def test_bad_config(config, contents):
    config.write_text(contents)
    with pytest.raises(SystemExit, match="2"):
        gt.main()


@pytest.mark.parametrize(
    "key, value",
    [
        ("dims", 3),
        ("subset_size", -1),
        ("groundtruth_neighbors_file", "vectors/base.fbin"),
        ("groundtruth_distances_file", "results/sample.ibin"),
    ],
)
def test_invalid_dataset(config, key, value):
    entries = yaml.safe_load(config.read_text())
    entries[1][key] = value
    config.write_text(yaml.safe_dump(entries))
    with pytest.raises(SystemExit, match="2"):
        gt.main()
    assert not (config.parent / "results/sample.ibin").exists()
    assert (config.parent / "vectors/base.fbin").stat().st_size == 32


@pytest.mark.parametrize(
    "target", ["base_file", "query_file", "groundtruth_distances_file"]
)
def test_generated_queries_collision(config, monkeypatch, target):
    entries = yaml.safe_load(config.read_text())
    entries[1][target] = "results/queries.fbin"
    config.write_text(yaml.safe_dump(entries))
    path = config.parent / "results/queries.fbin"
    path.parent.mkdir()
    original = (config.parent / "vectors/base.fbin").read_bytes()
    path.write_bytes(original)
    monkeypatch.setattr(
        sys,
        "argv",
        sys.argv
        + [
            "--queries",
            "random",
            "--n_queries",
            "3",
            "--output",
            str(path.parent),
        ],
    )
    with pytest.raises(SystemExit, match="2"):
        gt.main()
    assert path.read_bytes() == original


@pytest.mark.parametrize(
    "key, value",
    [
        ("groundtruth_neighbors_file", "results/sample.u64bin"),
        ("groundtruth_distances_file", "results/scores.ibin"),
    ],
)
def test_output_type_mismatch(config, key, value):
    entries = yaml.safe_load(config.read_text())
    entries[1][key] = value
    config.write_text(yaml.safe_dump(entries))
    with pytest.raises(SystemExit, match="2"):
        gt.main()
    assert not (config.parent / value).exists()


def test_generated_queries(config, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        sys.argv + ["--queries", "random-choice", "--n_queries", "1"],
    )
    monkeypatch.setattr(
        sys, "argv", sys.argv + ["--output", str(config.parent / "results")]
    )
    gt.main()
    results = config.parent / "results"
    queries = gt.memmap_bin_file(results / "queries.fbin", None)
    indices = gt.memmap_bin_file(results / "groundtruth.neighbors.ibin", None)
    base = gt.memmap_bin_file(config.parent / "vectors/base.fbin", None)
    np.testing.assert_array_equal(queries, base[indices[:, 0]])


@pytest.mark.parametrize("override", [None, 2, 3])
def test_benchmark_subset(config, monkeypatch, override):
    import json

    from cuvs_bench.backends import CppGoogleBenchmarkBackend
    from cuvs_bench.orchestrator.config_loaders import IndexConfig
    from cuvs_bench.orchestrator.orchestrator import BenchmarkOrchestrator

    runner = BenchmarkOrchestrator()
    loader = runner.config_loader
    monkeypatch.setattr(loader, "_discover_algo_groups", lambda *a, **kw: [])
    resolved, _ = loader.load(
        "sample",
        str(config.parent),
        dataset_configuration=str(config),
        subset_size=override,
    )
    dataset = runner._create_dataset(resolved)
    backend = CppGoogleBenchmarkBackend(
        {"executable_path": sys.executable, "data_prefix": str(config.parent)}
    )
    indexes = [
        IndexConfig(
            name="test",
            algo="test",
            file="idx",
            build_param={},
            search_params=[{}],
        )
    ]
    configs = []
    dump = json.dump

    def capture(obj, stream, **kwargs):
        configs.append(obj["dataset"])
        dump(obj, stream, **kwargs)

    monkeypatch.setattr(json, "dump", capture)
    backend.build(dataset, indexes, dry_run=True)
    backend.search(dataset, indexes, k=2, dry_run=True)
    assert "groundtruth_neighbors_file" not in configs[0]
    if override == 3:
        assert dataset.groundtruth_distances_file is None
        assert dataset.groundtruth_neighbors_file is None
        # The third vector wins for this query, so the old IDs are stale.
        assert "groundtruth_neighbors_file" not in configs[1]
    else:
        assert dataset.groundtruth_distances_file.endswith("scores.fbin")
        assert configs[1]["groundtruth_neighbors_file"].endswith("sample.ibin")
    assert [c.get("subset_size") for c in configs] == [override or 2] * 2


def test_override_requires_output(config, monkeypatch):
    monkeypatch.setattr(sys, "argv", sys.argv + ["--rows", "3"])
    with pytest.raises(SystemExit, match="2"):
        gt.main()
    assert not (config.parent / "results/sample.ibin").exists()


def test_failed_distance_write(config, monkeypatch):
    path = config.parent / "results/sample.ibin"
    path.parent.mkdir()
    path.write_bytes(b"original")

    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr(gt, "write_bin", fail)
    with pytest.raises(OSError, match="disk full"):
        gt.main()
    assert path.read_bytes() == b"original"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permission bits")
def test_preserve_output_permissions(config):
    results = config.parent / "results"
    results.mkdir()
    paths = [results / "sample.ibin", results / "scores.fbin"]
    for path in paths:
        path.touch(mode=0o600)
    before = [path.stat().st_ino for path in paths]
    gt.main()
    assert [path.stat().st_ino for path in paths] == before
    for path in paths:
        assert path.stat().st_mode & 0o777 == 0o600


def test_cpp_u64_neighbors_only_matter_for_search(config):
    from cuvs_bench.backends import CppGoogleBenchmarkBackend
    from cuvs_bench.orchestrator.config_loaders import IndexConfig
    from cuvs_bench.orchestrator.orchestrator import BenchmarkOrchestrator

    runner = BenchmarkOrchestrator()
    entry = yaml.safe_load(config.read_text())[1]
    entry["groundtruth_neighbors_file"] = "results/sample.u64bin"
    dataset = runner._create_dataset(
        runner.config_loader.build_dataset_config(entry, str(config.parent))
    )
    backend = CppGoogleBenchmarkBackend(
        {"executable_path": sys.executable, "data_prefix": str(config.parent)}
    )
    index = IndexConfig("test", "test", {}, [{}], "idx")
    backend.build(dataset, [index], dry_run=True)
    with pytest.raises(ValueError, match="u64bin"):
        backend.search(dataset, [index], k=2, dry_run=True)


def test_independent_subset_distances(config):
    entry = yaml.safe_load(config.read_text())[1]
    del entry["groundtruth_distances_file"]
    results = config.parent / "results"
    for name, size in [("small", 2), ("large", 3)]:
        entry["groundtruth_neighbors_file"] = f"results/{name}.ibin"
        entry["subset_size"] = size
        config.write_text(yaml.safe_dump([entry]))
        gt.main()
    for name, expected in [("small", [4, 1]), ("large", [12, 4])]:
        np.testing.assert_array_equal(
            gt.memmap_bin_file(results / f"{name}.ibin.distances.fbin", None),
            [expected],
        )


def test_linked_output(config):
    results = config.parent / "results"
    results.mkdir()
    old = results / "original.ibin"
    old.write_bytes(b"original")
    (results / "sample.ibin").hardlink_to(old)
    with pytest.raises(SystemExit, match="2"):
        gt.main()
    assert old.read_bytes() == b"original"
    assert not (results / "scores.fbin").exists()


def test_default_distance_file(config):
    entry = yaml.safe_load(config.read_text())[1]
    del entry["groundtruth_distances_file"]
    entry["groundtruth_neighbors_file"] = "results/groundtruth.neighbors.ibin"
    config.write_text(yaml.safe_dump([entry]))
    gt.main()
    path = config.parent / "results/groundtruth.distances.fbin"
    np.testing.assert_array_equal(gt.memmap_bin_file(path, None), [[4, 1]])


def test_column_subset_keeps_row_boundaries(config, monkeypatch):
    query = config.parent / "one.fbin"
    gt.write_bin(query, np.array([[1]], np.float32))
    output = config.parent / "subset"
    monkeypatch.setattr(
        sys,
        "argv",
        sys.argv
        + [
            "--rows",
            "3",
            "--cols",
            "1",
            "--queries",
            str(query),
            "--output",
            str(output),
        ],
    )
    gt.main()
    np.testing.assert_array_equal(
        gt.memmap_bin_file(output / "groundtruth.neighbors.ibin", None),
        [[2, 0]],
    )
    np.testing.assert_array_equal(
        gt.memmap_bin_file(output / "groundtruth.distances.fbin", None),
        [[4, 1]],
    )


@pytest.mark.parametrize("cols", [0, 1, 3])
def test_column_bounds_and_query_width(config, monkeypatch, cols):
    output = config.parent / "subset"
    monkeypatch.setattr(
        sys, "argv", sys.argv + ["--cols", str(cols), "--output", str(output)]
    )
    with pytest.raises(SystemExit, match="2"):
        gt.main()
    assert not (output / "groundtruth.neighbors.ibin").exists()


@pytest.mark.parametrize("use_env", [False, True])
def test_shared_dataset_root(config, monkeypatch, use_env):
    from argparse import ArgumentParser, Namespace
    from pathlib import Path

    from cuvs_bench.run.__main__ import main

    monkeypatch.delenv("RAPIDS_DATASET_ROOT_DIR", raising=False)
    if use_env:
        monkeypatch.setenv("RAPIDS_DATASET_ROOT_DIR", str(config.parent))
    option = next(p for p in main.params if p.name == "dataset_path")
    root = Path(option.default())
    args = Namespace(
        dataset="sample",
        dataset_configuration=config,
        dataset_path=None,
        queries=None,
        output=None,
        rows=None,
        cols=None,
        dtype=None,
        metric=None,
    )
    gt.apply_dataset_configuration(args, ArgumentParser())
    assert Path(args.dataset) == root / "vectors/base.fbin"
    assert Path(args.neighbors) == root / "results/sample.ibin"
