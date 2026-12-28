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
