#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import csv
import json
import os
import stat
import sys

import numpy as np
import pytest
import yaml
from click.testing import CliRunner
from cuvs_bench.orchestrator.config_loaders import CppGBenchConfigLoader
from cuvs_bench.run.data_export import convert_json_to_csv_build
from cuvs_bench.run_cluster.__main__ import main
from cuvs_bench.run_cluster.run_cluster import cluster_name, prepare_conf

EXECUTABLE = "CUVS_KMEANS_CLUSTER_BENCH"


@pytest.fixture
def gpu_present(monkeypatch):
    monkeypatch.setattr(
        CppGBenchConfigLoader, "gpu_present", property(lambda self: True)
    )


@pytest.fixture
def dataset_dir(tmp_path):
    """A tiny blobs dataset plus a datasets.yaml pointing at it."""
    rng = np.random.default_rng(0)
    centers = rng.uniform(-10, 10, (8, 16)).astype(np.float32)
    data = centers[rng.integers(0, 8, 2000)] + rng.standard_normal(
        (2000, 16), dtype=np.float32
    )
    os.makedirs(tmp_path / "blobs")
    with open(tmp_path / "blobs" / "base.fbin", "wb") as f:
        np.array(data.shape, dtype=np.uint32).tofile(f)
        data.astype(np.float32).tofile(f)
    with open(tmp_path / "datasets.yaml", "w") as f:
        yaml.safe_dump([{"name": "blobs", "base_file": "blobs/base.fbin"}], f)
    return tmp_path


def _fake_executable(directory, exit_code=0, case_error=False):
    """A stand-in for the C++ binary that writes canned gbench output."""
    path = os.path.join(directory, EXECUTABLE)
    script = f"""#!{sys.executable}
import json, sys
args = dict(a.split("=", 1) for a in sys.argv[1:-1] if "=" in a)
conf = json.load(open(sys.argv[-1]))
benchmarks = [
    {{"name": c["name"] + "/process_time/real_time", "run_type": "iteration",
      "iterations": 3, "real_time": 1.5, "cpu_time": 1.6, "time_unit": "ms",
      "inertia": 42.0, **c["param"]}}
    for c in conf["clustering"]
]
if {case_error!r}:
    benchmarks[0].update(error_occurred=True, error_message="fit failed")
json.dump({{"context": {{"dataset": conf["dataset"]["name"]}},
           "benchmarks": benchmarks}}, open(args["--benchmark_out"], "w"))
sys.exit({exit_code})
"""
    with open(path, "w") as f:
        f.write(script)
    os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
    return directory


def test_cluster_name():
    params = {"n_clusters": 16, "max_iter": 20}
    assert (
        cluster_name("cuvs_kmeans", "base", params)
        == "cuvs_kmeans.n_clusters16.max_iter20"
    )
    assert (
        cluster_name("cuvs_kmeans", "test", params)
        == "cuvs_kmeans_test.n_clusters16.max_iter20"
    )


def test_prepare_conf():
    dataset_conf = {
        "name": "d",
        "base_file": "d/base.u8bin",
        "subset_size": 1000,
    }
    group_conf = {"fit": {"n_clusters": [16, 32], "n_iters": [10]}}
    conf = prepare_conf(
        dataset_conf, "cuvs_kmeans_balanced", "base", group_conf
    )
    assert conf["dataset"] == {
        "name": "d",
        "base_file": "d/base.u8bin",
        "dtype": "uint8",
        "subset_size": 1000,
    }
    assert [c["param"] for c in conf["clustering"]] == [
        {"n_clusters": 16, "n_iters": 10},
        {"n_clusters": 32, "n_iters": 10},
    ]
    assert {c["algo"] for c in conf["clustering"]} == {"cuvs_kmeans_balanced"}

    # An explicit subset size overrides the dataset's.
    conf = prepare_conf(dataset_conf, "a", "base", group_conf, 10)
    assert conf["dataset"]["subset_size"] == 10

    # Data types the C++ benchmark cannot read are rejected up front.
    with pytest.raises(ValueError, match="supports float32"):
        prepare_conf({"name": "d", "base_file": "d/x.ibin"}, "a", "base", {})


def test_convert_json_to_csv_cluster(tmp_path):
    os.makedirs(tmp_path / "d" / "result" / "cluster")
    out = tmp_path / "d" / "result" / "cluster" / "cuvs_kmeans,test.json"
    out.write_text(
        json.dumps(
            {
                "benchmarks": [
                    {
                        "name": "cuvs_kmeans_test.n_clusters16/process_time/real_time",
                        "iterations": 10,
                        "real_time": 5.3,
                        "cpu_time": 5.5,
                        "time_unit": "ms",
                        "inertia": 320556.0,
                        "n_iter": 2.0,
                        "n_clusters": 16.0,
                    },
                    {
                        "name": "cuvs_kmeans_test.n_clusters32/process_time/real_time",
                        "error_occurred": True,
                        "error_message": "boom",
                    },
                ]
            }
        )
    )
    convert_json_to_csv_build("d", str(tmp_path), method="cluster")
    with open(str(out).removesuffix(".json") + ".csv") as f:
        rows = list(csv.DictReader(f))
    assert rows[0]["algo_name"] == "cuvs_kmeans_test"
    assert rows[0]["index_name"] == "cuvs_kmeans_test.n_clusters16"
    assert rows[0]["time"] == "5.3"
    assert rows[0]["inertia"] == "320556.0"
    assert "iterations" not in rows[0]
    assert rows[1]["error_message"] == "boom"


def test_cli_dry_run(dataset_dir, gpu_present):
    result = CliRunner().invoke(
        main,
        [
            "--dataset=blobs",
            f"--dataset-path={dataset_dir}",
            f"--dataset-configuration={dataset_dir / 'datasets.yaml'}",
            "--groups=test",
            f"--executable-dir={_fake_executable(dataset_dir)}",
            "--dry-run",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "cuvs_kmeans,test" in result.output
    assert "cuvs_kmeans_balanced,test" in result.output
    assert "cuvs_superkmeans,test" not in result.output
    assert not (dataset_dir / "blobs" / "result").exists()


def test_cli_fake_executable(dataset_dir, gpu_present):
    args = [
        "--dataset=blobs",
        f"--dataset-path={dataset_dir}",
        f"--dataset-configuration={dataset_dir / 'datasets.yaml'}",
        "--algorithms=cuvs_kmeans",
        "--groups=test",
        f"--executable-dir={_fake_executable(dataset_dir)}",
    ]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    csv_file = (
        dataset_dir / "blobs" / "result" / "cluster" / "cuvs_kmeans,test.csv"
    )
    with open(csv_file) as f:
        rows = list(csv.DictReader(f))
    assert [r["index_name"] for r in rows] == [
        "cuvs_kmeans_test.n_clusters16.max_iter20.tol0.0001.initkmeans++"
    ]
    assert rows[0]["inertia"] == "42.0"

    # Matching results are reused. A new subset or grid triggers a rerun.
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0
    assert "matches the configuration" in result.output
    subset_args = args + ["--subset-size=64"]
    assert CliRunner().invoke(main, subset_args).exit_code == 0
    assert csv_file.exists()
    config = dataset_dir / "kmeans.yaml"
    config.write_text(
        "name: cuvs_kmeans\ngroups:\n  test:\n    fit:\n      n_clusters: [8]\n"
    )
    grid_args = subset_args + [f"--configuration={config}"]
    assert CliRunner().invoke(main, grid_args).exit_code == 0
    with csv_file.open() as f:
        assert next(csv.DictReader(f))["n_clusters"] == "8"

    # Legacy JSON without a fingerprint is refreshed, and --force still works.
    out_json = csv_file.with_suffix(".json")
    legacy_result = json.loads(out_json.read_text())
    legacy_result["context"] = {}
    out_json.write_text(json.dumps(legacy_result))
    assert CliRunner().invoke(main, grid_args).exit_code == 0
    assert json.loads(out_json.read_text())["context"]
    os.remove(csv_file)
    assert CliRunner().invoke(main, grid_args + ["--force"]).exit_code == 0
    assert csv_file.exists()


def _cluster_args(dataset_dir, executable_dir=None):
    args = [
        "--dataset=blobs",
        f"--dataset-path={dataset_dir}",
        f"--dataset-configuration={dataset_dir / 'datasets.yaml'}",
    ]
    if executable_dir:
        args.append(f"--executable-dir={executable_dir}")
    return args


def test_cli_rejects_missing_executable(dataset_dir, gpu_present, monkeypatch):
    monkeypatch.setattr(
        CppGBenchConfigLoader, "get_build_path", lambda *args: None
    )
    result = CliRunner().invoke(main, _cluster_args(dataset_dir, dataset_dir))
    assert result.exit_code != 0
    assert "No runnable clustering benchmarks selected" in result.output


def test_cli_rejects_empty_selection(dataset_dir, gpu_present):
    args = _cluster_args(dataset_dir, _fake_executable(dataset_dir))
    result = CliRunner().invoke(main, args + ["--groups=missing"])
    assert result.exit_code != 0
    assert "No runnable clustering benchmarks selected" in result.output


def test_cli_cache_tracks_executable(dataset_dir, gpu_present):
    args = _cluster_args(dataset_dir, _fake_executable(dataset_dir))
    args += ["--algorithms=cuvs_kmeans", "--groups=test"]
    assert CliRunner().invoke(main, args).exit_code == 0

    alternate = dataset_dir / "other_build"
    alternate.mkdir()
    _fake_executable(alternate)
    result = CliRunner().invoke(main, args + [f"--executable-dir={alternate}"])
    assert result.exit_code == 0, result.output
    assert "matches the configuration" not in result.output

    _fake_executable(alternate, exit_code=1)
    result = CliRunner().invoke(main, args + [f"--executable-dir={alternate}"])
    assert result.exit_code != 0
    assert "exit code 1" in result.output


def test_cli_algorithm_dtype(dataset_dir, gpu_present):
    (dataset_dir / "blobs" / "base.fbin").rename(
        dataset_dir / "blobs" / "base.f16bin"
    )
    config = dataset_dir / "datasets.yaml"
    config.write_text("- name: blobs\n  base_file: blobs/base.f16bin\n")
    args = [
        "--dataset=blobs",
        f"--dataset-path={dataset_dir}",
        f"--dataset-configuration={config}",
        "--groups=test",
        f"--executable-dir={_fake_executable(dataset_dir)}",
        "--dry-run",
    ]
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    assert "cuvs_kmeans_balanced,test" in result.output
    assert "cuvs_kmeans,test" not in result.output
    for flag in ("--algorithms=cuvs_kmeans", "--algo-groups=cuvs_kmeans.test"):
        result = CliRunner().invoke(main, args + [flag])
        assert result.exit_code != 0
        assert "cuvs_kmeans requires float32" in result.output


@pytest.mark.parametrize(
    "extension,dtype", [("fbin", "float"), ("f16bin", "half")]
)
def test_cli_selects_superkmeans(dataset_dir, gpu_present, extension, dtype):
    config = dataset_dir / "datasets.yaml"
    config.write_text(f"- name: blobs\n  base_file: blobs/base.{extension}\n")
    args = _cluster_args(dataset_dir, _fake_executable(dataset_dir))
    result = CliRunner().invoke(
        main,
        args + ["--algorithms=cuvs_superkmeans", "--groups=test", "--dry-run"],
    )
    assert result.exit_code == 0, result.output
    assert "Benchmark command for cuvs_superkmeans,test:" in result.output
    assert "Benchmark command for cuvs_kmeans" not in result.output
    assert f'"dtype": "{dtype}"' in result.output
    assert '"n_clusters": 320' in result.output
    assert '"n_iters": 2' in result.output


def test_cli_rejects_integer_superkmeans(dataset_dir, gpu_present):
    config = dataset_dir / "datasets.yaml"
    config.write_text("- name: blobs\n  base_file: blobs/base.u8bin\n")
    args = _cluster_args(dataset_dir, _fake_executable(dataset_dir))
    result = CliRunner().invoke(main, args + ["--algorithms=cuvs_superkmeans"])
    assert result.exit_code != 0
    assert "cuvs_superkmeans requires float32 or float16" in result.output


@pytest.mark.parametrize("exit_code,case_error", [(1, False), (0, True)])
def test_cli_executable_failure(
    dataset_dir, gpu_present, exit_code, case_error
):
    executable_dir = _fake_executable(dataset_dir, exit_code, case_error)
    args = [
        "--dataset=blobs",
        f"--dataset-path={dataset_dir}",
        f"--dataset-configuration={dataset_dir / 'datasets.yaml'}",
        "--algorithms=cuvs_kmeans",
        "--groups=test",
        f"--executable-dir={executable_dir}",
    ]
    result = CliRunner().invoke(main, args)
    assert result.exit_code != 0
    assert "cuvs_kmeans,test" in result.output
    assert ("fit failed" if case_error else "exit code 1") in result.output
    out_json = (
        dataset_dir / "blobs" / "result" / "cluster" / "cuvs_kmeans,test.json"
    )
    assert not out_json.exists()
    assert not out_json.with_suffix(".csv").exists()

    _fake_executable(dataset_dir)
    assert CliRunner().invoke(main, args).exit_code == 0
    previous = out_json.read_bytes()
    _fake_executable(dataset_dir, exit_code, case_error)
    assert CliRunner().invoke(main, args + ["--force"]).exit_code != 0
    assert out_json.read_bytes() == previous


def test_cli_end_to_end(dataset_dir):
    """
    Runs the real CUVS_KMEANS_CLUSTER_BENCH, as installed by the
    libcuvs-bench-cluster package (or from CUVS_CLUSTER_BENCH_DIR).
    """
    executable_dir = os.environ.get("CUVS_CLUSTER_BENCH_DIR")
    assert CppGBenchConfigLoader(executable_subdir="cluster").get_build_path(
        EXECUTABLE, executable_dir
    ), f"{EXECUTABLE} not found"
    args = [
        "--dataset=blobs",
        f"--dataset-path={dataset_dir}",
        f"--dataset-configuration={dataset_dir / 'datasets.yaml'}",
        "--groups=test",
    ]
    if executable_dir:
        args.append(f"--executable-dir={executable_dir}")
    result = CliRunner().invoke(main, args)
    assert result.exit_code == 0, result.output
    for algo in ["cuvs_kmeans", "cuvs_kmeans_balanced"]:
        with open(
            dataset_dir / "blobs" / "result" / "cluster" / f"{algo},test.csv"
        ) as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 1
        assert not rows[0].get("error_message")
        assert float(rows[0]["inertia"]) > 0
        assert float(rows[0]["time"]) > 0


@pytest.mark.parametrize(
    "algo,dtype",
    [
        ("cuvs_kmeans_balanced", np.float16),
        ("cuvs_superkmeans", np.float16),
        ("cuvs_superkmeans", np.float32),
    ],
)
def test_cluster_inertia_end_to_end(dataset_dir, algo, dtype):
    data = np.random.default_rng(0).standard_normal(
        (3400, 1280), dtype=np.float32
    )
    extension = "f16bin" if dtype == np.float16 else "fbin"
    base_file = f"blobs/vectors.{extension}"
    (dataset_dir / "datasets.yaml").write_text(
        f"- name: blobs\n  base_file: {base_file}\n"
    )
    with (dataset_dir / base_file).open("wb") as f:
        np.array(data.shape, dtype=np.uint32).tofile(f)
        data.astype(dtype, copy=False).tofile(f)
    args = _cluster_args(dataset_dir, os.environ.get("CUVS_CLUSTER_BENCH_DIR"))
    if algo == "cuvs_kmeans_balanced":
        config = dataset_dir / "balanced.yaml"
        config.write_text(
            "name: cuvs_kmeans_balanced\ngroups:\n  test:\n    fit:\n"
            "      n_clusters: [1]\n      n_iters: [2]\n      ratio: [2]\n"
        )
        args.append(f"--configuration={config}")
    result = CliRunner().invoke(
        main, args + [f"--algorithms={algo}", "--groups=test"]
    )
    if (
        algo == "cuvs_superkmeans"
        and "SuperKMeans pruning kernel is unavailable" in result.output
    ):
        pytest.skip(
            "SuperKMeans pruning kernel is unavailable on this build or device"
        )
    assert result.exit_code == 0, result.output
    with (dataset_dir / f"blobs/result/cluster/{algo},test.csv").open() as f:
        (row,) = csv.DictReader(f)
    if algo == "cuvs_superkmeans":
        assert int(float(row["n_iter"])) == 2
    inertia = float(row["inertia"])
    assert inertia > 0
    if algo == "cuvs_kmeans_balanced":
        assert float(row["n_rows"]) == data.shape[0] / 2
        # The sampled centroid is close to the full-data mean. Scoring just
        # the training sample or dropping the final batch misses this cost.
        quantized = data.astype(dtype).astype(np.float32)
        full_data_cost = np.square(quantized - quantized.mean(axis=0)).sum()
        assert inertia == pytest.approx(full_data_cost, rel=0.005)
    assert float(row["time"]) > 0
