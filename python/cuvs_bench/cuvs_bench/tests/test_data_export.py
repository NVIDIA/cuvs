#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import json

import numpy as np
import pandas as pd
import pytest

from cuvs_bench.backends.base import BuildResult, SearchResult
from cuvs_bench.orchestrator.config_loaders import (
    BenchmarkConfig,
    DatasetConfig,
    IndexConfig,
)
from cuvs_bench.orchestrator.orchestrator import BenchmarkOrchestrator
from cuvs_bench.plot.__main__ import load_all_results
from cuvs_bench.run.data_export import (
    convert_json_to_csv_build,
    convert_json_to_csv_search,
    write_results_to_csv,
)


def test_python_backend_csv_is_plot_compatible(tmp_path):
    dataset = "test-dataset"
    algorithm = "opensearch_faiss_hnsw"
    index_name = "test-index"
    results = [
        BuildResult(
            index_path=index_name,
            build_time_seconds=1.5,
            index_size_bytes=1024,
            algorithm=algorithm,
            build_params={"m": 16},
            metadata={"group": "base"},
        ),
        SearchResult(
            neighbors=np.empty((0, 2), dtype=np.int64),
            distances=np.empty((0, 2), dtype=np.float32),
            search_time_ms=20.0,
            queries_per_second=100.0,
            recall=0.5,
            algorithm=algorithm,
            search_params=[{"ef_search": 50}],
            metadata={
                "group": "base",
                "index_name": index_name,
                "latency_seconds": 0.01,
            },
        ),
        SearchResult(
            neighbors=np.empty((0, 2), dtype=np.int64),
            distances=np.empty((0, 2), dtype=np.float32),
            search_time_ms=10.0,
            queries_per_second=200.0,
            recall=1.0,
            algorithm=algorithm,
            search_params=[{"ef_search": 100}],
            metadata={
                "group": "base",
                "index_name": index_name,
                "latency_seconds": 0.005,
            },
        ),
    ]

    write_results_to_csv(
        results, dataset, str(tmp_path), count=2, batch_size=2
    )

    result_path = tmp_path / dataset / "result"
    raw_file = result_path / "search" / f"{algorithm},base,k2,bs2,raw.csv"
    raw = pd.read_csv(raw_file)
    assert raw.columns[:5].tolist() == [
        "algo_name",
        "index_name",
        "recall",
        "throughput",
        "latency",
    ]
    assert raw["ef_search"].tolist() == [50, 100]
    assert raw["build time"].tolist() == [1.5, 1.5]
    assert not list(result_path.rglob("*.json"))

    write_results_to_csv(
        [
            BuildResult(
                index_path=index_name,
                build_time_seconds=0.0,
                index_size_bytes=0,
                algorithm=algorithm,
                build_params={"m": 16},
                metadata={"group": "base", "skipped": True},
            )
        ],
        dataset,
        str(tmp_path),
        count=2,
        batch_size=2,
    )
    build = pd.read_csv(result_path / "build" / f"{algorithm},base.csv")
    assert build["time"].tolist() == [1.5]

    for mode in ("throughput", "latency"):
        plotted = load_all_results(
            str(result_path.parent),
            algorithms=[algorithm],
            groups=["base"],
            algo_groups=[],
            k=2,
            batch_size=2,
            method="search",
            index_key="algo",
            raw=False,
            mode=mode,
            time_unit="s",
        )
        assert algorithm in plotted
        assert plotted[algorithm]


def test_tune_trial_retains_build_and_search_results():
    algorithm = "opensearch_faiss_hnsw"
    index = IndexConfig(
        name="test-index",
        algo=algorithm,
        build_param={"m": 16},
        search_params=[{"ef_search": 100}],
        file="test-index",
    )
    dataset = DatasetConfig(name="test-dataset")

    class FakeLoader:
        def load(self, **kwargs):
            return dataset, [
                BenchmarkConfig(
                    indexes=[index],
                    backend_config={"name": index.name, "group": "base"},
                )
            ]

    class FakeBackend:
        def __init__(self, config):
            pass

        def initialize(self):
            pass

        def cleanup(self):
            pass

        def build(self, dataset, indexes, force, dry_run):
            return BuildResult(
                index_path=index.name,
                build_time_seconds=1.5,
                index_size_bytes=1024,
                algorithm=algorithm,
                build_params=index.build_param,
                metadata={"group": "base"},
            )

        def search(self, dataset, indexes, k, **kwargs):
            return [
                SearchResult(
                    neighbors=np.array([[0, 1]], dtype=np.int64),
                    distances=np.zeros((1, k), dtype=np.float32),
                    search_time_ms=10.0,
                    queries_per_second=100.0,
                    recall=0.0,
                    algorithm=algorithm,
                    search_params=index.search_params,
                    metadata={
                        "group": "base",
                        "index_name": index.name,
                    },
                )
            ]

    orchestrator = BenchmarkOrchestrator(backend_type="opensearch")
    orchestrator.config_loader = FakeLoader()
    orchestrator.backend_class = FakeBackend
    orchestrator._create_dataset = lambda config: type(
        "Dataset",
        (),
        {"groundtruth_neighbors": np.array([[0, 1]], dtype=np.int64)},
    )()

    results = orchestrator._run_trial(
        algorithm=algorithm,
        build_params=index.build_param,
        search_params=index.search_params[0],
        build=True,
        search=True,
        force=False,
        dry_run=False,
        count=2,
        batch_size=1,
        search_mode="latency",
        search_threads=None,
    )

    assert [type(result) for result in results] == [BuildResult, SearchResult]
    assert results[1].recall == 1.0


def _gbench_entry(name, **counters):
    entry = {
        "name": name,
        "family_index": 0,
        "per_family_instance_index": 0,
        "run_name": name,
        "run_type": "iteration",
        "repetitions": 1,
        "repetition_index": 0,
        "threads": 1,
        "iterations": 1,
        "real_time": 11.0,
        "cpu_time": 10.0,
        "time_unit": "s",
    }
    entry.update(counters)
    return entry


@pytest.mark.parametrize("search_num_threads", [None, 8])
def test_convert_json_to_csv_search_cpu_build_params(
    tmp_path, search_num_threads
):
    # A CPU-only algorithm (no GPU counter) with num_threads as a build
    # parameter, as in diskann_memory.yaml; optionally num_threads is also a
    # search parameter.
    build_dir = tmp_path / "ds" / "result" / "build"
    search_dir = tmp_path / "ds" / "result" / "search"
    build_dir.mkdir(parents=True)
    search_dir.mkdir(parents=True)
    build = [
        _gbench_entry(
            f"algo.R{r}", L_build=128, R=r, index_size=1, num_threads=32
        )
        for r in (32, 64)
    ]
    (build_dir / "algo,base.json").write_text(
        json.dumps({"benchmarks": build})
    )
    search_params = {"L_search": 10}
    if search_num_threads is not None:
        search_params["num_threads"] = search_num_threads
    search = [
        _gbench_entry(
            "algo.R64/0/process_time/real_time",
            Recall=0.9,
            items_per_second=1000.0,
            Latency=0.001,
            **search_params,
        )
    ]
    (search_dir / "algo,base,k10,bs100.json").write_text(
        json.dumps({"benchmarks": search})
    )

    convert_json_to_csv_build("ds", str(tmp_path))
    convert_json_to_csv_search("ds", str(tmp_path))

    raw = pd.read_csv(search_dir / "algo,base,k10,bs100,raw.csv")
    assert len(raw) == 1
    row = raw.iloc[0]
    assert row["index_name"] == "algo.R64"
    assert row["L_search"] == 10
    assert row["build time"] == 11.0
    assert row["build cpu_time"] == 10.0
    assert row["L_build"] == 128
    assert row["R"] == 64
    if search_num_threads is None:
        assert row["num_threads"] == 32
    else:
        assert row["num_threads"] == search_num_threads
        assert row["build_num_threads"] == 32
    assert (search_dir / "algo,base,k10,bs100,latency.csv").exists()


def _export_one_row(tmp_path, build_params, search_params):
    build_dir = tmp_path / "ds" / "result" / "build"
    search_dir = tmp_path / "ds" / "result" / "search"
    build_dir.mkdir(parents=True)
    search_dir.mkdir(parents=True)
    build = [_gbench_entry("algo.R64", index_size=1, **build_params)]
    (build_dir / "algo,base.json").write_text(
        json.dumps({"benchmarks": build})
    )
    search = [
        _gbench_entry(
            "algo.R64/0/process_time/real_time",
            Recall=0.9,
            items_per_second=1000.0,
            Latency=0.001,
            **search_params,
        )
    ]
    (search_dir / "algo,base,k10,bs100.json").write_text(
        json.dumps({"benchmarks": search})
    )
    convert_json_to_csv_build("ds", str(tmp_path))
    convert_json_to_csv_search("ds", str(tmp_path))
    raw = pd.read_csv(search_dir / "algo,base,k10,bs100,raw.csv")
    assert len(raw) == 1
    return raw.iloc[0]


def test_convert_json_to_csv_search_build_col_collisions(tmp_path):
    # The "build_" name of a build column can itself be a search column, or
    # the name of another build column; neither value may be overwritten.
    row = _export_one_row(
        tmp_path,
        build_params={"num_threads": 32, "build_num_threads": 64},
        search_params={"num_threads": 8, "build_num_threads": 16},
    )
    assert row["num_threads"] == 8
    assert row["build_num_threads"] == 16
    assert row["build_build_num_threads"] == 32
    assert row["build_build_build_num_threads"] == 64
