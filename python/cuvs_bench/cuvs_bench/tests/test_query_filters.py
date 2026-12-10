#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Tests for per-query filters (the dataset keys ``filters_file`` and
``query_filter_file``) in the C++ CAGRA benchmark.

The tests generate a small dataset with numpy: a few filters, one of which
passes no row, a map from each query to its filter, and the exact filtered
ground truth by brute force. The tests that run the benchmark executable are
skipped when it is not installed.
"""

import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from cuvs_bench.backends import CppGoogleBenchmarkBackend, Dataset
from cuvs_bench.orchestrator.config_loaders import IndexConfig
from cuvs_bench.run.run import get_build_path

N_ROWS = 4000
DIM = 16
N_QUERIES = 64
K = 10
BATCH = 8
# Share of rows each filter passes; the last filter passes no row.
FILTER_SHARES = [0.5, 0.2, 0.05, 0.0]
EMPTY_FILTER = len(FILTER_SHARES) - 1


def _write_bin(path, array):
    """Write an array in the cuvs-bench binary format."""
    array = np.ascontiguousarray(array)
    with open(path, "wb") as f:
        np.array(array.shape, dtype=np.uint32).tofile(f)
        array.tofile(f)


def _pack_bitset(passes):
    """Pack a boolean row mask as uint32 words, bit r % 32 of word r / 32."""
    n_words = (len(passes) + 31) // 32
    padded = np.zeros(n_words * 32, dtype=bool)
    padded[: len(passes)] = passes
    return np.packbits(padded, bitorder="little").view("<u4")


def _filtered_truth(base, queries, masks, query_filter):
    """Exact k nearest rows of each query among the rows its filter passes."""
    truth = np.full((len(queries), K), -1, dtype=np.int32)
    for i, query in enumerate(queries):
        rows = np.flatnonzero(masks[query_filter[i]])
        dist = ((base[rows] - query) ** 2).sum(axis=1)
        nearest = rows[np.argsort(dist, kind="stable")[:K]]
        truth[i, : len(nearest)] = nearest
    return truth


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """Write the dataset, the filters, two maps and their truths."""
    path = tmp_path_factory.mktemp("query_filters")
    rng = np.random.default_rng(42)
    base = rng.standard_normal((N_ROWS, DIM), dtype=np.float32)
    queries = rng.standard_normal((N_QUERIES, DIM), dtype=np.float32)

    masks = np.stack([rng.random(N_ROWS) < share for share in FILTER_SHARES])
    bitsets = np.stack([_pack_bitset(mask) for mask in masks])

    # Every batch of 8 queries mixes all filters; the batches start with
    # different filters.
    i = np.arange(N_QUERIES)
    per_query = ((i + i // BATCH) % len(FILTER_SHARES)).astype(np.uint32)
    # Each batch searched under its first query's filter.
    batch_first = per_query[(i // BATCH) * BATCH]

    _write_bin(path / "base.fbin", base)
    _write_bin(path / "queries.fbin", queries)
    _write_bin(path / "filters.u32bin", bitsets)
    _write_bin(path / "query_filter.u32bin", per_query.reshape(-1, 1))
    _write_bin(
        path / f"query_filter-b{BATCH}.u32bin", batch_first.reshape(-1, 1)
    )
    _write_bin(
        path / "truth.ibin", _filtered_truth(base, queries, masks, per_query)
    )
    _write_bin(
        path / f"truth-b{BATCH}.ibin",
        _filtered_truth(base, queries, masks, batch_first),
    )
    return path


def _n_empty(query_filter_file):
    """Number of queries the map assigns the filter that passes no row."""
    query_filter = np.fromfile(query_filter_file, dtype=np.uint32)[2:]
    return int((query_filter == EMPTY_FILTER).sum())


def _executable():
    """Path of the CAGRA benchmark executable, or skip the test."""
    if shutil.which("nvidia-smi") is None:
        pytest.skip("needs a GPU")
    executable = get_build_path("CUVS_CAGRA_ANN_BENCH", None)
    if executable is None:
        pytest.skip("CUVS_CAGRA_ANN_BENCH is not installed")
    return executable


def _run(data_dir, mode, config, out=None):
    """Run the benchmark executable in build or search mode."""
    conf = data_dir / f"conf-{mode}-{abs(hash(json.dumps(config)))}.json"
    conf.write_text(json.dumps(config))
    cmd = [
        _executable(),
        f"--{mode}",
        f"--data_prefix={data_dir}",
        f"--index_prefix={data_dir / 'index'}",
    ]
    if out is not None:
        # The counters cover only the queries a run searched, and the
        # benchmark picks its iteration count from timing: a slow first run
        # (e.g. kernels compiled on first use) may search a single batch.
        # Run exactly enough iterations to search every query once.
        iterations = N_QUERIES // config["search_basic_param"]["batch_size"]
        cmd += [
            f"--benchmark_min_time={iterations}x",
            "--benchmark_out_format=json",
            "--benchmark_counters_tabular=true",
            f"--benchmark_out={out}",
        ]
    cmd.append(str(conf))
    return subprocess.run(cmd, capture_output=True, text=True, timeout=600)


def _config(query_filter, truth, search_params, batch_size):
    return {
        "dataset": {
            "name": "query-filters",
            "base_file": "base.fbin",
            "query_file": "queries.fbin",
            "distance": "euclidean",
            "groundtruth_neighbors_file": truth,
            "filters_file": "filters.u32bin",
            "query_filter_file": query_filter,
        },
        "search_basic_param": {"batch_size": batch_size, "k": K},
        "index": [
            {
                "name": "cagra",
                "algo": "cuvs_cagra",
                "build_param": {
                    "graph_degree": 32,
                    "intermediate_graph_degree": 64,
                    "graph_build_algo": "NN_DESCENT",
                },
                "file": "cagra",
                "search_params": [search_params],
            }
        ],
    }


@pytest.fixture(scope="module")
def index_built(data_dir):
    """Build the CAGRA index once for all search tests."""
    config = _config(
        "query_filter.u32bin", "truth.ibin", {"itopk": 256}, BATCH
    )
    result = _run(data_dir, "build", config)
    assert (data_dir / "index" / "cagra").exists(), result.stderr
    return True


def _search(data_dir, query_filter, truth, filter_type, batch_size, **extra):
    """Search under the query filters and return the benchmark record."""
    config = _config(
        query_filter,
        truth,
        {"itopk": 512, "filter_type": filter_type, **extra},
        batch_size,
    )
    tag = "".join(f"-{k}{v}" for k, v in sorted(extra.items()))
    out = data_dir / f"out-{filter_type}-{query_filter}-{batch_size}{tag}.json"
    out.unlink(missing_ok=True)
    result = _run(data_dir, "search", config, out)
    # Results are written before the process exits; the exit status is not
    # checked, since the outcome of each benchmark is in its record.
    assert out.exists(), result.stderr
    benchmarks = json.loads(out.read_text())["benchmarks"]
    assert len(benchmarks) == 1
    return benchmarks[0]


def _assert_filtered_search(record, n_empty):
    assert not record.get("error_occurred", False), record.get("error_message")
    assert record["Failing"] == 0
    assert record["EmptyTruth"] == n_empty
    assert record["RecallMean"] > 0.8


def test_bitset_batch_first_map(data_dir, index_built):
    record = _search(
        data_dir,
        f"query_filter-b{BATCH}.u32bin",
        f"truth-b{BATCH}.ibin",
        "bitset",
        BATCH,
    )
    _assert_filtered_search(
        record, _n_empty(data_dir / f"query_filter-b{BATCH}.u32bin")
    )


def test_bitset_per_query_map_batch_1(data_dir, index_built):
    record = _search(
        data_dir, "query_filter.u32bin", "truth.ibin", "bitset", 1
    )
    _assert_filtered_search(record, _n_empty(data_dir / "query_filter.u32bin"))


def test_roaring_per_query_map(data_dir, index_built):
    record = _search(
        data_dir, "query_filter.u32bin", "truth.ibin", "roaring", BATCH
    )
    _assert_filtered_search(record, _n_empty(data_dir / "query_filter.u32bin"))


def test_roaring_matches_bitset_on_uniform_calls(data_dir, index_built):
    # With one filter per call, both filter classes keep the same rows and
    # use the same filtering rate.
    records = [
        _search(
            data_dir,
            f"query_filter-b{BATCH}.u32bin",
            f"truth-b{BATCH}.ibin",
            filter_type,
            BATCH,
        )
        for filter_type in ("bitset", "roaring")
    ]
    for record in records:
        _assert_filtered_search(
            record, _n_empty(data_dir / f"query_filter-b{BATCH}.u32bin")
        )
    assert records[1]["RecallMean"] == pytest.approx(
        records[0]["RecallMean"], abs=0.01
    )


def test_persistent_refuses_mixed_filters(data_dir, index_built):
    record = _search(
        data_dir,
        "query_filter.u32bin",
        "truth.ibin",
        "roaring",
        BATCH,
        algo="single_cta",
        persistent=True,
    )
    assert record.get("error_occurred", False)
    assert "persistent" in record["error_message"]


def test_invalid_filter_type(data_dir, index_built):
    record = _search(
        data_dir, "query_filter.u32bin", "truth.ibin", "bloom", BATCH
    )
    assert record.get("error_occurred", False)
    assert "Invalid value for filter_type" in record["error_message"]


def test_bitset_refuses_mixed_calls(data_dir, index_built):
    record = _search(
        data_dir, "query_filter.u32bin", "truth.ibin", "bitset", BATCH
    )
    assert record.get("error_occurred", False)
    assert "mixes filters" in record["error_message"]
    assert "roaring" in record["error_message"]


def test_truth_must_match_map(data_dir, index_built):
    # The per-query truth with the batch-first map
    record = _search(
        data_dir,
        f"query_filter-b{BATCH}.u32bin",
        "truth.ibin",
        "bitset",
        BATCH,
    )
    assert record.get("error_occurred", False)
    assert "doesn't match the query filters" in record["error_message"]


def test_backend_passes_filter_files(tmp_path):
    """The C++ backend writes both filter files into the search config."""
    executable = tmp_path / "CUVS_CAGRA_ANN_BENCH"
    executable.touch()
    executable.chmod(0o755)
    backend = CppGoogleBenchmarkBackend(
        {
            "name": "cuvs_cagra",
            "executable_path": str(executable),
            "data_prefix": str(tmp_path),
            "dataset": "query-filters",
            "output_filename": ("cuvs_cagra,test", "cuvs_cagra,test,k10,bs8"),
        }
    )
    dataset = Dataset(
        name="query-filters",
        base_file="query-filters/base.fbin",
        query_file="query-filters/queries.fbin",
        groundtruth_neighbors_file="query-filters/truth.ibin",
        filters_file="query-filters/filters.u32bin",
        query_filter_file="query-filters/query_filter.u32bin",
    )
    indexes = [
        IndexConfig(
            name="cagra",
            algo="cuvs_cagra",
            build_param={},
            search_params=[{"itopk": 64, "filter_type": "roaring"}],
            file=str(tmp_path / "index" / "cagra"),
        )
    ]
    configs = []

    def fake_run(cmd, **kwargs):
        configs.append(json.loads(Path(cmd[-1]).read_text()))
        raise subprocess.CalledProcessError(1, cmd)

    with patch(
        "cuvs_bench.backends.cpp_gbench.subprocess.run", side_effect=fake_run
    ):
        backend.search(dataset=dataset, indexes=indexes, k=10, batch_size=8)

    assert len(configs) == 1
    assert (
        configs[0]["dataset"]["filters_file"] == "query-filters/filters.u32bin"
    )
    assert (
        configs[0]["dataset"]["query_filter_file"]
        == "query-filters/query_filter.u32bin"
    )
    assert (
        configs[0]["index"][0]["search_params"][0]["filter_type"] == "roaring"
    )
