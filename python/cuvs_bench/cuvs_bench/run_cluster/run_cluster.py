#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""
Run the clustering benchmark executables (``*_CLUSTER_BENCH``).

Configuration mirrors the ANN benchmark: ``config/cluster/algorithms.yaml``
maps algorithm names to executables and ``config/cluster/algos/*.yaml`` define
named parameter groups whose ``fit`` lists are expanded into all combinations.
Datasets are taken from the same ``datasets.yaml`` as the ANN benchmark.
"""

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..backends._utils import dtype_from_filename, expand_param_grid
from ..orchestrator.config_loaders import CppGBenchConfigLoader
from ..run.data_export import convert_json_to_csv_build

CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "..", "config", "cluster"
)
DATASET_CONFIG_PATH = os.path.join(
    os.path.dirname(os.path.realpath(__file__)),
    "..",
    "config",
    "datasets",
    "datasets.yaml",
)

# The data type names understood by the C++ benchmark's "dtype" key.
_CPP_DTYPES = {
    "float32": "float",
    "float16": "half",
    "uint8": "uint8",
    "int8": "int8",
}
_FLOAT32_ONLY_ALGO = "cuvs_kmeans"
_SUPERKMEANS_ALGO = "cuvs_superkmeans"
_SUPERKMEANS_DTYPES = {"float32", "float16"}
_CONFIG_FINGERPRINT = "cluster_config_fingerprint"


def _dataset_dtype(dataset_conf: dict) -> str:
    return np.dtype(dtype_from_filename(dataset_conf["base_file"])).name


def cluster_name(algo: str, group: str, params: dict) -> str:
    """Benchmark case name, following the ANN index naming convention."""
    name = algo if group == "base" else f"{algo}_{group}"
    for key, val in params.items():
        name += f".{key}{val}"
    return name


def prepare_conf(
    dataset_conf: dict,
    algo: str,
    group: str,
    group_conf: dict,
    subset_size: int | None = None,
) -> dict:
    """Build the JSON configuration consumed by a ``*_CLUSTER_BENCH`` binary."""
    base_file = dataset_conf["base_file"]
    dtype = _dataset_dtype(dataset_conf)
    if dtype not in _CPP_DTYPES:
        raise ValueError(
            f"Dataset '{dataset_conf['name']}' ({base_file}) has data type "
            f"{dtype}; the clustering benchmark supports "
            f"{', '.join(_CPP_DTYPES)} (.fbin, .f16bin, .u8bin, .i8bin)"
        )
    dataset = {
        "name": dataset_conf["name"],
        "base_file": base_file,
        "dtype": _CPP_DTYPES[dtype],
    }
    subset_size = subset_size or dataset_conf.get("subset_size")
    if subset_size:
        dataset["subset_size"] = subset_size
    clustering = [
        {
            "name": cluster_name(algo, group, params),
            "algo": algo,
            "param": params,
        }
        for params in expand_param_grid(group_conf.get("fit", {}))
    ]
    return {"dataset": dataset, "clustering": clustering}


def _matches_config(output: Path, fingerprint: str) -> bool:
    if not output.with_suffix(".csv").is_file():
        return False
    try:
        result = json.loads(output.read_text())
        return result["context"][_CONFIG_FINGERPRINT] == fingerprint
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def run_cluster_benchmark(
    dataset: str,
    dataset_path: str,
    dataset_configuration: str | None = None,
    algorithm_configuration: str | None = None,
    algorithms: str | None = None,
    groups: str | None = "base",
    algo_groups: str | None = None,
    subset_size: int | None = None,
    executable_dir: str | None = None,
    force: bool = False,
    dry_run: bool = False,
    config_path: str = CONFIG_PATH,
) -> list[str]:
    """
    Run every selected (algorithm, group) and return the paths of the CSVs.

    Results are written to ``<dataset_path>/<dataset>/result/cluster/`` as
    ``<algo>,<group>.json`` (Google Benchmark output) and ``.csv``.
    Raises ``RuntimeError`` if a benchmark executable or case fails.
    """
    loader = CppGBenchConfigLoader(config_path, executable_subdir="cluster")
    dataset_conf = loader.get_dataset_configuration(
        dataset,
        loader.load_yaml_file(dataset_configuration or DATASET_CONFIG_PATH),
    )
    dtype = _dataset_dtype(dataset_conf)
    requested = set((algorithms or "").split(","))
    requested.update(
        selection.partition(".")[0]
        for selection in (algo_groups or "").split(",")
    )
    if dtype != "float32" and _FLOAT32_ONLY_ALGO in requested:
        raise ValueError(
            f"{_FLOAT32_ONLY_ALGO} requires float32, but dataset "
            f"'{dataset}' uses {dtype}."
        )
    if dtype not in _SUPERKMEANS_DTYPES and _SUPERKMEANS_ALGO in requested:
        raise ValueError(
            f"{_SUPERKMEANS_ALGO} requires float32 or float16, but dataset "
            f"'{dataset}' uses {dtype}."
        )
    algo_groups_found = loader._discover_algo_groups(
        dataset_conf,
        dataset,
        dataset_path,
        algorithm_configuration=algorithm_configuration,
        algorithms=algorithms,
        groups=groups,
        algo_groups=algo_groups,
        executable_dir=executable_dir,
    )
    algo_groups_found = [
        entry
        for entry in algo_groups_found
        if (dtype == "float32" or entry[0] != _FLOAT32_ONLY_ALGO)
        # SuperKMeans needs a pruning kernel and does not run on low-dimensional datasets.
        and (entry[0] != _SUPERKMEANS_ALGO or _SUPERKMEANS_ALGO in requested)
    ]
    if not algo_groups_found:
        raise ValueError(
            f"No runnable clustering benchmarks selected for '{dataset}'."
        )

    result_dir = Path(dataset_path) / dataset / "result" / "cluster"
    out_files, failures = [], []
    for algo, group, group_conf, meta in algo_groups_found:
        conf = prepare_conf(dataset_conf, algo, group, group_conf, subset_size)
        out_json = result_dir / f"{meta['file_name'][0]}.json"
        out_csv = out_json.with_suffix(".csv")
        with tempfile.NamedTemporaryFile(
            "w", suffix=".json", delete=False
        ) as f:
            json.dump(conf, f, indent=2)
            conf_file = f.name
        cmd = [
            meta["executable_path"],
            f"--data_prefix={dataset_path}",
            "--benchmark_counters_tabular=true",
            "--benchmark_out_format=json",
        ]
        try:
            if dry_run:
                preview = cmd + [f"--benchmark_out={out_json}", conf_file]
                print(
                    f"Benchmark command for {algo},{group}:\n{' '.join(preview)}\n"
                    f"with configuration:\n{json.dumps(conf, indent=2)}"
                )
                continue
            executable = Path(meta["executable_path"]).resolve()
            with executable.open("rb") as binary:
                digest = hashlib.file_digest(binary, "sha256").hexdigest()
            fingerprint = hashlib.sha256(
                json.dumps(
                    [conf, str(executable), digest], sort_keys=True
                ).encode()
            ).hexdigest()
            if not force and _matches_config(out_json, fingerprint):
                print(
                    f"-- {out_json} matches the configuration, skipping (use --force)."
                )
                continue
            result_dir.mkdir(parents=True, exist_ok=True)
            # Keep the last successful output until its replacement is complete.
            with tempfile.TemporaryDirectory(dir=result_dir) as tmp_dir:
                pending = Path(tmp_dir) / out_json.name
                subprocess.run(
                    cmd + [f"--benchmark_out={pending}", conf_file], check=True
                )
                result = json.loads(pending.read_text())
                cases = result["benchmarks"]
                if not cases:
                    raise ValueError("benchmark produced no cases")
                errors = [
                    f"{case['name']}: {case.get('error_message', 'failed')}"
                    for case in cases
                    if case.get("error_occurred")
                ]
                if errors:
                    raise ValueError("; ".join(errors))
                result.setdefault("context", {})[_CONFIG_FINGERPRINT] = (
                    fingerprint
                )
                pending.write_text(json.dumps(result, indent=2) + "\n")
                pending.replace(out_json)
            out_files.append(str(out_csv))
        except subprocess.CalledProcessError as e:
            failures.append(f"{algo},{group} (exit code {e.returncode})")
        except (OSError, KeyError, ValueError) as e:
            failures.append(f"{algo},{group} ({e})")
        finally:
            os.remove(conf_file)

    if out_files:
        convert_json_to_csv_build(dataset, dataset_path, method="cluster")
    if failures:
        raise RuntimeError(
            "Clustering benchmark failed for: " + ", ".join(failures)
        )
    return out_files
