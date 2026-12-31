#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import json
import os
from pathlib import Path
from typing import Optional

import click
import yaml

from .data_export import (
    convert_json_to_csv_build,
    convert_json_to_csv_search,
    write_results_to_csv,
)
from ..orchestrator import BenchmarkOrchestrator


@click.command()
@click.option(
    "--subset-size",
    type=click.IntRange(min=1),
    help="The number of subset rows of the dataset to build the index",
)
@click.option(
    "-k",
    "--count",
    default=10,
    show_default=True,
    type=click.IntRange(min=1),
    prompt="Enter the number of  neighbors to search for",
    help="The number of nearest neighbors to search for",
)
@click.option(
    "-bs",
    "--batch-size",
    default=10000,
    show_default=True,
    type=click.IntRange(min=1),
    prompt="Enter the batch size",
    help="Number of query vectors to use in each query trial",
)
@click.option(
    "--dataset-configuration",
    default=None,
    show_default=True,
    help="Path to YAML configuration file for datasets",
)
@click.option(
    "--configuration",
    help="Path to YAML configuration file or directory for algorithms. "
    "Any run groups found in the specified file/directory will "
    "automatically override groups of the same name present in the "
    "default configurations, including `base`.",
)
@click.option(
    "--dataset",
    default="glove-100-inner",
    show_default=True,
    prompt="Enter the name of dataset",
    help="Name of dataset",
)
@click.option(
    "--dataset-path",
    default=lambda: os.environ.get(
        "RAPIDS_DATASET_ROOT_DIR",
        os.path.join(Path(__file__).parent, "datasets/"),
    ),
    show_default=True,
    prompt="Enter the path to dataset folder",
    help="Path to dataset folder, by default will look in "
    "RAPIDS_DATASET_ROOT_DIR if defined, otherwise a datasets "
    "subdirectory from the calling directory.",
)
@click.option(
    "--executable-dir",
    default=None,
    show_default=True,
    help="Path to executable folder, by default we will look in the "
    "devcontainer folder (/home/coder/cuvs/cpp/build/latest/bench/ann), in"
    "$CUVS_HOME/cpp/build/release and in $CONDA_PREFIX/bin/ann (in this "
    "order).",
)
@click.option("--build", is_flag=True, help="Build the index")
@click.option("--search", is_flag=True, help="Perform the search")
@click.option(
    "--search-device",
    type=click.Choice(["cpu"], case_sensitive=False),
    default=None,
    help="Search the indexes saved by a GPU algorithm on the CPU, for "
    "example on a CPU-only host. Use with --search only, with an algorithm "
    "that has a cpu_search entry in algorithms.yaml.",
)
@click.option(
    "--algorithms",
    default="cuvs_cagra",
    show_default=True,
    prompt="Enter the comma separated list of named algorithms to run",
    help="Run only comma separated list of named algorithms. If parameters "
    "`groups` and `algo-groups` are both undefined, then group `base` "
    "is run by default.",
)
@click.option(
    "--groups",
    default="base",
    show_default=True,
    prompt="Enter the comma separated groups of parameters",
    help="Run only comma separated groups of parameters",
)
@click.option(
    "--algo-groups",
    help="Add comma separated <algorithm>.<group> to run. Example usage: "
    ' "--algo-groups=cuvs_cagra.large,hnswlib.large".',
)
@click.option(
    "-f",
    "--force",
    is_flag=True,
    help="Re-run algorithms even if their results already exist",
)
@click.option(
    "-m",
    "--search-mode",
    type=click.Choice(
        ["latency", "throughput", "open_loop"], case_sensitive=False
    ),
    default="latency",
    show_default=True,
    prompt='Enter the search mode ("latency", "throughput" or "open_loop")',
    help="Run search in 'latency' (measure individual batches) or "
    "'throughput' (pipeline batches and measure end-to-end) mode, or "
    "(range search) 'open_loop': Poisson arrivals at --arrival-rate served "
    "by --search-threads servers in batches of at most --batch-size.",
)
@click.option(
    "-t",
    "--search-threads",
    default=None,
    show_default=True,
    help="Specify the number threads to use for throughput benchmark. "
    "Single value or a pair of min and max separated by ':'. "
    "Example: --search-threads=1:4. Power of 2 values between 'min' "
    "and 'max' will be used. If only 'min' is specified, then a single "
    "test is run with 'min' threads. By default min=1, "
    "max=<num hyper threads>.",
)
@click.option(
    "-r",
    "--dry-run",
    is_flag=True,
    help="Dry-run mode will convert the yaml config for the specified "
    "algorithms and datasets to the json format that's consumed "
    "by the lower-level c++ binaries and then print the command to "
    "run execute the benchmarks but will not actually execute "
    "the command.",
)
@click.option(
    "--timeout",
    type=click.FloatRange(min=0),
    default=None,
    help="Seconds a build or search run of a C++ benchmark executable may "
    "take for each index of the run before it is stopped [default: 3600]; "
    "0: no limit. Long out-of-core runs may need more.",
)
@click.option(
    "--data-export",
    is_flag=True,
    help="Deprecated: convert existing C++ benchmark JSON files to CSV. "
    "Benchmark runs now export CSV automatically.",
)
@click.option(
    "--mode",
    type=click.Choice(["sweep", "tune"], case_sensitive=False),
    default="sweep",
    show_default=True,
    help="Benchmark mode: 'sweep' runs all parameter combinations from "
    "YAML configs. 'tune' uses Optuna to intelligently search the "
    "parameter space (requires --constraints).",
)
@click.option(
    "--constraints",
    default=None,
    help="Tune mode constraints as JSON string. One metric should have "
    "'maximize' or 'minimize', others have min/max bounds. "
    'Example: \'{"recall": "maximize", "latency": {"max": 10}}\'',
)
@click.option(
    "--n-trials",
    type=int,
    default=None,
    help="Number of Optuna trials for tune mode (default: 100).",
)
@click.option(
    "--backend-config",
    default=None,
    help="Path to YAML configuration file for non-C++ backends. "
    "The file must contain a 'backend' field specifying the backend "
    "type (e.g., 'opensearch', 'elastic'). All other fields are "
    "passed as backend-specific parameters.",
)
@click.option(
    "--arrival-rate",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    help="open_loop mode: offered load in queries per second (Poisson "
    "arrivals of single queries).",
)
@click.option(
    "--duration",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    help="open_loop mode: measured seconds [default: 10].",
)
@click.option(
    "--warmup",
    type=click.FloatRange(min=0),
    default=None,
    help="open_loop mode: seconds at the start that are not measured "
    "[default: 2].",
)
@click.option(
    "--arrival-seed",
    type=int,
    default=None,
    help="open_loop mode: seed of the arrival process [default: 7].",
)
@click.option(
    "--range-radius",
    default=None,
    help="Run range search with this named radius of the dataset's "
    "'range' block instead of top-k search. Results are written as "
    "<algo>,<group>,<radius>,bs<batch-size> files, with per-batch "
    "latencies in a .latencies.jsonl file next to them.",
)
@click.option(
    "--range-query-log",
    is_flag=True,
    help="Range-search mode: also write every query's quality (answer "
    "sizes, pairs returned, recall) per benchmark to a .queries.jsonl file "
    "next to the results (rewritten by every run).",
)
def main(
    subset_size: Optional[int],
    count: int,
    batch_size: int,
    dataset_configuration: Optional[str],
    configuration: Optional[str],
    dataset: str,
    dataset_path: str,
    executable_dir: str,
    build: bool,
    search: bool,
    search_device: Optional[str],
    algorithms: Optional[str],
    groups: str,
    algo_groups: Optional[str],
    force: bool,
    search_mode: str,
    search_threads: Optional[str],
    dry_run: bool,
    timeout: Optional[float],
    data_export: bool,
    mode: str,
    constraints: Optional[str],
    n_trials: Optional[int],
    backend_config: Optional[str],
    arrival_rate: Optional[float],
    duration: Optional[float],
    warmup: Optional[float],
    arrival_seed: Optional[int],
    range_radius: Optional[str],
    range_query_log: bool,
) -> None:
    """
    Main function to run the benchmark with the provided options.

    Parameters
    ----------
    subset_size : Optional[int]
        The number of subset rows of the dataset to build the index.
    count : int
        The number of nearest neighbors to search for.
    batch_size : int
        Number of query vectors to use in each query trial.
    dataset_configuration : Optional[str]
        Path to YAML configuration file for datasets.
    configuration : Optional[str]
        Path to YAML configuration file or directory for algorithms.
    dataset : str
        Name of the dataset to use.
    dataset_path : str
        Path to the dataset folder.
    build : bool
        Whether to build the indices.
    search : bool
        Whether to perform the search.
    search_device : Optional[str]
        'cpu' to search a GPU algorithm's saved indexes with its CPU
        counterpart; None to use the algorithm's own executable.
    algorithms : Optional[str]
        Comma-separated list of algorithm names to use.
    groups : str
        Comma-separated list of groups to consider.
    algo_groups : Optional[str]
        Comma-separated list of algorithm groups to consider.
    force : bool
        Whether to force the execution regardless of warnings.
    search_mode : str
        The mode of search to perform ('latency' or 'throughput').
    search_threads : Optional[str]
        The number of threads to use for throughput benchmark.
    dry_run : bool
        Whether to perform a dry run without actual execution.
    timeout : Optional[float]
        Seconds a run of a C++ benchmark executable may take for each index
        of the run (None: 3600; 0: no limit).
    data_export : bool
        Deprecated option for converting existing C++ JSON results to CSV.
    mode : str
        Benchmark mode: 'sweep' (exhaustive) or 'tune' (Optuna-based).
    constraints : Optional[str]
        Tune mode constraints as JSON string.
    n_trials : Optional[int]
        Number of Optuna trials for tune mode.
    arrival_rate : Optional[float]
        open_loop mode: the offered load in queries per second.
    duration : Optional[float]
        open_loop mode: measured seconds (default 10).
    warmup : Optional[float]
        open_loop mode: seconds at the start that are not measured
        (default 2).
    arrival_seed : Optional[int]
        open_loop mode: seed of the arrival process (default 7).
    range_radius : Optional[str]
        Range-search mode: the named radius of the dataset to search with.
    range_query_log : bool
        Range-search mode: write the per-query quality log next to the
        results.
    backend_config : Optional[str]
        Path to YAML config for non-C++ backends. If not provided,
        defaults to the C++ Google Benchmark backend. The YAML file
        must contain a 'backend' field (e.g., 'opensearch', 'elastic')
        and any backend-specific connection parameters (host, port, etc.).

    """
    if data_export:
        click.echo(
            "Warning: --data-export is deprecated because benchmark runs now "
            "export CSV automatically. Converting existing C++ JSON results.",
            err=True,
        )
        convert_json_to_csv_build(dataset, dataset_path)
        convert_json_to_csv_search(dataset, dataset_path)
        return

    # The CLI historically runs both phases when neither flag is specified.
    if not build and not search:
        build = search = True
    if search_device and build:
        raise click.UsageError(
            "--search-device only applies to search; pass --search without "
            "--build"
        )

    backend_type = "cpp_gbench"
    backend_kwargs = {}
    if backend_config:
        with open(backend_config, "r") as f:
            cfg = yaml.safe_load(f)
        if not isinstance(cfg, dict):
            raise ValueError(
                f"--backend-config must parse to a mapping, "
                f"got {type(cfg).__name__}"
            )
        if "backend" not in cfg:
            raise ValueError("--backend-config must include a 'backend' field")
        backend_type = cfg.pop("backend")
        backend_kwargs = cfg

    if range_radius and backend_type != "cpp_gbench":
        raise click.UsageError("--range-radius needs the C++ backend")
    if timeout is not None and backend_type != "cpp_gbench":
        raise click.UsageError("--timeout needs the C++ backend")
    if range_query_log and not range_radius:
        raise click.UsageError("--range-query-log needs --range-radius")
    open_loop = None
    open_loop_options = {
        "--arrival-rate": arrival_rate,
        "--duration": duration,
        "--warmup": warmup,
        "--arrival-seed": arrival_seed,
    }
    if search_mode != "open_loop":
        given = [k for k, v in open_loop_options.items() if v is not None]
        if given:
            raise click.UsageError(
                f"{', '.join(given)}: open_loop mode only "
                "(--search-mode open_loop)"
            )
    else:
        if not range_radius or arrival_rate is None:
            raise click.UsageError(
                "--search-mode open_loop needs --range-radius and --arrival-rate"
            )
        duration = 10.0 if duration is None else duration
        warmup = 2.0 if warmup is None else warmup
        arrival_seed = 7 if arrival_seed is None else arrival_seed
        if arrival_rate * (warmup + duration) > 2**24:
            raise click.UsageError(
                "open_loop: at most 2^24 arrivals per experiment "
                "(--arrival-rate x (--warmup + --duration))"
            )
        servers = (
            int(str(search_threads).split(":")[-1]) if search_threads else 1
        )
        open_loop = {
            "arrival_rate": arrival_rate,
            "duration": duration,
            "warmup": warmup,
            "seed": arrival_seed,
            "servers": servers,
        }

    orchestrator = BenchmarkOrchestrator(backend_type=backend_type)
    results = orchestrator.run_benchmark(
        mode=mode,
        constraints=json.loads(constraints) if constraints else None,
        n_trials=n_trials,
        dataset=dataset,
        dataset_path=dataset_path,
        build=build,
        search=search,
        force=force,
        dry_run=dry_run,
        count=count,
        batch_size=batch_size,
        search_mode=search_mode,
        search_threads=search_threads,
        dataset_configuration=dataset_configuration,
        algorithm_configuration=configuration,
        algorithms=algorithms,
        groups=groups,
        algo_groups=algo_groups,
        subset_size=subset_size,
        executable_dir=executable_dir,
        search_device=search_device,
        range_radius=range_radius,
        open_loop=open_loop,
        range_query_log=range_query_log,
        timeout_per_index=timeout,
        **backend_kwargs,
    )

    if dry_run:
        return

    if backend_type == "cpp_gbench":
        if build:
            convert_json_to_csv_build(dataset, dataset_path)
        if search:
            convert_json_to_csv_search(dataset, dataset_path)
    else:
        write_results_to_csv(results, dataset, dataset_path, count, batch_size)


if __name__ == "__main__":
    main()
