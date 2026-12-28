#!/usr/bin/env python
#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
import argparse
import importlib
import os
import shutil
import sys
import tempfile
import warnings

import yaml

from .._dataset_path import default_dataset_path
from .utils import (
    add_jitter,
    groundtruth_neighbors_filename,
    memmap_bin_file,
    offset_neighbor_indices,
    suffix_from_dtype,
    write_bin,
    write_groundtruth_neighbors,
)


def import_with_fallback(primary_lib, secondary_lib=None, alias=None):
    """
    Attempt to import a primary library, with an optional fallback to a
    secondary library.
    Optionally assigns the imported module to a global alias.

    Parameters
    ----------
    primary_lib : str
        Name of the primary library to import.
    secondary_lib : str, optional
        Name of the secondary library to use as a fallback. If `None`,
        no fallback is attempted.
    alias : str, optional
        Alias to assign the imported module globally.

    Returns
    -------
    module or None
        The imported module if successful; otherwise, `None`.

    Examples
    --------
    >>> xp = import_with_fallback('cupy', 'numpy')
    >>> mod = import_with_fallback('nonexistent_lib')
    >>> if mod is None:
    ...     print("Library not found.")
    """
    try:
        module = importlib.import_module(primary_lib)
    except ImportError:
        if secondary_lib is not None:
            try:
                module = importlib.import_module(secondary_lib)
            except ImportError:
                module = None
        else:
            module = None
    if alias and module is not None:
        globals()[alias] = module
    return module


xp = import_with_fallback("cupy", "numpy")
rmm = import_with_fallback("rmm")
gpu_system = False


def force_fallback_to_numpy():
    global xp, gpu_system
    xp = import_with_fallback("numpy")
    gpu_system = False
    warnings.warn(
        "Consider using a GPU-based system to greatly accelerate "
        " generating groundtruths using cuVS."
    )


if rmm is not None:
    gpu_system = True
    try:
        from rmm.allocators.cupy import rmm_cupy_allocator

        from cuvs.common import Resources
        from cuvs.neighbors.brute_force import build, search
    except ImportError:
        # RMM is available, cupy is available, but cuVS is not
        force_fallback_to_numpy()
else:
    # No RMM, no cuVS, but cupy is available
    force_fallback_to_numpy()


def generate_random_queries(n_queries, n_features, dtype=xp.float32):
    print("Generating random queries")
    if xp.issubdtype(dtype, xp.integer):
        queries = xp.random.randint(
            0, 255, size=(n_queries, n_features), dtype=dtype
        )
    else:
        queries = xp.random.uniform(size=(n_queries, n_features)).astype(dtype)
    return queries


def choose_random_queries(dataset, n_queries):
    print("Choosing random vector from dataset as query vectors")
    query_idx = xp.random.choice(
        dataset.shape[0], size=(n_queries,), replace=False
    )
    return dataset[query_idx, :]


def choose_random_queries_with_jitter(dataset, n_queries, seed=12345):
    """Pick ``n_queries`` random rows from ``dataset`` and add Gaussian jitter
    at scale ``0.1 * std(sample)``.
    """
    import numpy as _np

    print("Choosing random vectors from dataset and jittering with noise")
    rng = _np.random.default_rng(seed)
    n_rows = dataset.shape[0]
    # Sort indices so the memmap read is sequential rather than random-access.
    query_idx = _np.sort(rng.choice(n_rows, size=n_queries, replace=False))
    sampled = dataset[query_idx, :].astype(_np.float32, copy=True)

    return add_jitter(sampled, rng, normalize=False)


def cpu_search(dataset, queries, k, metric="squeclidean"):
    """
    Find the k nearest neighbors for each query point in the dataset using the
    specified metric.

    Parameters
    ----------
    dataset : numpy.ndarray
        An array of shape (n_samples, n_features) representing the dataset.
    queries : numpy.ndarray
        An array of shape (n_queries, n_features) representing the query
        points.
    k : int
        The number of nearest neighbors to find.
    metric : str, optional
        The distance metric to use. Can be 'squeclidean' or 'inner_product'.
        Default is 'squeclidean'.

    Returns
    -------
    distances : numpy.ndarray
        An array of shape (n_queries, k) containing the distances
        (for 'squeclidean') or similarities
        (for 'inner_product') to the k nearest neighbors for each query.
    indices : numpy.ndarray
        An array of shape (n_queries, k) containing the indices of the
        k nearest neighbors in the dataset for each query.

    """
    if metric == "squeclidean":
        diff = queries[:, xp.newaxis, :] - dataset[xp.newaxis, :, :]
        dist_sq = xp.sum(diff**2, axis=2)  # Shape: (n_queries, n_samples)

        indices = xp.argpartition(dist_sq, kth=k - 1, axis=1)[:, :k]
        distances = xp.take_along_axis(dist_sq, indices, axis=1)

        sorted_idx = xp.argsort(distances, axis=1)
        distances = xp.take_along_axis(distances, sorted_idx, axis=1)
        indices = xp.take_along_axis(indices, sorted_idx, axis=1)

    elif metric == "inner_product":
        similarities = xp.dot(
            queries, dataset.T
        )  # Shape: (n_queries, n_samples)

        neg_similarities = -similarities
        indices = xp.argpartition(neg_similarities, kth=k - 1, axis=1)[:, :k]
        distances = xp.take_along_axis(similarities, indices, axis=1)

        sorted_idx = xp.argsort(-distances, axis=1)

    else:
        raise ValueError(
            "Unsupported metric in cuvs-bench-cpu. "
            "Use 'squeclidean' or 'inner_product' or use the GPU package"
            "to use any distance supported by cuVS."
        )

    distances = xp.take_along_axis(distances, sorted_idx, axis=1)
    indices = xp.take_along_axis(indices, sorted_idx, axis=1)

    return distances, indices


def calc_truth(dataset, queries, k, metric="sqeuclidean"):
    n_samples = dataset.shape[0]
    n = 500000  # batch size for processing neighbors
    i = 0
    indices = None
    distances = None
    queries = xp.asarray(queries, dtype=xp.float32)

    if gpu_system:
        resources = Resources()

    while i < n_samples:
        print("Step {0}/{1}:".format(i // n, n_samples // n))
        n_batch = n if i + n <= n_samples else n_samples - i

        X = xp.asarray(dataset[i : i + n_batch, :], xp.float32)

        if gpu_system:
            index = build(X, metric=metric, resources=resources)
            D, Ind = search(index, queries, k, resources=resources)
            resources.sync()
        else:
            D, Ind = cpu_search(X, queries, k, metric=metric)

        D, Ind = xp.asarray(D), xp.asarray(Ind)
        Ind = offset_neighbor_indices(Ind, i, n_samples)

        if distances is None:
            distances = D
            indices = Ind
        else:
            distances = xp.concatenate([distances, D], axis=1)
            indices = xp.concatenate([indices, Ind], axis=1)
            sort_keys = -distances if metric == "inner_product" else distances
            idx = xp.argsort(sort_keys, axis=1)[:, :k]
            distances = xp.take_along_axis(distances, idx, axis=1)
            indices = xp.take_along_axis(indices, idx, axis=1)

        i += n_batch

    return distances, indices


def apply_dataset_configuration(args, parser):
    """Resolve a named cuvs_bench dataset, keeping explicit CLI overrides."""
    root = args.dataset_path or default_dataset_path()
    try:
        with open(args.dataset_configuration) as stream:
            entries = yaml.safe_load(stream)
        if not isinstance(entries, list):
            parser.error("Expected a list of datasets")
        matches = [
            entry
            for entry in entries
            if isinstance(entry, dict) and entry.get("name") == args.dataset
        ]
        if len(matches) != 1:
            parser.error(
                f"Expected exactly one dataset named {args.dataset!r}"
            )
        config = matches[0]
        args.dataset = os.path.join(root, config["base_file"])
        args.config_query = os.path.join(root, config["query_file"])
        if args.output is None and any(
            value is not None
            for value in (
                args.queries,
                args.rows,
                args.cols,
                args.metric,
                args.dtype,
            )
        ):
            parser.error("Use a separate --output directory for overrides")
        if args.queries is None:
            args.queries = args.config_query
        if args.rows is None:
            args.rows = config.get("subset_size")
        if args.metric is None:
            distance = config["distance"]
            args.metric = (
                "sqeuclidean" if distance == "euclidean" else distance
            )
        neighbors = os.path.join(root, config["groundtruth_neighbors_file"])
        if "groundtruth_distances_file" in config:
            distances = os.path.join(
                root, config["groundtruth_distances_file"]
            )
        elif os.path.basename(neighbors) == "groundtruth.neighbors.ibin":
            distances = os.path.join(
                os.path.dirname(neighbors), "groundtruth.distances.fbin"
            )
        else:
            distances = neighbors + ".distances.fbin"
        if args.output is not None:
            args.protected = [neighbors, distances]
        else:
            args.neighbors = neighbors
            args.distances = distances
            args.output = os.path.dirname(neighbors)
    except (OSError, yaml.YAMLError, KeyError, TypeError) as exc:
        parser.error(f"Invalid dataset configuration: {exc}")
    if args.rows is not None and (
        type(args.rows) is not int or args.rows <= 0
    ):
        parser.error("Expected a positive subset size")
    return config.get("dims")


def main():
    if gpu_system and xp.__name__ == "cupy":
        pool = rmm.mr.PoolMemoryResource(
            rmm.mr.CudaMemoryResource(), initial_pool_size=2**30
        )
        rmm.mr.set_current_device_resource(pool)
        xp.cuda.set_allocator(rmm_cupy_allocator)
    else:
        # RMM is available, but cupy is not
        force_fallback_to_numpy()

    parser = argparse.ArgumentParser(
        prog="generate_groundtruth",
        description="Generate true neighbors using exact NN search. "
        "The input and output files are in big-ann-benchmark's binary format.",
        epilog="""Example usage
    # With existing query file
    python -m cuvs_bench.generate_groundtruth /dataset/base.fbin \
--output=groundtruth_dir --queries=/dataset/query.public.10K.fbin

    # With randomly generated queries
    python -m cuvs_bench.generate_groundtruth /dataset/base.fbin \
--output=groundtruth_dir --queries=random --n_queries=10000

    # Using only a subset of the dataset. Define queries by randomly
    # selecting vectors from the (subset of the) dataset.
    python -m cuvs_bench.generate_groundtruth /dataset/base.fbin \
--rows=2000000 --cols=128 --output=groundtruth_dir \
--queries=random-choice --n_queries=10000

    # Jittered queries (following the logic of cuvs_bench.synthesize_dataset)
    python -m cuvs_bench.generate_groundtruth /dataset/base.fbin \
--output=groundtruth_dir --queries=random-jitter --n_queries=10000
    """,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "dataset_file", nargs="?", help="input dataset file name"
    )
    source.add_argument(
        "--dataset", help="dataset name in the YAML configuration"
    )
    parser.add_argument(
        "--dataset-configuration", help="benchmark dataset YAML file"
    )
    parser.add_argument(
        "--dataset-path",
        help="root for paths in the YAML file (default RAPIDS_DATASET_ROOT_DIR or cuvs_bench/run/datasets)",
    )
    parser.set_defaults(neighbors=None, distances=None, protected=())
    parser.add_argument(
        "--queries",
        type=str,
        help="Queries file name, or one of 'random-choice', 'random-jitter', "
        "or 'random' (default). 'random-choice': select n_queries vectors "
        "from the input dataset. 'random-jitter': same as 'random-choice', "
        "but add std-relative Gaussian noise to each query. 'random': generate "
        "n_queries as uniform random numbers.",
    )
    parser.add_argument(
        "--output",
        type=str,
        help="output directory name (default current dir)",
    )

    parser.add_argument(
        "--n_queries",
        type=int,
        default=10000,
        help="Number of queries to generate (if no query file is given). "
        "Default: 10000.",
    )

    parser.add_argument(
        "-N",
        "--rows",
        default=None,
        type=int,
        help="use only first N rows from dataset, by default the whole "
        "dataset is used",
    )
    parser.add_argument(
        "-D",
        "--cols",
        default=None,
        type=int,
        help="number of features (dataset columns). "
        "Default: read from dataset file.",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        help="Dataset dtype. When not specified, then derived from extension."
        " Supported types: 'float32', 'float16', 'uint8', 'int8'",
    )

    parser.add_argument(
        "-k",
        type=int,
        default=100,
        help="Number of neighbors (per query) to calculate",
    )
    parser.add_argument(
        "--metric",
        type=str,
        help="Metric to use while calculating distances. Valid metrics are "
        "those that are accepted by cuvs.neighbors.brute_force.knn. Most"
        " commonly used with cuVS are 'sqeuclidean' and 'inner_product'",
    )

    if len(sys.argv) == 1:
        parser.print_help()
        sys.exit(1)
    args = parser.parse_args()
    if (args.dataset_configuration is None) != (args.dataset is None):
        parser.error("Use --dataset and --dataset-configuration together")
    if args.dataset_path and not args.dataset_configuration:
        parser.error("--dataset-path requires --dataset-configuration")
    dims = None
    if args.dataset_configuration is not None:
        dims = apply_dataset_configuration(args, parser)
    else:
        args.dataset = args.dataset_file
    args.queries = args.queries or "random"
    args.output = args.output or ""
    args.metric = args.metric or "sqeuclidean"

    if args.rows is not None:
        print("Reading subset of the data, nrows=", args.rows)
    else:
        print("Reading whole dataset")

    # Load input data
    dataset = memmap_bin_file(
        args.dataset,
        args.dtype,
        shape=(args.rows, None if args.dataset_configuration else args.cols),
    )
    n_features = dataset.shape[1]
    if dims is not None and dims != n_features:
        parser.error(
            f"Configured dims {dims} do not match {n_features} columns"
        )
    if args.dataset_configuration and args.cols is not None:
        if not 1 <= args.cols <= n_features:
            parser.error(f"Expected --cols between 1 and {n_features}")
        # Slice after mapping so each vector keeps its original row stride.
        dataset = dataset[:, : args.cols]
        n_features = args.cols
    dtype = dataset.dtype

    print(
        "Dataset size {:6.1f} GB, shape {}, dtype {}".format(
            dataset.size * dataset.dtype.itemsize / 1e9,
            dataset.shape,
            xp.dtype(dtype),
        )
    )

    if len(args.output) > 0:
        os.makedirs(args.output, exist_ok=True)

    queries_filename = None
    if args.queries in {"random", "random-choice", "random-jitter"}:
        if args.n_queries is None:
            raise RuntimeError(
                "n_queries must be given to generate random queries"
            )
        if args.queries == "random":
            queries = generate_random_queries(
                args.n_queries, n_features, dtype
            )
        elif args.queries == "random-choice":
            queries = choose_random_queries(dataset, args.n_queries)
        elif args.queries == "random-jitter":
            queries = choose_random_queries_with_jitter(
                dataset, args.n_queries
            )

        queries_filename = os.path.join(
            args.output, "queries" + suffix_from_dtype(queries.dtype)
        )
    else:
        print("Reading queries from file", args.queries)
        queries = memmap_bin_file(args.queries, dtype)

    if queries.shape[1] != n_features:
        parser.error("Query and base dimensions must match")
    n_base = dataset.shape[0]
    neighbors = args.neighbors or os.path.join(
        args.output, groundtruth_neighbors_filename(n_base)
    )
    distances_path = args.distances or os.path.join(
        args.output, "groundtruth.distances.fbin"
    )
    if args.dataset_configuration:
        expected = os.path.splitext(groundtruth_neighbors_filename(n_base))[1]
        if not neighbors.endswith(expected):
            parser.error(f"Expected {expected} neighbors for {n_base} rows")
        if not distances_path.endswith(".fbin"):
            parser.error("Expected .fbin distances")

        inputs = [
            args.dataset,
            args.dataset_configuration,
            args.config_query,
            *args.protected,
        ]
        outputs = [neighbors, distances_path]
        if queries_filename is None:
            inputs.append(args.queries)
        else:
            outputs.append(queries_filename)
        for output in outputs:
            if os.path.islink(output) or (
                os.path.exists(output) and os.stat(output).st_nlink > 1
            ):
                parser.error(f"Refusing to overwrite linked output: {output}")
            if os.path.exists(output) and (
                not os.path.isfile(output) or not os.access(output, os.W_OK)
            ):
                parser.error(f"Expected writable output file: {output}")
            for path in inputs:
                if os.path.realpath(output) == os.path.realpath(path) or (
                    os.path.exists(output)
                    and os.path.exists(path)
                    and os.path.samefile(output, path)
                ):
                    parser.error(f"Conflicting output path: {output}")
            inputs.append(output)

    if queries_filename is not None:
        print("Writing queries file", queries_filename)
        write_bin(queries_filename, queries)

    print("Calculating true nearest neighbors")
    distances, indices = calc_truth(dataset, queries, args.k, args.metric)
    if args.distances:
        os.makedirs(os.path.dirname(args.distances) or ".", exist_ok=True)
    if not args.dataset_configuration:
        write_groundtruth_neighbors(neighbors, indices, n_base)
        write_bin(distances_path, distances.astype(xp.float32))
        return

    # Finish both writes before publishing either file. Publish the IDs
    # consumed by the C++ recall calculation last.
    with (
        tempfile.TemporaryDirectory(
            dir=os.path.dirname(neighbors) or "."
        ) as ids_dir,
        tempfile.TemporaryDirectory(
            dir=os.path.dirname(distances_path) or "."
        ) as scores_dir,
    ):
        ids = os.path.join(ids_dir, os.path.basename(neighbors))
        scores = os.path.join(scores_dir, os.path.basename(distances_path))
        write_groundtruth_neighbors(ids, indices, n_base)
        write_bin(scores, distances.astype(xp.float32))
        for staged, target in ((scores, distances_path), (ids, neighbors)):
            if os.path.exists(target):
                # Keep the existing inode, including ownership and ACLs.
                shutil.copyfile(staged, target)
            else:
                os.replace(staged, target)


if __name__ == "__main__":
    main()
