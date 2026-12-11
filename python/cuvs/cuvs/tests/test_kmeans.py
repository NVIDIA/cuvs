# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import numpy as np
import pytest
from pylibraft.common import device_ndarray

from cuvs.cluster.kmeans import (
    KMeansParams,
    cluster_cost,
    fit,
    predict,
)
from cuvs.common import Resources
from cuvs.distance import pairwise_distance


@pytest.mark.parametrize("n_rows", [100])
@pytest.mark.parametrize("n_cols", [5, 25])
@pytest.mark.parametrize("n_clusters", [5, 15])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("hierarchical", [True, False])
def test_kmeans_fit(n_rows, n_cols, n_clusters, dtype, hierarchical):
    if hierarchical and dtype == np.float64:
        pytest.skip("hierarchical kmeans doesn't support float64")

    # generate some random input points / centroids
    X_host = np.random.random_sample((n_rows, n_cols)).astype(dtype)
    centroids = device_ndarray(X_host[:n_clusters])
    X = device_ndarray(X_host)

    # compute the inertia, before fitting centroids
    original_inertia = cluster_cost(X, centroids)

    params = KMeansParams(n_clusters=n_clusters, hierarchical=hierarchical)

    # fit the centroids, make sure inertia has gone down
    centroids, inertia, n_iter = fit(params, X, centroids)
    assert n_iter >= 1

    # balanced kmeans doesn't return inertia
    if not hierarchical:
        assert inertia < original_inertia
        assert np.allclose(cluster_cost(X, centroids), inertia, rtol=1e-6)

    # make sure the prediction for each centroid is the centroid itself
    labels, inertia = predict(params, centroids, centroids)
    assert np.all(labels.copy_to_host() == np.arange(labels.shape[0]))


def _make_blobs(n_rows, n_cols, n_clusters, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-10, 10, size=(n_clusters, n_cols))
    truth = rng.integers(0, n_clusters, size=n_rows)
    X = centers[truth] + rng.normal(scale=1.0, size=(n_rows, n_cols))
    return X, truth


def _nearest(X, centroids):
    d = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(-1)
    return d.argmin(axis=1), d.min(axis=1)


@pytest.mark.parametrize("n_rows", [2000])
@pytest.mark.parametrize("n_cols", [8, 64])
@pytest.mark.parametrize("n_clusters", [4, 16])
@pytest.mark.parametrize("init_method", ["KMeansPlusPlus", "Random"])
@pytest.mark.parametrize("weighted", [False, True])
def test_kmeans_fp16_fit_predict(
    n_rows, n_cols, n_clusters, init_method, weighted
):
    X64, _ = _make_blobs(n_rows, n_cols, n_clusters)
    X_host = X64.astype(np.float16)
    X = device_ndarray(X_host)
    # The FP16 path must agree with the FP32 path on the FP16-rounded data.
    X32 = device_ndarray(X_host.astype(np.float32))

    weights_host = None
    weights = None
    if weighted:
        weights_host = (
            np.random.default_rng(1)
            .uniform(0.5, 1.5, size=n_rows)
            .astype(np.float32)
        )
        weights = device_ndarray(weights_host)

    params = KMeansParams(
        n_clusters=n_clusters, init_method=init_method, n_init=3
    )
    centroids, fit_inertia, n_iter = fit(params, X, sample_weights=weights)
    assert n_iter >= 1
    assert centroids.dtype == np.float32
    assert centroids.shape == (n_clusters, n_cols)

    # fit reports the (normalized-weight) cost against its FP32 centroids.
    distances = pairwise_distance(X32, centroids, metric="sqeuclidean")
    min_dist = distances.copy_to_host().min(axis=1).astype(np.float64)
    w = (
        1.0
        if weights_host is None
        else weights_host * n_rows / weights_host.sum()
    )
    assert np.isclose(fit_inertia, (min_dist * w).sum(), rtol=1e-4)

    labels, inertia = predict(
        params, X, centroids, sample_weights=weights, normalize_weight=False
    )
    labels32, inertia32 = predict(
        params, X32, centroids, sample_weights=weights, normalize_weight=False
    )
    assert labels.dtype == np.int32
    labels = labels.copy_to_host()
    np.testing.assert_array_equal(labels, labels32.copy_to_host())
    assert np.isclose(inertia, inertia32, rtol=1e-5)

    ref_labels, _ = _nearest(
        X_host.astype(np.float64), centroids.copy_to_host().astype(np.float64)
    )
    assert np.mean(labels == ref_labels) > 0.999


def test_kmeans_fp16_matches_fp32():
    X64, _ = _make_blobs(4000, 32, 8, seed=3)
    X16 = X64.astype(np.float16)
    init = X16[:: 4000 // 8][:8].astype(np.float32)

    params = KMeansParams(n_clusters=8, init_method="Array", max_iter=50)
    c16, i16, _ = fit(params, device_ndarray(X16), device_ndarray(init.copy()))
    c32, i32, _ = fit(
        params,
        device_ndarray(X16.astype(np.float32)),
        device_ndarray(init.copy()),
    )
    assert np.allclose(c16.copy_to_host(), c32.copy_to_host(), atol=1e-2)
    assert np.isclose(i16, i32, rtol=1e-3)

    l16, _ = predict(params, device_ndarray(X16), c16)
    l32, _ = predict(params, device_ndarray(X16.astype(np.float32)), c32)
    assert np.mean(l16.copy_to_host() == l32.copy_to_host()) > 0.999


@pytest.mark.parametrize(
    "n_rows,n_cols,n_clusters", [(2000, 16, 8), (20000, 13, 100)]
)
@pytest.mark.parametrize("metric", ["sqeuclidean", "inner_product"])
def test_kmeans_fp16_hierarchical(n_rows, n_cols, n_clusters, metric):
    X64, _ = _make_blobs(n_rows, n_cols, n_clusters, seed=5)
    X16 = X64.astype(np.float16)
    X = device_ndarray(X16)
    # The FP16 path must agree with the FP32 path on the FP16-rounded data.
    X32 = device_ndarray(X16.astype(np.float32))
    params = KMeansParams(
        n_clusters=n_clusters, hierarchical=True, metric=metric
    )

    centroids, inertia, n_iter = fit(params, X)
    assert centroids.dtype == np.float32
    assert centroids.shape == (n_clusters, n_cols)
    assert np.isfinite(centroids.copy_to_host()).all()
    assert n_iter == params.hierarchical_n_iters
    # Balanced fit reports the cluster cost against its FP32 centroids, as for FP32 input.
    assert inertia > 0
    assert np.isclose(inertia, cluster_cost(X32, centroids), rtol=1e-4)

    labels, _ = predict(params, X, centroids)
    labels32, _ = predict(params, X32, centroids)
    labels = labels.copy_to_host()
    np.testing.assert_array_equal(labels, labels32.copy_to_host())
    assert labels.min() >= 0 and labels.max() < n_clusters

    if metric == "sqeuclidean":
        ref_labels, _ = _nearest(
            X16.astype(np.float64), centroids.copy_to_host().astype(np.float64)
        )
        assert np.mean(labels == ref_labels) > 0.999


def test_kmeans_fp16_invalid_inputs():
    X16 = np.random.random_sample((100, 8)).astype(np.float16)
    params = KMeansParams(n_clusters=4)
    with pytest.raises(ValueError, match="device"):
        fit(params, X16)

    X = device_ndarray(X16)
    with pytest.raises(TypeError):
        fit(params, X, device_ndarray(X16[:4].copy()))
    centroids, _, _ = fit(params, X)
    with pytest.raises(TypeError):
        predict(params, X, device_ndarray(X16[:4].copy()))
    with pytest.raises(TypeError):
        predict(
            params,
            X,
            centroids,
            sample_weights=device_ndarray(np.ones(100, dtype=np.float16)),
        )


@pytest.mark.parametrize("n_rows", [100])
@pytest.mark.parametrize("n_cols", [5, 25])
@pytest.mark.parametrize("n_clusters", [4, 15])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_cluster_cost(n_rows, n_cols, n_clusters, dtype):
    X = np.random.random_sample((n_rows, n_cols)).astype(dtype)
    X_device = device_ndarray(X)

    centroids = X[:n_clusters]
    centroids_device = device_ndarray(centroids)

    inertia = cluster_cost(X_device, centroids_device)

    # compute the nearest centroid to each sample
    distances = pairwise_distance(
        X_device, centroids_device, metric="sqeuclidean"
    ).copy_to_host()
    cluster_ids = np.argmin(distances, axis=1)

    cluster_distances = np.take_along_axis(
        distances, cluster_ids[:, None], axis=1
    )

    # need reduced tolerance for float32
    tol = 1e-3 if dtype == np.float32 else 1e-6
    assert np.allclose(inertia, sum(cluster_distances), rtol=tol, atol=tol)


@pytest.mark.parametrize("n_rows", [1000, 5000])
@pytest.mark.parametrize("n_cols", [10, 100])
@pytest.mark.parametrize("n_clusters", [8, 16])
@pytest.mark.parametrize("device_buffer_samples", [0, 100, 239, 500])
@pytest.mark.parametrize("dtype", [np.float64])
@pytest.mark.parametrize("weighted", [False, True])
def test_fit_host_matches_fit_device(
    n_rows, n_cols, n_clusters, device_buffer_samples, dtype, weighted
):
    """
    Test that fit() with host (numpy) data produces the same centroids as
    fit() with device data, when given the same initial centroids.
    Optionally tests with non-uniform sample weights.
    """
    rng = np.random.default_rng(99)
    X_host = rng.random((n_rows, n_cols)).astype(dtype)

    centroid_indices = rng.choice(n_rows, size=n_clusters, replace=False)
    initial_centroids_host = X_host[centroid_indices].copy()

    if weighted:
        sample_weights_host = rng.uniform(0.5, 2.0, size=n_rows).astype(dtype)
        sample_weights_device = device_ndarray(sample_weights_host)
    else:
        sample_weights_host = None
        sample_weights_device = None

    params_device = KMeansParams(
        n_clusters=n_clusters,
        init_method="Array",
        max_iter=20,
        tol=1e-10,
    )
    centroids_regular, inertia_regular, _ = fit(
        params_device,
        device_ndarray(X_host),
        device_ndarray(initial_centroids_host.copy()),
        sample_weights=sample_weights_device,
    )
    centroids_regular = centroids_regular.copy_to_host()

    params_host = KMeansParams(
        n_clusters=n_clusters,
        init_method="Array",
        max_iter=20,
        tol=1e-10,
        device_buffer_samples=device_buffer_samples,
    )
    centroids_batched, inertia_batched, _ = fit(
        params_host,
        X_host,
        centroids=device_ndarray(initial_centroids_host.copy()),
        sample_weights=sample_weights_host,
    )
    centroids_batched = centroids_batched.copy_to_host()

    assert np.allclose(
        centroids_regular, centroids_batched, rtol=1e-3, atol=1e-3
    ), f"max diff: {np.max(np.abs(centroids_regular - centroids_batched))}"

    assert np.allclose(
        inertia_regular, inertia_batched, rtol=1e-3, atol=1e-3
    ), f"max diff: {np.max(np.abs(inertia_regular - inertia_batched))}"


def test_fit_host_with_stream_pool_setter():
    X = np.zeros((128, 2), dtype=np.float32)
    X[64:] = 10
    initial_centroids = device_ndarray(
        np.array([[0, 0], [10, 10]], dtype=np.float32)
    )
    params = KMeansParams(
        n_clusters=2,
        init_method="Array",
        device_buffer_samples=16,
        max_iter=10,
    )
    resources = Resources()
    resources.set_stream_pool(2)

    centroids, inertia, n_iter = fit(
        params, X, initial_centroids, resources=resources
    )
    resources.sync()

    assert n_iter >= 1
    assert np.isfinite(inertia)
    assert np.allclose(centroids.copy_to_host(), [[0, 0], [10, 10]], atol=1e-3)
