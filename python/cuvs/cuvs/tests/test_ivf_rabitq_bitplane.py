# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import gc
import os
import pathlib
import tempfile

import cupy as cp
import cupyx
import numpy as np
import pytest
from pylibraft.common import device_ndarray

from cuvs.common.exceptions import CuvsException
from cuvs.neighbors import filters, ivf_rabitq, range_calibration

METRICS = ["sqeuclidean", "inner_product", "cosine"]


def to_np(x):
    return cp.asnumpy(cp.asarray(x))


def brute_force(dataset, queries, metric):
    """fp64 distances (similarities for inner_product) [n_queries, n]."""
    x = dataset.astype(np.float64)
    q = queries.astype(np.float64)
    if metric == "inner_product":
        return q @ x.T
    if metric == "cosine":
        xn = np.linalg.norm(x, axis=1)
        qn = np.linalg.norm(q, axis=1)
        return 1.0 - (q @ x.T) / np.outer(qn, xn)
    d = (q * q).sum(1)[:, None] + (x * x).sum(1)[None, :] - 2.0 * (q @ x.T)
    return np.maximum(d, 0.0)


def within(metric, d, r):
    return d >= r if metric == "inner_product" else d <= r


def kth_radius(dist, metric, k):
    """The median over queries of the k-th neighbor's distance."""
    if metric == "inner_product":
        kth = -np.partition(-dist, k - 1, axis=1)[:, k - 1]
    else:
        kth = np.partition(dist, k - 1, axis=1)[:, k - 1]
    return float(np.median(kth))


def rows(distances, indices, row_offsets):
    d, i, o = to_np(distances), to_np(indices), to_np(row_offsets)
    assert o[0] == 0 and o[-1] == i.shape[0] == d.shape[0]
    return [
        (i[o[q] : o[q + 1]], d[o[q] : o[q + 1]]) for q in range(len(o) - 1)
    ]


def tie_band(dataset, queries, metric):
    """
    Per-pair bound [n_queries, n] on the error of the search's fp32
    arithmetic (the bounds of the C++ tests' fp64 reference): gamma_(D+2) d
    for "sqeuclidean", gamma_D sum |q x| for "inner_product", 2 gamma_(D+6)
    for "cosine", with gamma_n = n u / (1 - n u) and u = 2^-24.
    """
    n_cols = dataset.shape[1]

    def gamma(n):
        u = 2.0**-24
        return n * u / (1.0 - n * u)

    if metric == "inner_product":
        x = np.abs(dataset.astype(np.float64))
        q = np.abs(queries.astype(np.float64))
        return gamma(n_cols) * (q @ x.T)
    if metric == "cosine":
        return np.full((len(queries), len(dataset)), 2.0 * gamma(n_cols + 6))
    return gamma(n_cols + 2) * brute_force(dataset, queries, "sqeuclidean")


def check(result, dist, metric, radii, tol, exact, keep=None):
    """
    Exact mode: no pair outside the radius (beyond the per-pair tie band
    ``tol``), every sure pair but a few (the failure probability) found, the
    distances within their bounds. Code estimates: a few pairs may fall on
    the wrong side.
    """
    missed = wrong = total = 0
    for q, (ids, ds) in enumerate(rows(*result)):
        r = radii[q] if np.ndim(radii) else radii
        assert np.all(np.diff(ids) > 0), "rows are sorted by index"
        expected = within(metric, dist[q], r)
        maybe = np.abs(dist[q] - r) <= tol[q]
        if keep is not None:
            expected &= keep
            assert keep[ids].all(), "a filtered row is returned"
        sure = np.flatnonzero(expected & ~maybe)
        total += len(sure)
        missed += int((~np.isin(sure, ids)).sum())
        wrong += int((~(expected | maybe)[ids]).sum())
        if exact:
            # the search's error bound, plus the rounding of the fp32 distance
            err = np.abs(ds.astype(np.float64) - dist[q][ids])
            bound = tol[q][ids] + 2.0**-22 * np.abs(dist[q][ids]) + 1e-30
            assert (err <= bound).all(), f"query {q}: distance off its bound"
    assert total > 0
    assert missed <= max(1, total // 1000), f"{missed} of {total} missed"
    if exact:
        assert wrong == 0, f"{wrong} pairs outside the radius"
    else:
        assert wrong <= max(2, total // 1000), f"{wrong} pairs outside"


def make_data(n_rows, n_cols, n_queries, seed=0, n_clusters=12):
    """Gaussian clusters; the queries come from the same clusters."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, n_cols)).astype(np.float32)
    labels = rng.integers(0, n_clusters, n_rows + n_queries)
    x = centers[labels] + 0.35 * rng.standard_normal(
        (n_rows + n_queries, n_cols)
    ).astype(np.float32)
    return x[:n_rows].copy(), x[n_rows:].copy()


def assert_same(a, b):
    for x, y in zip(a, b):
        np.testing.assert_array_equal(to_np(x), to_np(y))


@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("n_cols", [64, 100])
@pytest.mark.parametrize("exact", [True, False])
def test_range_search(metric, n_cols, exact):
    """Exact and code-estimate searches match fp64 brute force, per metric.

    Also at a padded dimension (100); the getters describe the build.
    """
    n_rows, n_queries = 3000, 30
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=n_cols)
    index = ivf_rabitq.build_bitplane(
        ivf_rabitq.BitplaneIndexParams(n_lists=24, metric=metric),
        device_ndarray(dataset),
    )
    assert index.trained and index.has_rows
    assert index.metric == metric
    assert (len(index), index.dim, index.n_lists) == (n_rows, n_cols, 24)
    assert index.dtype == np.float32
    dist = brute_force(dataset, queries, metric)
    radius = kth_radius(dist, metric, 30)
    result = ivf_rabitq.range_search(
        ivf_rabitq.RangeSearchParams(exact=exact),
        index,
        device_ndarray(queries),
        radius,
    )
    check(
        result,
        dist,
        metric,
        radius,
        tie_band(dataset, queries, metric),
        exact,
    )


@pytest.mark.parametrize("level_bits", [[2, 2, 2], [1, 2, 3], [4], [2, 4]])
def test_level_schedules_and_half_rows(level_bits):
    """Uneven level schedules, float16 rows and fp16 factors stay exact."""
    n_rows, n_cols, n_queries = 2500, 96, 20
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=7)
    dataset = dataset.astype(np.float16)
    params = ivf_rabitq.BitplaneIndexParams(
        n_lists=16,
        metric="inner_product",
        bits_per_dim=sum(level_bits),
        level_bits=level_bits,
        level0_factors="float16",
    )
    assert params.level_bits == level_bits
    assert params.level0_factors == "float16"
    index = ivf_rabitq.build_bitplane(params, device_ndarray(dataset))
    assert index.level_bits == level_bits
    assert index.dtype == np.float16
    dist = brute_force(dataset, queries, "inner_product")
    radius = kth_radius(dist, "inner_product", 25)
    result = ivf_rabitq.range_search(
        ivf_rabitq.RangeSearchParams(exact=True),
        index,
        device_ndarray(queries),
        radius,
    )
    check(
        result,
        dist,
        "inner_product",
        radius,
        tie_band(dataset, queries, "inner_product"),
        exact=True,
    )


def test_params():
    """Parameters hold the library defaults and set values; bad names raise."""
    p = ivf_rabitq.BitplaneIndexParams()
    assert p.n_lists == 1024 and p.metric == "sqeuclidean"
    assert p.bits_per_dim == 6 and p.level_bits == []
    assert p.level0_factors == "float32" and p.rotation == "haar"
    assert p.refine_records == "aligned"
    assert p.kmeans_n_iters == 20 and p.max_train_points_per_cluster == 256
    assert p.kmeans_type == "balanced"
    assert p.fast_quantize and p.seed == 12345
    assert p.device_levels == 0 and p.id_map == "device"
    assert p.batch_size == 65536
    p = ivf_rabitq.BitplaneIndexParams(
        n_lists=8,
        metric="cosine",
        rotation="fht_kac",
        fast_quantize=False,
        seed=3,
        device_levels=1,
        id_map="host",
        batch_size=1000,
        kmeans_n_iters=5,
        kmeans_type="lloyd",
        max_train_points_per_cluster=64,
        refine_records="packed",
    )
    assert (p.n_lists, p.metric, p.rotation) == (8, "cosine", "fht_kac")
    assert p.refine_records == "packed"
    assert (p.fast_quantize, p.seed, p.device_levels) == (False, 3, 1)
    assert (p.id_map, p.batch_size, p.kmeans_n_iters) == ("host", 1000, 5)
    assert p.max_train_points_per_cluster == 64 and p.kmeans_type == "lloyd"
    with pytest.raises(ValueError):
        ivf_rabitq.BitplaneIndexParams(kmeans_type="kmeans++")
    with pytest.raises(ValueError):
        ivf_rabitq.BitplaneIndexParams(rotation="dense")
    with pytest.raises(ValueError):
        ivf_rabitq.BitplaneIndexParams(id_map="disk")
    with pytest.raises(ValueError):
        ivf_rabitq.BitplaneIndexParams(refine_records="tight")
    with pytest.raises(ValueError):
        ivf_rabitq.BitplaneIndexParams(level_bits=[1] * 9)
    s = ivf_rabitq.RangeSearchParams()
    assert s.failure_probability == pytest.approx(1e-5)
    assert not s.exact and s.kernel == "auto"
    assert (s.band_capacity, s.max_batch, s.capacity_hint) == (0, 0, 0)
    assert s.scan_group_size == 0
    assert s.max_k == 0 and not s.exact_totals and not s.exact_regroup
    s = ivf_rabitq.RangeSearchParams(
        failure_probability=1e-3,
        exact=True,
        band_capacity=64,
        max_batch=7,
        capacity_hint=10,
        kernel="dp4a",
        scan_group_size=2,
        max_k=9,
        exact_totals=True,
        exact_regroup=True,
    )
    assert (s.failure_probability, s.exact, s.kernel) == (1e-3, True, "dp4a")
    assert (s.band_capacity, s.max_batch, s.capacity_hint) == (64, 7, 10)
    assert s.scan_group_size == 2
    assert s.max_k == 9 and s.exact_totals and s.exact_regroup
    with pytest.raises(ValueError):
        ivf_rabitq.RangeSearchParams(kernel="tensor")


def test_search_params_do_not_change_the_answer():
    """capacity_hint, max_batch, band_capacity and kernel keep the answer."""
    n_rows, n_cols, n_queries = 3000, 64, 40
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=2)
    index = ivf_rabitq.build_bitplane(
        ivf_rabitq.BitplaneIndexParams(n_lists=16), device_ndarray(dataset)
    )
    dist = brute_force(dataset, queries, "sqeuclidean")
    radius = kth_radius(dist, "sqeuclidean", 40)
    q_dev = device_ndarray(queries)
    base = ivf_rabitq.range_search(
        ivf_rabitq.RangeSearchParams(exact=True), index, q_dev, radius
    )
    check(
        base,
        dist,
        "sqeuclidean",
        radius,
        tie_band(dataset, queries, "sqeuclidean"),
        exact=True,
    )
    for kwargs in (
        dict(capacity_hint=1),
        dict(max_batch=7),
        dict(band_capacity=64),  # incomplete queries are searched again
        dict(kernel="dp4a", scan_group_size=2),
    ):
        other = ivf_rabitq.range_search(
            ivf_rabitq.RangeSearchParams(exact=True, **kwargs),
            index,
            q_dev,
            radius,
        )
        assert_same(base, other)


def test_radius_forms():
    """Host, device, scalar and per-query radii give the same answers."""
    n_rows, n_cols, n_queries = 3000, 64, 30
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=4)
    index = ivf_rabitq.build_bitplane(
        ivf_rabitq.BitplaneIndexParams(n_lists=16), device_ndarray(dataset)
    )
    dist = brute_force(dataset, queries, "sqeuclidean")
    radii = np.array(
        [
            kth_radius(dist[q : q + 1], "sqeuclidean", 5 + q)
            for q in range(n_queries)
        ],
        dtype=np.float32,
    )
    params = ivf_rabitq.RangeSearchParams(exact=True)
    q_dev = device_ndarray(queries)
    on_device = ivf_rabitq.range_search(
        params, index, q_dev, device_ndarray(radii)
    )
    on_host = ivf_rabitq.range_search(params, index, q_dev, radii)
    check(
        on_device,
        dist,
        "sqeuclidean",
        radii,
        tie_band(dataset, queries, "sqeuclidean"),
        exact=True,
    )
    assert_same(on_device, on_host)
    scalar = ivf_rabitq.range_search(params, index, q_dev, float(radii[0]))
    same = ivf_rabitq.range_search(
        params, index, q_dev, np.full(n_queries, radii[0], np.float32)
    )
    assert_same(scalar, same)


def test_special_radii():
    """A negative or NaN radius matches nothing; an infinite one, all."""
    n_rows, n_cols, n_queries = 1000, 64, 5
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=5)
    index = ivf_rabitq.build_bitplane(
        ivf_rabitq.BitplaneIndexParams(n_lists=8), device_ndarray(dataset)
    )
    params = ivf_rabitq.RangeSearchParams()
    q_dev = device_ndarray(queries)
    for r in (-1.0, float("nan")):
        d, i, o = ivf_rabitq.range_search(params, index, q_dev, r)
        assert to_np(i).shape == (0,) and to_np(d).shape == (0,)
        np.testing.assert_array_equal(to_np(o), np.zeros(n_queries + 1))
    d, i, o = ivf_rabitq.range_search(params, index, q_dev, float("inf"))
    np.testing.assert_array_equal(to_np(o), np.arange(n_queries + 1) * n_rows)


def test_filter():
    """A bitset prefilter removes its rows and keeps every other pair."""
    n_rows, n_cols, n_queries = 3000, 64, 25
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=6)
    index = ivf_rabitq.build_bitplane(
        ivf_rabitq.BitplaneIndexParams(n_lists=16), device_ndarray(dataset)
    )
    keep = np.arange(n_rows) % 3 != 0
    bits = np.zeros((n_rows + 31) // 32, dtype=np.uint32)
    for i in np.flatnonzero(keep):
        bits[i // 32] |= np.uint32(1) << np.uint32(i % 32)
    prefilter = filters.from_bitset(device_ndarray(bits))
    dist = brute_force(dataset, queries, "sqeuclidean")
    radius = kth_radius(dist, "sqeuclidean", 30)
    result = ivf_rabitq.range_search(
        ivf_rabitq.RangeSearchParams(exact=True),
        index,
        device_ndarray(queries),
        radius,
        filter=prefilter,
    )
    check(
        result,
        dist,
        "sqeuclidean",
        radius,
        tie_band(dataset, queries, "sqeuclidean"),
        exact=True,
        keep=keep,
    )


def write_bin_file(path, rows, header=True):
    with open(path, "wb") as f:
        if header:
            np.array(rows.shape, dtype=np.uint32).tofile(f)
        rows.tofile(f)


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_row_sources_and_save_load(dtype):
    """Device, pinned and file rows give one answer; saving keeps no rows.

    Rows with a wrong offset, dtype or memory kind are rejected, a load can
    override the placement, and a host build attaches no rows.
    """
    n_rows, n_cols, n_queries = 3000, 64, 20
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=8)
    dataset = dataset.astype(dtype)
    params = ivf_rabitq.BitplaneIndexParams(n_lists=16, level_bits=[2, 4])
    q_dev = device_ndarray(queries)
    sp = ivf_rabitq.RangeSearchParams(exact=True)
    dist = brute_force(dataset, queries, "sqeuclidean")
    radius = kth_radius(dist, "sqeuclidean", 25)

    # a device build attaches its dataset
    index = ivf_rabitq.build_bitplane(params, device_ndarray(dataset))
    assert index.has_rows
    base = ivf_rabitq.range_search(sp, index, q_dev, radius)
    check(
        base,
        dist,
        "sqeuclidean",
        radius,
        tie_band(dataset, queries, "sqeuclidean"),
        exact=True,
    )

    # pinned host rows, and rows read from a file
    pinned = cupyx.zeros_pinned(dataset.shape, dtype=dtype)
    pinned[...] = dataset
    ivf_rabitq.update_rows(index, pinned)
    assert_same(base, ivf_rabitq.range_search(sp, index, q_dev, radius))
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "rows.bin")
        write_bin_file(path, dataset)
        assert ivf_rabitq.RowFile(path).io_mode == "buffered"
        with pytest.raises(ValueError):
            ivf_rabitq.RowFile(path, io_mode="mapped")
        # every io mode: the same answer as device rows
        for io_mode in ("pinned", "buffered", "direct"):
            rf = ivf_rabitq.RowFile(path, offset=8, io_mode=io_mode)
            assert "offset=8" in repr(rf) and repr(io_mode) in repr(rf)
            ivf_rabitq.update_rows(index, rf)
            assert index.has_rows
            assert_same(
                base, ivf_rabitq.range_search(sp, index, q_dev, radius)
            )
            # a wrong offset fails the check
            with pytest.raises(CuvsException):
                ivf_rabitq.update_rows(
                    index, ivf_rabitq.RowFile(path, io_mode=io_mode)
                )
        attrs = cp.cuda.Device().attributes
        if not attrs.get("PageableMemoryAccessUsesHostPageTables", 0):
            with pytest.raises(CuvsException):  # pageable host memory
                ivf_rabitq.update_rows(index, dataset)
        other = np.float16 if dtype == np.float32 else np.float32
        with pytest.raises(CuvsException):  # not the index's dtype
            ivf_rabitq.update_rows(
                index, device_ndarray(dataset.astype(other))
            )

        # save / load: the rows are not saved
        index_path = os.path.join(tmp, "index.bin")
        ivf_rabitq.save_bitplane(index_path, index)
        loaded = ivf_rabitq.load_bitplane(index_path)
        assert not loaded.has_rows
        assert loaded.level_bits == [2, 4] and loaded.dtype == dtype
        assert (loaded.device_levels, loaded.id_map) == (2, "device")
        with pytest.raises(CuvsException):
            ivf_rabitq.range_search(sp, loaded, q_dev, radius)
        ivf_rabitq.update_rows(loaded, device_ndarray(dataset))
        assert_same(base, ivf_rabitq.range_search(sp, loaded, q_dev, radius))
        # a placement override: level 1 and the id map in host memory
        placed = ivf_rabitq.load_bitplane(
            index_path, device_levels=1, id_map="host"
        )
        assert (placed.device_levels, placed.id_map) == (1, "host")
        ivf_rabitq.update_rows(placed, ivf_rabitq.RowFile(path, offset=8))
        assert_same(base, ivf_rabitq.range_search(sp, placed, q_dev, radius))

    # a host build streams the dataset and attaches no rows
    host_index = ivf_rabitq.build_bitplane(params, dataset)
    assert not host_index.has_rows
    ivf_rabitq.update_rows(host_index, device_ndarray(dataset))
    check(
        ivf_rabitq.range_search(sp, host_index, q_dev, radius),
        dist,
        "sqeuclidean",
        radius,
        tie_band(dataset, queries, "sqeuclidean"),
        exact=True,
    )


def test_dataset_lifetime():
    """The index keeps the arrays it reads rows from alive."""
    n_rows, n_cols, n_queries = 2000, 64, 10
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=9)
    index = ivf_rabitq.build_bitplane(
        ivf_rabitq.BitplaneIndexParams(n_lists=8), device_ndarray(dataset)
    )
    sp = ivf_rabitq.RangeSearchParams(exact=True)
    q_dev = device_ndarray(queries)
    first = ivf_rabitq.range_search(sp, index, q_dev, 20.0)
    # allocations that would reuse the rows' memory if it had been freed
    filler = [device_ndarray(np.full_like(dataset, 7.0)) for _ in range(4)]
    assert_same(first, ivf_rabitq.range_search(sp, index, q_dev, 20.0))
    ivf_rabitq.update_rows(index, device_ndarray(dataset))
    filler += [device_ndarray(np.full_like(dataset, 7.0)) for _ in range(4)]
    assert_same(first, ivf_rabitq.range_search(sp, index, q_dev, 20.0))
    assert len(filler) == 8


def test_index_outlives_its_resources():
    """An index outlives the temporary resources it was made with.

    Built and loaded with default resources (one per call), with the
    refine levels and the id map in pinned host memory; every other
    reference is collected before the indexes are searched and destroyed.
    """
    n_rows, n_cols, n_queries = 3000, 64, 12
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=11)
    dist = brute_force(dataset, queries, "sqeuclidean")
    radius = kth_radius(dist, "sqeuclidean", 20)
    params = ivf_rabitq.BitplaneIndexParams(
        n_lists=16, device_levels=1, id_map="host"
    )
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "index.bin")
        built = ivf_rabitq.build_bitplane(params, device_ndarray(dataset))
        ivf_rabitq.save_bitplane(path, built)
        loaded = ivf_rabitq.load_bitplane(path)
    ivf_rabitq.update_rows(loaded, device_ndarray(dataset))
    del params
    gc.collect()
    for index in (built, loaded):
        assert index.device_levels == 1
        assert index.id_map == "host"
    del index
    sp = ivf_rabitq.RangeSearchParams(exact=True)
    q_dev = device_ndarray(queries)
    got = ivf_rabitq.range_search(sp, built, q_dev, radius)
    assert_same(got, ivf_rabitq.range_search(sp, loaded, q_dev, radius))
    tol = tie_band(dataset, queries, "sqeuclidean")
    check(got, dist, "sqeuclidean", radius, tol, exact=True)
    del built
    gc.collect()
    assert_same(got, ivf_rabitq.range_search(sp, loaded, q_dev, radius))
    del loaded, got
    gc.collect()


def pair_recall(got, ref):
    found = total = 0
    for (a, _), (b, _) in zip(rows(*got), rows(*ref)):
        total += len(b)
        found += np.isin(b, a).sum()
    return 1.0 if total == 0 else found / total


def ground_truth(dataset, queries, metric, radius):
    """CSR (distances, indices, row_offsets) of the fp64 brute force."""
    dist = brute_force(dataset, queries, metric)
    offsets, indices, distances = [0], [], []
    for q in range(len(queries)):
        ids = np.flatnonzero(within(metric, dist[q], radius))
        indices.append(ids)
        distances.append(dist[q][ids])
        offsets.append(offsets[-1] + len(ids))
    return (
        np.concatenate(distances).astype(np.float32),
        np.concatenate(indices).astype(np.int64),
        np.array(offsets, dtype=np.int64),
    )


@pytest.mark.parametrize("metric", ["sqeuclidean", "inner_product"])
def test_calibration(metric):
    """A calibration belongs to its index and keeps recall when searched.

    From host or device ground truth, saved and loaded; the calibration
    argument of range_search gives the answer of its margins.
    """
    n_rows, n_cols = 12000, 64
    dataset, queries = make_data(n_rows, n_cols, 500, seed=10, n_clusters=32)
    if metric == "inner_product":
        dataset /= np.linalg.norm(dataset, axis=1, keepdims=True)
        queries /= np.linalg.norm(queries, axis=1, keepdims=True)
    tuning, test = queries[:400], queries[400:]
    index = ivf_rabitq.build_bitplane(
        ivf_rabitq.BitplaneIndexParams(n_lists=64, metric=metric),
        device_ndarray(dataset),
    )
    dist = brute_force(dataset, tuning, metric)
    radii = [kth_radius(dist, metric, 10), kth_radius(dist, metric, 40)]
    loosest = min(radii) if metric == "inner_product" else max(radii)
    gt = ground_truth(dataset, tuning, metric, loosest)

    cal = ivf_rabitq.calibrate_range(
        index, device_ndarray(tuning), radii, ground_truth=gt
    )
    assert isinstance(cal, range_calibration.RangeCalibration)
    assert not cal.empty and cal.metric == metric
    # the bit-plane index calibrates the gap rule
    assert cal.rule == "gap" and cal.list_spreads.shape == (0,)
    assert cal.coverage == pytest.approx(0.995)
    np.testing.assert_array_equal(
        np.sort(cal.radii), np.sort(np.float32(radii))
    )
    assert (cal.n_queries > 0).all()
    assert ivf_rabitq.is_calibration_of(cal, index)
    other = ivf_rabitq.build_bitplane(
        ivf_rabitq.BitplaneIndexParams(n_lists=32, metric=metric),
        device_ndarray(dataset),
    )
    assert not ivf_rabitq.is_calibration_of(cal, other)
    # device ground truth: the same margins
    gt_dev = tuple(device_ndarray(x) for x in gt)
    cal_dev = ivf_rabitq.calibrate_range(
        index, device_ndarray(tuning), radii, ground_truth=gt_dev
    )
    np.testing.assert_array_equal(cal_dev.margins, cal.margins)
    with pytest.raises(CuvsException):
        ivf_rabitq.calibrate_range(
            index, device_ndarray(tuning), [], ground_truth=gt
        )
    with pytest.raises(ValueError):  # ground truth of other queries
        ivf_rabitq.calibrate_range(
            index, device_ndarray(tuning[:10]), radii, ground_truth=gt
        )
    with pytest.raises(TypeError):  # everything after the radii by keyword
        ivf_rabitq.calibrate_range(index, device_ndarray(tuning), radii, gt)

    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "calibration.bin")
        range_calibration.save(path, cal)
        loaded = range_calibration.load(path)
    assert ivf_rabitq.is_calibration_of(loaded, index)

    # calibrated search of held-out queries
    test_radii = np.full(len(test), loosest, dtype=np.float32)
    margins = range_calibration.compute_probe_margins(loaded, test_radii)
    params = ivf_rabitq.RangeSearchParams(exact=True)
    q_dev = device_ndarray(test)
    certified = ivf_rabitq.range_search(params, index, q_dev, test_radii)
    approx = ivf_rabitq.range_search(
        params, index, q_dev, test_radii, probe_margins=margins
    )
    assert pair_recall(approx, certified) >= 0.98
    assert to_np(approx[1]).shape[0] <= to_np(certified[1]).shape[0]
    # the calibration argument gives the same margins
    assert_same(
        approx,
        ivf_rabitq.range_search(
            params, index, q_dev, test_radii, calibration=loaded
        ),
    )
    with pytest.raises(ValueError):
        ivf_rabitq.range_search(
            params,
            index,
            q_dev,
            test_radii,
            probe_margins=margins,
            calibration=loaded,
        )
    # an infinite uniform margin probes every list: the same answer
    every = range_calibration.compute_probe_margins(
        range_calibration.RangeCalibration.uniform(metric, float("inf")),
        test_radii,
    )
    full = ivf_rabitq.range_search(
        params, index, q_dev, test_radii, probe_margins=every
    )
    assert pair_recall(full, certified) == 1.0


def test_memory_estimate():
    """The memory estimate matches its definition and rejects bad shapes."""
    p = ivf_rabitq.BitplaneIndexParams(
        n_lists=1024,
        level_bits=[2, 2, 2],
        level0_factors="float16",
        device_levels=1,
        id_map="host",
    )
    n, dim = 10**6, 96
    est = ivf_rabitq.memory_estimate(p, n, dim)
    assert [lv["bits"] for lv in est["levels"]] == [2, 2, 2]
    assert [lv["placement"] for lv in est["levels"]] == [
        "device",
        "host",
        "host",
    ]
    assert est["file_bytes"] == 0
    assert all(lv["code_bytes"] == n * 128 * 2 // 8 for lv in est["levels"])
    assert [lv["factor_bytes"] for lv in est["levels"]] == [
        8 * n,
        16 * n,
        16 * n,
    ]
    # 64-byte aligned records of 48 bytes of codes and factors
    assert [lv["record_bytes"] for lv in est["levels"]] == [32, 64, 64]
    assert [lv["padding_bytes"] for lv in est["levels"]] == [0, 16 * n, 16 * n]
    host = sum(
        lv["code_bytes"] + lv["factor_bytes"] + lv["padding_bytes"]
        for lv in est["levels"][1:]
    )
    # the id map in host memory: 4 bytes per row
    assert est["host_bytes"] == host + 4 * n == 132_000_000
    assert est["device_bytes"] > est["levels"][0]["code_bytes"]
    assert est["row_bytes"] == n * dim * 2
    assert est["search"] is None
    est32 = ivf_rabitq.memory_estimate(p, n, dim, dtype=np.float32)
    assert est32["row_bytes"] == n * dim * 4
    sp = ivf_rabitq.RangeSearchParams()
    est = ivf_rabitq.memory_estimate(
        p, n, dim, search_params=sp, n_queries=1024
    )
    s = est["search"]
    assert 0 < s["batch"] <= 1024 and s["group"] > 0
    # no regroup without exact_regroup (the default)
    assert s["regroup_bytes"] == 0
    # the owning form's outputs, outside total_bytes: at least the first
    # search's 65536 slots of 12 bytes and 25 bytes per query; an explicit
    # capacity_hint sets those slots
    assert s["owning_bytes"] >= 12 * 1024 * 2**16 + 25 * 1024
    hinted = ivf_rabitq.memory_estimate(
        p,
        n,
        dim,
        search_params=ivf_rabitq.RangeSearchParams(capacity_hint=10**6),
        n_queries=1024,
    )["search"]
    assert s["owning_bytes"] - hinted["owning_bytes"] == 12 * (
        1024 * 2**16 - 10**6
    )
    est = ivf_rabitq.memory_estimate(
        p,
        n,
        dim,
        search_params=ivf_rabitq.RangeSearchParams(exact_regroup=True),
        n_queries=1024,
    )
    s = est["search"]
    # refine levels: the regroup adds only its bucket counters
    buckets = n // 512 + 1
    assert s["regroup_bytes"] == 2 * ((8 * buckets + 255) // 256 * 256)
    assert s["total_bytes"] == (
        s["band_bytes"]
        + s["plan_bytes"]
        + s["query_bytes"]
        + s["regroup_bytes"]
    )
    small = ivf_rabitq.memory_estimate(
        p,
        n,
        dim,
        search_params=ivf_rabitq.RangeSearchParams(max_batch=128),
        n_queries=1024,
    )["search"]
    assert small["batch"] <= 128 and small["total_bytes"] < s["total_bytes"]
    with pytest.raises(ValueError):
        ivf_rabitq.memory_estimate(p, n, dim, search_params=sp)
    with pytest.raises(CuvsException):  # odd bits: no default 2-bit levels
        ivf_rabitq.memory_estimate(
            ivf_rabitq.BitplaneIndexParams(bits_per_dim=5), n, dim
        )
    with pytest.raises(CuvsException):  # more rows than a build takes
        ivf_rabitq.memory_estimate(p, 2**31, dim)


@pytest.mark.parametrize(
    "refine_records, record_bytes, padding_bytes",
    [
        # 64 records to a 4 KiB block: 15625 blocks
        ("aligned", 64, 16_000_000),
        # 85 records to a block: 11765 blocks, the last one partly filled
        ("packed", 48, 11765 * 4096 - 48_000_000),
    ],
)
def test_record_layout_memory_estimate(
    refine_records, record_bytes, padding_bytes
):
    """Record and padding bytes per layout; only host memory changes.

    10^6 rows of 128 dimensions in 2-bit levels, levels 1 and 2 in host
    memory (32 bytes of codes and 16 of factors per row).
    """
    n = 10**6
    p = ivf_rabitq.BitplaneIndexParams(
        level_bits=[2, 2, 2], device_levels=1, refine_records=refine_records
    )
    est = ivf_rabitq.memory_estimate(p, n, 128)
    levels = est["levels"]
    assert [lv["record_bytes"] for lv in levels] == [32] + [record_bytes] * 2
    assert [lv["padding_bytes"] for lv in levels] == [0] + [padding_bytes] * 2
    assert est["host_bytes"] == 2 * (48 * n + padding_bytes)
    aligned = ivf_rabitq.memory_estimate(
        ivf_rabitq.BitplaneIndexParams(level_bits=[2, 2, 2], device_levels=1),
        n,
        128,
    )
    assert est["device_bytes"] == aligned["device_bytes"]


def test_refine_record_layouts():
    """Both record layouts, in device or host memory, give one answer."""
    n_rows, n_cols, n_queries = 3000, 96, 25
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=17)
    # integer-valued rows: the k-means sums are exact in any order of their
    # atomic additions, so the builds differ only in their record layout and
    # their device levels
    dataset = np.round(16 * dataset)
    queries = 16 * queries
    radius = kth_radius(
        brute_force(dataset, queries, "sqeuclidean"), "sqeuclidean", 30
    )
    q_dev = device_ndarray(queries)
    indexes = {}
    for layout in ("aligned", "packed"):
        for device_levels in (0, 1):
            params = ivf_rabitq.BitplaneIndexParams(
                n_lists=16,
                refine_records=layout,
                device_levels=device_levels,
            )
            index = ivf_rabitq.build_bitplane(params, device_ndarray(dataset))
            assert index.refine_records == layout
            indexes[layout, device_levels] = index
    base = indexes["aligned", 0]
    for exact in (False, True):
        sp = ivf_rabitq.RangeSearchParams(exact=exact)
        want = ivf_rabitq.range_search(sp, base, q_dev, radius)
        assert to_np(want[2])[-1] > 0  # row offsets: some pairs
        for index in indexes.values():
            assert_same(
                want, ivf_rabitq.range_search(sp, index, q_dev, radius)
            )
    # the file keeps the layout (the exact answer)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "index.bin")
        ivf_rabitq.save_bitplane(path, indexes["packed", 1])
        loaded = ivf_rabitq.load_bitplane(path)
    assert loaded.refine_records == "packed" and loaded.device_levels == 1
    ivf_rabitq.update_rows(loaded, device_ndarray(dataset))
    assert_same(want, ivf_rabitq.range_search(sp, loaded, q_dev, radius))


def test_row_orders():
    """Rows in dataset or index order give one answer; wrong orders fail.

    Covers the build's row file, reorder_rows and row_positions.
    """
    n_rows, n_cols, n_queries = 3000, 64, 25
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=29)
    dist = brute_force(dataset, queries, "sqeuclidean")
    radius = kth_radius(dist, "sqeuclidean", 30)
    q_dev = device_ndarray(queries)
    sp = ivf_rabitq.RangeSearchParams(exact=True)
    assert ivf_rabitq.BitplaneIndexParams().row_file_path is None
    with tempfile.TemporaryDirectory() as tmp:
        dataset_path = os.path.join(tmp, "rows.fbin")
        ordered_path = os.path.join(tmp, "rows.index.fbin")
        reordered_path = os.path.join(tmp, "rows.reordered.fbin")
        write_bin_file(dataset_path, dataset)
        params = ivf_rabitq.BitplaneIndexParams(
            n_lists=16, row_file_path=pathlib.Path(ordered_path)
        )
        assert params.row_file_path == ordered_path
        index = ivf_rabitq.build_bitplane(params, device_ndarray(dataset))
        assert index.rows_order == "dataset"  # its device dataset
        want = ivf_rabitq.range_search(sp, index, q_dev, radius)
        assert to_np(want[2])[-1] > 0  # row offsets: some pairs

        # the build's file: a header (rows, dim), then the rows by position
        ordered = np.fromfile(ordered_path, dtype=np.uint8)
        assert ordered[:8].view(np.uint32).tolist() == [n_rows, n_cols]
        by_position = ordered[8:].view(np.float32).reshape(n_rows, n_cols)

        # row_positions inverts the id map; -1 for ids not in the index
        ids = cp.arange(n_rows + 3, dtype=cp.int64)
        ids[n_rows + 2] = -1
        positions = to_np(ivf_rabitq.row_positions(index, ids))
        assert sorted(positions[:n_rows].tolist()) == list(range(n_rows))
        np.testing.assert_array_equal(by_position[positions[:n_rows]], dataset)
        assert positions[n_rows:].tolist() == [-1, -1, -1]
        out = cp.zeros(n_rows + 3, dtype=cp.int64)
        ivf_rabitq.row_positions(index, ids, positions=out)
        np.testing.assert_array_equal(to_np(out), positions)
        with pytest.raises(ValueError):  # one position per id
            ivf_rabitq.row_positions(
                index, ids, positions=cp.zeros(3, dtype=cp.int64)
            )
        with pytest.raises(ValueError):  # host ids
            ivf_rabitq.row_positions(index, to_np(ids))

        # the build's file in the index's order (every io mode) and device
        # rows in that order: the answer of the device rows
        for io_mode in ("pinned", "buffered", "direct"):
            rf = ivf_rabitq.RowFile(
                ordered_path, offset=8, io_mode=io_mode, order="index"
            )
            assert "order='index'" in repr(rf)
            ivf_rabitq.update_rows(index, rf)
            assert index.rows_order == "index"
            assert_same(
                want, ivf_rabitq.range_search(sp, index, q_dev, radius)
            )
        rows_by_position = device_ndarray(np.ascontiguousarray(by_position))
        ivf_rabitq.update_rows(index, rows_by_position, order="index")
        assert index.rows_order == "index"
        assert_same(want, ivf_rabitq.range_search(sp, index, q_dev, radius))

        # rows in the other order (device rows, or a file) fail at an order
        # witness; unknown orders
        with pytest.raises(CuvsException):
            ivf_rabitq.update_rows(
                index, device_ndarray(dataset), order="index"
            )
        with pytest.raises(CuvsException):
            ivf_rabitq.update_rows(index, rows_by_position, order="dataset")
        with pytest.raises(CuvsException):
            ivf_rabitq.update_rows(
                index,
                ivf_rabitq.RowFile(dataset_path, offset=8, order="index"),
            )
        with pytest.raises(CuvsException):
            ivf_rabitq.update_rows(
                index, ivf_rabitq.RowFile(ordered_path, offset=8)
            )
        with pytest.raises(ValueError):
            ivf_rabitq.RowFile(dataset_path, order="sorted")
        with pytest.raises(ValueError):
            ivf_rabitq.update_rows(index, rows_by_position, order="sorted")
        with pytest.raises(ValueError):  # a RowFile has its own order
            ivf_rabitq.update_rows(
                index, ivf_rabitq.RowFile(dataset_path), order="dataset"
            )
        ivf_rabitq.update_rows(
            index, ivf_rabitq.RowFile(dataset_path, offset=8)
        )
        assert index.rows_order == "dataset"
        assert_same(want, ivf_rabitq.range_search(sp, index, q_dev, radius))

        # the dataset-order file reordered: the build's file byte for byte,
        # with the whole output in one buffer or 64 rows at a time
        for io_mode, buffer_bytes in (
            ("buffered", 0),
            ("direct", 64 * n_cols * 4),
            ("pinned", 64 * n_cols * 4),
        ):
            ivf_rabitq.reorder_rows(
                index,
                ivf_rabitq.RowFile(dataset_path, offset=8, io_mode=io_mode),
                reordered_path,
                buffer_bytes=buffer_bytes,
            )
            assert (
                pathlib.Path(reordered_path).read_bytes()
                == pathlib.Path(ordered_path).read_bytes()
            )
        with pytest.raises(CuvsException):  # the output is the input
            ivf_rabitq.reorder_rows(
                index,
                ivf_rabitq.RowFile(dataset_path, offset=8),
                dataset_path,
            )
        assert pathlib.Path(dataset_path).read_bytes()[8:] == dataset.tobytes()
        with pytest.raises(ValueError):  # the input is in dataset order
            ivf_rabitq.reorder_rows(
                index,
                ivf_rabitq.RowFile(ordered_path, offset=8, order="index"),
                reordered_path,
            )
        with pytest.raises(CuvsException):  # index order fails a witness
            ivf_rabitq.reorder_rows(
                index,
                ivf_rabitq.RowFile(ordered_path, offset=8),
                reordered_path,
            )
        with pytest.raises(TypeError):
            ivf_rabitq.reorder_rows(index, dataset_path, reordered_path)

        # a host build writes its file too (reading the dataset in order)
        host_path = os.path.join(tmp, "rows.host.fbin")
        host_index = ivf_rabitq.build_bitplane(
            ivf_rabitq.BitplaneIndexParams(
                n_lists=16, row_file_path=host_path
            ),
            dataset,
        )
        host_rows = np.fromfile(host_path, dtype=np.uint8)[8:].view(np.float32)
        host_positions = to_np(
            ivf_rabitq.row_positions(host_index, ids[:n_rows])
        )
        np.testing.assert_array_equal(
            host_rows.reshape(n_rows, n_cols)[host_positions], dataset
        )
        ivf_rabitq.update_rows(
            host_index, ivf_rabitq.RowFile(host_path, offset=8, order="index")
        )
        check(
            ivf_rabitq.range_search(sp, host_index, q_dev, radius),
            dist,
            "sqeuclidean",
            radius,
            tie_band(dataset, queries, "sqeuclidean"),
            exact=True,
        )


def test_level_files():
    """Level files in every io mode give the answers of pinned levels.

    Attached at load or later. Levels on a file cannot be saved, and a
    file of another index, or with nothing to serve, is refused without
    changing the index.
    """
    n_rows, n_cols, n_queries = 3000, 96, 25
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=41)
    radius = kth_radius(
        brute_force(dataset, queries, "sqeuclidean"), "sqeuclidean", 30
    )
    q_dev = device_ndarray(queries)
    d_rows = device_ndarray(dataset)
    # 2-bit levels, levels 1 and 2 in pinned host memory
    params = ivf_rabitq.BitplaneIndexParams(n_lists=16, device_levels=1)
    index = ivf_rabitq.build_bitplane(params, d_rows)
    host_levels = ivf_rabitq.memory_estimate(
        params, n_rows, n_cols, dtype=np.float32
    )["host_bytes"]
    assert index.pinned_bytes >= host_levels
    sps = [ivf_rabitq.RangeSearchParams(exact=e) for e in (False, True)]
    want = [ivf_rabitq.range_search(sp, index, q_dev, radius) for sp in sps]
    assert to_np(want[1][2])[-1] > 0  # row offsets: some pairs

    def expect_same_answers(idx):
        for sp, w in zip(sps, want):
            assert_same(w, ivf_rabitq.range_search(sp, idx, q_dev, radius))

    assert ivf_rabitq.LevelFile("x").io_mode == "buffered"
    assert ivf_rabitq.LevelFile("x").host_levels == 0
    # pinned levels are given by host_levels, not by an io mode
    for bad in ("mapped", "pinned"):
        with pytest.raises(ValueError):
            ivf_rabitq.LevelFile("x", io_mode=bad)
    with pytest.raises(ValueError):
        ivf_rabitq.LevelFile("x", host_levels=-1)
    # level 1 in pinned host memory, level 2 on the file
    split = ivf_rabitq.memory_estimate(
        params, n_rows, n_cols, dtype=np.float32, host_levels=1
    )
    assert [lv["placement"] for lv in split["levels"]] == [
        "device",
        "host",
        "file",
    ]
    level1 = split["host_bytes"]
    assert split["file_bytes"] == host_levels - level1
    with pytest.raises(CuvsException):
        ivf_rabitq.memory_estimate(
            params, n_rows, n_cols, dtype=np.float32, host_levels=3
        )
    with tempfile.TemporaryDirectory() as tmp:
        index_path = os.path.join(tmp, "index.bin")
        level_path = os.path.join(tmp, "levels.bin")
        ivf_rabitq.write_level_file(index, pathlib.Path(level_path))
        ivf_rabitq.save_bitplane(index_path, index)
        saved = pathlib.Path(index_path).read_bytes()

        # loaded with the level file, every placement: both refine levels on
        # the file (buffered, direct), level 1 pinned, both pinned
        for io_mode, host in (
            ("buffered", 0),
            ("direct", 0),
            ("buffered", 1),
            ("buffered", 2),
        ):
            lf = ivf_rabitq.LevelFile(
                level_path, io_mode=io_mode, host_levels=host
            )
            assert repr(io_mode) in repr(lf)
            assert f"host_levels={host}" in repr(lf)
            loaded = ivf_rabitq.load_bitplane(index_path, levels=lf)
            assert loaded.host_levels == host
            pinned = (0, level1, host_levels)[host]
            if pinned:
                assert pinned <= loaded.pinned_bytes <= pinned + 4096
            else:
                assert loaded.pinned_bytes == 0  # the levels stay on the file
            ivf_rabitq.update_rows(loaded, d_rows)
            expect_same_answers(loaded)
            if host < 2:
                # levels on the file cannot be saved: refused before writing
                with pytest.raises(CuvsException):
                    ivf_rabitq.save_bitplane(index_path, loaded)
                assert pathlib.Path(index_path).read_bytes() == saved

        # attached to the built index: its pinned levels are freed, then
        # read back, level 1 and then both
        assert index.host_levels == 2
        ivf_rabitq.update_levels(index, ivf_rabitq.LevelFile(level_path))
        assert index.pinned_bytes == 0
        assert index.host_levels == 0
        expect_same_answers(index)
        ivf_rabitq.update_levels(
            index, ivf_rabitq.LevelFile(level_path, host_levels=1)
        )
        assert level1 <= index.pinned_bytes <= level1 + 4096
        assert index.host_levels == 1
        expect_same_answers(index)
        ivf_rabitq.update_levels(
            index, ivf_rabitq.LevelFile(level_path, host_levels=2)
        )
        assert index.pinned_bytes >= host_levels
        assert index.host_levels == 2
        expect_same_answers(index)
        # more host_levels than refine levels
        with pytest.raises(CuvsException):
            ivf_rabitq.update_levels(
                index, ivf_rabitq.LevelFile(level_path, host_levels=3)
            )

        # another index's level file; nothing to serve (every level on the
        # device); not a LevelFile
        other_path = os.path.join(tmp, "other_levels.bin")
        other = ivf_rabitq.build_bitplane(
            ivf_rabitq.BitplaneIndexParams(n_lists=32, device_levels=1),
            d_rows,
        )
        ivf_rabitq.write_level_file(other, other_path)
        with pytest.raises(CuvsException):
            ivf_rabitq.update_levels(index, ivf_rabitq.LevelFile(other_path))
        with pytest.raises(CuvsException):
            ivf_rabitq.load_bitplane(
                index_path, levels=ivf_rabitq.LevelFile(other_path)
            )
        with pytest.raises(CuvsException):
            ivf_rabitq.load_bitplane(
                index_path,
                device_levels=3,
                levels=ivf_rabitq.LevelFile(level_path),
            )
        with pytest.raises(TypeError):
            ivf_rabitq.update_levels(index, level_path)
        with pytest.raises(TypeError):
            ivf_rabitq.load_bitplane(index_path, levels=level_path)
        expect_same_answers(index)  # the failed attaches changed nothing


def test_errors():
    """Invalid indexes, arguments, shapes and dtypes raise."""
    dataset, queries = make_data(500, 64, 3, seed=11)
    empty = ivf_rabitq.BitplaneIndex()
    assert not empty.trained and "empty" in repr(empty)
    with pytest.raises(ValueError):
        empty.dim
    params = ivf_rabitq.RangeSearchParams()
    with pytest.raises(ValueError):
        ivf_rabitq.range_search(params, empty, device_ndarray(queries), 1.0)
    index = ivf_rabitq.build_bitplane(
        ivf_rabitq.BitplaneIndexParams(n_lists=4), device_ndarray(dataset)
    )
    assert "BitplaneIndex(" in repr(index)
    q_dev = device_ndarray(queries)
    with pytest.raises(ValueError):  # neither 1 nor 3 radii
        ivf_rabitq.range_search(params, index, q_dev, np.ones(2, np.float32))
    with pytest.raises(TypeError):  # float32 queries only
        ivf_rabitq.range_search(
            params, index, device_ndarray(queries.astype(np.float16)), 1.0
        )
    with pytest.raises(CuvsException):  # dimension mismatch
        ivf_rabitq.range_search(
            params, index, device_ndarray(queries[:, :32].copy()), 1.0
        )
    with pytest.raises(TypeError):  # unsupported dataset dtype
        ivf_rabitq.build_bitplane(
            ivf_rabitq.BitplaneIndexParams(n_lists=4),
            device_ndarray(dataset.astype(np.int8)),
        )
    with pytest.raises(CuvsException):  # level 0 has 1, 2 or 4 bits
        ivf_rabitq.build_bitplane(
            ivf_rabitq.BitplaneIndexParams(n_lists=4, level_bits=[3, 3]),
            device_ndarray(dataset),
        )
    with pytest.raises(CuvsException):
        ivf_rabitq.load_bitplane("/nonexistent/bitplane_index.bin")
    # typed arguments reject None; everything after the radius is a keyword
    with pytest.raises(TypeError):
        ivf_rabitq.range_search(None, index, q_dev, 1.0)
    with pytest.raises(TypeError):
        ivf_rabitq.range_search(params, None, q_dev, 1.0)
    with pytest.raises(TypeError):
        ivf_rabitq.build_bitplane(None, device_ndarray(dataset))
    with pytest.raises(TypeError):
        ivf_rabitq.save_bitplane("unused.bin", None)
    with pytest.raises(TypeError):
        ivf_rabitq.range_search(params, index, q_dev, 1.0, None)
    with pytest.raises(CuvsException):  # float16 or float32 rows only
        ivf_rabitq.memory_estimate(
            ivf_rabitq.BitplaneIndexParams(), 1000, 64, dtype=np.float64
        )


def test_build_options_and_edges():
    """Host levels, rescale search and Lloyd's k-means build exact indexes.

    A search of no queries is empty; paths may be str, bytes or PathLike.
    """
    n_rows, n_cols, n_queries = 3000, 64, 30
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=12)
    dist = brute_force(dataset, queries, "sqeuclidean")
    radius = kth_radius(dist, "sqeuclidean", 40)
    tol = tie_band(dataset, queries, "sqeuclidean")
    sp = ivf_rabitq.RangeSearchParams(exact=True)
    q_dev = device_ndarray(queries)
    # levels 1 and 2 and the id map in host memory from the build; the
    # rescale search; Lloyd's k-means
    for kwargs in (
        dict(device_levels=1, id_map="host"),
        dict(fast_quantize=False),
        dict(kmeans_type="lloyd"),
    ):
        index = ivf_rabitq.build_bitplane(
            ivf_rabitq.BitplaneIndexParams(n_lists=16, **kwargs),
            device_ndarray(dataset),
        )
        if "device_levels" in kwargs:
            assert (index.device_levels, index.id_map) == (1, "host")
        result = ivf_rabitq.range_search(sp, index, q_dev, radius)
        check(result, dist, "sqeuclidean", radius, tol, exact=True)
    # no queries
    d, i, o = ivf_rabitq.range_search(
        sp, index, device_ndarray(queries[:0].copy()), radius
    )
    assert to_np(o).tolist() == [0] and to_np(i).shape == (0,)
    # paths as str, bytes or os.PathLike
    with tempfile.TemporaryDirectory() as tmp:
        for path in (
            os.path.join(tmp, "a.bin"),
            os.fsencode(os.path.join(tmp, "b.bin")),
            pathlib.Path(tmp) / "c.bin",
        ):
            ivf_rabitq.save_bitplane(path, index)
            loaded = ivf_rabitq.load_bitplane(path)
            assert loaded.size == n_rows
        rows_path = pathlib.Path(tmp) / "rows.bin"
        write_bin_file(rows_path, dataset)
        ivf_rabitq.update_rows(
            loaded, ivf_rabitq.RowFile(os.fsencode(rows_path), offset=8)
        )
        assert_same(
            ivf_rabitq.range_search(sp, index, q_dev, radius),
            ivf_rabitq.range_search(sp, loaded, q_dev, radius),
        )


def kth_radii(dist, metric, k):
    """Per query, the k-th neighbor's distance."""
    if metric == "inner_product":
        return -np.partition(-dist, k - 1, axis=1)[:, k - 1]
    return np.partition(dist, k - 1, axis=1)[:, k - 1]


def check_capped(capped, full, k, totals, exact_totals, status=None):
    """
    A capped answer (max_k = k) against the uncapped one: a query with at
    most k pairs gets its full row, one with more k of its pairs (sorted,
    with their distances); the totals are the uncapped counts (with
    lower-bound totals: at least k, at most the count), and the statuses
    tell truncated queries. Returns the number of truncated queries.
    """
    truncated = 0
    for q, ((ids, ds), (fids, fds)) in enumerate(
        zip(rows(*capped), rows(*full))
    ):
        want = len(fids)
        assert len(ids) == min(want, k), f"query {q}"
        assert np.all(np.diff(ids) > 0), "rows are sorted by index"
        pos = np.searchsorted(fids, ids)
        assert (pos < want).all() and (fids[pos] == ids).all(), (
            f"query {q}: pairs outside the uncapped row"
        )
        np.testing.assert_array_equal(ds, fds[pos])
        truncated += want > k
        if exact_totals or want <= k:
            assert totals[q] == want, f"query {q}"
        else:
            assert k <= totals[q] <= want, f"query {q}"
        if status is None:
            continue
        if want > k:
            assert status[q] == ivf_rabitq.RANGE_TRUNCATED, q
        elif want < k or exact_totals:
            assert status[q] == ivf_rabitq.RANGE_COMPLETE, q
        else:
            assert status[q] in (
                ivf_rabitq.RANGE_COMPLETE,
                ivf_rabitq.RANGE_TRUNCATED,
            ), q
    return truncated


@pytest.mark.parametrize("exact_totals", [True, False])
def test_max_k(exact_totals):
    """Capped rows hold max_k of the uncapped pairs, with counts and status.

    Exact or lower-bound totals; total_neighbors and status are validated.
    """
    n_rows, n_cols, n_queries = 3000, 64, 30
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=5)
    index = ivf_rabitq.build_bitplane(
        ivf_rabitq.BitplaneIndexParams(n_lists=16), device_ndarray(dataset)
    )
    dist = brute_force(dataset, queries, "sqeuclidean")
    # about 10 pairs for the even queries, about 60 for the odd ones
    radii = np.where(
        np.arange(n_queries) % 2 == 0,
        kth_radii(dist, "sqeuclidean", 10),
        kth_radii(dist, "sqeuclidean", 60),
    ).astype(np.float32)
    q_dev = device_ndarray(queries)
    totals = cp.full(n_queries, -1, dtype=cp.int64)
    status = cp.full(n_queries, 255, dtype=cp.uint8)

    def params(k):
        return ivf_rabitq.RangeSearchParams(
            exact=True, max_k=k, exact_totals=exact_totals
        )

    full = ivf_rabitq.range_search(
        params(0), index, q_dev, radii, total_neighbors=totals
    )
    counts = np.diff(to_np(full[2]))
    np.testing.assert_array_equal(to_np(totals), counts)
    assert counts.max() > 30

    for k in (30, 1):
        totals[:] = -1
        status[:] = 255
        capped = ivf_rabitq.range_search(
            params(k),
            index,
            q_dev,
            radii,
            total_neighbors=totals,
            status=status,
        )
        truncated = check_capped(
            capped, full, k, to_np(totals), exact_totals, to_np(status)
        )
        assert 0 < truncated
        assert k == 1 or truncated < n_queries
    # a cap no query reaches: the uncapped answer, with exact totals
    totals[:] = -1
    same = ivf_rabitq.range_search(
        params(int(counts.max()) + 1),
        index,
        q_dev,
        radii,
        total_neighbors=totals,
    )
    assert_same(same, full)
    np.testing.assert_array_equal(to_np(totals), counts)

    # totals must be one int64 per query, on the device
    for bad, error in (
        (cp.zeros(n_queries - 1, dtype=cp.int64), ValueError),
        (np.zeros(n_queries, dtype=np.int64), ValueError),
        (cp.zeros(n_queries, dtype=cp.int32), TypeError),
    ):
        with pytest.raises(error):
            ivf_rabitq.range_search(
                params(5), index, q_dev, radii, total_neighbors=bad
            )
    for bad, error in (
        (cp.zeros(n_queries - 1, dtype=cp.uint8), ValueError),
        (np.zeros(n_queries, dtype=np.uint8), ValueError),
        (cp.zeros(n_queries, dtype=cp.int64), TypeError),
    ):
        with pytest.raises(error):
            ivf_rabitq.range_search(params(5), index, q_dev, radii, status=bad)
    with pytest.raises(CuvsException):  # a negative cap
        ivf_rabitq.range_search(params(-1), index, q_dev, radii)


def test_status_of_a_stopped_query():
    """Status tells a query stopped at max_k pairs from a complete max_k row.

    Query j = 3 e_j has m_j rows next to it (in range once a code level is
    precise enough) and rows just outside the radius that no code level
    decides, in a Gaussian cloud far beyond the radius. With max_k = m_1 and
    lower-bound counts, query 1 holds max_k decided pairs before the exact
    level and stops: truncated, count max_k. With exact counts it is
    complete. The search uses code estimates (exact=False), so only
    code-level decisions stop a query.
    """
    rng = np.random.default_rng(7)
    n_cols, k, n_edge = 64, 8, 16
    m = [k - 2, k, 2 * k]
    radius = 4.0
    cloud = rng.standard_normal((2000, n_cols)).astype(np.float32)
    queries = np.zeros((3, n_cols), dtype=np.float32)
    parts, near, start = [cloud], [], len(cloud)
    for j in range(3):
        queries[j, j] = 3.0
        close = queries[j] + 1e-3 * rng.standard_normal((m[j], n_cols))
        u = rng.standard_normal((n_edge, n_cols))
        u *= np.sqrt(radius * 1.001) / np.linalg.norm(u, axis=1)[:, None]
        parts += [
            close.astype(np.float32),
            (queries[j] + u).astype(np.float32),
        ]
        near.append(np.arange(start, start + m[j]))
        start += m[j] + n_edge
    dataset = np.concatenate(parts)
    index = ivf_rabitq.build_bitplane(
        ivf_rabitq.BitplaneIndexParams(n_lists=4), device_ndarray(dataset)
    )
    totals = cp.full(3, -1, dtype=cp.int64)
    status = cp.full(3, 255, dtype=cp.uint8)
    for exact_totals in (False, True):
        result = ivf_rabitq.range_search(
            ivf_rabitq.RangeSearchParams(
                exact=False, max_k=k, exact_totals=exact_totals
            ),
            index,
            device_ndarray(queries),
            radius,
            total_neighbors=totals,
            status=status,
        )
        t, st = to_np(totals), to_np(status)
        for j, (ids, _) in enumerate(rows(*result)):
            assert len(ids) == min(m[j], k), (exact_totals, j)
            assert np.isin(ids, near[j]).all(), (exact_totals, j)
        assert st[0] == ivf_rabitq.RANGE_COMPLETE and t[0] == m[0]
        # exactly max_k pairs: a count of max_k either way
        assert t[1] == k
        if exact_totals:
            assert st[1] == ivf_rabitq.RANGE_COMPLETE
        else:
            assert st[1] == ivf_rabitq.RANGE_TRUNCATED
        assert st[2] == ivf_rabitq.RANGE_TRUNCATED
        if exact_totals:
            assert t[2] == m[2]
        else:
            assert k <= t[2] <= m[2]


def best_first(result):
    """Every row of a result sorted from the nearest pair, ties by index."""
    out = []
    for ids, ds in rows(*result):
        order = np.lexsort((ids, ds))
        out.append((ids[order], ds[order]))
    return out


def first_tie(best, limit=50):
    """The cut k of the first tie at the k-th pair of some sorted row."""
    for ids, ds in best:
        for i in range(min(limit, len(ds) - 1)):
            if ds[i] == ds[i + 1]:
                return i + 1
    return 0


def test_select_best():
    """select="best" keeps the max_k nearest, sorted, ties by index.

    With exact or lower-bound totals, at k = 1, at a tie, above every
    count and uncapped, with and without exact.
    """
    n_rows, n_dup, n_cols, n_queries = 3000, 600, 64, 30
    dataset, queries = make_data(n_rows, n_cols, n_queries, seed=8)
    # duplicated rows: ties of equal distances, broken by the smaller index
    dataset = np.concatenate([dataset, dataset[:n_dup]])
    index = ivf_rabitq.build_bitplane(
        ivf_rabitq.BitplaneIndexParams(n_lists=16), device_ndarray(dataset)
    )
    dist = brute_force(dataset, queries, "sqeuclidean")
    radii = (
        (
            kth_radii(dist, "sqeuclidean", 60)
            + kth_radii(dist, "sqeuclidean", 61)
        )
        / 2
    ).astype(np.float32)
    q_dev = device_ndarray(queries)

    assert ivf_rabitq.RangeSearchParams().select == "any"
    assert ivf_rabitq.RangeSearchParams(select="best").select == "best"
    with pytest.raises(ValueError):
        ivf_rabitq.RangeSearchParams(select="nearest")

    # the exact uncapped answer, checked against brute force
    full = ivf_rabitq.range_search(
        ivf_rabitq.RangeSearchParams(exact=True), index, q_dev, radii
    )
    check(
        full,
        dist,
        "sqeuclidean",
        radii,
        tie_band(dataset, queries, "sqeuclidean"),
        exact=True,
    )
    best = best_first(full)
    counts = np.array([len(ids) for ids, _ in best])
    k_tie = first_tie(best)
    assert counts.max() > 30 and k_tie > 0
    totals = cp.full(n_queries, -1, dtype=cp.int64)
    status = cp.full(n_queries, 255, dtype=cp.uint8)
    for exact in (True, False):
        for exact_totals in (True, False):
            for k in (1, 30, k_tie, int(counts.max()) + 1, 0):
                case = f"exact {exact}, exact_totals {exact_totals}, k {k}"
                got = ivf_rabitq.range_search(
                    ivf_rabitq.RangeSearchParams(
                        exact=exact,
                        max_k=k,
                        select="best",
                        exact_totals=exact_totals,
                    ),
                    index,
                    q_dev,
                    radii,
                    total_neighbors=totals,
                    status=status,
                )
                for q, ((ids, ds), (bids, bds)) in enumerate(
                    zip(rows(*got), best)
                ):
                    m = len(bids) if k == 0 else min(k, len(bids))
                    np.testing.assert_array_equal(
                        ids, bids[:m], err_msg=f"{case}, query {q}"
                    )
                    np.testing.assert_allclose(ds, bds[:m], rtol=1e-6)
                t, st = to_np(totals), to_np(status)
                capped = (k > 0) & (counts > k)
                trunc = st == ivf_rabitq.RANGE_TRUNCATED
                assert trunc[capped].all(), case
                if exact_totals:
                    # exact counts: a row of k pairs is complete
                    np.testing.assert_array_equal(trunc, capped, err_msg=case)
                    np.testing.assert_array_equal(t, counts, err_msg=case)
                else:
                    # a row of exactly k pairs may have stopped (truncated)
                    assert not trunc[(k == 0) | (counts < k)].any(), case
                    np.testing.assert_array_equal(
                        t[~capped], counts[~capped], err_msg=case
                    )
                    assert (t[capped] >= k).all(), case
                    assert (t[capped] <= counts[capped]).all(), case
