# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import os
import tempfile

import cupy as cp
import numpy as np
import pytest
from pylibraft.common import device_ndarray

from cuvs.neighbors import filters, ivf_flat, range_calibration

METRICS = ["sqeuclidean", "euclidean", "inner_product", "cosine"]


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
    d = np.maximum(d, 0.0)
    return np.sqrt(d) if metric == "euclidean" else d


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


def check_exact(result, dist, metric, radii, tol, keep=None):
    """Every pair beyond the tie band is found, none outside it is."""
    for q, (ids, ds) in enumerate(rows(*result)):
        r = radii[q] if np.ndim(radii) else radii
        assert np.all(np.diff(ids) > 0), "rows are sorted by index"
        expected = within(metric, dist[q], r)
        maybe = np.abs(dist[q] - r) <= tol
        if keep is not None:
            expected &= keep
        sure = np.flatnonzero(expected & ~maybe)
        assert np.isin(sure, ids).all(), f"query {q} misses pairs"
        allowed = expected | maybe
        assert allowed[ids].all(), f"query {q} returns pairs outside"
        if keep is not None:
            assert keep[ids].all()
        np.testing.assert_allclose(
            ds, dist[q][ids], rtol=1e-4, atol=tol + 1e-5
        )


def make_data(n_rows, n_cols, n_queries, metric, dtype=np.float32, seed=0):
    rng = np.random.default_rng(seed)
    if dtype == np.int8:
        dataset = rng.integers(-60, 60, (n_rows, n_cols), dtype=np.int8)
        queries = rng.integers(-60, 60, (n_queries, n_cols), dtype=np.int8)
    elif dtype == np.uint8:
        dataset = rng.integers(0, 120, (n_rows, n_cols), dtype=np.uint8)
        queries = rng.integers(0, 120, (n_queries, n_cols), dtype=np.uint8)
    else:
        dataset = rng.random((n_rows, n_cols)).astype(dtype)
        queries = rng.random((n_queries, n_cols)).astype(dtype)
        if metric == "inner_product":
            dataset -= dtype(0.5)
            queries -= dtype(0.5)
    return dataset, queries


def tie_band(dist, n_cols, dtype):
    if np.dtype(dtype).kind in "iu":
        return 1e-6 * max(1.0, float(np.abs(dist).max()))
    return 1e-5 * n_cols * max(1.0, float(np.abs(dist).max()))


# Without margins the answer is the brute-force one, for every metric
# and data type.
@pytest.mark.parametrize("metric", METRICS)
@pytest.mark.parametrize("dtype", [np.float32, np.float16, np.int8, np.uint8])
def test_range_search_exact(metric, dtype):
    n_rows, n_cols, n_queries = 3000, 16, 40
    dataset, queries = make_data(n_rows, n_cols, n_queries, metric, dtype)
    index = ivf_flat.build(
        ivf_flat.IndexParams(n_lists=32, metric=metric),
        device_ndarray(dataset),
    )
    dist = brute_force(dataset, queries, metric)
    radius = kth_radius(dist, metric, 25)
    result = ivf_flat.range_search(
        ivf_flat.RangeSearchParams(), index, device_ndarray(queries), radius
    )
    check_exact(result, dist, metric, radius, tie_band(dist, n_cols, dtype))


# A float16 index searched with float32 queries returns the exact answer.
def test_half_index_with_float_queries():
    n_rows, n_cols, n_queries = 2000, 32, 20
    dataset, queries = make_data(n_rows, n_cols, n_queries, "sqeuclidean")
    dataset = dataset.astype(np.float16)
    index = ivf_flat.build(
        ivf_flat.IndexParams(n_lists=16), device_ndarray(dataset)
    )
    dist = brute_force(dataset, queries, "sqeuclidean")
    radius = kth_radius(dist, "sqeuclidean", 10)
    result = ivf_flat.range_search(
        ivf_flat.RangeSearchParams(), index, device_ndarray(queries), radius
    )
    check_exact(
        result, dist, "sqeuclidean", radius, tie_band(dist, n_cols, np.float32)
    )


# Host, device and scalar radii give the same answer, whatever the
# first-pass capacity.
@pytest.mark.parametrize("capacity_hint", [0, 1, 100000])
def test_radius_forms_and_capacity(capacity_hint):
    n_rows, n_cols, n_queries = 4000, 8, 30
    dataset, queries = make_data(n_rows, n_cols, n_queries, "sqeuclidean")
    index = ivf_flat.build(
        ivf_flat.IndexParams(n_lists=20), device_ndarray(dataset)
    )
    dist = brute_force(dataset, queries, "sqeuclidean")
    radii = np.array(
        [
            kth_radius(dist[q : q + 1], "sqeuclidean", 5 + q)
            for q in range(n_queries)
        ],
        dtype=np.float32,
    )
    params = ivf_flat.RangeSearchParams(capacity_hint=capacity_hint)
    assert params.capacity_hint == capacity_hint
    q_dev = device_ndarray(queries)
    on_device = ivf_flat.range_search(
        params, index, q_dev, device_ndarray(radii)
    )
    on_host = ivf_flat.range_search(params, index, q_dev, radii)
    check_exact(
        on_device,
        dist,
        "sqeuclidean",
        radii,
        tie_band(dist, n_cols, np.float32),
    )
    for a, b in zip(on_device, on_host):
        np.testing.assert_array_equal(to_np(a), to_np(b))
    # a scalar radius equals the same radius per query
    scalar = ivf_flat.range_search(params, index, q_dev, float(radii[0]))
    same = ivf_flat.range_search(
        params, index, q_dev, np.full(n_queries, radii[0], np.float32)
    )
    for a, b in zip(scalar, same):
        np.testing.assert_array_equal(to_np(a), to_np(b))


# A negative or NaN L2 radius matches nothing; an infinite one, every row.
def test_special_radii():
    n_rows, n_cols, n_queries = 1000, 4, 5
    dataset, queries = make_data(n_rows, n_cols, n_queries, "sqeuclidean")
    index = ivf_flat.build(
        ivf_flat.IndexParams(n_lists=8), device_ndarray(dataset)
    )
    params = ivf_flat.RangeSearchParams()
    q_dev = device_ndarray(queries)
    for r in (-1.0, float("nan")):
        d, i, o = ivf_flat.range_search(params, index, q_dev, r)
        assert to_np(i).shape == (0,) and to_np(d).shape == (0,)
        np.testing.assert_array_equal(to_np(o), np.zeros(n_queries + 1))
    d, i, o = ivf_flat.range_search(params, index, q_dev, float("inf"))
    np.testing.assert_array_equal(to_np(o), np.arange(n_queries + 1) * n_rows)


# A bitset filter removes exactly the filtered rows from the answer.
def test_filter():
    n_rows, n_cols, n_queries = 3000, 12, 25
    dataset, queries = make_data(n_rows, n_cols, n_queries, "sqeuclidean")
    index = ivf_flat.build(
        ivf_flat.IndexParams(n_lists=16), device_ndarray(dataset)
    )
    keep = np.arange(n_rows) % 3 != 0
    bits = np.zeros((n_rows + 31) // 32, dtype=np.uint32)
    for i in np.flatnonzero(keep):
        bits[i // 32] |= np.uint32(1) << np.uint32(i % 32)
    prefilter = filters.from_bitset(device_ndarray(bits))
    dist = brute_force(dataset, queries, "sqeuclidean")
    radius = kth_radius(dist, "sqeuclidean", 30)
    result = ivf_flat.range_search(
        ivf_flat.RangeSearchParams(),
        index,
        device_ndarray(queries),
        radius,
        filter=prefilter,
    )
    check_exact(
        result,
        dist,
        "sqeuclidean",
        radius,
        tie_band(dist, n_cols, np.float32),
        keep=keep,
    )


def pair_recall(got, ref):
    found = total = 0
    for (a, _), (b, _) in zip(rows(*got), rows(*ref)):
        total += len(b)
        found += np.isin(b, a).sum()
    return 1.0 if total == 0 else found / total


# Gap-rule calibration: its fields, index check, ground-truth overload,
# save/load, and recall of a calibrated search.
@pytest.mark.parametrize("metric", ["sqeuclidean", "inner_product"])
def test_calibration(metric):
    n_rows, n_cols = 20000, 16
    rng = np.random.default_rng(3)
    centers = rng.random((64, n_cols)).astype(np.float32)

    def sample(n):
        x = centers[rng.integers(0, 64, n)] + 0.05 * rng.standard_normal(
            (n, n_cols)
        ).astype(np.float32)
        if metric == "inner_product":
            x /= np.linalg.norm(x, axis=1, keepdims=True)
        return x.astype(np.float32)

    dataset, tuning, test = sample(n_rows), sample(400), sample(100)
    index = ivf_flat.build(
        ivf_flat.IndexParams(n_lists=128, metric=metric),
        device_ndarray(dataset),
    )
    dist = brute_force(dataset, tuning, metric)
    radii = [kth_radius(dist, metric, 10), kth_radius(dist, metric, 40)]
    loosest = min(radii) if metric == "inner_product" else max(radii)

    # the gap rule (test_cap_rule covers the cap rule)
    cal = ivf_flat.calibrate_range(
        index, device_ndarray(tuning), radii, rule="gap"
    )
    assert isinstance(cal, range_calibration.RangeCalibration)
    assert not cal.empty
    assert cal.metric == metric
    assert cal.rule == "gap" and cal.list_spreads.shape == (0,)
    assert cal.coverage == pytest.approx(0.995)
    assert cal.alpha == pytest.approx(0.008)
    np.testing.assert_array_equal(
        np.sort(cal.radii), np.sort(np.float32(radii))
    )
    assert (cal.n_queries > 0).all()
    assert ivf_flat.is_calibration_of(cal, index)
    other = ivf_flat.build(
        ivf_flat.IndexParams(n_lists=64, metric=metric),
        device_ndarray(dataset),
    )
    assert not ivf_flat.is_calibration_of(cal, other)

    # ground truth from the exact search gives the same margins
    params = ivf_flat.RangeSearchParams()
    gt = ivf_flat.range_search(params, index, device_ndarray(tuning), loosest)
    cal_gt = ivf_flat.calibrate_range(
        index, device_ndarray(tuning), radii, ground_truth=gt, rule="gap"
    )
    np.testing.assert_array_equal(cal_gt.margins, cal.margins)
    with pytest.raises(Exception):
        ivf_flat.calibrate_range(index, device_ndarray(tuning), [])

    # save / load
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "calibration.bin")
        range_calibration.save(path, cal)
        loaded = range_calibration.load(path)
    np.testing.assert_array_equal(loaded.radii, cal.radii)
    np.testing.assert_array_equal(loaded.margins, cal.margins)
    assert ivf_flat.is_calibration_of(loaded, index)

    # calibrated search of held-out queries
    test_radii = np.full(len(test), loosest, dtype=np.float32)
    margins = range_calibration.compute_probe_margins(loaded, test_radii)
    np.testing.assert_array_equal(
        to_np(margins),
        np.full(
            len(test),
            cal.margins[np.argmax(cal.radii == np.float32(loosest))],
            np.float32,
        ),
    )
    q_dev = device_ndarray(test)
    exact = ivf_flat.range_search(params, index, q_dev, test_radii)
    approx = ivf_flat.range_search(
        params, index, q_dev, test_radii, probe_margins=margins
    )
    assert pair_recall(approx, exact) >= 0.98
    for a, b in zip(
        approx,
        ivf_flat.range_search(
            params, index, q_dev, test_radii, calibration=loaded
        ),
    ):
        np.testing.assert_array_equal(to_np(a), to_np(b))
    # an infinite uniform margin probes every list
    every = range_calibration.compute_probe_margins(
        range_calibration.RangeCalibration.uniform(metric, float("inf")),
        test_radii,
    )
    full = ivf_flat.range_search(
        params, index, q_dev, test_radii, probe_margins=every
    )
    for a, b in zip(full, exact):
        np.testing.assert_array_equal(to_np(a), to_np(b))


def mixed_spread_clusters(n, n_cols, n_clusters, seed):
    """
    Clusters of two very different spreads: the even clusters are tight and
    shifted away from the wide odd ones. The gap margin that covers the wide
    lists probes the tight lists from far away, the cap rule does not.
    """
    rng = np.random.default_rng(seed)
    centers = rng.random((n_clusters, n_cols)).astype(np.float32)
    centers[0::2] += 4.0
    labels = rng.integers(0, n_clusters, n)
    spread = np.where(labels % 2 == 0, 0.01, 0.25).astype(np.float32)
    noise = rng.standard_normal((n, n_cols)).astype(np.float32)
    return (centers[labels] + spread[:, None] * noise).astype(np.float32)


# On lists of mixed spreads the cap rule is chosen, and its margins are
# searched with its list spreads.
def test_cap_rule():
    n_rows, n_cols, n_lists = 20000, 16, 64
    x = mixed_spread_clusters(n_rows + 500, n_cols, n_lists, seed=21)
    dataset, tuning, test = x[:n_rows], x[n_rows:-100], x[-100:]
    index = ivf_flat.build(
        ivf_flat.IndexParams(n_lists=n_lists), device_ndarray(dataset)
    )
    dist = brute_force(dataset, tuning, "sqeuclidean")
    # radii of the wide clusters' scale (upper quartile of the k-th distances)
    radii = [
        float(np.quantile(np.partition(dist, k - 1, axis=1)[:, k - 1], 0.75))
        for k in (10, 40)
    ]

    # the automatic choice is the cap rule on this data
    cal = ivf_flat.calibrate_range(index, device_ndarray(tuning), radii)
    assert cal.rule == "cap" and "cap" in repr(cal)
    spreads = cal.list_spreads
    assert spreads.shape == (n_lists,) and (spreads >= 0).all()
    assert spreads.min() < 0.5 * spreads.max()
    forced = ivf_flat.calibrate_range(
        index, device_ndarray(tuning), radii, rule="cap"
    )
    np.testing.assert_array_equal(forced.margins, cal.margins)
    gap = ivf_flat.calibrate_range(
        index, device_ndarray(tuning), radii, rule="gap"
    )
    assert gap.rule == "gap"
    with pytest.raises(ValueError):
        ivf_flat.calibrate_range(
            index, device_ndarray(tuning), radii, rule="disk"
        )
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "calibration.bin")
        range_calibration.save(path, cal)
        loaded = range_calibration.load(path)
    assert loaded.rule == "cap"
    np.testing.assert_array_equal(loaded.list_spreads, spreads)

    # cap-rule margins go with the list spreads
    test_radii = np.full(len(test), max(radii), dtype=np.float32)
    with pytest.raises(ValueError):
        range_calibration.compute_probe_margins(loaded, test_radii)
    d_spreads = device_ndarray.empty((n_lists,), dtype="float32")
    margins = range_calibration.compute_probe_margins(
        loaded, test_radii, list_spreads=d_spreads
    )
    np.testing.assert_array_equal(to_np(d_spreads), spreads)
    params = ivf_flat.RangeSearchParams()
    q_dev = device_ndarray(test)
    explicit = ivf_flat.range_search(
        params,
        index,
        q_dev,
        test_radii,
        probe_margins=margins,
        probe_list_spreads=d_spreads,
    )
    capped = ivf_flat.range_search(
        params, index, q_dev, test_radii, calibration=loaded
    )
    for a, b in zip(explicit, capped):
        np.testing.assert_array_equal(to_np(a), to_np(b))
    exact = ivf_flat.range_search(params, index, q_dev, test_radii)
    assert pair_recall(capped, exact) >= 0.98
    assert to_np(capped[1]).shape[0] <= to_np(exact[1]).shape[0]
    with pytest.raises(ValueError):
        ivf_flat.range_search(
            params,
            index,
            q_dev,
            test_radii,
            probe_margins=margins,
            calibration=loaded,
        )
    with pytest.raises(Exception):  # one spread per list of the index
        ivf_flat.range_search(
            params,
            index,
            q_dev,
            test_radii,
            probe_margins=margins,
            probe_list_spreads=spreads[:-1],
        )


# An empty calibration probes every list; bad arguments are rejected.
def test_empty_calibration_and_errors():
    cal = range_calibration.RangeCalibration()
    assert cal.empty
    assert "empty" in repr(cal)
    margins = range_calibration.compute_probe_margins(cal, [0.5, 1.0])
    assert np.isinf(to_np(margins)).all()
    dataset, queries = make_data(500, 4, 3, "sqeuclidean")
    index = ivf_flat.build(
        ivf_flat.IndexParams(n_lists=4), device_ndarray(dataset)
    )
    params = ivf_flat.RangeSearchParams()
    with pytest.raises(ValueError):
        ivf_flat.range_search(
            params, index, device_ndarray(queries), np.ones(2, np.float32)
        )  # neither 1 nor 3
    with pytest.raises(Exception):
        ivf_flat.range_search(
            params, index, device_ndarray(queries.astype(np.int8)), 1.0
        )
    with pytest.raises(ValueError):
        ivf_flat.range_search(
            params, ivf_flat.Index(), device_ndarray(queries), 1.0
        )
    # typed arguments reject None; the arguments after the radius are
    # keyword-only
    q_dev = device_ndarray(queries)
    with pytest.raises(TypeError):
        ivf_flat.range_search(None, index, q_dev, 1.0)
    with pytest.raises(TypeError):
        ivf_flat.range_search(params, None, q_dev, 1.0)
    with pytest.raises(TypeError):
        ivf_flat.range_search(params, index, q_dev, 1.0, None)
    with pytest.raises(TypeError):
        ivf_flat.calibrate_range(index, q_dev, [1.0], 0.9)
    with pytest.raises(TypeError):
        range_calibration.compute_probe_margins(None, [1.0])


def kth_radii(dist, metric, k):
    """Per query, the k-th neighbor's distance."""
    if metric == "inner_product":
        return -np.partition(-dist, k - 1, axis=1)[:, k - 1]
    return np.partition(dist, k - 1, axis=1)[:, k - 1]


def check_capped(capped, full, k, totals, exact_totals=True, status=None):
    """
    A capped answer (max_k = k) against the uncapped one: a query with at
    most k pairs gets its full row, one with more gets k of its pairs
    (sorted, with their distances); the totals are the uncapped counts (with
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
            assert status[q] == range_calibration.RANGE_TRUNCATED, q
        elif want < k or exact_totals:
            assert status[q] == range_calibration.RANGE_COMPLETE, q
        else:
            assert status[q] in (
                range_calibration.RANGE_COMPLETE,
                range_calibration.RANGE_TRUNCATED,
            ), q
    return truncated


# max_k caps rows at k of the uncapped pairs, with exact totals and
# truncated statuses; bad outputs are rejected.
def test_max_k():
    n_rows, n_cols, n_queries = 3000, 12, 26
    dataset, queries = make_data(n_rows, n_cols, n_queries, "sqeuclidean")
    index = ivf_flat.build(
        ivf_flat.IndexParams(n_lists=16), device_ndarray(dataset)
    )
    dist = brute_force(dataset, queries, "sqeuclidean")
    # 10 pairs for the even queries, 60 for the odd ones (radii between the
    # k-th and the k+1-th distance)
    radii = np.where(
        np.arange(n_queries) % 2 == 0,
        kth_radii(dist, "sqeuclidean", 10)
        + kth_radii(dist, "sqeuclidean", 11),
        kth_radii(dist, "sqeuclidean", 60)
        + kth_radii(dist, "sqeuclidean", 61),
    ).astype(np.float32) / np.float32(2)
    q_dev = device_ndarray(queries)
    totals = cp.full(n_queries, -1, dtype=cp.int64)
    status = cp.full(n_queries, 255, dtype=cp.uint8)

    assert ivf_flat.RangeSearchParams().max_k == 0
    assert ivf_flat.RangeSearchParams(max_k=7).max_k == 7
    full = ivf_flat.range_search(
        ivf_flat.RangeSearchParams(),
        index,
        q_dev,
        radii,
        total_neighbors=totals,
    )
    counts = np.diff(to_np(full[2]))
    np.testing.assert_array_equal(to_np(totals), counts)
    assert counts.max() > 30

    # the even queries have exactly 10 pairs: complete, not truncated, at
    # k = 10
    assert (counts == 10).sum() > n_queries // 4
    for k in (30, 10, 1):
        totals[:] = -1
        status[:] = 255
        capped = ivf_flat.range_search(
            ivf_flat.RangeSearchParams(max_k=k),
            index,
            q_dev,
            radii,
            total_neighbors=totals,
            status=status,
        )
        truncated = check_capped(
            capped, full, k, to_np(totals), status=to_np(status)
        )
        assert 0 < truncated
        assert k == 1 or truncated < n_queries
    # without totals, and with a cap no query reaches: the uncapped answer
    capped = ivf_flat.range_search(
        ivf_flat.RangeSearchParams(max_k=30), index, q_dev, radii
    )
    check_capped(capped, full, 30, counts)
    same = ivf_flat.range_search(
        ivf_flat.RangeSearchParams(max_k=int(counts.max()) + 1),
        index,
        q_dev,
        radii,
        status=status,
    )
    for a, b in zip(same, full):
        np.testing.assert_array_equal(to_np(a), to_np(b))
    assert (to_np(status) == ivf_flat.RANGE_COMPLETE).all()

    # totals must be one int64 per query, on the device
    params = ivf_flat.RangeSearchParams(max_k=5)
    for bad, error in (
        (cp.zeros(n_queries - 1, dtype=cp.int64), ValueError),
        (np.zeros(n_queries, dtype=np.int64), ValueError),
        (cp.zeros(n_queries, dtype=cp.int32), TypeError),
    ):
        with pytest.raises(error):
            ivf_flat.range_search(
                params, index, q_dev, radii, total_neighbors=bad
            )
    # statuses must be one uint8 per query, on the device
    for bad, error in (
        (cp.zeros(n_queries - 1, dtype=cp.uint8), ValueError),
        (np.zeros(n_queries, dtype=np.uint8), ValueError),
        (cp.zeros(n_queries, dtype=cp.int64), TypeError),
    ):
        with pytest.raises(error):
            ivf_flat.range_search(params, index, q_dev, radii, status=bad)
    assert (
        ivf_flat.RANGE_COMPLETE,
        ivf_flat.RANGE_OVERFLOW,
        ivf_flat.RANGE_INCOMPLETE,
        ivf_flat.RANGE_TRUNCATED,
    ) == (0, 1, 2, 3)
    with pytest.raises(Exception):  # a negative cap
        ivf_flat.range_search(
            ivf_flat.RangeSearchParams(max_k=-1), index, q_dev, radii
        )


def best_first(result, similarity):
    """Every row of a result sorted from the best pair, ties by index."""
    out = []
    for ids, ds in rows(*result):
        order = np.lexsort((ids, -ds if similarity else ds))
        out.append((ids[order], ds[order]))
    return out


def first_tie(best, limit=50):
    """The cut k of the first tie at the k-th pair of some sorted row."""
    for ids, ds in best:
        for i in range(min(limit, len(ds) - 1)):
            if ds[i] == ds[i + 1]:
                return i + 1
    return 0


# select "best" returns the k best pairs of the exact answer, ties by
# index, with exact totals and statuses.
@pytest.mark.parametrize("metric", ["sqeuclidean", "inner_product"])
def test_select_best(metric):
    n_rows, n_dup, n_cols, n_queries = 3000, 600, 12, 26
    dataset, queries = make_data(n_rows, n_cols, n_queries, metric, seed=4)
    # duplicated rows: ties of equal distances, broken by the smaller index
    dataset = np.concatenate([dataset, dataset[:n_dup]])
    index = ivf_flat.build(
        ivf_flat.IndexParams(n_lists=16, metric=metric),
        device_ndarray(dataset),
    )
    dist = brute_force(dataset, queries, metric)
    radii = (
        (kth_radii(dist, metric, 60) + kth_radii(dist, metric, 61)) / 2
    ).astype(np.float32)
    q_dev = device_ndarray(queries)
    sim = metric == "inner_product"

    assert ivf_flat.RangeSearchParams().select == "any"
    assert ivf_flat.RangeSearchParams(select="best").select == "best"
    with pytest.raises(ValueError):
        ivf_flat.RangeSearchParams(select="nearest")

    # every list is probed: the uncapped answer is the brute-force one
    full = ivf_flat.range_search(
        ivf_flat.RangeSearchParams(), index, q_dev, radii
    )
    check_exact(full, dist, metric, radii, tie_band(dist, n_cols, np.float32))
    best = best_first(full, sim)
    counts = np.array([len(ids) for ids, _ in best])
    k_tie = first_tie(best)
    assert counts.max() > 30 and k_tie > 0
    totals = cp.full(n_queries, -1, dtype=cp.int64)
    status = cp.full(n_queries, 255, dtype=cp.uint8)
    for k in (1, 30, k_tie, int(counts.max()) + 1, 0):
        got = ivf_flat.range_search(
            ivf_flat.RangeSearchParams(max_k=k, select="best"),
            index,
            q_dev,
            radii,
            total_neighbors=totals,
            status=status,
        )
        for q, ((ids, ds), (bids, bds)) in enumerate(zip(rows(*got), best)):
            m = len(bids) if k == 0 else min(k, len(bids))
            np.testing.assert_array_equal(ids, bids[:m], err_msg=f"{k} {q}")
            np.testing.assert_array_equal(ds, bds[:m], err_msg=f"{k} {q}")
        np.testing.assert_array_equal(to_np(totals), counts)
        truncated = (k > 0) & (counts > k)
        np.testing.assert_array_equal(
            to_np(status) == ivf_flat.RANGE_TRUNCATED, truncated
        )
