#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for generate_groundtruth CPU search metrics."""

import numpy as np
import pytest

from cuvs_bench.generate_groundtruth import __main__ as generate_groundtruth
from cuvs_bench.generate_groundtruth.__main__ import cpu_search


def _use_numpy_backend(monkeypatch):
    # cpu_search uses the module xp backend. Keep these CPU tests on NumPy
    # even when the GPU stack is installed and xp is CuPy.
    monkeypatch.setattr(generate_groundtruth, "xp", np)


def test_sqeuclidean_default_path(monkeypatch):
    _use_numpy_backend(monkeypatch)
    dataset = np.array(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32
    )
    queries = np.array([[0.0, 0.0]], dtype=np.float32)

    distances, indices = cpu_search(
        dataset, queries, k=2, metric="sqeuclidean"
    )

    assert indices.shape == (1, 2)
    assert indices[0, 0] == 0
    assert distances[0, 0] == pytest.approx(0.0)


def test_default_metric_is_sqeuclidean(monkeypatch):
    _use_numpy_backend(monkeypatch)
    dataset = np.array([[0.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    queries = np.array([[0.0, 0.0]], dtype=np.float32)

    distances, indices = cpu_search(dataset, queries, k=1)

    assert indices[0, 0] == 0
    assert distances[0, 0] == pytest.approx(0.0)
