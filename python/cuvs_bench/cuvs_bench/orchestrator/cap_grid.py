#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

"""
Result-cap grids of the range mode, derived from the answer sizes.

A search parameter ``max_k`` (the algorithm's own range search) or ``topk``
(the top-k path) may be given as ``"median_x<N>"``: N times the median answer
size of the tuning queries at the run's radius, rounded up, at least 1. The
median comes from the dataset's ``tune_groundtruth_file`` (the ground truth
of the largest radius, which holds every smaller radius's pairs). A value
whose k exceeds the largest answer of the evaluation queries is dropped (the
cap would not cut any query), and so is a repeated k. The resolved grid is
written next to the results as ``cap_grid,<radius>.json``.
"""

import json
import math
import os
import re
import struct
from typing import Dict, List, Optional, Tuple

import numpy as np

_MEDIAN = re.compile(r"^median_x(\d+(?:\.\d+)?)$")
CAP_KEYS = ("max_k", "topk")


def _within(distances, radius, larger_is_better):
    d = distances.astype(np.float64)
    r = np.float64(np.float32(radius))
    return d >= r if larger_is_better else d <= r


def _layout(path: str):
    """(index dtype, header bytes, n_queries, total) of a range ground truth."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        head = f.read(16)
    nq32, tot32 = struct.unpack("<ii", head[:8])
    if nq32 >= 0 and tot32 >= 0 and size == 8 + 4 * nq32 + 8 * tot32:
        return np.int32, 8, nq32, tot32
    if len(head) == 16:
        nq64, tot64 = struct.unpack("<qq", head)
        if nq64 >= 0 and tot64 >= 0 and size == 16 + 8 * nq64 + 12 * tot64:
            return np.int64, 16, nq64, tot64
    raise ValueError(f"{path}: not a range ground truth")


def answer_sizes(
    path: str, radius: float, larger_is_better: bool
) -> np.ndarray:
    """
    Per-query number of pairs within ``radius`` in a range ground truth.

    The file is read in chunks of queries (memory-mapped), so that large
    ground truths need not fit in memory.
    """
    t, header, nq, total = _layout(path)
    isz = np.dtype(t).itemsize
    counts = np.memmap(path, dtype=t, mode="r", offset=header, shape=(nq,))
    dist = np.memmap(
        path,
        dtype=np.float32,
        mode="r",
        offset=header + isz * (nq + total),
        shape=(total,),
    )
    offsets = np.zeros(nq + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    sizes = np.zeros(nq, dtype=np.int64)
    step = 4096
    for q0 in range(0, nq, step):
        q1 = min(nq, q0 + step)
        b, e = int(offsets[q0]), int(offsets[q1])
        inside = _within(np.asarray(dist[b:e]), radius, larger_is_better)
        rows = np.repeat(
            np.arange(q0, q1), offsets[q0 + 1 : q1 + 1] - offsets[q0:q1]
        )
        sizes[q0:q1] = np.bincount(
            rows - q0, weights=inside, minlength=q1 - q0
        )
    return sizes


def _radius_entry(range_conf: dict, radius_name: str) -> dict:
    for r in range_conf.get("radii", []):
        if r.get("name") == radius_name:
            return r
    raise ValueError(
        f"radius '{radius_name}' is not in the dataset's range block"
    )


def cap_grid_basis(
    range_conf: dict, radius_name: str, larger_is_better: bool
) -> Dict[str, float]:
    """
    The tuning queries' median answer size and the evaluation queries'
    largest answer at radius ``radius_name`` (paths already resolved).
    """
    entry = _radius_entry(range_conf, radius_name)
    if "radius" not in entry:
        raise ValueError(
            f"median_x<N> caps need a fixed radius; '{radius_name}' has "
            "per-query radii"
        )
    tune = range_conf.get("tune_groundtruth_file")
    if not tune:
        raise ValueError(
            "median_x<N> caps need the dataset's tune_groundtruth_file"
        )
    radius = float(entry["radius"])
    tune_sizes = answer_sizes(tune, radius, larger_is_better)
    test_sizes = answer_sizes(
        entry["groundtruth_file"], radius, larger_is_better
    )
    return {
        "radius": radius,
        "tune_queries": int(tune_sizes.shape[0]),
        "tune_median_answer": float(np.median(tune_sizes)),
        "test_max_answer": int(test_sizes.max()) if test_sizes.size else 0,
    }


def resolve_cap_grid(
    search_combos: List[dict],
    range_conf: Optional[dict],
    radius_name: Optional[str],
    larger_is_better: bool,
    record_dir: Optional[str] = None,
) -> Tuple[List[dict], Optional[dict]]:
    """
    Resolve ``"median_x<N>"`` values of ``max_k`` / ``topk`` in expanded
    search combinations.

    Returns the combinations to run and a record of the grid (``None`` when
    no value needed resolving). Each resolved combination also carries
    ``max_k_median_multiple`` (N) and ``tune_median_answer``.
    """
    symbolic = [
        c
        for c in search_combos
        if any(
            isinstance(c.get(k), str) and _MEDIAN.match(c[k]) for k in CAP_KEYS
        )
    ]
    if not symbolic:
        return search_combos, None
    if not range_conf or not radius_name:
        raise ValueError("median_x<N> caps need a range run (--range-radius)")
    basis = cap_grid_basis(range_conf, radius_name, larger_is_better)
    record = dict(basis, radius_name=radius_name, values={}, dropped=[])
    out, seen = [], set()
    for combo in search_combos:
        combo = dict(combo)
        drop = None
        for key in CAP_KEYS:
            value = combo.get(key)
            m = _MEDIAN.match(value) if isinstance(value, str) else None
            if not m:
                continue
            multiple = float(m.group(1))
            k = max(1, math.ceil(multiple * basis["tune_median_answer"]))
            record["values"][value] = k
            if k > basis["test_max_answer"]:
                drop = (
                    f"{key}={value} gives k={k}, above the largest answer "
                    f"({basis['test_max_answer']}) at {radius_name}: dropped"
                )
            combo[key] = k
            combo["max_k_median_multiple"] = multiple
            combo["tune_median_answer"] = basis["tune_median_answer"]
        if drop is None:
            key = json.dumps(
                {
                    k: v
                    for k, v in combo.items()
                    if k != "max_k_median_multiple"
                },
                sort_keys=True,
            )
            if key in seen:
                drop = f"{combo} repeats a k already in the grid: dropped"
            seen.add(key)
        if drop is not None:
            record["dropped"].append(drop)
            print(f"cap grid: {drop}")
            continue
        out.append(combo)
    print(
        f"cap grid at {radius_name}: tuning median answer "
        f"{basis['tune_median_answer']:g}, largest answer "
        f"{basis['test_max_answer']}, k = {record['values']}"
    )
    if record_dir:
        os.makedirs(record_dir, exist_ok=True)
        with open(
            os.path.join(record_dir, f"cap_grid,{radius_name}.json"), "w"
        ) as f:
            json.dump(record, f, indent=2)
    return out, record


__all__ = ["answer_sizes", "cap_grid_basis", "resolve_cap_grid"]
