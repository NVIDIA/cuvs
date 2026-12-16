# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""cuTile fused GEMM + threshold kernel.

Each block scores one tile of queries against one tile of dataset rows and
writes one bit per pair: set when the pair's squared L2 distance is within
the query's limit. Nothing reduces over the accumulator tile, which keeps
cuTile on its fast MMA schedule; the set bits are appended by a CUDA kernel.
"""

from __future__ import annotations

import cuda.tile as ct

ConstInt = ct.Constant[int]

DATA_TYPES = ("half", "int8")
METRICS = ("l2",)
INDEX_TYPES = ("int32",)


def data_dtype(data_type: str):
    return {"half": ct.float16, "int8": ct.int8}[data_type]


def accumulator_dtype(data_type: str):
    """Type of the dot products, norms, and limits."""
    return {"half": ct.float32, "int8": ct.int32}[data_type]


def data_abbrev(data_type: str) -> str:
    return {"half": "h", "int8": "i8"}[data_type]


def kernel_symbol(data_type: str) -> str:
    """Must stay in sync with bounded_gemm_kernel_entrypoint() in bounded_gemm_planner.hpp."""
    return f"bounded_gemm_{data_abbrev(data_type)}"


def make_kernel(
    data_type: str,
    tile_n: int,
    *,
    gpu_code: str = "sm_80",
    occupancy: int | None = None,
):
    if data_type not in DATA_TYPES:
        raise ValueError(f"Unsupported data_type {data_type!r}")
    if tile_n % 32 != 0:
        raise ValueError("tile_n must be a multiple of 32 mask bits")

    acc_dtype = accumulator_dtype(data_type)
    kernel_options = {}
    if occupancy is not None:
        kernel_options["occupancy"] = ct.ByTarget(**{gpu_code: occupancy})

    @ct.kernel(**kernel_options)
    def bounded_gemm_kernel(
        Q,
        X,
        Q_norm,
        X_norm,
        Limit,
        Mask,
        M,
        N,
        tm: ConstInt,
        tn: ConstInt,
        tk: ConstInt,
    ):
        bm = ct.bid(0)
        bn = ct.bid(1)
        zero_pad = ct.PaddingMode.ZERO

        accumulator = ct.zeros((tm, tn), acc_dtype)
        for k in range(ct.num_tiles(Q, axis=1, shape=(tm, tk))):
            q = ct.load(
                Q, index=(bm, k), shape=(tm, tk), padding_mode=zero_pad
            )
            x_t = ct.load(
                X,
                index=(k, bn),
                shape=(tk, tn),
                padding_mode=zero_pad,
                order=(1, 0),
            )
            accumulator = ct.mma(q, x_t, accumulator)

        q_norm = ct.load(
            Q_norm, index=(bm,), shape=(tm,), padding_mode=zero_pad
        )
        x_norm = ct.load(
            X_norm, index=(bn,), shape=(tn,), padding_mode=zero_pad
        )
        limit = ct.load(Limit, index=(bm,), shape=(tm,), padding_mode=zero_pad)
        distance = q_norm[:, None] + x_norm[None, :] - 2 * accumulator

        # Padded rows and columns score as zero vectors, so mask them out.
        row = bm * tm + ct.arange(tm, dtype=ct.int32)
        col = bn * tn + ct.arange(tn, dtype=ct.int32)
        keep = (
            (distance <= limit[:, None])
            & (row[:, None] < M)
            & (col[None, :] < N)
        )

        # Bit j % 8 of byte Mask[bm * tm + i, (bn * tn + j) / 8] is pair (i, j).
        bits = ct.astype(keep, ct.uint8).reshape((tm, tn // 8, 8))
        shift = ct.arange(8, dtype=ct.uint8)[None, None, :]
        packed = ct.sum(ct.bitwise_lshift(bits, shift), axis=2)
        ct.store(Mask, index=(bm, bn), tile=ct.astype(packed, ct.uint8))

    return bounded_gemm_kernel
