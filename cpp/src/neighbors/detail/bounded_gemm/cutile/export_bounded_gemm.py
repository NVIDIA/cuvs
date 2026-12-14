# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export the fused GEMM + threshold cuTile kernels to cubin."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cuda.tile as ct
from cuda.tile.compilation import (
    ArrayConstraint,
    CallingConvention,
    ConstantConstraint,
    KernelSignature,
    ScalarConstraint,
    export_kernel,
)

# CI enables Python safe-path mode, so the script directory is not guaranteed
# to be importable even when this file is executed directly.
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from bounded_gemm_kernel import (  # noqa: E402
    DATA_TYPES,
    INDEX_TYPES,
    METRICS,
    accumulator_dtype,
    data_dtype,
    kernel_symbol,
    make_kernel,
)


def _matrix_constraint(elem_dtype, bytes_per_elem: int) -> ArrayConstraint:
    """Row-major device matrix whose base and row pitch are 16-byte aligned."""
    return ArrayConstraint(
        elem_dtype,
        ndim=2,
        index_dtype=ct.int32,
        stride_lower_bound_incl=(0, None),
        # Queries and dataset are read-only and may legally share storage.
        alias_groups=("read_only_inputs",),
        may_alias_internally=False,
        stride_constant=(None, 1),
        stride_divisible_by=(16 // bytes_per_elem, 1),
        base_addr_divisible_by=16,
    )


def _vector_constraint(elem_dtype) -> ArrayConstraint:
    return ArrayConstraint(
        elem_dtype,
        ndim=1,
        index_dtype=ct.int32,
        stride_lower_bound_incl=(None,),
        alias_groups=("read_only_inputs",),
        may_alias_internally=False,
        stride_constant=(1,),
        base_addr_divisible_by=16,
    )


def _mask_constraint(tile_m: int, tile_n: int) -> ArrayConstraint:
    """Whole tiles of mask bytes: [tiles_m * tile_m, tiles_n * tile_n / 8]."""
    return ArrayConstraint(
        ct.uint8,
        ndim=2,
        index_dtype=ct.int32,
        stride_lower_bound_incl=(0, None),
        alias_groups=(),
        may_alias_internally=False,
        stride_constant=(None, 1),
        stride_divisible_by=(tile_n // 8, 1),
        shape_divisible_by=(tile_m, tile_n // 8),
        base_addr_divisible_by=16,
    )


def _kernel_signature(
    data_type: str, tile_m: int, tile_n: int, tile_k: int
) -> KernelSignature:
    elem = data_dtype(data_type)
    matrix = _matrix_constraint(elem, 2 if data_type == "half" else 1)
    vector = _vector_constraint(accumulator_dtype(data_type))
    return KernelSignature(
        parameters=[
            matrix,
            matrix,
            vector,
            vector,
            vector,
            _mask_constraint(tile_m, tile_n),
            ScalarConstraint(ct.int32),
            ScalarConstraint(ct.int32),
            ConstantConstraint(tile_m),
            ConstantConstraint(tile_n),
            ConstantConstraint(tile_k),
        ],
        calling_convention=CallingConvention.cutile_python_v1(),
    ).with_symbol(kernel_symbol(data_type))


def export_binary(
    output_file: Path,
    *,
    data_type: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    gpu_code: str,
    occupancy: int | None = None,
) -> str:
    signature = _kernel_signature(data_type, tile_m, tile_n, tile_k)
    export_kernel(
        kernel=make_kernel(
            data_type, tile_n, gpu_code=gpu_code, occupancy=occupancy
        ),
        signatures=[signature],
        output_file=str(output_file),
        gpu_code=gpu_code,
        output_format="cubin",
    )
    return signature.symbol


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_file", type=Path)
    parser.add_argument("--format", choices=("cubin",), default="cubin")
    parser.add_argument("--data-type", choices=DATA_TYPES, required=True)
    parser.add_argument("--metric", choices=METRICS, required=True)
    parser.add_argument("--index-type", choices=INDEX_TYPES, required=True)
    parser.add_argument("--tile-m", type=int, required=True)
    parser.add_argument("--tile-n", type=int, required=True)
    parser.add_argument("--tile-k", type=int, required=True)
    parser.add_argument(
        "--gpu-code", required=True, help="Target SM for cubin export"
    )
    parser.add_argument("--occupancy", type=int)
    args = parser.parse_args()

    export_binary(
        args.output_file,
        data_type=args.data_type,
        tile_m=args.tile_m,
        tile_n=args.tile_n,
        tile_k=args.tile_k,
        gpu_code=args.gpu_code,
        occupancy=args.occupancy,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
