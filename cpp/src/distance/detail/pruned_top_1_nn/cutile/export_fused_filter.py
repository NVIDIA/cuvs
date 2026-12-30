# =============================================================================
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
"""Export the pruned 1-NN's fused first-filter cuTile kernel to cubin."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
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

from fused_filter_kernel import kernel_symbol, make_kernel  # noqa: E402


def _matrix():
    """float16, row-major, unit last stride, 16-byte aligned base and row pitch."""
    return ArrayConstraint(
        ct.float16,
        ndim=2,
        index_dtype=ct.int32,
        stride_lower_bound_incl=(0, None),
        alias_groups=("read_only_inputs",),
        may_alias_internally=False,
        stride_constant=(None, 1),
        stride_divisible_by=(8, 1),
        base_addr_divisible_by=16,
    )


def _vector(elem_dtype, alias_groups=()):
    return ArrayConstraint(
        elem_dtype,
        ndim=1,
        index_dtype=ct.int32,
        stride_lower_bound_incl=(None,),
        alias_groups=alias_groups,
        may_alias_internally=False,
        stride_constant=(1,),
        base_addr_divisible_by=16,
    )


def _bitmap():
    return ArrayConstraint(
        ct.uint32,
        ndim=2,
        index_dtype=ct.int32,
        stride_lower_bound_incl=(0, None),
        alias_groups=(),
        may_alias_internally=False,
        stride_constant=(None, 1),
        base_addr_divisible_by=16,
    )


def _signature(data_type: str, tile_m: int, tile_n: int, tile_k: int):
    # Argument order of the C++ launch: each array as (pointer, shape..., stride...), then the
    # scalars; the tile sizes are compiled in.
    read_only = ("read_only_inputs",)
    return KernelSignature(
        parameters=[
            _matrix(),  # rows (n_rows, d)
            _matrix(),  # centroids (n_centroids, d)
            _vector(ct.float32, read_only),  # row_norms over d'
            _vector(ct.float32, read_only),  # centroid_norms over d'
            _vector(ct.int64, read_only),  # best: packed winner per row
            _bitmap(),  # bitmap words per row
            ScalarConstraint(ct.int32),  # n_centroids
            ScalarConstraint(ct.float32),  # ratio
            ScalarConstraint(ct.int32),  # d'
            ConstantConstraint(tile_m),
            ConstantConstraint(tile_n),
            ConstantConstraint(tile_k),
        ],
        calling_convention=CallingConvention.cutile_python_v1(),
    ).with_symbol(kernel_symbol(data_type))


def _export_one(
    output_file: Path,
    *,
    data_type: str,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    gpu_code: str,
    occupancy: int | None,
    lineinfo: bool,
) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        bytecode_file = Path(tmpdir) / "kernel.tileir"
        export_kernel(
            kernel=make_kernel(gpu_code=gpu_code, occupancy=occupancy),
            signatures=[_signature(data_type, tile_m, tile_n, tile_k)],
            output_file=str(bytecode_file),
            gpu_code=gpu_code,
            output_format="tileir_bytecode",
        )
        flags = ["--gpu-name", gpu_code, "-O3"]
        if lineinfo:
            flags.append("--lineinfo")
        tileiras = shutil.which("tileiras")
        if tileiras is not None:
            subprocess.run(
                [
                    tileiras,
                    str(bytecode_file),
                    "-o",
                    str(output_file),
                    *flags,
                ],
                check=True,
            )
        else:
            from cuda.tile._compile import _find_compiler_bin

            _find_compiler_bin().run(
                [str(bytecode_file), "-o", str(output_file)], flags, None
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-json", type=Path)
    parser.add_argument("output_file", type=Path, nargs="?")
    parser.add_argument("--format", choices=("cubin",), default="cubin")
    parser.add_argument("--data-type", choices=("half",))
    parser.add_argument("--metric", choices=("l2",))
    parser.add_argument("--index-type", choices=("int32",))
    parser.add_argument("--tile-m", type=int)
    parser.add_argument("--tile-n", type=int)
    parser.add_argument("--tile-k", type=int)
    parser.add_argument("--gpu-code")
    parser.add_argument("--occupancy", type=int)
    parser.add_argument("--lineinfo", action="store_true")
    args = parser.parse_args()

    if args.batch_json is not None:
        entries = json.loads(args.batch_json.read_text(encoding="utf-8"))
        for entry in entries:
            _export_one(
                Path(entry["output_file"]),
                data_type=entry["data_type"],
                tile_m=int(entry["tile_m"]),
                tile_n=int(entry["tile_n"]),
                tile_k=int(entry["tile_k"]),
                gpu_code=entry["gpu_code"],
                occupancy=(
                    int(entry["occupancy"])
                    if entry.get("occupancy") is not None
                    else None
                ),
                lineinfo=bool(entry.get("lineinfo", False)),
            )
        return 0

    for name in (
        "output_file",
        "data_type",
        "metric",
        "index_type",
        "tile_m",
        "tile_n",
        "tile_k",
        "gpu_code",
    ):
        if getattr(args, name) is None:
            parser.error(
                f"--{name.replace('_', '-')} is required without --batch-json"
            )

    _export_one(
        args.output_file,
        data_type=args.data_type,
        tile_m=args.tile_m,
        tile_n=args.tile_n,
        tile_k=args.tile_k,
        gpu_code=args.gpu_code,
        occupancy=args.occupancy,
        lineinfo=args.lineinfo,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
