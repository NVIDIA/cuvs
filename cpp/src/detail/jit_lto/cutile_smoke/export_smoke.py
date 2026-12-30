# =============================================================================
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# =============================================================================
"""Export the standalone cuTile embedding smoke kernel."""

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
    KernelSignature,
    export_kernel,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

from smoke_kernel import TILE_SIZE, cutile_smoke_add


def _compile_tileir_to_cubin(
    bytecode_file: Path, output_file: Path, gpu_code: str, *, lineinfo: bool
) -> None:
    flags = ["--gpu-name", gpu_code, "-O3"]
    if lineinfo:
        flags.append("--lineinfo")
    tileiras = shutil.which("tileiras")
    if tileiras is not None:
        subprocess.run(
            [tileiras, str(bytecode_file), "-o", str(output_file), *flags],
            check=True,
        )
        return
    from cuda.tile._compile import _find_compiler_bin

    _find_compiler_bin().run(
        [str(bytecode_file), "-o", str(output_file)], flags, None
    )


def _array_constraint() -> ArrayConstraint:
    return ArrayConstraint(
        ct.float32,
        ndim=1,
        index_dtype=ct.int32,
        stride_lower_bound_incl=(None,),
        alias_groups=(),
        may_alias_internally=False,
        stride_constant=(1,),
        stride_divisible_by=(1,),
        shape_divisible_by=(TILE_SIZE,),
        base_addr_divisible_by=16,
    )


def _signature() -> KernelSignature:
    array = _array_constraint()
    return KernelSignature(
        parameters=[array, array, array],
        calling_convention=CallingConvention.cutile_python_v1(),
    ).with_symbol("cutile_smoke_add")


def _export_one(
    output_file: Path,
    *,
    tile_m: int,
    tile_n: int,
    tile_k: int,
    gpu_code: str,
    lineinfo: bool,
) -> None:
    if (tile_m, tile_n, tile_k) != (TILE_SIZE, 1, 1):
        raise ValueError("cutile smoke kernel requires a 256x1x1 tile")

    with tempfile.TemporaryDirectory() as tmpdir:
        bytecode_file = Path(tmpdir) / "kernel.tileir"
        export_kernel(
            kernel=cutile_smoke_add,
            signatures=[_signature()],
            output_file=str(bytecode_file),
            gpu_code=gpu_code,
            output_format="tileir_bytecode",
        )
        _compile_tileir_to_cubin(
            bytecode_file,
            output_file,
            gpu_code,
            lineinfo=lineinfo,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-json", type=Path)
    parser.add_argument("output_file", type=Path, nargs="?")
    parser.add_argument("--format", choices=("cubin",))
    parser.add_argument("--data-type", choices=("float",))
    parser.add_argument("--metric", choices=("add",))
    parser.add_argument("--index-type", choices=("int32",))
    parser.add_argument("--tile-m", type=int)
    parser.add_argument("--tile-n", type=int)
    parser.add_argument("--tile-k", type=int)
    parser.add_argument("--gpu-code")
    parser.add_argument("--lineinfo", action="store_true")
    args = parser.parse_args()

    if args.batch_json is not None:
        entries = json.loads(args.batch_json.read_text(encoding="utf-8"))
        for entry in entries:
            _export_one(
                Path(entry["output_file"]),
                tile_m=int(entry["tile_m"]),
                tile_n=int(entry["tile_n"]),
                tile_k=int(entry["tile_k"]),
                gpu_code=entry["gpu_code"],
                lineinfo=bool(entry.get("lineinfo", False)),
            )
        return 0

    for name in (
        "output_file",
        "format",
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
        tile_m=args.tile_m,
        tile_n=args.tile_n,
        tile_k=args.tile_k,
        gpu_code=args.gpu_code,
        lineinfo=args.lineinfo,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
