"""Exports the batched cuTile predict kernel (pq_exp_fused_predict.py) to a cubin.

A cubin is the compiled GPU code of the kernel for one GPU architecture. The C++ side loads this file
(see pq_exp_top_1_nn.cuh) and launches the kernel from it.

Modeled on export_fused_1nn.py in src/distance/detail/fused_distance_nn/cutile. Not part of the library.

Example (run in the container, in this folder):
  python pq_exp_export_predict.py /path/to/pq_predict.cubin --tile-m 128 --tile-n 256 --tile-k 8 \
      --gpu-code sm_90 --layout relaxed

The kernel without the loop over k (pq_len <= tile_k only; compare it with the default, looped one):
  python pq_exp_export_predict.py /path/to/pq_predict_len2.cubin --tile-m 64 --tile-n 64 --tile-k 8 \
      --occupancy 3 --variant single_k --pq-len 2
"""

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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pq_exp_fused_predict import make_kernel, make_kernel_single_k  # noqa: E402

# The name the C++ side looks the kernel up by.
KERNEL_SYMBOL = "pq_predict_batched"


def tile_k_for_pq_len(pq_len):
    """The tile_k to use with --variant single_k: the smallest multiple of 8 that holds pq_len.

    8 is the k of one tf32 matmul instruction (tile_k = 4 also gives wrong rows, see pq_exp_mma_repro.py).
    """
    return max(8, (pq_len + 7) // 8 * 8)


def array_constraint(ndim, dtype, row_alignment_elements, read_only):
    """The promises about one array, so that the compiler can choose faster loads.

    The last axis is contiguous (stride 1). `row_alignment_elements` says that the other strides are
    multiples of that many elements (1 = no promise: "relaxed"; 4 = 16-byte rows for float32: "strict").
    The base address is 16-byte aligned. A wrong promise gives wrong results, so use "strict" only
    when pq_len is a multiple of 4.
    """
    return ArrayConstraint(
        dtype,
        ndim=ndim,
        index_dtype=ct.int32,
        stride_lower_bound_incl=(0,) * (ndim - 1) + (None,),
        alias_groups=("read_only_inputs",) if read_only else (),
        may_alias_internally=False,
        stride_constant=(None,) * (ndim - 1) + (1,),
        stride_divisible_by=(row_alignment_elements,) * (ndim - 1) + (1,),
        shape_divisible_by=(1,) * ndim,
        base_addr_divisible_by=16,
    )


def kernel_signature(tile_m, tile_n, tile_k, row_alignment_elements):
    # The order and the kinds are those of the arguments of predict_batched_kernel.
    return KernelSignature(
        parameters=[
            array_constraint(3, ct.float32, row_alignment_elements, read_only=True),  # Points
            array_constraint(3, ct.float32, row_alignment_elements, read_only=True),  # Centers
            array_constraint(2, ct.float32, row_alignment_elements, read_only=True),  # CenterNorms
            array_constraint(2, ct.int32, 1, read_only=False),  # Labels
            ScalarConstraint(ct.int32),  # n_centers
            ConstantConstraint(tile_m),  # tm
            ConstantConstraint(tile_n),  # tn
            ConstantConstraint(tile_k),  # tk
        ],
        calling_convention=CallingConvention.cutile_python_v1(),
    ).with_symbol(KERNEL_SYMBOL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_file", type=Path)
    parser.add_argument("--tile-m", type=int, required=True)
    parser.add_argument("--tile-n", type=int, required=True)
    parser.add_argument("--tile-k", type=int, required=True)
    parser.add_argument("--gpu-code", default="sm_90")
    parser.add_argument("--layout", choices=("relaxed", "strict"), default="relaxed")
    parser.add_argument("--occupancy", type=int, default=None,
                        help="hint: how many blocks should fit on one SM (default: no hint)")
    parser.add_argument("--variant", choices=("loop", "single_k"), default="loop",
                        help="loop: the kernel with the loop over k (any pq_len, default); single_k: no loop over k, "
                             "needs --pq-len <= --tile-k (see tile_k_for_pq_len for the tile_k to use)")
    parser.add_argument("--pq-len", type=int, default=None,
                        help="pq_len the kernel will be used with; required by --variant single_k, where it is "
                             "checked against --tile-k")
    args = parser.parse_args()

    if args.variant == "single_k":
        if args.pq_len is None:
            parser.error("--variant single_k needs --pq-len")
        if args.pq_len > args.tile_k:
            parser.error(f"--variant single_k needs pq_len <= tile_k (pq_len {args.pq_len}, tile_k {args.tile_k}; "
                         f"tile_k_for_pq_len({args.pq_len}) = {tile_k_for_pq_len(args.pq_len)})")
    factory = make_kernel_single_k if args.variant == "single_k" else make_kernel

    row_alignment_elements = 4 if args.layout == "strict" else 1
    export_kernel(
        kernel=factory(args.tile_m, args.tile_n, args.tile_k, args.occupancy, args.gpu_code),
        signatures=[kernel_signature(args.tile_m, args.tile_n, args.tile_k, row_alignment_elements)],
        output_file=str(args.output_file),
        gpu_code=args.gpu_code,
        output_format="cubin",
    )
    print(f"wrote {args.output_file} (symbol {KERNEL_SYMBOL}, {args.gpu_code}, {args.layout}, "
          f"tiles {args.tile_m} x {args.tile_n} x {args.tile_k}, occupancy hint {args.occupancy}, "
          f"variant {args.variant}" + (f", pq_len {args.pq_len}" if args.pq_len is not None else "") + ")")


if __name__ == "__main__":
    main()
