#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

r"""
Write a unit-normalized copy of a cuvs-bench binary file.

On unit vectors the inner product is the cosine similarity, so a normalized
copy lets a dataset be searched by cosine with the ``inner_product``
distance. The input may be any of ``.fbin``, ``.f16bin`` / ``.hbin``,
``.u8bin`` and ``.i8bin``; the output type follows the output extension
(``.fbin`` or ``.f16bin``). Rows are normalized in float32 and streamed in
chunks, so files larger than memory are fine. Zero rows stay zero.

The input may also be a partial download of the first rows of a larger file
(its header still counts the full file), if ``--rows`` is given.

Usage::

    python -m cuvs_bench.get_dataset.normalize_bin base.1B.u8bin \\
        base.10M.normalized.f16bin --rows 10000000
"""

import argparse
import os

import numpy as np

from cuvs_bench._bin_format import read_bin_header, write_bin_header

_DTYPES = {
    "fbin": np.float32,
    "f16bin": np.float16,
    "hbin": np.float16,
    "u8bin": np.uint8,
    "i8bin": np.int8,
}


def dtype_of(path: str):
    """Element type implied by a cuvs-bench file extension."""
    ext = os.path.basename(path).rsplit(".", 1)[-1]
    if ext not in _DTYPES:
        raise ValueError(f"unknown binary file extension: {path}")
    return _DTYPES[ext]


def normalize_bin(
    src: str,
    dst: str,
    rows: int = 0,
    chunk_rows: int = 1 << 18,
) -> int:
    """Write the unit-normalized first ``rows`` rows (0: all) of ``src``.

    Returns
    -------
    int
        Number of zero rows (copied as zeros).
    """
    in_dtype = dtype_of(src)
    out_dtype = dtype_of(dst)
    if out_dtype not in (np.float32, np.float16):
        raise ValueError("the output must be a .fbin or .f16bin file")
    itemsize = np.dtype(in_dtype).itemsize
    try:
        n, d, header = read_bin_header(src, itemsize)
    except ValueError:
        # A partial download of the first rows of a larger file (e.g.
        # ``curl -r 0-<bytes>``): its header still counts the full file.
        n, d = (int(v) for v in np.fromfile(src, dtype=np.uint32, count=2))
        header = 8
        have = (os.path.getsize(src) - header) // (d * itemsize)
        if not rows or have < rows:
            raise
        n = rows
    if rows:
        n = min(n, rows)
    data = np.memmap(
        src, dtype=in_dtype, mode="r", offset=header, shape=(n, d)
    )
    zero = 0
    with open(dst, "wb") as f:
        write_bin_header(f, n, d)
        for s in range(0, n, chunk_rows):
            x = np.array(data[s : s + chunk_rows], dtype=np.float32)
            norm = np.linalg.norm(x, axis=1, keepdims=True)
            zero += int((norm == 0).sum())
            x /= np.maximum(norm, np.float32(1e-30))
            x.astype(out_dtype).tofile(f)
    return zero


def main():
    p = argparse.ArgumentParser(
        prog="normalize_bin",
        description="Write a unit-normalized copy of a cuvs-bench binary file.",
    )
    p.add_argument("input")
    p.add_argument("output", help="output .fbin or .f16bin file")
    p.add_argument(
        "--rows", type=int, default=0, help="only the first ROWS rows"
    )
    p.add_argument("--chunk-rows", type=int, default=1 << 18)
    a = p.parse_args()
    zero = normalize_bin(a.input, a.output, a.rows, a.chunk_rows)
    if zero:
        print(f"{zero} zero rows were written as zeros")


if __name__ == "__main__":
    main()
