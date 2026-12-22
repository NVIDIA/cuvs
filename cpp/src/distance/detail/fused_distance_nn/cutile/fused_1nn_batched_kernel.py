"""Batched cuTile fused GEMM + 1-NN. For every problem b: the nearest center of every point.

A copy of the library's fused_1nn_kernel.py (src/distance/detail/fused_distance_nn/cutile) with a
subspace axis on every tensor, L2 only, and labels only (no distances, no points' norms).

WARNING: both kernels require tile_n to divide n_centers (n_centers % tile_n == 0). They do not mask a partial last
tile of centers: the padded centers of such a tile are zeros with a zero norm, so their score is 0 and they can win
the argmin, which gives labels >= n_centers. The library enforces it: every row of
fused_1nn_batched_cutile_matrix.json is checked at compile time (cutile_predict_kernel_configs_valid) and every launch
at run time (top_1_nn_cutile_batched). n_centers is pq_book_size = 2^pq_bits (16 .. 256), so a power-of-two tile_n up
to n_centers always divides it.
Why there is no mask: removing it made the predict 8-17% faster at 256 centers (bench/tn_divides_study, 2026-12-22).
The n_centers argument is kept so that the kernel signature (and the C++ launcher) stays the same.
"""

import cuda.tile as ct

ConstInt = ct.Constant[int]


def packed_index_masks(tile_n: int) -> tuple[int, int]:
    """The masks of the packed argmin (see reduce_scores in the kernels).

    The column of a score in its tile of centers (0 .. tile_n - 1) is put into the lowest bits of the
    float's mantissa, so that one min over the packed scores gives the smallest score and its column at
    once (one FMNMX per pair, instead of a compare and two selects for the score and the index).
    Returns (clear, index): `bits & clear` drops the low bits, `bits & index` reads the column back.
    The scores lose ceil(log2(tile_n)) mantissa bits (2^-17 relative for tile_n = 64), far below the
    TF32 error of the dot products. Ties: among scores equal after the low bits are dropped, the smallest
    column wins for a positive score and the largest for a negative one.
    """
    index_bits = (tile_n - 1).bit_length()
    return -(1 << index_bits), (1 << index_bits) - 1


def make_kernel(tile_m: int, tile_n: int, tile_k: int, occupancy: int | None = None, gpu_code: str = "sm_90"):
    # occupancy: a hint for how many blocks should fit on one SM at the same time (None = no hint).
    kernel_options = {}
    if occupancy is not None:
        kernel_options["occupancy"] = ct.ByTarget(**{gpu_code: occupancy})
    clear_mask, index_mask = packed_index_masks(tile_n)

    @ct.kernel(**kernel_options)
    def predict_batched_kernel(
        Points,  # [n_batches, n_rows, dim]       float32
        Centers,  # [n_batches, n_centers, dim]    float32
        CenterNorms,  # [n_batches, n_centers]         float32, squared norms
        Labels,  # [n_batches, n_rows]            int32
        n_centers,  # unused: tile_n must divide n_centers (see the module docstring)
        tm: ConstInt,
        tn: ConstInt,
        tk: ConstInt,
    ):
        row_tile = ct.bid(0)  # which tile of tm points
        batch = ct.bid(1)  # which problem (subspace)

        best_score = ct.full((tm, 1), 3.4e38, ct.float32)
        best_label = ct.zeros((tm, 1), ct.int32)
        num_tiles_k = ct.num_tiles(Points, axis=2, shape=(1, tm, tk))
        num_tiles_n = ct.num_tiles(Centers, axis=1, shape=(1, tn, tk))
        zero_pad = ct.PaddingMode.ZERO

        def reduce_scores(scores, columns):  # the packed argmin, see packed_index_masks
            bits = ct.bitwise_or(ct.bitwise_and(ct.bitcast(scores, ct.int32), clear_mask), columns)
            best = ct.min(ct.bitcast(bits, ct.float32), axis=1, keepdims=True)
            return best, ct.bitwise_and(ct.bitcast(best, ct.int32), index_mask)

        local_indices = ct.arange(tn, dtype=ct.int32)[None, :]
        for n in range(num_tiles_n):
            dot_products = ct.full((tm, tn), 0, dtype=ct.float32)
            for k in range(num_tiles_k):
                points = ct.load(
                    Points,
                    index=(batch, row_tile, k),
                    shape=(1, tm, tk),
                    padding_mode=zero_pad,
                ).reshape((tm, tk))
                centers_T = ct.load(
                    Centers,
                    index=(batch, k, n),
                    shape=(1, tk, tn),
                    padding_mode=zero_pad,
                    order=(0, 2, 1),
                ).reshape((tk, tn))
                dot_products = ct.mma(points.astype(ct.tfloat32), centers_T.astype(ct.tfloat32), dot_products)

            norms = ct.load(
                CenterNorms, index=(batch, n), shape=(1, tn), padding_mode=zero_pad
            ).reshape((tn,))
            score = (0.5 * norms)[None, :] - dot_products


            tile_best, tile_label = reduce_scores(score, local_indices)
            update = tile_best < best_score
            best_score = ct.where(update, tile_best, best_score)
            best_label = ct.where(update, n * tn + tile_label, best_label)

        ct.store(Labels, index=(batch, row_tile), tile=best_label.reshape((1, tm)))

    return predict_batched_kernel


def make_kernel_no_loop_k(tile_m: int, tile_n: int, tile_k: int, occupancy: int | None = None, gpu_code: str = "sm_90"):
    """The same kernel as make_kernel, without the loop over k. It is only correct when pq_len <= tile_k.

    make_kernel takes its number of k tiles from the array at run time, so the compiler has to carry
    the accumulator from one k iteration to the next (copies of the 32 accumulator registers, extra
    matmul code, spills). When one tile covers the whole of pq_len there is a single matmul per tile of
    centers and the accumulator starts from zero. The padding_mode (ZERO) pads the columns after pq_len.
    The caller must make sure that pq_len <= tile_k (the export script checks it with --pq-len): the
    kernel does not check it and silently ignores the columns after tile_k.
    """
    kernel_options = {}
    if occupancy is not None:
        kernel_options["occupancy"] = ct.ByTarget(**{gpu_code: occupancy})
    clear_mask, index_mask = packed_index_masks(tile_n)

    @ct.kernel(**kernel_options)
    def predict_batched_kernel(
        Points,  # [n_batches, n_rows, dim]       float32, dim <= tk
        Centers,  # [n_batches, n_centers, dim]    float32
        CenterNorms,  # [n_batches, n_centers]         float32, squared norms
        Labels,  # [n_batches, n_rows]            int32
        n_centers,  # unused: tile_n must divide n_centers (see the module docstring)
        tm: ConstInt,
        tn: ConstInt,
        tk: ConstInt,
    ):
        row_tile = ct.bid(0)  # which tile of tm points
        batch = ct.bid(1)  # which problem (subspace)

        best_score = ct.full((tm, 1), 3.4e38, ct.float32)
        best_label = ct.zeros((tm, 1), ct.int32)
        num_tiles_n = ct.num_tiles(Centers, axis=1, shape=(1, tn, tk))
        zero_pad = ct.PaddingMode.ZERO

        def reduce_scores(scores, columns):  # the packed argmin, see packed_index_masks
            bits = ct.bitwise_or(ct.bitwise_and(ct.bitcast(scores, ct.int32), clear_mask), columns)
            best = ct.min(ct.bitcast(bits, ct.float32), axis=1, keepdims=True)
            return best, ct.bitwise_and(ct.bitcast(best, ct.int32), index_mask)

        local_indices = ct.arange(tn, dtype=ct.int32)[None, :]
        # no loop over k: one tile of tk columns holds all of pq_len. The points tile does not depend on
        # the tile of centers n, so it is loaded (and rounded to TF32) once per block, outside the loop.
        # The compiler produces the same code with the load inside the loop.
        points = ct.load(
            Points,
            index=(batch, row_tile, 0),
            shape=(1, tm, tk),
            padding_mode=zero_pad,
        ).reshape((tm, tk))
        points_tf32 = points.astype(ct.tfloat32)
        for n in range(num_tiles_n):
            centers_T = ct.load(
                Centers,
                index=(batch, 0, n),
                shape=(1, tk, tn),
                padding_mode=zero_pad,
                order=(0, 2, 1),
            ).reshape((tk, tn))
            dot_products = ct.mma(
                points_tf32,
                centers_T.astype(ct.tfloat32),
                ct.full((tm, tn), 0, dtype=ct.float32),
            )

            norms = ct.load(
                CenterNorms, index=(batch, n), shape=(1, tn), padding_mode=zero_pad
            ).reshape((tn,))
            score = (0.5 * norms)[None, :] - dot_products


            tile_best, tile_label = reduce_scores(score, local_indices)
            update = tile_best < best_score
            best_score = ct.where(update, tile_best, best_score)
            best_label = ct.where(update, n * tn + tile_label, best_label)

        ct.store(Labels, index=(batch, row_tile), tile=best_label.reshape((1, tm)))

    return predict_batched_kernel
