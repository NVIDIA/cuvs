"""Batched cuTile fused GEMM + 1-NN. For every problem b: the nearest center of every point.

A copy of the library's fused_1nn_kernel.py (src/distance/detail/fused_distance_nn/cutile) with a
subspace axis on every tensor, L2 only, and labels only (no distances, no points' norms).
"""

import cuda.tile as ct

ConstInt = ct.Constant[int]


def make_kernel(tile_m: int, tile_n: int, tile_k: int, occupancy: int | None = None, gpu_code: str = "sm_90"):
    # occupancy: a hint for how many blocks should fit on one SM at the same time (None = no hint).
    kernel_options = {}
    if occupancy is not None:
        kernel_options["occupancy"] = ct.ByTarget(**{gpu_code: occupancy})

    @ct.kernel(**kernel_options)
    def predict_batched_kernel(
        Points,  # [n_batches, n_rows, dim]       float32
        Centers,  # [n_batches, n_centers, dim]    float32
        CenterNorms,  # [n_batches, n_centers]         float32, squared norms
        Labels,  # [n_batches, n_rows]            int32
        n_centers,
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

        def reduce_scores(scores, indices):  # as in the library kernel
            def red_op(a_score, a_idx, b_score, b_idx):
                cond = (a_score < b_score) | ((a_score == b_score) & (a_idx < b_idx))
                return ct.where(cond, a_score, b_score), ct.where(cond, a_idx, b_idx)

            return ct.reduce((scores, indices), 1, red_op, (3.4e38, -1), keepdims=True)

        local_indices = ct.arange(tn, dtype=ct.int16)[None, :]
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

            if n == num_tiles_n - 1:  # the last tile of centers may be partial
                col = ct.arange(tn, dtype=ct.int16)
                score = ct.where((n * tn + col)[None, :] < n_centers, score, 3.4e38)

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

    @ct.kernel(**kernel_options)
    def predict_batched_kernel(
        Points,  # [n_batches, n_rows, dim]       float32, dim <= tk
        Centers,  # [n_batches, n_centers, dim]    float32
        CenterNorms,  # [n_batches, n_centers]         float32, squared norms
        Labels,  # [n_batches, n_rows]            int32
        n_centers,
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

        def reduce_scores(scores, indices):  # as in the library kernel
            def red_op(a_score, a_idx, b_score, b_idx):
                cond = (a_score < b_score) | ((a_score == b_score) & (a_idx < b_idx))
                return ct.where(cond, a_score, b_score), ct.where(cond, a_idx, b_idx)

            return ct.reduce((scores, indices), 1, red_op, (3.4e38, -1), keepdims=True)

        local_indices = ct.arange(tn, dtype=ct.int16)[None, :]
        for n in range(num_tiles_n):
            # no loop over k: one tile of tk columns holds all of pq_len
            points = ct.load(
                Points,
                index=(batch, row_tile, 0),
                shape=(1, tm, tk),
                padding_mode=zero_pad,
            ).reshape((tm, tk))
            centers_T = ct.load(
                Centers,
                index=(batch, 0, n),
                shape=(1, tk, tn),
                padding_mode=zero_pad,
                order=(0, 2, 1),
            ).reshape((tk, tn))
            dot_products = ct.mma(
                points.astype(ct.tfloat32),
                centers_T.astype(ct.tfloat32),
                ct.full((tm, tn), 0, dtype=ct.float32),
            )

            norms = ct.load(
                CenterNorms, index=(batch, n), shape=(1, tn), padding_mode=zero_pad
            ).reshape((tn,))
            score = (0.5 * norms)[None, :] - dot_products

            if n == num_tiles_n - 1:  # the last tile of centers may be partial
                col = ct.arange(tn, dtype=ct.int16)
                score = ct.where((n * tn + col)[None, :] < n_centers, score, 3.4e38)

            tile_best, tile_label = reduce_scores(score, local_indices)
            update = tile_best < best_score
            best_score = ct.where(update, tile_best, best_score)
            best_label = ct.where(update, n * tn + tile_label, best_label)

        ct.store(Labels, index=(batch, row_tile), tile=best_label.reshape((1, tm)))

    return predict_batched_kernel
