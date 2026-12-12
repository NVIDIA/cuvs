/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>
#include <type_traits>

namespace CUVS_EXPORT cuvs {
namespace neighbors::ivf_flat::detail {

/**
 * IVF nearest-centroid assignment over a regular ivf_flat index (internal).
 *
 * Approximate top-1 assignment of a large batch of vectors to a fixed set of centroids, which are
 * the rows indexed by an `ivf_flat::index` (its source ids are the centroid row numbers, as
 * `ivf_flat::build` over the centroid matrix produces). A batch is assigned by (1) scoring the list
 * centers and taking each vector's `n_probes` best lists, (2) bucketing the (list, vector) pairs by
 * list, (3) scoring each list's centroids against the vectors that probe it, with one fused
 * tensor-core kernel that reads the index's interleaved lists in place (or, where that kernel
 * cannot run, one cuBLAS GEMM per list), and (4) merging each vector's per-list winners. The cost
 * per vector is about (n_lists + n_probes * n_centroids / n_lists) * dim multiply-adds on tensor
 * cores, versus n_centroids * dim for an exhaustive scan.
 *
 * The result is approximate: a vector whose nearest centroid is in a list it does not probe gets
 * the best centroid among the lists it does probe. There is no worst-case bound on how often that
 * happens; it depends on the data, and the index's `n_lists` and `n_probes` trade accuracy for
 * speed. Probing every list (`n_probes >= n_lists`) is exhaustive (in TF32 arithmetic).
 */

/** Which implementation of the per-list step `assign` uses. */
enum class assign_algo {
  /** The fused kernel when it can run (see `assign`), otherwise the GEMM loop. */
  AUTO = 0,
  /** The fused kernel; `assign` throws if it cannot run on this device or input. */
  FUSED = 1,
  /** One dense GEMM per probed list, which synchronizes the stream once. */
  GEMM_LOOP = 2
};

struct assign_params {
  /**
   * Number of lists probed per vector. More probes make the assignment more accurate and slower;
   * the cost of the per-list step grows linearly with it, as does the scratch memory
   * (batch * n_probes entries). Values above the number of non-empty lists are clamped to it, which
   * makes the search exhaustive.
   *
   * 0 selects 16 (or the number of lists, if smaller).
   * The default is a rule of thumb, not a guarantee; tune it against the accuracy you need.
   */
  uint32_t n_probes = 0;
  /**
   * Implementation of the per-list step. Both give the same labels up to TF32 rounding order, so
   * the default needs no tuning; the other values are for testing and for comparing speed.
   */
  assign_algo algo = assign_algo::AUTO;
};

static_assert(std::is_aggregate_v<assign_params>);

/**
 * Assigns each row of `queries` to its (approximately) nearest centroid. The index's metric
 * selects the distance: L2Expanded / L2SqrtExpanded (nearest by L2), CosineExpanded (nearest by
 * angle; vectors need not be normalized) or InnerProduct (largest inner product).
 *
 * @param[in] res raft resources
 * @param[in] params search parameters
 * @param[in] idx ivf_flat index over the centroids, `dim` divisible by 4. It is only read, so it
 * can be shared by concurrent calls, but it must not be changed or destroyed while a call is
 * running. Empty lists are ignored.
 * @param[in] queries [n_queries, dim] row-major, 16-byte aligned
 * @param[out] labels [>= n_queries] centroid row number (the index's source id) of each query
 *
 * The fused kernel is used whenever it can run: compute capability >= 8.0, enough shared memory
 * and PTX support. Otherwise (or with `assign_algo::GEMM_LOOP`) the lists are converted to a
 * row-major TF32 copy on every call and scored with one GEMM per probed list, which synchronizes
 * the stream once to read the list sizes. Both compute the same TF32 scores and give the same
 * labels up to rounding order. The fused kernel steps through `dim` 32 at a time and zero-fills
 * the last step, so a dimension that is not a multiple of 32 wastes some tensor-core work.
 */
void assign(raft::resources const& res,
            const assign_params& params,
            const cuvs::neighbors::ivf_flat::index<float, int64_t>& idx,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_vector_view<uint32_t, int64_t> labels);

/**
 * Top-1 search over a regular ivf_flat index (internal): the same probing and scoring as `assign`,
 * but the winner's source id is returned as it is stored in the index (`int64`) together with its
 * distance, recomputed in fp32 from the row itself. Which row wins is decided by the TF32 scores,
 * so the winner can differ from fp32 search's on near-ties; the distance returned is the winner's
 * exact fp32 distance.
 *
 * The distance follows `ivf_flat::search` for the index's metric: squared L2, L2 (sqrt), the raw
 * inner product, or 1 - cosine.
 *
 * Throws, before any work is queued, if `check_fast_top1` fails.
 *
 * @param[in] queries [n_queries, dim] row-major, 16-byte aligned
 * @param[out] neighbors [>= n_queries] source id of each query's nearest row
 * @param[out] distances [>= n_queries] its distance
 */
void search_top1(raft::resources const& res,
                 const assign_params& params,
                 const cuvs::neighbors::ivf_flat::index<float, int64_t>& idx,
                 raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                 raft::device_vector_view<int64_t, int64_t> neighbors,
                 raft::device_vector_view<float, int64_t> distances);

/**
 * Throws if `search_top1` cannot serve `idx`: an unsupported metric, a dimension not divisible
 * by 4, an empty index, or a device the fused kernel cannot run on (compute capability, shared
 * memory, kernel image).
 */
void check_fast_top1(const cuvs::neighbors::ivf_flat::index<float, int64_t>& idx);

/**
 * Whether the fused kernel can run on the current device for vectors of dimension `dim`: the same
 * check `assign_algo::AUTO` applies before it falls back to the GEMM loop (compute capability,
 * shared memory and a usable sm_80+ kernel image).
 */
bool fused_available(int dim);

}  // namespace neighbors::ivf_flat::detail
}  // namespace CUVS_EXPORT cuvs
