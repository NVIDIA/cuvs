/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/resources.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::neighbors::detail {

template <typename DataT>
inline constexpr bool is_bounded_gemm_cutile_data_v =
  std::is_same_v<DataT, int8_t> || std::is_same_v<DataT, half>;

/** Squared norms and limits: exact integers for int8, FP32 for FP16. */
template <typename DataT>
using bounded_gemm_cutile_distance_t =
  std::conditional_t<std::is_same_v<DataT, int8_t>, int32_t, float>;

/** Bytes of survivor bits written per launch, as in the tiled brute-force search. */
inline constexpr size_t kBoundedGemmCutileMaskBytes = size_t{512} << 20;

/**
 * Return whether the input problem has a compatible cuTile launcher: a build with cuTile, an
 * embedded cubin for the device, 16-byte-aligned matrices whose rows span a multiple of 16 bytes,
 * and, for int8, a dimension whose squared distances fit int32.
 */
template <typename DataT>
  requires is_bounded_gemm_cutile_data_v<DataT>
bool is_bounded_gemm_tile_available(const DataT* dataset, const DataT* queries, int64_t dim);

/**
 * Fused GEMM + threshold with cuTile: find every (query, dataset row) pair whose squared L2
 * distance `query_norms[q] + dataset_norms[x] - 2 <q, x>` is at most `limits[q]`.
 *
 * int8 distances are exact. FP16 distances are computed in FP32 with a rounding error that grows
 * with the two squared norms, so a pair whose distance is within that error of its limit may fall
 * on either side; pad the limits to keep such pairs.
 *
 * @param[in] handle raft resources
 * @param[in] dataset row-major dataset [n_rows, dim]
 * @param[in] dataset_norms squared norms of the dataset rows [n_rows]
 * @param[in] n_rows number of dataset rows
 * @param[in] queries row-major queries [n_queries, dim]
 * @param[in] query_norms squared norms of the queries [n_queries]
 * @param[in] limits largest squared distance kept for each query [n_queries]
 * @param[in] n_queries number of queries
 * @param[in] dim dimension of the dataset and queries
 * @param[in] max_mask_bytes bytes of survivor bits written per launch; a launch covers at least
 *                           one tile of queries by one tile of dataset rows, whatever this is
 * @param[in] max_pairs most pairs to return; when more are found, none are returned
 * @param[out] n_found number of pairs found, when not null
 * @return each pair as `query * n_rows + dataset row`, ordered by query and then by dataset row
 *         within a launch
 */
template <typename DataT>
  requires is_bounded_gemm_cutile_data_v<DataT>
rmm::device_uvector<int64_t> launch_bounded_gemm_tile(
  raft::resources const& handle,
  const DataT* dataset,
  const bounded_gemm_cutile_distance_t<DataT>* dataset_norms,
  int64_t n_rows,
  const DataT* queries,
  const bounded_gemm_cutile_distance_t<DataT>* query_norms,
  const bounded_gemm_cutile_distance_t<DataT>* limits,
  int64_t n_queries,
  int64_t dim,
  size_t max_mask_bytes = kBoundedGemmCutileMaskBytes,
  int64_t max_pairs     = std::numeric_limits<int64_t>::max(),
  int64_t* n_found      = nullptr);

/**
 * As launch_bounded_gemm_tile, into buffers the caller owns and without waiting for the GPU: every
 * pair found is appended as `out_queries[slot]`, `out_rows[slot]` from slot `*count` on, ordered by
 * query and then by dataset row within a launch, and `*count` is raised by the number found. Slots
 * at or past `capacity` are not written, so `*count` can end above `capacity`.
 *
 * @param[in] handle raft resources
 * @param[in] dataset row-major dataset [n_rows, dim]
 * @param[in] dataset_norms squared norms of the dataset rows [n_rows]
 * @param[in] n_rows number of dataset rows
 * @param[in] queries row-major queries [n_queries, dim]
 * @param[in] query_norms squared norms of the queries [n_queries]
 * @param[in] limits largest squared distance kept for each query [n_queries]
 * @param[in] n_queries number of queries
 * @param[in] dim dimension of the dataset and queries
 * @param[out] out_queries query of each pair [capacity]
 * @param[out] out_rows dataset row of each pair [capacity]
 * @param[in] capacity number of pairs the buffers hold
 * @param[inout] count device pointer to the number of pairs in the buffers
 * @param[in] max_mask_bytes bytes of survivor bits written per launch; a launch covers at least
 *                           one tile of queries by one tile of dataset rows, whatever this is
 */
template <typename DataT>
  requires is_bounded_gemm_cutile_data_v<DataT>
void append_bounded_gemm_tile(raft::resources const& handle,
                              const DataT* dataset,
                              const bounded_gemm_cutile_distance_t<DataT>* dataset_norms,
                              int64_t n_rows,
                              const DataT* queries,
                              const bounded_gemm_cutile_distance_t<DataT>* query_norms,
                              const bounded_gemm_cutile_distance_t<DataT>* limits,
                              int64_t n_queries,
                              int64_t dim,
                              int64_t* out_queries,
                              int64_t* out_rows,
                              int64_t capacity,
                              int64_t* count,
                              size_t max_mask_bytes = kBoundedGemmCutileMaskBytes);

}  // namespace cuvs::neighbors::detail
