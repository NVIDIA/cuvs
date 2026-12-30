/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/knn_merge_parts.hpp>
#include <cuvs/selection/select_k.hpp>

#include "./brute_force_fused_l2.cuh"
#include "./brute_force_kernels.hpp"
#include "./brute_force_sparse_select_k.cuh"
#include "./faiss_distance_utils.h"
#include "./haversine_distance.cuh"

#include "../../core/detail/shared_primitives.hpp"
#include <cusparse_v2.h>
#include <raft/core/bitmap.hpp>
#include <raft/core/bitset.hpp>
#include <raft/core/copy.hpp>
#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/core/resource/cusparse_handle.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/detail/cublas_wrappers.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <cuda_fp16.h>
#include <rmm/cuda_device.hpp>
#include <rmm/device_uvector.hpp>

#ifdef __CUDACC__
#include "../../distance/detail/distance_ops/l2_exp.cuh"
#include "./knn_utils.cuh"
#include <cuda/iterator>
#include <raft/core/bitmap.cuh>
#include <raft/core/copy.cuh>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/transpose.cuh>
#include <raft/matrix/gather.cuh>
#include <raft/matrix/init.cuh>
#include <raft/sparse/convert/coo.cuh>
#include <raft/sparse/convert/csr.cuh>
#include <raft/sparse/linalg/masked_matmul.cuh>
#include <raft/util/cuda_utils.cuh>
#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <optional>
#include <set>
#include <variant>

namespace cuvs::neighbors::detail {

template <typename T>
inline void bf_masked_matmul_host(
  raft::resources const& res,
  raft::device_matrix_view<const T, int64_t, raft::row_major> queries,
  raft::device_matrix_view<const T, int64_t, raft::row_major> dataset,
  const uint32_t* mask_bits,
  bool is_bitmap,
  raft::device_csr_matrix_view<float, int64_t, int64_t, int64_t> csr)
{
  if constexpr (std::is_same_v<T, float>) {
    bf_masked_matmul_f32(res, queries, dataset, mask_bits, is_bitmap, csr);
  } else {
    bf_masked_matmul_f16(res, queries, dataset, mask_bits, is_bitmap, csr);
  }
}

template <typename T>
inline void bf_transpose(raft::resources const& handle,
                         const T* in,
                         T* out,
                         int64_t n_rows,
                         int64_t n_cols,
                         cudaStream_t stream)
{
  if (raft::resource::get_dry_run_flag(handle) || n_rows == 0 || n_cols == 0) { return; }
  if constexpr (std::is_same_v<T, half>) {
    RAFT_CUDA_TRY(bf_transpose_half(handle, in, out, n_rows, n_cols, stream));
  } else if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
    const int out_n_rows    = static_cast<int>(n_cols);
    const int out_n_cols    = static_cast<int>(n_rows);
    cublasHandle_t cublas_h = raft::resource::get_cublas_handle(handle);
    RAFT_CUBLAS_TRY(cublasSetStream(cublas_h, stream));
    const T alpha = T{1};
    const T beta  = T{0};
    RAFT_CUBLAS_TRY(raft::linalg::detail::cublasgeam(cublas_h,
                                                     CUBLAS_OP_T,
                                                     CUBLAS_OP_N,
                                                     out_n_rows,
                                                     out_n_cols,
                                                     &alpha,
                                                     in,
                                                     static_cast<int>(n_rows),
                                                     &beta,
                                                     out,
                                                     out_n_rows,
                                                     out,
                                                     out_n_rows,
                                                     stream));
  } else {
#ifdef __CUDACC__
    raft::linalg::transpose(
      handle, const_cast<T*>(in), out, static_cast<int>(n_rows), static_cast<int>(n_cols), stream);
#else
    RAFT_FAIL("bf_transpose unsupported type in host C++");
#endif
  }
}

/**
 * Calculates brute force knn, using a fixed memory budget
 * by tiling over both the rows and columns of pairwise_distances
 */
template <typename ElementType      = float,
          typename IndexType        = int64_t,
          typename DistanceT        = float,
          typename DistanceEpilogue = raft::identity_op>
void tiled_brute_force_knn(const raft::resources& handle,
                           const ElementType* search,  // size (m ,d)
                           const ElementType* index,   // size (n ,d)
                           size_t m,
                           size_t n,
                           size_t d,
                           size_t k,
                           DistanceT* distances,  // size (m, k)
                           IndexType* indices,    // size (m, k)
                           cuvs::distance::DistanceType metric,
                           DistanceT metric_arg                      = 2.0,
                           size_t max_row_tile_size                  = 0,
                           size_t max_col_tile_size                  = 0,
                           const DistanceT* precomputed_index_norms  = nullptr,
                           const DistanceT* precomputed_search_norms = nullptr,
                           const uint32_t* filter_bits               = nullptr,
                           DistanceEpilogue distance_epilogue        = raft::identity_op(),
                           cuvs::neighbors::filtering::FilterType filter_type =
                             cuvs::neighbors::filtering::FilterType::Bitmap)
{
  // Figure out the number of rows/cols to tile for
  size_t tile_rows = 0;
  size_t tile_cols = 0;
  auto stream      = raft::resource::get_cuda_stream(handle);

  // Grow the row tiles past the default only for metrics computed with a GEMM. The other metrics
  // use the pairwise distance kernel, whose int offsets overflow on very large tiles.
  bool grow_tile_rows = metric == cuvs::distance::DistanceType::L2Expanded ||
                        metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                        metric == cuvs::distance::DistanceType::InnerProduct ||
                        metric == cuvs::distance::DistanceType::CosineExpanded;

  // select_k keeps k distances and indices per query row in its workspace
  cuvs::neighbors::detail::faiss_select::chooseTileSize(
    m, std::max(n, k), d, sizeof(DistanceT), grow_tile_rows, tile_rows, tile_cols);

  // Round grown row tiles down so each tile's query pointer stays 256-byte aligned.
  if (tile_rows < m) {
    size_t row_alignment = 256 / std::gcd<size_t>(256, d * sizeof(ElementType));
    tile_rows            = tile_rows / row_alignment * row_alignment;
  }

  // for unittesting, its convenient to be able to put a max size on the tiles
  // so we can test the tiling logic without having to use huge inputs.
  if (max_row_tile_size && (tile_rows > max_row_tile_size)) { tile_rows = max_row_tile_size; }
  if (max_col_tile_size && (tile_cols > max_col_tile_size)) { tile_cols = max_col_tile_size; }

  // tile_cols must be at least k items
  tile_cols = std::max(tile_cols, k);

  // Expanded L2 ranks a query's rows by |x|^2 - 2 q.x, which one GEMM writes with the index norms
  // added in its epilogue (raft::linalg::gemm's bias), so no pass over the tile turns dot products
  // into distances. |q|^2 is added after the selection, to the k kept per row.
  constexpr bool l2_scores_supported =
    std::is_same_v<DistanceT, float> &&
    (std::is_same_v<ElementType, float> || std::is_same_v<ElementType, half>) &&
    std::is_same_v<DistanceEpilogue, raft::identity_op>;
  bool const l2_scored =
    l2_scores_supported && (metric == cuvs::distance::DistanceType::L2Expanded ||
                            metric == cuvs::distance::DistanceType::L2SqrtExpanded);
  // cuBLASLt's fast kernels need the tile's rows and the bias (the norms at norms + j) 16-byte
  // aligned, so column tiles span multiples of 4 index rows.
  if (l2_scored && tile_cols < n) { tile_cols = std::max(tile_cols - tile_cols % 4, k); }

  // stores pairwise distances for the current tile
  rmm::device_uvector<DistanceT> temp_distances(tile_rows * tile_cols, stream);

  // calculate norms for L2 expanded distances - this lets us avoid calculating
  // norms repeatedly per-tile, and just do once for the entire input
  auto pairwise_metric = metric;
  rmm::device_uvector<DistanceT> search_norms(0, stream);
  rmm::device_uvector<DistanceT> index_norms(0, stream);
  if (metric == cuvs::distance::DistanceType::L2Expanded ||
      metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
      metric == cuvs::distance::DistanceType::CosineExpanded) {
    if (!precomputed_search_norms) { search_norms.resize(m, stream); }
    if (!precomputed_index_norms) { index_norms.resize(n, stream); }
    // cosine needs the l2norm, where as l2 distances needs the squared norm
    const bool take_sqrt = (metric == cuvs::distance::DistanceType::CosineExpanded);
    auto compute_norms   = [&](const ElementType* ptr, DistanceT* out, IndexType rows) {
      if constexpr (cuvs::core::detail::is_precompiled_row_l2_norm_v<ElementType, DistanceT>) {
        cuvs::core::detail::row_l2_norm(
          handle, ptr, out, static_cast<int64_t>(rows), static_cast<int64_t>(d), take_sqrt);
      } else {
#ifdef __CUDACC__
        if (take_sqrt) {
          raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
            handle,
            raft::make_device_matrix_view<const ElementType, IndexType, raft::row_major>(
              ptr, rows, d),
            raft::make_device_vector_view<DistanceT, IndexType>(out, rows),
            raft::sqrt_op{});
        } else {
          raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
            handle,
            raft::make_device_matrix_view<const ElementType, IndexType, raft::row_major>(
              ptr, rows, d),
            raft::make_device_vector_view<DistanceT, IndexType>(out, rows));
        }
#else
        RAFT_FAIL("row_l2_norm fallback requires CUDA compilation");
#endif
      }
    };
    if (!precomputed_search_norms) { compute_norms(search, search_norms.data(), m); }
    if (!precomputed_index_norms) { compute_norms(index, index_norms.data(), n); }
    pairwise_metric = cuvs::distance::DistanceType::InnerProduct;
  }
  // Precomputed norms that aren't 16-byte aligned, such as a slice of a larger vector, would make
  // every tile's bias misaligned, so they are copied to an aligned buffer once per search.
  if (l2_scored && precomputed_index_norms != nullptr &&
      reinterpret_cast<uintptr_t>(precomputed_index_norms) % 16 != 0) {
    index_norms.resize(n, stream);
    raft::copy(index_norms.data(), precomputed_index_norms, n, stream);
    precomputed_index_norms = index_norms.data();
  }

  // if we're tiling over columns, we need additional buffers for temporary output
  // distances/indices
  size_t num_col_tiles = raft::div_rounding_up_safe(n, tile_cols);
  size_t temp_out_cols = k * num_col_tiles;

  // the final column tile could have less than 'k' items in it
  // in which case the number of columns here is too high in the temp output.
  // adjust if necessary
  auto last_col_tile_size = n % tile_cols;
  if (last_col_tile_size && (last_col_tile_size < k)) { temp_out_cols -= k - last_col_tile_size; }

  // Only used when the index is split into column tiles, to merge each tile's top-k.
  size_t temp_out_size = tile_cols != n ? tile_rows * temp_out_cols : 0;
  rmm::device_uvector<DistanceT> temp_out_distances(temp_out_size, stream);
  rmm::device_uvector<IndexType> temp_out_indices(temp_out_size, stream);

  bool select_min = cuvs::distance::is_min_close(metric);

  for (size_t i = 0; i < m; i += tile_rows) {
    size_t current_query_size = std::min(tile_rows, m - i);

    for (size_t j = 0; j < n; j += tile_cols) {
      size_t current_centroid_size = std::min(tile_cols, n - j);
      size_t current_k             = std::min(current_centroid_size, k);

      if constexpr (l2_scores_supported) {
        if (l2_scored) {
          // The row-major [queries x index rows] tile is search * index^T, and the bias adds one
          // norm per index row (per column of the tile).
          auto col_norms  = precomputed_index_norms ? precomputed_index_norms : index_norms.data();
          DistanceT alpha = -2;
          DistanceT beta  = 0;
          raft::linalg::gemm(
            handle,
            raft::make_device_matrix_view<const ElementType, int64_t, raft::row_major>(
              search + i * d, current_query_size, d),
            raft::make_device_matrix_view<const ElementType, int64_t, raft::col_major>(
              index + j * d, d, current_centroid_size),
            raft::make_device_matrix_view<DistanceT, int64_t, raft::row_major>(
              temp_distances.data(), current_query_size, current_centroid_size),
            std::make_optional(raft::make_host_scalar_view(&alpha)),
            std::make_optional(raft::make_host_scalar_view(&beta)),
            std::make_optional(raft::make_device_vector_view<const DistanceT, int64_t>(
              col_norms + j, current_centroid_size)));
        }
      }
      if (!l2_scored) {
        // calculate the top-k elements for the current tile, by calculating the
        // full pairwise distance for the tile - and then selecting the top-k from that
        cuvs::distance::pairwise_distance(
          handle,
          raft::make_device_matrix_view<const ElementType, int64_t>(
            search + i * d, current_query_size, d),
          raft::make_device_matrix_view<const ElementType, int64_t>(
            index + j * d, current_centroid_size, d),
          raft::make_device_matrix_view<DistanceT, int64_t>(
            temp_distances.data(), current_query_size, current_centroid_size),
          pairwise_metric,
          metric_arg);
      }

      constexpr bool use_precompiled_epilogue = std::is_same_v<DistanceT, float> &&
                                                std::is_same_v<IndexType, int64_t> &&
                                                std::is_same_v<DistanceEpilogue, raft::identity_op>;

      if (!l2_scored && (metric == cuvs::distance::DistanceType::L2Expanded ||
                         metric == cuvs::distance::DistanceType::L2SqrtExpanded)) {
        auto row_norms = precomputed_search_norms ? precomputed_search_norms : search_norms.data();
        auto col_norms = precomputed_index_norms ? precomputed_index_norms : index_norms.data();
        auto dist      = temp_distances.data();
        bool sqrt      = metric == cuvs::distance::DistanceType::L2SqrtExpanded;

        if constexpr (use_precompiled_epilogue) {
          RAFT_CUDA_TRY(bf_l2_exp_tile_epilogue(dist,
                                                row_norms,
                                                col_norms,
                                                static_cast<int64_t>(i),
                                                static_cast<int64_t>(j),
                                                static_cast<int64_t>(current_query_size),
                                                static_cast<int64_t>(current_centroid_size),
                                                sqrt,
                                                stream.get()));
        } else {
#ifdef __CUDACC__
          raft::linalg::map_offset(
            handle,
            raft::make_device_vector_view(dist, current_query_size * current_centroid_size),
            [=] __device__(IndexType idx) {
              IndexType row = i + (idx / current_centroid_size);
              IndexType col = j + (idx % current_centroid_size);

              cuvs::distance::detail::ops::l2_exp_cutlass_op<DistanceT, DistanceT> l2_op(sqrt);
              auto val = l2_op(row_norms[row], col_norms[col], dist[idx]);
              return distance_epilogue(val, row, col);
            });
#else
          RAFT_FAIL("Custom distance epilogue requires CUDA compilation");
#endif
        }
      } else if (metric == cuvs::distance::DistanceType::CosineExpanded) {
        auto row_norms = precomputed_search_norms ? precomputed_search_norms : search_norms.data();
        auto col_norms = precomputed_index_norms ? precomputed_index_norms : index_norms.data();
        auto dist      = temp_distances.data();

        if constexpr (use_precompiled_epilogue) {
          RAFT_CUDA_TRY(bf_cosine_tile_epilogue(dist,
                                                row_norms,
                                                col_norms,
                                                static_cast<int64_t>(i),
                                                static_cast<int64_t>(j),
                                                static_cast<int64_t>(current_query_size),
                                                static_cast<int64_t>(current_centroid_size),
                                                stream.get()));
        } else {
#ifdef __CUDACC__
          raft::linalg::map_offset(
            handle,
            raft::make_device_vector_view(dist, current_query_size * current_centroid_size),
            [=] __device__(IndexType idx) {
              IndexType row = i + (idx / current_centroid_size);
              IndexType col = j + (idx % current_centroid_size);
              auto val = DistanceT(1.0) - dist[idx] / DistanceT(row_norms[row] * col_norms[col]);
              return distance_epilogue(val, row, col);
            });
#else
          RAFT_FAIL("Custom distance epilogue requires CUDA compilation");
#endif
        }
      } else {
        // if we're not l2 distance, and we have a distance epilogue - run it now
        if constexpr (!std::is_same_v<DistanceEpilogue, raft::identity_op>) {
#ifdef __CUDACC__
          auto distances_ptr = temp_distances.data();
          raft::linalg::map_offset(
            handle,
            raft::make_device_vector_view(temp_distances.data(),
                                          current_query_size * current_centroid_size),
            [=] __device__(size_t idx) {
              IndexType row = i + (idx / current_centroid_size);
              IndexType col = j + (idx % current_centroid_size);
              return distance_epilogue(distances_ptr[idx], row, col);
            });
#else
          RAFT_FAIL("Custom distance epilogue requires CUDA compilation");
#endif
        }
      }

      DistanceT masked_distance = select_min ? std::numeric_limits<DistanceT>::infinity()
                                             : std::numeric_limits<DistanceT>::lowest();

      if (filter_bits != nullptr) {
        size_t n_cols = filter_type == cuvs::neighbors::filtering::FilterType::Bitmap ? n : 0;
        if constexpr (std::is_same_v<DistanceT, float> && std::is_same_v<IndexType, int64_t>) {
          RAFT_CUDA_TRY(bf_apply_filter_mask(temp_distances.data(),
                                             filter_bits,
                                             static_cast<int64_t>(i),
                                             static_cast<int64_t>(j),
                                             static_cast<int64_t>(current_query_size),
                                             static_cast<int64_t>(current_centroid_size),
                                             static_cast<int64_t>(n_cols),
                                             masked_distance,
                                             stream.get()));
        } else {
#ifdef __CUDACC__
          auto distances_ptr = temp_distances.data();
          auto count         = cuda::make_counting_iterator<IndexType>(0);
          thrust::for_each(raft::resource::get_thrust_policy(handle),
                           count,
                           count + current_query_size * current_centroid_size,
                           [=] __device__(IndexType idx) {
                             IndexType row      = i + (idx / current_centroid_size);
                             IndexType col      = j + (idx % current_centroid_size);
                             IndexType g_idx    = row * n_cols + col;
                             IndexType item_idx = (g_idx) >> 5;
                             uint32_t bit_idx   = (g_idx) & 31;
                             uint32_t filter    = filter_bits[item_idx];
                             if ((filter & (uint32_t(1) << bit_idx)) == 0) {
                               distances_ptr[idx] = masked_distance;
                             }
                           });
#else
          RAFT_FAIL("Filter mask fallback requires CUDA compilation");
#endif
        }
      }

      std::optional<raft::device_matrix_view<const IndexType, int64_t, raft::row_major>>
        null_optional = std::nullopt;
      cuvs::selection::select_k(
        handle,
        raft::make_device_matrix_view<const DistanceT, int64_t, raft::row_major>(
          temp_distances.data(), current_query_size, current_centroid_size),
        null_optional,
        raft::make_device_matrix_view<DistanceT, int64_t, raft::row_major>(
          distances + i * k, current_query_size, current_k),
        raft::make_device_matrix_view<IndexType, int64_t, raft::row_major>(
          indices + i * k, current_query_size, current_k),
        select_min,
        true);

      if constexpr (l2_scores_supported) {
        if (l2_scored && current_k > 0) {
          // |q|^2 + (|x|^2 - 2 q.x) for the k kept per row, clamped and rooted as
          // l2_exp_cutlass_op.
          auto row_norms =
            precomputed_search_norms ? precomputed_search_norms : search_norms.data();
          auto kept = distances + i * k;
          bool sqrt = metric == cuvs::distance::DistanceType::L2SqrtExpanded;
          RAFT_CUDA_TRY(bf_l2_scored_finalize(kept,
                                              row_norms,
                                              static_cast<int64_t>(i),
                                              static_cast<int64_t>(current_query_size),
                                              static_cast<int64_t>(current_k),
                                              sqrt,
                                              stream.get()));
        }
      }

      // if we're tiling over columns, we need to do a couple things to fix up
      // the output of select_k
      // 1. The column id's in the output are relative to the tile, so we need
      // to adjust the column ids by adding the column the tile starts at (j)
      // 2. select_k writes out output in a row-major format, which means we
      // can't just concat the output of all the tiles and do a select_k on the
      // concatenation.
      // Fix both of these problems in a single pass here
      if (tile_cols != n) {
        if constexpr (std::is_same_v<DistanceT, float> && std::is_same_v<IndexType, int64_t>) {
          RAFT_CUDA_TRY(bf_scatter_tile_topk(distances + i * k,
                                             indices + i * k,
                                             temp_out_distances.data(),
                                             temp_out_indices.data(),
                                             static_cast<int64_t>(current_query_size),
                                             static_cast<int64_t>(current_k),
                                             static_cast<int64_t>(temp_out_cols),
                                             static_cast<int64_t>(j * k / tile_cols),
                                             static_cast<int64_t>(j),
                                             stream.get()));
        } else {
#ifdef __CUDACC__
          const DistanceT* in_distances = distances + i * k;
          const IndexType* in_indices   = indices + i * k;
          DistanceT* out_distances      = temp_out_distances.data();
          IndexType* out_indices        = temp_out_indices.data();

          auto count = cuda::make_counting_iterator<IndexType>(0);
          thrust::for_each(raft::resource::get_thrust_policy(handle),
                           count,
                           count + current_query_size * current_k,
                           [=] __device__(IndexType i) {
                             IndexType row = i / current_k, col = i % current_k;
                             IndexType out_index = row * temp_out_cols + j * k / tile_cols + col;

                             out_distances[out_index] = in_distances[i];
                             out_indices[out_index]   = in_indices[i] + j;
                           });
#else
          RAFT_FAIL("Tile scatter fallback requires CUDA compilation");
#endif
        }
      }
    }

    if (n < k) {
      // if we have less than k items in the index, the single column tile already holds all n
      // neighbors in sorted order. Copy them to the front of each k-wide output row and fill out
      // the rest to indicate that we are missing items
      const DistanceT* in_distances = temp_out_distances.data();
      const IndexType* in_indices   = temp_out_indices.data();
      DistanceT missing_distance    = select_min ? std::numeric_limits<DistanceT>::max()
                                                 : std::numeric_limits<DistanceT>::lowest();

      if constexpr (std::is_same_v<DistanceT, float> && std::is_same_v<IndexType, int64_t>) {
        RAFT_CUDA_TRY(bf_fill_missing_neighbors(in_distances,
                                                in_indices,
                                                distances + i * k,
                                                indices + i * k,
                                                static_cast<int64_t>(current_query_size),
                                                static_cast<int64_t>(n),
                                                static_cast<int64_t>(k),
                                                missing_distance,
                                                stream.get()));
      } else {
#ifdef __CUDACC__
        raft::linalg::map_offset(
          handle,
          raft::make_device_vector_view(distances + i * k, current_query_size * k),
          [=] __device__(size_t idx) {
            size_t row = idx / k, col = idx % k;
            return col < n ? in_distances[row * n + col] : missing_distance;
          });
        raft::linalg::map_offset(
          handle,
          raft::make_device_vector_view(indices + i * k, current_query_size * k),
          [=] __device__(size_t idx) {
            size_t row = idx / k, col = idx % k;
            return col < n ? in_indices[row * n + col] : static_cast<IndexType>(-1);
          });
#else
        RAFT_FAIL("Missing neighbor fill fallback requires CUDA compilation");
#endif
      }
    } else if (tile_cols != n) {
      // select the actual top-k items here from the temporary output
      cuvs::selection::select_k(
        handle,
        raft::make_device_matrix_view<const DistanceT, int64_t, raft::row_major>(
          temp_out_distances.data(), current_query_size, temp_out_cols),
        raft::make_device_matrix_view<const IndexType, int64_t, raft::row_major>(
          temp_out_indices.data(), current_query_size, temp_out_cols),
        raft::make_device_matrix_view<DistanceT, int64_t, raft::row_major>(
          distances + i * k, current_query_size, k),
        raft::make_device_matrix_view<IndexType, int64_t, raft::row_major>(
          indices + i * k, current_query_size, k),
        select_min,
        true);
    }
  }
}

/**
 * Search the kNN for the k-nearest neighbors of a set of query vectors
 * @param[in] input vector of device device memory array pointers to search
 * @param[in] sizes vector of memory sizes for each device array pointer in input
 * @param[in] D number of cols in input and search_items
 * @param[in] search_items set of vectors to query for neighbors
 * @param[in] n        number of items in search_items
 * @param[out] res_I    pointer to device memory for returning k nearest indices
 * @param[out] res_D    pointer to device memory for returning k nearest distances
 * @param[in] k        number of neighbors to query
 * @param[in] userStream the main cuda stream to use
 * @param[in] internalStreams optional when n_params > 0, the index partitions can be
 *        queried in parallel using these streams. Note that n_int_streams also
 *        has to be > 0 for these to be used and their cardinality does not need
 *        to correspond to n_parts.
 * @param[in] n_int_streams size of internalStreams. When this is <= 0, only the
 *        user stream will be used.
 * @param[in] rowMajorIndex are the index arrays in row-major layout?
 * @param[in] rowMajorQuery are the query array in row-major layout?
 * @param[in] translations translation ids for indices when index rows represent
 *        non-contiguous partitions
 * @param[in] metric corresponds to the cuvs::distance::DistanceType enum (default is L2Expanded)
 * @param[in] metricArg metric argument to use. Corresponds to the p arg for lp norm
 */
template <typename IntType  = int,
          typename IdxType  = std::int64_t,
          typename value_t  = float,
          typename DistType = float>
void brute_force_knn_impl(
  raft::resources const& handle,
  std::vector<value_t*>& input,
  std::vector<IntType>& sizes,
  IntType D,
  value_t* search_items,
  IntType n,
  IdxType* res_I,
  DistType* res_D,
  IntType k,
  bool rowMajorIndex                  = true,
  bool rowMajorQuery                  = true,
  std::vector<IdxType>* translations  = nullptr,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded,
  DistType metricArg                  = 0,
  std::vector<DistType*>* input_norms = nullptr,
  const DistType* search_norms        = nullptr)
{
  auto userStream = raft::resource::get_cuda_stream(handle);

  ASSERT(input.size() == sizes.size(), "input and sizes vectors should be the same size");

  std::vector<IdxType> id_ranges;
  if (translations != nullptr) {
    // use the given translations
    id_ranges.insert(id_ranges.end(), translations->begin(), translations->end());
  } else if (input.size() > 1) {
    // If we don't have explicit translations
    // for offsets of the indices, build them
    // from the local partitions
    IdxType total_n = 0;
    for (size_t i = 0; i < input.size(); i++) {
      id_ranges.push_back(total_n);
      total_n += sizes[i];
    }
  }

  rmm::device_uvector<IdxType> trans(0, userStream);
  if (id_ranges.size() > 0) {
    trans.resize(id_ranges.size(), userStream);
    raft::copy(handle,
               raft::make_device_vector_view(trans.data(), id_ranges.size()),
               raft::make_host_vector_view(id_ranges.data(), id_ranges.size()));
  }

  rmm::device_uvector<DistType> all_D(0, userStream);
  rmm::device_uvector<IdxType> all_I(0, userStream);

  DistType* out_D = res_D;
  IdxType* out_I  = res_I;

  if (input.size() > 1) {
    all_D.resize(input.size() * k * n, userStream);
    all_I.resize(input.size() * k * n, userStream);

    out_D = all_D.data();
    out_I = all_I.data();
  }

  // currently we don't support col_major inside tiled_brute_force_knn, because
  // of limitations of the pairwise_distance API:
  // 1) paiwise_distance takes a single 'isRowMajor' parameter - and we have
  // multiple options here (like rowMajorQuery/rowMajorIndex)
  // 2) because of tiling, we need to be able to set a custom stride in the PW
  // api, which isn't supported
  // Instead, transpose the input matrices if they are passed as col-major.
  auto search = search_items;
  rmm::device_uvector<value_t> search_row_major(0, userStream);
  if (!rowMajorQuery) {
    search_row_major.resize(n * D, userStream);
    bf_transpose(handle, search, search_row_major.data(), n, D, userStream.get());
    search = search_row_major.data();
  }

  // transpose into a temporary buffer if necessary
  rmm::device_uvector<value_t> index_row_major(0, userStream);
  if (!rowMajorIndex) {
    size_t total_size = 0;
    for (auto size : sizes) {
      total_size += size;
    }
    index_row_major.resize(total_size * D, userStream);
  }

  // Make other streams from pool wait on main stream
  raft::resource::wait_stream_pool_on_stream(handle);

  size_t total_rows_processed = 0;
  for (size_t i = 0; i < input.size(); i++) {
    DistType* out_d_ptr = out_D + (i * k * n);
    IdxType* out_i_ptr  = out_I + (i * k * n);

    auto stream = raft::resource::get_next_usable_stream(handle, i);

    // fusedL2Knn has no tensor-core path, so half expanded L2 is faster through the tiled GEMM
    // below.
    if (k <= 64 && rowMajorQuery == rowMajorIndex && rowMajorQuery == true &&
        (metric == cuvs::distance::DistanceType::L2Unexpanded ||
         metric == cuvs::distance::DistanceType::L2SqrtUnexpanded ||
         (!std::is_same_v<value_t, half> &&
          (metric == cuvs::distance::DistanceType::L2Expanded ||
           metric == cuvs::distance::DistanceType::L2SqrtExpanded)))) {
      if constexpr ((std::is_same_v<value_t, float> || std::is_same_v<value_t, half>) &&
                    std::is_same_v<IdxType, int64_t> && std::is_same_v<DistType, float>) {
        launch_fused_l2_knn(D,
                            out_i_ptr,
                            out_d_ptr,
                            input[i],
                            search_items,
                            sizes[i],
                            n,
                            k,
                            rowMajorIndex,
                            rowMajorQuery,
                            stream.get(),
                            metric,
                            input_norms ? (*input_norms)[i] : nullptr,
                            search_norms);
      } else {
        RAFT_FAIL("fusedL2Knn is only instantiated for float/half with int64_t indices");
      }

      // Perform necessary post-processing
      if (metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
          metric == cuvs::distance::DistanceType::L2SqrtUnexpanded ||
          metric == cuvs::distance::DistanceType::LpUnexpanded) {
        DistType p = 0.5;  // standard l2
        if (metric == cuvs::distance::DistanceType::LpUnexpanded) p = 1.0 / metricArg;
        if constexpr (std::is_same_v<DistType, float>) {
          RAFT_CUDA_TRY(bf_pow_abs_inplace(
            res_D, static_cast<int64_t>(n) * static_cast<int64_t>(k), p, stream.get()));
        } else {
#ifdef __CUDACC__
          raft::resources stream_handle(handle);
          raft::resource::set_cuda_stream(stream_handle, stream);
          raft::linalg::map(
            stream_handle,
            raft::make_device_vector_view<DistType, int64_t>(res_D, n * k),
            [p] __device__(DistType input) { return powf(fabsf(input), p); },
            raft::make_const_mdspan(
              raft::make_device_vector_view<const DistType, int64_t>(res_D, n * k)));
#else
          RAFT_FAIL("Non-float post-processing requires CUDA compilation");
#endif
        }
      }
    } else {
      switch (metric) {
        case cuvs::distance::DistanceType::Haversine:
          ASSERT(D == 2,
                 "Haversine distance requires 2 dimensions "
                 "(latitude / longitude).");

          haversine_knn(out_i_ptr, out_d_ptr, input[i], search_items, sizes[i], n, k, stream.get());
          break;
        default:
          // Create a new handle with the current stream from the stream pool
          raft::resources stream_pool_handle(handle);
          raft::resource::set_cuda_stream(stream_pool_handle, stream);

          auto index = input[i];
          if (!rowMajorIndex) {
            index = index_row_major.data() + total_rows_processed * D;
            total_rows_processed += sizes[i];
            bf_transpose(handle, input[i], index, sizes[i], D, stream.get());
          }

          tiled_brute_force_knn<value_t, IdxType>(stream_pool_handle,
                                                  search,
                                                  index,
                                                  n,
                                                  sizes[i],
                                                  D,
                                                  k,
                                                  out_d_ptr,
                                                  out_i_ptr,
                                                  metric,
                                                  metricArg,
                                                  0,
                                                  0,
                                                  input_norms ? (*input_norms)[i] : nullptr,
                                                  search_norms);
          break;
      }
    }

    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }

  // Sync internal streams if used. We don't need to
  // sync the user stream because we'll already have
  // fully serial execution.
  raft::resource::sync_stream_pool(handle);

  if (input.size() > 1 || translations != nullptr) {
    // This is necessary for proper index translations. If there are
    // no translations or partitions to combine, it can be skipped.
    knn_merge_parts(
      handle,
      raft::make_device_matrix_view<const DistType, int64_t>(out_D, n, input.size() * k),
      raft::make_device_matrix_view<const IdxType, int64_t>(out_I, n, input.size() * k),
      raft::make_device_matrix_view<DistType, int64_t>(res_D, n, k),
      raft::make_device_matrix_view<IdxType, int64_t>(res_I, n, k),
      raft::make_device_vector_view<IdxType, int64_t>(trans.data(), input.size()));
  }
};

template <typename T,
          typename IdxT,
          typename DistanceT    = float,
          typename QueryLayoutT = raft::row_major>
void brute_force_search(
  raft::resources const& res,
  const cuvs::neighbors::brute_force::index<T, DistanceT>& idx,
  raft::device_matrix_view<const T, int64_t, QueryLayoutT> queries,
  raft::device_matrix_view<IdxT, int64_t, raft::row_major> neighbors,
  raft::device_matrix_view<DistanceT, int64_t, raft::row_major> distances,
  std::optional<raft::device_vector_view<const DistanceT, int64_t>> query_norms = std::nullopt)
{
  RAFT_EXPECTS(neighbors.extent(1) == distances.extent(1), "Value of k must match for outputs");
  RAFT_EXPECTS(idx.dataset().extent(1) == queries.extent(1),
               "Number of columns in queries must match brute force index");

  auto k = neighbors.extent(1);
  auto d = idx.dataset().extent(1);

  std::vector<T*> dataset    = {const_cast<T*>(idx.dataset().data_handle())};
  std::vector<int64_t> sizes = {idx.dataset().extent(0)};
  std::vector<DistanceT*> norms;
  if (idx.has_norms()) { norms.push_back(const_cast<DistanceT*>(idx.norms().data_handle())); }

  brute_force_knn_impl<int64_t, IdxT, T, DistanceT>(
    res,
    dataset,
    sizes,
    d,
    const_cast<T*>(queries.data_handle()),
    queries.extent(0),
    neighbors.data_handle(),
    distances.data_handle(),
    k,
    true,
    std::is_same_v<QueryLayoutT, raft::row_major>,
    nullptr,
    idx.metric(),
    idx.metric_arg(),
    norms.size() ? &norms : nullptr,
    query_norms ? query_norms->data_handle() : nullptr);
}

/**
 * @brief The three strategies available for a filtered brute-force search.
 *
 *  - `sddmm`:  evaluate only the passing (query, row) pairs via a masked matmul. Cost
 *              grows with the number of passing rows.
 *  - `gather`: compact the passing rows into a dense [n_pass x dim] matrix and search
 *              that. Cost grows with the passing fraction, over a fixed setup cost.
 *  - `dense`:  GEMM against the whole dataset, then mask. Cost is independent of the
 *              filter.
 */
enum class filtered_search_path { sddmm, gather, dense };

/**
 * @brief Pick the cheapest search path for a filtered brute-force query.
 *
 * The thresholds are empirical.
 *
 * @param[in] n_dataset   rows in the dataset
 * @param[in] dim         columns in the dataset
 * @param[in] selectivity fraction of (query, row) pairs the filter passes
 * @param[in] k           neighbors requested
 * @param[in] passing     rows passing the filter, if the filter passes the same rows for
 *                        every query. A bitmap passes a different set per query, so it has
 *                        no such count, and cannot use the gather path.
 */
inline filtered_search_path select_filtered_search_path(
  int64_t n_dataset, int64_t dim, double selectivity, int64_t k, std::optional<int64_t> passing)
{
  // SDDMM competes against a fixed setup cost, so it stops paying off at an absolute row
  // count rather than at a fraction of the dataset.
  constexpr int64_t kSddmmMaxPassingRows = 2000;
  constexpr double kSddmmMaxSelectivity  = 0.03;
  // Gathering trades memory traffic (proportional to dim) against a GEMM (proportional to
  // n_dataset), and cannot beat simply GEMMing everything once most rows pass.
  constexpr double kGatherSelectivityScale = 5.5;
  constexpr double kGatherMaxSelectivity   = 0.5;
  // Below this, the gather setup costs more than the entire dense search.
  constexpr double kGatherMinDataset = 200000.0;

  const auto n_dataset_d = static_cast<double>(n_dataset);

  const bool sddmm_beats_dense = selectivity < kSddmmMaxSelectivity;
  if (!passing) {
    return sddmm_beats_dense ? filtered_search_path::sddmm : filtered_search_path::dense;
  }
  const int64_t n_pass = *passing;
  if (n_pass < kSddmmMaxPassingRows && sddmm_beats_dense) { return filtered_search_path::sddmm; }

  // Fraction of the dense search left over after paying the gather setup.
  const double amortized = 1.0 - kGatherMinDataset / n_dataset_d;
  const double gather_max_selectivity =
    amortized *
    std::min(kGatherSelectivityScale / std::sqrt(static_cast<double>(dim)), kGatherMaxSelectivity);

  // n_pass > k keeps the compacted dataset big enough to hold k neighbors.
  if (amortized > 0.0 && selectivity < gather_max_selectivity && n_pass > k) {
    return filtered_search_path::gather;
  }
  return filtered_search_path::dense;
}

/**
 * @brief Filtered search over the rows a bitset selects, by compacting them first.
 *
 * Bitset only: a bitmap selects different rows per query, so there is no single set of
 * rows to compact.
 */
template <typename T, typename IdxT, typename BitsT, typename DistanceT = float>
void brute_force_search_gathered(
  raft::resources const& res,
  const cuvs::neighbors::brute_force::index<T, DistanceT>& idx,
  raft::device_matrix_view<const T, IdxT, raft::row_major> queries,
  const cuvs::core::bitset_view<BitsT, IdxT>& filter_view,
  IdxT n_pass,
  raft::device_matrix_view<IdxT, IdxT, raft::row_major> neighbors,
  raft::device_matrix_view<DistanceT, IdxT, raft::row_major> distances,
  std::optional<raft::device_vector_view<const DistanceT, IdxT>> query_norms = std::nullopt)
{
  auto stream    = raft::resource::get_cuda_stream(res);
  IdxT n_queries = queries.extent(0);
  IdxT n_dataset = idx.dataset().extent(0);
  IdxT dim       = idx.dataset().extent(1);
  IdxT k         = neighbors.extent(1);

  // 1. enumerate the rows the filter keeps
  auto passing = raft::make_device_vector<IdxT, IdxT>(res, n_pass);
  if constexpr (std::is_same_v<BitsT, uint32_t> && std::is_same_v<IdxT, int64_t>) {
    cuvs::core::detail::bitset_extract_indices(res, filter_view, n_dataset, passing.data_handle());
  } else {
#ifdef __CUDACC__
    auto policy = raft::resource::get_thrust_policy(res);
    thrust::copy_if(policy,
                    thrust::make_counting_iterator<IdxT>(0),
                    thrust::make_counting_iterator<IdxT>(n_dataset),
                    passing.data_handle(),
                    [filter_view] __device__(IdxT i) { return filter_view.test(i); });
#else
    RAFT_FAIL("Non-u32/i64 bitset extract requires CUDA compilation");
#endif
  }

  // 2. compact those rows, and their norms, into a dense dataset
  auto gathered = raft::make_device_matrix<T, IdxT, raft::row_major>(res, n_pass, dim);
  if constexpr (std::is_same_v<IdxT, int64_t> &&
                cuvs::core::detail::is_precompiled_row_copy_type_v<T>) {
    cuvs::core::detail::gather_rows_device(
      res,
      raft::make_device_matrix_view<const T, int64_t, raft::row_major>(
        idx.dataset().data_handle(), n_dataset, dim),
      raft::make_device_vector_view<const int64_t, int64_t>(passing.data_handle(), n_pass),
      gathered.view());
  } else {
#ifdef __CUDACC__
    raft::matrix::gather(
      res,
      raft::make_device_matrix_view<const T, IdxT, raft::row_major>(
        idx.dataset().data_handle(), n_dataset, dim),
      raft::make_device_vector_view<const IdxT, IdxT>(passing.data_handle(), n_pass),
      gathered.view());
#else
    RAFT_FAIL("Generic gather requires CUDA compilation");
#endif
  }

  auto gathered_norms =
    raft::make_device_vector<DistanceT, IdxT>(res, idx.has_norms() ? n_pass : 0);
  if (idx.has_norms()) {
    if constexpr (std::is_same_v<DistanceT, float> && std::is_same_v<IdxT, int64_t>) {
      RAFT_CUDA_TRY(bf_gather_f32(idx.norms().data_handle(),
                                  passing.data_handle(),
                                  gathered_norms.data_handle(),
                                  n_pass,
                                  stream.get()));
    } else {
#ifdef __CUDACC__
      auto policy = raft::resource::get_thrust_policy(res);
      thrust::gather(policy,
                     passing.data_handle(),
                     passing.data_handle() + n_pass,
                     idx.norms().data_handle(),
                     gathered_norms.data_handle());
#else
      RAFT_FAIL("Generic norm gather requires CUDA compilation");
#endif
    }
  }

  // 3. ordinary unfiltered search over the compacted dataset
  auto compact_neighbors = raft::make_device_matrix<IdxT, IdxT, raft::row_major>(res, n_queries, k);
  std::vector<T*> dataset    = {gathered.data_handle()};
  std::vector<int64_t> sizes = {static_cast<int64_t>(n_pass)};
  std::vector<DistanceT*> norms;
  if (idx.has_norms()) { norms.push_back(gathered_norms.data_handle()); }

  brute_force_knn_impl<int64_t, IdxT, T, DistanceT>(
    res,
    dataset,
    sizes,
    dim,
    const_cast<T*>(queries.data_handle()),
    n_queries,
    compact_neighbors.data_handle(),
    distances.data_handle(),
    k,
    true,
    true,
    nullptr,
    idx.metric(),
    idx.metric_arg(),
    norms.size() ? &norms : nullptr,
    query_norms ? query_norms->data_handle() : nullptr);

  // 4. translate compacted row numbers back into the original dataset's numbering
  if constexpr (std::is_same_v<IdxT, int64_t>) {
    RAFT_CUDA_TRY(bf_gather_i64(passing.data_handle(),
                                compact_neighbors.data_handle(),
                                neighbors.data_handle(),
                                static_cast<int64_t>(compact_neighbors.size()),
                                stream.get()));
  } else {
#ifdef __CUDACC__
    auto policy = raft::resource::get_thrust_policy(res);
    thrust::gather(policy,
                   compact_neighbors.data_handle(),
                   compact_neighbors.data_handle() + compact_neighbors.size(),
                   passing.data_handle(),
                   neighbors.data_handle());
#else
    RAFT_FAIL("Generic neighbor gather requires CUDA compilation");
#endif
  }
}

template <typename T, typename IdxT, typename BitsT, typename DistanceT = float>
void brute_force_search_filtered(
  raft::resources const& res,
  const cuvs::neighbors::brute_force::index<T, DistanceT>& idx,
  raft::device_matrix_view<const T, IdxT, raft::row_major> queries,
  const cuvs::neighbors::filtering::base_filter* filter,
  raft::device_matrix_view<IdxT, IdxT, raft::row_major> neighbors,
  raft::device_matrix_view<DistanceT, IdxT, raft::row_major> distances,
  std::optional<raft::device_vector_view<const DistanceT, IdxT>> query_norms = std::nullopt)
{
  auto metric = idx.metric();

  RAFT_EXPECTS(neighbors.extent(1) == distances.extent(1), "Value of k must match for outputs");
  RAFT_EXPECTS(idx.dataset().extent(1) == queries.extent(1),
               "Number of columns in queries must match brute force index");
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::InnerProduct ||
                 metric == cuvs::distance::DistanceType::L2Expanded ||
                 metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                 metric == cuvs::distance::DistanceType::CosineExpanded,
               "Only Euclidean, IP, and Cosine are supported!");

  RAFT_EXPECTS(idx.has_norms() || !(metric == cuvs::distance::DistanceType::L2Expanded ||
                                    metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                                    metric == cuvs::distance::DistanceType::CosineExpanded),
               "Index must has norms when using Euclidean, IP, and Cosine!");

  IdxT n_queries                                     = queries.extent(0);
  IdxT n_dataset                                     = idx.dataset().extent(0);
  IdxT dim                                           = idx.dataset().extent(1);
  IdxT k                                             = neighbors.extent(1);
  cuvs::neighbors::filtering::FilterType filter_type = filter->get_filter_type();

  auto stream = raft::resource::get_cuda_stream(res);

  using filter_variant_t = std::variant<const cuvs::core::bitmap_view<BitsT, IdxT>,
                                        const cuvs::core::bitset_view<BitsT, IdxT>>;

  IdxT nnz_h = 0;
  // A bitset passes the same rows for every query, so it has a row count; a bitmap passes a
  // different set per query and has none.
  std::optional<IdxT> n_pass;

  const filter_variant_t filter_view = [&]() -> filter_variant_t {
    if (filter_type == cuvs::neighbors::filtering::FilterType::Bitmap) {
      auto actual_filter =
        dynamic_cast<const cuvs::neighbors::filtering::bitmap_filter<BitsT, int64_t>*>(filter);
      if constexpr (std::is_same_v<BitsT, uint32_t>) {
        nnz_h = static_cast<IdxT>(cuvs::core::detail::bitset_count(res, actual_filter->view()));
      } else {
        nnz_h = actual_filter->view().count(res);
      }
      return actual_filter->view();
    }
    if (filter_type == cuvs::neighbors::filtering::FilterType::Bitset) {
      auto actual_filter =
        dynamic_cast<const cuvs::neighbors::filtering::bitset_filter<BitsT, int64_t>*>(filter);
      if constexpr (std::is_same_v<BitsT, uint32_t>) {
        n_pass = static_cast<IdxT>(cuvs::core::detail::bitset_count(res, actual_filter->view()));
      } else {
        n_pass = actual_filter->view().count(res);
      }
      nnz_h = n_queries * (*n_pass);
      return actual_filter->view();
    }
    RAFT_FAIL("Unsupported sample filter type");
  }();

  const BitsT* filter_data = nullptr;
  std::visit([&](const auto& actual_view) { filter_data = actual_view.data(); }, filter_view);

  const double selectivity =
    static_cast<double>(nnz_h) / (static_cast<double>(n_queries) * static_cast<double>(n_dataset));
  const auto path = select_filtered_search_path(n_dataset, dim, selectivity, k, n_pass);

  if (path == filtered_search_path::gather) {
    auto bitset_view = std::get<const cuvs::core::bitset_view<BitsT, IdxT>>(filter_view);
    brute_force_search_gathered<T, IdxT, BitsT, DistanceT>(
      res, idx, queries, bitset_view, *n_pass, neighbors, distances, query_norms);
  } else if (path == filtered_search_path::dense) {
    raft::resources stream_pool_handle(res);
    raft::resource::set_cuda_stream(stream_pool_handle, stream);
    auto idx_norm = idx.has_norms() ? const_cast<DistanceT*>(idx.norms().data_handle()) : nullptr;

    tiled_brute_force_knn<T, IdxT, DistanceT>(stream_pool_handle,
                                              queries.data_handle(),
                                              idx.dataset().data_handle(),
                                              n_queries,
                                              n_dataset,
                                              dim,
                                              k,
                                              distances.data_handle(),
                                              neighbors.data_handle(),
                                              metric,
                                              DistanceT{2.0},
                                              0,
                                              0,
                                              idx_norm,
                                              nullptr,
                                              filter_data,
                                              raft::identity_op(),
                                              filter_type);
  } else {
    // masked_matmul fills the CSR structure from the mask itself, so it is left uninitialized
    // here; converting first would only run the same conversion twice.
    auto csr = raft::make_device_csr_matrix<DistanceT, IdxT>(res, n_queries, n_dataset, nnz_h);
    // cuSPARSE does not document that SDDMM leaves the output values unread when beta == 0, so
    // zero them rather than hand it uninitialized memory. (raft::linalg::zero takes an int count,
    // which nnz can exceed.)
    RAFT_CUDA_TRY(cudaMemsetAsync(
      csr.get_elements().data(), 0, static_cast<size_t>(nnz_h) * sizeof(DistanceT), stream.get()));

    // create filter csr view
    auto compressed_csr_view = csr.structure_view();
    auto dataset_view        = raft::make_device_matrix_view<const T, IdxT, raft::row_major>(
      idx.dataset().data_handle(), n_dataset, dim);

    auto csr_view = raft::make_device_csr_matrix_view<DistanceT, IdxT, IdxT, IdxT>(
      csr.get_elements().data(), compressed_csr_view);

    if constexpr ((std::is_same_v<T, float> || std::is_same_v<T, half>) &&
                  std::is_same_v<DistanceT, float> && std::is_same_v<IdxT, int64_t> &&
                  std::is_same_v<BitsT, uint32_t>) {
      const bool is_bitmap = (filter_type == cuvs::neighbors::filtering::FilterType::Bitmap);
      const uint32_t* mask_bits =
        is_bitmap ? std::get<const cuvs::core::bitmap_view<uint32_t, int64_t>>(filter_view).data()
                  : std::get<const cuvs::core::bitset_view<uint32_t, int64_t>>(filter_view).data();
      bf_masked_matmul_host<T>(res, queries, dataset_view, mask_bits, is_bitmap, csr_view);
    } else {
#ifdef __CUDACC__
      std::visit(
        [&](const auto& actual_view) {
          raft::sparse::linalg::masked_matmul(res, queries, dataset_view, actual_view, csr_view);
        },
        filter_view);
#else
      RAFT_FAIL("Generic masked_matmul requires CUDA compilation");
#endif
    }

    // post process
    std::optional<raft::device_vector<DistanceT, IdxT>> query_norms_;
    if (metric == cuvs::distance::DistanceType::L2Expanded ||
        metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
        metric == cuvs::distance::DistanceType::CosineExpanded) {
      if (!query_norms) {
        query_norms_         = raft::make_device_vector<DistanceT, IdxT>(res, n_queries);
        const bool take_sqrt = (metric == cuvs::distance::DistanceType::CosineExpanded);
        if constexpr (cuvs::core::detail::is_precompiled_row_l2_norm_v<T, DistanceT>) {
          cuvs::core::detail::row_l2_norm(res,
                                          queries.data_handle(),
                                          query_norms_->data_handle(),
                                          static_cast<int64_t>(n_queries),
                                          static_cast<int64_t>(dim),
                                          take_sqrt);
        } else {
#ifdef __CUDACC__
          if (take_sqrt) {
            raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
              res,
              raft::make_device_matrix_view<const T, IdxT, raft::row_major>(
                queries.data_handle(), n_queries, dim),
              query_norms_->view(),
              raft::sqrt_op{});
          } else {
            raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
              res,
              raft::make_device_matrix_view<const T, IdxT, raft::row_major>(
                queries.data_handle(), n_queries, dim),
              query_norms_->view());
          }
#else
          RAFT_FAIL("row_l2_norm fallback requires CUDA compilation");
#endif
        }
      }
      rmm::device_uvector<IdxT> rows(compressed_csr_view.get_nnz(), stream);
      if constexpr (std::is_same_v<DistanceT, float> && std::is_same_v<IdxT, int64_t>) {
        RAFT_CUDA_TRY(bf_csr_to_coo_i64(compressed_csr_view.get_indptr().data(),
                                        compressed_csr_view.get_n_rows(),
                                        rows.data(),
                                        compressed_csr_view.get_nnz(),
                                        stream.get()));
        const int epilogue_mode = (metric == cuvs::distance::DistanceType::L2Expanded)       ? 0
                                  : (metric == cuvs::distance::DistanceType::L2SqrtExpanded) ? 1
                                  : (metric == cuvs::distance::DistanceType::CosineExpanded) ? 2
                                                                                             : -1;
        RAFT_CUDA_TRY(
          bf_epilogue_on_csr(csr.get_elements().data(),
                             compressed_csr_view.get_nnz(),
                             rows.data(),
                             compressed_csr_view.get_indices().data(),
                             query_norms ? query_norms->data_handle() : query_norms_->data_handle(),
                             idx.norms().data_handle(),
                             epilogue_mode,
                             stream.get()));
      } else {
#ifdef __CUDACC__
        raft::sparse::convert::csr_to_coo(compressed_csr_view.get_indptr().data(),
                                          compressed_csr_view.get_n_rows(),
                                          rows.data(),
                                          compressed_csr_view.get_nnz(),
                                          stream.get());
        cuvs::neighbors::detail::epilogue_on_csr(
          res,
          csr.get_elements().data(),
          compressed_csr_view.get_nnz(),
          rows.data(),
          compressed_csr_view.get_indices().data(),
          query_norms ? query_norms->data_handle() : query_norms_->data_handle(),
          idx.norms().data_handle(),
          metric);
#else
        RAFT_FAIL("Generic csr epilogue requires CUDA compilation");
#endif
      }
    }

    // select k
    auto const_csr_view = raft::make_device_csr_matrix_view<const DistanceT, IdxT, IdxT, IdxT>(
      csr.get_elements().data(), compressed_csr_view);
    bool select_min = cuvs::distance::is_min_close(metric);
    if constexpr (std::is_same_v<DistanceT, float> && std::is_same_v<IdxT, int64_t>) {
      brute_force_sparse_select_k(res, const_csr_view, distances, neighbors, select_min, true);
    } else {
      RAFT_FAIL("brute_force_sparse_select_k is only instantiated for float distances and int64_t");
    }
  }

  return;
}

template <typename T, typename IdxT, typename DistT, typename LayoutT>
void search(raft::resources const& res,
            const cuvs::neighbors::brute_force::index<T, DistT>& idx,
            raft::device_matrix_view<const T, int64_t, LayoutT> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<DistT, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter_ref)
{
  try {
    [[maybe_unused]] auto& sample_filter =
      dynamic_cast<const cuvs::neighbors::filtering::none_sample_filter&>(sample_filter_ref);
    return brute_force_search<T, int64_t, DistT>(res, idx, queries, neighbors, distances);
  } catch (const std::bad_cast&) {
  }
  if constexpr (std::is_same_v<LayoutT, raft::col_major>) {
    RAFT_FAIL("filtered search isn't available with col_major queries yet");
  } else {
    try {
      auto& sample_filter =
        dynamic_cast<const cuvs::neighbors::filtering::bitmap_filter<uint32_t, int64_t>&>(
          sample_filter_ref);
      return brute_force_search_filtered<T, int64_t, uint32_t, DistT>(
        res, idx, queries, &sample_filter, neighbors, distances);
    } catch (const std::bad_cast&) {
    }

    try {
      auto& sample_filter =
        dynamic_cast<const cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>&>(
          sample_filter_ref);
      return brute_force_search_filtered<T, int64_t, uint32_t, DistT>(
        res, idx, queries, &sample_filter, neighbors, distances);
    } catch (const std::bad_cast&) {
      RAFT_FAIL("Unsupported sample filter type");
    }
  }
}

template <typename T, typename DistT, typename AccessorT, typename LayoutT = raft::row_major>
std::optional<raft::device_vector<DistT, int64_t>> compute_dataset_norms(
  raft::resources const& res,
  mdspan<const T, matrix_extent<int64_t>, LayoutT, AccessorT> dataset,
  cuvs::distance::DistanceType metric)
{
  // certain distance metrics can benefit by pre-calculating the norms for the index dataset
  // which lets us avoid calculating these at query time
  std::optional<raft::device_vector<DistT, int64_t>> norms;

  if (metric == cuvs::distance::DistanceType::L2Expanded ||
      metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
      metric == cuvs::distance::DistanceType::CosineExpanded) {
    auto dataset_storage = std::optional<device_matrix<T, int64_t, LayoutT>>{};
    auto dataset_view    = [&res, &dataset_storage, dataset]() {
      if constexpr (std::is_same_v<decltype(dataset),
                                      raft::device_matrix_view<const T, int64_t, row_major>>) {
        return dataset;
      } else {
        dataset_storage =
          make_device_matrix<T, int64_t, LayoutT>(res, dataset.extent(0), dataset.extent(1));
        raft::copy(res, dataset_storage->view(), dataset);
        return raft::make_const_mdspan(dataset_storage->view());
      }
    }();

    norms = raft::make_device_vector<DistT, int64_t>(res, dataset.extent(0));
    // Updating to an empty dataset must also discard the old norms without launching a reduction.
    if (dataset.extent(0) == 0) { return norms; }
    // cosine needs the l2norm, where as l2 distances needs the squared norm
    const bool take_sqrt = (metric == cuvs::distance::DistanceType::CosineExpanded);
    if constexpr (cuvs::core::detail::is_precompiled_row_l2_norm_v<T, DistT>) {
      cuvs::core::detail::row_l2_norm(res,
                                      dataset_view.data_handle(),
                                      norms->data_handle(),
                                      dataset_view.extent(0),
                                      dataset_view.extent(1),
                                      take_sqrt);
    } else {
#ifdef __CUDACC__
      if (take_sqrt) {
        raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
          res, dataset_view, norms->view(), raft::sqrt_op{});
      } else {
        raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
          res, dataset_view, norms->view());
      }
#else
      RAFT_FAIL("row_l2_norm fallback requires CUDA compilation");
#endif
    }
  }

  return norms;
}

template <typename T, typename DistT, typename AccessorT, typename LayoutT = raft::row_major>
cuvs::neighbors::brute_force::index<T, DistT> build(
  raft::resources const& res,
  mdspan<const T, matrix_extent<int64_t>, LayoutT, AccessorT> dataset,
  cuvs::distance::DistanceType metric,
  DistT metric_arg)
{
  return cuvs::neighbors::brute_force::index<T, DistT>(
    res, dataset, compute_dataset_norms<T, DistT>(res, dataset, metric), metric, metric_arg);
}
}  // namespace cuvs::neighbors::detail
