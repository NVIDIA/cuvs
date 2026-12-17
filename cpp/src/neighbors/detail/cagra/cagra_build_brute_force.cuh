/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/cagra.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>

#include <algorithm>
#include <type_traits>

namespace cuvs::neighbors::cagra::detail {

// Search for degree + 1 candidates so each row has enough neighbors after removing
// its own ID, even if other points tie with it or rank ahead of it.
template <typename IdxT>
void copy_brute_force_knn_rows(
  raft::resources const& res,
  raft::device_matrix_view<const int64_t, int64_t, raft::row_major> neighbors,
  raft::host_matrix_view<int64_t, int64_t, raft::row_major> host_neighbors,
  raft::host_matrix_view<IdxT, int64_t, raft::row_major> knn_graph,
  int64_t query_offset)
{
  raft::copy(res, host_neighbors, neighbors);
  raft::resource::sync_stream(res);
  auto const degree = knn_graph.extent(1);
  for (int64_t row = 0; row < host_neighbors.extent(0); ++row) {
    int64_t output_rank = 0;
    auto const query_id = query_offset + row;
    for (int64_t rank = 0; rank < host_neighbors.extent(1) && output_rank < degree; ++rank) {
      auto const neighbor = host_neighbors(row, rank);
      RAFT_EXPECTS(neighbor >= 0 && neighbor < knn_graph.extent(0),
                   "CAGRA: brute-force kNN returned an invalid neighbor");
      if (neighbor == query_id) { continue; }
      knn_graph(query_id, output_rank++) = static_cast<IdxT>(neighbor);
    }
    RAFT_EXPECTS(output_rank == degree,
                 "CAGRA: brute-force kNN did not return enough non-self neighbors");
  }
}

template <typename T, typename IdxT>
void build_brute_force_device_knn_graph(
  raft::resources const& res,
  raft::device_matrix_view<const T, int64_t, raft::row_major> dataset,
  raft::host_matrix_view<IdxT, int64_t, raft::row_major> knn_graph,
  graph_build_params::brute_force_params const& params)
{
  auto const rows   = static_cast<size_t>(dataset.extent(0));
  auto const metric = params.build_params.metric;
  auto index        = brute_force::build(res, params.build_params, dataset);

  // Size result buffers from the full remaining workspace after building the index.
  // Allocate them from the large workspace resource, as in the other graph builders.
  auto free_bytes    = raft::resource::get_workspace_free_bytes(res);
  auto const top_k   = static_cast<size_t>(knn_graph.extent(1)) + 1;
  auto bytes_per_row = top_k * (sizeof(int64_t) + sizeof(float));
  // Half expanded L2 uses tiled GEMM instead of fusedL2Knn in the search dispatcher.
  bool const fused_l2 = !std::is_same_v<T, half> && top_k <= 64 &&
                        (metric == cuvs::distance::DistanceType::L2Expanded ||
                         metric == cuvs::distance::DistanceType::L2SqrtExpanded);
  // Fused L2 allocates norm workspace for both inputs; tiled search reuses index norms.
  if (fused_l2) { free_bytes -= std::min(free_bytes, rows * sizeof(float)); }
  if (metric != cuvs::distance::DistanceType::InnerProduct) { bytes_per_row += sizeof(float); }
  if (!fused_l2) {
    // Tiled search (including inner product for any k) also allocates pairwise
    // distances, intermediate top-k lists, and selection/sorting scratch.
    // Bound each tile/list by a full index row to avoid depending on tile sizing.
    bytes_per_row += rows * (2 * sizeof(int64_t) + 3 * sizeof(float)) +
                     2 * top_k * (sizeof(int64_t) + sizeof(float));
  }
  auto const max_batch_size = std::min(rows, free_bytes / bytes_per_row);
  RAFT_EXPECTS(max_batch_size > 0,
               "CAGRA: insufficient workspace for a brute-force kNN query batch");
  auto workspace_mr     = raft::resource::get_large_workspace_resource_ref(res);
  auto device_neighbors = raft::make_device_mdarray<int64_t>(
    res, workspace_mr, raft::make_extents<int64_t>(max_batch_size, top_k));
  auto device_distances = raft::make_device_mdarray<float>(
    res, workspace_mr, raft::make_extents<int64_t>(max_batch_size, top_k));
  auto host_neighbors = raft::make_host_matrix<int64_t, int64_t>(max_batch_size, top_k);

  for (size_t offset = 0; offset < rows; offset += max_batch_size) {
    auto const batch_size = std::min(max_batch_size, rows - offset);
    auto queries          = raft::make_device_matrix_view<const T, int64_t>(
      dataset.data_handle() + offset * dataset.extent(1), batch_size, dataset.extent(1));
    auto neighbors = raft::make_device_matrix_view<int64_t, int64_t>(
      device_neighbors.data_handle(), batch_size, top_k);
    auto distances = raft::make_device_matrix_view<float, int64_t>(
      device_distances.data_handle(), batch_size, top_k);
    auto neighbors_host = raft::make_host_matrix_view<int64_t, int64_t>(
      host_neighbors.data_handle(), batch_size, top_k);
    brute_force::search(res, params.search_params, index, queries, neighbors, distances);
    copy_brute_force_knn_rows(
      res, raft::make_const_mdspan(neighbors), neighbors_host, knn_graph, offset);
  }
}

template <typename T, typename IdxT, typename Layout, typename Accessor>
void build_knn_graph(raft::resources const& res,
                     raft::mdspan<const T, raft::matrix_extent<int64_t>, Layout, Accessor> dataset,
                     raft::host_matrix_view<IdxT, int64_t, raft::row_major> knn_graph,
                     graph_build_params::brute_force_params const& params)
{
  auto const rows   = static_cast<size_t>(dataset.extent(0));
  auto const degree = static_cast<size_t>(knn_graph.extent(1));
  RAFT_EXPECTS(knn_graph.extent(0) == dataset.extent(0),
               "CAGRA: kNN graph and dataset must have the same number of rows");
  RAFT_EXPECTS(degree > 0 && rows > degree,
               "CAGRA: kNN graph degree must be positive and smaller than the dataset size");
  auto const metric = params.build_params.metric;
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Expanded ||
                 metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                 metric == cuvs::distance::DistanceType::InnerProduct ||
                 metric == cuvs::distance::DistanceType::CosineExpanded,
               "CAGRA: brute-force kNN graph build supports only L2Expanded, L2SqrtExpanded, "
               "InnerProduct and CosineExpanded metrics");
  if constexpr (!std::is_same_v<T, float> && !std::is_same_v<T, half>) {
    RAFT_FAIL("CAGRA: brute-force kNN build supports only float and half datasets");
  } else {
    if constexpr (raft::is_device_mdspan_v<decltype(dataset)>) {
      if (dataset.stride(1) == 1 && dataset.stride(0) == dataset.extent(1)) {
        auto contiguous = raft::make_device_matrix_view<const T, int64_t>(
          dataset.data_handle(), dataset.extent(0), dataset.extent(1));
        build_brute_force_device_knn_graph(res, contiguous, knn_graph, params);
        return;
      }
    }
    // The brute-force index borrows the contiguous reference data for all query batches.
    auto contiguous = raft::make_device_matrix<T, int64_t>(res, rows, dataset.extent(1));
    raft::copy(res, contiguous.view(), dataset);
    build_brute_force_device_knn_graph(
      res, raft::make_const_mdspan(contiguous.view()), knn_graph, params);
  }
}

}  // namespace cuvs::neighbors::cagra::detail
