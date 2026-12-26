/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/single_linkage.cuh"
#include "detail/single_linkage_i64_helpers.hpp"
#include <cuvs/cluster/agglomerative.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

namespace cuvs::cluster::agglomerative {

namespace detail {

int get_n_components_i64(int64_t* colors, size_t n_rows, cudaStream_t stream)
{
  return static_cast<int>(cuvs::sparse::neighbors::get_n_components(colors, n_rows, stream));
}

void cross_component_nn_device_i64(raft::resources const& handle,
                                   raft::sparse::COO<float, int64_t>& out,
                                   const float* X,
                                   const int64_t* orig_colors,
                                   int64_t n_rows,
                                   int64_t n_cols,
                                   int64_t row_batch_size,
                                   int64_t col_batch_size)
{
  cuvs::sparse::neighbors::FixConnectivitiesRedOp<int64_t, float> op(n_rows);
  cuvs::sparse::neighbors::cross_component_nn<int64_t, float>(
    handle, out, X, orig_colors, n_rows, n_cols, op, row_batch_size, col_batch_size);
}

void sort_mst_edges_i64(
  raft::resources const& handle, int64_t* src, int64_t* dst, float* weights, size_t n_edges)
{
  sort_mst_edges<int64_t, float>(handle, src, dst, weights, n_edges);
}

}  // namespace detail

namespace helpers {
void build_linkage(
  raft::resources const& handle,
  raft::device_matrix_view<const float, int64_t, raft::row_major> X,
  std::variant<linkage_graph_params::distance_params,
               linkage_graph_params::mutual_reachability_params> linkage_graph_params,
  cuvs::distance::DistanceType metric,
  raft::device_coo_matrix_view<float, int64_t, int64_t, size_t> out_mst,
  raft::device_matrix_view<int64_t, int64_t> out_dendrogram,
  raft::device_vector_view<float, int64_t> out_distances,
  raft::device_vector_view<int64_t, int64_t> out_sizes,
  std::optional<raft::device_vector_view<float, int64_t>> core_dists)
{
  /**
   * Construct MST sorted by weights
   */
  if (std::holds_alternative<
        cuvs::cluster::agglomerative::helpers::linkage_graph_params::mutual_reachability_params>(
        linkage_graph_params)) {
    RAFT_EXPECTS(core_dists.has_value(),
                 "core distances must be pre-allocated to build the linkage with mutual "
                 "reachability distances");
    auto core_dists_mdspan = core_dists.value();
    RAFT_EXPECTS(core_dists_mdspan.extent(0) == X.extent(0),
                 "core_dists doesn't have expected size");
    auto mr_params = std::get<
      cuvs::cluster::agglomerative::helpers::linkage_graph_params::mutual_reachability_params>(
      linkage_graph_params);
    detail::build_mr_linkage<float, int64_t>(handle,
                                             X,
                                             mr_params.min_samples,
                                             mr_params.alpha,
                                             metric,
                                             core_dists_mdspan,
                                             out_mst,
                                             out_dendrogram,
                                             out_distances,
                                             out_sizes,
                                             mr_params.all_neighbors_params);
  } else {
    auto dist_params =
      std::get<cuvs::cluster::agglomerative::helpers::linkage_graph_params::distance_params>(
        linkage_graph_params);
    if (dist_params.dist_type == cuvs::cluster::agglomerative::Linkage::KNN_GRAPH) {
      detail::
        build_dist_mst<float, int64_t, size_t, cuvs::cluster::agglomerative::Linkage::KNN_GRAPH>(
          handle, X, dist_params.c, metric, out_mst);
    } else {
      detail::
        build_dist_mst<float, int64_t, size_t, cuvs::cluster::agglomerative::Linkage::PAIRWISE>(
          handle, X, dist_params.c, metric, out_mst);
    }

    int64_t n_edges = X.extent(0) - 1;
    auto mst_sv     = out_mst.structure_view();
    build_dendrogram(
      handle,
      raft::make_device_vector_view<const int64_t, int64_t>(mst_sv.get_rows().data(), n_edges),
      raft::make_device_vector_view<const int64_t, int64_t>(mst_sv.get_cols().data(), n_edges),
      raft::make_device_vector_view<const float, int64_t>(out_mst.get_elements().data(), n_edges),
      out_dendrogram,
      out_distances,
      out_sizes);
  }
}

void build_linkage(
  raft::resources const& handle,
  raft::host_matrix_view<const float, int64_t, raft::row_major> X,
  std::variant<linkage_graph_params::distance_params,
               linkage_graph_params::mutual_reachability_params> linkage_graph_params,
  cuvs::distance::DistanceType metric,
  raft::device_coo_matrix_view<float, int64_t, int64_t, size_t> out_mst,
  raft::device_matrix_view<int64_t, int64_t> out_dendrogram,
  raft::device_vector_view<float, int64_t> out_distances,
  raft::device_vector_view<int64_t, int64_t> out_sizes,
  std::optional<raft::device_vector_view<float, int64_t>> core_dists)
{
  /**
   * Construct MST sorted by weights
   */
  if (std::holds_alternative<
        cuvs::cluster::agglomerative::helpers::linkage_graph_params::mutual_reachability_params>(
        linkage_graph_params)) {
    RAFT_EXPECTS(core_dists.has_value(),
                 "core distances must be pre-allocated to build the linkage with mutual "
                 "reachability distances");
    auto core_dists_mdspan = core_dists.value();
    RAFT_EXPECTS(core_dists_mdspan.extent(0) == X.extent(0),
                 "core_dists doesn't have expected size");
    auto mr_params = std::get<
      cuvs::cluster::agglomerative::helpers::linkage_graph_params::mutual_reachability_params>(
      linkage_graph_params);
    detail::build_mr_linkage<float, int64_t>(handle,
                                             X,
                                             mr_params.min_samples,
                                             mr_params.alpha,
                                             metric,
                                             core_dists_mdspan,
                                             out_mst,
                                             out_dendrogram,
                                             out_distances,
                                             out_sizes,
                                             mr_params.all_neighbors_params);
  } else {
    RAFT_FAIL("data must be on device memory to build linkage with distance params");
  }
}
}  // namespace helpers
}  // namespace cuvs::cluster::agglomerative
