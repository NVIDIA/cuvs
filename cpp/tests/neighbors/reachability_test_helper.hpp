/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/nn_descent.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstddef>
#include <cstdint>

namespace cuvs::test_helpers {

template <typename DistanceT, typename DataT, typename IdxT>
void mutual_reachability_knn(raft::resources const& handle,
                             const DataT* database,
                             std::size_t n_rows,
                             std::size_t dim,
                             uint32_t k,
                             cuvs::distance::DistanceType metric,
                             DistanceT* distances_naive_dev,
                             IdxT* indices_naive_dev);

template <typename DistanceT, typename DataT, typename IdxT>
void nn_descent_mutual_reachability_build(
  raft::resources const& handle,
  cuvs::neighbors::nn_descent::index_params const& index_params,
  const DataT* database_host,
  DistanceT* initial_distances_dev,
  std::size_t n_rows,
  std::size_t dim,
  std::size_t graph_degree,
  cuvs::distance::DistanceType metric,
  IdxT* out_indices_host,
  DistanceT* out_distances_host);

int connect_knn_host_graph_n_components(raft::resources const& handle,
                                        const float* database_dev,
                                        raft::host_matrix_view<const float, int64_t> database_host,
                                        float* dists_dev,
                                        int64_t* inds_dev,
                                        const int64_t* coo_rows_dev,
                                        int64_t n_rows,
                                        int64_t dim,
                                        int64_t k,
                                        cuvs::distance::DistanceType metric,
                                        bool mutual_reach);

}  // namespace cuvs::test_helpers
