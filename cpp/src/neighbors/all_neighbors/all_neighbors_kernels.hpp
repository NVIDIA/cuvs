/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../detail/nn_descent_gnnd.hpp"

#include <cuvs/distance/distance.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::all_neighbors::detail {

template <typename IdxT, typename T>
struct reachability_epilogue_params {
  const T* core_dists;
  T alpha;
  size_t n;
};

void launch_merge_subgraphs(raft::resources const& res,
                            size_t k,
                            size_t num_data_in_cluster,
                            int64_t* inverted_indices_d,
                            float* global_distances,
                            float* batch_distances_d,
                            int64_t* global_neighbors,
                            int64_t* batch_neighbors_d,
                            bool select_min,
                            bool sweep_all);

void launch_shift_right_one_indices(
  raft::resources const& res, raft::device_matrix_view<int64_t, int64_t, raft::row_major> indices);

void launch_shift_right_one_distances(
  raft::resources const& res,
  raft::device_matrix_view<float, int64_t, raft::row_major> distances,
  const float* col0_ptr,
  float fill_val);

void launch_fill_device(raft::resources const& res, int64_t* dst, size_t n, int64_t val);
void launch_fill_device(raft::resources const& res, float* dst, size_t n, float val);

void launch_core_distances(
  raft::resources const& res, float* distances, size_t k, size_t num_rows, float* core_dists);

void launch_brute_force_reachability(
  raft::resources const& res,
  raft::device_matrix_view<const float, int64_t, raft::row_major> dataset,
  size_t k,
  float* distances,
  int64_t* neighbors,
  cuvs::distance::DistanceType metric,
  const float* core_dists,
  float alpha,
  size_t n_core);

void launch_nn_descent_reachability(nn_descent::detail::GNND<const float, int>& nnd_builder,
                                    const float* data,
                                    int nrow,
                                    int* output_graph,
                                    bool return_distances,
                                    float* output_distances,
                                    const float* core_dists,
                                    float alpha,
                                    size_t n_core);

}  // namespace cuvs::neighbors::all_neighbors::detail
