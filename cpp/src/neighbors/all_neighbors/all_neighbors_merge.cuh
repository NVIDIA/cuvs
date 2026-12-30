/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "all_neighbors_kernels.hpp"

#include <raft/core/copy.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <algorithm>
#include <limits>
#include <mutex>
#include <optional>
#include <unordered_set>
#include <vector>

namespace cuvs::neighbors::all_neighbors::detail {
using namespace cuvs::neighbors;

template <typename T, typename IdxT = int64_t, bool SweepAll = false>
void merge_subgraphs(raft::resources const& res,
                     size_t k,
                     size_t num_data_in_cluster,
                     IdxT* inverted_indices_d,
                     T* global_distances,
                     T* batch_distances_d,
                     IdxT* global_neighbors,
                     IdxT* batch_neighbors_d,
                     bool select_min)
{
  launch_merge_subgraphs(res,
                         k,
                         num_data_in_cluster,
                         inverted_indices_d,
                         global_distances,
                         batch_distances_d,
                         global_neighbors,
                         batch_neighbors_d,
                         select_min,
                         SweepAll);
}

template <typename T,
          typename IdxT         = int64_t,
          typename BeforeRemapT = int64_t,
          bool SweepAll         = false,
          typename GNbrView     = raft::device_matrix_view<IdxT, IdxT>,
          typename GDistView    = raft::device_matrix_view<T, IdxT>>
void remap_and_merge_subgraphs(raft::resources const& res,
                               raft::device_vector_view<IdxT, IdxT> inverted_indices_d,
                               raft::host_vector_view<IdxT, IdxT> inverted_indices,
                               raft::host_matrix_view<BeforeRemapT, IdxT> indices_for_remap_h,
                               raft::host_matrix_view<IdxT, IdxT> batch_neighbors_h,
                               raft::device_matrix_view<IdxT, IdxT> batch_neighbors_d,
                               raft::device_matrix_view<T, IdxT> batch_distances_d,
                               GNbrView global_neighbors,
                               GDistView global_distances,
                               size_t num_data_in_cluster,
                               size_t k,
                               bool select_min)
{
  // remap indices
#pragma omp parallel for
  for (size_t i = 0; i < num_data_in_cluster; i++) {
    for (size_t j = 0; j < k; j++) {
      size_t local_idx        = indices_for_remap_h(i, j);
      batch_neighbors_h(i, j) = inverted_indices(local_idx);
    }
  }

  raft::copy(
    res,
    raft::make_device_vector_view(inverted_indices_d.data_handle(), num_data_in_cluster),
    raft::make_host_vector_view<const IdxT>(inverted_indices.data_handle(), num_data_in_cluster));

  raft::copy(
    res,
    raft::make_device_vector_view(batch_neighbors_d.data_handle(), num_data_in_cluster * k),
    raft::make_host_vector_view<const IdxT>(batch_neighbors_h.data_handle(),
                                            num_data_in_cluster * k));

  merge_subgraphs<T, IdxT, SweepAll>(res,
                                     k,
                                     num_data_in_cluster,
                                     inverted_indices_d.data_handle(),
                                     global_distances.data_handle(),
                                     batch_distances_d.data_handle(),
                                     global_neighbors.data_handle(),
                                     batch_neighbors_d.data_handle(),
                                     select_min);
}

template <typename T, typename IdxT = int64_t, typename BeforeRemapT = int64_t>
void remap_and_merge_subgraphs(raft::resources const& res,
                               raft::host_vector_view<IdxT, IdxT> inverted_indices,
                               raft::host_matrix_view<BeforeRemapT, IdxT> indices_for_remap_h,
                               raft::host_matrix_view<const T, IdxT> batch_distances_h,
                               raft::host_matrix_view<IdxT, IdxT> global_neighbors,
                               raft::host_matrix_view<T, IdxT> global_distances,
                               size_t num_data_in_cluster,
                               size_t k,
                               bool select_min,
                               std::mutex* row_locks = nullptr,
                               size_t num_row_locks  = 0)
{
#pragma omp parallel for
  for (size_t i = 0; i < num_data_in_cluster; i++) {
    IdxT global_row = inverted_indices(i);

    if (row_locks != nullptr) row_locks[static_cast<size_t>(global_row) % num_row_locks].lock();

    std::vector<raft::KeyValuePair<T, IdxT>> merged;
    merged.reserve(2 * k);
    for (size_t j = 0; j < k; j++) {
      merged.push_back({global_distances(global_row, j), global_neighbors(global_row, j)});
    }
    for (size_t j = 0; j < k; j++) {
      merged.push_back({batch_distances_h(i, j), inverted_indices(indices_for_remap_h(i, j))});
    }

    if (select_min) {
      std::stable_sort(
        merged.begin(), merged.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    } else {
      std::stable_sort(
        merged.begin(), merged.end(), [](const auto& a, const auto& b) { return a.key > b.key; });
    }

    std::unordered_set<IdxT> seen;
    seen.reserve(2 * k);
    size_t out = 0;
    for (size_t m = 0; m < merged.size() && out < k; m++) {
      if (seen.insert(merged[m].value).second) {
        global_distances(global_row, out) = merged[m].key;
        global_neighbors(global_row, out) = merged[m].value;
        out++;
      }
    }

    if (row_locks != nullptr) row_locks[static_cast<size_t>(global_row) % num_row_locks].unlock();
  }
}

}  // namespace cuvs::neighbors::all_neighbors::detail
