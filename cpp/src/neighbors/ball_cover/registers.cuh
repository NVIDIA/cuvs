/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "registers.hpp"
#include "registers_kernels.hpp"
#include "registers_types.cuh"  // DistFunc
#include <cuvs/neighbors/ball_cover.hpp>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::neighbors::ball_cover::detail {
template <typename value_idx, typename value_t>
void launch_rbc_low_dim_registers(
  raft::resources const& handle,
  const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
  const value_t* query,
  const int64_t n_query_rows,
  const int64_t k,
  const value_idx* R_knn_inds,
  const value_t* R_knn_dists,
  std::uint32_t* bitset,
  std::uint32_t bitset_size,
  value_idx* inds,
  value_t* dists,
  float weight)
{
  auto stream = raft::resource::get_cuda_stream(handle).get();
  launch_registers(index.get_X_reordered().data_handle(),
                   query,
                   n_query_rows,
                   index.n,
                   k,
                   R_knn_inds,
                   R_knn_dists,
                   index.get_R_radius().data_handle(),
                   bitset,
                   bitset_size,
                   index.get_R_closest_landmark_dists().data_handle(),
                   index.get_R_indptr().data_handle(),
                   index.get_R_1nn_cols().data_handle(),
                   index.get_R_1nn_dists().data_handle(),
                   inds,
                   dists,
                   index.n_landmarks,
                   index.metric,
                   weight,
                   stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename value_idx, typename value_t>
void rbc_low_dim_pass_one(raft::resources const& handle,
                          const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                          const value_t* query,
                          const int64_t n_query_rows,
                          int64_t k,
                          const value_idx* R_knn_inds,
                          const value_t* R_knn_dists,
                          value_idx* inds,
                          value_t* dists,
                          float weight,
                          int dims)
{
  launch_rbc_low_dim_registers<value_idx, value_t>(handle,
                                                   index,
                                                   query,
                                                   n_query_rows,
                                                   k,
                                                   R_knn_inds,
                                                   R_knn_dists,
                                                   nullptr,
                                                   0,
                                                   inds,
                                                   dists,
                                                   weight);
}

template <typename value_idx, typename value_t>
void rbc_low_dim_pass_two(raft::resources const& handle,
                          const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                          const value_t* query,
                          const int64_t n_query_rows,
                          int64_t k,
                          const value_idx* R_knn_inds,
                          const value_t* R_knn_dists,
                          value_idx* inds,
                          value_t* dists,
                          float weight,
                          int dims)
{
  const uint32_t bitset_size = ceil(index.n_landmarks / 32.0);

  rmm::device_uvector<std::uint32_t> bitset(bitset_size * n_query_rows,
                                            raft::resource::get_cuda_stream(handle));

  launch_post_filter(n_query_rows,
                     query,
                     index.n,
                     R_knn_inds,
                     R_knn_dists,
                     index.get_R_radius().data_handle(),
                     index.get_R().data_handle(),
                     index.n_landmarks,
                     bitset_size,
                     k,
                     index.metric,
                     bitset.data(),
                     weight,
                     raft::resource::get_cuda_stream(handle).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  launch_rbc_low_dim_registers<value_idx, value_t>(handle,
                                                   index,
                                                   query,
                                                   n_query_rows,
                                                   k,
                                                   nullptr,
                                                   nullptr,
                                                   bitset.data(),
                                                   bitset_size,
                                                   inds,
                                                   dists,
                                                   weight);
}

};  // namespace cuvs::neighbors::ball_cover::detail
