/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "registers.hpp"
#include "registers_eps_kernels.hpp"
#include <limits>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_uvector.hpp>

namespace cuvs::neighbors::ball_cover::detail {

template <typename value_idx>
value_idx cub_reduce_scalar(
  const value_idx* d_in, int n_items, bool maximum, value_idx init, cudaStream_t stream)
{
  rmm::device_uvector<value_idx> d_out(1, stream);
  size_t temp_bytes = 0;
  RAFT_CUDA_TRY(reduce_degrees(nullptr, temp_bytes, d_in, d_out.data(), n_items, maximum, stream));
  rmm::device_uvector<std::byte> temp(temp_bytes, stream);
  RAFT_CUDA_TRY(
    reduce_degrees(temp.data(), temp_bytes, d_in, d_out.data(), n_items, maximum, stream));
  value_idx h_out = init;
  RAFT_CUDA_TRY(
    cudaMemcpyAsync(&h_out, d_out.data(), sizeof(value_idx), cudaMemcpyDeviceToHost, stream));
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  return h_out;
}

template <typename value_idx>
void cub_exclusive_sum(const value_idx* d_in, value_idx* d_out, int n_items, cudaStream_t stream)
{
  size_t temp_bytes = 0;
  RAFT_CUDA_TRY(scan_degrees(nullptr, temp_bytes, d_in, d_out, n_items, stream));
  rmm::device_uvector<std::byte> temp(temp_bytes, stream);
  RAFT_CUDA_TRY(scan_degrees(temp.data(), temp_bytes, d_in, d_out, n_items, stream));
}

template <typename value_idx, typename value_t, typename dist_func>
void rbc_eps_pass(raft::resources const& handle,
                  const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                  const value_t* query,
                  const int64_t n_query_rows,
                  value_t eps,
                  const value_t* R,
                  dist_func& dfunc,
                  bool* adj,
                  value_idx* vd)
{
  auto stream = raft::resource::get_cuda_stream(handle).get();
  eps_inputs x{index.get_X_reordered().data_handle(),
               query,
               n_query_rows,
               index.n,
               R,
               index.m,
               eps,
               index.n_landmarks,
               index.get_R_indptr().data_handle(),
               index.get_R_1nn_cols().data_handle(),
               index.get_R_1nn_dists().data_handle(),
               index.get_R_radius().data_handle()};
  launch_dense(x, adj, vd, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  if (vd != nullptr) {
    RAFT_EXPECTS(n_query_rows <= std::numeric_limits<int>::max(),
                 "n_query_rows exceeds int max for eps_nn reduction.");
    value_idx sum =
      cub_reduce_scalar(vd, static_cast<int>(n_query_rows), false, value_idx{0}, stream);
    RAFT_CUDA_TRY(
      cudaMemcpyAsync(vd + n_query_rows, &sum, sizeof(value_idx), cudaMemcpyHostToDevice, stream));
  }

  raft::resource::sync_stream(handle);
}

template <typename value_idx, typename value_t, typename dist_func>
void rbc_eps_pass(raft::resources const& handle,
                  const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                  const value_t* query,
                  const int64_t n_query_rows,
                  value_t eps,
                  int64_t* max_k,
                  const value_t* R,
                  dist_func& dfunc,
                  value_idx* adj_ia,
                  value_idx* adj_ja,
                  value_idx* vd)
{
  auto stream = raft::resource::get_cuda_stream(handle).get();
  RAFT_EXPECTS(n_query_rows < std::numeric_limits<int>::max(),
               "n_query_rows exceeds int max for eps_nn scan.");

  eps_inputs x{index.get_X_reordered().data_handle(),
               query,
               n_query_rows,
               index.n,
               R,
               index.m,
               eps,
               index.n_landmarks,
               index.get_R_indptr().data_handle(),
               index.get_R_1nn_cols().data_handle(),
               index.get_R_1nn_dists().data_handle(),
               index.get_R_radius().data_handle()};
  if (max_k == nullptr) {
    if (adj_ja == nullptr) {
      value_idx* vd_ptr = (vd != nullptr) ? vd : adj_ia;
      launch_csr(x, vd_ptr, nullptr, stream);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      cub_exclusive_sum(vd_ptr, adj_ia, static_cast<int>(n_query_rows + 1), stream);
    } else {
      launch_csr(x, adj_ia, adj_ja, stream);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  } else {
    int64_t max_k_in  = *max_k;
    value_idx* vd_ptr = (vd != nullptr) ? vd : adj_ia;

    rmm::device_uvector<value_idx> tmp(n_query_rows * max_k_in,
                                       raft::resource::get_cuda_stream(handle));

    launch_max_k(x, vd_ptr, max_k_in, tmp.data(), stream);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    int64_t actual_max =
      cub_reduce_scalar(vd_ptr, static_cast<int>(n_query_rows), true, value_idx{0}, stream);

    if (actual_max > max_k_in) {
      launch_clamp(vd_ptr, n_query_rows, max_k_in, stream);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }

    cub_exclusive_sum(vd_ptr, adj_ia, static_cast<int>(n_query_rows + 1), stream);

    launch_max_k_copy(n_query_rows, max_k_in, adj_ia, tmp.data(), adj_ja, stream);
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    *max_k = actual_max;
  }

  if (vd != nullptr && (max_k != nullptr || adj_ja == nullptr)) {
    RAFT_CUDA_TRY(cudaMemcpyAsync(vd + n_query_rows,
                                  adj_ia + n_query_rows,
                                  sizeof(value_idx),
                                  cudaMemcpyDeviceToDevice,
                                  stream));
  }

  raft::resource::sync_stream(handle);
}

};  // namespace cuvs::neighbors::ball_cover::detail
