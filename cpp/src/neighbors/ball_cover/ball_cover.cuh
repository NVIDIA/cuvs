/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../core/detail/shared_primitives.hpp"
#include "ball_cover_kernels.hpp"
#include "registers.hpp"
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ball_cover.hpp>
#include <cuvs/neighbors/brute_force.hpp>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::neighbors::ball_cover::detail {

template <typename T>
void fill_device_value(T* dst, int64_t n, T val, cudaStream_t stream)
{
  if (n <= 0) { return; }
  launch_fill(dst, n, val, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename value_idx, typename value_t>
void sample_landmarks(raft::resources const& handle,
                      cuvs::neighbors::ball_cover::index<value_idx, value_t>& index)
{
  raft::random::RngState rng_state(12345);
  auto x = index.get_X();
  auto r = index.get_R();
  cuvs::core::detail::sample_rows(
    handle,
    rng_state,
    raft::make_device_matrix_view<const value_t, int64_t>(
      x.data_handle(), x.extent(0), x.extent(1)),
    raft::make_device_matrix_view<value_t, int64_t>(r.data_handle(), r.extent(0), r.extent(1)));
}

template <typename value_idx, typename value_t>
void construct_landmark_1nn(raft::resources const& handle,
                            const value_idx* R_knn_inds_ptr,
                            const value_t* R_knn_dists_ptr,
                            int64_t k,
                            cuvs::neighbors::ball_cover::index<value_idx, value_t>& index)
{
  static_assert(std::is_same_v<value_t, float>, "ball_cover radix sort expects float distances");
  auto stream = raft::resource::get_cuda_stream(handle).get();
  RAFT_EXPECTS(index.m <= std::numeric_limits<int>::max(),
               "index.m exceeds int max for ball_cover landmark sort.");

  rmm::device_uvector<uint64_t> keys_in(index.m, stream);
  rmm::device_uvector<uint64_t> keys_out(index.m, stream);
  rmm::device_uvector<value_idx> cols_in(index.m, stream);

  pack_landmark_keys(
    R_knn_inds_ptr, R_knn_dists_ptr, index.m, k, keys_in.data(), cols_in.data(), stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  // Narrow end_bit to the active landmark id bits above the 32-bit distance key.
  int end_bit    = 32;
  uint64_t max_l = static_cast<uint64_t>(index.n_landmarks);
  while (end_bit < 64 && (uint64_t{1} << (end_bit - 32)) <= max_l) {
    ++end_bit;
  }

  uint64_t* sorted_keys = nullptr;
  size_t temp_bytes     = 0;
  auto sort             = [&](void* temp) {
    RAFT_CUDA_TRY(sort_landmark_keys(temp,
                                     temp_bytes,
                                     keys_in.data(),
                                     keys_out.data(),
                                     cols_in.data(),
                                     index.get_R_1nn_cols().data_handle(),
                                     static_cast<int>(index.m),
                                     end_bit,
                                     sorted_keys,
                                     stream));
  };
  sort(nullptr);
  rmm::device_uvector<std::byte> temp(temp_bytes, stream);
  sort(temp.data());
  unpack_landmarks(sorted_keys,
                   index.m,
                   index.get_R_1nn_dists().data_handle(),
                   index.n_landmarks,
                   index.get_R_indptr().data_handle(),
                   stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  auto x         = index.get_X();
  auto x_reord   = index.get_X_reordered();
  auto r_1nn_col = index.get_R_1nn_cols();
  cuvs::core::detail::gather_rows_device(
    handle,
    raft::make_device_matrix_view<const value_t, int64_t>(
      x.data_handle(), x.extent(0), x.extent(1)),
    raft::make_device_vector_view<const int64_t, int64_t>(r_1nn_col.data_handle(),
                                                          r_1nn_col.size()),
    raft::make_device_matrix_view<value_t, int64_t>(
      x_reord.data_handle(), x_reord.extent(0), x_reord.extent(1)));
}

template <typename value_idx, typename value_t>
void k_closest_landmarks(raft::resources const& handle,
                         const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                         const value_t* query_pts,
                         int64_t n_query_pts,
                         int64_t k,
                         value_idx* R_knn_inds,
                         value_t* R_knn_dists)
{
  raft::device_matrix_view<const value_t, int64_t> inputs = index.get_R();
  auto bf_index_params   = cuvs::neighbors::brute_force::index_params();
  bf_index_params.metric = index.get_metric();
  auto bfknn             = cuvs::neighbors::brute_force::build(handle, bf_index_params, inputs);

  auto bf_search_params = cuvs::neighbors::brute_force::search_params();
  cuvs::neighbors::brute_force::search(
    handle,
    bf_search_params,
    bfknn,
    raft::make_device_matrix_view<const value_t, int64_t>(query_pts, n_query_pts, inputs.extent(1)),
    raft::make_device_matrix_view<value_idx, int64_t>(R_knn_inds, n_query_pts, k),
    raft::make_device_matrix_view<value_t, int64_t>(R_knn_dists, n_query_pts, k));
}

template <typename value_idx, typename value_t>
void compute_landmark_radii(raft::resources const& handle,
                            cuvs::neighbors::ball_cover::index<value_idx, value_t>& index)
{
  auto stream = raft::resource::get_cuda_stream(handle).get();
  landmark_radii(index.get_R_indptr().data_handle(),
                 index.get_R_1nn_dists().data_handle(),
                 index.n_landmarks,
                 index.get_R_radius().data_handle(),
                 stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename value_idx, typename value_t>
void perform_rbc_query(raft::resources const& handle,
                       const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                       const value_t* query,
                       int64_t n_query_pts,
                       int64_t k,
                       const value_idx* R_knn_inds,
                       const value_t* R_knn_dists,
                       value_idx* inds,
                       value_t* dists,
                       float weight                = 1.0,
                       bool perform_post_filtering = true)
{
  auto stream = raft::resource::get_cuda_stream(handle).get();
  fill_device_value(inds, k * n_query_pts, std::numeric_limits<value_idx>::max(), stream);
  fill_device_value(dists, k * n_query_pts, std::numeric_limits<value_t>::max(), stream);

  rbc_low_dim_pass_one<value_idx, value_t>(
    handle, index, query, n_query_pts, k, R_knn_inds, R_knn_dists, inds, dists, weight, index.n);

  if (perform_post_filtering) {
    rbc_low_dim_pass_two<value_idx, value_t>(
      handle, index, query, n_query_pts, k, R_knn_inds, R_knn_dists, inds, dists, weight, index.n);
  }
}

template <typename value_idx, typename value_t, typename dist_func>
void perform_rbc_eps_nn_query(raft::resources const& handle,
                              const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                              const value_t* query,
                              int64_t n_query_pts,
                              value_t eps,
                              const value_t* landmarks,
                              dist_func dfunc,
                              bool* adj,
                              value_idx* vd)
{
  auto stream = raft::resource::get_cuda_stream(handle).get();
  RAFT_CUDA_TRY(
    cudaMemsetAsync(adj, 0, static_cast<size_t>(index.m) * n_query_pts * sizeof(bool), stream));

  raft::resource::sync_stream(handle);

  rbc_eps_pass<value_idx, value_t>(
    handle, index, query, n_query_pts, eps, landmarks, dfunc, adj, vd);

  raft::resource::sync_stream(handle);
}

template <typename value_idx, typename value_t, typename dist_func>
void perform_rbc_eps_nn_query(raft::resources const& handle,
                              const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                              const value_t* query,
                              int64_t n_query_pts,
                              value_t eps,
                              int64_t* max_k,
                              const value_t* landmarks,
                              dist_func dfunc,
                              value_idx* adj_ia,
                              value_idx* adj_ja,
                              value_idx* vd)
{
  rbc_eps_pass<value_idx, value_t>(
    handle, index, query, n_query_pts, eps, max_k, landmarks, dfunc, adj_ia, adj_ja, vd);

  raft::resource::sync_stream(handle);
}

template <typename value_idx = std::int64_t, typename value_t>
void rbc_build_index(raft::resources const& handle,
                     cuvs::neighbors::ball_cover::index<value_idx, value_t>& index)
{
  ASSERT(!index.is_index_trained(), "index cannot be previously trained");

  auto stream = raft::resource::get_cuda_stream(handle).get();
  rmm::device_uvector<value_idx> R_knn_inds(index.m, raft::resource::get_cuda_stream(handle));

  fill_device_value(R_knn_inds.data(), index.m, std::numeric_limits<value_idx>::max(), stream);
  fill_device_value(index.get_R_closest_landmark_dists().data_handle(),
                    index.m,
                    std::numeric_limits<value_t>::max(),
                    stream);

  sample_landmarks<value_idx, value_t>(handle, index);

  int64_t k = 1;
  k_closest_landmarks(handle,
                      index,
                      index.get_X().data_handle(),
                      index.m,
                      k,
                      R_knn_inds.data(),
                      index.get_R_closest_landmark_dists().data_handle());

  construct_landmark_1nn(
    handle, R_knn_inds.data(), index.get_R_closest_landmark_dists().data_handle(), k, index);

  compute_landmark_radii(handle, index);
}

template <typename value_idx = std::int64_t, typename value_t>
void rbc_all_knn_query(raft::resources const& handle,
                       cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                       int64_t k,
                       value_idx* inds,
                       value_t* dists,
                       bool perform_post_filtering = true,
                       float weight                = 1.0)
{
  ASSERT(index.n <= 3, "only 2d and 3d vectors are supported in current implementation");
  ASSERT(index.n_landmarks >= k, "number of landmark samples must be >= k");
  ASSERT(!index.is_index_trained(), "index cannot be previously trained");

  auto stream = raft::resource::get_cuda_stream(handle).get();
  rmm::device_uvector<value_idx> R_knn_inds(k * index.m, raft::resource::get_cuda_stream(handle));
  rmm::device_uvector<value_t> R_knn_dists(k * index.m, raft::resource::get_cuda_stream(handle));

  fill_device_value(R_knn_inds.data(), k * index.m, std::numeric_limits<value_idx>::max(), stream);
  fill_device_value(R_knn_dists.data(), k * index.m, std::numeric_limits<value_t>::max(), stream);

  fill_device_value(inds, k * index.m, std::numeric_limits<value_idx>::max(), stream);
  fill_device_value(dists, k * index.m, std::numeric_limits<value_t>::max(), stream);

  sample_landmarks<value_idx, value_t>(handle, index);

  k_closest_landmarks(
    handle, index, index.get_X().data_handle(), index.m, k, R_knn_inds.data(), R_knn_dists.data());

  construct_landmark_1nn(handle, R_knn_inds.data(), R_knn_dists.data(), k, index);

  compute_landmark_radii(handle, index);

  perform_rbc_query(handle,
                    index,
                    index.get_X().data_handle(),
                    index.m,
                    k,
                    R_knn_inds.data(),
                    R_knn_dists.data(),
                    inds,
                    dists,
                    weight,
                    perform_post_filtering);
}

template <typename value_idx = std::int64_t, typename value_t>
void rbc_knn_query(raft::resources const& handle,
                   const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                   int64_t k,
                   const value_t* query,
                   int64_t n_query_pts,
                   value_idx* inds,
                   value_t* dists,
                   bool perform_post_filtering = true,
                   float weight                = 1.0)
{
  ASSERT(index.n <= 3, "only 2d and 3d vectors are supported in current implementation");
  ASSERT(index.n_landmarks >= k, "number of landmark samples must be >= k");
  ASSERT(index.is_index_trained(), "index must be previously trained");

  auto stream = raft::resource::get_cuda_stream(handle).get();
  rmm::device_uvector<value_idx> R_knn_inds(k * n_query_pts,
                                            raft::resource::get_cuda_stream(handle));
  rmm::device_uvector<value_t> R_knn_dists(k * n_query_pts,
                                           raft::resource::get_cuda_stream(handle));

  fill_device_value(
    R_knn_inds.data(), k * n_query_pts, std::numeric_limits<value_idx>::max(), stream);
  fill_device_value(
    R_knn_dists.data(), k * n_query_pts, std::numeric_limits<value_t>::max(), stream);

  fill_device_value(inds, k * n_query_pts, std::numeric_limits<value_idx>::max(), stream);
  fill_device_value(dists, k * n_query_pts, std::numeric_limits<value_t>::max(), stream);

  k_closest_landmarks(handle, index, query, n_query_pts, k, R_knn_inds.data(), R_knn_dists.data());

  perform_rbc_query(handle,
                    index,
                    query,
                    n_query_pts,
                    k,
                    R_knn_inds.data(),
                    R_knn_dists.data(),
                    inds,
                    dists,
                    weight,
                    perform_post_filtering);
}

template <typename value_idx, typename value_t>
void compute_landmark_dists(raft::resources const& handle,
                            const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                            const value_t* query_pts,
                            int64_t n_query_pts,
                            value_t* R_dists)
{
  RAFT_EXPECTS(std::max<size_t>(index.n_landmarks, n_query_pts) * index.n <
                 static_cast<size_t>(std::numeric_limits<int>::max()),
               "Too large input for pairwise_distance with `int` index.");
  RAFT_EXPECTS(n_query_pts * static_cast<size_t>(index.n_landmarks) <
                 static_cast<size_t>(std::numeric_limits<int>::max()),
               "Too large input for pairwise_distance with `int` index.");
  cuvs::distance::pairwise_distance(handle,
                                    query_pts,
                                    index.get_R().data_handle(),
                                    R_dists,
                                    n_query_pts,
                                    index.n_landmarks,
                                    index.n,
                                    index.get_metric());
}

template <typename value_idx = std::int64_t, typename value_t, typename distance_func>
void rbc_eps_nn_query(raft::resources const& handle,
                      const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                      const value_t eps,
                      const value_t* query,
                      int64_t n_query_pts,
                      bool* adj,
                      value_idx* vd,
                      distance_func dfunc)
{
  ASSERT(index.is_index_trained(), "index must be previously trained");

  perform_rbc_eps_nn_query(
    handle, index, query, n_query_pts, eps, index.get_R().data_handle(), dfunc, adj, vd);
}

template <typename value_idx = std::int64_t, typename value_t, typename distance_func>
void rbc_eps_nn_query(raft::resources const& handle,
                      const cuvs::neighbors::ball_cover::index<value_idx, value_t>& index,
                      const value_t eps,
                      int64_t* max_k,
                      const value_t* query,
                      int64_t n_query_pts,
                      value_idx* adj_ia,
                      value_idx* adj_ja,
                      value_idx* vd,
                      distance_func dfunc)
{
  ASSERT(index.is_index_trained(), "index must be previously trained");

  perform_rbc_eps_nn_query(handle,
                           index,
                           query,
                           n_query_pts,
                           eps,
                           max_k,
                           index.get_R().data_handle(),
                           dfunc,
                           adj_ia,
                           adj_ja,
                           vd);
}

};  // namespace cuvs::neighbors::ball_cover::detail
