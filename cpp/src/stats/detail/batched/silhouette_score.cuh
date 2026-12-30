/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../silhouette_score.cuh"

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <rmm/device_uvector.hpp>

namespace cuvs {
namespace stats {
namespace batched {
namespace detail {

template <typename value_idx, typename label_idx>
rmm::device_uvector<value_idx> get_cluster_counts(raft::resources const& handle,
                                                  const label_idx* y,
                                                  value_idx& n_rows,
                                                  label_idx& n_labels)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  rmm::device_uvector<value_idx> cluster_counts(n_labels, stream);

  rmm::device_uvector<char> workspace(1, stream);

  cuvs::stats::detail::countLabels(
    y, cluster_counts.data(), n_rows, n_labels, workspace, stream.get());

  return cluster_counts;
}

template <typename value_t, typename value_idx>
rmm::device_uvector<value_t> get_pairwise_distance(raft::resources const& handle,
                                                   const value_t* left_begin,
                                                   const value_t* right_begin,
                                                   value_idx& n_left_rows,
                                                   value_idx& n_right_rows,
                                                   value_idx& n_cols,
                                                   cuvs::distance::DistanceType metric)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<value_t> distances(n_left_rows * n_right_rows, stream);

  cuvs::distance::pairwise_distance(
    handle,
    raft::make_device_matrix_view<const value_t, int64_t>(left_begin, n_left_rows, n_cols),
    raft::make_device_matrix_view<const value_t, int64_t>(right_begin, n_right_rows, n_cols),
    raft::make_device_matrix_view<value_t, int64_t>(distances.data(), n_left_rows, n_right_rows),
    metric);

  return distances;
}

template <typename value_t, typename value_idx, typename label_idx>
value_t silhouette_score(
  raft::resources const& handle,
  const value_t* X,
  value_idx n_rows,
  value_idx n_cols,
  const label_idx* y,
  label_idx n_labels,
  value_t* scores,
  value_idx chunk,
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Unexpanded)
{
  RAFT_EXPECTS(n_labels >= 2 && n_labels <= (n_rows - 1),
               "silhouette Score not defined for the given number of labels!");

  rmm::device_uvector<value_idx> cluster_counts = get_cluster_counts(handle, y, n_rows, n_labels);

  auto stream = raft::resource::get_cuda_stream(handle);

  auto b_size = static_cast<size_t>(n_rows) * n_labels;

  value_t *a_ptr, *b_ptr;
  rmm::device_uvector<value_t> a(0, stream);
  rmm::device_uvector<value_t> b(b_size, stream);

  b_ptr = b.data();

  // since a and silhouette score per sample are same size, reusing
  if (scores == nullptr || scores == NULL) {
    a.resize(n_rows, stream);
    a_ptr = a.data();
  } else {
    a_ptr = scores;
  }

  RAFT_CUDA_TRY(cudaMemsetAsync(a_ptr, 0, sizeof(value_t) * n_rows, stream.get()));
  RAFT_CUDA_TRY(cuvs::stats::detail::launch_fill_b(
    b_ptr, y, n_rows, n_labels, cluster_counts.data(), stream.get()));

  raft::resource::wait_stream_pool_on_stream(handle);

  auto n_iters = 0;

  for (value_idx i = 0; i < n_rows; i += chunk) {
    for (value_idx j = 0; j < n_rows; j += chunk) {
      ++n_iters;

      auto chunk_stream = raft::resource::get_next_usable_stream(handle, i + chunk * j);
      raft::resources chunk_handle(handle);
      raft::resource::set_cuda_stream(chunk_handle, chunk_stream);

      const auto* left_begin  = X + (i * n_cols);
      const auto* right_begin = X + (j * n_cols);

      auto n_left_rows  = (i + chunk) < n_rows ? chunk : (n_rows - i);
      auto n_right_rows = (j + chunk) < n_rows ? chunk : (n_rows - j);

      rmm::device_uvector<value_t> distances = get_pairwise_distance(
        chunk_handle, left_begin, right_begin, n_left_rows, n_right_rows, n_cols, metric);

      RAFT_CUDA_TRY(cuvs::stats::detail::launch_chunk(a_ptr,
                                                      b_ptr,
                                                      i,
                                                      j,
                                                      y,
                                                      n_labels,
                                                      cluster_counts.data(),
                                                      distances.data(),
                                                      n_left_rows,
                                                      n_right_rows,
                                                      chunk_stream.get()));
    }
  }

  raft::resource::sync_stream_pool(handle);
  rmm::device_scalar<value_t> sum(stream);
  RAFT_CUDA_TRY(cuvs::stats::detail::launch_scores<value_t>(
    a_ptr, b_ptr, y, nullptr, n_rows, n_labels, sum.data(), stream.get()));
  return sum.value(stream) / n_rows;
}

}  // namespace detail
}  // namespace batched
}  // namespace stats
}  // namespace cuvs
