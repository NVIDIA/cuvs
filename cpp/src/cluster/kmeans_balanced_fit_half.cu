/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// clang-format off
#include "kmeans_balanced.cuh"
#include "../neighbors/detail/ann_utils.cuh"
#include <raft/core/resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/linalg/unary_op.cuh>
#include <rmm/device_uvector.hpp>
// clang-format on

#include <algorithm>

namespace cuvs::cluster::kmeans {

void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::balanced_params const& params,
         raft::device_matrix_view<const half, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia)
{
  // The balanced fit computes inertia only when the input is already the math type.
  cuvs::cluster::kmeans_balanced::fit(
    handle, params, X, centroids, cuvs::spatial::knn::detail::utils::mapping<float>{});
  if (!inertia.has_value()) { return; }

  // Report the same quantity as the FP32 balanced fit: the cluster cost of the input against
  // the FP32 centroids. Rows are promoted to FP32 one bounded chunk at a time, sized by the
  // balanced k-means memory budget, so the complete dataset is never promoted.
  const int64_t n_rows   = X.extent(0);
  const int64_t dim      = X.extent(1);
  const int64_t max_rows = std::get<0>(detail::calc_minibatch_size<float>(
    handle, centroids.extent(0), n_rows, dim, params.metric, true));
  const int64_t chunk    = std::clamp<int64_t>(max_rows, 1, std::max<int64_t>(n_rows, 1));
  auto stream            = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<float> promoted(
    chunk * dim, stream, raft::resource::get_workspace_resource_ref(handle));
  double total = 0;
  for (int64_t offset = 0; offset < n_rows; offset += chunk) {
    const int64_t rows = std::min(chunk, n_rows - offset);
    raft::linalg::unaryOp(promoted.data(),
                          X.data_handle() + offset * dim,
                          rows * dim,
                          raft::cast_op<float>{},
                          stream.get());
    float chunk_cost = 0;
    cluster_cost(handle,
                 raft::make_device_matrix_view<const float, int64_t>(promoted.data(), rows, dim),
                 raft::make_const_mdspan(centroids),
                 raft::make_host_scalar_view(&chunk_cost));
    total += chunk_cost;
  }
  *inertia->data_handle() = static_cast<float>(total);
}
}  // namespace cuvs::cluster::kmeans
