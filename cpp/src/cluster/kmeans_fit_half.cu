/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "detail/kmeans.cuh"

#include <raft/core/resource/comms.hpp>
#include <raft/core/resource/multi_gpu.hpp>

#include <limits>

namespace cuvs::cluster::kmeans {
namespace {
template <typename IndexT>
void fit_fp16(raft::resources const& handle,
              const params& configuration,
              raft::device_matrix_view<const half, IndexT> input,
              std::optional<raft::device_vector_view<const float, IndexT>> weights,
              raft::device_matrix_view<float, IndexT> centroids,
              raft::host_scalar_view<float> inertia,
              raft::host_scalar_view<IndexT> iterations)
{
  RAFT_EXPECTS(!raft::resource::is_multi_gpu(handle) && !raft::resource::comms_initialized(handle),
               "FP16 standard KMeans currently supports single-GPU resources only");
  RAFT_EXPECTS(!configuration.use_ann_for_assignment,
               "FP16 KMeans does not support ANN assignment");
  RAFT_EXPECTS(input.extent(0) > 0 && input.extent(1) > 0 && input.data_handle() != nullptr,
               "FP16 KMeans requires nonempty device input");
  RAFT_EXPECTS(input.extent(0) <= std::numeric_limits<IndexT>::max() / input.extent(1) &&
                 centroids.extent(0) <= std::numeric_limits<IndexT>::max() / input.extent(1),
               "FP16 KMeans storage span exceeds the selected index type; use int64 indices");
  detail::kmeans_fit<float, IndexT>(
    handle, configuration, input, weights, centroids, inertia, iterations);
}
}  // namespace

void fit(raft::resources const& handle,
         const params& configuration,
         raft::device_matrix_view<const half, int> input,
         std::optional<raft::device_vector_view<const float, int>> weights,
         raft::device_matrix_view<float, int> centroids,
         raft::host_scalar_view<float> inertia,
         raft::host_scalar_view<int> iterations)
{
  fit_fp16(handle, configuration, input, weights, centroids, inertia, iterations);
}

void fit(raft::resources const& handle,
         const params& configuration,
         raft::device_matrix_view<const half, int64_t> input,
         std::optional<raft::device_vector_view<const float, int64_t>> weights,
         raft::device_matrix_view<float, int64_t> centroids,
         raft::host_scalar_view<float> inertia,
         raft::host_scalar_view<int64_t> iterations)
{
  fit_fp16(handle, configuration, input, weights, centroids, inertia, iterations);
}
}  // namespace cuvs::cluster::kmeans
