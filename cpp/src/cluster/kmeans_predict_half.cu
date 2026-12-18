/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "detail/kmeans.cuh"

namespace cuvs::cluster::kmeans {

void predict(raft::resources const& handle,
             const params& configuration,
             raft::device_matrix_view<const half, int> X,
             std::optional<raft::device_vector_view<const float, int>> sample_weight,
             raft::device_matrix_view<const float, int> centroids,
             raft::device_vector_view<int, int> labels,
             bool normalize_weight,
             raft::host_scalar_view<float> inertia)
{
  detail::kmeans_predict_fp16<int, int>(
    handle, configuration, X, sample_weight, centroids, labels, normalize_weight, inertia);
}

void predict(raft::resources const& handle,
             const params& configuration,
             raft::device_matrix_view<const half, int64_t> X,
             std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<int, int64_t> labels,
             bool normalize_weight,
             raft::host_scalar_view<float> inertia)
{
  detail::kmeans_predict_fp16<int64_t, int>(
    handle, configuration, X, sample_weight, centroids, labels, normalize_weight, inertia);
}

}  // namespace cuvs::cluster::kmeans
