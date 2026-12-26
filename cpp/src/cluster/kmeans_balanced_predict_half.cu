/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// clang-format off
#define CUVS_KMEANS_BALANCED_PREDICT_HALF_INST

#include "kmeans_balanced.cuh"
#include "../neighbors/detail/ann_utils.cuh"
#include <raft/core/resources.hpp>
// clang-format on

namespace cuvs::cluster::kmeans {

void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const half, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels)
{
  cuvs::cluster::kmeans_balanced::predict(
    handle, params, X, centroids, labels, cuvs::spatial::knn::detail::utils::mapping<float>{});
}

namespace detail {

template CUVS_EXPORT void compute_row_l2_norm_half<int64_t, raft::identity_op>(
  const raft::resources&, const half*, float*, int64_t, int64_t, raft::identity_op);
template CUVS_EXPORT void compute_row_l2_norm_half<int64_t, raft::sqrt_op>(
  const raft::resources&, const half*, float*, int64_t, int64_t, raft::sqrt_op);
template CUVS_EXPORT bool predict_core_half<int64_t, uint32_t>(
  const raft::resources&,
  const cuvs::cluster::kmeans::balanced_params&,
  const float*,
  int64_t,
  int64_t,
  const half*,
  int64_t,
  uint32_t*,
  float*,
  predict_core_half_workspace&);

}  // namespace detail

}  // namespace cuvs::cluster::kmeans
