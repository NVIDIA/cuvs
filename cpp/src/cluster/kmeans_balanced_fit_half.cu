/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// clang-format off
#define CUVS_KMEANS_BALANCED_FIT_HALF_INST

#include "kmeans_balanced.cuh"
#include "../neighbors/detail/ann_utils.cuh"
#include <raft/core/resources.hpp>
// clang-format on

namespace cuvs::cluster::kmeans {

void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::balanced_params const& params,
         raft::device_matrix_view<const half, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia)
{
  cuvs::cluster::kmeans_balanced::fit(
    handle, params, X, centroids, cuvs::spatial::knn::detail::utils::mapping<float>{}, inertia);
}

namespace detail {

template CUVS_EXPORT void
reduce_rows_by_key_mapped<half,
                          float,
                          int64_t,
                          uint32_t,
                          cuvs::spatial::knn::detail::utils::mapping<float>>(
  const raft::resources&,
  const half*,
  const uint32_t*,
  float*,
  int64_t,
  int64_t,
  int64_t,
  bool,
  cuvs::spatial::knn::detail::utils::mapping<float>);

}  // namespace detail

}  // namespace cuvs::cluster::kmeans
