/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// clang-format off
#define CUVS_KMEANS_BALANCED_COMMON_INST

#include "kmeans_balanced.cuh"
#include "../neighbors/detail/ann_utils.cuh"
#include <raft/core/resources.hpp>
// clang-format on

namespace cuvs::cluster::kmeans {

void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::balanced_params const& params,
         raft::device_matrix_view<const float, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia)
{
  cuvs::cluster::kmeans_balanced::fit(
    handle, params, X, centroids, cuvs::spatial::knn::detail::utils::mapping<float>{}, inertia);
}

namespace detail {

template CUVS_EXPORT std::enable_if_t<std::is_floating_point_v<float>>
predict_core<float, int64_t, uint32_t>(const raft::resources&,
                                       const cuvs::cluster::kmeans::balanced_params&,
                                       const float*,
                                       int64_t,
                                       int64_t,
                                       const float*,
                                       const float*,
                                       int64_t,
                                       uint32_t*,
                                       cuda::mr::device_resource_ref,
                                       predict_core_workspace<float>&);
template CUVS_EXPORT void reduce_rows_by_key_direct<float, int64_t, uint32_t>(
  const raft::resources&, const float*, const uint32_t*, float*, int64_t, int64_t, int64_t, bool);
template CUVS_EXPORT void scale_centers_by_sizes<float, int64_t, unsigned long long int>(
  const raft::resources&, float*, const unsigned long long int*, int64_t, int64_t);
template CUVS_EXPORT void scale_centers_by_sizes<float, int64_t, uint32_t>(
  const raft::resources&, float*, const uint32_t*, int64_t, int64_t);
template CUVS_EXPORT void
finalize_centers_and_sizes<float, int64_t, uint32_t, unsigned long long int>(
  const raft::resources&,
  float*,
  unsigned long long int*,
  int64_t,
  int64_t,
  const uint32_t*,
  int64_t,
  bool,
  cuda::mr::device_resource_ref);
template CUVS_EXPORT void finalize_centers_and_sizes<float, int64_t, uint32_t, uint32_t>(
  const raft::resources&,
  float*,
  uint32_t*,
  int64_t,
  int64_t,
  const uint32_t*,
  int64_t,
  bool,
  cuda::mr::device_resource_ref);
template CUVS_EXPORT void compute_row_l2_norm<float, int64_t, raft::identity_op>(
  const raft::resources&, const float*, float*, int64_t, int64_t, raft::identity_op);
template CUVS_EXPORT void compute_row_l2_norm<float, int64_t, raft::sqrt_op>(
  const raft::resources&, const float*, float*, int64_t, int64_t, raft::sqrt_op);
template CUVS_EXPORT void normalize_centers<float, int64_t>(const raft::resources&,
                                                            float*,
                                                            int64_t,
                                                            int64_t);
template CUVS_EXPORT void init_modulo_labels<uint32_t, int64_t>(const raft::resources&,
                                                                uint32_t*,
                                                                int64_t,
                                                                int64_t);
template CUVS_EXPORT void group_row_ids_by_label<int64_t, uint32_t>(const raft::resources&,
                                                                    const uint32_t*,
                                                                    int64_t*,
                                                                    int64_t,
                                                                    int64_t,
                                                                    cuda::mr::device_resource_ref);
template CUVS_EXPORT void gather_or_fill_norms<float, int64_t>(
  const raft::resources&, const float*, const int64_t*, float*, int64_t, int64_t, bool);

}  // namespace detail

}  // namespace cuvs::cluster::kmeans
