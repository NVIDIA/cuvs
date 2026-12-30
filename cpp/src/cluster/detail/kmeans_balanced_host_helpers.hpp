/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/core/export.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cuda/memory_resource>
#include <cuda_fp16.h>
#include <rmm/device_uvector.hpp>

#include <cstdint>
#include <type_traits>

namespace cuvs::cluster::kmeans::detail {

template <typename MathT>
struct predict_core_workspace;

template <typename MathT, typename IdxT, typename LabelT>
std::enable_if_t<std::is_floating_point_v<MathT>> predict_core(
  const raft::resources& handle,
  const cuvs::cluster::kmeans::balanced_params& params,
  const MathT* centers,
  IdxT n_clusters,
  IdxT dim,
  const MathT* dataset,
  const MathT* dataset_norm,
  IdxT n_rows,
  LabelT* labels,
  cuda::mr::device_resource_ref device_memory,
  predict_core_workspace<MathT>& ws);

extern template CUVS_EXPORT std::enable_if_t<std::is_floating_point_v<float>>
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

void predict_balanced_float_u32(const raft::resources& handle,
                                cuvs::cluster::kmeans::balanced_params const& params,
                                raft::device_matrix_view<const float, int64_t> X,
                                raft::device_matrix_view<const float, int64_t> centroids,
                                raft::device_vector_view<uint32_t, int64_t> labels);

void predict_balanced_half_u32(const raft::resources& handle,
                               cuvs::cluster::kmeans::balanced_params const& params,
                               raft::device_matrix_view<const half, int64_t> X,
                               raft::device_matrix_view<const float, int64_t> centroids,
                               raft::device_vector_view<uint32_t, int64_t> labels);

void predict_balanced_int8_u32(const raft::resources& handle,
                               cuvs::cluster::kmeans::balanced_params const& params,
                               raft::device_matrix_view<const int8_t, int64_t> X,
                               raft::device_matrix_view<const float, int64_t> centroids,
                               raft::device_vector_view<uint32_t, int64_t> labels);

void predict_balanced_uint8_u32(const raft::resources& handle,
                                cuvs::cluster::kmeans::balanced_params const& params,
                                raft::device_matrix_view<const uint8_t, int64_t> X,
                                raft::device_matrix_view<const float, int64_t> centroids,
                                raft::device_vector_view<uint32_t, int64_t> labels);

}  // namespace cuvs::cluster::kmeans::detail
