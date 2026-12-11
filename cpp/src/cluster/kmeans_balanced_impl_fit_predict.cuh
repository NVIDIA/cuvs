/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "kmeans_balanced.cuh"

namespace cuvs::cluster::kmeans_balanced {

template <typename DataT, typename MathT, typename IndexT, typename LabelT>
void fit_predict(const raft::resources& handle,
                 cuvs::cluster::kmeans::balanced_params const& params,
                 raft::device_matrix_view<const DataT, IndexT> X,
                 raft::device_matrix_view<MathT, IndexT> centroids,
                 raft::device_vector_view<LabelT, IndexT> labels,
                 std::optional<raft::host_scalar_view<MathT>> inertia              = std::nullopt,
                 cuvs::neighbors::ivf_flat::index<float, int64_t>* hierarchy_index = nullptr)
{
  auto centroids_const = raft::make_device_matrix_view<const MathT, IndexT>(
    centroids.data_handle(), centroids.extent(0), centroids.extent(1));
  cuvs::cluster::kmeans_balanced::fit(handle,
                                      params,
                                      X,
                                      centroids,
                                      cuvs::spatial::knn::detail::utils::mapping<MathT>{},
                                      inertia,
                                      hierarchy_index);
  cuvs::cluster::kmeans::predict(handle, params, X, centroids_const, labels);
}

}  // namespace cuvs::cluster::kmeans_balanced
