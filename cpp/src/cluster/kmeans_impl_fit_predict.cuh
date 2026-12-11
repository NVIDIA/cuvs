/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "detail/kmeans.cuh"

#include <cuvs/cluster/kmeans.hpp>

#include <raft/core/device_mdarray.hpp>

namespace cuvs::cluster::kmeans {

template <typename DataT, typename IndexT>
void fit_predict(raft::resources const& handle,
                 const kmeans::params& pams,
                 raft::device_matrix_view<const DataT, IndexT> X,
                 std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weight,
                 std::optional<raft::device_matrix_view<DataT, IndexT>> centroids,
                 raft::device_vector_view<IndexT, IndexT> labels,
                 raft::host_scalar_view<DataT> inertia,
                 raft::host_scalar_view<IndexT> n_iter)
{
  // params::auto_pad_features: pad X once for both fit and predict (each would copy it otherwise).
  const IndexT n_features = X.extent(1);
  const IndexT padded =
    detail::kmeans_padded_features(handle, pams, X.data_handle(), X.extent(0), n_features, false);
  if (padded > 0) {
    RAFT_LOG_DEBUG("KMeans.fit_predict: padding n_features %zu -> %zu",
                   static_cast<size_t>(n_features),
                   static_cast<size_t>(padded));
    auto X_padded = detail::make_padded_copy(handle, X, padded);
    auto centroids_padded =
      raft::make_device_matrix<DataT, IndexT>(handle, pams.n_clusters, padded);
    // When init method is Array, centroids are user-provided and will be read in fit_predict, so
    // copy them to the padded buffer. When init method is not Array, centroids will be initialized
    // in fit_predict, so no need to waste time copying them.
    if (centroids.has_value() && pams.init == kmeans::params::InitMethod::Array) {
      detail::copy_columns(
        handle, raft::make_const_mdspan(centroids.value()), centroids_padded.view());
    }
    // The padded width is a multiple of the row pitch, so neither call pads again.
    fit_predict<DataT, IndexT>(handle,
                               pams,
                               raft::make_const_mdspan(X_padded.view()),
                               sample_weight,
                               centroids_padded.view(),
                               labels,
                               inertia,
                               n_iter);
    if (centroids.has_value()) {
      detail::copy_columns(
        handle, raft::make_const_mdspan(centroids_padded.view()), centroids.value());
    }
    return;
  }

  if (!centroids.has_value()) {
    auto n_features = X.extent(1);
    auto centroids_matrix =
      raft::make_device_matrix<DataT, IndexT>(handle, pams.n_clusters, n_features);
    cuvs::cluster::kmeans::fit(
      handle, pams, X, sample_weight, centroids_matrix.view(), inertia, n_iter);
    cuvs::cluster::kmeans::predict(handle,
                                   pams,
                                   X,
                                   sample_weight,
                                   raft::make_const_mdspan(centroids_matrix.view()),
                                   labels,
                                   true,
                                   inertia);
  } else {
    cuvs::cluster::kmeans::fit(handle, pams, X, sample_weight, centroids.value(), inertia, n_iter);
    cuvs::cluster::kmeans::predict(handle,
                                   pams,
                                   X,
                                   sample_weight,
                                   raft::make_const_mdspan(centroids.value()),
                                   labels,
                                   true,
                                   inertia);
  }
}

}  // namespace cuvs::cluster::kmeans
