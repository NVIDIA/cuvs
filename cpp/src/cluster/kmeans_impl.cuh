/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "kmeans.cuh"

#include <raft/core/resource/comms.hpp>
#include <raft/core/resource/multi_gpu.hpp>

namespace cuvs::cluster::kmeans {

// Single-GPU k-means fit core. Multi-GPU dispatch (based on the resources
// attached to `handle`) is handled by the public `fit` wrappers in
// kmeans_fit_*.cu before this is reached.
template <typename DataT, typename IndexT>
void fit(raft::resources const& handle,
         const kmeans::params& params,
         raft::device_matrix_view<const DataT, IndexT> X,
         std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weight,
         raft::device_matrix_view<DataT, IndexT> centroids,
         raft::host_scalar_view<DataT> inertia,
         raft::host_scalar_view<IndexT> n_iter)
{
  cuvs::cluster::kmeans::detail::kmeans_fit<DataT, IndexT>(
    handle, params, X, sample_weight, centroids, inertia, n_iter);
}

// Single-GPU k-means fit of int8 / uint8 rows. FP16 centroids run the nearest-centroid search in
// FP16, FP32 centroids in FP32.
template <typename InputT, typename CentroidT>
void fit_byte_input(raft::resources const& handle,
                    const kmeans::params& params,
                    raft::device_matrix_view<const InputT, int64_t> X,
                    std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
                    raft::device_matrix_view<CentroidT, int64_t> centroids,
                    raft::host_scalar_view<float> inertia,
                    raft::host_scalar_view<int64_t> n_iter)
{
  RAFT_EXPECTS(!raft::resource::is_multi_gpu(handle) && !raft::resource::comms_initialized(handle),
               "int8 / uint8 KMeans currently supports single-GPU resources only");
  RAFT_EXPECTS(!params.use_ann_for_assignment,
               "int8 / uint8 KMeans does not support ANN assignment");
  RAFT_EXPECTS(X.extent(0) > 0 && X.extent(1) > 0 && X.data_handle() != nullptr,
               "int8 / uint8 KMeans requires nonempty device input");
  cuvs::cluster::kmeans::detail::kmeans_fit<float, int64_t>(
    handle, params, X, sample_weight, centroids, inertia, n_iter);
}

template <typename DataT, typename IndexT>
void predict(raft::resources const& handle,
             const kmeans::params& params,
             raft::device_matrix_view<const DataT, IndexT> X,
             std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weight,
             raft::device_matrix_view<const DataT, IndexT> centroids,
             raft::device_vector_view<IndexT, IndexT> labels,
             bool normalize_weight,
             raft::host_scalar_view<DataT> inertia)
{
  cuvs::cluster::kmeans::detail::kmeans_predict<DataT, IndexT>(
    handle, params, X, sample_weight, centroids, labels, normalize_weight, inertia);
}

}  // namespace cuvs::cluster::kmeans
