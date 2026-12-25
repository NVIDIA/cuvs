/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// clang-format off
#define CUVS_KMEANS_BALANCED_PREDICT_FLOAT_INST

#include "kmeans_balanced.cuh"
#include "kmeans_balanced_build_clusters_impl.cuh"
#include "../neighbors/detail/ann_utils.cuh"
#include <raft/core/resources.hpp>
// clang-format on

namespace cuvs::cluster::kmeans {

void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const float, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels)
{
  cuvs::cluster::kmeans_balanced::predict(
    handle, params, X, centroids, labels, cuvs::spatial::knn::detail::utils::mapping<float>{});
}

void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const float, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<int, int64_t> labels)
{
  cuvs::cluster::kmeans_balanced::predict(
    handle, params, X, centroids, labels, cuvs::spatial::knn::detail::utils::mapping<float>{});
}

namespace detail {

template CUVS_EXPORT std::enable_if_t<std::is_floating_point_v<float>>
predict_core<float, int64_t, int>(const raft::resources&,
                                  const cuvs::cluster::kmeans::balanced_params&,
                                  const float*,
                                  int64_t,
                                  int64_t,
                                  const float*,
                                  const float*,
                                  int64_t,
                                  int*,
                                  cuda::mr::device_resource_ref,
                                  predict_core_workspace<float>&);

}  // namespace detail

}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans_balanced::helpers {

#define INSTANTIATE_BUILD_CLUSTERS(DataT, MathT, IndexT, LabelT, CounterT, MappingOpT) \
  template void build_clusters<DataT, MathT, IndexT, LabelT, CounterT, MappingOpT>(    \
    const raft::resources& handle,                                                     \
    const cuvs::cluster::kmeans::balanced_params& params,                              \
    raft::device_matrix_view<const DataT, IndexT> X,                                   \
    raft::device_matrix_view<MathT, IndexT> centroids,                                 \
    raft::device_vector_view<LabelT, IndexT> labels,                                   \
    raft::device_vector_view<CounterT, IndexT> cluster_sizes,                          \
    MappingOpT mapping_op,                                                             \
    std::optional<raft::device_vector_view<const MathT>> X_norm);

// Explicit instantiation for the build_clusters actually used in IVF-PQ build
// Placed here because predict shares similar code paths with build_clusters
INSTANTIATE_BUILD_CLUSTERS(
  float, float, int64_t, uint32_t, uint32_t, cuvs::spatial::knn::detail::utils::mapping<float>)

#undef INSTANTIATE_BUILD_CLUSTERS

}  // namespace cuvs::cluster::kmeans_balanced::helpers
