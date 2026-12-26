/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define CUVS_KMEANS_COMMON_INST_DOUBLE

#include "detail/kmeans.cuh"

namespace cuvs::cluster::kmeans::detail {

#define INSTANTIATE_KMEANS_COMMON(DataT, IndexT)                                                   \
  template CUVS_EXPORT void compute_row_l2_norms<DataT, IndexT>(                                   \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<DataT, IndexT>);                                                      \
  template CUVS_EXPORT void                                                                        \
  weightSum<DataT, IndexT, typename raft::device_vector_view<const DataT, IndexT>::accessor_type>( \
    raft::resources const&,                                                                        \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_scalar_view<DataT>,                                                               \
    bool);                                                                                         \
  template CUVS_EXPORT void                                                                        \
  computeClusterCost<DataT*, DataT, raft::identity_op, raft::add_op, IndexT>(                      \
    raft::resources const&,                                                                        \
    DataT*,                                                                                        \
    IndexT,                                                                                        \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>,                                                               \
    raft::identity_op,                                                                             \
    raft::add_op);                                                                                 \
  template CUVS_EXPORT void                                                                        \
  computeClusterCost<DataT, DataT, raft::identity_op, raft::add_op, IndexT>(                       \
    raft::resources const&,                                                                        \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>,                                                               \
    raft::identity_op,                                                                             \
    raft::add_op);                                                                                 \
  template CUVS_EXPORT void weightAndComputeClusterCost<DataT, IndexT>(                            \
    raft::resources const&,                                                                        \
    const MinClusterAndDistanceResult<DataT, IndexT>&,                                             \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    cuvs::distance::DistanceType,                                                                  \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>);                                                              \
  template CUVS_EXPORT void sampleCentroids<DataT, IndexT>(                                        \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    raft::device_vector_view<uint8_t, IndexT>,                                                     \
    SamplingOp<DataT, IndexT>&,                                                                    \
    rmm::device_uvector<DataT>&,                                                                   \
    rmm::device_uvector<char>&);                                                                   \
  template CUVS_EXPORT void shuffleAndGather<DataT, IndexT>(                                       \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    uint32_t,                                                                                      \
    uint64_t);                                                                                     \
  template CUVS_EXPORT void countSamplesInCluster<DataT, IndexT>(                                  \
    raft::resources const&,                                                                        \
    const cuvs::cluster::kmeans::params&,                                                          \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_vector_view<DataT, IndexT>);                                                      \
  template CUVS_EXPORT void finalize_centroids<DataT, IndexT>(                                     \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>);                                                      \
  template CUVS_EXPORT void compute_centroid_shift<DataT, IndexT>(                                 \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_scalar_view<DataT>);                                                              \
  template CUVS_EXPORT void process_batch<DataT, IndexT>(                                          \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    cuvs::distance::DistanceType,                                                                  \
    int,                                                                                           \
    int,                                                                                           \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    std::optional<raft::device_vector_view<const DataT, IndexT>>,                                  \
    rmm::device_uvector<DataT>&,                                                                   \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    raft::device_scalar_view<DataT>,                                                               \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>,                                                               \
    cuvs::distance::detail::Top1nnBackend,                                                         \
    const cuvs::distance::detail::top_1_nn_cagra_index*);                                          \
  template CUVS_EXPORT void cluster_cost<DataT, IndexT>(                                           \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_scalar_view<DataT>,                                                               \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<DataT>&,                                                                   \
    rmm::device_uvector<char>&,                                                                    \
    int,                                                                                           \
    int,                                                                                           \
    std::optional<raft::device_vector_view<const DataT, IndexT>>,                                  \
    std::optional<raft::device_vector_view<const DataT, IndexT>>);                                 \
  template CUVS_EXPORT void kmeansPlusPlus<DataT, IndexT>(                                         \
    raft::resources const&,                                                                        \
    const cuvs::cluster::kmeans::params&,                                                          \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&,                                                                    \
    std::optional<raft::device_vector_view<const DataT, IndexT>>);                                 \
  template CUVS_EXPORT void initScalableKMeansPlusPlus<DataT, IndexT>(                             \
    raft::resources const&,                                                                        \
    const cuvs::cluster::kmeans::params&,                                                          \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&);

INSTANTIATE_KMEANS_COMMON(double, int)
INSTANTIATE_KMEANS_COMMON(double, int64_t)

#undef INSTANTIATE_KMEANS_COMMON

}  // namespace cuvs::cluster::kmeans::detail
