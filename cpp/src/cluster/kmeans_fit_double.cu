/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define CUVS_KMEANS_FIT_INST_DOUBLE

#include "kmeans.cuh"
#include "kmeans_impl.cuh"

#include <raft/core/resource/comms.hpp>
#include <raft/core/resource/multi_gpu.hpp>
#include <raft/core/resources.hpp>

#include <optional>
#include <vector>

namespace cuvs::cluster::kmeans {

#ifdef CUVS_BUILD_MG_ALGOS
namespace mg::detail {
template <typename DataT, typename IndexT>
void batched_fit_omp(const raft::resources& clique,
                     const cuvs::cluster::kmeans::params& params,
                     raft::host_matrix_view<const DataT, IndexT> X,
                     std::optional<raft::host_vector_view<const DataT, IndexT>> sample_weight,
                     raft::device_matrix_view<DataT, IndexT> centroids,
                     raft::host_scalar_view<DataT> inertia,
                     raft::host_scalar_view<IndexT> n_iter);
}  // namespace mg::detail
#endif

#define INSTANTIATE_FIT(DataT, IndexT)                                          \
  template void fit<DataT, IndexT>(                                             \
    raft::resources const& handle,                                              \
    const kmeans::params& params,                                               \
    raft::device_matrix_view<const DataT, IndexT> X,                            \
    std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weight, \
    raft::device_matrix_view<DataT, IndexT> centroids,                          \
    raft::host_scalar_view<DataT> inertia,                                      \
    raft::host_scalar_view<IndexT> n_iter);

INSTANTIATE_FIT(double, int)
INSTANTIATE_FIT(double, int64_t)

#undef INSTANTIATE_FIT

void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::device_matrix_view<const double, int> X,
         std::optional<raft::device_vector_view<const double, int>> sample_weight,
         raft::device_matrix_view<double, int> centroids,
         raft::host_scalar_view<double> inertia,
         raft::host_scalar_view<int> n_iter)
{
#ifdef CUVS_BUILD_MG_ALGOS
  if (raft::resource::is_multi_gpu(handle) || raft::resource::comms_initialized(handle)) {
    std::vector<raft::device_matrix_view<const double, int>> X_parts{X};
    std::optional<std::vector<raft::device_vector_view<const double, int>>> sw_parts;
    if (sample_weight.has_value()) {
      sw_parts = std::vector<raft::device_vector_view<const double, int>>{*sample_weight};
    }
    cuvs::cluster::kmeans::fit(handle, params, X_parts, sw_parts, centroids, inertia, n_iter);
    return;
  }
#endif
  cuvs::cluster::kmeans::fit<double, int>(
    handle, params, X, sample_weight, centroids, inertia, n_iter);
}

void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::device_matrix_view<const double, int64_t> X,
         std::optional<raft::device_vector_view<const double, int64_t>> sample_weight,
         raft::device_matrix_view<double, int64_t> centroids,
         raft::host_scalar_view<double> inertia,
         raft::host_scalar_view<int64_t> n_iter)
{
#ifdef CUVS_BUILD_MG_ALGOS
  if (raft::resource::is_multi_gpu(handle) || raft::resource::comms_initialized(handle)) {
    std::vector<raft::device_matrix_view<const double, int64_t>> X_parts{X};
    std::optional<std::vector<raft::device_vector_view<const double, int64_t>>> sw_parts;
    if (sample_weight.has_value()) {
      sw_parts = std::vector<raft::device_vector_view<const double, int64_t>>{*sample_weight};
    }
    cuvs::cluster::kmeans::fit(handle, params, X_parts, sw_parts, centroids, inertia, n_iter);
    return;
  }
#endif
  cuvs::cluster::kmeans::fit<double, int64_t>(
    handle, params, X, sample_weight, centroids, inertia, n_iter);
}

void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::host_matrix_view<const double, int64_t> X,
         std::optional<raft::host_vector_view<const double, int64_t>> sample_weight,
         raft::device_matrix_view<double, int64_t> centroids,
         raft::host_scalar_view<double> inertia,
         raft::host_scalar_view<int64_t> n_iter)
{
#ifdef CUVS_BUILD_MG_ALGOS
  if (raft::resource::is_multi_gpu(handle)) {
    cuvs::cluster::kmeans::mg::detail::batched_fit_omp<double, int64_t>(
      handle, params, X, sample_weight, centroids, inertia, n_iter);
    return;
  }
  if (raft::resource::comms_initialized(handle)) {
    std::vector<raft::host_matrix_view<const double, int64_t>> X_parts{X};
    std::optional<std::vector<raft::host_vector_view<const double, int64_t>>> sw_parts;
    if (sample_weight.has_value()) {
      sw_parts = std::vector<raft::host_vector_view<const double, int64_t>>{*sample_weight};
    }
    cuvs::cluster::kmeans::fit(handle, params, X_parts, sw_parts, centroids, inertia, n_iter);
    return;
  }
#endif
  cuvs::cluster::kmeans::detail::fit<double, int64_t>(
    handle, params, X, sample_weight, centroids, inertia, n_iter);
}

namespace detail {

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

}  // namespace detail

}  // namespace cuvs::cluster::kmeans
