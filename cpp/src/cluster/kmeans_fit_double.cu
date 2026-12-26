/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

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

}  // namespace cuvs::cluster::kmeans
