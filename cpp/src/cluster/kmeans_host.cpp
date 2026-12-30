/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// clang-format off
#define CUVS_KMEANS_BALANCED_COMMON_INST
#define CUVS_KMEANS_BALANCED_PREDICT_FLOAT_INST
#define CUVS_KMEANS_BALANCED_PREDICT_HALF_INST
#define CUVS_KMEANS_BALANCED_FIT_HALF_INST
#define CUVS_KMEANS_BALANCED_FIT_INT8_INST
#define CUVS_KMEANS_BALANCED_FIT_UINT8_INST
// clang-format on

#include "detail/kmeans_auto_find_k.cuh"
#include "kmeans.cuh"
#include "kmeans_impl.cuh"
#include "kmeans_impl_fit_predict.cuh"
#include <optional>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/comms.hpp>
#include <raft/core/resource/multi_gpu.hpp>
#include <raft/core/resources.hpp>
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

INSTANTIATE_FIT(float, int)
INSTANTIATE_FIT(float, int64_t)

#undef INSTANTIATE_FIT

void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::device_matrix_view<const float, int> X,
         std::optional<raft::device_vector_view<const float, int>> sample_weight,
         raft::device_matrix_view<float, int> centroids,
         raft::host_scalar_view<float> inertia,
         raft::host_scalar_view<int> n_iter)
{
#ifdef CUVS_BUILD_MG_ALGOS
  if (raft::resource::is_multi_gpu(handle) || raft::resource::comms_initialized(handle)) {
    std::vector<raft::device_matrix_view<const float, int>> X_parts{X};
    std::optional<std::vector<raft::device_vector_view<const float, int>>> sw_parts;
    if (sample_weight.has_value()) {
      sw_parts = std::vector<raft::device_vector_view<const float, int>>{*sample_weight};
    }
    cuvs::cluster::kmeans::fit(handle, params, X_parts, sw_parts, centroids, inertia, n_iter);
    return;
  }
#endif
  cuvs::cluster::kmeans::fit<float, int>(
    handle, params, X, sample_weight, centroids, inertia, n_iter);
}

void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::device_matrix_view<const float, int64_t> X,
         std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
         raft::device_matrix_view<float, int64_t> centroids,
         raft::host_scalar_view<float> inertia,
         raft::host_scalar_view<int64_t> n_iter)
{
#ifdef CUVS_BUILD_MG_ALGOS
  if (raft::resource::is_multi_gpu(handle) || raft::resource::comms_initialized(handle)) {
    std::vector<raft::device_matrix_view<const float, int64_t>> X_parts{X};
    std::optional<std::vector<raft::device_vector_view<const float, int64_t>>> sw_parts;
    if (sample_weight.has_value()) {
      sw_parts = std::vector<raft::device_vector_view<const float, int64_t>>{*sample_weight};
    }
    cuvs::cluster::kmeans::fit(handle, params, X_parts, sw_parts, centroids, inertia, n_iter);
    return;
  }
#endif
  cuvs::cluster::kmeans::fit<float, int64_t>(
    handle, params, X, sample_weight, centroids, inertia, n_iter);
}

void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::host_matrix_view<const float, int64_t> X,
         std::optional<raft::host_vector_view<const float, int64_t>> sample_weight,
         raft::device_matrix_view<float, int64_t> centroids,
         raft::host_scalar_view<float> inertia,
         raft::host_scalar_view<int64_t> n_iter)
{
#ifdef CUVS_BUILD_MG_ALGOS
  if (raft::resource::is_multi_gpu(handle)) {
    cuvs::cluster::kmeans::mg::detail::batched_fit_omp<float, int64_t>(
      handle, params, X, sample_weight, centroids, inertia, n_iter);
    return;
  }
  if (raft::resource::comms_initialized(handle)) {
    std::vector<raft::host_matrix_view<const float, int64_t>> X_parts{X};
    std::optional<std::vector<raft::host_vector_view<const float, int64_t>>> sw_parts;
    if (sample_weight.has_value()) {
      sw_parts = std::vector<raft::host_vector_view<const float, int64_t>>{*sample_weight};
    }
    cuvs::cluster::kmeans::fit(handle, params, X_parts, sw_parts, centroids, inertia, n_iter);
    return;
  }
#endif
  cuvs::cluster::kmeans::detail::fit<float, int64_t>(
    handle, params, X, sample_weight, centroids, inertia, n_iter);
}

}  // namespace cuvs::cluster::kmeans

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

namespace cuvs::cluster::kmeans {

void fit_predict(raft::resources const& handle,
                 const kmeans::params& params,
                 raft::device_matrix_view<const float, int> X,
                 std::optional<raft::device_vector_view<const float, int>> sample_weight,
                 std::optional<raft::device_matrix_view<float, int>> centroids,
                 raft::device_vector_view<int, int> labels,
                 raft::host_scalar_view<float> inertia,
                 raft::host_scalar_view<int> n_iter)

{
  cuvs::cluster::kmeans::fit_predict<float, int>(
    handle, params, X, sample_weight, centroids, labels, inertia, n_iter);
}

void fit_predict(raft::resources const& handle,
                 const kmeans::params& params,
                 raft::device_matrix_view<const float, int64_t> X,
                 std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
                 std::optional<raft::device_matrix_view<float, int64_t>> centroids,
                 raft::device_vector_view<int64_t, int64_t> labels,
                 raft::host_scalar_view<float> inertia,
                 raft::host_scalar_view<int64_t> n_iter)

{
  cuvs::cluster::kmeans::fit_predict<float, int64_t>(
    handle, params, X, sample_weight, centroids, labels, inertia, n_iter);
}
}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans {

void fit_predict(raft::resources const& handle,
                 const kmeans::params& params,
                 raft::device_matrix_view<const double, int> X,
                 std::optional<raft::device_vector_view<const double, int>> sample_weight,
                 std::optional<raft::device_matrix_view<double, int>> centroids,
                 raft::device_vector_view<int, int> labels,
                 raft::host_scalar_view<double> inertia,
                 raft::host_scalar_view<int> n_iter)

{
  cuvs::cluster::kmeans::fit_predict<double, int>(
    handle, params, X, sample_weight, centroids, labels, inertia, n_iter);
}

void fit_predict(raft::resources const& handle,
                 const kmeans::params& params,
                 raft::device_matrix_view<const double, int64_t> X,
                 std::optional<raft::device_vector_view<const double, int64_t>> sample_weight,
                 std::optional<raft::device_matrix_view<double, int64_t>> centroids,
                 raft::device_vector_view<int64_t, int64_t> labels,
                 raft::host_scalar_view<double> inertia,
                 raft::host_scalar_view<int64_t> n_iter)

{
  cuvs::cluster::kmeans::fit_predict<double, int64_t>(
    handle, params, X, sample_weight, centroids, labels, inertia, n_iter);
}
}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans {

#define INSTANTIATE_PREDICT(DataT, IndexT)                                      \
  template void predict<DataT, IndexT>(                                         \
    raft::resources const& handle,                                              \
    const kmeans::params& params,                                               \
    raft::device_matrix_view<const DataT, IndexT> X,                            \
    std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weight, \
    raft::device_matrix_view<const DataT, IndexT> centroids,                    \
    raft::device_vector_view<IndexT, IndexT> labels,                            \
    bool normalize_weight,                                                      \
    raft::host_scalar_view<DataT> inertia);

INSTANTIATE_PREDICT(float, int)
INSTANTIATE_PREDICT(float, int64_t)

#undef INSTANTIATE_PREDICT

void predict(raft::resources const& handle,
             const kmeans::params& params,
             raft::device_matrix_view<const float, int> X,
             std::optional<raft::device_vector_view<const float, int>> sample_weight,
             raft::device_matrix_view<const float, int> centroids,
             raft::device_vector_view<int, int> labels,
             bool normalize_weight,
             raft::host_scalar_view<float> inertia)

{
  cuvs::cluster::kmeans::predict<float, int>(
    handle, params, X, sample_weight, centroids, labels, normalize_weight, inertia);
}

void predict(raft::resources const& handle,
             const kmeans::params& params,
             raft::device_matrix_view<const float, int64_t> X,
             std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<int64_t, int64_t> labels,
             bool normalize_weight,
             raft::host_scalar_view<float> inertia)

{
  cuvs::cluster::kmeans::predict<float, int64_t>(
    handle, params, X, sample_weight, centroids, labels, normalize_weight, inertia);
}
}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans {

#define INSTANTIATE_PREDICT(DataT, IndexT)                                      \
  template void predict<DataT, IndexT>(                                         \
    raft::resources const& handle,                                              \
    const kmeans::params& params,                                               \
    raft::device_matrix_view<const DataT, IndexT> X,                            \
    std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weight, \
    raft::device_matrix_view<const DataT, IndexT> centroids,                    \
    raft::device_vector_view<IndexT, IndexT> labels,                            \
    bool normalize_weight,                                                      \
    raft::host_scalar_view<DataT> inertia);

INSTANTIATE_PREDICT(double, int)
INSTANTIATE_PREDICT(double, int64_t)

#undef INSTANTIATE_PREDICT

void predict(raft::resources const& handle,
             const kmeans::params& params,
             raft::device_matrix_view<const double, int> X,
             std::optional<raft::device_vector_view<const double, int>> sample_weight,
             raft::device_matrix_view<const double, int> centroids,
             raft::device_vector_view<int, int> labels,
             bool normalize_weight,
             raft::host_scalar_view<double> inertia)

{
  cuvs::cluster::kmeans::predict<double, int>(
    handle, params, X, sample_weight, centroids, labels, normalize_weight, inertia);
}

void predict(raft::resources const& handle,
             const kmeans::params& params,
             raft::device_matrix_view<const double, int64_t> X,
             std::optional<raft::device_vector_view<const double, int64_t>> sample_weight,
             raft::device_matrix_view<const double, int64_t> centroids,
             raft::device_vector_view<int64_t, int64_t> labels,
             bool normalize_weight,
             raft::host_scalar_view<double> inertia)

{
  cuvs::cluster::kmeans::predict<double, int64_t>(
    handle, params, X, sample_weight, centroids, labels, normalize_weight, inertia);
}
}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans::helpers {

void find_k(raft::resources const& handle,
            raft::device_matrix_view<const float, int> X,
            raft::host_scalar_view<int> best_k,
            raft::host_scalar_view<float> inertia,
            raft::host_scalar_view<int> n_iter,
            int kmax,
            int kmin,
            int maxiter,
            float tol)
{
  cuvs::cluster::kmeans::detail::find_k<int, float>(
    handle, X, best_k, inertia, n_iter, kmax, kmin, maxiter, tol);
}
}  // namespace cuvs::cluster::kmeans::helpers

namespace cuvs::cluster::kmeans::detail {
namespace {
template <typename DataT, typename IndexT>
void kmeans_cluster_cost_host(
  raft::resources const& handle,
  raft::device_matrix_view<const DataT, IndexT> X,
  raft::device_matrix_view<const DataT, IndexT> centroids,
  raft::host_scalar_view<DataT> cost,
  std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weight = std::nullopt)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("kmeans::cluster_cost");
  auto stream      = raft::resource::get_cuda_stream(handle);
  auto n_clusters  = centroids.extent(0);
  auto n_samples   = X.extent(0);
  auto device_cost = raft::make_device_scalar<DataT>(handle, DataT(0));

  rmm::device_uvector<char> workspace(static_cast<size_t>(n_samples) * sizeof(IndexT), stream);
  auto x_norms              = raft::make_device_vector<DataT, IndexT>(handle, n_samples);
  auto min_cluster_distance = raft::make_device_vector<DataT, IndexT>(handle, n_samples);
  rmm::device_uvector<DataT> l2_norm_or_distance_buffer(0, stream);

  compute_row_l2_norms<DataT, IndexT>(handle, X, x_norms.view());

  if constexpr (std::is_same_v<IndexT, int>) {
    std::optional<raft::device_vector_view<const DataT, int64_t>> sw_i64 = std::nullopt;
    if (sample_weight.has_value()) {
      sw_i64 = raft::make_device_vector_view<const DataT, int64_t>(
        sample_weight->data_handle(), static_cast<int64_t>(sample_weight->extent(0)));
    }
    cluster_cost<DataT, int64_t>(
      handle,
      raft::make_device_matrix_view<const DataT, int64_t>(
        X.data_handle(), static_cast<int64_t>(n_samples), static_cast<int64_t>(X.extent(1))),
      raft::make_device_matrix_view<const DataT, int64_t>(
        centroids.data_handle(),
        static_cast<int64_t>(n_clusters),
        static_cast<int64_t>(centroids.extent(1))),
      device_cost.view(),
      raft::make_device_vector_view<const DataT, int64_t>(x_norms.data_handle(),
                                                          static_cast<int64_t>(n_samples)),
      raft::make_device_vector_view<DataT, int64_t>(min_cluster_distance.data_handle(),
                                                    static_cast<int64_t>(n_samples)),
      l2_norm_or_distance_buffer,
      workspace,
      static_cast<int>(n_samples),
      static_cast<int>(n_clusters),
      sw_i64,
      std::nullopt);
  } else {
    cluster_cost<DataT, int64_t>(handle,
                                 X,
                                 centroids,
                                 device_cost.view(),
                                 raft::make_const_mdspan(x_norms.view()),
                                 min_cluster_distance.view(),
                                 l2_norm_or_distance_buffer,
                                 workspace,
                                 static_cast<int>(n_samples),
                                 static_cast<int>(n_clusters),
                                 sample_weight,
                                 std::nullopt);
  }

  raft::copy(handle, cost, raft::make_const_mdspan(device_cost.view()));
  raft::resource::sync_stream(handle);
}
}  // namespace
}  // namespace cuvs::cluster::kmeans::detail

#include "detail/superkmeans.cuh"
#include <cuvs/cluster/kmeans.hpp>
#include <raft/core/resources.hpp>

namespace cuvs::cluster::kmeans {

void transform(raft::resources const& handle,
               const kmeans::params& params,
               raft::device_matrix_view<const float, int> X,
               raft::device_matrix_view<const float, int> centroids,
               raft::device_matrix_view<float, int> X_new)
{
  detail::kmeans_transform<float, int>(handle, params, X, centroids, X_new);
}

}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans {

void transform(raft::resources const& handle,
               const kmeans::params& params,
               raft::device_matrix_view<const double, int> X,
               raft::device_matrix_view<const double, int> centroids,
               raft::device_matrix_view<double, int> X_new)
{
  detail::kmeans_transform<double, int>(handle, params, X, centroids, X_new);
}

}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans {

void cluster_cost(const raft::resources& handle,
                  raft::device_matrix_view<const float, int> X,
                  raft::device_matrix_view<const float, int> centroids,
                  raft::host_scalar_view<float> cost,
                  std::optional<raft::device_vector_view<const float, int>> sample_weight)
{
  detail::kmeans_cluster_cost_host<float, int>(handle, X, centroids, cost, sample_weight);
}

void cluster_cost(const raft::resources& handle,
                  raft::device_matrix_view<const double, int> X,
                  raft::device_matrix_view<const double, int> centroids,
                  raft::host_scalar_view<double> cost,
                  std::optional<raft::device_vector_view<const double, int>> sample_weight)
{
  detail::kmeans_cluster_cost_host<double, int>(handle, X, centroids, cost, sample_weight);
}

void cluster_cost(const raft::resources& handle,
                  raft::device_matrix_view<const float, int64_t> X,
                  raft::device_matrix_view<const float, int64_t> centroids,
                  raft::host_scalar_view<float> cost,
                  std::optional<raft::device_vector_view<const float, int64_t>> sample_weight)
{
  detail::kmeans_cluster_cost_host<float, int64_t>(handle, X, centroids, cost, sample_weight);
}

void cluster_cost(const raft::resources& handle,
                  raft::device_matrix_view<const double, int64_t> X,
                  raft::device_matrix_view<const double, int64_t> centroids,
                  raft::host_scalar_view<double> cost,
                  std::optional<raft::device_vector_view<const double, int64_t>> sample_weight)
{
  detail::kmeans_cluster_cost_host<double, int64_t>(handle, X, centroids, cost, sample_weight);
}

}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans::experimental {

void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
         raft::device_matrix_view<const float, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia)
{
  detail::superkmeans::fit<float>(handle, params, X, centroids, std::nullopt, inertia);
}

void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
         raft::device_matrix_view<const half, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia)
{
  detail::superkmeans::fit<half>(handle, params, X, centroids, std::nullopt, inertia);
}

void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
             raft::device_matrix_view<const float, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels)
{
  detail::superkmeans::predict<float>(handle, params, X, centroids, labels);
}

void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
             raft::device_matrix_view<const half, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels)
{
  detail::superkmeans::predict<half>(handle, params, X, centroids, labels);
}

void fit_predict(const raft::resources& handle,
                 cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
                 raft::device_matrix_view<const float, int64_t> X,
                 raft::device_matrix_view<float, int64_t> centroids,
                 raft::device_vector_view<uint32_t, int64_t> labels,
                 std::optional<raft::host_scalar_view<float>> inertia)
{
  detail::superkmeans::fit<float>(handle, params, X, centroids, labels, inertia);
}

void fit_predict(const raft::resources& handle,
                 cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
                 raft::device_matrix_view<const half, int64_t> X,
                 raft::device_matrix_view<float, int64_t> centroids,
                 raft::device_vector_view<uint32_t, int64_t> labels,
                 std::optional<raft::host_scalar_view<float>> inertia)
{
  detail::superkmeans::fit<half>(handle, params, X, centroids, labels, inertia);
}

}  // namespace cuvs::cluster::kmeans::experimental

// clang-format off

#include "kmeans_balanced.cuh"
#include "kmeans_balanced_build_clusters_impl.cuh"
#include "detail/kmeans_balanced_host_helpers.hpp"
#include "../neighbors/detail/ann_utils.cuh"
#include <raft/core/resources.hpp>
#include "kmeans_balanced_impl_fit_predict.cuh"
#include <raft/core/error.hpp>
#include <limits>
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
  cuda::mr::device_resource_ref,
  rmm::device_uvector<char>&);
template CUVS_EXPORT void finalize_centers_and_sizes<float, int64_t, uint32_t, uint32_t>(
  const raft::resources&,
  float*,
  uint32_t*,
  int64_t,
  int64_t,
  const uint32_t*,
  int64_t,
  bool,
  cuda::mr::device_resource_ref,
  rmm::device_uvector<char>&);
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

namespace cuvs::cluster::kmeans::detail {

void predict_balanced_float_u32(const raft::resources& handle,
                                cuvs::cluster::kmeans::balanced_params const& params,
                                raft::device_matrix_view<const float, int64_t> X,
                                raft::device_matrix_view<const float, int64_t> centroids,
                                raft::device_vector_view<uint32_t, int64_t> labels)
{
  cuvs::cluster::kmeans_balanced::predict(
    handle, params, X, centroids, labels, cuvs::spatial::knn::detail::utils::mapping<float>{});
}

}  // namespace cuvs::cluster::kmeans::detail

namespace cuvs::cluster::kmeans_balanced::helpers {

template void build_clusters<float,
                             float,
                             int64_t,
                             uint32_t,
                             uint32_t,
                             cuvs::spatial::knn::detail::utils::mapping<float>>(
  const raft::resources& handle,
  const cuvs::cluster::kmeans::balanced_params& params,
  raft::device_matrix_view<const float, int64_t> X,
  raft::device_matrix_view<float, int64_t> centroids,
  raft::device_vector_view<uint32_t, int64_t> labels,
  raft::device_vector_view<uint32_t, int64_t> cluster_sizes,
  cuvs::spatial::knn::detail::utils::mapping<float> mapping_op,
  std::optional<raft::device_vector_view<const float>> X_norm);

}  // namespace cuvs::cluster::kmeans_balanced::helpers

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

namespace cuvs::cluster::kmeans::detail {

void predict_balanced_half_u32(const raft::resources& handle,
                               cuvs::cluster::kmeans::balanced_params const& params,
                               raft::device_matrix_view<const half, int64_t> X,
                               raft::device_matrix_view<const float, int64_t> centroids,
                               raft::device_vector_view<uint32_t, int64_t> labels)
{
  cuvs::cluster::kmeans_balanced::predict(
    handle, params, X, centroids, labels, cuvs::spatial::knn::detail::utils::mapping<float>{});
}

}  // namespace cuvs::cluster::kmeans::detail

namespace cuvs::cluster::kmeans::detail {

template CUVS_EXPORT void compute_row_l2_norm_half<int64_t, raft::identity_op>(
  const raft::resources&, const half*, float*, int64_t, int64_t, raft::identity_op);
template CUVS_EXPORT void compute_row_l2_norm_half<int64_t, raft::sqrt_op>(
  const raft::resources&, const half*, float*, int64_t, int64_t, raft::sqrt_op);
template CUVS_EXPORT bool predict_core_half<int64_t, uint32_t>(
  const raft::resources&,
  const cuvs::cluster::kmeans::balanced_params&,
  const float*,
  int64_t,
  int64_t,
  const half*,
  int64_t,
  uint32_t*,
  float*,
  predict_core_half_workspace&);

}  // namespace cuvs::cluster::kmeans::detail

namespace cuvs::cluster::kmeans {

void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::balanced_params const& params,
         raft::device_matrix_view<const int8_t, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia)
{
  cuvs::cluster::kmeans_balanced::fit(
    handle, params, X, centroids, cuvs::spatial::knn::detail::utils::mapping<float>{}, inertia);
}

namespace detail {

template CUVS_EXPORT void
reduce_rows_by_key_mapped<int8_t,
                          float,
                          int64_t,
                          uint32_t,
                          cuvs::spatial::knn::detail::utils::mapping<float>>(
  const raft::resources&,
  const int8_t*,
  const uint32_t*,
  float*,
  int64_t,
  int64_t,
  int64_t,
  bool,
  cuvs::spatial::knn::detail::utils::mapping<float>);

}  // namespace detail

}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans::detail {

void predict_balanced_int8_u32(const raft::resources& handle,
                               cuvs::cluster::kmeans::balanced_params const& params,
                               raft::device_matrix_view<const int8_t, int64_t> X,
                               raft::device_matrix_view<const float, int64_t> centroids,
                               raft::device_vector_view<uint32_t, int64_t> labels)
{
  cuvs::cluster::kmeans_balanced::predict(
    handle, params, X, centroids, labels, cuvs::spatial::knn::detail::utils::mapping<float>{});
}

}  // namespace cuvs::cluster::kmeans::detail

namespace cuvs::cluster::kmeans {

void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::balanced_params const& params,
         raft::device_matrix_view<const uint8_t, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia)
{
  cuvs::cluster::kmeans_balanced::fit(
    handle, params, X, centroids, cuvs::spatial::knn::detail::utils::mapping<float>{}, inertia);
}

namespace detail {

template CUVS_EXPORT void
reduce_rows_by_key_mapped<uint8_t,
                          float,
                          int64_t,
                          uint32_t,
                          cuvs::spatial::knn::detail::utils::mapping<float>>(
  const raft::resources&,
  const uint8_t*,
  const uint32_t*,
  float*,
  int64_t,
  int64_t,
  int64_t,
  bool,
  cuvs::spatial::knn::detail::utils::mapping<float>);

template CUVS_EXPORT void reduce_rows_by_key_packed_binary<float, int64_t, uint32_t>(
  const raft::resources&, const uint8_t*, const uint32_t*, float*, int64_t, int64_t, int64_t, bool);

}  // namespace detail

}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans::detail {

void predict_balanced_uint8_u32(const raft::resources& handle,
                                cuvs::cluster::kmeans::balanced_params const& params,
                                raft::device_matrix_view<const uint8_t, int64_t> X,
                                raft::device_matrix_view<const float, int64_t> centroids,
                                raft::device_vector_view<uint32_t, int64_t> labels)
{
  cuvs::cluster::kmeans_balanced::predict(
    handle, params, X, centroids, labels, cuvs::spatial::knn::detail::utils::mapping<float>{});
}

}  // namespace cuvs::cluster::kmeans::detail

namespace cuvs::cluster::kmeans {

void fit_predict(const raft::resources& handle,
                 cuvs::cluster::kmeans::balanced_params const& params,
                 raft::device_matrix_view<const float, int64_t> X,
                 raft::device_matrix_view<float, int64_t> centroids,
                 raft::device_vector_view<uint32_t, int64_t> labels)
{
  cuvs::cluster::kmeans_balanced::fit_predict(handle, params, X, centroids, labels);
}
}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans {

void fit_predict(const raft::resources& handle,
                 cuvs::cluster::kmeans::balanced_params const& params,
                 raft::device_matrix_view<const int8_t, int64_t> X,
                 raft::device_matrix_view<float, int64_t> centroids,
                 raft::device_vector_view<uint32_t, int64_t> labels)
{
  cuvs::cluster::kmeans_balanced::fit_predict(handle, params, X, centroids, labels);
}

void fit_predict(const raft::resources& handle,
                 cuvs::cluster::kmeans::balanced_params const& params,
                 raft::device_matrix_view<const int8_t, int64_t> X,
                 raft::device_matrix_view<float, int64_t> centroids,
                 raft::device_vector_view<int, int64_t> labels)
{
  cuvs::cluster::kmeans_balanced::fit_predict(handle, params, X, centroids, labels);
}
}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans {

void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const float, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels)
{
  detail::predict_balanced_float_u32(handle, params, X, centroids, labels);
}

void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const float, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<int, int64_t> labels)
{
  RAFT_EXPECTS(centroids.extent(0) <= std::numeric_limits<int>::max(),
               "Number of clusters exceeds int label range");
  auto labels_u32 = raft::make_device_vector_view<uint32_t, int64_t>(
    reinterpret_cast<uint32_t*>(labels.data_handle()), labels.extent(0));
  detail::predict_balanced_float_u32(handle, params, X, centroids, labels_u32);
}

namespace detail {

template <>
CUVS_EXPORT std::enable_if_t<std::is_floating_point_v<float>> predict_core<float, int64_t, int>(
  const raft::resources& handle,
  const cuvs::cluster::kmeans::balanced_params& params,
  const float* centers,
  int64_t n_clusters,
  int64_t dim,
  const float* dataset,
  const float* dataset_norm,
  int64_t n_rows,
  int* labels,
  predict_core_workspace<float>& ws)
{
  RAFT_EXPECTS(n_clusters <= std::numeric_limits<int>::max(),
               "Number of clusters exceeds int label range");
  predict_core<float, int64_t, uint32_t>(handle,
                                         params,
                                         centers,
                                         n_clusters,
                                         dim,
                                         dataset,
                                         dataset_norm,
                                         n_rows,
                                         reinterpret_cast<uint32_t*>(labels),
                                         ws);
}

}  // namespace detail

}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans {

void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const half, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels)
{
  detail::predict_balanced_half_u32(handle, params, X, centroids, labels);
}

}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans {

void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const int8_t, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels)
{
  detail::predict_balanced_int8_u32(handle, params, X, centroids, labels);
}

void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const int8_t, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<int, int64_t> labels)
{
  RAFT_EXPECTS(centroids.extent(0) <= std::numeric_limits<int>::max(),
               "Number of clusters exceeds int label range");
  auto labels_u32 = raft::make_device_vector_view<uint32_t, int64_t>(
    reinterpret_cast<uint32_t*>(labels.data_handle()), labels.extent(0));
  detail::predict_balanced_int8_u32(handle, params, X, centroids, labels_u32);
}

}  // namespace cuvs::cluster::kmeans

namespace cuvs::cluster::kmeans {

void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const uint8_t, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels)
{
  detail::predict_balanced_uint8_u32(handle, params, X, centroids, labels);
}

}  // namespace cuvs::cluster::kmeans
