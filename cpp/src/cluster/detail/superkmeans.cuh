/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 Leonardo Xavier Kuffo Rivero
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
/*
 * Copyright (c) 2025 Leonardo Xavier Kuffo Rivero
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file thirdparty/LICENSES/LICENSE.superkmeans
 */
#pragma once

#include "../../core/detail/shared_primitives.hpp"
#include "../../neighbors/detail/ann_utils.cuh"
#include "superkmeans_pruned.hpp"

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/core/export.hpp>
#include <raft/core/copy.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/dry_run_resources.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <cuda/memory_resource>
#include <rmm/error.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace cuvs::cluster::kmeans::detail {

template <typename MathT, typename IdxT, typename LabelT>
void reduce_rows_by_key_direct(const raft::resources& handle,
                               const MathT* dataset,
                               const LabelT* labels,
                               MathT* centers,
                               IdxT n_rows,
                               IdxT dim,
                               IdxT n_clusters,
                               bool reset_counters);

extern template CUVS_EXPORT void reduce_rows_by_key_direct<float, int64_t, uint32_t>(
  const raft::resources&, const float*, const uint32_t*, float*, int64_t, int64_t, int64_t, bool);

template <typename MathT, typename IdxT, typename LabelT, typename CounterT>
void finalize_centers_and_sizes(const raft::resources& handle,
                                MathT* centers,
                                CounterT* cluster_sizes,
                                IdxT n_clusters,
                                IdxT dim,
                                const LabelT* labels,
                                IdxT n_rows,
                                bool reset_counters,
                                cuda::mr::device_resource_ref device_memory);

extern template CUVS_EXPORT void finalize_centers_and_sizes<float, int64_t, uint32_t, uint32_t>(
  const raft::resources&,
  float*,
  uint32_t*,
  int64_t,
  int64_t,
  const uint32_t*,
  int64_t,
  bool,
  cuda::mr::device_resource_ref);

template <typename T, typename MathT, typename IdxT, typename LabelT, typename MappingOpT>
void reduce_rows_by_key_mapped(const raft::resources& handle,
                               const T* dataset,
                               const LabelT* labels,
                               MathT* centers,
                               IdxT n_rows,
                               IdxT dim,
                               IdxT n_clusters,
                               bool reset_counters,
                               MappingOpT mapping_op);

extern template CUVS_EXPORT void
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

}  // namespace cuvs::cluster::kmeans::detail

namespace cuvs::cluster::kmeans::detail::superkmeans {

inline void update_nonempty_centroids(raft::resources const& handle,
                                      float* centroids_ptr,
                                      const float* new_centroids_ptr,
                                      const uint32_t* cluster_sizes_ptr,
                                      int64_t n_clusters,
                                      int64_t dim)
{
  if (raft::resource::get_dry_run_flag(handle)) { return; }
  launch_update_nonempty_centroids(centroids_ptr,
                                   new_centroids_ptr,
                                   cluster_sizes_ptr,
                                   n_clusters,
                                   dim,
                                   raft::resource::get_cuda_stream(handle).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** Sum of squared distances of the rows to their assigned centroids. */
template <typename T>
void inertia(const raft::resources& handle,
             raft::device_matrix_view<const T, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<const uint32_t, int64_t> labels,
             raft::host_scalar_view<float> inertia_out)
{
  auto mr = raft::resource::get_workspace_resource_ref(handle);
  auto dist =
    raft::make_device_mdarray<float, int64_t>(handle, mr, raft::make_extents<int64_t>(X.extent(0)));
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  pruned_distance_to_assigned<T>(handle,
                                 X.data_handle(),
                                 X.extent(0),
                                 centroids.data_handle(),
                                 X.extent(1),
                                 labels.data_handle(),
                                 dist.data_handle());
  auto sum = raft::make_device_mdarray<float, int64_t>(handle, mr, raft::make_extents<int64_t>());
  if (!raft::resource::get_dry_run_flag(handle)) {
    launch_sum_f32_to_scalar(dist.data_handle(), dist.size(), sum.data_handle(), stream);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  raft::copy(handle, inertia_out, raft::make_const_mdspan(sum.view()));
}

template <typename T>
void validate(const cuvs::cluster::kmeans::experimental::superkmeans_params& params,
              raft::device_matrix_view<const T, int64_t> X,
              raft::device_matrix_view<const float, int64_t> centroids,
              std::optional<raft::device_vector_view<uint32_t, int64_t>> labels)
{
  RAFT_EXPECTS(params.metric == cuvs::distance::DistanceType::L2Expanded,
               "SuperKMeans supports only the L2Expanded metric");
  const auto dim = X.extent(1);
  RAFT_EXPECTS(centroids.extent(0) > 256, "SuperKMeans needs more than 256 clusters");
  RAFT_EXPECTS(dim > 1024, "SuperKMeans needs more than 1024 dimensions");
  RAFT_EXPECTS(centroids.extent(1) == dim,
               "Number of features in dataset and centroids are different");
  RAFT_EXPECTS(!labels.has_value() || labels->extent(0) == X.extent(0),
               "Number of rows in dataset and labels are different");
  RAFT_EXPECTS(X.extent(0) >= centroids.extent(0),
               "SuperKMeans needs at least as many rows as clusters");
  RAFT_EXPECTS(params.n_iters > 0, "SuperKMeans needs at least one iteration");
  RAFT_EXPECTS(dim % (kPrunedAlignment / sizeof(T)) == 0,
               "SuperKMeans pruning needs row strides divisible by 16 bytes");
  const auto aligned = [](const void* ptr) {
    return reinterpret_cast<uintptr_t>(ptr) % kPrunedAlignment == 0;
  };
  RAFT_EXPECTS(aligned(X.data_handle()) && aligned(centroids.data_handle()),
               "SuperKMeans pruning needs 16-byte-aligned dataset and centroid pointers");
  RAFT_EXPECTS(pruned_is_available(dim),
               "SuperKMeans pruning kernel is unavailable on this build or device");
}

template <typename T>
void predict(const raft::resources& handle,
             const cuvs::cluster::kmeans::experimental::superkmeans_params& params,
             raft::device_matrix_view<const T, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels)
{
  RAFT_EXPECTS(params.metric == cuvs::distance::DistanceType::L2Expanded,
               "SuperKMeans supports only the L2Expanded metric");
  cuvs::cluster::kmeans::balanced_params assign_params;
  assign_params.metric = params.metric;
  cuvs::cluster::kmeans::predict(handle, assign_params, X, centroids, labels);
}

template <typename T>
class pruned_assignment {
  using FilterT                   = half;
  static constexpr bool kCopyRows = !std::is_same_v<T, FilterT>;

 public:
  pruned_assignment(const raft::resources& handle,
                    raft::device_matrix_view<const T, int64_t> X,
                    int64_t n_clusters)
    : pruned_assignment(handle, X, n_clusters, select_batch_size(handle, X, n_clusters))
  {
  }

  pruned_assignment(const raft::resources& handle,
                    raft::device_matrix_view<const T, int64_t> X,
                    int64_t n_clusters,
                    int64_t row_batch_size)
    : handle_(handle),
      X_(X),
      n_rows_(X.extent(0)),
      dim_(X.extent(1)),
      n_clusters_(n_clusters),
      filter_dim_(kCopyRows ? kPrunedFilterCopyDim : dim_),
      row_norms_(raft::make_device_mdarray<float, int64_t>(
        handle,
        raft::resource::get_workspace_resource_ref(handle),
        raft::make_extents<int64_t>(n_rows_))),
      centroid_norms_(raft::make_device_mdarray<float, int64_t>(
        handle,
        raft::resource::get_workspace_resource_ref(handle),
        raft::make_extents<int64_t>(n_clusters))),
      filter_centroids_(raft::make_device_mdarray<FilterT, int64_t>(
        handle,
        raft::resource::get_workspace_resource_ref(handle),
        raft::make_extents<int64_t>(n_clusters, filter_dim_))),
      row_batch_size_(row_batch_size),
      workspace_(raft::make_device_mdarray<char, int64_t>(
        handle,
        raft::resource::get_workspace_resource_ref(handle),
        raft::make_extents<int64_t>(pruned_workspace_size<T>(n_rows_, row_batch_size_))))
  {
    pruned_squared_norms_half<T>(handle, X.data_handle(), n_rows_, dim_, row_norms_.data_handle());
  }

  void assign(raft::device_matrix_view<const float, int64_t> centroids,
              raft::device_vector_view<uint32_t, int64_t> labels)
  {
    if (!raft::resource::get_dry_run_flag(handle_)) {
      launch_copy_centroid_prefix_to_half(centroids.data_handle(),
                                          filter_centroids_.data_handle(),
                                          n_clusters_,
                                          dim_,
                                          filter_dim_,
                                          kCopyRows,
                                          raft::resource::get_cuda_stream(handle_).get());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    pruned_squared_norms_half<FilterT>(handle_,
                                       filter_centroids_.data_handle(),
                                       n_clusters_,
                                       filter_dim_,
                                       centroid_norms_.data_handle());
    const T* kernel_centroids = nullptr;
    if constexpr (kCopyRows) {
      kernel_centroids = centroids.data_handle();
    } else {
      kernel_centroids = filter_centroids_.data_handle();
    }
    pruned_assign_top_1_nn<T>(handle_,
                              labels.data_handle(),
                              X_.data_handle(),
                              kernel_centroids,
                              filter_centroids_.data_handle(),
                              row_norms_.data_handle(),
                              centroid_norms_.data_handle(),
                              n_rows_,
                              n_clusters_,
                              dim_,
                              row_batch_size_,
                              workspace_.data_handle(),
                              workspace_.size());
  }

 private:
  static auto select_batch_size(const raft::resources& handle,
                                raft::device_matrix_view<const T, int64_t> X,
                                int64_t n_clusters) -> int64_t
  {
    constexpr int64_t initial_batch_size = 512 * 1024;
    static_assert(initial_batch_size <= kPrunedMaxPairRows,
                  "Initial SuperKMeans row batch is too large for packed pair IDs");

    const auto n_rows      = X.extent(0);
    int64_t rows_per_group = 1;
    if (const auto tile_m = pruned_filter_tile_m(); tile_m > 0) {
      const auto& device = raft::resource::get_device_properties(handle);
      rows_per_group     = int64_t{2} * device.multiProcessorCount * tile_m;
    }
    const auto aligned_batch_size = raft::round_down_safe(initial_batch_size, rows_per_group);
    const auto batch_size =
      std::min(n_rows, aligned_batch_size > 0 ? aligned_batch_size : initial_batch_size);
    const auto budget = std::min<std::size_t>(
      (raft::resource::get_workspace_free_bytes(handle) / 10) * 8, std::size_t{1} << 29);
    const auto fits = [&](int64_t candidate_size) {
      try {
        const auto stats =
          raft::util::dry_run_execute(handle, [&](const raft::resources& dry_handle) {
            pruned_assignment candidate(dry_handle, X, n_clusters, candidate_size);
          });
        return stats.device_workspace <= budget;
      } catch (const rmm::bad_alloc&) {
        return false;
      }
    };

    if (fits(batch_size)) { return batch_size; }

    constexpr int64_t alignment = kPrunedAlignment / sizeof(float);
    int64_t lo                  = 0;
    int64_t hi                  = (batch_size - 1) / alignment;
    while (lo < hi) {
      const auto blocks = lo + (hi - lo + 1) / 2;
      if (fits(blocks * alignment)) {
        lo = blocks;
      } else {
        hi = blocks - 1;
      }
    }
    RAFT_EXPECTS(lo > 0, "Insufficient workspace for SuperKMeans pruned assignment");

    const auto fitting_rows = lo * alignment;
    const auto wave_rows    = raft::round_down_safe(fitting_rows, rows_per_group);
    return wave_rows > 0 ? wave_rows : fitting_rows;
  }

  const raft::resources& handle_;
  raft::device_matrix_view<const T, int64_t> X_;
  int64_t n_rows_, dim_, n_clusters_, filter_dim_;
  raft::device_vector<float, int64_t> row_norms_, centroid_norms_;
  raft::device_matrix<FilterT, int64_t> filter_centroids_;
  int64_t row_batch_size_;
  raft::device_vector<char, int64_t> workspace_;
};

template <typename T>
void fit(const raft::resources& handle,
         const cuvs::cluster::kmeans::experimental::superkmeans_params& params,
         raft::device_matrix_view<const T, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::device_vector_view<uint32_t, int64_t>> labels,
         std::optional<raft::host_scalar_view<float>> inertia_out)
{
  const int64_t n_rows     = X.extent(0);
  const int64_t dim        = X.extent(1);
  const int64_t n_clusters = centroids.extent(0);
  validate(params, X, raft::make_const_mdspan(centroids), labels);

  auto mr         = raft::resource::get_workspace_resource_ref(handle);
  auto stream     = raft::resource::get_cuda_stream(handle);
  auto mapping_op = cuvs::spatial::knn::detail::utils::mapping<float>{};

  raft::random::RngState random_state(params.rng_state.seed);
  if constexpr (std::is_same_v<T, float>) {
    cuvs::core::detail::sample_rows(handle, random_state, X, centroids);
  } else {
    auto start = raft::make_device_mdarray<T, int64_t>(
      handle, mr, raft::make_extents<int64_t>(n_clusters, dim));
    cuvs::core::detail::sample_rows(handle, random_state, X, start.view());
    if (!raft::resource::get_dry_run_flag(handle)) {
      launch_cast_half_to_float(
        start.data_handle(), centroids.data_handle(), n_clusters * dim, stream.get());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  }

  auto assigned =
    raft::make_device_mdarray<uint32_t, int64_t>(handle, mr, raft::make_extents<int64_t>(n_rows));
  auto sizes = raft::make_device_mdarray<uint32_t, int64_t>(
    handle, mr, raft::make_extents<int64_t>(n_clusters));
  auto means = raft::make_device_mdarray<float, int64_t>(
    handle, mr, raft::make_extents<int64_t>(n_clusters, dim));

  std::optional<pruned_assignment<T>> pruned_assign;
  if (params.n_iters > 1) { pruned_assign.emplace(handle, X, n_clusters); }

  for (uint32_t iter = 0; iter < params.n_iters; iter++) {
    if (iter > 0) {
      pruned_assign->assign(raft::make_const_mdspan(centroids), assigned.view());
    } else {
      predict(handle, params, X, raft::make_const_mdspan(centroids), assigned.view());
    }
    if constexpr (std::is_same_v<T, float>) {
      cuvs::cluster::kmeans::detail::reduce_rows_by_key_direct<float, int64_t, uint32_t>(
        handle,
        X.data_handle(),
        assigned.data_handle(),
        means.data_handle(),
        n_rows,
        dim,
        n_clusters,
        true);
    } else {
      cuvs::cluster::kmeans::detail::
        reduce_rows_by_key_mapped<T, float, int64_t, uint32_t, decltype(mapping_op)>(
          handle,
          X.data_handle(),
          assigned.data_handle(),
          means.data_handle(),
          n_rows,
          dim,
          n_clusters,
          true,
          mapping_op);
    }
    cuvs::cluster::kmeans::detail::finalize_centers_and_sizes<float, int64_t, uint32_t, uint32_t>(
      handle,
      means.data_handle(),
      sizes.data_handle(),
      n_clusters,
      dim,
      assigned.data_handle(),
      n_rows,
      true,
      raft::resource::get_workspace_resource_ref(handle));
    update_nonempty_centroids(
      handle, centroids.data_handle(), means.data_handle(), sizes.data_handle(), n_clusters, dim);
  }

  if (labels.has_value() || inertia_out.has_value()) {
    predict(handle, params, X, raft::make_const_mdspan(centroids), assigned.view());
    if (inertia_out.has_value()) {
      inertia(handle,
              X,
              raft::make_const_mdspan(centroids),
              raft::make_const_mdspan(assigned.view()),
              *inertia_out);
    }
    if (labels.has_value()) {
      raft::copy(handle, *labels, raft::make_const_mdspan(assigned.view()));
    }
  }
}

}  // namespace cuvs::cluster::kmeans::detail::superkmeans
