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

#include "../../distance/pruned_top_1_nn.cuh"
#include "../../neighbors/detail/ann_utils.cuh"
#include "../kmeans_balanced.cuh"

#include <cuvs/cluster/kmeans.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/dry_run_resources.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/map_then_reduce.cuh>
#include <raft/matrix/sample_rows.cuh>
#include <raft/random/rng_state.hpp>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/error.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <type_traits>

namespace cuvs::cluster::kmeans::detail::superkmeans {

namespace pruned_nn = cuvs::distance::detail::pruned_nn;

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
  pruned_nn::distance_to_assigned(handle,
                                  X.data_handle(),
                                  X.extent(0),
                                  centroids.data_handle(),
                                  X.extent(1),
                                  labels.data_handle(),
                                  dist.data_handle());
  auto sum = raft::make_device_mdarray<float, int64_t>(handle, mr, raft::make_extents<int64_t>());
  raft::linalg::mapThenSumReduce(
    sum.data_handle(), dist.size(), raft::identity_op{}, stream, dist.data_handle());
  raft::copy(inertia_out.data_handle(), sum.data_handle(), 1, stream);
}

template <typename T>
void validate(const cuvs::cluster::kmeans::experimental::superkmeans_params& params,
              raft::device_matrix_view<const T, int64_t> X,
              raft::device_matrix_view<const float, int64_t> centroids,
              std::optional<raft::device_vector_view<uint32_t, int64_t>> labels)
{
  RAFT_EXPECTS(params.metric == cuvs::distance::DistanceType::L2Expanded,
               "SuperKMeans supports only the L2Expanded metric");
  const auto n_rows     = X.extent(0);
  const auto n_clusters = centroids.extent(0);
  const auto dim        = X.extent(1);
  RAFT_EXPECTS(!labels.has_value() || labels->extent(0) == n_rows,
               "Number of rows in dataset and labels are different");
  RAFT_EXPECTS(dim > 0 && dim == centroids.extent(1),
               "Dataset and centroids must have the same positive feature count");
  RAFT_EXPECTS(n_clusters > 0, "The number of centroids must be strictly positive");
  constexpr int64_t max_native_index = std::numeric_limits<int>::max();
  RAFT_EXPECTS(n_clusters <= max_native_index && dim <= max_native_index,
               "SuperKMeans assignment requires int32 centroid and feature counts");
  RAFT_EXPECTS(n_rows <= std::numeric_limits<int64_t>::max() / dim,
               "The index type cannot represent all indices for the given dataset");
}

template <typename T>
void validate_fit(const cuvs::cluster::kmeans::experimental::superkmeans_params& params,
                  raft::device_matrix_view<const T, int64_t> X,
                  raft::device_matrix_view<const float, int64_t> centroids,
                  std::optional<raft::device_vector_view<uint32_t, int64_t>> labels)
{
  validate(params, X, centroids, labels);

  const auto dim        = X.extent(1);
  const auto n_clusters = centroids.extent(0);
  RAFT_EXPECTS(n_clusters > 256, "SuperKMeans needs more than 256 clusters");
  RAFT_EXPECTS(dim > 1024, "SuperKMeans needs more than 1024 dimensions");
  RAFT_EXPECTS(X.extent(0) >= n_clusters, "SuperKMeans needs at least as many rows as clusters");
  RAFT_EXPECTS(params.n_iters > 0, "SuperKMeans needs at least one iteration");
  RAFT_EXPECTS(dim % (pruned_nn::kAlignment / sizeof(T)) == 0,
               "SuperKMeans pruning needs row strides divisible by 16 bytes");
  RAFT_EXPECTS(raft::is_aligned(X.data_handle(), pruned_nn::kAlignment) &&
                 raft::is_aligned(centroids.data_handle(), pruned_nn::kAlignment),
               "SuperKMeans pruning needs 16-byte-aligned dataset and centroid pointers");
  RAFT_EXPECTS(cuvs::distance::is_pruned_top_1_nn_available(dim),
               "SuperKMeans pruning kernel is unavailable on this build or device");
}

inline std::size_t assignment_workspace_budget(const raft::resources& handle)
{
  const auto free_bytes = raft::resource::get_workspace_free_bytes(handle);
  return std::min<std::size_t>((free_bytes / 10) * 8, std::size_t{1} << 29);
}

template <typename T>
class full_assignment {
  static constexpr int64_t label_alignment = pruned_nn::kAlignment / sizeof(uint32_t);

 public:
  void assign(raft::device_matrix_view<const float, int64_t> centroids,
              raft::device_vector_view<uint32_t, int64_t> labels)
  {
    raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range(
      "SuperKMeans full assignment(batch_rows=%lld)", static_cast<long long>(row_batch_size_));

    const auto n_rows = X_.extent(0);
    const auto dim    = X_.extent(1);
    const auto stream = raft::resource::get_cuda_stream(handle_);

    // cuTile adds the row norm after selecting the nearest centroid. Only the labels are used here.
    RAFT_CUDA_TRY(
      cudaMemsetAsync(row_norms_.data_handle(), 0, row_batch_size_ * sizeof(float), stream.get()));

    const T* search_centroids;
    const auto n = static_cast<int>(n_clusters_);
    const auto k = static_cast<int>(dim);
    if constexpr (std::is_same_v<T, half>) {
      raft::linalg::map(handle_, half_centroids_.view(), raft::cast_op<half>{}, centroids);
      search_centroids = half_centroids_.data_handle();
      raft::linalg::rowNorm<raft::linalg::L2Norm, true>(
        centroid_norms_.data_handle(), search_centroids, k, n, stream.get());
    } else {
      search_centroids = centroids.data_handle();
      // The distance buffer is idle until assignment starts.
      compute_fp32_tf32_norms(
        handle_,
        centroids,
        raft::make_device_vector_view<float, int64_t>(distances_.data_handle(), n_clusters_),
        centroid_norms_.view());
    }

    for (int64_t offset = 0; offset < n_rows;) {
      const auto count = static_cast<int>(std::min(row_batch_size_, n_rows - offset));
      // cuTile can write a full 16-byte group at the end of a partial output.
      const bool stage_labels = unaligned_labels_ || count % label_alignment != 0;
      auto* output            = labels.data_handle() + offset;
      auto* batch_labels      = stage_labels ? label_scratch_.data_handle() : output;
      cuvs::distance::top_1_nn<T, int>(
        handle_,
        cuvs::distance::Top1nnOutput<int, float>{reinterpret_cast<int*>(batch_labels),
                                                 distances_.data_handle()},
        X_.data_handle() + offset * dim,
        search_centroids,
        row_norms_.data_handle(),
        centroid_norms_.data_handle(),
        count,
        n,
        k,
        {},
        nullptr,
        0,
        false,
        true,
        true,
        cuvs::distance::DistanceType::L2Expanded,
        0.0f,
        cuvs::distance::detail::Top1nnBackend::Cutile);
      if (stage_labels) { raft::copy(output, batch_labels, count, stream); }
      offset += count;
    }
  }

  full_assignment(const raft::resources& handle,
                  raft::device_matrix_view<const T, int64_t> X,
                  int64_t n_clusters,
                  int64_t row_batch_size,
                  bool unaligned_labels = false)
    : handle_(handle),
      X_(X),
      n_clusters_(n_clusters),
      row_batch_size_(row_batch_size),
      unaligned_labels_(unaligned_labels),
      // TODO: Tile full assignment over centroids when the FP16 copy exceeds the workspace budget.
      half_centroids_(raft::make_device_mdarray<half, int64_t>(
        handle,
        raft::resource::get_workspace_resource_ref(handle),
        raft::make_extents<int64_t>(std::is_same_v<T, half> ? n_clusters : 0, X.extent(1)))),
      distances_(raft::make_device_mdarray<float, int64_t>(
        handle,
        raft::resource::get_workspace_resource_ref(handle),
        raft::make_extents<int64_t>(raft::round_up_safe(
          std::is_same_v<T, float> ? std::max(row_batch_size, n_clusters) : row_batch_size,
          label_alignment)))),
      row_norms_(raft::make_device_mdarray<float, int64_t>(
        handle,
        raft::resource::get_workspace_resource_ref(handle),
        raft::make_extents<int64_t>(row_batch_size))),
      centroid_norms_(raft::make_device_mdarray<float, int64_t>(
        handle,
        raft::resource::get_workspace_resource_ref(handle),
        raft::make_extents<int64_t>(n_clusters))),
      label_scratch_(raft::make_device_mdarray<uint32_t, int64_t>(
        handle,
        raft::resource::get_workspace_resource_ref(handle),
        raft::make_extents<int64_t>(unaligned_labels || X.extent(0) % label_alignment != 0
                                      ? raft::round_up_safe(row_batch_size, label_alignment)
                                      : 0)))
  {
  }

  static int64_t select_batch_size(const raft::resources& handle,
                                   raft::device_matrix_view<const T, int64_t> X,
                                   int64_t n_clusters,
                                   bool unaligned_labels = false)
  {
    const auto dim                     = X.extent(1);
    constexpr int64_t aligned_elements = pruned_nn::kAlignment / sizeof(T);
    const auto row_alignment           = aligned_elements / std::gcd(aligned_elements, dim);
    const auto batch_alignment         = std::lcm(row_alignment, label_alignment);
    constexpr int64_t max_rows         = std::numeric_limits<int>::max();
    const auto max_batch_size =
      X.extent(0) <= max_rows ? X.extent(0) : raft::round_down_safe(max_rows, batch_alignment);

    const auto budget = assignment_workspace_budget(handle);
    const auto fits   = [&](int64_t candidate) {
      try {
        const auto stats =
          raft::util::dry_run_execute(handle, [&](const raft::resources& dry_handle) {
            full_assignment scratch(dry_handle, X, n_clusters, candidate, unaligned_labels);
          });
        return stats.device_workspace <= budget;
      } catch (const rmm::bad_alloc&) {
        return false;
      }
    };

    if (fits(max_batch_size)) { return max_batch_size; }

    int64_t lo = 0;
    int64_t hi = (max_batch_size - 1) / batch_alignment;
    while (lo < hi) {
      const auto candidate = lo + (hi - lo + 1) / 2;
      if (fits(candidate * batch_alignment)) {
        lo = candidate;
      } else {
        hi = candidate - 1;
      }
    }
    RAFT_EXPECTS(lo > 0, "Insufficient workspace for SuperKMeans full assignment");
    return lo * batch_alignment;
  }

 private:
  const raft::resources& handle_;
  raft::device_matrix_view<const T, int64_t> X_;
  int64_t n_clusters_, row_batch_size_;
  bool unaligned_labels_;
  raft::device_matrix<half, int64_t> half_centroids_;
  raft::device_vector<float, int64_t> distances_, row_norms_, centroid_norms_;
  raft::device_vector<uint32_t, int64_t> label_scratch_;
};

/** Assign each row to its closest centroid over all dimensions. */
template <typename T>
void predict(const raft::resources& handle,
             const cuvs::cluster::kmeans::experimental::superkmeans_params& params,
             raft::device_matrix_view<const T, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels)
{
  validate(params, X, centroids, labels);
  if (X.extent(0) == 0) { return; }

  const bool unaligned_labels = labels.data_handle() == nullptr ||
                                !raft::is_aligned(labels.data_handle(), pruned_nn::kAlignment);
  const auto n_clusters = centroids.extent(0);
  const auto batch_size =
    full_assignment<T>::select_batch_size(handle, X, n_clusters, unaligned_labels);
  full_assignment<T> assignment(handle, X, n_clusters, batch_size, unaligned_labels);
  assignment.assign(centroids, labels);
}

/**
 * The pruned assignment (cuvs::distance::pruned_top_1_nn) and what it keeps across iterations: the
 * row norms and the workspace. The filter reads FP16 copies of the centroid prefixes and, for
 * float input, FP16 copies of the row prefixes prepared per batch. With half input, the filter
 * and prune use the same FP16 centroid copy.
 */
template <typename T>
class pruned_assignment {
  using FilterT                   = half;
  static constexpr bool kCopyRows = !std::is_same_v<T, FilterT>;

 public:
  pruned_assignment(const raft::resources& handle,
                    raft::device_matrix_view<const T, int64_t> X,
                    int64_t n_clusters,
                    int64_t row_batch_size)
    : handle_(handle),
      X_(X),
      n_rows_(X.extent(0)),
      dim_(X.extent(1)),
      n_clusters_(n_clusters),
      filter_dim_(kCopyRows ? pruned_nn::kFilterCopyDim : dim_),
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
        raft::make_extents<int64_t>(
          cuvs::distance::pruned_top_1_nn_workspace_size<T, FilterT>(n_rows_, row_batch_size_))))
  {
    // The input rows do not change between iterations, so cache their filter norms once.
    pruned_nn::squared_norms<FilterT>(
      handle, X.data_handle(), n_rows_, dim_, pruned_nn::kPartialDim, row_norms_.data_handle());
  }

  /**
   * Updates `labels`, each row's centroid from the previous assignment, for `centroids`.
   */
  void assign(raft::device_matrix_view<const float, int64_t> centroids,
              raft::device_vector_view<uint32_t, int64_t> labels)
  {
    raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> range(
      "SuperKMeans pruned assignment(batch_rows=%lld)", static_cast<long long>(row_batch_size_));
    const auto* source = centroids.data_handle();
    const auto dim     = dim_;
    raft::linalg::map_offset(handle_, filter_centroids_.view(), [=] __device__(int64_t i) {
      constexpr int64_t prefix = pruned_nn::kFilterCopyDim;
      const auto offset        = kCopyRows ? (i / prefix) * dim + i % prefix : i;
      return static_cast<FilterT>(source[offset]);
    });
    pruned_nn::squared_norms<FilterT>(handle_,
                                      filter_centroids_.data_handle(),
                                      n_clusters_,
                                      filter_dim_,
                                      pruned_nn::kPartialDim,
                                      centroid_norms_.data_handle());
    const T* kernel_centroids = nullptr;
    if constexpr (kCopyRows) {
      kernel_centroids = centroids.data_handle();
    } else {
      kernel_centroids = filter_centroids_.data_handle();
    }
    cuvs::distance::pruned_top_1_nn<T>(handle_,
                                       {labels.data_handle(), nullptr},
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

  static auto select_batch_size(const raft::resources& handle,
                                raft::device_matrix_view<const T, int64_t> X,
                                int64_t n_clusters) -> int64_t
  {
    constexpr int64_t initial_batch_size = 512 * 1024;
    static_assert(initial_batch_size <= pruned_nn::kMaxPairRows,
                  "Initial SuperKMeans row batch is too large for packed pair IDs");

    const auto n_rows      = X.extent(0);
    int64_t rows_per_group = 1;
#if CUVS_CUTILE_ENABLED
    if (const auto tile = pruned_nn::filter_tile(); tile) {
      const auto& device = raft::resource::get_device_properties(handle);
      // Two CTAs per SM worth of tiles form full waves with either one or two resident CTAs.
      rows_per_group = int64_t{2} * device.multiProcessorCount * tile->tile_m;
    }
#endif
    const auto aligned_batch_size = raft::round_down_safe(initial_batch_size, rows_per_group);
    const auto batch_size =
      std::min(n_rows, aligned_batch_size > 0 ? aligned_batch_size : initial_batch_size);
    const auto budget = assignment_workspace_budget(handle);
    const auto fits   = [&](int64_t candidate_size) {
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

    constexpr int64_t alignment = pruned_nn::kAlignment / sizeof(float);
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

    // Prefer full waves when one fits. The filter's tile height preserves buffer alignment.
    const auto fitting_rows = lo * alignment;
    const auto wave_rows    = raft::round_down_safe(fitting_rows, rows_per_group);
    return wave_rows > 0 ? wave_rows : fitting_rows;
  }

 private:
  const raft::resources& handle_;
  raft::device_matrix_view<const T, int64_t> X_;
  int64_t n_rows_, dim_, n_clusters_, filter_dim_;
  raft::device_vector<float, int64_t> row_norms_, centroid_norms_;
  raft::device_matrix<FilterT, int64_t> filter_centroids_;
  int64_t row_batch_size_;
  raft::device_vector<char, int64_t> workspace_;
};

/**
 * Lloyd's iterations from rows sampled at random, a fixed number of them. Each iteration assigns
 * every row and sets each centroid to the mean of its rows. An empty cluster keeps its centroid.
 * The first assignment uses full 1-NN to seed the pruned iterations. `labels` and `inertia`,
 * when given, are for the returned centroids.
 */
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
  validate_fit(params, X, raft::make_const_mdspan(centroids), labels);

  auto mr         = raft::resource::get_workspace_resource_ref(handle);
  auto stream     = raft::resource::get_cuda_stream(handle);
  auto mapping_op = cuvs::spatial::knn::detail::utils::mapping<float>{};

  // The start centroids: rows sampled at random
  raft::random::RngState random_state(params.rng_state.seed);
  if constexpr (std::is_same_v<T, float>) {
    raft::matrix::sample_rows(handle, random_state, X, centroids);
  } else {
    auto start = raft::make_device_mdarray<T, int64_t>(
      handle, mr, raft::make_extents<int64_t>(n_clusters, dim));
    raft::matrix::sample_rows(handle, random_state, X, start.view());
    raft::linalg::map(handle, centroids, mapping_op, raft::make_const_mdspan(start.view()));
  }

  auto assigned =
    raft::make_device_mdarray<uint32_t, int64_t>(handle, mr, raft::make_extents<int64_t>(n_rows));
  auto sizes = raft::make_device_mdarray<uint32_t, int64_t>(
    handle, mr, raft::make_extents<int64_t>(n_clusters));
  auto means = raft::make_device_mdarray<float, int64_t>(
    handle, mr, raft::make_extents<int64_t>(n_clusters, dim));

  const auto full_batch_size = full_assignment<T>::select_batch_size(handle, X, n_clusters);
  const auto pruned_batch_size =
    params.n_iters > 1 ? pruned_assignment<T>::select_batch_size(handle, X, n_clusters) : 0;

  full_assignment<T>(handle, X, n_clusters, full_batch_size)
    .assign(raft::make_const_mdspan(centroids), assigned.view());

  std::optional<pruned_assignment<T>> pruned_assign;
  if (pruned_batch_size > 0) { pruned_assign.emplace(handle, X, n_clusters, pruned_batch_size); }
  for (uint32_t iter = 0; iter < params.n_iters; iter++) {
    cuvs::cluster::kmeans_balanced::helpers::calc_centers_and_sizes(
      handle,
      X,
      raft::make_const_mdspan(assigned.view()),
      means.view(),
      sizes.view(),
      true,
      mapping_op);
    const float* m    = means.data_handle();
    const float* c    = centroids.data_handle();
    const uint32_t* z = sizes.data_handle();
    raft::linalg::map_offset(
      handle, centroids, [=] __device__(int64_t i) { return z[i / dim] ? m[i] : c[i]; });
    if (iter + 1 < params.n_iters) {
      pruned_assign->assign(raft::make_const_mdspan(centroids), assigned.view());
    }
  }
  pruned_assign.reset();

  if (labels.has_value() || inertia_out.has_value()) {
    full_assignment<T>(handle, X, n_clusters, full_batch_size)
      .assign(raft::make_const_mdspan(centroids), assigned.view());
    if (inertia_out.has_value()) {
      inertia(handle,
              X,
              raft::make_const_mdspan(centroids),
              raft::make_const_mdspan(assigned.view()),
              *inertia_out);
    }
    if (labels.has_value()) {
      raft::copy(labels->data_handle(), assigned.data_handle(), n_rows, stream);
    }
  }
}

}  // namespace cuvs::cluster::kmeans::detail::superkmeans
