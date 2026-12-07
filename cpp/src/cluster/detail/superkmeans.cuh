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

#include <rmm/error.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace cuvs::cluster::kmeans::detail::superkmeans {

namespace pruned_nn = cuvs::distance::detail::pruned_nn;

// Pruning only pays off with enough dimensions and centroids to discard; below these thresholds
// every iteration assigns with the full 1-NN.
constexpr int64_t kMinPrunedK   = 256;
constexpr int64_t kMinPrunedDim = 1024;

inline bool prunes(int64_t n_clusters, int64_t dim)
{
  return dim > kMinPrunedDim && n_clusters > kMinPrunedK;
}

/** Sum of squared distances of the rows to their assigned centroids. */
template <typename T>
auto inertia(const raft::resources& handle,
             raft::device_matrix_view<const T, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<const uint32_t, int64_t> labels) -> float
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
  float out = 0;
  raft::copy(&out, sum.data_handle(), 1, stream);
  raft::resource::sync_stream(handle);
  return out;
}

template <typename T>
void validate(const cuvs::cluster::kmeans::experimental::superkmeans_params& params,
              raft::device_matrix_view<const T, int64_t> X,
              raft::device_matrix_view<const float, int64_t> centroids)
{
  RAFT_EXPECTS(params.metric == cuvs::distance::DistanceType::L2Expanded,
               "SuperKMeans supports only the L2Expanded metric");
  RAFT_EXPECTS(centroids.extent(0) > 0, "The number of centroids must be strictly positive");
  RAFT_EXPECTS(centroids.extent(1) == X.extent(1),
               "Number of features in dataset and centroids are different");
}

/** Each row's closest centroid over all dims. */
template <typename T>
void predict(const raft::resources& handle,
             const cuvs::cluster::kmeans::experimental::superkmeans_params& params,
             raft::device_matrix_view<const T, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels)
{
  validate(params, X, centroids);
  RAFT_EXPECTS(labels.extent(0) == X.extent(0),
               "Number of rows in dataset and labels are different");
  cuvs::cluster::kmeans::balanced_params assign_params;
  assign_params.metric = params.metric;
  cuvs::cluster::kmeans_balanced::predict(handle,
                                          assign_params,
                                          X,
                                          centroids,
                                          labels,
                                          cuvs::spatial::knn::detail::utils::mapping<float>{});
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

 private:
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
    const auto aligned_batch_size = initial_batch_size / rows_per_group * rows_per_group;
    auto batch_size =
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

    if (rows_per_group > 1) {
      // Search smaller full waves after the initial batch failed the dry run.
      int64_t lo = 0;
      int64_t hi = (batch_size - 1) / rows_per_group;
      while (lo < hi) {
        const auto groups = lo + (hi - lo + 1) / 2;
        if (fits(groups * rows_per_group)) {
          lo = groups;
        } else {
          hi = groups - 1;
        }
      }
      if (lo > 0) { return lo * rows_per_group; }
    }

    constexpr int64_t alignment = pruned_nn::kAlignment / sizeof(float);
    const auto min_batch_size   = std::min(n_rows, alignment);
    do {
      RAFT_EXPECTS(batch_size > min_batch_size,
                   "Insufficient workspace for SuperKMeans pruned assignment");
      const auto half_batch      = raft::ceildiv(batch_size, int64_t{2});
      const int64_t row_multiple = half_batch >= 1024 ? 1024 : alignment;
      batch_size                 = raft::round_up_safe(half_batch, row_multiple);
    } while (!fits(batch_size));
    return batch_size;
  }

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
 * every row (the full 1-NN when pruning does not apply) and sets each centroid to the mean of its
 * rows; an empty cluster keeps its centroid. `labels` and `inertia`, when given, are for the
 * returned centroids.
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
  validate(params, X, raft::make_const_mdspan(centroids));
  RAFT_EXPECTS(n_rows >= n_clusters, "SuperKMeans needs at least as many rows as clusters");
  RAFT_EXPECTS(!labels.has_value() || labels->extent(0) == n_rows,
               "Number of rows in dataset and labels are different");
  RAFT_EXPECTS(params.n_iters > 0, "SuperKMeans needs at least one iteration");
  const bool pruned = prunes(n_clusters, dim);
  if (pruned) {
    // Validate before sampling centroids or allocating scratch: eligible inputs must use pruning.
    RAFT_EXPECTS(dim % (pruned_nn::kAlignment / sizeof(T)) == 0,
                 "SuperKMeans pruning needs row strides divisible by 16 bytes");
    const auto aligned = [](const void* ptr) {
      return reinterpret_cast<uintptr_t>(ptr) % pruned_nn::kAlignment == 0;
    };
    RAFT_EXPECTS(aligned(X.data_handle()) && aligned(centroids.data_handle()),
                 "SuperKMeans pruning needs 16-byte-aligned dataset and centroid pointers");
    RAFT_EXPECTS(cuvs::distance::is_pruned_top_1_nn_available(dim),
                 "SuperKMeans pruning kernel is unavailable on this build or device");
  }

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
  auto assign = [&]() {
    predict(handle, params, X, raft::make_const_mdspan(centroids), assigned.view());
  };

  std::optional<pruned_assignment<T>> pruned_assign;
  if (pruned && params.n_iters > 1) { pruned_assign.emplace(handle, X, n_clusters); }

  for (uint32_t iter = 0; iter < params.n_iters; iter++) {
    if (pruned_assign.has_value() && iter > 0) {
      pruned_assign->assign(raft::make_const_mdspan(centroids), assigned.view());
    } else {
      assign();
    }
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
  }

  if (labels.has_value() || inertia_out.has_value()) {
    assign();
    if (inertia_out.has_value()) {
      *inertia_out->data_handle() = inertia(
        handle, X, raft::make_const_mdspan(centroids), raft::make_const_mdspan(assigned.view()));
    }
    if (labels.has_value()) {
      raft::copy(labels->data_handle(), assigned.data_handle(), n_rows, stream);
    }
  }
}

}  // namespace cuvs::cluster::kmeans::detail::superkmeans
