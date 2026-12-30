/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../core/nvtx.hpp"
#include "../ivf_common.cuh"
#include "../ivf_list.cuh"

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_sq.hpp>

#include "../../core/detail/shared_primitives.hpp"
#include "../detail/ann_utils.cuh"
#include <cuvs/distance/distance.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/mdarray.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng_state.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::ivf_sq {
using namespace cuvs::spatial::knn::detail;  // NOLINT

namespace detail {

template <typename T>
cudaError_t launch_fused_column_minmax_raw(
  const T* data, float* col_min, float* col_max, int64_t n_rows, uint32_t dim, cudaStream_t stream);
template <typename T>
cudaError_t launch_encode_and_fill_raw(const uint32_t* labels,
                                       const T* new_vectors,
                                       const float* centers,
                                       const int64_t* source_ixs,
                                       uint8_t** list_data_ptrs,
                                       int64_t** list_index_ptrs,
                                       uint32_t* list_sizes_ptr,
                                       const float* vmin,
                                       const float* delta,
                                       int64_t n_rows,
                                       uint32_t dim,
                                       int64_t batch_offset,
                                       cudaStream_t stream);
template <typename T>
cudaError_t launch_compute_residuals_inplace_raw(T* dataset,
                                                 const float* centers,
                                                 const uint32_t* labels,
                                                 int64_t n_rows,
                                                 uint32_t dim,
                                                 cudaStream_t stream);
cudaError_t launch_add_u32_inplace_raw(uint32_t* dst,
                                       const uint32_t* addend,
                                       uint32_t n,
                                       cudaStream_t stream);
cudaError_t launch_finalize_sq_range_raw(float* vmin_ptr,
                                         const float* vmax_ptr,
                                         float* delta_ptr,
                                         uint32_t dim,
                                         float margin_frac,
                                         cudaStream_t stream);

template <typename T, typename CodeT>
void extend_inplace(raft::resources const& handle,
                    index<CodeT>* index,
                    const T* new_vectors,
                    const int64_t* new_indices,
                    int64_t n_rows)
{
  using LabelT = uint32_t;
  RAFT_EXPECTS(index != nullptr, "index cannot be empty.");
  if (n_rows == 0) return;

  auto stream  = raft::resource::get_cuda_stream(handle);
  auto n_lists = index->n_lists();
  auto dim     = index->dim();
  list_spec<uint32_t, CodeT, int64_t> list_device_spec{index->dim(),
                                                       index->conservative_memory_allocation()};
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_sq::extend(%zu, %u)", size_t(n_rows), dim);

  RAFT_EXPECTS(new_indices != nullptr || index->size() == 0,
               "You must pass data indices when the index is non-empty.");

  auto new_labels =
    raft::make_device_mdarray<LabelT>(handle,
                                      raft::resource::get_large_workspace_resource_ref(handle),
                                      raft::make_extents<int64_t>(n_rows));
  cuvs::cluster::kmeans::balanced_params kmeans_params;
  kmeans_params.metric     = index->metric();
  auto orig_centroids_view = raft::make_device_matrix_view<const float, int64_t>(
    index->centers().data_handle(), n_lists, dim);

  constexpr size_t kReasonableMaxBatchSize = 65536;
  size_t max_batch_size                    = std::min<size_t>(n_rows, kReasonableMaxBatchSize);

  auto copy_stream     = raft::resource::get_cuda_stream(handle);
  bool enable_prefetch = false;
  if (handle.has_resource_factory(raft::resource::resource_type::CUDA_STREAM_POOL)) {
    if (raft::resource::get_stream_pool_size(handle) >= 1) {
      enable_prefetch = true;
      copy_stream     = raft::resource::get_stream_from_stream_pool(handle);
    }
  }

  auto vec_batches =
    utils::make_batch_load_iterator<T>(handle,
                                       new_vectors,
                                       n_rows,
                                       int64_t{index->dim()},
                                       max_batch_size,
                                       copy_stream,
                                       raft::resource::get_workspace_resource_ref(handle),
                                       enable_prefetch);
  vec_batches.prefetch_next_batch();

  const bool needs_prefetch_sync = enable_prefetch && vec_batches.does_copy();

  for (const auto& batch : vec_batches) {
    auto batch_data_view =
      raft::make_device_matrix_view<const T, int64_t>(batch.data(), batch.size(), index->dim());
    auto batch_labels_view = raft::make_device_vector_view<LabelT, int64_t>(
      new_labels.data_handle() + batch.offset(), batch.size());
    cuvs::cluster::kmeans::predict(
      handle, kmeans_params, batch_data_view, orig_centroids_view, batch_labels_view);
    vec_batches.prefetch_next_batch();
    if (needs_prefetch_sync) { raft::resource::sync_stream(handle); }
  }

  auto* list_sizes_ptr    = index->list_sizes().data_handle();
  auto old_list_sizes_dev = raft::make_device_vector<uint32_t, int64_t>(handle, n_lists);
  raft::copy(old_list_sizes_dev.data_handle(), list_sizes_ptr, n_lists, stream);

  cuvs::core::detail::histogram_auto_u32(stream.get(),
                                         reinterpret_cast<int32_t*>(list_sizes_ptr),
                                         static_cast<int64_t>(n_lists),
                                         new_labels.data_handle(),
                                         n_rows,
                                         1);
  RAFT_CUDA_TRY(launch_add_u32_inplace_raw(
    list_sizes_ptr, old_list_sizes_dev.data_handle(), n_lists, stream.get()));

  std::vector<uint32_t> new_list_sizes(n_lists);
  std::vector<uint32_t> old_list_sizes(n_lists);
  {
    raft::copy(old_list_sizes.data(), old_list_sizes_dev.data_handle(), n_lists, stream);
    raft::copy(new_list_sizes.data(), list_sizes_ptr, n_lists, stream);
    raft::resource::sync_stream(handle);
    auto& lists = index->lists();
    for (uint32_t label = 0; label < n_lists; label++) {
      ivf::resize_list(
        handle, lists[label], list_device_spec, new_list_sizes[label], old_list_sizes[label]);
    }
  }
  ivf::detail::recompute_internal_state(handle, *index);
  raft::copy(list_sizes_ptr, old_list_sizes_dev.data_handle(), n_lists, stream);

  auto vec_indices =
    utils::make_batch_load_iterator<int64_t>(handle,
                                             new_indices,
                                             n_rows,
                                             int64_t{1},
                                             max_batch_size,
                                             stream,
                                             raft::resource::get_workspace_resource_ref(handle));
  vec_batches.reset();
  vec_batches.prefetch_next_batch();
  auto idx_batch = vec_indices.begin();

  size_t next_report_offset = 0;
  size_t d_report_offset    = n_rows * 5 / 100;

  for (const auto& batch : vec_batches) {
    int64_t bs = batch.size();

    RAFT_CUDA_TRY(launch_encode_and_fill_raw<T>(new_labels.data_handle() + batch.offset(),
                                                batch.data(),
                                                index->centers().data_handle(),
                                                idx_batch->data(),
                                                index->data_ptrs().data_handle(),
                                                index->inds_ptrs().data_handle(),
                                                list_sizes_ptr,
                                                index->sq_vmin().data_handle(),
                                                index->sq_delta().data_handle(),
                                                bs,
                                                dim,
                                                batch.offset(),
                                                stream.get()));

    vec_batches.prefetch_next_batch();
    if (needs_prefetch_sync) { raft::resource::sync_stream(handle); }

    if (batch.offset() > next_report_offset) {
      [[maybe_unused]] float progress = batch.offset() * 100.0f / n_rows;
      RAFT_LOG_DEBUG("ivf_sq::extend added vectors %zu, %6.1f%% complete",
                     static_cast<size_t>(batch.offset()),
                     progress);
      next_report_offset += d_report_offset;
    }
    ++idx_batch;
  }

  auto compute_center_norms = [&]() {
    cuvs::core::detail::row_l2_norm(
      stream.get(),
      index->centers().data_handle(),
      index->center_norms()->data_handle(),
      static_cast<int64_t>(n_lists),
      static_cast<int64_t>(dim),
      index->metric() == cuvs::distance::DistanceType::CosineExpanded);
  };

  if (!index->center_norms().has_value()) {
    index->allocate_center_norms(handle);
    if (index->center_norms().has_value()) { compute_center_norms(); }
  }
}

template <typename T, typename CodeT, typename accessor>
inline auto build(
  raft::resources const& handle,
  const index_params& params,
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, accessor> dataset)
  -> index<CodeT>
{
  int64_t n_rows = dataset.extent(0);
  uint32_t dim   = dataset.extent(1);
  auto stream    = raft::resource::get_cuda_stream(handle);
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_sq::build(%zu, %u)", size_t(n_rows), dim);
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, half>, "unsupported data type");
  RAFT_EXPECTS(n_rows > 0 && dim > 0, "empty dataset");
  RAFT_EXPECTS(n_rows >= params.n_lists, "number of rows can't be less than n_lists");
  RAFT_EXPECTS(params.max_train_points_per_cluster > 0, "max_train_points_per_cluster must be > 0");
  RAFT_EXPECTS(params.metric != cuvs::distance::DistanceType::CosineExpanded || dim > 1,
               "Cosine metric requires more than one dim");

  index<CodeT> idx(handle, params, dim);

  // Train k-means centroids and SQ parameters on the same training subset.
  // This mirrors IVF-PQ, which also trains its codebook on a subset of the data.
  {
    raft::random::RngState random_state{137};
    auto max_train_rows =
      static_cast<size_t>(idx.n_lists()) * static_cast<size_t>(params.max_train_points_per_cluster);
    if (max_train_rows > static_cast<size_t>(n_rows)) {
      RAFT_LOG_WARN(
        "ivf_sq::build: requested k-means training set size (%zu) exceeds "
        "dataset size (%zu); using the full dataset for training.",
        max_train_rows,
        static_cast<size_t>(n_rows));
    }
    auto n_rows_train = std::min<size_t>(static_cast<size_t>(n_rows), max_train_rows);
    auto trainset     = raft::make_device_mdarray<T>(
      handle,
      raft::resource::get_large_workspace_resource_ref(handle),
      raft::make_extents<int64_t>(static_cast<int64_t>(n_rows_train), idx.dim()));
    cuvs::core::detail::sample_rows(handle, random_state, dataset, trainset.view());
    auto trainset_const_view = raft::make_const_mdspan(trainset.view());
    auto centers_view        = raft::make_device_matrix_view<float, int64_t>(
      idx.centers().data_handle(), idx.n_lists(), idx.dim());
    cuvs::cluster::kmeans::balanced_params kmeans_params;
    kmeans_params.n_iters = params.kmeans_n_iters;
    kmeans_params.metric  = idx.metric();
    cuvs::cluster::kmeans::fit(handle, kmeans_params, trainset_const_view, centers_view);

    // Train SQ: predict labels for the training subset, compute residuals in-place,
    // and derive per-dimension vmin/delta from them.
    {
      auto train_labels       = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows_train);
      auto centers_const_view = raft::make_device_matrix_view<const float, int64_t>(
        idx.centers().data_handle(), idx.n_lists(), dim);
      cuvs::cluster::kmeans::predict(
        handle, kmeans_params, trainset_const_view, centers_const_view, train_labels.view());

      RAFT_CUDA_TRY(launch_compute_residuals_inplace_raw<T>(trainset.data_handle(),
                                                            idx.centers().data_handle(),
                                                            train_labels.data_handle(),
                                                            n_rows_train,
                                                            dim,
                                                            stream.get()));
    }

    // After the in-place kernel, trainset now contains residuals.
    auto& residuals = trainset;

    {
      auto vmax_buf  = raft::make_device_vector<float, uint32_t>(handle, dim);
      auto* vmin_ptr = idx.sq_vmin().data_handle();
      auto* vmax_ptr = vmax_buf.data_handle();

      RAFT_CUDA_TRY(launch_fused_column_minmax_raw<T>(
        residuals.data_handle(), vmin_ptr, vmax_ptr, n_rows_train, dim, stream.get()));

      constexpr float kMargin = 0.05f;
      auto* delta_ptr         = idx.sq_delta().data_handle();
      RAFT_CUDA_TRY(
        launch_finalize_sq_range_raw(vmin_ptr, vmax_ptr, delta_ptr, dim, kMargin, stream.get()));
    }
  }

  if (params.add_data_on_build) {
    detail::extend_inplace<T, CodeT>(handle, &idx, dataset.data_handle(), nullptr, n_rows);
  }

  return idx;
}

template <typename T, typename CodeT>
void extend(raft::resources const& handle,
            raft::device_matrix_view<const T, int64_t, raft::row_major> new_vectors,
            std::optional<raft::device_vector_view<const int64_t, int64_t>> new_indices,
            index<CodeT>* idx)
{
  RAFT_EXPECTS(new_vectors.extent(1) == idx->dim(),
               "new_vectors should have the same dimension as the index");
  if (new_indices.has_value()) {
    RAFT_EXPECTS(new_indices.value().extent(0) == new_vectors.extent(0),
                 "new_vectors and new_indices have different number of rows");
  }
  detail::extend_inplace(handle,
                         idx,
                         new_vectors.data_handle(),
                         new_indices.has_value() ? new_indices.value().data_handle() : nullptr,
                         new_vectors.extent(0));
}

template <typename T, typename CodeT>
void extend(raft::resources const& handle,
            raft::host_matrix_view<const T, int64_t, raft::row_major> new_vectors,
            std::optional<raft::host_vector_view<const int64_t, int64_t>> new_indices,
            index<CodeT>* idx)
{
  RAFT_EXPECTS(new_vectors.extent(1) == idx->dim(),
               "new_vectors should have the same dimension as the index");
  if (new_indices.has_value()) {
    RAFT_EXPECTS(new_indices.value().extent(0) == new_vectors.extent(0),
                 "new_vectors and new_indices have different number of rows");
  }
  detail::extend_inplace(handle,
                         idx,
                         new_vectors.data_handle(),
                         new_indices.has_value() ? new_indices.value().data_handle() : nullptr,
                         new_vectors.extent(0));
}

}  // namespace detail
}  // namespace cuvs::neighbors::ivf_sq
