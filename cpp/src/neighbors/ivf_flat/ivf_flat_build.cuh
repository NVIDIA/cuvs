/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../core/detail/shared_primitives.hpp"
#include "../../core/nvtx.hpp"
#include "ivf_flat_helpers.cuh"

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>

#include <cstdint>

namespace cuvs::neighbors::ivf_flat {

namespace detail {

template <typename T>
class host_device_batch_loader {
 public:
  struct batch_view {
    const T* ptr_;
    int64_t size_;
    int64_t offset_;
    const T* data() const { return ptr_; }
    int64_t size() const { return size_; }
    int64_t offset() const { return offset_; }
  };

  host_device_batch_loader(raft::resources const& handle,
                           const T* src,
                           int64_t n_rows,
                           int64_t row_width,
                           size_t max_batch_size,
                           cuda::stream_ref copy_stream,
                           cuda::mr::device_resource_ref mr,
                           bool enable_prefetch = false)
    : src_(src),
      n_rows_(n_rows),
      row_width_(row_width),
      batch_size_(static_cast<int64_t>(
        std::max<size_t>(1, std::min<size_t>(max_batch_size, std::max<int64_t>(n_rows, 1))))),
      copy_stream_(copy_stream),
      prefetch_(enable_prefetch),
      buf_0_(0, copy_stream, mr),
      buf_1_(0, copy_stream, mr)
  {
    if (src_ != nullptr) {
      cudaPointerAttributes attr{};
      RAFT_CUDA_TRY(cudaPointerGetAttributes(&attr, src_));
      is_device_ = (attr.devicePointer != nullptr);
    } else {
      is_device_ = true;
    }
    if (!is_device_ && n_rows_ > 0) {
      const size_t elems = static_cast<size_t>(batch_size_) * static_cast<size_t>(row_width_);
      buf_0_.resize(elems, copy_stream_);
      if (prefetch_) { buf_1_.resize(elems, copy_stream_); }
    }
    (void)handle;
    reset();
  }

  ~host_device_batch_loader() { copy_stream_.sync(); }

  void reset()
  {
    offset_          = 0;
    cur_slot_        = 0;
    prefetched_next_ = false;
    cur_loaded_      = false;
  }

  bool does_copy() const { return !is_device_; }
  bool done() const { return offset_ >= n_rows_; }

  batch_view current()
  {
    const int64_t sz = std::min<int64_t>(batch_size_, n_rows_ - offset_);
    if (src_ == nullptr) { return {nullptr, sz, offset_}; }
    if (is_device_) { return {src_ + offset_ * row_width_, sz, offset_}; }
    if (!cur_loaded_) {
      T* dst = (cur_slot_ == 0) ? buf_0_.data() : buf_1_.data();
      raft::copy(
        dst, src_ + offset_ * row_width_, static_cast<size_t>(sz * row_width_), copy_stream_);
      cur_loaded_ = true;
    }
    copy_stream_.sync();
    const T* ptr = (cur_slot_ == 0) ? buf_0_.data() : buf_1_.data();
    return {ptr, sz, offset_};
  }

  void prefetch_next_batch()
  {
    if (is_device_ || !prefetch_ || prefetched_next_) { return; }
    const int64_t next_offset = offset_ + batch_size_;
    if (next_offset >= n_rows_) { return; }
    const int64_t next_sz = std::min<int64_t>(batch_size_, n_rows_ - next_offset);
    const int next_slot   = 1 - cur_slot_;
    T* dst                = (next_slot == 0) ? buf_0_.data() : buf_1_.data();
    raft::copy(dst,
               src_ + next_offset * row_width_,
               static_cast<size_t>(next_sz * row_width_),
               copy_stream_);
    prefetched_next_ = true;
  }

  void advance()
  {
    offset_ += batch_size_;
    if (!is_device_ && prefetch_ && prefetched_next_) {
      cur_slot_        = 1 - cur_slot_;
      cur_loaded_      = true;
      prefetched_next_ = false;
    } else {
      cur_loaded_ = false;
    }
  }

 private:
  const T* src_;
  int64_t n_rows_;
  int64_t row_width_;
  int64_t batch_size_;
  cuda::stream_ref copy_stream_;
  bool prefetch_;
  bool is_device_       = true;
  int64_t offset_       = 0;
  int cur_slot_         = 0;
  bool prefetched_next_ = false;
  bool cur_loaded_      = false;
  rmm::device_uvector<T> buf_0_;
  rmm::device_uvector<T> buf_1_;
};

template <typename T, typename IdxT>
auto clone(const raft::resources& res, const index<T, IdxT>& source) -> index<T, IdxT>
{
  // Allocate the new index
  index<T, IdxT> target(res,
                        source.metric(),
                        source.n_lists(),
                        source.adaptive_centers(),
                        source.conservative_memory_allocation(),
                        source.dim());

  // Copy the independent parts
  raft::copy(res, target.list_sizes(), source.list_sizes());
  raft::copy(res, target.centers(), source.centers());
  if (source.center_norms().has_value()) {
    target.allocate_center_norms(res);
    raft::copy(res, target.center_norms().value(), source.center_norms().value());
  }
  // Copy shared pointers
  target.lists() = source.lists();

  // Make sure the device pointers point to the new lists
  if constexpr (std::is_same_v<IdxT, int64_t>) {
    cuvs::neighbors::ivf_flat::helpers::recompute_internal_state(res, &target);
  } else {
    RAFT_FAIL("Unsupported index type for ivf_flat::clone in host-only TU");
  }

  return target;
}

/**
 * @brief Record the dataset into the index, one source row at a time.
 *
 * The index consists of the dataset rows, grouped by their labels (into clusters/lists).
 * Within each cluster (list), the data is grouped into blocks of `WarpSize` interleaved
 * vectors. Note, the total index length is slightly larger than the dataset length, because
 * each cluster is padded by `WarpSize` elements
 *
 * CUDA launch grid:
 *   X dimension must cover the dataset (n_rows), YZ are not used;
 *   there are no dependencies between threads, hence no constraints on the block size.
 *
 * @tparam T      element type.
 * @tparam IdxT   type of the vector ids in the index (corresponds to second arg ofindex<T, IdxT>)
 * @tparam LabelT label type
 * @tparam SourceIndexT input index type (usually same as IdxT)
 * @tparam gather_src if false, then we build the index from vectors source_vecs[i,:], otherwise
 *     we use source_vecs[source_ixs[i],:]. In both cases i=0..n_rows-1.
 *
 * @param[in] labels device pointer to the cluster ids for each row [n_rows]
 * @param[in] source_vecs device pointer to the input data [n_rows, dim]
 * @param[in] source_ixs device pointer to the input indices [n_rows]
 * @param[out] list_data_ptrs device pointer to the index data of size [n_lists][index_size, dim]
 * @param[out] list_index_ptrs device pointer to the source ids corr. to the output [n_lists]
 * [index_size]
 * @param[out] list_sizes_ptr device pointer to the cluster sizes [n_lists];
 *                          it's used as an atomic counter, and must be initialized with zeros.
 * @param n_rows source length
 * @param dim the dimensionality of the data
 * @param veclen size of vectorized loads/stores; must satisfy `dim % veclen == 0`.
 *
 */

/** See cuvs::neighbors::ivf_flat::extend docs */
template <typename T, typename IdxT>
void extend(raft::resources const& handle,
            index<T, IdxT>* index,
            const T* new_vectors,
            const IdxT* new_indices,
            IdxT n_rows)
{
  using LabelT = uint32_t;
  RAFT_EXPECTS(index != nullptr, "index cannot be empty.");

  auto stream  = raft::resource::get_cuda_stream(handle);
  auto n_lists = index->n_lists();
  auto dim     = index->dim();
  list_spec<uint32_t, T, IdxT> list_device_spec{index->dim(),
                                                index->conservative_memory_allocation()};
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_flat::extend(%zu, %u)", size_t(n_rows), dim);

  RAFT_EXPECTS(new_indices != nullptr || index->size() == 0,
               "You must pass data indices when the index is non-empty.");

  auto new_labels =
    raft::make_device_mdarray<LabelT>(handle,
                                      raft::resource::get_large_workspace_resource_ref(handle),
                                      raft::make_extents<IdxT>(n_rows));
  cuvs::cluster::kmeans::balanced_params kmeans_params;
  kmeans_params.metric = index->metric();
  auto orig_centroids_view =
    raft::make_device_matrix_view<const float, IdxT>(index->centers().data_handle(), n_lists, dim);
  // Calculate the batch size for the input data if it's not accessible directly from the device
  constexpr size_t kReasonableMaxBatchSize = 65536;
  size_t max_batch_size                    = std::min<size_t>(n_rows, kReasonableMaxBatchSize);

  // Determine if a stream pool exist and make sure there is at least one stream in it so we
  // could use the stream for kernel/copy overlapping by enabling prefetch.
  auto copy_stream = raft::resource::get_cuda_stream(handle);  // Using the main stream by default
  bool enable_prefetch = false;
  if (handle.has_resource_factory(raft::resource::resource_type::CUDA_STREAM_POOL)) {
    if (raft::resource::get_stream_pool_size(handle) >= 1) {
      enable_prefetch = true;
      copy_stream     = raft::resource::get_stream_from_stream_pool(handle);
    }
  }
  // Predict the cluster labels for the new data, in batches if necessary
  host_device_batch_loader<T> vec_batches(handle,
                                          new_vectors,
                                          static_cast<int64_t>(n_rows),
                                          static_cast<int64_t>(index->dim()),
                                          max_batch_size,
                                          copy_stream,
                                          raft::resource::get_workspace_resource_ref(handle),
                                          enable_prefetch);

  const bool needs_prefetch_sync = enable_prefetch && vec_batches.does_copy();

  for (; !vec_batches.done(); vec_batches.advance()) {
    auto batch = vec_batches.current();
    auto batch_data_view =
      raft::make_device_matrix_view<const T, IdxT>(batch.data(), batch.size(), index->dim());
    auto batch_labels_view = raft::make_device_vector_view<LabelT, IdxT>(
      new_labels.data_handle() + batch.offset(), batch.size());
    cuvs::cluster::kmeans::predict(
      handle, kmeans_params, batch_data_view, orig_centroids_view, batch_labels_view);
    vec_batches.prefetch_next_batch();
    // User needs to make sure kernel finishes its work before we overwrite batch in the next
    // iteration if different streams are used for kernel and copy.
    if (needs_prefetch_sync) { raft::resource::sync_stream(handle); }
  }

  auto* list_sizes_ptr    = index->list_sizes().data_handle();
  auto old_list_sizes_dev = raft::make_device_mdarray<uint32_t>(
    handle, raft::resource::get_workspace_resource_ref(handle), raft::make_extents<IdxT>(n_lists));
  raft::copy(handle,
             old_list_sizes_dev.view(),
             raft::make_device_vector_view<const uint32_t, IdxT>(list_sizes_ptr, n_lists));

  // Calculate the centers and sizes on the new data, starting from the original values
  if (index->adaptive_centers()) {
    auto centroids_view = raft::make_device_matrix_view<float, int64_t>(
      index->centers().data_handle(), index->centers().extent(0), index->centers().extent(1));
    auto list_sizes_view =
      raft::make_device_vector_view<uint32_t, int64_t>(list_sizes_ptr, n_lists);
    vec_batches.reset();
    for (; !vec_batches.done(); vec_batches.advance()) {
      auto batch = vec_batches.current();
      auto batch_data_view =
        raft::make_device_matrix_view<const T, int64_t>(batch.data(), batch.size(), index->dim());
      auto batch_labels_view = raft::make_device_vector_view<const LabelT, int64_t>(
        new_labels.data_handle() + batch.offset(), batch.size());
      calc_adaptive_centers_and_sizes<T>(
        handle, batch_data_view, batch_labels_view, centroids_view, list_sizes_view);
      vec_batches.prefetch_next_batch();
      // The copy stream must not overwrite a batch while the main stream still reads it.
      if (needs_prefetch_sync) { raft::resource::sync_stream(handle); }
    }
  } else {
    cuvs::core::detail::histogram_auto_u32(stream.get(),
                                           reinterpret_cast<int32_t*>(list_sizes_ptr),
                                           static_cast<int64_t>(n_lists),
                                           new_labels.data_handle(),
                                           static_cast<int64_t>(n_rows),
                                           1);
    add_u32_inplace(
      handle, list_sizes_ptr, old_list_sizes_dev.data_handle(), static_cast<int64_t>(n_lists));
  }

  // Calculate and allocate new list data
  std::vector<uint32_t> new_list_sizes(n_lists);
  std::vector<uint32_t> old_list_sizes(n_lists);
  {
    raft::copy(handle,
               raft::make_host_vector_view(old_list_sizes.data(), n_lists),
               raft::make_device_vector_view(old_list_sizes_dev.data_handle(), n_lists));
    raft::copy(handle,
               raft::make_host_vector_view(new_list_sizes.data(), n_lists),
               raft::make_device_vector_view(list_sizes_ptr, n_lists));
    raft::resource::sync_stream(handle);
    auto& lists = index->lists();
    for (uint32_t label = 0; label < n_lists; label++) {
      if constexpr (std::is_same_v<IdxT, int64_t>) {
        resize_ivf_flat_list<T>(
          handle, lists[label], list_device_spec, new_list_sizes[label], old_list_sizes[label]);
      } else {
        RAFT_FAIL("Unsupported index type for ivf_flat::extend in host-only TU");
      }
    }
  }
  // Update the pointers and the sizes
  if constexpr (std::is_same_v<IdxT, int64_t>) {
    cuvs::neighbors::ivf_flat::helpers::recompute_internal_state(handle, index);
  } else {
    RAFT_FAIL("Unsupported index type for ivf_flat::extend in host-only TU");
  }
  // Copy the old sizes, so we can start from the current state of the index;
  // we'll rebuild the `list_sizes_ptr` in the following kernel, using it as an atomic counter.
  raft::copy(
    handle,
    raft::make_device_vector_view(list_sizes_ptr, n_lists),
    raft::make_device_vector_view<const uint32_t>(old_list_sizes_dev.data_handle(), n_lists));

  host_device_batch_loader<IdxT> vec_indices(handle,
                                             new_indices,
                                             static_cast<int64_t>(n_rows),
                                             int64_t{1},
                                             max_batch_size,
                                             stream,
                                             raft::resource::get_workspace_resource_ref(handle));
  vec_batches.reset();
  size_t next_report_offset = 0;
  size_t d_report_offset    = n_rows * 5 / 100;
  for (; !vec_batches.done(); vec_batches.advance(), vec_indices.advance()) {
    auto batch     = vec_batches.current();
    auto idx_batch = vec_indices.current();
    launch_build_index<T, IdxT, IdxT, false>(handle,
                                             new_labels.data_handle() + batch.offset(),
                                             batch.data(),
                                             idx_batch.data(),
                                             index->data_ptrs().data_handle(),
                                             index->inds_ptrs().data_handle(),
                                             list_sizes_ptr,
                                             static_cast<IdxT>(batch.size()),
                                             dim,
                                             index->veclen(),
                                             static_cast<IdxT>(batch.offset()));
    vec_batches.prefetch_next_batch();
    // User needs to make sure kernel finishes its work before we overwrite batch in the next
    // iteration if different streams are used for kernel and copy.
    if (needs_prefetch_sync) { raft::resource::sync_stream(handle); }

    if (static_cast<size_t>(batch.offset()) > next_report_offset) {
      [[maybe_unused]] float progress = batch.offset() * 100.0f / n_rows;
      RAFT_LOG_DEBUG("ivf_flat::extend added vectors %zu, %6.1f%% complete",
                     static_cast<size_t>(batch.offset()),
                     progress);
      next_report_offset += d_report_offset;
    }
  }
  // Precompute the centers vector norms for L2Expanded distance
  if (!index->center_norms().has_value()) {
    index->allocate_center_norms(handle);
    if (index->center_norms().has_value()) {
      cuvs::core::detail::row_l2_norm(
        handle,
        index->centers().data_handle(),
        index->center_norms()->data_handle(),
        static_cast<int64_t>(n_lists),
        static_cast<int64_t>(dim),
        index->metric() == cuvs::distance::DistanceType::CosineExpanded);
      RAFT_LOG_TRACE_VEC(index->center_norms()->data_handle(), std::min<uint32_t>(dim, 20));
    }
  } else if (index->center_norms().has_value() && index->adaptive_centers()) {
    cuvs::core::detail::row_l2_norm(
      handle,
      index->centers().data_handle(),
      index->center_norms()->data_handle(),
      static_cast<int64_t>(n_lists),
      static_cast<int64_t>(dim),
      index->metric() == cuvs::distance::DistanceType::CosineExpanded);
    RAFT_LOG_TRACE_VEC(index->center_norms()->data_handle(), std::min<uint32_t>(dim, 20));
  }
}

/** See cuvs::neighbors::ivf_flat::extend docs */
template <typename T, typename IdxT>
auto extend(raft::resources const& handle,
            const index<T, IdxT>& orig_index,
            const T* new_vectors,
            const IdxT* new_indices,
            IdxT n_rows) -> index<T, IdxT>
{
  auto ext_index = clone(handle, orig_index);
  detail::extend(handle, &ext_index, new_vectors, new_indices, n_rows);
  return ext_index;
}

/** See cuvs::neighbors::ivf_flat::build docs */
template <typename T, typename IdxT>
inline auto build(raft::resources const& handle,
                  const index_params& params,
                  const T* dataset,
                  IdxT n_rows,
                  uint32_t dim) -> index<T, IdxT>
{
  auto stream = raft::resource::get_cuda_stream(handle);
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_flat::build(%zu, %u)", size_t(n_rows), dim);
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, half> || std::is_same_v<T, uint8_t> ||
                  std::is_same_v<T, int8_t>,
                "unsupported data type");
  RAFT_EXPECTS(n_rows > 0 && dim > 0, "empty dataset");
  RAFT_EXPECTS(n_rows >= params.n_lists, "number of rows can't be less than n_lists");
  RAFT_EXPECTS(params.metric != cuvs::distance::DistanceType::CosineExpanded || dim > 1,
               "Cosine metric requires more than one dim");
  index<T, IdxT> index(handle, params, dim);
  if constexpr (std::is_same_v<IdxT, int64_t>) {
    cuvs::neighbors::ivf_flat::helpers::reset_index(handle, &index);
  } else {
    RAFT_CUDA_TRY(cudaMemsetAsync(index.list_sizes().data_handle(),
                                  0,
                                  index.list_sizes().size() * sizeof(uint32_t),
                                  stream.get()));
    RAFT_CUDA_TRY(cudaMemsetAsync(
      index.data_ptrs().data_handle(), 0, index.data_ptrs().size() * sizeof(T*), stream.get()));
    RAFT_CUDA_TRY(cudaMemsetAsync(
      index.inds_ptrs().data_handle(), 0, index.inds_ptrs().size() * sizeof(IdxT*), stream.get()));
    std::memset(index.accum_sorted_sizes().data_handle(),
                0,
                index.accum_sorted_sizes().size() * sizeof(IdxT));
  }

  // Train the kmeans clustering
  {
    auto trainset_ratio = std::max<size_t>(
      1, n_rows / std::max<size_t>(params.kmeans_trainset_fraction * n_rows, index.n_lists()));
    auto n_rows_train = n_rows / trainset_ratio;
    rmm::device_uvector<T> trainset(
      n_rows_train * index.dim(), stream, raft::resource::get_large_workspace_resource_ref(handle));
    // TODO: a proper sampling
    raft::copy_matrix(trainset.data(),
                      index.dim(),
                      dataset,
                      index.dim() * trainset_ratio,
                      index.dim(),
                      n_rows_train,
                      stream);
    auto trainset_const_view =
      raft::make_device_matrix_view<const T, IdxT>(trainset.data(), n_rows_train, index.dim());
    auto centers_view = raft::make_device_matrix_view<float, IdxT>(
      index.centers().data_handle(), index.n_lists(), index.dim());
    cuvs::cluster::kmeans::balanced_params kmeans_params;
    kmeans_params.n_iters = params.kmeans_n_iters;
    kmeans_params.metric  = index.metric();
    cuvs::cluster::kmeans::fit(handle, kmeans_params, trainset_const_view, centers_view);
  }

  // add the data if necessary
  if (params.add_data_on_build) {
    detail::extend<T, IdxT>(handle, &index, dataset, nullptr, n_rows);
  }
  return index;
}

/**
 * Build an index that can be used in refinement operation.
 *
 * See cuvs::neighbors::refine for details on the refinement operation.
 *
 * The returned index cannot be used for a regular ivf_flat::search. The index misses information
 * about coarse clusters. Instead, the neighbor candidates are assumed to form clusters, one for
 * each query. The candidate vectors are gathered into the index dataset, that can be later used
 * in ivfflat_interleaved_scan.
 *
 * @param[in] handle the raft handle
 * @param[inout] refinement_index
 * @param[in] dataset device pointer to dataset vectors, size [n_rows, dim]. Note that n_rows is
 *   not known to this function, but each candidate_idx has to be smaller than n_rows.
 * @param[in] candidate_idx device pointer to neighbor candidates, size [n_queries, n_candidates]
 * @param[in] n_candidates  of neighbor_candidates
 */
template <typename T, typename IdxT, typename CandidateIdxT>
inline void fill_refinement_index(raft::resources const& handle,
                                  index<T, IdxT>* refinement_index,
                                  const T* dataset,
                                  const CandidateIdxT* candidate_idx,
                                  IdxT n_queries,
                                  uint32_t n_candidates)
{
  using LabelT = uint32_t;

  auto stream      = raft::resource::get_cuda_stream(handle);
  uint32_t n_lists = n_queries;
  common::nvtx::range<common::nvtx::domain::cuvs> fun_scope(
    "ivf_flat::fill_refinement_index(%zu, %u)", size_t(n_queries));

  rmm::device_uvector<LabelT> new_labels(
    n_queries * n_candidates, stream, raft::resource::get_workspace_resource_ref(handle));
  fill_refinement_labels(handle, new_labels.data(), static_cast<int64_t>(n_queries), n_candidates);

  auto list_sizes_ptr = refinement_index->list_sizes().data_handle();
  // We do not fill centers and center norms, since we will not run coarse search.

  // Allocate new memory
  auto& lists = refinement_index->lists();
  list_spec<uint32_t, T, IdxT> list_device_spec{refinement_index->dim(), false};
  for (uint32_t label = 0; label < n_lists; label++) {
    if constexpr (std::is_same_v<IdxT, int64_t>) {
      resize_ivf_flat_list<T>(handle, lists[label], list_device_spec, n_candidates, uint32_t(0));
    } else {
      RAFT_FAIL("Unsupported index type for fill_refinement_index in host-only TU");
    }
  }
  // Update the pointers and the sizes
  if constexpr (std::is_same_v<IdxT, int64_t>) {
    cuvs::neighbors::ivf_flat::helpers::recompute_internal_state(handle, refinement_index);
  } else {
    RAFT_FAIL("Unsupported index type for fill_refinement_index in host-only TU");
  }

  RAFT_CUDA_TRY(cudaMemsetAsync(
    list_sizes_ptr, 0, static_cast<size_t>(n_lists) * sizeof(uint32_t), stream.get()));

  launch_build_index<T, IdxT, CandidateIdxT, true>(handle,
                                                   new_labels.data(),
                                                   dataset,
                                                   candidate_idx,
                                                   refinement_index->data_ptrs().data_handle(),
                                                   refinement_index->inds_ptrs().data_handle(),
                                                   list_sizes_ptr,
                                                   n_queries * n_candidates,
                                                   refinement_index->dim(),
                                                   refinement_index->veclen());
}

template <typename T, typename IdxT>
auto build(raft::resources const& handle,
           const index_params& params,
           raft::device_matrix_view<const T, IdxT, raft::row_major> dataset) -> index<T, IdxT>
{
  IdxT n_rows = dataset.extent(0);
  IdxT dim    = dataset.extent(1);
  return build(handle, params, dataset.data_handle(), n_rows, dim);
}

template <typename T, typename IdxT>
auto build(raft::resources const& handle,
           const index_params& params,
           raft::host_matrix_view<const T, IdxT, raft::row_major> dataset) -> index<T, IdxT>
{
  IdxT n_rows = dataset.extent(0);
  IdxT dim    = dataset.extent(1);
  return build(handle, params, dataset.data_handle(), n_rows, dim);
}

template <typename T, typename IdxT>
void build(raft::resources const& handle,
           const index_params& params,
           raft::device_matrix_view<const T, IdxT, raft::row_major> dataset,
           index<T, IdxT>& index)
{
  IdxT n_rows = dataset.extent(0);
  IdxT dim    = dataset.extent(1);
  index       = build(handle, params, dataset.data_handle(), n_rows, dim);
}

template <typename T, typename IdxT>
void build(raft::resources const& handle,
           const index_params& params,
           raft::host_matrix_view<const T, IdxT, raft::row_major> dataset,
           index<T, IdxT>& index)
{
  IdxT n_rows = dataset.extent(0);
  IdxT dim    = dataset.extent(1);
  index       = build(handle, params, dataset.data_handle(), n_rows, dim);
}

template <typename T, typename IdxT>
auto extend(raft::resources const& handle,
            raft::device_matrix_view<const T, IdxT, raft::row_major> new_vectors,
            std::optional<raft::device_vector_view<const IdxT, IdxT>> new_indices,
            const cuvs::neighbors::ivf_flat::index<T, IdxT>& orig_index) -> index<T, IdxT>
{
  ASSERT(new_vectors.extent(1) == orig_index.dim(),
         "new_vectors should have the same dimension as the index");

  IdxT n_rows = new_vectors.extent(0);
  if (new_indices.has_value()) {
    ASSERT(n_rows == new_indices.value().extent(0),
           "new_vectors and new_indices have different number of rows");
  }

  return extend(handle,
                orig_index,
                new_vectors.data_handle(),
                new_indices.has_value() ? new_indices.value().data_handle() : nullptr,
                n_rows);
}

template <typename T, typename IdxT>
auto extend(raft::resources const& handle,
            raft::host_matrix_view<const T, IdxT, raft::row_major> new_vectors,
            std::optional<raft::host_vector_view<const IdxT, IdxT>> new_indices,
            const cuvs::neighbors::ivf_flat::index<T, IdxT>& orig_index) -> index<T, IdxT>
{
  ASSERT(new_vectors.extent(1) == orig_index.dim(),
         "new_vectors should have the same dimension as the index");

  IdxT n_rows = new_vectors.extent(0);
  if (new_indices.has_value()) {
    ASSERT(n_rows == new_indices.value().extent(0),
           "new_vectors and new_indices have different number of rows");
  }

  return extend(handle,
                orig_index,
                new_vectors.data_handle(),
                new_indices.has_value() ? new_indices.value().data_handle() : nullptr,
                n_rows);
}

template <typename T, typename IdxT>
void extend(raft::resources const& handle,
            raft::device_matrix_view<const T, IdxT, raft::row_major> new_vectors,
            std::optional<raft::device_vector_view<const IdxT, IdxT>> new_indices,
            index<T, IdxT>* index)
{
  ASSERT(new_vectors.extent(1) == index->dim(),
         "new_vectors should have the same dimension as the index");

  IdxT n_rows = new_vectors.extent(0);
  if (new_indices.has_value()) {
    ASSERT(n_rows == new_indices.value().extent(0),
           "new_vectors and new_indices have different number of rows");
  }

  *index = extend(handle,
                  *index,
                  new_vectors.data_handle(),
                  new_indices.has_value() ? new_indices.value().data_handle() : nullptr,
                  n_rows);
}

template <typename T, typename IdxT>
void extend(raft::resources const& handle,
            raft::host_matrix_view<const T, IdxT, raft::row_major> new_vectors,
            std::optional<raft::host_vector_view<const IdxT, IdxT>> new_indices,
            index<T, IdxT>* index)
{
  ASSERT(new_vectors.extent(1) == index->dim(),
         "new_vectors should have the same dimension as the index");

  IdxT n_rows = new_vectors.extent(0);
  if (new_indices.has_value()) {
    ASSERT(n_rows == new_indices.value().extent(0),
           "new_vectors and new_indices have different number of rows");
  }

  *index = extend(handle,
                  *index,
                  new_vectors.data_handle(),
                  new_indices.has_value() ? new_indices.value().data_handle() : nullptr,
                  n_rows);
}

}  // namespace detail
}  // namespace cuvs::neighbors::ivf_flat
