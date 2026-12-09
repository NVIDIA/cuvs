/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../../../src/neighbors/detail/cagra/utils.hpp"
#include "../common/ann_types.hpp"
#include "../common/cuda_huge_page_resource.hpp"
#include "cuvs_ann_bench_utils.h"
#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <cuvs/core/roaring_allowlist.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/composite/index.hpp>
#include <cuvs/neighbors/dynamic_batching.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <cuvs/neighbors/nn_descent.hpp>
#include <cuvs/preprocessing/quantize/pq.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/memory_type.hpp>
#include <raft/core/operators.hpp>
#include <raft/linalg/unary_op.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cassert>
#include <chrono>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <raft/util/integer_utils.hpp>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace cuvs::bench {

namespace detail {

/** If persistent CAGRA search uses few benchmark threads, log a throughput hint once per process.
 */
inline void maybe_log_cagra_persistent_concurrency_hint(bool persistent_search)
{
  if (!persistent_search) { return; }

  const unsigned hc = std::max(1u, static_cast<unsigned>(std::thread::hardware_concurrency()));
  const unsigned bn = static_cast<unsigned>(std::max(0, benchmark_n_threads));
  if (bn >= 2u * hc) { return; }

  static std::atomic<bool> logged{false};
  bool expected = false;
  if (!logged.compare_exchange_strong(expected, true)) { return; }

  const unsigned threads_rec = 16u * hc;
  RAFT_LOG_INFO(
    "CAGRA persistent search benefits from high client concurrency (try `--mode=throughput "
    "--threads=1:%u`).",
    threads_rec);
}

/** Whether the GPU can dereference this pointer: device, managed or mapped host memory. */
inline auto is_device_accessible(const void* ptr) -> bool
{
  return raft::get_pointer_memory_info(ptr).device_pointer != nullptr;
}

/**
 * A CAGRA-padded device view of `src`.
 *
 * The view points at `src` itself if that is device-accessible and its rows already have the width
 * CAGRA requires. Otherwise `buffer` receives a single padded copy and the view points at that.
 */
template <typename T, typename SrcT>
auto make_padded_view(const raft::resources& res,
                      SrcT src,
                      raft::device_matrix<T, int64_t, raft::row_major>& buffer)
  -> cuvs::neighbors::device_padded_dataset_view<T, int64_t>
{
  if constexpr (SrcT::accessor_type::is_device_accessible) {
    if (cuvs::neighbors::matrix_row_width_matches_cagra_required(src)) {
      return cuvs::neighbors::make_device_padded_dataset_view(res, src);
    }
  }
  cuvs::neighbors::cagra::detail::copy_with_padding(res, buffer, src);
  return cuvs::neighbors::detail::make_dense_view<
    cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(
    buffer.data_handle(),
    buffer.extent(0),
    static_cast<uint32_t>(src.extent(1)),
    static_cast<uint32_t>(buffer.extent(1)));
}

/** Grow `buffers` to `size` empty matrices (device matrices are not default-constructible). */
template <typename T>
void grow_buffers(const raft::resources& res,
                  std::vector<raft::device_matrix<T, int64_t, raft::row_major>>& buffers,
                  size_t size)
{
  while (buffers.size() < size) {
    buffers.emplace_back(raft::make_device_matrix<T, int64_t>(res, 0, 0));
  }
}

/**
 * Turn a host-resident index into a searchable device index carrying only the graph.
 *
 * The graph is already in device memory, owned by `host_index`; the returned index only views it,
 * so the caller must keep `host_index` alive. The dataset is attached later, by `set_search_param`
 * or `set_search_dataset`.
 */
template <typename T, typename IdxT, typename HostIndexT>
auto to_graph_only_index(const raft::resources& res, HostIndexT& host_index)
  -> cuvs::neighbors::cagra::device_padded_index<T, IdxT>
{
  cuvs::neighbors::cagra::device_padded_index<T, IdxT> index(res, host_index.metric());
  if (host_index.graph_fd().has_value()) {
    // ACE in disk mode keeps the graph and the rows in files; hand the descriptors over instead
    // of copying anything.
    cuvs::neighbors::cagra::detail::fd_transfer::steal_disk_fds_to(res, host_index, index);
  } else {
    index.update_graph(res, host_index.graph());
  }
  return index;
}

}  // namespace detail

enum class AllocatorType { kHostPinned, kHostHugePage, kDevice };
enum class CagraBuildAlgo { kAuto, kIvfPq, kNnDescent };
enum class CagraMergeType { kPhysical, kLogical };
/** The cuVS filter class built for the dataset's query filters. */
enum class CagraFilterType {
  /** `bitset_filter`: one filter per search call. */
  kBitset,
  /** `roaring_bitmap_filter`: one allowlist per query. */
  kRoaring
};

template <typename T, typename IdxT>
class cuvs_cagra : public algo<T>, public algo_gpu {
 public:
  using index_type        = cuvs::neighbors::cagra::device_padded_index<T, IdxT>;
  using host_index_type   = cuvs::neighbors::cagra::host_standard_index<T, IdxT>;
  using search_param_base = typename algo<T>::search_param;
  using algo<T>::dim_;
  using algo<T>::metric_;

  struct search_param : public search_param_base {
    cuvs::neighbors::cagra::search_params p;
    float refine_ratio;
    AllocatorType graph_mem     = AllocatorType::kDevice;
    AllocatorType dataset_mem   = AllocatorType::kDevice;
    CagraFilterType filter_type = CagraFilterType::kBitset;
    [[nodiscard]] auto needs_dataset() const -> bool override { return true; }
    /* Dynamic batching */
    bool dynamic_batching = false;
    int64_t dynamic_batching_k;
    int64_t dynamic_batching_max_batch_size     = 4;
    double dynamic_batching_dispatch_timeout_ms = 0.01;
    size_t dynamic_batching_n_queues            = 8;
    bool dynamic_batching_conservative_dispatch = false;
  };

  struct build_param {
    // The optimal defaults depend on the dataset shape and thus only available once the build
    // function is called.
    using dataset_dependent_params = std::function<cuvs::neighbors::cagra::index_params(
      raft::matrix_extent<int64_t>, cuvs::distance::DistanceType)>;
    dataset_dependent_params cagra_params;
    std::optional<cuvs::neighbors::vpq_params> compression = std::nullopt;
    size_t num_dataset_splits                              = 1;
    CagraMergeType merge_type                              = CagraMergeType::kPhysical;
    cuvs::neighbors::cagra::merge_params merge_params;
  };

  cuvs_cagra(Metric metric, int dim, const build_param& param, int concurrent_searches = 1)
    : algo<T>(metric, dim),
      index_params_(param),

      dataset_(std::make_shared<raft::device_matrix<T, int64_t, raft::row_major>>(
        std::move(raft::make_device_matrix<T, int64_t>(handle_, 0, 0)))),
      graph_(std::make_shared<raft::device_matrix<IdxT, int64_t, raft::row_major>>(
        std::move(raft::make_device_matrix<IdxT, int64_t>(handle_, 0, 0)))),
      input_dataset_v_(
        std::make_shared<raft::device_matrix_view<const T, int64_t, raft::row_major>>(
          nullptr, 0, 0))

  {
  }

  void build(const T* dataset, size_t nrow) final;

  void set_search_param(const search_param_base& param, const void* filter_bitset) override;

  void set_query_filters(const query_filters& filters) override;
  void select_batch(size_t first_query) override;

  void set_search_dataset(const T* dataset, size_t nrow) override;

  void search(const T* queries,
              int batch_size,
              int k,
              algo_base::index_type* neighbors,
              float* distances) const override;
  void search_base(const T* queries,
                   int batch_size,
                   int k,
                   algo_base::index_type* neighbors,
                   float* distances) const;

  [[nodiscard]] auto get_sync_stream() const noexcept -> cudaStream_t override
  {
    return handle_.get_sync_stream().get();
  }

  [[nodiscard]] auto uses_stream() const noexcept -> bool override
  {
    // If the algorithm uses persistent kernel, the CPU has to synchronize by the end of computing
    // the result. Hence it guarantees the benchmark CUDA stream is empty by the end of the
    // execution. Hence we inform the benchmark to not waste the time on recording & synchronizing
    // the event.
    return !search_params_.persistent;
  }

  // to enable dataset access from GPU memory
  [[nodiscard]] auto get_preference() const -> algo_property override
  {
    algo_property property;
    property.dataset_memory_type = MemoryType::kHostMmap;
    property.query_memory_type   = MemoryType::kDevice;
    return property;
  }
  void save(const std::string& file) const override;
  void load(const std::string&) override;
  void save_to_hnswlib(const std::string& file) const;
  std::unique_ptr<algo<T>> copy() override;

  auto get_index() const -> const index_type* { return index_.get(); }

 private:
  /** Train the VPQ codebooks and create the CAGRA-Q index sharing the graph of `index_`. */
  void compress_dataset(const T* dataset, size_t nrow);

  // handle_ must go first to make sure it dies last and all memory allocated in pool
  configured_raft_resources handle_{};
  rmm::mr::pinned_host_memory_resource mr_pinned_;
  raft::mr::cuda_huge_page_resource mr_huge_page_;
  AllocatorType graph_mem_{AllocatorType::kDevice};
  AllocatorType dataset_mem_{AllocatorType::kDevice};
  float refine_ratio_;
  build_param index_params_;
  bool need_dataset_update_{true};
  cuvs::neighbors::cagra::search_params search_params_;
  std::shared_ptr<index_type> index_;
  // Owns the graph viewed by index_ when it was constructed from host memory; dropped as soon as
  // graph_ takes over in set_search_param.
  std::shared_ptr<host_index_type> host_index_;
  std::shared_ptr<raft::device_matrix<IdxT, int64_t, raft::row_major>> graph_;
  std::shared_ptr<raft::device_matrix<T, int64_t, raft::row_major>> dataset_;
  std::shared_ptr<raft::device_matrix_view<const T, int64_t, raft::row_major>> input_dataset_v_;

  std::shared_ptr<cuvs::neighbors::dynamic_batching::index<T, algo_base::index_type>>
    dynamic_batcher_;
  cuvs::neighbors::dynamic_batching::search_params dynamic_batcher_sp_{};
  int64_t dynamic_batching_max_batch_size_;
  size_t dynamic_batching_n_queues_;
  bool dynamic_batching_conservative_dispatch_;

  std::shared_ptr<cuvs::neighbors::filtering::base_filter> filter_;

  /** The filter of every search call, prepared by `set_query_filters`; shared by copies. */
  struct call_filters {
    // Roaring filters reference these allowlists; declared first so it outlives `filters`.
    std::shared_ptr<const void> keep_alive;
    size_t batch_size;
    // Indexed by call: call `c` searches the queries [c * batch_size, (c + 1) * batch_size).
    std::vector<std::shared_ptr<cuvs::neighbors::filtering::base_filter>> filters;
    // Indexed by call: `search_params::filtering_rate`; negative leaves it to the library.
    std::vector<float> filtering_rates;
  };
  std::shared_ptr<const call_filters> call_filters_;
  CagraFilterType filter_type_ = CagraFilterType::kBitset;

  /**
   * Roaring allowlists of the used filters, built from the bitsets. They don't depend on the
   * search parameters, so they are kept across `set_query_filters` calls for the same filters.
   */
  struct allowlist_cache {
    // Identify the filters the allowlists come from.
    const uint32_t* host_bitsets = nullptr;
    size_t n_rows                = 0;
    size_t n_filters             = 0;
    std::vector<std::optional<cuvs::core::roaring_allowlist>> allowlists;  // indexed by filter
  };
  std::shared_ptr<allowlist_cache> allowlists_;

  void set_bitset_filters(const query_filters& filters);
  void set_roaring_filters(const query_filters& filters);

  std::vector<std::shared_ptr<index_type>> sub_indices_;
  std::vector<std::shared_ptr<host_index_type>> sub_host_indices_;
  std::shared_ptr<std::vector<raft::device_matrix<T, int64_t, raft::row_major>>>
    sub_dataset_buffers_ =
      std::make_shared<std::vector<raft::device_matrix<T, int64_t, raft::row_major>>>();
  std::shared_ptr<cuvs::neighbors::device_vpq_dataset<half, int64_t>> vpq_dataset_;
  std::shared_ptr<cuvs::neighbors::cagra::device_pq_index<T, IdxT, half>> vpq_index_;

  inline rmm::device_async_resource_ref get_mr(AllocatorType mem_type)
  {
    switch (mem_type) {
      case (AllocatorType::kHostPinned): return mr_pinned_;
      case (AllocatorType::kHostHugePage): return mr_huge_page_;
      default: return rmm::mr::get_current_device_resource_ref();
    }
  }
};

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::build(const T* dataset, size_t nrow)
{
  auto dataset_extents = raft::make_extents<int64_t>(nrow, dim_);
  auto params          = index_params_.cagra_params(dataset_extents, parse_metric_type(metric_));
  // The host paths keep the graph only, so the index need not hold a view of the caller's rows.
  auto host_params                    = params;
  host_params.attach_dataset_on_build = false;

  auto dataset_view_host =
    raft::make_mdspan<const T, int64_t, raft::row_major, true, false>(dataset, dataset_extents);
  auto dataset_view_device =
    raft::make_mdspan<const T, int64_t, raft::row_major, false, true>(dataset, dataset_extents);
  // Pinned and managed allocations are readable by the GPU and hence take the device path, where
  // CAGRA can use them without a copy.
  bool dataset_is_on_host = !detail::is_device_accessible(dataset);
  if (index_params_.num_dataset_splits <= 1) {
    if (dataset_is_on_host) {
      // Construct the graph straight from host memory: cagra::build streams the rows in batches
      // (and dispatches to ACE when it is configured), so the dataset is not uploaded here at all.
      // The single device copy needed for search is made later, by set_search_param.
      host_index_ = std::make_shared<host_index_type>(cuvs::neighbors::cagra::build(
        handle_, host_params, cuvs::neighbors::make_host_standard_dataset_view(dataset_view_host)));
      index_ =
        std::make_shared<index_type>(detail::to_graph_only_index<T, IdxT>(handle_, *host_index_));
      // The graph moved into the index along with the file descriptors; nothing views the host
      // index any more.
      if (index_->graph_fd().has_value()) { host_index_.reset(); }
    } else {
      index_ = std::make_shared<index_type>(cuvs::neighbors::cagra::build(
        handle_, params, detail::make_padded_view<T>(handle_, dataset_view_device, *dataset_)));
      // The index views either the caller's memory or the padded copy in dataset_; either way
      // there is nothing left for set_search_param to upload.
      *input_dataset_v_    = dataset_view_device;
      need_dataset_update_ = false;
    }
  } else {
    IdxT rows_per_split =
      raft::ceildiv<IdxT>(nrow, static_cast<IdxT>(index_params_.num_dataset_splits));
    detail::grow_buffers(handle_, *sub_dataset_buffers_, index_params_.num_dataset_splits);
    for (size_t i = 0; i < index_params_.num_dataset_splits; ++i) {
      IdxT start = static_cast<IdxT>(i * rows_per_split);
      if (start >= nrow) break;
      IdxT rows        = std::min(rows_per_split, static_cast<IdxT>(nrow) - start);
      const T* sub_ptr = dataset + static_cast<size_t>(start) * dim_;
      auto sub_host =
        raft::make_host_matrix_view<const T, int64_t, raft::row_major>(sub_ptr, rows, dim_);
      auto sub_dev =
        raft::make_device_matrix_view<const T, int64_t, raft::row_major>(sub_ptr, rows, dim_);
      auto& sub_dataset_buffer = (*sub_dataset_buffers_)[i];

      auto sub_index = index_type(handle_, params.metric);
      if (index_params_.merge_type == CagraMergeType::kPhysical) {
        // Fastener reuses the input graphs. Build every split so AUTO, FASTENER, and REBUILD all
        // receive the same prepared indexes.
        if (dataset_is_on_host) {
          sub_index = cuvs::neighbors::cagra::build(
            handle_, params, detail::make_padded_view<T>(handle_, sub_host, sub_dataset_buffer));
        } else {
          sub_index = cuvs::neighbors::cagra::build(
            handle_, params, detail::make_padded_view<T>(handle_, sub_dev, sub_dataset_buffer));
        }
      }
      if (index_params_.merge_type == CagraMergeType::kLogical) {
        if (dataset_is_on_host) {
          // As in the single-split case: graph only, the rows are uploaded by set_search_dataset.
          sub_host_indices_.push_back(
            std::make_shared<host_index_type>(cuvs::neighbors::cagra::build(
              handle_, host_params, cuvs::neighbors::make_host_standard_dataset_view(sub_host))));
          sub_index = detail::to_graph_only_index<T, IdxT>(handle_, *sub_host_indices_.back());
          if (sub_index.graph_fd().has_value()) { sub_host_indices_.pop_back(); }
        } else {
          sub_index = cuvs::neighbors::cagra::build(
            handle_, params, detail::make_padded_view<T>(handle_, sub_dev, sub_dataset_buffer));
        }
      }
      sub_indices_.push_back(std::make_shared<index_type>(std::move(sub_index)));
    }
    if (index_params_.merge_type == CagraMergeType::kPhysical) {
      std::vector<index_type*> indices;
      indices.reserve(sub_indices_.size());
      for (auto& ptr : sub_indices_) {
        indices.push_back(ptr.get());
      }

      cuvs::neighbors::filtering::none_sample_filter merge_row_filter;
      int64_t merged_rows = 0;
      for (auto* index : indices) {
        merged_rows += static_cast<int64_t>(index->size());
      }
      auto const stride = static_cast<int64_t>(
        cuvs::neighbors::cagra_required_row_width<T>(static_cast<uint32_t>(dim_)));
      *dataset_                = raft::make_device_matrix<T, int64_t>(handle_, merged_rows, stride);
      auto merged_dataset_view = cuvs::neighbors::detail::make_dense_view<
        cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(
        dataset_->data_handle(), merged_rows, static_cast<uint32_t>(dim_), stride);
      index_ =
        std::make_shared<index_type>(cuvs::neighbors::cagra::merge(handle_,
                                                                   params,
                                                                   indices,
                                                                   merged_dataset_view,
                                                                   index_params_.merge_params,
                                                                   merge_row_filter));
      // The merged index holds all the rows now; drop the splits rather than keep a second copy
      // of the dataset on the device for the rest of the run.
      sub_indices_.clear();
      sub_host_indices_.clear();
      sub_dataset_buffers_->clear();
      *input_dataset_v_    = dataset_view_device;
      need_dataset_update_ = false;
    }
  }
  if (index_params_.compression.has_value()) {
    RAFT_EXPECTS(index_params_.num_dataset_splits <= 1,
                 "cagra: compression_* (CAGRA-Q) cannot be combined with num_dataset_splits > 1.");
    compress_dataset(dataset, nrow);
  }
}

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::compress_dataset(const T* dataset, size_t nrow)
{
  RAFT_EXPECTS(parse_metric_type(metric_) == cuvs::distance::DistanceType::L2Expanded,
               "cagra: compression_* (CAGRA-Q) requires the L2Expanded metric.");
  RAFT_EXPECTS(!index_->graph_fd().has_value(),
               "cagra: compression_* (CAGRA-Q) requires the graph in memory; it cannot be combined "
               "with a disk-resident (ACE) graph.");
  auto rows = static_cast<int64_t>(nrow);
  // make_vpq_dataset() reads the rows wherever they are: host-resident ones are subsampled and
  // encoded in bounded batches instead of being staged on the device.
  auto src = raft::make_device_matrix_view<const T, int64_t, raft::row_major>(dataset, rows, dim_);
  vpq_dataset_ = std::make_shared<cuvs::neighbors::device_vpq_dataset<half, int64_t>>(
    cuvs::preprocessing::quantize::pq::make_vpq_dataset(handle_, *index_params_.compression, src));
  vpq_index_ = std::make_shared<cuvs::neighbors::cagra::device_pq_index<T, IdxT, half>>(
    handle_, parse_metric_type(metric_), vpq_dataset_->view(), index_->graph());

  // Search runs on the compressed rows and the graph, so release the dense copy of the dataset.
  auto empty_dv = cuvs::neighbors::detail::make_empty_dataset_view<
    cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(this->dim_);
  *index_   = cuvs::neighbors::cagra::update_dataset(handle_, std::move(*index_), empty_dv);
  *dataset_ = raft::make_device_matrix<T, int64_t>(handle_, 0, 0);
  need_dataset_update_ = false;
}

inline auto allocator_to_string(AllocatorType mem_type) -> std::string
{
  if (mem_type == AllocatorType::kDevice) {
    return "device";
  } else if (mem_type == AllocatorType::kHostPinned) {
    return "host_pinned";
  } else if (mem_type == AllocatorType::kHostHugePage) {
    return "host_huge_page";
  }
  return "<invalid allocator type>";
}

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::set_search_param(const search_param_base& param,
                                           const void* filter_bitset)
{
  if (index_) { filter_ = make_cuvs_filter(filter_bitset, index_->size()); }
  call_filters_.reset();
  auto sp      = dynamic_cast<const search_param&>(param);
  filter_type_ = sp.filter_type;
  bool needs_dynamic_batcher_update =
    (dynamic_batching_max_batch_size_ != sp.dynamic_batching_max_batch_size) ||
    (dynamic_batching_n_queues_ != sp.dynamic_batching_n_queues) ||
    (dynamic_batching_conservative_dispatch_ != sp.dynamic_batching_conservative_dispatch);
  dynamic_batching_max_batch_size_        = sp.dynamic_batching_max_batch_size;
  dynamic_batching_n_queues_              = sp.dynamic_batching_n_queues;
  dynamic_batching_conservative_dispatch_ = sp.dynamic_batching_conservative_dispatch;
  search_params_                          = sp.p;
  refine_ratio_                           = sp.refine_ratio;
  if (sp.graph_mem != graph_mem_) {
    // Move graph to correct memory space
    graph_mem_ = sp.graph_mem;
    RAFT_LOG_DEBUG("moving graph to new memory space: %s", allocator_to_string(graph_mem_).c_str());
    // We create a new graph and copy to it from existing graph
    auto mr = get_mr(graph_mem_);

    // Create a new graph, then copy, and __only then__ replace the shared pointer.
    auto old_graph =
      index_->graph();  // view of graph_ if it exists, of an internal index member otherwise
    auto new_graph = raft::make_device_mdarray<IdxT, int64_t>(handle_, mr, old_graph.extents());
    raft::copy(new_graph.data_handle(),
               old_graph.data_handle(),
               old_graph.size(),
               raft::resource::get_cuda_stream(handle_));
    raft::resource::sync_stream(handle_);
    *graph_ = std::move(new_graph);

    // NB: update_graph() only stores a view in the index. We need to keep the graph object alive.
    index_->update_graph(handle_, make_const_mdspan(graph_->view()));
    if (vpq_index_) { vpq_index_->update_graph(handle_, make_const_mdspan(graph_->view())); }
    // graph_ owns the graph now, so release the host index that used to own it.
    host_index_.reset();
    needs_dynamic_batcher_update = true;
  }

  // CAGRA-Q searches the compressed rows in vpq_index_, so the dense dataset is never needed.
  if (!index_params_.compression.has_value() &&
      (sp.dataset_mem != dataset_mem_ || need_dataset_update_)) {
    dataset_mem_ = sp.dataset_mem;

    // First free up existing memory
    *dataset_     = raft::make_device_matrix<T, int64_t>(handle_, 0, 0);
    auto empty_dv = cuvs::neighbors::detail::make_empty_dataset_view<
      cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(this->dim_);
    *index_ = cuvs::neighbors::cagra::update_dataset(handle_, std::move(*index_), empty_dv);

    // Allocate space using the correct memory resource.
    RAFT_LOG_DEBUG("moving dataset to new memory space: %s",
                   allocator_to_string(dataset_mem_).c_str());

    auto mr = get_mr(dataset_mem_);
    cuvs::neighbors::cagra::detail::copy_with_padding(handle_, *dataset_, *input_dataset_v_, mr);

    auto dv = cuvs::neighbors::detail::make_dense_view<
      cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(
      dataset_->data_handle(), dataset_->extent(0), this->dim_, dataset_->extent(1));
    *index_ = cuvs::neighbors::cagra::update_dataset(handle_, std::move(*index_), dv);

    need_dataset_update_         = false;
    needs_dynamic_batcher_update = true;
  }

  if (index_params_.compression.has_value() && !vpq_index_) {
    // The codebooks are not part of the serialized index, so they have to be trained again after
    // load(). Unlike before, the reported build time therefore excludes the compression.
    compress_dataset(input_dataset_v_->data_handle(),
                     static_cast<size_t>(input_dataset_v_->extent(0)));
    needs_dynamic_batcher_update = true;
  }

  // dynamic batching
  if (sp.dynamic_batching) {
    RAFT_EXPECTS(!index_params_.compression.has_value(),
                 "cagra: dynamic batching is not supported together with compression_* (CAGRA-Q).");
    if (!dynamic_batcher_ || needs_dynamic_batcher_update) {
      dynamic_batcher_ =
        std::make_shared<cuvs::neighbors::dynamic_batching::index<T, algo_base::index_type>>(
          handle_,
          cuvs::neighbors::dynamic_batching::index_params{
            {},
            sp.dynamic_batching_k,
            sp.dynamic_batching_max_batch_size,
            sp.dynamic_batching_n_queues,
            sp.dynamic_batching_conservative_dispatch},
          *index_,
          search_params_,
          filter_.get());
    }
    dynamic_batcher_sp_.dispatch_timeout_ms = sp.dynamic_batching_dispatch_timeout_ms;
  } else {
    if (dynamic_batcher_) { dynamic_batcher_.reset(); }
  }

  detail::maybe_log_cagra_persistent_concurrency_hint(search_params_.persistent);
}

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::set_query_filters(const query_filters& filters)
{
  // The paths of the library that don't take these filters
  RAFT_EXPECTS(!dynamic_batcher_, "cagra: query filters can't be combined with dynamic_batching.");
  RAFT_EXPECTS(
    index_params_.num_dataset_splits <= 1 || index_params_.merge_type == CagraMergeType::kPhysical,
    "cagra: query filters can't be combined with a multi-split index searched as a logical merge.");
  // Refinement would read the base rows of the "no result" ids a filtered search can return.
  RAFT_EXPECTS(refine_ratio_ <= 1.0f,
               "cagra: query filters can't be combined with refine_ratio > 1.");
  RAFT_EXPECTS(index_ && static_cast<size_t>(index_->size()) == filters.n_rows,
               "cagra: the query filters cover %zu rows, but the index has %zu.",
               filters.n_rows,
               index_ ? static_cast<size_t>(index_->size()) : size_t{0});
  if (search_params_.persistent) {
    // The persistent kernel restarts whenever the filter changes, which would happen inside the
    // timed calls; it is only meaningful when all calls share one filter.
    bool uniform = filter_type_ == CagraFilterType::kBitset;
    for (size_t i = 1; uniform && i < filters.n_queries; i++) {
      uniform = filters.map[i] == filters.map[0];
    }
    RAFT_EXPECTS(uniform,
                 "cagra: persistent search with query filters needs filter_type 'bitset' and one "
                 "filter for all queries.");
  }

  if (filter_type_ == CagraFilterType::kBitset) {
    set_bitset_filters(filters);
  } else {
    set_roaring_filters(filters);
  }
}

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::set_bitset_filters(const query_filters& filters)
{
  // A bitset filter applies to a whole search call, so all queries of a call must share one.
  for (size_t first = 0; first < filters.n_queries; first += filters.batch_size) {
    for (size_t i = first + 1; i < first + filters.batch_size; i++) {
      if (filters.map[i] != filters.map[first]) {
        throw std::runtime_error(
          "cagra: filter_type 'bitset' needs one filter per search call, but the call of queries "
          "[" +
          std::to_string(first) + ", " + std::to_string(first + filters.batch_size) +
          ") mixes filters " + std::to_string(filters.map[first]) + " and " +
          std::to_string(filters.map[i]) +
          ". Use a batch size of 1, a query filter map that is uniform within each batch, or "
          "filter_type 'roaring'.");
      }
    }
  }

  auto result                = std::make_shared<call_filters>();
  result->batch_size         = filters.batch_size;
  const auto* device_bitsets = filters.device_bitsets();
  for (size_t first = 0; first < filters.n_queries; first += filters.batch_size) {
    auto f = filters.map[first];
    result->filters.push_back(
      std::make_shared<cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>>(
        raft::core::bitset_view<uint32_t, int64_t>(const_cast<uint32_t*>(device_bitsets[f]),
                                                   static_cast<int64_t>(filters.n_rows))));
    // The library's default rate for a bitset filter, with its clamp (`bitset_filtering_rate` in
    // cpp/src/neighbors/cagra.cuh). Passing it saves counting the bitset on the GPU in every call.
    result->filtering_rates.push_back(
      std::clamp(static_cast<float>(filters.filtering_rates[f]), 0.0f, 0.999f));
  }
  call_filters_ = std::move(result);
}

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::set_roaring_filters(const query_filters& filters)
{
  auto start = std::chrono::steady_clock::now();

  // One allowlist per filter some query uses, built from the set bits of its bitset.
  if (!allowlists_ || allowlists_->host_bitsets != filters.host_bitsets ||
      allowlists_->n_rows != filters.n_rows || allowlists_->n_filters != filters.n_filters) {
    allowlists_               = std::make_shared<allowlist_cache>();
    allowlists_->host_bitsets = filters.host_bitsets;
    allowlists_->n_rows       = filters.n_rows;
    allowlists_->n_filters    = filters.n_filters;
    allowlists_->allowlists.resize(filters.n_filters);
  }
  auto& allowlists = allowlists_->allowlists;
  std::vector<uint32_t> ids;
  size_t n_built = 0;
  for (size_t i = 0; i < filters.n_queries; i++) {
    auto f = filters.map[i];
    if (allowlists[f].has_value()) { continue; }
    const auto* bits = filters.host_bitsets + static_cast<size_t>(f) * filters.n_words;
    ids.clear();
    for (size_t w = 0; w < filters.n_words; w++) {
      for (uint32_t word = bits[w]; word != 0; word &= word - 1) {
        auto row = w * 32 + static_cast<size_t>(std::countr_zero(word));
        if (row < filters.n_rows) { ids.push_back(static_cast<uint32_t>(row)); }
      }
    }
    allowlists[f].emplace(
      cuvs::core::roaring_allowlist::from_ids(handle_,
                                              filters.n_rows,
                                              raft::make_host_vector_view<const uint32_t, int64_t>(
                                                ids.data(), static_cast<int64_t>(ids.size())),
                                              true));
    n_built++;
  }

  // One roaring_bitmap_filter per search call, from the allowlists of its queries.
  auto result        = std::make_shared<call_filters>();
  result->batch_size = filters.batch_size;
  result->keep_alive = allowlists_;
  std::vector<cuvs::core::roaring_allowlist_view> views(filters.batch_size);
  size_t filter_bytes = 0;
  for (size_t first = 0; first < filters.n_queries; first += filters.batch_size) {
    for (size_t i = 0; i < filters.batch_size; i++) {
      views[i] = allowlists[filters.map[first + i]]->view();
    }
    auto filter = std::make_shared<cuvs::neighbors::filtering::roaring_bitmap_filter>(
      handle_, std::span<const cuvs::core::roaring_allowlist_view>(views));
    filter_bytes += filter->size_bytes();
    result->filters.push_back(std::move(filter));
    // The library takes the rate of the batch's smallest allowlist, computed with the filter.
    result->filtering_rates.push_back(-1.0f);
  }
  raft::resource::sync_stream(handle_);
  call_filters_ = std::move(result);

  size_t allowlist_bytes = 0;
  size_t n_allowlists    = 0;
  for (const auto& a : allowlists) {
    if (a.has_value()) {
      allowlist_bytes += a->size_bytes();
      n_allowlists++;
    }
  }
  auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  RAFT_LOG_INFO(
    "cagra: prepared roaring filters in %.3f s: %zu allowlists (%zu built now), %zu bytes; "
    "%zu per-call filters, %zu bytes.",
    seconds,
    n_allowlists,
    n_built,
    allowlist_bytes,
    call_filters_->filters.size(),
    filter_bytes);
}

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::select_batch(size_t first_query)
{
  if (!call_filters_) { return; }
  auto call                     = first_query / call_filters_->batch_size;
  filter_                       = call_filters_->filters[call];
  search_params_.filtering_rate = call_filters_->filtering_rates[call];
}

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::set_search_dataset(const T* dataset, size_t nrow)
{
  if (index_params_.num_dataset_splits > 1 &&
      index_params_.merge_type == CagraMergeType::kLogical) {
    bool dataset_is_on_host = !detail::is_device_accessible(dataset);
    IdxT rows_per_split =
      raft::ceildiv<IdxT>(nrow, static_cast<IdxT>(index_params_.num_dataset_splits));
    detail::grow_buffers(handle_, *sub_dataset_buffers_, sub_indices_.size());
    for (size_t i = 0; i < sub_indices_.size(); ++i) {
      IdxT start = static_cast<IdxT>(i * rows_per_split);
      if (start >= nrow) break;
      IdxT rows        = std::min(rows_per_split, static_cast<IdxT>(nrow) - start);
      const T* sub_ptr = dataset + static_cast<size_t>(start) * dim_;
      auto sub_host =
        raft::make_host_matrix_view<const T, int64_t, raft::row_major>(sub_ptr, rows, dim_);
      auto sub_dev =
        raft::make_device_matrix_view<const T, int64_t, raft::row_major>(sub_ptr, rows, dim_);
      auto sub_index = sub_indices_[i].get();
      // Release the storage of this split before allocating its replacement, so that the device
      // never holds two copies of a split at once.
      auto& sub_dataset_buffer = (*sub_dataset_buffers_)[i];
      sub_dataset_buffer       = raft::make_device_matrix<T, int64_t>(handle_, 0, 0);
      if (dataset_is_on_host) {
        *sub_index = cuvs::neighbors::cagra::update_dataset(
          handle_,
          std::move(*sub_index),
          detail::make_padded_view<T>(handle_, sub_host, sub_dataset_buffer));
      } else {
        *sub_index = cuvs::neighbors::cagra::update_dataset(
          handle_,
          std::move(*sub_index),
          detail::make_padded_view<T>(handle_, sub_dev, sub_dataset_buffer));
      }
    }
    need_dataset_update_ = false;
  } else {
    bool is_vpq = index_params_.compression.has_value();
    // It can happen that we are re-using a previous algo object which already has
    // the dataset set. Check if we need update.
    if (static_cast<size_t>(input_dataset_v_->extent(0)) != nrow ||
        input_dataset_v_->data_handle() != dataset) {
      *input_dataset_v_ =
        raft::make_device_matrix_view<const T, int64_t>(dataset, nrow, this->dim_);
      need_dataset_update_ = !is_vpq;  // ignore update if this is a VPQ dataset.
    }
  }
}

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::save(const std::string& file) const
{
  if (index_params_.num_dataset_splits > 1 &&
      index_params_.merge_type == CagraMergeType::kLogical) {
    for (size_t i = 0; i < sub_indices_.size(); ++i) {
      std::string subfile = file + (i == 0 ? "" : ".subidx." + std::to_string(i));
      cuvs::neighbors::cagra::serialize(handle_, subfile, *sub_indices_[i], false);
    }
    std::ofstream f(file + ".submeta", std::ios::out);
    f << sub_indices_.size();
    f.close();
  } else {
    cuvs::neighbors::cagra::serialize(handle_, file, *index_, false);
  }
}

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::save_to_hnswlib(const std::string& file) const
{
  cuvs::neighbors::cagra::serialize_to_hnswlib(handle_, file, *index_);
}

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::load(const std::string& file)
{
  std::ifstream meta(file + ".submeta", std::ios::in);
  if (index_params_.num_dataset_splits > 1 &&
      index_params_.merge_type == CagraMergeType::kLogical && meta.good()) {
    // Load multiple sub-indices for logical merge
    size_t count;
    meta >> count;
    meta.close();
    sub_indices_.clear();
    sub_host_indices_.clear();
    for (size_t i = 0; i < count; ++i) {
      std::string subfile = file + (i == 0 ? "" : ".subidx." + std::to_string(i));
      auto sub_index      = std::make_shared<index_type>(handle_);
      cuvs::neighbors::cagra::deserialize(handle_, subfile, sub_index.get());
      sub_indices_.push_back(std::move(sub_index));
    }
  } else {
    index_ = std::make_shared<index_type>(handle_);
    cuvs::neighbors::cagra::deserialize(handle_, file, index_.get());
  }
}

template <typename T, typename IdxT>
std::unique_ptr<algo<T>> cuvs_cagra<T, IdxT>::copy()
{
  return std::make_unique<cuvs_cagra<T, IdxT>>(std::cref(*this));  // use copy constructor
}

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::search_base(
  const T* queries, int batch_size, int k, algo_base::index_type* neighbors, float* distances) const
{
  static_assert(std::is_integral_v<algo_base::index_type>);
  static_assert(std::is_integral_v<IdxT>);

  auto queries_view = raft::make_device_matrix_view<const T, int64_t>(queries, batch_size, dim_);
  auto neighbors_view =
    raft::make_device_matrix_view<algo_base::index_type, int64_t>(neighbors, batch_size, k);
  auto distances_view = raft::make_device_matrix_view<float, int64_t>(distances, batch_size, k);

  if (dynamic_batcher_) {
    cuvs::neighbors::dynamic_batching::search(handle_,
                                              dynamic_batcher_sp_,
                                              *dynamic_batcher_,
                                              queries_view,
                                              neighbors_view,
                                              distances_view);
  } else if (vpq_index_) {
    cuvs::neighbors::cagra::search(
      handle_, search_params_, *vpq_index_, queries_view, neighbors_view, distances_view, *filter_);
  } else {
    if (index_params_.num_dataset_splits <= 1 ||
        index_params_.merge_type == CagraMergeType::kPhysical) {
      cuvs::neighbors::cagra::search(
        handle_, search_params_, *index_, queries_view, neighbors_view, distances_view, *filter_);
    } else {
      if (index_params_.merge_type == CagraMergeType::kLogical) {
        // TODO: index merge must happen outside of search, otherwise what are we benchmarking?
        std::vector<index_type*> cagra_indices;
        cagra_indices.reserve(sub_indices_.size());
        for (auto& ptr : sub_indices_) {
          cagra_indices.push_back(ptr.get());
        }

        raft::resources composite_handle(handle_);
        size_t n_streams = cagra_indices.size();
        raft::resource::set_cuda_stream_pool(composite_handle,
                                             std::make_shared<rmm::cuda_stream_pool>(n_streams));

        cuvs::neighbors::composite::composite_index<T, IdxT, algo_base::index_type> composite(
          cagra_indices);
        composite.search(
          composite_handle, search_params_, queries_view, neighbors_view, distances_view);
      }
    }
  }
}

template <typename T, typename IdxT>
void cuvs_cagra<T, IdxT>::search(
  const T* queries, int batch_size, int k, algo_base::index_type* neighbors, float* distances) const
{
  static_assert(std::is_integral_v<algo_base::index_type>);
  static_assert(std::is_integral_v<IdxT>);

  auto k0                       = static_cast<size_t>(refine_ratio_ * k);
  const bool disable_refinement = k0 <= static_cast<size_t>(k);
  const raft::resources& res    = handle_;
  // NOTE: caching mem_type to reduce mutex locks
  // raft::get_device_for_address call cuda API to get the pointer properties,
  // this means it locks the context mutex for a very small amount of time.
  // In the event of thread contention (such as thousands threads), this time can actually increase.
  // Hence we try to bypass this check for repeated search calls.
  thread_local MemoryType mem_type                   = MemoryType::kDevice;
  thread_local algo_base::index_type* prev_neighbors = nullptr;
  if (prev_neighbors != neighbors) {
    prev_neighbors = neighbors;
    mem_type =
      raft::get_device_for_address(neighbors) >= 0 ? MemoryType::kDevice : MemoryType::kHostPinned;
  }

  // If dynamic batching is used and there's no sync between benchmark laps, multiple sequential
  // requests can group together. The data is copied asynchronously, and if the same intermediate
  // buffer is used for multiple requests, they can override each other's data. Hence, we need to
  // allocate as much space as required by the maximum number of sequential requests.
  auto max_dyn_grouping = dynamic_batcher_ ? raft::div_rounding_up_safe<int64_t>(
                                               dynamic_batching_max_batch_size_, batch_size) *
                                               dynamic_batching_n_queues_
                                           : 1;
  auto tmp_buf_size =
    ((disable_refinement ? 0 : (sizeof(float) + sizeof(algo_base::index_type)))) * batch_size * k0;
  auto& tmp_buf = get_tmp_buffer_from_global_pool(tmp_buf_size * max_dyn_grouping);
  thread_local static int64_t group_id = 0;
  auto* candidates_ptr                 = reinterpret_cast<algo_base::index_type*>(
    reinterpret_cast<uint8_t*>(tmp_buf.data(mem_type)) + tmp_buf_size * group_id);
  group_id = (group_id + 1) % max_dyn_grouping;
  auto* candidate_dists_ptr =
    reinterpret_cast<float*>(candidates_ptr + (disable_refinement ? 0 : batch_size * k0));

  if (disable_refinement) {
    search_base(queries, batch_size, k, neighbors, distances);
  } else {
    search_base(queries, batch_size, k0, candidates_ptr, candidate_dists_ptr);

    if (mem_type == MemoryType::kHostPinned && uses_stream()) {
      // If the algorithm uses a stream to synchronize (non-persistent kernel), but the data is in
      // the pinned host memory, we need to synchronize before the refinement operation to wait for
      // the data being available for the host.
      raft::resource::sync_stream(res);
    }

    auto candidate_ixs =
      raft::make_device_matrix_view<const algo_base::index_type, algo_base::index_type>(
        candidates_ptr, batch_size, k0);
    auto queries_v =
      raft::make_device_matrix_view<const T, algo_base::index_type>(queries, batch_size, dim_);
    refine_helper(
      res, *input_dataset_v_, queries_v, candidate_ixs, k, neighbors, distances, index_->metric());
  }
}
}  // namespace cuvs::bench
