/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../common/ann_types.hpp"
#include "../common/conf.hpp"
#include "../common/range_groundtruth.hpp"
#include "cuvs_ann_bench_utils.h"
#include "cuvs_range_utils.hpp"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <cuvs/neighbors/range_search.hpp>
#include <raft/core/copy.hpp>
#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/unary_op.cuh>
#include <raft/util/cudart_utils.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace cuvs::bench {

template <typename T, typename IdxT>
class cuvs_ivf_flat : public algo<T>, public algo_gpu {
 public:
  using search_param_base = typename algo<T>::search_param;

  struct search_param : public search_param_base {
    cuvs::neighbors::ivf_flat::search_params ivf_flat_params;
    /** Range search: the probe margin of every query; empty probes every list. */
    std::optional<float> probe_margin{std::nullopt};
    /** Range search: probe by the margins calibrated when the index was built. */
    bool calibrated = false;
    /** Range search: replay each batch size's call from a CUDA graph (captured on first use). */
    bool cuda_graph = false;
    /** Range search: at most `max_k` pairs per query (0: no cap; see "Result cap"). */
    int64_t max_k = 0;
    /** Range search: which pairs a capped row holds (any `max_k`, or the `max_k` best). */
    cuvs::neighbors::range_select select = cuvs::neighbors::range_select::any;
  };

  using build_param = cuvs::neighbors::ivf_flat::index_params;

  cuvs_ivf_flat(Metric metric, int dim, const build_param& param)
    : algo<T>(metric, dim), index_params_(param), dimension_(dim)
  {
    index_params_.metric                         = parse_metric_type(metric);
    index_params_.conservative_memory_allocation = true;
    RAFT_CUDA_TRY(cudaGetDevice(&device_));
  }

  void build(const T* dataset, size_t nrow) final;

  void set_search_param(const search_param_base& param, const void* filter_bitset) override;

  void search(const T* queries,
              int batch_size,
              int k,
              algo_base::index_type* neighbors,
              float* distances) const override;

  [[nodiscard]] auto supports_range_search() const -> bool override { return true; }
  [[nodiscard]] auto range_counters() const -> std::vector<std::pair<std::string, double>> override
  {
    if (!use_range_calibration_ || !range_calibration_.has_value()) { return {}; }
    // 0: gap rule, 1: cap rule (the rule calibration chose).
    return {{"probe_rule",
             range_calibration_->rule == cuvs::neighbors::range_probe_rule::cap ? 1.0 : 0.0}};
  }

  /**
   * Calibrate the range-search probe margins after the build, at the dataset's range radii, from
   * the tuning queries and ground truth of the dataset's `range` block.
   */
  void set_range_calibration_params(cuvs::neighbors::range_calibration_params params)
  {
    range_calibration_params_ = std::move(params);
  }

  auto range_search(const range_query_t<T>* queries,
                    int batch_size,
                    const float* radii,
                    int64_t* row_offsets,
                    algo_base::index_type* indices,
                    float* distances,
                    int64_t capacity) const -> range_search_output override;

  [[nodiscard]] auto get_sync_stream() const noexcept -> cudaStream_t override
  {
    return handle_.get_sync_stream().get();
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
  std::unique_ptr<algo<T>> copy() override;
  [[nodiscard]] auto estimate_work(int n_queries, int k) const -> work_estimate override;

 private:
  // handle_ must go first to make sure it dies last and all memory allocated in pool
  configured_raft_resources handle_{};
  build_param index_params_;
  cuvs::neighbors::ivf_flat::search_params search_params_;
  std::shared_ptr<cuvs::neighbors::ivf_flat::index<T, IdxT>> index_;
  int device_;
  int dimension_;

  std::shared_ptr<cuvs::neighbors::filtering::base_filter> filter_;

  // Range search: the probe margin (one value for every query) on the device, and the storage of
  // answers that did not fit the benchmark's buffers (owned by each copy of the wrapper).
  std::shared_ptr<rmm::device_uvector<float>> probe_margin_;
  std::optional<cuvs::neighbors::range_calibration_params> range_calibration_params_;
  std::optional<cuvs::neighbors::range_calibration> range_calibration_;
  bool use_range_calibration_ = false;

  void calibrate_range();
  using csr_type = raft::device_csr_matrix<float, int64_t, int64_t, int64_t>;
  mutable std::shared_ptr<csr_type> range_fallback_;
  // Per-list spreads of a cap-rule calibration, on the device.
  mutable std::shared_ptr<rmm::device_uvector<float>> list_spreads_;
  bool range_graph_                           = false;
  int64_t range_max_k_                        = 0;  // result cap of the range searches (0: none)
  cuvs::neighbors::range_select range_select_ = cuvs::neighbors::range_select::any;
  mutable std::shared_ptr<range_call_state<range_query_t<T>>> range_state_;
};

template <typename T, typename IdxT>
void cuvs_ivf_flat<T, IdxT>::build(const T* dataset, size_t nrow)
{
  index_ = std::make_shared<cuvs::neighbors::ivf_flat::index<T, IdxT>>(
    std::move(cuvs::neighbors::ivf_flat::build(
      handle_,
      index_params_,
      raft::make_host_matrix_view<const T, int64_t>(dataset, nrow, dimension_))));
  // Note: internally the IVF-Flat build works with simple pointers, and accepts both host and
  // device pointer. Therefore, although we provide here a host_mdspan, this works with device
  // pointer too.
  if (range_calibration_params_.has_value()) { calibrate_range(); }
}

template <typename T, typename IdxT>
void cuvs_ivf_flat<T, IdxT>::calibrate_range()
{
  using query_type   = range_query_t<T>;
  const auto& ds     = configuration::singleton().get_dataset_conf();
  const bool has_all = ds.range.has_value() && ds.range->tune_query_file.has_value() &&
                       ds.range->tune_groundtruth_file.has_value();
  if (!has_all) {
    throw std::runtime_error(
      "range calibration needs the dataset's range.tune_query_file and "
      "range.tune_groundtruth_file");
  }
  auto params = *range_calibration_params_;
  if (params.radii.empty()) {
    for (const auto& r : ds.range->radii) {
      if (r.radius.has_value()) { params.radii.push_back(*r.radius); }
    }
  }
  size_t nq = 0, dim = 0;
  auto h_queries = read_range_queries<query_type>(*ds.range->tune_query_file, nq, dim);
  auto gt        = read_range_csr(*ds.range->tune_groundtruth_file);
  if (gt.offsets.size() != nq + 1) {
    throw std::runtime_error(
      "range calibration: the tuning ground truth does not match the queries");
  }
  auto stream    = raft::resource::get_cuda_stream(handle_);
  auto queries   = raft::make_device_matrix<query_type, int64_t>(handle_, nq, dim);
  auto offsets   = raft::make_device_vector<int64_t, int64_t>(handle_, gt.offsets.size());
  auto ids       = raft::make_device_vector<int64_t, int64_t>(handle_, gt.ids.size());
  auto distances = raft::make_device_vector<float, int64_t>(handle_, gt.distances.size());
  raft::copy(queries.data_handle(), h_queries.data(), h_queries.size(), stream);
  raft::copy(offsets.data_handle(), gt.offsets.data(), gt.offsets.size(), stream);
  raft::copy(ids.data_handle(), gt.ids.data(), gt.ids.size(), stream);
  raft::copy(distances.data_handle(), gt.distances.data(), gt.distances.size(), stream);
  range_calibration_ =
    cuvs::neighbors::ivf_flat::calibrate_range(handle_,
                                               params,
                                               *index_,
                                               raft::make_const_mdspan(queries.view()),
                                               raft::make_const_mdspan(offsets.view()),
                                               raft::make_const_mdspan(ids.view()),
                                               raft::make_const_mdspan(distances.view()));
  raft::resource::sync_stream(handle_);
}

template <typename T, typename IdxT>
void cuvs_ivf_flat<T, IdxT>::set_search_param(const search_param_base& param,
                                              const void* filter_bitset)
{
  filter_        = make_cuvs_filter(filter_bitset, index_->size());
  auto sp        = dynamic_cast<const search_param&>(param);
  search_params_ = sp.ivf_flat_params;
  assert(search_params_.n_probes <= index_params_.n_lists);
  probe_margin_.reset();
  use_range_calibration_ = sp.calibrated;
  range_graph_           = sp.cuda_graph;
  if (sp.max_k < 0) { throw std::runtime_error("max_k must not be negative (0: no cap)"); }
  range_max_k_  = sp.max_k;
  range_select_ = sp.select;
  if (sp.calibrated && sp.probe_margin.has_value()) {
    throw std::runtime_error("give either probe_margin or calibrated, not both");
  }
  if (sp.calibrated && !range_calibration_.has_value()) {
    throw std::runtime_error(
      "the index has no range calibration: build it with the calibrate build parameter");
  }
  if (sp.probe_margin.has_value()) {
    auto stream   = raft::resource::get_cuda_stream(handle_);
    probe_margin_ = std::make_shared<rmm::device_uvector<float>>(1, stream);
    raft::copy(probe_margin_->data(), &sp.probe_margin.value(), 1, stream);
    raft::resource::sync_stream(handle_);
  }
}

template <typename T, typename IdxT>
void cuvs_ivf_flat<T, IdxT>::save(const std::string& file) const
{
  cuvs::neighbors::ivf_flat::serialize(handle_, file, *index_);
  if (range_calibration_.has_value()) {
    std::ofstream os(file + ".range_calibration", std::ios::binary);
    cuvs::neighbors::serialize_range_calibration(handle_, os, *range_calibration_);
  }
  return;
}

template <typename T, typename IdxT>
void cuvs_ivf_flat<T, IdxT>::load(const std::string& file)
{
  index_ =
    std::make_shared<cuvs::neighbors::ivf_flat::index<T, IdxT>>(handle_, index_params_, this->dim_);

  cuvs::neighbors::ivf_flat::deserialize(handle_, file, index_.get());
  range_calibration_.reset();
  std::ifstream is(file + ".range_calibration", std::ios::binary);
  if (is) {
    range_calibration_.emplace();
    cuvs::neighbors::deserialize_range_calibration(handle_, is, &*range_calibration_);
  }
  return;
}

template <typename T, typename IdxT>
std::unique_ptr<algo<T>> cuvs_ivf_flat<T, IdxT>::copy()
{
  auto c = std::make_unique<cuvs_ivf_flat<T, IdxT>>(*this);  // use copy constructor
  c->range_fallback_.reset();                                // per-copy range output storage
  c->range_state_.reset();
  c->list_spreads_.reset();
  return c;
}

template <typename T, typename IdxT>
auto cuvs_ivf_flat<T, IdxT>::estimate_work(int n_queries, int k) const -> work_estimate
{
  // No estimate for filtered searches: how much data they load is not known.
  if (filter_->get_filter_type() != cuvs::neighbors::filtering::FilterType::None) { return {}; }

  const double nlist  = index_->n_lists();
  const double nprobe = std::min<double>(search_params_.n_probes, nlist);
  const double n_rows = index_->size();
  const double dim    = dimension_;

  // Average number of vectors in one list (the lists are assumed to be equal-sized).
  const double average_cluster_size = n_rows / nlist;

  // Distance comparisons per query in the fine search: one per vector in the probed clusters.
  const double comparisons_per_query = nprobe * average_cluster_size;

  // Coarse search over the centroids + fine search over the probed lists.
  const double flops = 2.0 * n_queries * dim * (nlist + comparisons_per_query);

  // Expected number of distinct clusters probed in the batch if each query picks nprobe clusters
  // uniformly at random. We assume that each of them is read once per batch. This is the ideal
  // case: unlike IVF-PQ, the IVF-Flat search does not sort the probes by cluster ID, so queries
  // that share a cluster may read it more than once, and the real traffic may be higher. We also
  // assume that the centroids are read once per batch.
  const double distinct_clusters_probed = nlist * (1.0 - std::pow(1.0 - nprobe / nlist, n_queries));
  const size_t bytes =
    sizeof(float) * nlist * dim +
    sizeof(T) * (distinct_clusters_probed * average_cluster_size * dim + n_queries * dim) +
    static_cast<size_t>(n_queries) * k * (sizeof(float) + sizeof(algo_base::index_type));
  return work_estimate{flops, bytes};
}

template <typename T, typename IdxT>
void cuvs_ivf_flat<T, IdxT>::search(
  const T* queries, int batch_size, int k, algo_base::index_type* neighbors, float* distances) const
{
  static_assert(std::is_integral_v<algo_base::index_type>);
  static_assert(std::is_integral_v<IdxT>);

  IdxT* neighbors_idx_t;
  std::optional<rmm::device_uvector<IdxT>> neighbors_storage{std::nullopt};
  if constexpr (sizeof(IdxT) == sizeof(algo_base::index_type)) {
    neighbors_idx_t = reinterpret_cast<IdxT*>(neighbors);
  } else {
    neighbors_storage.emplace(batch_size * k, raft::resource::get_cuda_stream(handle_));
    neighbors_idx_t = neighbors_storage->data();
  }
  cuvs::neighbors::ivf_flat::search(
    handle_,
    search_params_,
    *index_,
    raft::make_device_matrix_view<const T, int64_t>(queries, batch_size, index_->dim()),
    raft::make_device_matrix_view<IdxT, int64_t>(neighbors_idx_t, batch_size, k),
    raft::make_device_matrix_view<float, int64_t>(distances, batch_size, k),
    *filter_);
  if constexpr (sizeof(IdxT) != sizeof(algo_base::index_type)) {
    raft::linalg::unaryOp(neighbors,
                          neighbors_idx_t,
                          batch_size * k,
                          raft::cast_op<algo_base::index_type>(),
                          raft::resource::get_cuda_stream(handle_));
  }
}

template <typename T, typename IdxT>
auto cuvs_ivf_flat<T, IdxT>::range_search(const range_query_t<T>* queries,
                                          int batch_size,
                                          const float* radii,
                                          int64_t* row_offsets,
                                          algo_base::index_type* indices,
                                          float* distances,
                                          int64_t capacity) const -> range_search_output
{
  static_assert(std::is_same_v<IdxT, int64_t>, "range search returns int64 indices");
  using query_type = range_query_t<T>;
  auto stream      = raft::resource::get_cuda_stream(handle_);
  auto r           = raft::make_device_vector_view<const float, int64_t>(radii, batch_size);
  if (!range_state_) { range_state_ = std::make_shared<range_call_state<query_type>>(); }
  const float* m_ptr = nullptr;
  int64_t n_m        = 0;
  if (probe_margin_) {
    m_ptr = probe_margin_->data();
    n_m   = 1;
  } else if (use_range_calibration_) {
    // A cap-rule calibration (list-adaptive) also needs the per-list spreads in the search.
    const bool cap = range_calibration_->rule == cuvs::neighbors::range_probe_rule::cap;
    if (cap && !list_spreads_) {
      list_spreads_ = std::make_shared<rmm::device_uvector<float>>(
        range_calibration_->list_spreads.size(), stream);
    }
    m_ptr = range_state_->margins(radii, batch_size, stream.get(), [&](float* out) {
      auto m = raft::make_device_vector_view<float, int64_t>(out, batch_size);
      if (cap) {
        cuvs::neighbors::compute_probe_margins(handle_,
                                               *range_calibration_,
                                               r,
                                               m,
                                               raft::make_device_vector_view<float, int64_t>(
                                                 list_spreads_->data(), list_spreads_->size()));
      } else {
        cuvs::neighbors::compute_probe_margins(handle_, *range_calibration_, r, m);
      }
    });
    n_m   = batch_size;
  }
  cuvs::neighbors::ivf_flat::range_search_params params;
  params.max_k        = range_max_k_;
  params.select       = range_select_;
  range_state_->max_k = range_max_k_;
  if (use_range_calibration_ && list_spreads_ &&
      range_calibration_->rule == cuvs::neighbors::range_probe_rule::cap) {
    params.probe_list_spreads = raft::make_device_vector_view<const float, int64_t>(
      list_spreads_->data(), list_spreads_->size());
  }
  auto& res = const_cast<raft::resources&>(static_cast<const raft::resources&>(handle_));
  auto call = range_state_->call(
    res,
    range_graph_,
    queries,
    batch_size,
    index_->dim(),
    radii,
    m_ptr,
    n_m,
    row_offsets,
    indices,
    distances,
    capacity,
    [&](const query_type* qp, const float* rp, const float* mp, int64_t* d_n, auto* d_status) {
      std::optional<raft::device_vector_view<const float, int64_t>> margins = std::nullopt;
      if (mp != nullptr) { margins = raft::make_device_vector_view<const float, int64_t>(mp, n_m); }
      cuvs::neighbors::ivf_flat::range_search(
        res,
        params,
        *index_,
        raft::make_device_matrix_view<const query_type, int64_t>(qp, batch_size, index_->dim()),
        raft::make_device_vector_view<const float, int64_t>(rp, batch_size),
        margins,
        raft::make_device_vector_view<int64_t, int64_t>(row_offsets, batch_size + 1),
        raft::make_device_vector_view<int64_t, int64_t>(indices, capacity),
        std::make_optional(raft::make_device_vector_view<float, int64_t>(distances, capacity)),
        raft::make_device_scalar_view<int64_t>(d_n),
        std::make_optional(raft::make_device_vector_view<cuvs::neighbors::range_status, int64_t>(
          d_status, batch_size)),
        *filter_);
    });
  const int64_t n       = call.n_neighbors;
  const int64_t n_rerun = call.n_incomplete;
  if (n_rerun == 0) { return {row_offsets, indices, distances, n, 0, 0, 0, call.n_truncated, 0}; }
  // Some queries did not complete: search only those again (owning form, on the sub-batch) and
  // merge their rows with the others.
  auto merged = range_state_->search_incomplete(
    res,
    batch_size,
    index_->dim(),
    queries,
    radii,
    m_ptr,
    n_m,
    row_offsets,
    indices,
    distances,
    [&](const query_type* qs, const float* rs, const float* ms, int64_t n_sub) {
      std::optional<raft::device_vector_view<const float, int64_t>> sub_margins = std::nullopt;
      if (ms != nullptr) {
        sub_margins = raft::make_device_vector_view<const float, int64_t>(ms, n_m == 1 ? 1 : n_sub);
      }
      range_fallback_ =
        std::make_shared<csr_type>(raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(
          handle_, n_sub, static_cast<int64_t>(index_->size())));
      auto q_sub =
        raft::make_device_matrix_view<const query_type, int64_t>(qs, n_sub, index_->dim());
      auto r_sub = raft::make_device_vector_view<const float, int64_t>(rs, n_sub);
      cuvs::neighbors::ivf_flat::range_search(
        handle_, params, *index_, q_sub, r_sub, sub_margins, *range_fallback_, *filter_);
      auto structure = range_fallback_->structure_view();
      typename range_call_state<query_type>::csr_rows out;
      out.row_offsets = structure.get_indptr().data();
      out.indices     = structure.get_indices().data();
      out.distances   = range_fallback_->get_elements().data();
      out.n_neighbors = structure.get_nnz();
      return out;
    });
  return {merged.row_offsets,
          merged.indices,
          merged.distances,
          merged.n_neighbors,
          static_cast<int64_t>(n_rerun),
          call.n_overflow,
          call.n_band,
          call.n_truncated + merged.n_truncated,
          0};  // IVF-Flat totals are exact
}
}  // namespace cuvs::bench
