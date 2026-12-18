/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../common/ann_types.hpp"
#include "cuvs_ann_bench_utils.h"
#include "cuvs_cagra_wrapper.h"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/directional.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/map.cuh>

#include <rmm/device_uvector.hpp>

#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace cuvs::bench {

// Device functors used as kernel template arguments must be at namespace scope: nvcc's host
// stub names them, so they cannot be private members of the wrapper class.
namespace directional_detail {

struct widen_id_op {
  __device__ auto operator()(uint32_t id) const -> int64_t
  {
    return id == UINT32_MAX ? int64_t{-1} : static_cast<int64_t>(id);
  }
};

}  // namespace directional_detail

/**
 * cuvs-bench backend for directional beam search.
 *
 * `build` constructs a CAGRA graph (configured with the usual cuvs_cagra build parameters) and then
 * the directional index over it; the CAGRA index is dropped afterwards, since the directional index
 * keeps its own copy of the graph. Both steps count towards the build time; their split is logged.
 */
template <typename T>
class cuvs_directional : public algo<T>, public algo_gpu {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, half>);

 public:
  using search_param_base = typename algo<T>::search_param;
  using index_type        = cuvs::neighbors::experimental::directional::index<T, uint32_t>;

  struct search_param : public search_param_base {
    cuvs::neighbors::experimental::directional::search_params p;
  };

  struct build_param {
    /** Parameters of the CAGRA graph the directional index extends. */
    typename cuvs_cagra<T, uint32_t>::build_param cagra;
    cuvs::neighbors::experimental::directional::index_params directional;
  };

  cuvs_directional(Metric metric, int dim, const build_param& param)
    : algo<T>(metric, dim), build_param_(param)
  {
    build_param_.directional.metric = parse_metric_type(metric);
  }

  void build(const T* dataset, size_t nrow) final;
  void set_search_param(const search_param_base& param, const void* filter_bitset) override;
  void search(const T* queries,
              int batch_size,
              int k,
              algo_base::index_type* neighbors,
              float* distances) const override;

  [[nodiscard]] auto get_sync_stream() const noexcept -> cudaStream_t override
  {
    return handle_.get_sync_stream().get();
  }

  [[nodiscard]] auto get_preference() const -> algo_property override
  {
    algo_property property;
    // A pinned index keeps nothing on the device, so keep the base vectors off it too: the build
    // reads them over the bus and the search does not read them.
    property.dataset_memory_type = build_param_.directional.memory_type == raft::memory_type::pinned
                                     ? MemoryType::kHostPinned
                                     : MemoryType::kDevice;
    property.query_memory_type   = MemoryType::kDevice;
    return property;
  }

  void save(const std::string& file) const override;
  void load(const std::string& file) override;
  std::unique_ptr<algo<T>> copy() override { return std::make_unique<cuvs_directional<T>>(*this); }

 private:
  configured_raft_resources handle_{};
  build_param build_param_;
  cuvs::neighbors::experimental::directional::search_params search_params_;
  std::shared_ptr<index_type> index_;
};

template <typename T>
void cuvs_directional<T>::build(const T* dataset, size_t nrow)
{
  namespace cagra       = cuvs::neighbors::cagra;
  namespace directional = cuvs::neighbors::experimental::directional;
  using clock           = std::chrono::steady_clock;

  if (build_param_.cagra.num_dataset_splits > 1 || build_param_.cagra.compression.has_value()) {
    throw std::runtime_error(
      "cuvs_directional: num_dataset_splits and compression_* are not supported");
  }

  const auto n_rows = static_cast<int64_t>(nrow);
  auto data         = raft::make_device_matrix_view<const T, int64_t>(dataset, n_rows, this->dim_);

  const auto t0     = clock::now();
  auto cagra_params = build_param_.cagra.cagra_params(
    raft::make_extents<int64_t>(n_rows, this->dim_), build_param_.directional.metric);
  // Only the graph is needed; the directional index rotates and stores the rows itself.
  cagra_params.attach_dataset_on_build = false;
  auto padded                          = raft::make_device_matrix<T, int64_t>(handle_, 0, 0);
  auto cagra_index =
    cagra::build(handle_, cagra_params, detail::make_padded_view<T>(handle_, data, padded));
  if (cagra_index.graph_fd().has_value()) {
    throw std::runtime_error("cuvs_directional: a disk-backed CAGRA graph (ACE) is not supported");
  }
  // Release the padded copy (if one was made) before the directional build allocates.
  padded = raft::make_device_matrix<T, int64_t>(handle_, 0, 0);
  raft::resource::sync_stream(handle_);
  const auto t1 = clock::now();

  index_ = std::make_shared<index_type>(
    directional::build(handle_, build_param_.directional, cagra_index.graph(), data));
  raft::resource::sync_stream(handle_);
  const auto t2 = clock::now();

  RAFT_LOG_INFO("cuvs_directional build: CAGRA graph %.3f s, directional index %.3f s",
                std::chrono::duration<double>(t1 - t0).count(),
                std::chrono::duration<double>(t2 - t1).count());
}

template <typename T>
void cuvs_directional<T>::set_search_param(const search_param_base& param,
                                           const void* filter_bitset)
{
  if (filter_bitset != nullptr) {
    throw std::runtime_error("cuvs_directional: filtering is not supported");
  }
  search_params_ = dynamic_cast<const search_param&>(param).p;
}

template <typename T>
void cuvs_directional<T>::search(
  const T* queries, int batch_size, int k, algo_base::index_type* neighbors, float* distances) const
{
  static_assert(sizeof(algo_base::index_type) == sizeof(int64_t));
  auto stream = raft::resource::get_cuda_stream(handle_);

  // The index returns uint32_t IDs; widen them into the benchmark's int64_t output. Not-found
  // entries (UINT32_MAX) map to -1.
  rmm::device_uvector<uint32_t> ids(static_cast<size_t>(batch_size) * k, stream);
  cuvs::neighbors::experimental::directional::search(
    handle_,
    search_params_,
    *index_,
    raft::make_device_matrix_view<const T, int64_t>(queries, batch_size, this->dim_),
    raft::make_device_matrix_view<uint32_t, int64_t>(ids.data(), batch_size, k),
    raft::make_device_matrix_view<float, int64_t>(distances, batch_size, k));
  raft::linalg::map(handle_,
                    raft::make_device_vector_view<int64_t, int64_t>(
                      reinterpret_cast<int64_t*>(neighbors), ids.size()),
                    directional_detail::widen_id_op{},
                    raft::make_device_vector_view<const uint32_t, int64_t>(ids.data(), ids.size()));
}

template <typename T>
void cuvs_directional<T>::save(const std::string& file) const
{
  cuvs::neighbors::experimental::directional::serialize(handle_, file, *index_);
}

template <typename T>
void cuvs_directional<T>::load(const std::string& file)
{
  index_ = std::make_shared<index_type>(handle_, build_param_.directional.metric);
  cuvs::neighbors::experimental::directional::deserialize(
    handle_, file, index_.get(), build_param_.directional.memory_type);
}

}  // namespace cuvs::bench
