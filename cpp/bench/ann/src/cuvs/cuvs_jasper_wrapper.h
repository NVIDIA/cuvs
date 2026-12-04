/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../common/ann_types.hpp"
#include "cuvs_ann_bench_utils.h"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/jasper.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/linalg/map.cuh>

#include <rmm/device_uvector.hpp>

#include <memory>
#include <string>
#include <type_traits>

namespace cuvs::bench {

// Device functors used as kernel template arguments must be at namespace scope: nvcc's host
// stub names them, so they cannot be private members of the wrapper class.
namespace jasper_detail {

struct widen_id_op {
  __device__ auto operator()(uint32_t id) const -> int64_t
  {
    return id == UINT32_MAX ? int64_t{-1} : static_cast<int64_t>(id);
  }
};

template <typename T>
struct to_half_op {
  __device__ auto operator()(T x) const -> half { return static_cast<half>(x); }
};

}  // namespace jasper_detail

/**
 * cuvs-bench backend for Jasper. Jasper stores fp16; float datasets and queries are converted on
 * the GPU before build and search. Only build and search are benchmarked here; updates are
 * measured separately.
 */
template <typename T>
class cuvs_jasper : public algo<T>, public algo_gpu {
  static_assert(std::is_same_v<T, float> || std::is_same_v<T, half>);

 public:
  using search_param_base = typename algo<T>::search_param;
  using index_type        = cuvs::neighbors::jasper::index<half, uint32_t>;

  struct search_param : public search_param_base {
    cuvs::neighbors::jasper::search_params p;
  };

  using build_param = cuvs::neighbors::jasper::index_params;

  cuvs_jasper(Metric metric, int dim, const build_param& param)
    : algo<T>(metric, dim), index_params_(param), dimension_(dim)
  {
    index_params_.metric = parse_metric_type(metric);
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
    property.dataset_memory_type = MemoryType::kDevice;
    property.query_memory_type   = MemoryType::kDevice;
    return property;
  }

  void save(const std::string& file) const override;
  void load(const std::string& file) override;
  std::unique_ptr<algo<T>> copy() override { return std::make_unique<cuvs_jasper<T>>(*this); }

 private:
  /** Device rows as half, converting float input into `scratch`. */
  auto as_half(const T* data, int64_t rows, rmm::device_uvector<half>& scratch) const
    -> raft::device_matrix_view<const half, int64_t, raft::row_major>
  {
    if constexpr (std::is_same_v<T, half>) {
      return raft::make_device_matrix_view<const half, int64_t>(data, rows, dimension_);
    } else {
      scratch.resize(rows * dimension_, raft::resource::get_cuda_stream(handle_));
      raft::linalg::map(
        handle_,
        raft::make_device_vector_view<half, int64_t>(scratch.data(), scratch.size()),
        jasper_detail::to_half_op<T>{},
        raft::make_device_vector_view<const T, int64_t>(data, scratch.size()));
      return raft::make_device_matrix_view<const half, int64_t>(scratch.data(), rows, dimension_);
    }
  }

  configured_raft_resources handle_{};
  build_param index_params_;
  cuvs::neighbors::jasper::search_params search_params_;
  std::shared_ptr<index_type> index_;
  int dimension_;
  std::shared_ptr<cuvs::neighbors::filtering::base_filter> filter_;
};

template <typename T>
void cuvs_jasper<T>::build(const T* dataset, size_t nrow)
{
  rmm::device_uvector<half> scratch(0, raft::resource::get_cuda_stream(handle_));
  auto data = as_half(dataset, static_cast<int64_t>(nrow), scratch);
  index_ =
    std::make_shared<index_type>(cuvs::neighbors::jasper::build(handle_, index_params_, data));
}

template <typename T>
void cuvs_jasper<T>::set_search_param(const search_param_base& param, const void* filter_bitset)
{
  filter_        = make_cuvs_filter(filter_bitset, index_->next_id());
  search_params_ = dynamic_cast<const search_param&>(param).p;
}

template <typename T>
void cuvs_jasper<T>::search(
  const T* queries, int batch_size, int k, algo_base::index_type* neighbors, float* distances) const
{
  static_assert(sizeof(algo_base::index_type) == sizeof(int64_t));
  auto stream = raft::resource::get_cuda_stream(handle_);
  rmm::device_uvector<half> scratch(0, stream);
  auto q = as_half(queries, batch_size, scratch);

  // Jasper returns uint32_t IDs; widen them into the benchmark's int64_t output. Not-found
  // entries (UINT32_MAX) map to -1.
  rmm::device_uvector<uint32_t> ids(static_cast<size_t>(batch_size) * k, stream);
  cuvs::neighbors::jasper::search(
    handle_,
    search_params_,
    *index_,
    q,
    raft::make_device_matrix_view<uint32_t, int64_t>(ids.data(), batch_size, k),
    raft::make_device_matrix_view<float, int64_t>(distances, batch_size, k),
    *filter_);
  raft::linalg::map(handle_,
                    raft::make_device_vector_view<int64_t, int64_t>(
                      reinterpret_cast<int64_t*>(neighbors), ids.size()),
                    jasper_detail::widen_id_op{},
                    raft::make_device_vector_view<const uint32_t, int64_t>(ids.data(), ids.size()));
}

template <typename T>
void cuvs_jasper<T>::save(const std::string& file) const
{
  cuvs::neighbors::jasper::serialize(handle_, file, *index_);
}

template <typename T>
void cuvs_jasper<T>::load(const std::string& file)
{
  index_ = std::make_shared<index_type>(handle_, index_params_.metric);
  cuvs::neighbors::jasper::deserialize(handle_, file, index_.get());
}

}  // namespace cuvs::bench
