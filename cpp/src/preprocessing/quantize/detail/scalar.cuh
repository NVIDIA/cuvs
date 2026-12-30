/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/detail/shared_primitives.hpp"
#include "scalar_kernels.hpp"
#include <cuvs/preprocessing/quantize/scalar.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>

namespace cuvs::preprocessing::quantize::scalar::detail {

template <class T>
inline bool fp_lt(const T& a, const T& b)
{
  if constexpr (std::is_same_v<T, half>) {
    return static_cast<float>(a) < static_cast<float>(b);
  } else {
    return a < b;
  }
}

template <typename T, typename QuantI, typename TempT = double>
struct quantize_op {
  const T min_;
  const T max_;
  const QuantI q_type_min_ = std::numeric_limits<QuantI>::min();
  const QuantI q_type_max_ = std::numeric_limits<QuantI>::max();
  const TempT scalar_;
  const TempT offset_;

  explicit quantize_op(T min, T max)
    : min_(min),
      max_(max),
      scalar_(static_cast<TempT>(max_) > static_cast<TempT>(min_)
                ? ((static_cast<TempT>(q_type_max_) - static_cast<TempT>(q_type_min_)) /
                   (static_cast<TempT>(max_) - static_cast<TempT>(min_)))
                : static_cast<TempT>(1)),
      offset_(static_cast<TempT>(q_type_min_) - static_cast<TempT>(min_) * scalar_)
  {
  }

  inline QuantI operator()(const T& x) const
  {
    if (!fp_lt(min_, x)) return q_type_min_;
    if (!fp_lt(x, max_)) return q_type_max_;
    return static_cast<QuantI>(lroundf(scalar_ * static_cast<TempT>(x) + offset_));
  }

  inline T operator()(const QuantI& x) const
  {
    return static_cast<T>((static_cast<TempT>(x) - offset_) / scalar_);
  }
};

template <typename T, typename IdxT = int64_t, typename accessor>
std::tuple<T, T> quantile_min_max(
  raft::resources const& res,
  raft::mdspan<const T, raft::matrix_extent<IdxT>, raft::row_major, accessor> dataset,
  double quantile)
{
  constexpr size_t max_num_samples = 1000000;
  constexpr int seed               = 137;

  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();

  raft::random::RngState rng(seed);
  size_t n_rows        = dataset.extent(0);
  size_t dim           = dataset.extent(1);
  size_t n_sample_rows = std::min<size_t>(std::ceil(max_num_samples / dim), n_rows);

  auto subset =
    cuvs::core::detail::sample_rows(res, rng, dataset, static_cast<IdxT>(n_sample_rows));

  auto subset_size = static_cast<int64_t>(n_sample_rows * dim);

  size_t sort_ws_bytes = quantile_sort_workspace_bytes<T>(subset_size, stream);
  auto sort_ws = raft::make_device_vector<char, int64_t>(res, static_cast<int64_t>(sort_ws_bytes));
  if (!raft::resource::get_dry_run_flag(res)) {
    launch_quantile_sort<T>(
      sort_ws.data_handle(), sort_ws_bytes, subset.data_handle(), subset_size, stream);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }

  double half_quantile_pos = (0.5 + 0.5 * quantile) * subset_size;
  int64_t pos_max          = static_cast<int64_t>(std::ceil(half_quantile_pos)) - 1;
  int64_t pos_min          = subset_size - pos_max - 1;

  T minmax_h[2] = {T(0), T(1)};
  if (!raft::resource::get_dry_run_flag(res)) {
    RAFT_CUDA_TRY(cudaMemcpyAsync(
      &minmax_h[0], subset.data_handle() + pos_min, sizeof(T), cudaMemcpyDeviceToHost, stream));
    RAFT_CUDA_TRY(cudaMemcpyAsync(
      &minmax_h[1], subset.data_handle() + pos_max, sizeof(T), cudaMemcpyDeviceToHost, stream));
    raft::resource::sync_stream(res);
  }
  return {minmax_h[0], minmax_h[1]};
}

template <typename T>
cuvs::preprocessing::quantize::scalar::quantizer<T> train(
  raft::resources const& res,
  const cuvs::preprocessing::quantize::scalar::params params,
  raft::device_matrix_view<const T, int64_t> dataset)
{
  RAFT_EXPECTS(params.quantile > 0.0 && params.quantile <= 1.0,
               "quantile for scalar quantization needs to be within (0, 1] but is %f",
               params.quantile);

  auto [min, max] = detail::quantile_min_max(res, dataset, params.quantile);
  RAFT_LOG_DEBUG("quantizer train min=%lf max=%lf.", double(min), double(max));
  return cuvs::preprocessing::quantize::scalar::quantizer<T>{min, max};
}

template <typename T>
cuvs::preprocessing::quantize::scalar::quantizer<T> train(
  raft::resources const& res,
  const cuvs::preprocessing::quantize::scalar::params params,
  raft::host_matrix_view<const T, int64_t> dataset)
{
  RAFT_EXPECTS(params.quantile > 0.0 && params.quantile <= 1.0,
               "quantile for scalar quantization needs to be within (0, 1] but is %f",
               params.quantile);

  auto [min, max] = detail::quantile_min_max(res, dataset, params.quantile);
  RAFT_LOG_DEBUG("quantizer train min=%lf max=%lf.", double(min), double(max));
  return cuvs::preprocessing::quantize::scalar::quantizer<T>{min, max};
}

template <typename T, typename QuantI = int8_t>
void transform(raft::resources const& res,
               const cuvs::preprocessing::quantize::scalar::quantizer<T>& quantizer,
               raft::device_matrix_view<const T, int64_t> dataset,
               raft::device_matrix_view<QuantI, int64_t> out)
{
  if (raft::resource::get_dry_run_flag(res)) { return; }
  const int64_t n = dataset.extent(0) * dataset.extent(1);
  launch_scalar_quantize<T, QuantI>(dataset.data_handle(),
                                    out.data_handle(),
                                    n,
                                    quantizer.min_,
                                    quantizer.max_,
                                    raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename T, typename QuantI = int8_t>
void transform(raft::resources const& res,
               const cuvs::preprocessing::quantize::scalar::quantizer<T>& quantizer,
               raft::host_matrix_view<const T, int64_t> dataset,
               raft::host_matrix_view<QuantI, int64_t> out)
{
  auto main_op      = quantize_op<T, QuantI>(quantizer.min_, quantizer.max_);
  size_t n_elements = dataset.extent(0) * dataset.extent(1);

  if (raft::resource::get_dry_run_flag(res)) { return; }

#pragma omp parallel for
  for (size_t i = 0; i < n_elements; ++i) {
    out.data_handle()[i] = main_op(dataset.data_handle()[i]);
  }
}

template <typename T, typename QuantI = int8_t>
void inverse_transform(raft::resources const& res,
                       const cuvs::preprocessing::quantize::scalar::quantizer<T>& quantizer,
                       raft::device_matrix_view<const QuantI, int64_t> dataset,
                       raft::device_matrix_view<T, int64_t> out)
{
  if (raft::resource::get_dry_run_flag(res)) { return; }
  const int64_t n = dataset.extent(0) * dataset.extent(1);
  launch_scalar_dequantize<T, QuantI>(dataset.data_handle(),
                                      out.data_handle(),
                                      n,
                                      quantizer.min_,
                                      quantizer.max_,
                                      raft::resource::get_cuda_stream(res).get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename T, typename QuantI = int8_t>
void inverse_transform(raft::resources const& res,
                       const cuvs::preprocessing::quantize::scalar::quantizer<T>& quantizer,
                       raft::host_matrix_view<const QuantI, int64_t> dataset,
                       raft::host_matrix_view<T, int64_t> out)
{
  auto main_op      = quantize_op<T, QuantI>(quantizer.min_, quantizer.max_);
  size_t n_elements = dataset.extent(0) * dataset.extent(1);

  if (raft::resource::get_dry_run_flag(res)) { return; }

#pragma omp parallel for
  for (size_t i = 0; i < n_elements; ++i) {
    out.data_handle()[i] = main_op(dataset.data_handle()[i]);
  }
}

}  // namespace cuvs::preprocessing::quantize::scalar::detail
