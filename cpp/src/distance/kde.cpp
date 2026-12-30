/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "kde_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuvs/distance/distance.hpp>
#include <cuvs/distance/kde.hpp>
#include <limits>
#include <optional>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_uvector.hpp>
#include <stdexcept>

namespace cuvs::distance {

namespace {

static_assert(static_cast<int>(DensityKernelType::Gaussian) == 0);
static_assert(static_cast<int>(DensityKernelType::Tophat) == 1);
static_assert(static_cast<int>(DensityKernelType::Epanechnikov) == 2);
static_assert(static_cast<int>(DensityKernelType::Exponential) == 3);
static_assert(static_cast<int>(DensityKernelType::Linear) == 4);
static_assert(static_cast<int>(DensityKernelType::Cosine) == 5);

template <typename T>
T logVn(int n)
{
  return T(0.5) * n * std::log(T(M_PI)) - std::lgamma(T(0.5) * n + T(1));
}

template <typename T>
T logSn(int n)
{
  return std::log(T(2) * T(M_PI)) + logVn<T>(n - 1);
}

template <typename T>
T norm_factor(DensityKernelType kernel, T h, int d)
{
  T factor;
  switch (kernel) {
    case DensityKernelType::Gaussian: factor = T(0.5) * d * std::log(T(2) * T(M_PI)); break;
    case DensityKernelType::Tophat: factor = logVn<T>(d); break;
    case DensityKernelType::Epanechnikov: factor = logVn<T>(d) + std::log(T(2) / T(d + 2)); break;
    case DensityKernelType::Exponential: factor = logSn<T>(d - 1) + std::lgamma(T(d)); break;
    case DensityKernelType::Linear: factor = logVn<T>(d) - std::log(T(d + 1)); break;
    case DensityKernelType::Cosine: {
      const T two_over_pi    = T(2) / T(M_PI);
      const T two_over_pi_sq = two_over_pi * two_over_pi;
      T I_prev               = two_over_pi;
      T I_curr               = two_over_pi - two_over_pi_sq;
      const int n            = d - 1;
      if (n == 0) {
        factor = std::log(I_prev) + logSn<T>(d - 1);
      } else {
        for (int j = 2; j <= n; ++j) {
          T I_next = two_over_pi - T(j) * T(j - 1) * two_over_pi_sq * I_prev;
          I_prev   = I_curr;
          I_curr   = I_next;
        }
        factor = std::log(I_curr) + logSn<T>(d - 1);
      }
    } break;
    default: throw std::invalid_argument("Unsupported kernel type");
  }
  return factor + d * std::log(h);
}

template <typename T>
int cell_tile_for_metric(DistanceType metric)
{
  int n_acc = 1;
  switch (metric) {
    case DistanceType::L2SqrtUnexpanded:
    case DistanceType::L2Expanded:
    case DistanceType::L1:
    case DistanceType::Linf:
    case DistanceType::LpUnexpanded:
    case DistanceType::Canberra:
    case DistanceType::HellingerExpanded:
    case DistanceType::JensenShannon:
    case DistanceType::HammingUnexpanded:
    case DistanceType::KLDivergence:
    case DistanceType::RusselRaoExpanded: n_acc = 1; break;
    case DistanceType::CosineExpanded: n_acc = 3; break;
    case DistanceType::CorrelationExpanded: n_acc = 5; break;
    default: throw std::invalid_argument("Unsupported distance metric for KDE");
  }
  constexpr int acc_regs = sizeof(T) / 4;
  const int raw_tile     = 128 / (n_acc * acc_regs);
  const int max_tile     = (metric == DistanceType::LpUnexpanded) ? 32 : 64;
  return raw_tile >= max_tile ? max_tile
         : raw_tile >= 32     ? 32
         : raw_tile >= 16     ? 16
         : raw_tile >= 8      ? 8
                              : 4;
}

template <typename T>
void kde_host(raft::resources const& handle,
              raft::device_matrix_view<const T, std::int64_t, raft::layout_c_contiguous> query,
              raft::device_matrix_view<const T, std::int64_t, raft::layout_c_contiguous> train,
              std::optional<raft::device_vector_view<const T, std::int64_t>> weights,
              raft::device_vector_view<T, std::int64_t> output,
              T bandwidth,
              T sum_weights,
              DensityKernelType kernel,
              DistanceType metric,
              T metric_arg)
{
  RAFT_EXPECTS(query.extent(0) <= std::numeric_limits<int>::max() &&
                 train.extent(0) <= std::numeric_limits<int>::max() &&
                 query.extent(1) <= std::numeric_limits<int>::max(),
               "n_query, n_train, and n_features must fit in int32");
  const int n_query = static_cast<int>(query.extent(0));
  const int n_train = static_cast<int>(train.extent(0));
  const int d       = static_cast<int>(query.extent(1));

  RAFT_EXPECTS(n_query > 0, "n_query must be > 0");
  RAFT_EXPECTS(n_train > 0, "n_train must be > 0");
  RAFT_EXPECTS(d > 0, "n_features must be > 0");
  RAFT_EXPECTS(bandwidth > T(0), "bandwidth must be > 0");

  const T* query_ptr   = query.data_handle();
  const T* train_ptr   = train.data_handle();
  const T* weights_ptr = weights.has_value() ? weights->data_handle() : nullptr;
  T* output_ptr        = output.data_handle();

  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  const T log_norm    = std::log(sum_weights) + norm_factor<T>(kernel, bandwidth, d);

  const int feat_tile      = std::min(64, d);
  const int threads        = (sizeof(T) == 4) ? 512 : 256;
  const int n_query_blocks = (n_query + threads - 1) / threads;
  const int cell_tile      = cell_tile_for_metric<T>(metric);
  const std::size_t smem   = static_cast<std::size_t>(feat_tile) * cell_tile * sizeof(T);

  int dev = 0, sm_count = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
  const int target_blocks   = sm_count * 4;
  int n_train_blocks        = std::max(1, target_blocks / n_query_blocks);
  const int min_train_chunk = cell_tile * 4;
  n_train_blocks            = std::min(n_train_blocks, std::max(1, n_train / min_train_chunk));

  const int kernel_code = static_cast<int>(kernel);
  if (n_train_blocks <= 1) {
    RAFT_CUDA_TRY(detail::launch_kde_tiled<T>(metric,
                                              query_ptr,
                                              train_ptr,
                                              weights_ptr,
                                              output_ptr,
                                              static_cast<T*>(nullptr),
                                              n_query,
                                              n_train,
                                              d,
                                              bandwidth,
                                              kernel_code,
                                              metric_arg,
                                              log_norm,
                                              n_train,
                                              feat_tile,
                                              n_query_blocks,
                                              1,
                                              threads,
                                              smem,
                                              stream));
  } else {
    int train_chunk = (n_train + n_train_blocks - 1) / n_train_blocks;
    train_chunk     = ((train_chunk + cell_tile - 1) / cell_tile) * cell_tile;
    n_train_blocks  = (n_train + train_chunk - 1) / train_chunk;

    const std::size_t buf_elems = static_cast<std::size_t>(n_query) * n_train_blocks;
    rmm::device_uvector<T> partial_max(buf_elems, stream);
    rmm::device_uvector<T> partial_sum(buf_elems, stream);

    RAFT_CUDA_TRY(detail::launch_kde_tiled<T>(metric,
                                              query_ptr,
                                              train_ptr,
                                              weights_ptr,
                                              partial_max.data(),
                                              partial_sum.data(),
                                              n_query,
                                              n_train,
                                              d,
                                              bandwidth,
                                              kernel_code,
                                              metric_arg,
                                              log_norm,
                                              train_chunk,
                                              feat_tile,
                                              n_query_blocks,
                                              n_train_blocks,
                                              threads,
                                              smem,
                                              stream));
    RAFT_CUDA_TRY(detail::launch_kde_reduce<T>(partial_max.data(),
                                               partial_sum.data(),
                                               output_ptr,
                                               n_query,
                                               n_train_blocks,
                                               log_norm,
                                               n_query_blocks,
                                               threads,
                                               stream));
  }
}

}  // namespace

void kde(raft::resources const& handle,
         raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> query,
         raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> train,
         std::optional<raft::device_vector_view<const float, std::int64_t>> weights,
         raft::device_vector_view<float, std::int64_t> output,
         float bandwidth,
         float sum_weights,
         DensityKernelType kernel,
         DistanceType metric,
         float metric_arg)
{
  kde_host<float>(
    handle, query, train, weights, output, bandwidth, sum_weights, kernel, metric, metric_arg);
}

void kde(raft::resources const& handle,
         raft::device_matrix_view<const double, std::int64_t, raft::layout_c_contiguous> query,
         raft::device_matrix_view<const double, std::int64_t, raft::layout_c_contiguous> train,
         std::optional<raft::device_vector_view<const double, std::int64_t>> weights,
         raft::device_vector_view<double, std::int64_t> output,
         double bandwidth,
         double sum_weights,
         DensityKernelType kernel,
         DistanceType metric,
         double metric_arg)
{
  kde_host<double>(
    handle, query, train, weights, output, bandwidth, sum_weights, kernel, metric, metric_arg);
}

}  // namespace cuvs::distance
