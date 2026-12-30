/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.hpp"
#include "coo_spmv_strategies/dense_smem_strategy.cuh"
#include "coo_spmv_strategies/hash_strategy.cuh"

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <cstddef>

namespace cuvs {
namespace distance {
namespace detail {
namespace sparse {

template <typename value_idx,
          typename value_t,
          int threads_per_block = 1024,
          typename product_f,
          typename accum_f,
          typename write_f,
          typename strategy_t>
inline void balanced_coo_pairwise_generalized_spmv(
  value_t* out_dists,
  const distances_config_t<value_idx, value_t>& config_,
  value_idx* coo_rows_b,
  product_f product_func,
  accum_f accum_func,
  write_f write_func,
  strategy_t strategy,
  int chunk_size = 500000)
{
  const size_t n_bytes =
    static_cast<size_t>(config_.a_nrows) * static_cast<size_t>(config_.b_nrows) * sizeof(value_t);
  RAFT_CUDA_TRY(
    cudaMemsetAsync(out_dists, 0, n_bytes, raft::resource::get_cuda_stream(config_.handle).get()));

  strategy.dispatch(out_dists, coo_rows_b, product_func, accum_func, write_func, chunk_size);
};

template <typename value_idx,
          typename value_t,
          int threads_per_block = 1024,
          typename product_f,
          typename accum_f,
          typename write_f>
inline void balanced_coo_pairwise_generalized_spmv(
  value_t* out_dists,
  const distances_config_t<value_idx, value_t>& config_,
  value_idx* coo_rows_b,
  product_f product_func,
  accum_f accum_func,
  write_f write_func,
  int chunk_size = 500000)
{
  const size_t n_bytes =
    static_cast<size_t>(config_.a_nrows) * static_cast<size_t>(config_.b_nrows) * sizeof(value_t);
  RAFT_CUDA_TRY(
    cudaMemsetAsync(out_dists, 0, n_bytes, raft::resource::get_cuda_stream(config_.handle).get()));

  int max_cols = max_cols_per_block<value_idx, value_t>();

  if (max_cols > config_.a_ncols) {
    dense_smem_strategy<value_idx, value_t, threads_per_block> strategy(config_);
    strategy.dispatch(out_dists, coo_rows_b, product_func, accum_func, write_func, chunk_size);
  } else {
    hash_strategy<value_idx, value_t, threads_per_block> strategy(config_);
    strategy.dispatch(out_dists, coo_rows_b, product_func, accum_func, write_func, chunk_size);
  }
};

template <typename value_idx,
          typename value_t,
          int threads_per_block = 1024,
          typename product_f,
          typename accum_f,
          typename write_f,
          typename strategy_t>
inline void balanced_coo_pairwise_generalized_spmv_rev(
  value_t* out_dists,
  const distances_config_t<value_idx, value_t>& config_,
  value_idx* coo_rows_a,
  product_f product_func,
  accum_f accum_func,
  write_f write_func,
  strategy_t strategy,
  int chunk_size = 500000)
{
  strategy.dispatch_rev(out_dists, coo_rows_a, product_func, accum_func, write_func, chunk_size);
};

template <typename value_idx,
          typename value_t,
          int threads_per_block = 1024,
          typename product_f,
          typename accum_f,
          typename write_f>
inline void balanced_coo_pairwise_generalized_spmv_rev(
  value_t* out_dists,
  const distances_config_t<value_idx, value_t>& config_,
  value_idx* coo_rows_a,
  product_f product_func,
  accum_f accum_func,
  write_f write_func,
  int chunk_size = 500000)
{
  // try dense first
  int max_cols = max_cols_per_block<value_idx, value_t>();

  if (max_cols > config_.b_ncols) {
    dense_smem_strategy<value_idx, value_t, threads_per_block> strategy(config_);
    strategy.dispatch_rev(out_dists, coo_rows_a, product_func, accum_func, write_func, chunk_size);
  } else {
    hash_strategy<value_idx, value_t, threads_per_block> strategy(config_);
    strategy.dispatch_rev(out_dists, coo_rows_a, product_func, accum_func, write_func, chunk_size);
  }
};

}  // namespace sparse
}  // namespace detail
}  // namespace distance
}  // namespace cuvs
