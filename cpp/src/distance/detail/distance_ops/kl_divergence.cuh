/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstddef>
#include <raft/core/operators.hpp>  // raft::log
#ifdef __CUDACC__
#ifdef __CUDACC__
#include <raft/util/cuda_dev_essentials.cuh>
#endif  // DI
#endif

namespace cuvs::distance::detail::ops {

/**
 * @brief the KL Divergence distance matrix calculation
 *
 * It computes the following equation:
 *
 *   c_ij = 0.5 * sum(x * log (x / y));
 */
template <typename DataType, typename AccType, typename IdxType>
struct kl_divergence_op {
  using DataT = DataType;
  using AccT  = AccType;
  using IdxT  = IdxType;

  const bool is_row_major;
  const bool x_equal_y;

  kl_divergence_op(bool row_major_, bool x_equal_y_ = false) noexcept
    : is_row_major(row_major_), x_equal_y(x_equal_y_)
  {
  }

  // Load norms of input data
  static constexpr bool use_norms = false;
  // Whether the core function requires so many instructions that it makes sense
  // to reduce loop unrolling, etc. We do this to keep compile times in check.
  static constexpr bool expensive_inner_loop = true;

  // Size of shared memory. This is normally decided by the kernel policy, but
  // some ops such as correlation_distance_op use more.
  template <typename Policy>
  static constexpr size_t shared_mem_size()
  {
    return Policy::SmemSize;
  }

#ifdef __CUDACC__
  DI void core(AccT& acc, DataT& x, DataT& y) const
  {
    // TODO: make sure that these branches get hoisted out of main loop.. Could
    // be quite expensive otherwise.
    AccT x_ = raft::to_float(x);
    AccT y_ = raft::to_float(y);
    if (x_equal_y) {
      if (is_row_major) {
        const bool x_zero = (x_ == 0);
        const bool y_zero = (y_ == 0);
        acc += x_ * (raft::log(x_ + x_zero) - (!y_zero) * raft::log(y_ + y_zero));
      } else {
        const bool y_zero = (y_ == 0);
        const bool x_zero = (x_ == 0);
        acc += y_ * (raft::log(y_ + y_zero) - (!x_zero) * raft::log(x_ + x_zero));
      }
    } else {
      if (is_row_major) {
        const bool x_zero = (x_ == 0);
        acc += x_ * (raft::log(x_ + x_zero) - y_);
      } else {
        const bool y_zero = (y_ == 0);
        acc += y_ * (raft::log(y_ + y_zero) - x_);
      }
    }
  };

  template <typename Policy>
  DI void epilog(AccT acc[Policy::AccRowsPerTh][Policy::AccColsPerTh],
                 AccT* regxn,
                 AccT* regyn,
                 IdxT gridStrideX,
                 IdxT gridStrideY) const
  {
#pragma unroll
    for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
#pragma unroll
      for (int j = 0; j < Policy::AccColsPerTh; ++j) {
        acc[i][j] = (0.5f * acc[i][j]);
      }
    }
  }
#endif
};
}  // namespace cuvs::distance::detail::ops
