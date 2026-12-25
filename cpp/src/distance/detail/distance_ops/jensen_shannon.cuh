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

// Describes the computation the jensen_shannon distance

/**
 * @brief the Jensen Shannon distance matrix calculation
 *
 * It computes the following equation:
 *
 * c_ij = sqrt(0.5 * sum( -x_i * (log(0.5 * (x_i + y_i)) - log(x_i))
 *       + (-y_i * (log(0.5 * (x_i + y_i)) - log(y_i)))))
 */
template <typename DataType, typename AccType, typename IdxType>
struct jensen_shannon_distance_op {
  using DataT = DataType;
  using AccT  = AccType;
  using IdxT  = IdxType;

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
    AccT x_           = raft::to_float(x);
    AccT y_           = raft::to_float(y);
    const AccT m      = 0.5f * (x_ + y_);
    const bool m_zero = (m == 0);
    const auto logM   = (!m_zero) * raft::log(m + m_zero);

    const bool x_zero = (x_ == 0);
    const bool y_zero = (y_ == 0);
    acc += (-x_ * (logM - raft::log(x_ + x_zero))) + (-y_ * (logM - raft::log(y_ + y_zero)));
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
        acc[i][j] = raft::sqrt(0.5 * acc[i][j]);
      }
    }
  }
#endif
};

}  // namespace cuvs::distance::detail::ops
