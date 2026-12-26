/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstddef>
#include <raft/core/operators.hpp>  // raft::abs
#ifdef __CUDACC__
#ifdef __CUDACC__
#include <raft/util/cuda_dev_essentials.cuh>
#endif  // DI
#endif

namespace cuvs::distance::detail::ops {

/**
 * @brief the L1 distance matrix calculation
 *
 * It computes the following equation:
 *
 *   c_ij = sum_k abs(x_ik  - y_kj)
 */
template <typename DataType, typename AccType, typename IdxType>
struct l1_distance_op {
  using DataT = DataType;
  using AccT  = AccType;
  using IdxT  = IdxType;

  // Do not load norms of data, the computation of L1 distance does not use them.
  static constexpr bool use_norms = false;
  // Whether the core function requires so many instructions that it makes sense
  // to reduce loop unrolling, etc. We do this to keep compile times in check.
  static constexpr bool expensive_inner_loop = false;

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
    acc += raft::abs(raft::to_float(x) - raft::to_float(y));
  };

  template <typename Policy>
  DI void epilog(AccT acc[Policy::AccRowsPerTh][Policy::AccColsPerTh],
                 AccT* regxn,
                 AccT* regyn,
                 IdxT gridStrideX,
                 IdxT gridStrideY) const
  {
    return;
  };
#endif
};

}  // namespace cuvs::distance::detail::ops
