/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <cstddef>
#include <cstdint>

#include <raft/core/math.hpp>
#ifdef __CUDACC__
#ifdef __CUDACC__
#include <raft/util/cuda_dev_essentials.cuh>
#endif  // DI
#endif

#include <cuda_fp16.h>

namespace cuvs::distance::detail::ops {

// Epilogue operator for CUTLASS based kernel
template <typename DataT, typename AccT>
struct l2_exp_cutlass_op {
#ifdef __CUDACC__
  bool sqrt;

  __device__ l2_exp_cutlass_op() noexcept : sqrt(false) {}
  __device__ l2_exp_cutlass_op(bool isSqrt) noexcept : sqrt(isSqrt) {}
  inline __device__ AccT operator()(AccT aNorm, AccT bNorm, AccT accVal) const noexcept
  {
    AccT outVal = aNorm + bNorm - AccT(2.0) * accVal;

    // Expanded L2 can be slightly negative due to round-off; clamp to zero.
    outVal = outVal < AccT{0} ? AccT{0} : outVal;
    return sqrt ? raft::sqrt(outVal) : outVal;
  }

  __device__ AccT operator()(DataT aData) const noexcept
  {
    if constexpr (std::is_same_v<DataT, half> && std::is_same_v<AccT, float>) {
      return __half2float(aData);
    } else {
      return aData;
    }
  }
#endif
};

/**
 * @brief the expanded euclidean distance matrix calculation
 *
 * It computes the following equation:
 *
 * c_ij = - 2 sum_k x_ik * y_kj + ||x_i.||_2 + ||y_.j||_2
 *
 */
template <typename DataType, typename AccType, typename IdxType>
struct l2_exp_distance_op {
  using DataT = DataType;
  using AccT  = AccType;
  using IdxT  = IdxType;

  const bool sqrt;

  l2_exp_distance_op(bool sqrt_) noexcept : sqrt(sqrt_) {}

  // Load norms of input data
  static constexpr bool use_norms = true;
  // Whether the core function requires so many instructions that it makes sense
  // to reduce loop unrolling, etc. We do this to keep compile times in check.
  static constexpr bool expensive_inner_loop = false;

  // Size of shared memory. This is normally decided by the kernel policy, but
  // some ops such as correlation_distance_op use more.
  template <typename Policy>
  static constexpr size_t shared_mem_size()
  {
    return Policy::SmemSize + ((Policy::Mblk + Policy::Nblk) * sizeof(AccT));
  }

#ifdef __CUDACC__
  DI void core(AccT& acc, DataT& x, DataT& y) const
  {
    if constexpr ((std::is_same_v<AccT, float> && std::is_same_v<DataT, half>)) {
      acc += __half2float(x) * __half2float(y);
    } else {
      acc += x * y;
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
        AccT accVal = acc[i][j];
        AccT val    = regxn[i] + regyn[j] - (AccT)2.0 * accVal;

        // Expanded L2 can be slightly negative due to round-off; clamp to zero.
        acc[i][j] = val < AccT{0} ? AccT{0} : val;
      }
    }
    if (sqrt) {
#pragma unroll
      for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
#pragma unroll
        for (int j = 0; j < Policy::AccColsPerTh; ++j) {
          acc[i][j] = raft::sqrt(acc[i][j]);
        }
      }
    }
  }

#endif
  constexpr l2_exp_cutlass_op<DataT, AccT> get_cutlass_op() const
  {
    return l2_exp_cutlass_op<DataT, AccT>(sqrt);
  }
};

enum class l2_or_cosine_mode : uint8_t { l2 = 0, l2_sqrt = 1, cosine = 2 };

// Unified CUTLASS epilogue op shared by fused expanded-L2 and cosine 1-NN kernels so both metrics
// reuse one set of compiled CUTLASS GEMM mainloop kernels per DataT.
template <typename DataT, typename AccT>
struct l2_or_cosine_cutlass_op {
  l2_or_cosine_mode mode;

  __host__ __device__ constexpr l2_or_cosine_cutlass_op(
    l2_or_cosine_mode m = l2_or_cosine_mode::l2) noexcept
    : mode(m)
  {
  }

#ifdef __CUDACC__
  inline __device__ AccT operator()(AccT aNorm, AccT bNorm, AccT accVal) const noexcept
  {
    if (mode == l2_or_cosine_mode::cosine) {
      return static_cast<AccT>(1.0) - static_cast<AccT>(accVal / (aNorm * bNorm));
    }
    AccT outVal = aNorm + bNorm - AccT(2.0) * accVal;

    // Expanded L2 can be slightly negative due to round-off; clamp to zero.
    outVal = outVal < AccT{0} ? AccT{0} : outVal;
    return (mode == l2_or_cosine_mode::l2_sqrt) ? raft::sqrt(outVal) : outVal;
  }

  __device__ AccT operator()(DataT aData) const noexcept
  {
    if constexpr (std::is_same_v<DataT, half> && std::is_same_v<AccT, float>) {
      return __half2float(aData);
    } else {
      return aData;
    }
  }
#endif
};

// Unified SIMT distance op shared by pre-Ampere fused expanded-L2 and cosine 1-NN kernels.
template <typename DataType, typename AccType, typename IdxType>
struct l2_or_cosine_distance_op {
  using DataT = DataType;
  using AccT  = AccType;
  using IdxT  = IdxType;

  const l2_or_cosine_mode mode;

  constexpr l2_or_cosine_distance_op(l2_or_cosine_mode m) noexcept : mode(m) {}

  static constexpr bool use_norms            = true;
  static constexpr bool expensive_inner_loop = false;

  template <typename Policy>
  static constexpr size_t shared_mem_size()
  {
    return Policy::SmemSize + ((Policy::Mblk + Policy::Nblk) * sizeof(AccT));
  }

#ifdef __CUDACC__
  DI void core(AccT& acc, DataT& x, DataT& y) const
  {
    if constexpr ((std::is_same_v<AccT, float> && std::is_same_v<DataT, half>)) {
      acc += __half2float(x) * __half2float(y);
    } else {
      acc += x * y;
    }
  }

  template <typename Policy>
  DI void epilog(AccT acc[Policy::AccRowsPerTh][Policy::AccColsPerTh],
                 AccT* regxn,
                 AccT* regyn,
                 IdxT gridStrideX,
                 IdxT gridStrideY) const
  {
    if (mode == l2_or_cosine_mode::cosine) {
#pragma unroll
      for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
#pragma unroll
        for (int j = 0; j < Policy::AccColsPerTh; ++j) {
          acc[i][j] = static_cast<AccT>(1.0) - (acc[i][j] / (regxn[i] * regyn[j]));
        }
      }
      return;
    }
#pragma unroll
    for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
#pragma unroll
      for (int j = 0; j < Policy::AccColsPerTh; ++j) {
        AccT accVal = acc[i][j];
        AccT val    = regxn[i] + regyn[j] - static_cast<AccT>(2.0) * accVal;

        // Expanded L2 can be slightly negative due to round-off; clamp to zero.
        acc[i][j] = val < AccT{0} ? AccT{0} : val;
      }
    }
    if (mode == l2_or_cosine_mode::l2_sqrt) {
#pragma unroll
      for (int i = 0; i < Policy::AccRowsPerTh; ++i) {
#pragma unroll
        for (int j = 0; j < Policy::AccColsPerTh; ++j) {
          acc[i][j] = raft::sqrt(acc[i][j]);
        }
      }
    }
  }
#endif

  constexpr l2_or_cosine_cutlass_op<DataT, AccT> get_cutlass_op() const
  {
    return l2_or_cosine_cutlass_op<DataT, AccT>(mode);
  }
};

}  // namespace cuvs::distance::detail::ops
