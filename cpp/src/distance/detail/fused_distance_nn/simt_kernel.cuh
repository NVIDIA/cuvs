/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../distance_ops/bitwise_hamming.cuh"  // ops::bitwise_hamming_distance_op
#include "../distance_ops/l2_exp.cuh"           // ops::l2_exp_distance_op
#include "../pairwise_distance_base.cuh"        // PairwiseDistances
#include <raft/core/kvp.hpp>                    // raft::KeyValuePair
#include <raft/linalg/contractions.cuh>         // Policy

#include <cstddef>  // size_t
#include <limits>   // std::numeric_limits

namespace cuvs {
namespace distance {
namespace detail {

template <typename = void>
RAFT_KERNEL fused_distance_nn_arch_probe_kernel()
{
}

// TODO: specialize this function for MinAndDistanceReduceOp<int, float>
// with atomicCAS of 64 bit which will eliminate mutex and shfls
template <typename P, typename OutT, typename IdxT, typename KVPair, typename ReduceOpT>
DI void updateReducedVal(
  int* mutex, OutT* min, KVPair* val, ReduceOpT red_op, IdxT m, IdxT gridStrideY)
{
  const auto lid      = threadIdx.x % raft::WarpSize;
  const auto accrowid = threadIdx.x / P::AccThCols;

  // Update each output row in order within a warp. This will resolve hang
  // issues with pre-Volta architectures
#pragma unroll
  for (int j = 0; j < (raft::WarpSize / P::AccThCols); j++) {
    if (lid == j * P::AccThCols) {
#pragma unroll
      for (int i = 0; i < P::AccRowsPerTh; ++i) {
        auto rid = gridStrideY + accrowid + i * P::AccThRows;
        if (rid < m) {
          auto value = val[i];
          while (atomicCAS(mutex + rid, 0, 1) == 1)
            ;
          __threadfence();
          if constexpr (std::is_same_v<OutT, void>) {
            red_op(rid, min, value);
          } else {
            red_op(rid, min + rid, value);
          }
          __threadfence();
          atomicCAS(mutex + rid, 1, 0);
        }
      }
    }
  }
}

enum class SimtMinOutKind : uint8_t { KvpI32, KvpI64, Scalar };

// Unifies KVP<int,DataT>, KVP<int64_t,DataT>, and DataT outputs for the pre-Ampere SIMT
// fusedDistanceNNkernel so each (DataT, Policy) compiles once instead of 3x.
template <typename DataT>
struct SimtUnifiedMinReduceOp {
  SimtMinOutKind kind;

  __device__ inline void operator()(int64_t rid,
                                    void* base,
                                    raft::KeyValuePair<int64_t, DataT> other) const
  {
    switch (kind) {
      case SimtMinOutKind::KvpI32: {
        auto* out = static_cast<raft::KeyValuePair<int, DataT>*>(base) + rid;
        if (other.value < out->value) {
          out->key   = static_cast<int>(other.key);
          out->value = other.value;
        }
        break;
      }
      case SimtMinOutKind::KvpI64: {
        auto* out = static_cast<raft::KeyValuePair<int64_t, DataT>*>(base) + rid;
        if (other.value < out->value) { *out = other; }
        break;
      }
      case SimtMinOutKind::Scalar: {
        auto* out = static_cast<DataT*>(base) + rid;
        if (other.value < *out) { *out = other.value; }
        break;
      }
    }
  }
};

template <typename DataT,
          typename OutT,
          typename IdxT,
          typename P,
          typename ReduceOpT,
          typename KVPReduceOpT,
          typename OpT,
          typename FinalLambda>
__launch_bounds__(P::Nthreads, 2) RAFT_KERNEL fusedDistanceNNkernel(OutT* min,
                                                                    const DataT* x,
                                                                    const DataT* y,
                                                                    const DataT* xn,
                                                                    const DataT* yn,
                                                                    IdxT m,
                                                                    IdxT n,
                                                                    IdxT k,
                                                                    typename OpT::AccT maxVal,
                                                                    int* mutex,
                                                                    ReduceOpT redOp,
                                                                    KVPReduceOpT pairRedOp,
                                                                    OpT distance_op,
                                                                    FinalLambda fin_op)
{
  // For hamming-like distances, we need this kernel on all architectures
  // For other distances, only use for pre-ampere architectures

#if __CUDA_ARCH__ >= 800
  static constexpr bool compile =
    std::is_same_v<OpT, ops::bitwise_hamming_distance_op<uint8_t, uint32_t, IdxT>>;
#else
  static constexpr bool compile = true;
#endif

  if constexpr (compile) {
    extern __shared__ char smem[];

    using AccT = typename OpT::AccT;
    typedef raft::KeyValuePair<IdxT, AccT> KVPair;
    KVPair val[P::AccRowsPerTh];
#pragma unroll
    for (int i = 0; i < P::AccRowsPerTh; ++i) {
      val[i] = {0, maxVal};
    }

    // epilogue operation lambda for final value calculation
    auto epilog_lambda = [n, pairRedOp, &val, maxVal] __device__(
                           AccT acc[P::AccRowsPerTh][P::AccColsPerTh],
                           AccT * regxn,
                           AccT * regyn,
                           IdxT gridStrideX,
                           IdxT gridStrideY) {
      KVPReduceOpT pairRed_op(pairRedOp);

      // intra thread reduce
      const auto acccolid = threadIdx.x % P::AccThCols;
      const auto accrowid = threadIdx.x / P::AccThCols;
#pragma unroll
      for (int i = 0; i < P::AccRowsPerTh; ++i) {
#pragma unroll
        for (int j = 0; j < P::AccColsPerTh; ++j) {
          auto tmpkey = acccolid + j * P::AccThCols + gridStrideX;
          KVPair tmp  = {tmpkey, acc[i][j]};
          if (tmpkey < n) {
            val[i] = pairRed_op(accrowid + i * P::AccThRows + gridStrideY, tmp, val[i]);
          }
        }
      }
    };

    auto rowEpilog_lambda =
      [m, mutex, min, pairRedOp, redOp, &val, maxVal] __device__(IdxT gridStrideY) {
        KVPReduceOpT pairRed_op(pairRedOp);
        ReduceOpT red_op(redOp);

        const auto accrowid = threadIdx.x / P::AccThCols;
        const auto lid      = raft::laneId();

      // reduce
#pragma unroll
        for (int i = 0; i < P::AccRowsPerTh; ++i) {
#pragma unroll
          for (int j = P::AccThCols / 2; j > 0; j >>= 1) {
            // Actually, the srcLane (lid +j) should be (lid +j) % P:AccThCols,
            // but the shfl op applies the modulo internally.
            auto tmpkey   = raft::shfl(val[i].key, lid + j, P::AccThCols);
            auto tmpvalue = raft::shfl(val[i].value, lid + j, P::AccThCols);
            KVPair tmp    = {tmpkey, tmpvalue};
            val[i]        = pairRed_op(accrowid + i * P::AccThRows + gridStrideY, tmp, val[i]);
          }
        }

        updateReducedVal<P, OutT, IdxT, KVPair, ReduceOpT>(mutex, min, val, red_op, m, gridStrideY);

      // reset the val array.
#pragma unroll
        for (int i = 0; i < P::AccRowsPerTh; ++i) {
          val[i] = {0, maxVal};
        }
      };

    IdxT lda = k, ldb = k, ldd = n;
    constexpr bool row_major = true;
    constexpr bool write_out = false;
    PairwiseDistances<DataT,
                      AccT,  // OutT (unused in PairwiseDistances)
                      IdxT,
                      P,
                      decltype(distance_op),
                      decltype(epilog_lambda),
                      FinalLambda,
                      decltype(rowEpilog_lambda),
                      row_major,
                      write_out>
      obj(x,
          y,
          m,
          n,
          k,
          lda,
          ldb,
          ldd,
          reinterpret_cast<const AccT*>(xn),
          reinterpret_cast<const AccT*>(yn),
          nullptr,  // Output pointer
          smem,
          distance_op,
          epilog_lambda,
          fin_op,
          rowEpilog_lambda);
    obj.run();
  }
}

}  // namespace detail
}  // namespace distance
}  // namespace cuvs
