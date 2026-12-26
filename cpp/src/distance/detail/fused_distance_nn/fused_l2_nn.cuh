/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../distance_ops/l2_exp.cuh"     // ops::l2_exp_distance_op
#include "../pairwise_distance_base.cuh"  // PairwiseDistances
#include "cutlass_base.cuh"
#include "helper_structs.cuh"
#include "simt_kernel.cuh"
#include <raft/core/kvp.hpp>             // raft::KeyValuePair
#include <raft/core/operators.hpp>       // raft::identity_op
#include <raft/linalg/contractions.cuh>  // Policy
#include <raft/util/arch.cuh>            // raft::util::arch::SM_*
#include <raft/util/cuda_utils.cuh>      // raft::ceildiv, raft::shfl

#include <cstddef>  // size_t
#include <limits>   // std::numeric_limits

namespace cuvs {
namespace distance {

namespace detail {

template <typename DataT,
          typename OutT,
          typename IdxT,
          typename Policy,
          typename ReduceOpT,
          typename KVPReduceOpT>
void fusedL2OrCosineNNImpl(OutT* min,
                           const DataT* x,
                           const DataT* y,
                           const DataT* xn,
                           const DataT* yn,
                           IdxT m,
                           IdxT n,
                           IdxT k,
                           int* workspace,
                           ReduceOpT redOp,
                           KVPReduceOpT pairRedOp,
                           ops::l2_or_cosine_mode mode,
                           cudaStream_t stream)
{
  typedef Policy P;

  namespace arch = raft::util::arch;

  // Probe a lightweight kernel to determine the best compiled virtual architecture
  // for the current device (see https://github.com/NVIDIA/cub/issues/545).
  void* probe_ptr    = reinterpret_cast<void*>(fused_distance_nn_arch_probe_kernel<>);
  auto runtime_arch  = arch::kernel_virtual_arch(probe_ptr);
  auto cutlass_range = arch::SM_range(arch::SM_80(), arch::SM_future());

  if (cutlass_range.contains(runtime_arch)) {
    // If device is SM_80 or later, use CUTLASS-based kernel.
    using DistOp = cuvs::distance::detail::ops::l2_or_cosine_cutlass_op<DataT, DataT>;
    using kvp_cg_min_reduce_op_ = kvp_cg_min_reduce_op<DataT, IdxT, OutT>;
    kvp_cg_min_reduce_op_ cg_reduce_op;
    DistOp dist_op(mode);

    IdxT lda, ldb, ldd;
    lda = k, ldb = k, ldd = n;

    // FusedDistanceNNGemm<double> fixes operand alignment to 1 element.
    constexpr int cutlass_veclen = std::is_same_v<DataT, double> ? 1 : P::Veclen;
    cutlassFusedDistanceNN<DataT,
                           DataT,
                           OutT,
                           IdxT,
                           cutlass_veclen,
                           kvp_cg_min_reduce_op_,
                           DistOp,
                           ReduceOpT,
                           KVPReduceOpT>(x,
                                         y,
                                         xn,
                                         yn,
                                         m,
                                         n,
                                         k,
                                         lda,
                                         ldb,
                                         ldd,
                                         min,
                                         workspace,
                                         cg_reduce_op,
                                         dist_op,
                                         redOp,
                                         pairRedOp,
                                         stream);
  } else {
#if !defined(CUVS_DISABLE_PRE_AMPERE_FUSED_NN)
    // If device less than SM_80, use fp32 SIMT kernel.
    dim3 blk(P::Nthreads);
    constexpr auto maxVal = std::numeric_limits<DataT>::max();
    using AccT            = DataT;
    ops::l2_or_cosine_distance_op<DataT, AccT, IdxT> distance_op{mode};
    raft::identity_op fin_op{};
    auto kernel                = fusedDistanceNNkernel<DataT,
                                                       OutT,
                                                       IdxT,
                                                       P,
                                                       ReduceOpT,
                                                       KVPReduceOpT,
                                                       decltype(distance_op),
                                                       decltype(fin_op)>;
    constexpr size_t shmemSize = P::SmemSize + ((P::Mblk + P::Nblk) * sizeof(DataT));
    dim3 grid                  = launchConfigGenerator<P>(m, n, shmemSize, kernel);

    kernel<<<grid, blk, shmemSize, stream>>>(
      min, x, y, xn, yn, m, n, k, maxVal, workspace, redOp, pairRedOp, distance_op, fin_op);
    RAFT_CUDA_TRY(cudaGetLastError());
#else
    RAFT_FAIL("Pre-Ampere fusedDistanceNN SIMT kernel is disabled in SM80+ builds");
#endif
  }
}

template <typename DataT,
          typename OutT,
          typename IdxT,
          typename Policy,
          typename ReduceOpT,
          typename KVPReduceOpT>
void fusedL2NNImpl(OutT* min,
                   const DataT* x,
                   const DataT* y,
                   const DataT* xn,
                   const DataT* yn,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   int* workspace,
                   ReduceOpT redOp,
                   KVPReduceOpT pairRedOp,
                   bool sqrt,
                   bool initOutBuffer,
                   cudaStream_t stream)
{
  typedef Policy P;

  if (initOutBuffer) {
    auto nblks            = raft::ceildiv<int>(m, P::Nthreads);
    constexpr auto maxVal = std::numeric_limits<DataT>::max();
    initKernel<DataT, OutT, IdxT, ReduceOpT>
      <<<nblks, P::Nthreads, 0, stream>>>(min, m, maxVal, redOp);
    RAFT_CUDA_TRY(cudaGetLastError());
  }

  fusedL2OrCosineNNImpl<DataT, OutT, IdxT, P, ReduceOpT, KVPReduceOpT>(
    min,
    x,
    y,
    xn,
    yn,
    m,
    n,
    k,
    workspace,
    redOp,
    pairRedOp,
    sqrt ? ops::l2_or_cosine_mode::l2_sqrt : ops::l2_or_cosine_mode::l2,
    stream);
}

}  // namespace detail
}  // namespace distance
}  // namespace cuvs
