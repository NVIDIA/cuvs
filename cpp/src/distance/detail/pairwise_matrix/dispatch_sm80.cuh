/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../pairwise_distance_cutlass_base.cuh"  // cutlassDistanceKernelWithOp, pairwise_cutlass_op
#include "dispatch_layout.cuh"                    // dispatch_layout
#include <raft/core/operators.hpp>                // raft::identity_op
#include <raft/util/arch.cuh>                     // raft::util::arch::SM_*

#include <algorithm>  // std::min
#include <cstdint>
#include <type_traits>

namespace cuvs::distance::detail {

template <typename DataT, typename AccT, typename OutT, typename FinOpT>
__global__ void pairwise_matrix_sm80_arch_probe_kernel()
{
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, bool IsRowMajor>
void pairwise_matrix_sm80_launch_layout(pairwise_cutlass_mode mode,
                                        pairwise_matrix_params<int64_t, DataT, OutT, FinOpT> params,
                                        int vec_len,
                                        cudaStream_t stream)
{
  pairwise_cutlass_op<DataT, AccT> cutlass_op{mode};
  auto launch = [&](auto vec_len_aligned) {
    // Prevent double, vec_len=4 combination (this is not supported)
    constexpr int aligned_vec_len =
      std::min(vec_len_aligned(), static_cast<int>(16 / sizeof(DataT)));

    cutlassDistanceKernelWithOp<DataT,
                                AccT,
                                OutT,
                                int64_t,
                                aligned_vec_len,
                                FinOpT,
                                pairwise_cutlass_op<DataT, AccT>,
                                IsRowMajor>(params.x,
                                            params.y,
                                            params.x_norm,
                                            params.y_norm,
                                            params.m,
                                            params.n,
                                            params.k,
                                            params.ldx,
                                            params.ldy,
                                            params.ld_out,
                                            params.out,
                                            params.fin_op,
                                            cutlass_op,
                                            stream);
  };

  // PairwiseDistanceGemm<double> and PairwiseDistanceGemm<half> fix operand alignment
  // (1 and 2 elements respectively), so vec_len dispatch would only duplicate identical kernels.
  if constexpr (std::is_same_v<DataT, double> || std::is_same_v<DataT, half>) {
    (void)vec_len;
    launch(vec_len_constant<1>());
  } else {
    switch (vec_len) {
      case 4: launch(vec_len_constant<4>()); break;
      case 2: launch(vec_len_constant<2>()); break;
      default: launch(vec_len_constant<1>()); break;
    }
  }
}

extern template void
pairwise_matrix_sm80_launch_layout<float, float, float, raft::identity_op, true>(
  pairwise_cutlass_mode,
  pairwise_matrix_params<int64_t, float, float, raft::identity_op>,
  int,
  cudaStream_t);

extern template void
pairwise_matrix_sm80_launch_layout<float, float, float, raft::identity_op, false>(
  pairwise_cutlass_mode,
  pairwise_matrix_params<int64_t, float, float, raft::identity_op>,
  int,
  cudaStream_t);

template <typename DataT, typename AccT, typename OutT, typename FinOpT>
bool try_pairwise_matrix_sm80_dispatch(pairwise_cutlass_mode mode,
                                       pairwise_matrix_params<int64_t, DataT, OutT, FinOpT> params,
                                       cudaStream_t stream)
{
  namespace arch     = raft::util::arch;
  auto cutlass_range = arch::SM_range(arch::SM_80(), arch::SM_future());
  auto kernel        = pairwise_matrix_sm80_arch_probe_kernel<DataT, AccT, OutT, FinOpT>;
  void* kernel_ptr   = reinterpret_cast<void*>(kernel);
  auto runtime_arch  = arch::kernel_virtual_arch(kernel_ptr);

  // TODO: CUTLASS does not support odd `k` with half DataT.
  bool unsupported_half = (sizeof(DataT) == 2) && ((params.k % 2) != 0);
  if (unsupported_half || !cutlass_range.contains(runtime_arch)) { return false; }

  int vec_len = determine_vec_len(params);

  if (params.is_row_major) {
    pairwise_matrix_sm80_launch_layout<DataT, AccT, OutT, FinOpT, true>(
      mode, params, vec_len, stream);
  } else {
    pairwise_matrix_sm80_launch_layout<DataT, AccT, OutT, FinOpT, false>(
      mode, params, vec_len, stream);
  }
  return true;
}

template <typename OpT,
          typename IdxT,
          typename DataT,
          typename OutT,
          typename FinOpT,
          typename SM_compat_t>
void pairwise_matrix_sm80_dispatch(OpT distance_op,
                                   pairwise_matrix_params<IdxT, DataT, OutT, FinOpT> params,
                                   SM_compat_t sm_compat_range,
                                   cudaStream_t stream)
{
  int vec_len = determine_vec_len(params);

  // f takes compile-time constants row_major and vec_len aligned and runs the
  // corresponding cutlass launch code.
  auto f = [&](auto row_major, auto vec_len_aligned) {
    // row_major and vec_len are std::integral_constants of type bool and int
    // respectively.

    // Prevent double, vec_len=4 combination (this is not supported)
    constexpr int vec_len = std::min(vec_len_aligned(), static_cast<int>(16 / sizeof(DataT)));

    using AccT = typename OpT::AccT;
    cutlassDistanceKernel<DataT, AccT, OutT, IdxT, vec_len, FinOpT, OpT, row_major()>(params.x,
                                                                                      params.y,
                                                                                      params.x_norm,
                                                                                      params.y_norm,
                                                                                      params.m,
                                                                                      params.n,
                                                                                      params.k,
                                                                                      params.ldx,
                                                                                      params.ldy,
                                                                                      params.ld_out,
                                                                                      params.out,
                                                                                      params.fin_op,
                                                                                      distance_op,
                                                                                      stream);
  };

  // Dispatch_layout calls f with appropriate compile time constants based on
  // the runtime values of params.is_row_major and vec_len.
  dispatch_layout(params.is_row_major, vec_len, f);
}

};  // namespace cuvs::distance::detail
