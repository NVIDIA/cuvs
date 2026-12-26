/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#define CUVS_PAIRWISE_MATRIX_HAS_SM80_DISPATCH 1

#include "../pairwise_distance_cutlass_base.cuh"  // cutlassDistanceKernelWithOp, pairwise_cutlass_op
#include "dispatch_layout.cuh"                    // dispatch_layout
#include <raft/util/arch.cuh>                     // raft::util::arch::SM_*

#include <algorithm>  // std::min
#include <cstdint>

namespace cuvs::distance::detail {

template <typename DataT, typename AccT, typename OutT, typename FinOpT>
__global__ void pairwise_matrix_sm80_arch_probe_kernel()
{
}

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
  pairwise_cutlass_op<DataT, AccT> cutlass_op{mode};

  auto f = [&](auto row_major, auto vec_len_aligned) {
    // Prevent double, vec_len=4 combination (this is not supported)
    constexpr int vec_len = std::min(vec_len_aligned(), static_cast<int>(16 / sizeof(DataT)));

    cutlassDistanceKernelWithOp<DataT,
                                AccT,
                                OutT,
                                int64_t,
                                vec_len,
                                FinOpT,
                                pairwise_cutlass_op<DataT, AccT>,
                                row_major()>(params.x,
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

  dispatch_layout(params.is_row_major, vec_len, f);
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
