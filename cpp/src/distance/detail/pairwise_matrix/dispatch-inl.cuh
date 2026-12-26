/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/* This file has two responsibilities:
 *
 * 1. Dispatch to the correct implementation of a kernel based on the
 *    architecture of the device on which the kernel will be launched. For
 *    instance, the cosine distance has a CUTLASS-based implementation that can
 *    be used on SM80+ and the JIT implementation that is used on older
 *    architectures.
 *
 * 2. Provide concise function templates that can be instantiated in
 *    src/distance/detail/pairwise_matrix/. Previously,
 *    cuvs::distance::detail::distance was instantiated. The function
 *    necessarily required a large set of include files, which slowed down the
 *    build.
 */

#include "../distance_ops/cutlass.cuh"                                 // ops::has_cutlass_op
#include "../pairwise_matrix/jit_lto_kernels/pairwise_matrix_jit.cuh"  // pairwise_matrix_jit_dispatch
#ifdef __CUDACC__
#include <raft/util/arch.cuh>  // raft::util::arch::SM_*
#endif

// NOTE: to minimize compile times, we do not include dispatch_sm80.cuh.
// Including dispatch_sm80.cuh can slow down compile times (due to CUTLASS).
// Therefore, it is the including file's responsibility to include
// dispatch_sm80.cuh for CUTLASS-backed distance ops, as is done in
// src/distance/detail/pairwise_matrix/dispatch_*.cu.

namespace cuvs::distance::detail {

// Forward-declared so non-CUTLASS and forwarding .cpp TUs do not include dispatch_sm80.cuh.
template <typename DataT, typename AccT, typename OutT, typename FinOpT>
bool try_pairwise_matrix_sm80_dispatch(pairwise_cutlass_mode mode,
                                       pairwise_matrix_params<int64_t, DataT, OutT, FinOpT> params,
                                       cudaStream_t stream);

template <typename OpT,
          typename IdxT,
          typename DataT,
          typename OutT,
          typename FinOpT,
          typename SM_compat_t>
void pairwise_matrix_sm80_dispatch(OpT,
                                   pairwise_matrix_params<IdxT, DataT, OutT, FinOpT>,
                                   SM_compat_t,
                                   cudaStream_t);

#ifdef __CUDACC__
// This kernel is never launched. It only gives arch::kernel_virtual_arch a static kernel pointer
// from this TU/fatbin, without forcing JIT compilation just to decide whether the CUTLASS path is
// usable.
template <typename OpT,
          typename DataT,
          typename AccT,
          typename OutT,
          typename FinOpT,
          typename IdxT>
__global__ void pairwise_matrix_arch_probe_kernel()
{
}
#endif

#ifndef __CUDACC__
extern template bool try_pairwise_matrix_sm80_dispatch<float, float, float, raft::identity_op>(
  pairwise_cutlass_mode,
  pairwise_matrix_params<int64_t, float, float, raft::identity_op>,
  cudaStream_t);

extern template bool try_pairwise_matrix_sm80_dispatch<double, double, double, raft::identity_op>(
  pairwise_cutlass_mode,
  pairwise_matrix_params<int64_t, double, double, raft::identity_op>,
  cudaStream_t);

extern template bool try_pairwise_matrix_sm80_dispatch<half, float, float, raft::identity_op>(
  pairwise_cutlass_mode,
  pairwise_matrix_params<int64_t, half, float, raft::identity_op>,
  cudaStream_t);

template <typename OpT,
          typename DataT,
          typename AccT,
          typename OutT,
          typename FinOpT,
          typename IdxT>
void pairwise_matrix_dispatch(OpT distance_op,
                              IdxT m,
                              IdxT n,
                              IdxT k,
                              const DataT* x,
                              const DataT* y,
                              const OutT* x_norm,
                              const OutT* y_norm,
                              OutT* out,
                              FinOpT fin_op,
                              cudaStream_t stream,
                              bool is_row_major);

extern template void pairwise_matrix_dispatch<ops::l2_exp_distance_op<float, float, int64_t>,
                                              float,
                                              float,
                                              float,
                                              raft::identity_op,
                                              int64_t>(
  ops::l2_exp_distance_op<float, float, int64_t>,
  int64_t,
  int64_t,
  int64_t,
  const float*,
  const float*,
  const float*,
  const float*,
  float*,
  raft::identity_op,
  cudaStream_t,
  bool);

extern template void pairwise_matrix_dispatch<ops::l2_exp_distance_op<double, double, int64_t>,
                                              double,
                                              double,
                                              double,
                                              raft::identity_op,
                                              int64_t>(
  ops::l2_exp_distance_op<double, double, int64_t>,
  int64_t,
  int64_t,
  int64_t,
  const double*,
  const double*,
  const double*,
  const double*,
  double*,
  raft::identity_op,
  cudaStream_t,
  bool);
#endif

template <typename OpT,
          typename DataT,
          typename AccT,
          typename OutT,
          typename FinOpT,
          typename IdxT = int>
void pairwise_matrix_dispatch(OpT distance_op,
                              IdxT m,
                              IdxT n,
                              IdxT k,
                              const DataT* x,
                              const DataT* y,
                              const OutT* x_norm,
                              const OutT* y_norm,
                              OutT* out,
                              FinOpT fin_op,
                              cudaStream_t stream,
                              bool is_row_major)
{
  if constexpr (std::is_same_v<IdxT, int> && std::is_same_v<FinOpT, raft::identity_op> &&
                std::is_same_v<OpT, ops::l2_exp_distance_op<DataT, AccT, int>> &&
                (std::is_same_v<DataT, float> || std::is_same_v<DataT, double>)) {
    pairwise_matrix_dispatch<ops::l2_exp_distance_op<DataT, AccT, int64_t>,
                             DataT,
                             AccT,
                             OutT,
                             FinOpT,
                             int64_t>(
      ops::l2_exp_distance_op<DataT, AccT, int64_t>{distance_op.sqrt},
      static_cast<int64_t>(m),
      static_cast<int64_t>(n),
      static_cast<int64_t>(k),
      x,
      y,
      x_norm,
      y_norm,
      out,
      fin_op,
      stream,
      is_row_major);
    return;
  } else {
    RAFT_EXPECTS(m >= 0 && n >= 0 && k >= 0, "Distance dimensions must be non-negative");
    if (m == 0 || n == 0) { return; }

    // Create kernel parameter struct. Flip x and y if column major.
    IdxT ldx    = is_row_major ? k : m;
    IdxT ldy    = is_row_major ? k : n;
    IdxT ld_out = is_row_major ? n : m;

    pairwise_matrix_params<IdxT, DataT, OutT, FinOpT> params{
      m, n, k, ldx, ldy, ld_out, x, y, x_norm, y_norm, out, fin_op, is_row_major};

    if (!params.is_row_major) { params.flip_x_and_y(); }

    // Dispatch rule:
    // - execute CUTLASS-based kernel on SM_80 and above when the op supports it
    // - execute JIT kernel otherwise
    constexpr bool cutlass_op_unavailable = !ops::has_cutlass_op<OpT>::value;

    if constexpr (cutlass_op_unavailable) {
      pairwise_matrix_jit_dispatch(distance_op, params, stream);
    } else if constexpr (std::is_same_v<FinOpT, raft::identity_op> &&
                         (std::is_same_v<OpT, ops::l2_exp_distance_op<DataT, AccT, IdxT>> ||
                          std::is_same_v<OpT, ops::cosine_distance_op<DataT, AccT, IdxT>>) &&
                         (std::is_same_v<DataT, float> || std::is_same_v<DataT, double> ||
                          std::is_same_v<DataT, half>)) {
      pairwise_cutlass_mode mode = pairwise_cutlass_mode::cosine;
      if constexpr (std::is_same_v<OpT, ops::l2_exp_distance_op<DataT, AccT, IdxT>>) {
        mode = distance_op.sqrt ? pairwise_cutlass_mode::l2_sqrt : pairwise_cutlass_mode::l2;
      }
      pairwise_matrix_params<int64_t, DataT, OutT, FinOpT> params64{
        static_cast<int64_t>(params.m),
        static_cast<int64_t>(params.n),
        static_cast<int64_t>(params.k),
        static_cast<int64_t>(params.ldx),
        static_cast<int64_t>(params.ldy),
        static_cast<int64_t>(params.ld_out),
        params.x,
        params.y,
        params.x_norm,
        params.y_norm,
        params.out,
        params.fin_op,
        params.is_row_major};
      if (try_pairwise_matrix_sm80_dispatch<DataT, AccT, OutT, FinOpT>(mode, params64, stream)) {
        return;
      }
      pairwise_matrix_jit_dispatch(distance_op, params, stream);
    } else {
#ifdef __CUDACC__
      namespace arch     = raft::util::arch;
      auto cutlass_range = arch::SM_range(arch::SM_80(), arch::SM_future());
      auto kernel        = pairwise_matrix_arch_probe_kernel<OpT, DataT, AccT, OutT, FinOpT, IdxT>;
      void* kernel_ptr   = reinterpret_cast<void*>(kernel);
      auto runtime_arch  = arch::kernel_virtual_arch(kernel_ptr);

      // TODO: CUTLASS does not support odd `k` with half DataT.
      bool unsupported_half = (sizeof(DataT) == 2) && ((k % 2) != 0);

      if (!unsupported_half && cutlass_range.contains(runtime_arch)) {
        // If device is SM_80 or later, use CUTLASS-based kernel.
        pairwise_matrix_sm80_dispatch(distance_op, params, cutlass_range, stream);
        return;
      }

      pairwise_matrix_jit_dispatch(distance_op, params, stream);
#else
      static_assert(
        cutlass_op_unavailable,
        "CUTLASS-backed pairwise_matrix_dispatch instantiations must be compiled as .cu");
#endif
    }
  }
}

};  // namespace cuvs::distance::detail
