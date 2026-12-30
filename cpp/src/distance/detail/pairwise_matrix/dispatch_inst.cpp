/*
 * SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <distance/detail/distance_ops/all_ops.cuh>          // ops::*
#include <distance/detail/kernels/rbf_fin_op.cuh>            // rbf_fin_op
#include <distance/detail/pairwise_matrix/dispatch-inl.cuh>  // dispatch
#include <raft/core/operators.hpp>                           // raft::identity_op

#define CUVS_INST_PAIRWISE_MATRIX_DISPATCH(OpTemplate, DataT, AccT, OutT, FinOpT, IdxT)       \
  template void cuvs::distance::detail::                                                      \
    pairwise_matrix_dispatch<OpTemplate<DataT, AccT, IdxT>, DataT, AccT, OutT, FinOpT, IdxT>( \
      OpTemplate<DataT, AccT, IdxT> distance_op,                                              \
      IdxT m,                                                                                 \
      IdxT n,                                                                                 \
      IdxT k,                                                                                 \
      const DataT* x,                                                                         \
      const DataT* y,                                                                         \
      const OutT* x_norm,                                                                     \
      const OutT* y_norm,                                                                     \
      OutT* out,                                                                              \
      FinOpT fin_op,                                                                          \
      cudaStream_t stream,                                                                    \
      bool is_row_major)

#define CUVS_INST_PAIRWISE_MATRIX_DISPATCH_STANDARD_OPS(DataT, AccT, OutT, IdxT)                   \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(cuvs::distance::detail::ops::canberra_distance_op,            \
                                     DataT,                                                        \
                                     AccT,                                                         \
                                     OutT,                                                         \
                                     raft::identity_op,                                            \
                                     IdxT);                                                        \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(cuvs::distance::detail::ops::correlation_distance_op,         \
                                     DataT,                                                        \
                                     AccT,                                                         \
                                     OutT,                                                         \
                                     raft::identity_op,                                            \
                                     IdxT);                                                        \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(                                                              \
    cuvs::distance::detail::ops::cosine_distance_op, DataT, AccT, OutT, raft::identity_op, IdxT);  \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(                                                              \
    cuvs::distance::detail::ops::hamming_distance_op, DataT, AccT, OutT, raft::identity_op, IdxT); \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(cuvs::distance::detail::ops::hellinger_distance_op,           \
                                     DataT,                                                        \
                                     AccT,                                                         \
                                     OutT,                                                         \
                                     raft::identity_op,                                            \
                                     IdxT);                                                        \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(cuvs::distance::detail::ops::jensen_shannon_distance_op,      \
                                     DataT,                                                        \
                                     AccT,                                                         \
                                     OutT,                                                         \
                                     raft::identity_op,                                            \
                                     IdxT);                                                        \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(                                                              \
    cuvs::distance::detail::ops::kl_divergence_op, DataT, AccT, OutT, raft::identity_op, IdxT);    \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(                                                              \
    cuvs::distance::detail::ops::l1_distance_op, DataT, AccT, OutT, raft::identity_op, IdxT);      \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(cuvs::distance::detail::ops::l2_unexp_distance_op,            \
                                     DataT,                                                        \
                                     AccT,                                                         \
                                     OutT,                                                         \
                                     raft::identity_op,                                            \
                                     IdxT);                                                        \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(                                                              \
    cuvs::distance::detail::ops::l_inf_distance_op, DataT, AccT, OutT, raft::identity_op, IdxT);   \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(cuvs::distance::detail::ops::lp_unexp_distance_op,            \
                                     DataT,                                                        \
                                     AccT,                                                         \
                                     OutT,                                                         \
                                     raft::identity_op,                                            \
                                     IdxT);                                                        \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(cuvs::distance::detail::ops::russel_rao_distance_op,          \
                                     DataT,                                                        \
                                     AccT,                                                         \
                                     OutT,                                                         \
                                     raft::identity_op,                                            \
                                     IdxT);                                                        \
  CUVS_INST_PAIRWISE_MATRIX_DISPATCH(                                                              \
    cuvs::distance::detail::ops::l2_exp_distance_op, DataT, AccT, OutT, raft::identity_op, IdxT)

CUVS_INST_PAIRWISE_MATRIX_DISPATCH_STANDARD_OPS(float, float, float, int);
CUVS_INST_PAIRWISE_MATRIX_DISPATCH_STANDARD_OPS(double, double, double, int);
CUVS_INST_PAIRWISE_MATRIX_DISPATCH_STANDARD_OPS(half, float, float, int);
CUVS_INST_PAIRWISE_MATRIX_DISPATCH(
  cuvs::distance::detail::ops::l2_exp_distance_op, float, float, float, raft::identity_op, int64_t);
CUVS_INST_PAIRWISE_MATRIX_DISPATCH(cuvs::distance::detail::ops::l2_exp_distance_op,
                                   double,
                                   double,
                                   double,
                                   raft::identity_op,
                                   int64_t);
CUVS_INST_PAIRWISE_MATRIX_DISPATCH(cuvs::distance::detail::ops::bitwise_hamming_distance_op,
                                   uint8_t,
                                   uint32_t,
                                   uint32_t,
                                   raft::identity_op,
                                   int64_t);
CUVS_INST_PAIRWISE_MATRIX_DISPATCH(cuvs::distance::detail::ops::l2_unexp_distance_op,
                                   float,
                                   float,
                                   float,
                                   cuvs::distance::kernels::rbf_fin_op<float>,
                                   int64_t);
CUVS_INST_PAIRWISE_MATRIX_DISPATCH(cuvs::distance::detail::ops::l2_unexp_distance_op,
                                   double,
                                   double,
                                   double,
                                   cuvs::distance::kernels::rbf_fin_op<double>,
                                   int64_t);

#undef CUVS_INST_PAIRWISE_MATRIX_DISPATCH_STANDARD_OPS
#undef CUVS_INST_PAIRWISE_MATRIX_DISPATCH
