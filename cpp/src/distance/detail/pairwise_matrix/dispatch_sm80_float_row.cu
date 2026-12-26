/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <distance/detail/pairwise_matrix/dispatch_sm80.cuh>
#include <raft/core/operators.hpp>

template void cuvs::distance::detail::
  pairwise_matrix_sm80_launch_layout<float, float, float, raft::identity_op, true>(
    cuvs::distance::detail::pairwise_cutlass_mode mode,
    cuvs::distance::detail::pairwise_matrix_params<int64_t, float, float, raft::identity_op> params,
    int vec_len,
    cudaStream_t stream);

template bool
cuvs::distance::detail::try_pairwise_matrix_sm80_dispatch<float, float, float, raft::identity_op>(
  cuvs::distance::detail::pairwise_cutlass_mode mode,
  cuvs::distance::detail::pairwise_matrix_params<int64_t, float, float, raft::identity_op> params,
  cudaStream_t stream);
