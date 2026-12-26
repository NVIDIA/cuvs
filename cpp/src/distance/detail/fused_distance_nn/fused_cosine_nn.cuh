/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "fused_l2_nn.cuh"

namespace cuvs {
namespace distance {

namespace detail {

template <typename DataT,
          typename OutT,
          typename IdxT,
          typename Policy,
          typename ReduceOpT,
          typename KVPReduceOpT>
void fusedCosineNN(OutT* min,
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
                   cudaStream_t stream)
{
  (void)sqrt;
  fusedL2OrCosineNNImpl<DataT, OutT, IdxT, Policy, ReduceOpT, KVPReduceOpT>(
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
    ops::l2_or_cosine_mode::cosine,
    stream);
}

}  // namespace detail
}  // namespace distance
}  // namespace cuvs
