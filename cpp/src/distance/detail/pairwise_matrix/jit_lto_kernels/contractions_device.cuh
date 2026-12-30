/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/operators.hpp>
#include <raft/linalg/contractions.cuh>

namespace cuvs::distance::detail {

using pairwise_void_op     = raft::void_op;
using pairwise_identity_op = raft::identity_op;

template <typename DataT, int _veclen, int _kblk, int _rpt, int _cpt, int _tr, int _tc>
using pairwise_kernel_policy =
  raft::linalg::KernelPolicy<DataT, _veclen, _kblk, _rpt, _cpt, _tr, _tc>;

template <typename DataT, int _veclen, int _kblk, int _rpt, int _cpt, int _tr, int _tc>
using pairwise_col_kernel_policy =
  raft::linalg::ColKernelPolicy<DataT, _veclen, _kblk, _rpt, _cpt, _tr, _tc>;

template <typename DataT, int _veclen>
using pairwise_policy_4x4 = raft::linalg::Policy4x4<DataT, _veclen>;

template <typename DataT, typename IdxT, typename Policy, bool isRowMajor = true>
using pairwise_contractions_nt = raft::linalg::Contractions_NT<DataT, IdxT, Policy, isRowMajor>;

}  // namespace cuvs::distance::detail
