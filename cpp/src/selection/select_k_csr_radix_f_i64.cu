/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <selection/select_k_detail.hpp>

#include <raft/matrix/detail/select_radix.cuh>

namespace cuvs::selection::detail {

template <typename T, typename IdxT>
void select_k_radix_csr(raft::resources const& handle,
                        const T* in_val,
                        const IdxT* in_idx,
                        const IdxT* in_indptr,
                        size_t batch_size,
                        size_t len,
                        int k,
                        T* out_val,
                        IdxT* out_idx,
                        bool select_min,
                        bool fused_last_filter)
{
  using row_layout = raft::matrix::detail::select::csr_layout<IdxT>;
  raft::matrix::detail::select::radix::select_k<T, IdxT, 11, 512, row_layout>(handle,
                                                                              in_val,
                                                                              in_idx,
                                                                              batch_size,
                                                                              len,
                                                                              k,
                                                                              out_val,
                                                                              out_idx,
                                                                              select_min,
                                                                              fused_last_filter,
                                                                              in_indptr);
}

template void select_k_radix_csr<float, int64_t>(raft::resources const&,
                                                 const float*,
                                                 const int64_t*,
                                                 const int64_t*,
                                                 size_t,
                                                 size_t,
                                                 int,
                                                 float*,
                                                 int64_t*,
                                                 bool,
                                                 bool);

}  // namespace cuvs::selection::detail
