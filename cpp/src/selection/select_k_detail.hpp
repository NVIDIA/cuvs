/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>
#include <raft/matrix/select_k_types.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>

namespace cuvs::selection::detail {

template <typename T, typename IdxT>
void xor_sign_bit_u32(raft::resources const& handle, const uint32_t* in, uint32_t* out, size_t n);

template <typename T, typename IdxT>
void fill_strided_offsets(raft::resources const& handle, IdxT* offsets, size_t n, IdxT stride);

template <typename T, typename IdxT>
void segmented_sort_by_key(raft::resources const& handle,
                           raft::device_vector_view<const IdxT, IdxT> offsets,
                           raft::device_vector_view<T, IdxT> keys,
                           raft::device_vector_view<IdxT, IdxT> values,
                           bool asc);

template <typename T, typename IdxT>
void select_k_radix_dense(raft::resources const& handle,
                          const T* in_val,
                          const IdxT* in_idx,
                          size_t batch_size,
                          size_t len,
                          int k,
                          T* out_val,
                          IdxT* out_idx,
                          bool select_min,
                          raft::matrix::SelectAlgo algo,
                          const IdxT* len_i);

template <typename T, typename IdxT>
void select_k_warpsort_dist_dense(raft::resources const& handle,
                                  const T* in_val,
                                  const IdxT* in_idx,
                                  size_t batch_size,
                                  size_t len,
                                  int k,
                                  T* out_val,
                                  IdxT* out_idx,
                                  bool select_min,
                                  raft::matrix::SelectAlgo algo);

template <typename T, typename IdxT>
void select_k_warpsort_imm_dense(raft::resources const& handle,
                                 const T* in_val,
                                 const IdxT* in_idx,
                                 size_t batch_size,
                                 size_t len,
                                 int k,
                                 T* out_val,
                                 IdxT* out_idx,
                                 bool select_min,
                                 raft::matrix::SelectAlgo algo);

template <typename T, typename IdxT>
void select_k_warpsort_filt_dense(raft::resources const& handle,
                                  const T* in_val,
                                  const IdxT* in_idx,
                                  size_t batch_size,
                                  size_t len,
                                  int k,
                                  T* out_val,
                                  IdxT* out_idx,
                                  bool select_min);

template <typename T, typename IdxT>
void select_k_warpsort_csr(raft::resources const& handle,
                           const T* in_val,
                           const IdxT* in_idx,
                           const IdxT* in_indptr,
                           size_t batch_size,
                           size_t len,
                           int k,
                           T* out_val,
                           IdxT* out_idx,
                           bool select_min,
                           raft::matrix::SelectAlgo algo);

template <typename T, typename IdxT>
void select_k_warpsort_csr_imm(raft::resources const& handle,
                               const T* in_val,
                               const IdxT* in_idx,
                               const IdxT* in_indptr,
                               size_t batch_size,
                               size_t len,
                               int k,
                               T* out_val,
                               IdxT* out_idx,
                               bool select_min);

template <typename T, typename IdxT>
void warpsort_dist_ext_calc_launch_params(raft::resources const& handle,
                                          size_t batch_size,
                                          size_t len,
                                          int k,
                                          int* p_num_of_block,
                                          int* p_num_of_warp);

template <typename T, typename IdxT>
void warpsort_dist_ext_dense_launch(int k,
                                    bool select_min,
                                    size_t batch_size,
                                    size_t len,
                                    int num_blocks,
                                    int block_dim,
                                    size_t smem_size,
                                    const T* in_key,
                                    const IdxT* in_idx,
                                    T* out_key,
                                    IdxT* out_idx,
                                    cuda::stream_ref stream);

template <typename T, typename IdxT>
void warpsort_imm_calc_launch_params(raft::resources const& handle,
                                     size_t batch_size,
                                     size_t len,
                                     int k,
                                     int* p_num_of_block,
                                     int* p_num_of_warp);

template <typename T, typename IdxT>
void warpsort_imm_dense_launch(int k,
                               bool select_min,
                               size_t batch_size,
                               size_t len,
                               int num_blocks,
                               int block_dim,
                               size_t smem_size,
                               const T* in_key,
                               const IdxT* in_idx,
                               T* out_key,
                               IdxT* out_idx,
                               cuda::stream_ref stream);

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
                        bool fused_last_filter);

}  // namespace cuvs::selection::detail
