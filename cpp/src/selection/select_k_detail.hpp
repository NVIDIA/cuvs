/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>
#include <raft/matrix/select_k_types.hpp>

#include <cstddef>
#include <cstdint>

namespace cuvs::selection::detail {

template <typename T, typename IdxT>
void xor_sign_bit_u32(raft::resources const& handle, const uint32_t* in, uint32_t* out, size_t n);

template <typename T, typename IdxT>
void segmented_sort_by_key(raft::resources const& handle,
                           raft::device_vector_view<const IdxT, IdxT> offsets,
                           raft::device_vector_view<T, IdxT> keys,
                           raft::device_vector_view<IdxT, IdxT> values,
                           bool asc);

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

}  // namespace cuvs::selection::detail
