/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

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

}  // namespace cuvs::selection::detail
