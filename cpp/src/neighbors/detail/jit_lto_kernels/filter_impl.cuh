/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "filter.cuh"

#include <cstdint>

namespace cuvs::neighbors::detail {

template <typename BitsetT, typename IndexT>
__device__ bool sample_filter_none(const IndexT* const* const inds_ptrs,
                                   const uint32_t query_ix,
                                   const uint32_t cluster_ix,
                                   const uint32_t sample_ix,
                                   uint32_t* bitset_ptr,
                                   IndexT bitset_len,
                                   IndexT original_nbits)
{
  return true;
}

// Inline device-only equivalent of raft::core::bitset_view::test to avoid pulling host
// raft/core/resources.hpp and rmm headers into pure-device JIT-LTO fragments.
template <typename BitsetT, typename IndexT>
__device__ bool sample_filter_bitset(const IndexT* const* const inds_ptrs,
                                     const uint32_t query_ix,
                                     const uint32_t cluster_ix,
                                     const uint32_t sample_ix,
                                     uint32_t* bitset_ptr,
                                     IndexT bitset_len,
                                     IndexT original_nbits)
{
  constexpr IndexT nbits    = static_cast<IndexT>(sizeof(BitsetT) * 8);
  const IndexT sample_index = inds_ptrs[cluster_ix][sample_ix];
  IndexT bit_index          = 0;
  IndexT bit_offset         = 0;
  if (original_nbits == 0 || nbits == original_nbits) {
    bit_index  = sample_index / nbits;
    bit_offset = sample_index % nbits;
  } else {
    const IndexT original_bit_index  = sample_index / original_nbits;
    const IndexT original_bit_offset = sample_index % original_nbits;
    bit_index                        = original_bit_index * original_nbits / nbits;
    if (original_nbits > nbits) {
      bit_index += original_bit_offset / nbits;
      bit_offset = original_bit_offset % nbits;
    } else {
      const IndexT ratio = nbits / original_nbits;
      bit_offset += (original_bit_index % ratio) * original_nbits;
      bit_offset += original_bit_offset % nbits;
    }
  }
  const BitsetT bit_element = reinterpret_cast<const BitsetT*>(bitset_ptr)[bit_index];
  return (bit_element & (BitsetT{1} << bit_offset)) != 0;
}

}  // namespace cuvs::neighbors::detail
