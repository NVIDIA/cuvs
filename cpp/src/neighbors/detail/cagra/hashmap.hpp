/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <raft/core/detail/macros.hpp>
#ifdef __CUDACC__
#include "device_utils.hpp"

#endif

#include <cstdint>

#define HASHMAP_LINEAR_PROBING

// #pragma GCC diagnostic push
// #pragma GCC diagnostic ignored
// #pragma GCC diagnostic pop
namespace cuvs::neighbors::cagra::detail {
namespace hashmap {

RAFT_INLINE_FUNCTION uint32_t get_size(const uint32_t bitlen) { return 1U << bitlen; }

#ifdef __CUDACC__

template <class IdxT>
RAFT_DEVICE_INLINE_FUNCTION IdxT hashmap_atomic_cas(IdxT* addr, IdxT compare, IdxT val)
{
  if constexpr (sizeof(IdxT) == 4) {
    return static_cast<IdxT>(atomicCAS(reinterpret_cast<unsigned int*>(addr),
                                       static_cast<unsigned int>(compare),
                                       static_cast<unsigned int>(val)));
  } else {
    return static_cast<IdxT>(atomicCAS(reinterpret_cast<unsigned long long int*>(addr),
                                       static_cast<unsigned long long int>(compare),
                                       static_cast<unsigned long long int>(val)));
  }
}

template <class IdxT>
RAFT_DEVICE_INLINE_FUNCTION void init(IdxT* const table,
                                      const unsigned bitlen,
                                      unsigned FIRST_TID = 0)
{
  if (threadIdx.x < FIRST_TID) return;
  for (unsigned i = threadIdx.x - FIRST_TID; i < get_size(bitlen); i += blockDim.x - FIRST_TID) {
    table[i] = ~static_cast<IdxT>(0);
  }
}

template <class IdxT, unsigned SUPPORT_REMOVE = 0>
RAFT_DEVICE_INLINE_FUNCTION uint32_t insert(IdxT* const table,
                                            const uint32_t bitlen,
                                            const IdxT key)
{
  // Open addressing is used for collision resolution
  const uint32_t size     = get_size(bitlen);
  const uint32_t bit_mask = size - 1;
#ifdef HASHMAP_LINEAR_PROBING
  // Linear probing
  IdxT index                = (key ^ (key >> bitlen)) & bit_mask;
  constexpr uint32_t stride = 1;
#else
  // Double hashing
  uint32_t index        = key & bit_mask;
  const uint32_t stride = (key >> bitlen) * 2 + 1;
#endif
  constexpr IdxT hashval_empty = ~static_cast<IdxT>(0);
  const IdxT removed_key       = key | utils::gen_index_msb_1_mask<IdxT>::value;
  for (unsigned i = 0; i < size; i++) {
    const IdxT old = hashmap_atomic_cas(&table[index], hashval_empty, key);
    if (old == hashval_empty) {
      return 1;
    } else if (old == key) {
      return 0;
    } else if (SUPPORT_REMOVE) {
      // Checks if this key has been removed before.
      const uint32_t old = hashmap_atomic_cas(&table[index], removed_key, key);
      if (old == removed_key) {
        return 1;
      } else if (old == key) {
        return 0;
      }
    }
    index = (index + stride) & bit_mask;
  }
  return 0;
}

template <class IdxT, unsigned SUPPORT_REMOVE = 0>
RAFT_DEVICE_INLINE_FUNCTION uint32_t search(IdxT* table, const uint32_t bitlen, const IdxT key)
{
  const uint32_t size     = get_size(bitlen);
  const uint32_t bit_mask = size - 1;
#ifdef HASHMAP_LINEAR_PROBING
  // Linear probing
  IdxT index                = (key ^ (key >> bitlen)) & bit_mask;
  constexpr uint32_t stride = 1;
#else
  // Double hashing
  IdxT index            = key & bit_mask;
  const uint32_t stride = (key >> bitlen) * 2 + 1;
#endif
  constexpr IdxT hashval_empty = ~static_cast<IdxT>(0);
  const IdxT removed_key       = key | utils::gen_index_msb_1_mask<IdxT>::value;
  for (unsigned i = 0; i < size; i++) {
    const IdxT val = table[index];
    if (val == key) {
      return 1;
    } else if (val == hashval_empty) {
      return 0;
    } else if (SUPPORT_REMOVE) {
      // Check if this key has been removed.
      if (val == removed_key) { return 0; }
    }
    index = (index + stride) & bit_mask;
  }
  return 0;
}

template <class IdxT>
RAFT_DEVICE_INLINE_FUNCTION uint32_t remove(IdxT* table, const uint32_t bitlen, const IdxT key)
{
  const uint32_t size     = get_size(bitlen);
  const uint32_t bit_mask = size - 1;
#ifdef HASHMAP_LINEAR_PROBING
  // Linear probing
  IdxT index                = (key ^ (key >> bitlen)) & bit_mask;
  constexpr uint32_t stride = 1;
#else
  // Double hashing
  IdxT index            = key & bit_mask;
  const uint32_t stride = (key >> bitlen) * 2 + 1;
#endif
  constexpr IdxT hashval_empty = ~static_cast<IdxT>(0);
  const IdxT removed_key       = key | utils::gen_index_msb_1_mask<IdxT>::value;
  for (unsigned i = 0; i < size; i++) {
    // To remove a key, set the MSB to 1.
    const uint32_t old = hashmap_atomic_cas(&table[index], key, removed_key);
    if (old == key) {
      return 1;
    } else if (old == hashval_empty) {
      return 0;
    }
    index = (index + stride) & bit_mask;
  }
  return 0;
}

template <class IdxT, unsigned SUPPORT_REMOVE = 0>
RAFT_DEVICE_INLINE_FUNCTION uint32_t
insert(unsigned team_size, IdxT* const table, const uint32_t bitlen, const IdxT key)
{
  IdxT ret = 0;
  if (threadIdx.x % team_size == 0) { ret = insert(table, bitlen, key); }
  for (unsigned offset = 1; offset < team_size; offset *= 2) {
    ret |= __shfl_xor_sync(0xffffffff, ret, offset);
  }
  return ret;
}

#endif  // __CUDACC__

}  // namespace hashmap
}  // namespace cuvs::neighbors::cagra::detail
