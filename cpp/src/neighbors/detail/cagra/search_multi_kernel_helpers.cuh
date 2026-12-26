/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "hashmap.hpp"
#include "set_value_batch.cuh"

#include <cuvs/core/export.hpp>
#include <raft/core/detail/macros.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace cuvs::neighbors::cagra::detail {

CUVS_EXPORT void gather_source_indices(raft::resources const& res,
                                       uint32_t* dst,
                                       const uint32_t* source_indices,
                                       const uint32_t* src_indices,
                                       std::size_t ld_src,
                                       uint32_t num_queries,
                                       uint32_t topk);

CUVS_EXPORT void gather_source_indices(raft::resources const& res,
                                       int64_t* dst,
                                       const uint32_t* source_indices,
                                       const uint32_t* src_indices,
                                       std::size_t ld_src,
                                       uint32_t num_queries,
                                       uint32_t topk);

namespace multi_kernel_search {

template <class T>
void set_value(T* const dev_ptr, const T val, cudaStream_t cuda_stream);

template <class T>
void set_value(T* const dev_ptr, const T val, const std::size_t count, cudaStream_t cuda_stream);

template <class T>
auto get_value(const T* const dev_ptr, cudaStream_t stream) -> T
{
  T value;
  RAFT_CUDA_TRY(cudaMemcpyAsync(&value, dev_ptr, sizeof(value), cudaMemcpyDefault, stream));
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  return value;
}

template <class INDEX_T>
void pickup_next_parents(INDEX_T* const parent_candidates_ptr,
                         const std::size_t lds,
                         const std::size_t parent_candidates_size,
                         const std::size_t num_queries,
                         INDEX_T* const visited_hashmap_ptr,
                         const std::size_t hash_bitlen,
                         const std::size_t small_hash_bitlen,
                         INDEX_T* const parent_list_ptr,
                         const std::size_t ldd,
                         const std::size_t parent_list_size,
                         std::uint32_t* const terminate_flag,
                         cudaStream_t cuda_stream = 0);

template <class INDEX_T>
void remove_parent_bit(const std::uint32_t num_queries,
                       const std::uint32_t num_topk,
                       INDEX_T* const topk_indices_ptr,
                       const std::uint32_t ld,
                       cudaStream_t cuda_stream = 0);

template <class T, class S>
void batched_memcpy(T* const dst,
                    const uint64_t ld_dst,
                    const S* const src,
                    const uint64_t ld_src,
                    const uint64_t count,
                    const uint64_t batch_size,
                    cudaStream_t cuda_stream);

#ifdef __CUDACC__

template <class T>
RAFT_KERNEL set_value_kernel(T* const dev_ptr, const T val)
{
  *dev_ptr = val;
}

template <class T>
RAFT_KERNEL set_value_kernel(T* const dev_ptr, const T val, const std::size_t count)
{
  const auto tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= count) { return; }
  dev_ptr[tid] = val;
}

template <class T>
void set_value(T* const dev_ptr, const T val, cudaStream_t cuda_stream)
{
  set_value_kernel<T><<<1, 1, 0, cuda_stream>>>(dev_ptr, val);
}

template <class T>
void set_value(T* const dev_ptr, const T val, const std::size_t count, cudaStream_t cuda_stream)
{
  constexpr std::uint32_t block_size = 256;
  const auto grid_size               = (count + block_size - 1) / block_size;
  set_value_kernel<T><<<grid_size, block_size, 0, cuda_stream>>>(dev_ptr, val, count);
}

template <class T>
RAFT_KERNEL get_value_kernel(T* const host_ptr, const T* const dev_ptr)
{
  *host_ptr = *dev_ptr;
}

template <class T>
void get_value(T* const host_ptr, const T* const dev_ptr, cudaStream_t cuda_stream)
{
  get_value_kernel<T><<<1, 1, 0, cuda_stream>>>(host_ptr, dev_ptr);
}

template <class INDEX_T>
RAFT_KERNEL pickup_next_parents_kernel(
  INDEX_T* const parent_candidates_ptr,        // [num_queries, lds]
  const std::size_t lds,                       // (*) lds >= parent_candidates_size
  const std::uint32_t parent_candidates_size,  //
  INDEX_T* const visited_hashmap_ptr,          // [num_queries, 1 << hash_bitlen]
  const std::size_t hash_bitlen,
  const std::uint32_t small_hash_bitlen,
  INDEX_T* const parent_list_ptr,      // [num_queries, ldd]
  const std::size_t ldd,               // (*) ldd >= parent_list_size
  const std::size_t parent_list_size,  //
  std::uint32_t* const terminate_flag)
{
  constexpr INDEX_T index_msb_1_mask = utils::gen_index_msb_1_mask<INDEX_T>::value;

  const std::size_t ldb   = hashmap::get_size(hash_bitlen);
  const uint32_t query_id = blockIdx.x;
  if (threadIdx.x < 32) {
    // pickup next parents with single warp
    for (std::uint32_t i = threadIdx.x; i < parent_list_size; i += 32) {
      parent_list_ptr[i + (ldd * query_id)] = utils::get_max_value<INDEX_T>();
    }
    std::uint32_t parent_candidates_size_max = parent_candidates_size;
    if (parent_candidates_size % 32) {
      parent_candidates_size_max += 32 - (parent_candidates_size % 32);
    }
    std::uint32_t num_new_parents = 0;
    for (std::uint32_t j = threadIdx.x; j < parent_candidates_size_max; j += 32) {
      INDEX_T index;
      int new_parent = 0;
      if (j < parent_candidates_size) {
        index = parent_candidates_ptr[j + (lds * query_id)];
        if ((index & index_msb_1_mask) == 0) {  // check most significant bit
          new_parent = 1;
        }
      }
      const std::uint32_t ballot_mask = __ballot_sync(0xffffffff, new_parent);
      if (new_parent) {
        const auto i = __popc(ballot_mask & ((1 << threadIdx.x) - 1)) + num_new_parents;
        if (i < parent_list_size) {
          parent_list_ptr[i + (ldd * query_id)] = j;
          parent_candidates_ptr[j + (lds * query_id)] |=
            index_msb_1_mask;  // set most significant bit as used node
        }
      }
      num_new_parents += __popc(ballot_mask);
      if (num_new_parents >= parent_list_size) { break; }
    }
    if ((num_new_parents > 0) && (threadIdx.x == 0)) { *terminate_flag = 0; }
  } else if (small_hash_bitlen) {
    // reset small-hash
    hashmap::init(visited_hashmap_ptr + (ldb * query_id), hash_bitlen, 32);
  }

  if (small_hash_bitlen) {
    __syncthreads();
    // insert internal-topk indices into small-hash
    for (unsigned i = threadIdx.x; i < parent_candidates_size; i += blockDim.x) {
      auto key = parent_candidates_ptr[i + (lds * query_id)] &
                 ~index_msb_1_mask;  // clear most significant bit
      hashmap::insert(visited_hashmap_ptr + (ldb * query_id), hash_bitlen, key);
    }
  }
}

template <class INDEX_T>
void pickup_next_parents(INDEX_T* const parent_candidates_ptr,
                         const std::size_t lds,
                         const std::size_t parent_candidates_size,
                         const std::size_t num_queries,
                         INDEX_T* const visited_hashmap_ptr,
                         const std::size_t hash_bitlen,
                         const std::size_t small_hash_bitlen,
                         INDEX_T* const parent_list_ptr,
                         const std::size_t ldd,
                         const std::size_t parent_list_size,
                         std::uint32_t* const terminate_flag,
                         cudaStream_t cuda_stream)
{
  std::uint32_t block_size = 32;
  if (small_hash_bitlen) {
    block_size = 128;
    while (parent_candidates_size > block_size) {
      block_size *= 2;
    }
    block_size = std::min(block_size, (uint32_t)512);
  }
  pickup_next_parents_kernel<INDEX_T>
    <<<num_queries, block_size, 0, cuda_stream>>>(parent_candidates_ptr,
                                                  lds,
                                                  parent_candidates_size,
                                                  visited_hashmap_ptr,
                                                  hash_bitlen,
                                                  small_hash_bitlen,
                                                  parent_list_ptr,
                                                  ldd,
                                                  parent_list_size,
                                                  terminate_flag);
}

template <class INDEX_T>
RAFT_KERNEL remove_parent_bit_kernel(const std::uint32_t num_queries,
                                     const std::uint32_t num_topk,
                                     INDEX_T* const topk_indices_ptr,  // [ld, num_queries]
                                     const std::uint32_t ld)
{
  constexpr INDEX_T index_msb_1_mask = utils::gen_index_msb_1_mask<INDEX_T>::value;

  uint32_t i_query = blockIdx.x;
  if (i_query >= num_queries) return;

  for (unsigned i = threadIdx.x; i < num_topk; i += blockDim.x) {
    topk_indices_ptr[i + (ld * i_query)] &= ~index_msb_1_mask;  // clear most significant bit
  }
}

template <class INDEX_T>
void remove_parent_bit(const std::uint32_t num_queries,
                       const std::uint32_t num_topk,
                       INDEX_T* const topk_indices_ptr,
                       const std::uint32_t ld,
                       cudaStream_t cuda_stream)
{
  const std::size_t grid_size  = num_queries;
  const std::size_t block_size = 256;
  remove_parent_bit_kernel<<<grid_size, block_size, 0, cuda_stream>>>(
    num_queries, num_topk, topk_indices_ptr, ld);
}

template <class T, class S>
RAFT_KERNEL batched_memcpy_kernel(T* const dst,  // [batch_size, ld_dst]
                                  const uint64_t ld_dst,
                                  const S* const src,  // [batch_size, ld_src]
                                  const uint64_t ld_src,
                                  const uint64_t count,
                                  const uint64_t batch_size)
{
  const auto tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= count * batch_size) { return; }
  const auto i          = tid % count;
  const auto j          = tid / count;
  dst[i + (ld_dst * j)] = src[i + (ld_src * j)];
}

template <class T, class S>
void batched_memcpy(T* const dst,
                    const uint64_t ld_dst,
                    const S* const src,
                    const uint64_t ld_src,
                    const uint64_t count,
                    const uint64_t batch_size,
                    cudaStream_t cuda_stream)
{
  assert(ld_dst >= count);
  assert(ld_src >= count);
  constexpr uint32_t block_size = 256;
  const auto grid_size          = (batch_size * count + block_size - 1) / block_size;
  batched_memcpy_kernel<T, S>
    <<<grid_size, block_size, 0, cuda_stream>>>(dst, ld_dst, src, ld_src, count, batch_size);
}

#endif  // __CUDACC__

extern template CUVS_EXPORT void set_value<uint32_t>(uint32_t* const, const uint32_t, cudaStream_t);
extern template CUVS_EXPORT void set_value<uint32_t>(uint32_t* const,
                                                     const uint32_t,
                                                     const std::size_t,
                                                     cudaStream_t);
extern template CUVS_EXPORT void pickup_next_parents<uint32_t>(uint32_t* const,
                                                               const std::size_t,
                                                               const std::size_t,
                                                               const std::size_t,
                                                               uint32_t* const,
                                                               const std::size_t,
                                                               const std::size_t,
                                                               uint32_t* const,
                                                               const std::size_t,
                                                               const std::size_t,
                                                               std::uint32_t* const,
                                                               cudaStream_t);
extern template CUVS_EXPORT void remove_parent_bit<uint32_t>(
  const std::uint32_t, const std::uint32_t, uint32_t* const, const std::uint32_t, cudaStream_t);
extern template CUVS_EXPORT void batched_memcpy<uint32_t, uint32_t>(uint32_t* const,
                                                                    const uint64_t,
                                                                    const uint32_t* const,
                                                                    const uint64_t,
                                                                    const uint64_t,
                                                                    const uint64_t,
                                                                    cudaStream_t);
extern template CUVS_EXPORT void batched_memcpy<int64_t, uint32_t>(int64_t* const,
                                                                   const uint64_t,
                                                                   const uint32_t* const,
                                                                   const uint64_t,
                                                                   const uint64_t,
                                                                   const uint64_t,
                                                                   cudaStream_t);
extern template CUVS_EXPORT void batched_memcpy<float, float>(float* const,
                                                              const uint64_t,
                                                              const float* const,
                                                              const uint64_t,
                                                              const uint64_t,
                                                              const uint64_t,
                                                              cudaStream_t);

}  // namespace multi_kernel_search
}  // namespace cuvs::neighbors::cagra::detail
