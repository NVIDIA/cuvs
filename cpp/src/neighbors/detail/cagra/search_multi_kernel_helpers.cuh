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

template <class INDEX_T, class DISTANCE_T>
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
                         INDEX_T* const neighbor_indices_ptr,
                         DISTANCE_T* const neighbor_distances_ptr,
                         const std::size_t neighbor_size,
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
extern template CUVS_EXPORT void pickup_next_parents<uint32_t, float>(uint32_t* const,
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
                                                                      uint32_t* const,
                                                                      float* const,
                                                                      const std::size_t,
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
