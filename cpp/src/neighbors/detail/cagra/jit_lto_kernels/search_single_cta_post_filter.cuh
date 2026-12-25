/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../topk_by_radix.cuh"
#include "search_single_cta_device_helpers.cuh"

#include <cub/warp/warp_scan.cuh>

namespace cuvs::neighbors::cagra::detail::single_cta_search {

// Preserve the resident graph's historical masked sentinel. Never look up a
// missing result in the source map, even when the output is wider than the IDs.
template <typename IndexT, typename SourceIndexT>
RAFT_DEVICE_INLINE_FUNCTION uint64_t output_id(IndexT id, const SourceIndexT* source_indices)
{
  constexpr auto mask = utils::gen_index_msb_1_mask<IndexT>::value;
  if (source_indices == nullptr) { return id & ~mask; }
  if (id == utils::get_max_value<IndexT>()) { return ~uint64_t{0}; }
  return source_indices[id & ~mask];
}

// The prefix is sorted (swizzled for bitonic selection). The candidate tail may
// still contain IDs retained in the prefix. All threads in the CTA participate.
template <bool TOPK_BY_BITONIC_SORT,
          bool BITONIC_SORT_AND_MERGE_MULTI_WARPS,
          typename IndexT,
          typename DistanceT,
          typename Predicate>
RAFT_DEVICE_INLINE_FUNCTION void post_filter(IndexT* result_indices_buffer,
                                             DistanceT* result_distances_buffer,
                                             std::uint32_t top_k,
                                             std::uint32_t internal_topk,
                                             std::uint32_t max_itopk,
                                             std::uint32_t candidate_count,
                                             std::uint32_t max_candidates,
                                             std::uint32_t result_buffer_size,
                                             IndexT* local_visited_hashmap_ptr,
                                             std::uint32_t hash_bitlen,
                                             std::uint32_t* topk_ws,
                                             std::uint32_t* smem_work_ptr,
                                             Predicate keep)
{
  if constexpr (TOPK_BY_BITONIC_SORT) {
    // Sorting stores the first min(candidate_count, internal_topk) candidates in
    // swizzled order. Full warps occupy the same physical slots in either layout,
    // but a partial warp can move valid candidates beyond the logical tail. Bring
    // that last warp back into the linear range consumed by filtering and by the
    // runtime sort-and-merge wrapper below. Other candidate slots stay untouched.
    auto const sorted_candidates =
      candidate_count < internal_topk ? candidate_count : internal_topk;
    constexpr std::uint32_t warp_size = 32;
    if (sorted_candidates % warp_size != 0) {
      if (threadIdx.x < warp_size) {
        auto const offset = (sorted_candidates / warp_size) * warp_size + threadIdx.x;
        auto index        = raft::upper_bound<IndexT>();
        auto distance     = raft::upper_bound<DistanceT>();
        if (offset < sorted_candidates) {
          auto const source = internal_topk + device::swizzling(offset);
          index             = result_indices_buffer[source];
          distance          = result_distances_buffer[source];
        }
        // Every lane must load its source before another lane overwrites it.
        __syncwarp();
        result_indices_buffer[internal_topk + offset]   = index;
        result_distances_buffer[internal_topk + offset] = distance;
      }
      __syncthreads();
    }
  }

  constexpr IndexT index_msb_1_mask = utils::gen_index_msb_1_mask<IndexT>::value;
  const IndexT invalid_index        = utils::get_max_value<IndexT>();

  for (unsigned i = threadIdx.x; i < result_buffer_size; i += blockDim.x) {
    const auto node_id = result_indices_buffer[i] & ~index_msb_1_mask;
    if (node_id != (invalid_index & ~index_msb_1_mask) && !keep(node_id)) {
      result_distances_buffer[i] = utils::get_max_value<DistanceT>();
      result_indices_buffer[i]   = invalid_index;
    }
  }

  __syncthreads();
  // Move invalid index items to the end of the buffer without sorting the entire buffer
  using scan_op_t    = cub::WarpScan<unsigned>;
  auto& temp_storage = *reinterpret_cast<typename scan_op_t::TempStorage*>(smem_work_ptr);

  constexpr std::uint32_t warp_size = 32;
  if (threadIdx.x < warp_size) {
    std::uint32_t num_found_valid = 0;
    for (std::uint32_t buffer_offset = 0; buffer_offset < internal_topk;
         buffer_offset += warp_size) {
      auto src_position = buffer_offset + threadIdx.x;
      if constexpr (TOPK_BY_BITONIC_SORT) { src_position = device::swizzling(src_position); }
      // Read the complete warp before compacting in place: an earlier lane can
      // overwrite a later lane's source slot, especially with the bitonic layout.
      auto const result_index    = result_indices_buffer[src_position];
      auto const result_distance = result_distances_buffer[src_position];
      const std::uint32_t is_valid_index =
        (result_index & ~index_msb_1_mask) == (invalid_index & ~index_msb_1_mask) ? 0 : 1;
      __syncwarp();
      std::uint32_t new_position;
      scan_op_t(temp_storage).InclusiveSum(is_valid_index, new_position);
      if (is_valid_index) {
        auto dst_position = num_found_valid + (new_position - 1);
        if constexpr (TOPK_BY_BITONIC_SORT) { dst_position = device::swizzling(dst_position); }
        result_indices_buffer[dst_position]   = result_index;
        result_distances_buffer[dst_position] = result_distance;
      }
      __syncwarp();

      num_found_valid += __shfl_sync(0xffffffffu, new_position, warp_size - 1);
      if (num_found_valid >= top_k) { break; }
    }

    if (num_found_valid < top_k) {
      for (std::uint32_t i = num_found_valid + threadIdx.x; i < internal_topk; i += warp_size) {
        auto position = i;
        if constexpr (TOPK_BY_BITONIC_SORT) { position = device::swizzling(position); }
        result_indices_buffer[position]   = invalid_index;
        result_distances_buffer[position] = utils::get_max_value<DistanceT>();
      }
    }
  }

  // All threads must observe the first warp's compaction before deciding whether
  // to enter the block-wide fallback merge.
  __syncthreads();
  // Refill from the tail only when compaction left too few results.
  auto last_result = top_k - 1;
  if constexpr (TOPK_BY_BITONIC_SORT) { last_result = device::swizzling(last_result); }
  if (top_k > internal_topk || result_indices_buffer[last_result] == invalid_index) {
    // Selection can leave retained IDs in the candidate tail. Keep those IDs in
    // the compacted prefix and remove duplicate candidates before merging again.
    // Traversal has finished. Limit the reset to a prefix sized for the retained
    // IDs and the entire tail. Never exceed the planner's allocation.
    // ceil(log2(result_buffer_size)) + 1 targets a load factor of at most 1/2.
    auto const dedup_bitlen = min(hash_bitlen, 33u - __clz(result_buffer_size - 1u));
    hashmap::init(local_visited_hashmap_ptr, dedup_bitlen);
    __syncthreads();
    for (std::uint32_t i = threadIdx.x; i < internal_topk; i += blockDim.x) {
      auto const node_id = result_indices_buffer[i] & ~index_msb_1_mask;
      if (node_id != (invalid_index & ~index_msb_1_mask)) {
        hashmap::insert(local_visited_hashmap_ptr, dedup_bitlen, node_id);
      }
    }
    __syncthreads();
    // The runtime wrapper first loads and sorts candidates from linear slots,
    // then writes a swizzled list for its merge. Deduplicate the same linear range.
    for (std::uint32_t offset = threadIdx.x; offset < result_buffer_size - internal_topk;
         offset += blockDim.x) {
      auto const i       = internal_topk + offset;
      auto const node_id = result_indices_buffer[i] & ~index_msb_1_mask;
      if (node_id != (invalid_index & ~index_msb_1_mask) &&
          !hashmap::insert(local_visited_hashmap_ptr, dedup_bitlen, node_id)) {
        result_indices_buffer[i]   = invalid_index;
        result_distances_buffer[i] = utils::get_max_value<DistanceT>();
      }
    }
    __syncthreads();
    if constexpr (TOPK_BY_BITONIC_SORT) {
      topk_by_bitonic_sort_and_merge<BITONIC_SORT_AND_MERGE_MULTI_WARPS>(
        result_distances_buffer,
        result_indices_buffer,
        max_itopk,
        internal_topk,
        result_distances_buffer + internal_topk,
        result_indices_buffer + internal_topk,
        max_candidates,
        candidate_count,
        topk_ws,
        false);
    } else {
      // The radix path has a linear layout and may have more than 256 candidates.
      // Filtering can increase the selection threshold, so discard the old hint.
      if (threadIdx.x == 0) { topk_ws[0] = ~0u; }
      __syncthreads();
      topk_by_radix_sort<IndexT>{}(max_itopk,
                                   internal_topk,
                                   result_buffer_size,
                                   reinterpret_cast<std::uint32_t*>(result_distances_buffer),
                                   result_indices_buffer,
                                   reinterpret_cast<std::uint32_t*>(result_distances_buffer),
                                   result_indices_buffer,
                                   nullptr,
                                   topk_ws,
                                   true,
                                   smem_work_ptr);
    }
  }
  __syncthreads();
}

}  // namespace cuvs::neighbors::cagra::detail::single_cta_search
