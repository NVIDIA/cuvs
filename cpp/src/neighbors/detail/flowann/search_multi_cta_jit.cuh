/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * FlowANN is described in "Disentangling Graph Dependencies for Efficient
 * Billion-Scale GPU Vector Search" (OSDI 2026).
 */

#pragma once

#include "tiered_graph.cuh"

#include <neighbors/detail/cagra/search_multi_cta_helpers.cuh>

namespace cuvs::neighbors::cagra::experimental::flowann::detail {

template <typename DataT, typename IndexT, typename DistanceT, typename SourceIndexT>
__device__ void search_multi_cta_kernel_jit(
  IndexT* result_indices,
  DistanceT* result_distances,
  const cuvs::neighbors::cagra::detail::dataset_descriptor_base_t<DataT, IndexT, DistanceT>*
    dataset_desc,
  const DataT* queries,
  std::uint32_t query_stride,
  const std::uint8_t* inner_graph,
  std::uint32_t inner_row_length,
  std::uint32_t node_per_cacheline,
  std::uint32_t n_bits,
  const std::uint32_t* subgraph_offsets,
  const std::uint32_t* subgraph_ids,
  queue_view* queues,
  std::uint32_t num_queues,
  std::uint32_t max_elements,
  std::uint32_t graph_degree,
  std::uint32_t cross_graph_degree,
  const SourceIndexT* source_indices,
  unsigned num_distillation,
  std::uint64_t rand_xor_mask,
  const IndexT* seeds,
  std::uint32_t num_seeds,
  const std::uint32_t* seed_cross_graph,
  const IndexT* seed_lookup_keys,
  const std::uint32_t* seed_lookup_values,
  std::uint32_t seed_lookup_capacity,
  std::uint32_t visited_hash_bitlen,
  IndexT* traversed_hashmap,
  std::uint32_t traversed_hash_bitlen,
  std::uint32_t itopk_size,
  std::uint32_t min_iterations,
  std::uint32_t max_iterations,
  std::uint32_t* num_executed_iterations,
  IndexT graph_size,
  std::uint32_t query_id_offset,
  float sync_window_scale,
  std::uint32_t sync_drop_threshold,
  cuvs::neighbors::cagra::detail::cagra_sample_filter<SourceIndexT> filter_payload)
{
  __shared__ graph_state<IndexT> state;
  auto const query_id = blockIdx.y;
  auto const queue_id = query_id % num_queues;
  tiered_graph<DataT, IndexT, DistanceT> graph{inner_graph,
                                               inner_row_length,
                                               node_per_cacheline,
                                               n_bits,
                                               subgraph_offsets,
                                               subgraph_ids,
                                               seeds,
                                               seed_cross_graph,
                                               seed_lookup_keys,
                                               seed_lookup_values,
                                               seed_lookup_capacity,
                                               num_seeds,
                                               queues[queue_id],
                                               graph_degree,
                                               cross_graph_degree,
                                               graph_size,
                                               sync_window_scale,
                                               sync_drop_threshold,
                                               &state};

  namespace cagra_detail = cuvs::neighbors::cagra::detail;
  namespace hashmap      = cagra_detail::hashmap;
  namespace utils        = cagra_detail::utils;
  using cagra_detail::setup_workspace;
  using cagra_detail::device::compute_distance_to_random_nodes_jit;
  using cuvs::neighbors::detail::sample_filter;
  auto const num_cta_per_query = gridDim.x;
  auto const cta_id            = blockIdx.x;
  using cagra_detail::multi_cta_search::pickup_next_parent;
  using cagra_detail::multi_cta_search::topk_by_bitonic_sort;
  using cagra_detail::multi_cta_search::topk_by_bitonic_sort_wrapper_128;
  using cagra_detail::multi_cta_search::topk_by_bitonic_sort_wrapper_256;
  using cagra_detail::multi_cta_search::topk_by_bitonic_sort_wrapper_64;

  auto to_source_index = [source_indices](IndexT id) {
    return source_indices ? source_indices[id] : static_cast<SourceIndexT>(id);
  };

  extern __shared__ uint8_t smem[];

  // Explicit entry points are shared by all queries and never mixed with random nodes.
  bool const fixed_seeds           = seeds != nullptr && num_seeds != 0;
  auto const capacity              = itopk_size + graph.candidate_capacity(1);
  auto const result_buffer_size    = fixed_seeds ? std::max(capacity, num_seeds) : capacity;
  const auto result_buffer_size_32 = raft::round_up_safe<uint32_t>(result_buffer_size, 32);
  assert(result_buffer_size_32 <= max_elements);

  // Get smem_ws_size_in_bytes directly from base descriptor
  uint32_t smem_ws_size_in_bytes = dataset_desc->smem_ws_size_in_bytes();

  auto smem_desc = setup_workspace<DataT, IndexT, DistanceT>(
    dataset_desc,
    smem,
    query_stride == 0 ? queries : queries + static_cast<std::size_t>(query_id) * query_stride,
    query_stride == 0 ? query_id : 0);

  auto* __restrict__ result_indices_buffer =
    reinterpret_cast<IndexT*>(smem + smem_ws_size_in_bytes);
  auto* __restrict__ result_distances_buffer =
    reinterpret_cast<DistanceT*>(result_indices_buffer + result_buffer_size_32);
  auto* __restrict__ local_visited_hashmap_ptr =
    reinterpret_cast<IndexT*>(result_distances_buffer + result_buffer_size_32);
  auto* __restrict__ parent_indices_buffer =
    reinterpret_cast<IndexT*>(local_visited_hashmap_ptr + hashmap::get_size(visited_hash_bitlen));
  auto* __restrict__ result_position = reinterpret_cast<int*>(parent_indices_buffer + 1);

  IndexT* const local_traversed_hashmap_ptr =
    traversed_hashmap + (hashmap::get_size(traversed_hash_bitlen) * query_id);

  constexpr IndexT invalid_index    = ~static_cast<IndexT>(0);
  constexpr IndexT index_msb_1_mask = utils::gen_index_msb_1_mask<IndexT>::value;

  for (unsigned i = threadIdx.x; i < result_buffer_size_32; i += blockDim.x) {
    result_indices_buffer[i]   = invalid_index;
    result_distances_buffer[i] = utils::get_max_value<DistanceT>();
  }
  hashmap::init<IndexT>(local_visited_hashmap_ptr, visited_hash_bitlen);
  graph.initialize();
  __syncthreads();

  auto const block_id                = fixed_seeds ? 0u : cta_id + num_cta_per_query * query_id;
  auto const num_blocks              = fixed_seeds ? 1u : num_cta_per_query * gridDim.y;
  auto const initial_candidate_count = fixed_seeds ? num_seeds : graph_degree;
  compute_distance_to_random_nodes_jit<IndexT, DistanceT, DataT>(
    result_indices_buffer,
    result_distances_buffer,
    smem_desc,
    initial_candidate_count,
    fixed_seeds ? 1u : num_distillation,
    rand_xor_mask,
    seeds,
    num_seeds,
    local_visited_hashmap_ptr,
    visited_hash_bitlen,
    local_traversed_hashmap_ptr,
    traversed_hash_bitlen,
    block_id,
    num_blocks,
    graph_size);
  __syncthreads();

  uint32_t iter = 0;
  while (1) {
    if (threadIdx.x < 32) {
      // [1st warp] Topk with bitonic sort
      if constexpr (std::is_same_v<IndexT, uint32_t>) {
        // use a non-template wrapper function to avoid pre-inlining the topk_by_bitonic_sort
        // function (vs post-inlining, this impacts register pressure)
        if (max_elements <= 64) {
          topk_by_bitonic_sort_wrapper_64(
            result_distances_buffer, result_indices_buffer, result_buffer_size_32);
        } else if (max_elements <= 128) {
          topk_by_bitonic_sort_wrapper_128(
            result_distances_buffer, result_indices_buffer, result_buffer_size_32);
        } else {
          assert(max_elements <= 256);
          topk_by_bitonic_sort_wrapper_256(
            result_distances_buffer, result_indices_buffer, result_buffer_size_32);
        }
      } else {
        if (max_elements <= 64) {
          topk_by_bitonic_sort<64, IndexT>(
            result_distances_buffer, result_indices_buffer, result_buffer_size_32);
        } else if (max_elements <= 128) {
          topk_by_bitonic_sort<128, IndexT>(
            result_distances_buffer, result_indices_buffer, result_buffer_size_32);
        } else {
          assert(max_elements <= 256);
          topk_by_bitonic_sort<256, IndexT>(
            result_distances_buffer, result_indices_buffer, result_buffer_size_32);
        }
      }
    }
    __syncthreads();

    if (iter + 1 >= max_iterations) { break; }

    if (threadIdx.x < 32) {
      // [1st warp] Pick up a next parent
      pickup_next_parent<IndexT, DistanceT>(parent_indices_buffer,
                                            result_indices_buffer,
                                            result_distances_buffer,
                                            local_traversed_hashmap_ptr,
                                            traversed_hash_bitlen);
    } else {
      // [Other warps] Reset visited hashmap
      hashmap::init<IndexT>(local_visited_hashmap_ptr, visited_hash_bitlen, 32);
    }
    __syncthreads();

    if ((parent_indices_buffer[0] == invalid_index) && (iter >= min_iterations)) { break; }

    for (unsigned i = threadIdx.x; i < result_buffer_size_32; i += blockDim.x) {
      IndexT index = result_indices_buffer[i];
      if (index == invalid_index) { continue; }
      if ((i >= itopk_size) && (index & index_msb_1_mask)) {
        // Remove nodes kicked out of the itopk list from the traversed hash table.
        hashmap::remove<IndexT>(
          local_traversed_hashmap_ptr, traversed_hash_bitlen, index & ~index_msb_1_mask);
        result_indices_buffer[i]   = invalid_index;
        result_distances_buffer[i] = utils::get_max_value<DistanceT>();
      } else {
        // Restore visited hashmap by putting nodes on result buffer in it.
        index &= ~index_msb_1_mask;
        hashmap::insert(local_visited_hashmap_ptr, visited_hash_bitlen, index);
      }
    }
    // Initialize buffer for graph expansion.
    if (threadIdx.x == blockDim.x - 1) { result_position[0] = result_buffer_size_32; }
    __syncthreads();

    // Compute the distances between child nodes and the query node.
    graph.expand(result_indices_buffer,
                 result_distances_buffer,
                 smem_desc,
                 local_visited_hashmap_ptr,
                 visited_hash_bitlen,
                 parent_indices_buffer,
                 result_indices_buffer,
                 1,
                 local_traversed_hashmap_ptr,
                 traversed_hash_bitlen,
                 result_position,
                 result_buffer_size_32);
    __syncthreads();

    // Check the state of result-buffer nodes not updated by graph expansion. Deactivate any node
    // that cannot be used as a parent.
    for (uint32_t i = threadIdx.x; i < static_cast<uint32_t>(result_position[0]); i += blockDim.x) {
      IndexT index = result_indices_buffer[i];
      if (index == invalid_index || index & index_msb_1_mask) { continue; }
      if (hashmap::search<IndexT, 1>(local_traversed_hashmap_ptr, traversed_hash_bitlen, index)) {
        result_indices_buffer[i]   = invalid_index;
        result_distances_buffer[i] = utils::get_max_value<DistanceT>();
      }
    }
    __syncthreads();

    // Filtering - use extern sample_filter function (linked via JIT LTO)
    if (threadIdx.x == 0) {
      constexpr unsigned p = 0;
      if (parent_indices_buffer[p] != invalid_index) {
        const auto parent_id = result_indices_buffer[parent_indices_buffer[p]] & ~index_msb_1_mask;
        if (!sample_filter<SourceIndexT>(query_id + query_id_offset,
                                         to_source_index(parent_id),
                                         filter_payload.sample_filter_data())) {
          // If the parent must not be in the resulting top-k list, remove from the parent list
          result_distances_buffer[parent_indices_buffer[p]] = utils::get_max_value<DistanceT>();
          result_indices_buffer[parent_indices_buffer[p]]   = invalid_index;
        }
      }
    }
    __syncthreads();

    iter++;
  }

  graph.finalize();

  // Filtering - use extern sample_filter function (linked via JIT LTO)
  for (uint32_t i = threadIdx.x; i < result_buffer_size_32; i += blockDim.x) {
    IndexT index = result_indices_buffer[i];
    if (index == invalid_index) { continue; }
    index &= ~index_msb_1_mask;
    if (!sample_filter<SourceIndexT>(query_id + query_id_offset,
                                     to_source_index(index),
                                     filter_payload.sample_filter_data())) {
      result_indices_buffer[i]   = invalid_index;
      result_distances_buffer[i] = utils::get_max_value<DistanceT>();
    }
  }
  __syncthreads();

  // Output search results (1st warp only).
  if (threadIdx.x < 32) {
    uint32_t offset = 0;
    for (uint32_t i = threadIdx.x; i < result_buffer_size_32; i += 32) {
      IndexT index  = result_indices_buffer[i];
      bool is_valid = false;
      if (index != invalid_index) {
        if (index & index_msb_1_mask) {
          is_valid = true;
          index &= ~index_msb_1_mask;
        } else if ((offset < itopk_size) &&
                   hashmap::insert<IndexT, 1>(
                     local_traversed_hashmap_ptr, traversed_hash_bitlen, index)) {
          // If a node that is not used as a parent can be inserted into
          // the traversed hash table, it is considered a valid result.
          is_valid = true;
        }
      }
      const auto mask = __ballot_sync(0xffffffff, is_valid);
      if (is_valid) {
        const auto j = offset + __popc(mask & ((1u << threadIdx.x) - 1));
        if (j < itopk_size) {
          uint32_t k        = j + (itopk_size * (cta_id + (num_cta_per_query * query_id)));
          result_indices[k] = index & ~index_msb_1_mask;
          if (result_distances != nullptr) {
            DistanceT dist      = result_distances_buffer[i];
            result_distances[k] = dist;
          }
        } else {
          // If it is valid and registered in the traversed hash table but is
          // not output as a result, it is removed from the hash table.
          hashmap::remove<IndexT>(local_traversed_hashmap_ptr, traversed_hash_bitlen, index);
        }
      }
      offset += __popc(mask);
    }
    // If the number of outputs is insufficient, fill in with invalid results.
    for (uint32_t i = offset + threadIdx.x; i < itopk_size; i += 32) {
      uint32_t k        = i + (itopk_size * (cta_id + (num_cta_per_query * query_id)));
      result_indices[k] = invalid_index;
      if (result_distances != nullptr) { result_distances[k] = utils::get_max_value<DistanceT>(); }
    }
  }

  if (threadIdx.x == 0 && cta_id == 0 && num_executed_iterations != nullptr) {
    num_executed_iterations[query_id] = iter + 1;
  }
}

}  // namespace cuvs::neighbors::cagra::experimental::flowann::detail
