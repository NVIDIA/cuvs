/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * FlowANN is described in "Disentangling Graph Dependencies for Efficient
 * Billion-Scale GPU Vector Search" (OSDI 2026).
 */

#pragma once

#include "tiered_graph.cuh"

#include <neighbors/detail/cagra/jit_lto_kernels/search_single_cta_post_filter.cuh>

namespace cuvs::neighbors::cagra::experimental::flowann::detail {

template <bool TopkByBitonicSort,
          bool BitonicSortAndMergeMultiWarps,
          typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT>
__device__ void search_kernel_jit(
  uintptr_t result_indices_ptr,
  DistanceT* result_distances_ptr,
  std::uint32_t top_k,
  const DataT* queries_ptr,
  std::uint32_t query_stride,
  const std::uint8_t* inner_graph,
  std::uint32_t inner_row_length,
  std::uint32_t node_per_cacheline,
  std::uint32_t n_bits,
  const std::uint32_t* subgraph_offsets,
  const std::uint32_t* subgraph_ids,
  queue_view* queues,
  std::uint32_t num_queues,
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
  IndexT* visited_hashmap,
  std::uint32_t max_candidates,
  std::uint32_t max_itopk,
  std::uint32_t internal_topk,
  std::uint32_t search_width,
  std::uint32_t min_iterations,
  std::uint32_t max_iterations,
  std::uint32_t* num_executed_iterations,
  std::uint32_t hash_bitlen,
  std::uint32_t small_hash_bitlen,
  std::uint32_t small_hash_reset_interval,
  std::uint32_t query_id_offset,
  const cuvs::neighbors::cagra::detail::dataset_descriptor_base_t<DataT, IndexT, DistanceT>*
    dataset_desc,
  IndexT graph_size,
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
  namespace device = cagra_detail::device;
  using cagra_detail::single_cta_search::hashmap_restore;
  using cagra_detail::single_cta_search::move_invalid_to_end_of_list;
  using cagra_detail::single_cta_search::pickup_next_parents;
  using cagra_detail::single_cta_search::post_filter;
  using cagra_detail::single_cta_search::topk_by_bitonic_sort_and_merge;
  using cagra_detail::single_cta_search::topk_by_radix_sort;

  auto to_source_index = [source_indices](IndexT id) {
    return source_indices ? source_indices[id] : static_cast<SourceIndexT>(id);
  };

  extern __shared__ uint8_t smem[];

  // Explicit entry points are shared by all queries and never mixed with random nodes.
  bool const fixed_seeds           = seeds != nullptr && num_seeds != 0;
  auto const capacity              = internal_topk + graph.candidate_capacity(search_width);
  auto const result_buffer_size    = fixed_seeds ? std::max(capacity, num_seeds) : capacity;
  const auto result_buffer_size_32 = raft::round_up_safe<uint32_t>(result_buffer_size, 32);
  const auto small_hash_size       = hashmap::get_size(small_hash_bitlen);

  uint32_t smem_ws_size_in_bytes = dataset_desc->smem_ws_size_in_bytes();

  auto smem_desc = setup_workspace<DataT, IndexT, DistanceT>(
    dataset_desc,
    smem,
    query_stride == 0 ? queries_ptr
                      : queries_ptr + static_cast<std::size_t>(query_id) * query_stride,
    query_stride == 0 ? query_id : 0);

  auto* __restrict__ result_indices_buffer =
    reinterpret_cast<IndexT*>(smem + smem_ws_size_in_bytes);
  auto* __restrict__ result_distances_buffer =
    reinterpret_cast<DistanceT*>(result_indices_buffer + result_buffer_size_32);
  auto* __restrict__ visited_hash_buffer =
    reinterpret_cast<IndexT*>(result_distances_buffer + result_buffer_size_32);
  auto* __restrict__ parent_list_buffer =
    reinterpret_cast<IndexT*>(visited_hash_buffer + small_hash_size);
  auto* __restrict__ topk_ws = reinterpret_cast<std::uint32_t*>(parent_list_buffer + search_width);
  auto* terminate_flag       = reinterpret_cast<std::uint32_t*>(topk_ws + 3);
  auto* __restrict__ smem_work_ptr = reinterpret_cast<std::uint32_t*>(terminate_flag + 1);

  // A flag for filtering.
  auto filter_flag = terminate_flag;

  if (threadIdx.x == 0) {
    terminate_flag[0] = 0;
    topk_ws[0]        = ~0u;
  }

  // Init hashmap
  IndexT* local_visited_hashmap_ptr;
  if (small_hash_bitlen) {
    local_visited_hashmap_ptr = visited_hash_buffer;
  } else {
    local_visited_hashmap_ptr = visited_hashmap + (hashmap::get_size(hash_bitlen) * blockIdx.y);
  }
  hashmap::init(local_visited_hashmap_ptr, hash_bitlen, 0);
  graph.initialize();
  __syncthreads();

  auto const initial_candidate_count = fixed_seeds ? num_seeds : result_buffer_size;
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
    hash_bitlen,
    (IndexT*)nullptr,
    0,
    0,
    1,
    graph_size);
  // Bitonic sorting may store the last candidate in warp-rounded padding.
  // Initialize the complete allocation, including slots outside the logical count.
  for (std::uint32_t i = initial_candidate_count + threadIdx.x; i < result_buffer_size_32;
       i += blockDim.x) {
    result_indices_buffer[i]   = raft::upper_bound<IndexT>();
    result_distances_buffer[i] = raft::upper_bound<DistanceT>();
  }
  __syncthreads();

  std::uint32_t iter                             = 0;
  std::uint32_t computed_children_this_iteration = result_buffer_size - internal_topk;
  while (1) {
    // sort
    if constexpr (TopkByBitonicSort) {
      assert(blockDim.x >= 64);
      // Let idle warps clear the small table while the sorting warps work.
      if ((iter + 1) % small_hash_reset_interval == 0) {
        auto const reserved = BitonicSortAndMergeMultiWarps || max_candidates > 128 ? 64u : 32u;
        hashmap::init(
          local_visited_hashmap_ptr, hash_bitlen, blockDim.x > reserved ? reserved : 0u);
      }

      // For JIT version, we always check filter_flag at runtime since sample_filter is extern
      if (*filter_flag != 0) {
        // Move the filtered out index to the end of the itopk list
        for (unsigned i = 0; i < search_width; i++) {
          move_invalid_to_end_of_list(
            result_indices_buffer, result_distances_buffer, internal_topk);
        }
        if (threadIdx.x == 0) { *terminate_flag = 0; }
      }
      topk_by_bitonic_sort_and_merge<BitonicSortAndMergeMultiWarps>(
        result_distances_buffer,
        result_indices_buffer,
        max_itopk,
        internal_topk,
        result_distances_buffer + internal_topk,
        result_indices_buffer + internal_topk,
        max_candidates,
        computed_children_this_iteration,
        topk_ws,
        (iter == 0));
      __syncthreads();

    } else {
      // topk with radix block sort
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

      // reset small-hash table
      if ((iter + 1) % small_hash_reset_interval == 0) {
        hashmap::init(local_visited_hashmap_ptr, hash_bitlen);
      }
    }
    __syncthreads();

    if (iter + 1 == max_iterations) { break; }

    // pick up next parents
    if (threadIdx.x < 32) {
      pickup_next_parents<TopkByBitonicSort, IndexT>(
        terminate_flag, parent_list_buffer, result_indices_buffer, internal_topk, search_width);
    }

    // restore small-hash table by putting internal-topk indices in it
    if ((iter + 1) % small_hash_reset_interval == 0) {
      const unsigned first_tid = ((blockDim.x <= 32) ? 0 : 32);

      hashmap_restore(
        local_visited_hashmap_ptr, hash_bitlen, result_indices_buffer, internal_topk, first_tid);
    }
    __syncthreads();

    if (*terminate_flag && iter >= min_iterations) { break; }

    __syncthreads();
    // compute the norms between child nodes and query node using JIT version

    computed_children_this_iteration = graph.expand(result_indices_buffer + internal_topk,
                                                    result_distances_buffer + internal_topk,
                                                    smem_desc,
                                                    local_visited_hashmap_ptr,
                                                    hash_bitlen,
                                                    parent_list_buffer,
                                                    result_indices_buffer,
                                                    search_width);
    __syncthreads();

    // Tiered expansion may produce fewer children than its capacity. Clear both the
    // unused tail read by radix selection and the padding used by bitonic sorting.
    for (std::uint32_t i = internal_topk + computed_children_this_iteration + threadIdx.x;
         i < result_buffer_size_32;
         i += blockDim.x) {
      result_indices_buffer[i]   = raft::upper_bound<IndexT>();
      result_distances_buffer[i] = raft::upper_bound<DistanceT>();
    }

    // The filter-flag barrier below also orders these tail writes.
    // Filtering - use extern sample_filter function
    if (threadIdx.x == 0) { *filter_flag = 0; }
    __syncthreads();

    constexpr IndexT index_msb_1_mask = utils::gen_index_msb_1_mask<IndexT>::value;
    const IndexT invalid_index        = utils::get_max_value<IndexT>();

    for (unsigned p = threadIdx.x; p < search_width; p += blockDim.x) {
      if (parent_list_buffer[p] != invalid_index) {
        const auto parent_id = result_indices_buffer[parent_list_buffer[p]] & ~index_msb_1_mask;
        if (!sample_filter<SourceIndexT>(query_id + query_id_offset,
                                         to_source_index(parent_id),
                                         filter_payload.sample_filter_data())) {
          result_distances_buffer[parent_list_buffer[p]] = utils::get_max_value<DistanceT>();
          result_indices_buffer[parent_list_buffer[p]]   = invalid_index;
          *filter_flag                                   = 1;
        }
      }
    }
    __syncthreads();

    iter++;
  }

  graph.finalize();

  post_filter<TopkByBitonicSort, BitonicSortAndMergeMultiWarps>(
    result_indices_buffer,
    result_distances_buffer,
    top_k,
    internal_topk,
    max_itopk,
    computed_children_this_iteration,
    max_candidates,
    result_buffer_size,
    local_visited_hashmap_ptr,
    hash_bitlen,
    topk_ws,
    smem_work_ptr,
    [&](IndexT node_id) {
      return sample_filter<SourceIndexT>(
        query_id + query_id_offset, to_source_index(node_id), filter_payload.sample_filter_data());
    });

  constexpr IndexT index_msb_1_mask = utils::gen_index_msb_1_mask<IndexT>::value;
  // NB: The indices pointer is tagged with its element size.
  const uint32_t index_element_tag = result_indices_ptr & 0x3;
  result_indices_ptr ^= index_element_tag;
  auto write_indices =
    index_element_tag == 3
      ? [](uintptr_t ptr,
           uint32_t i,
           SourceIndexT x) { reinterpret_cast<uint64_t*>(ptr)[i] = static_cast<uint64_t>(x); }
    : index_element_tag == 2
      ? [](uintptr_t ptr,
           uint32_t i,
           SourceIndexT x) { reinterpret_cast<uint32_t*>(ptr)[i] = static_cast<uint32_t>(x); }
    : index_element_tag == 1
      ? [](uintptr_t ptr,
           uint32_t i,
           SourceIndexT x) { reinterpret_cast<uint16_t*>(ptr)[i] = static_cast<uint16_t>(x); }
      : [](uintptr_t ptr, uint32_t i, SourceIndexT x) {
          reinterpret_cast<uint8_t*>(ptr)[i] = static_cast<uint8_t>(x);
        };
  for (std::uint32_t i = threadIdx.x; i < top_k; i += blockDim.x) {
    unsigned j  = i + (top_k * query_id);
    unsigned ii = i;
    if constexpr (TopkByBitonicSort) { ii = device::swizzling(i); }
    if (result_distances_ptr != nullptr) { result_distances_ptr[j] = result_distances_buffer[ii]; }

    // FlowANN always writes a full-width sentinel. A 32-bit SourceIndexT
    // cannot represent the all-ones sentinel of a 64-bit output.
    if (result_indices_buffer[ii] == ~IndexT{0}) {
      if (index_element_tag == 3) {
        reinterpret_cast<uint64_t*>(result_indices_ptr)[j] = ~uint64_t{0};
      } else {
        write_indices(result_indices_ptr, j, ~SourceIndexT{0});
      }
      continue;
    }
    auto internal_index =
      result_indices_buffer[ii] & ~index_msb_1_mask;  // clear most significant bit
    auto source_index = to_source_index(internal_index);
    write_indices(result_indices_ptr, j, source_index);
  }
  if (threadIdx.x == 0 && num_executed_iterations != nullptr) {
    num_executed_iterations[query_id] = iter + 1;
  }
}

}  // namespace cuvs::neighbors::cagra::experimental::flowann::detail
