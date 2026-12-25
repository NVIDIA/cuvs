/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#ifdef __CUDACC__
#include "../../sample_filter.cuh"
#endif
#include "sample_filter_utils.cuh"
#include "search_multi_cta_kernel.cuh"
#include "search_multi_cta_kernel_launcher_jit.cuh"
#include <cuvs/neighbors/common.hpp>

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

#define instantiate_kernel_selection(DataT, IndexT, DistanceT, SampleFilterT)    \
  template void select_and_run<DataT, IndexT, DistanceT, IndexT, SampleFilterT>( \
    const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,       \
    raft::device_matrix_view<const IndexT, int64_t, raft::row_major> graph,      \
    const IndexT* source_indices_ptr,                                            \
    IndexT* topk_indices_ptr,                                                    \
    DistanceT* topk_distances_ptr,                                               \
    const DataT* queries_ptr,                                                    \
    uint32_t num_queries,                                                        \
    const IndexT* dev_seed_ptr,                                                  \
    uint32_t* num_executed_iterations,                                           \
    const search_params& ps,                                                     \
    uint32_t topk,                                                               \
    uint32_t block_size,                                                         \
    uint32_t result_buffer_size,                                                 \
    uint32_t smem_size,                                                          \
    uint32_t small_hash_bitlen,                                                  \
    int64_t hash_bitlen,                                                         \
    IndexT* hashmap_ptr,                                                         \
    uint32_t num_cta_per_query,                                                  \
    uint32_t num_seeds,                                                          \
    SampleFilterT sample_filter,                                                 \
    cudaStream_t stream);

#define instantiate_kernel_selection_mp(DataT, IndexT, DistanceT, SampleFilterT)    \
  template void select_and_run_mp<DataT, IndexT, DistanceT, IndexT, SampleFilterT>( \
    const dataset_descriptor_host<DataT, IndexT, DistanceT>& ref_dataset_desc,      \
    const multi_partition_desc_t<DataT, IndexT, DistanceT>* partition_descs,        \
    uint32_t num_partitions,                                                        \
    uint32_t max_graph_degree,                                                      \
    IndexT* intermediate_indices_ptr,                                               \
    DistanceT* intermediate_distances_ptr,                                          \
    const DataT* queries_ptr,                                                       \
    uint32_t num_queries,                                                           \
    const search_params& ps,                                                        \
    uint32_t block_size,                                                            \
    uint32_t result_buffer_size,                                                    \
    uint32_t smem_size,                                                             \
    uint32_t visited_hash_bitlen,                                                   \
    int64_t traversed_hash_bitlen,                                                  \
    IndexT* traversed_hashmap_ptr,                                                  \
    uint32_t num_cta_per_query,                                                     \
    SampleFilterT sample_filter,                                                    \
    cudaStream_t stream);

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search
