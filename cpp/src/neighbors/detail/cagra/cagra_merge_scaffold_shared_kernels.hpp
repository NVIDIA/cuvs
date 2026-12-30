/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace cuvs::neighbors::cagra::detail::merge_scaffold {

struct partition_membership;
struct assignment_tile;
struct carry_span;

void launch_initialize_root_memberships(cudaStream_t stream,
                                        partition_membership* memberships,
                                        int64_t rows);

void launch_carry_completed_parents(cudaStream_t stream,
                                    partition_membership const* input,
                                    carry_span const* spans,
                                    int span_count,
                                    partition_membership* output,
                                    uint32_t* output_keys);

void launch_materialize_tile_distances(cudaStream_t stream,
                                       float* dots,
                                       int batch_size,
                                       int tile_rows,
                                       int padded_leaders,
                                       float const* norms,
                                       uint32_t const* leader_ids,
                                       partition_membership const* input_memberships,
                                       assignment_tile const* tiles);

void launch_emit_tile_assignments(cudaStream_t stream,
                                  int const* selected_leaders,
                                  int batch_size,
                                  int tile_rows,
                                  int fanout,
                                  int occurrence_stride,
                                  partition_membership const* input_memberships,
                                  assignment_tile const* tiles,
                                  uint32_t* output_keys,
                                  partition_membership* output_memberships);

void launch_initialize_self_scaffold(cudaStream_t stream,
                                     uint32_t* graph,
                                     int64_t rows,
                                     int64_t graph_degree,
                                     int64_t scaffold_offset,
                                     int64_t scaffold_degree);

void launch_leaf_gram_knn(cudaStream_t stream,
                          float const* gram,
                          partition_membership const* memberships,
                          uint32_t const* origins,
                          uint32_t const* leaf_starts,
                          uint32_t const* leaf_counts,
                          uint32_t const* leaf_strides,
                          int64_t leaf_offset,
                          int64_t leaf_count,
                          int leaf_size,
                          int leaf_degree,
                          int64_t graph_degree,
                          int64_t scaffold_offset,
                          uint32_t* graph);

void launch_initialize_origins(
  cudaStream_t stream, uint32_t* origins, int64_t start, int64_t rows, uint32_t origin);

void launch_copy_partition_graph(cudaStream_t stream,
                                 uint32_t const* source,
                                 int64_t source_rows,
                                 int64_t source_degree,
                                 uint32_t* destination,
                                 int64_t destination_degree,
                                 int64_t base_degree,
                                 uint32_t offset);

void launch_deduplicate_graph_prefix(cudaStream_t stream,
                                     uint32_t const* input,
                                     int64_t rows,
                                     int64_t input_degree,
                                     uint32_t* output,
                                     int64_t output_degree);

template <typename T>
void launch_manyway_gather_tile_points(cudaStream_t stream,
                                       T const* dataset,
                                       int64_t dim,
                                       int64_t row_stride,
                                       partition_membership const* memberships,
                                       assignment_tile const* tiles,
                                       int batch_size,
                                       int tile_rows,
                                       float* output);

template <typename T>
void launch_manyway_gather_tile_leaders(cudaStream_t stream,
                                        T const* dataset,
                                        int64_t dim,
                                        int64_t row_stride,
                                        partition_membership const* memberships,
                                        assignment_tile const* tiles,
                                        int batch_size,
                                        int padded_leaders,
                                        float* output,
                                        uint32_t* leader_ids);

template <typename T>
void launch_manyway_gather_leaf_vectors(cudaStream_t stream,
                                        T const* dataset,
                                        int64_t input_dim,
                                        int64_t row_stride,
                                        int64_t output_dim,
                                        int leaf_size,
                                        partition_membership const* memberships,
                                        uint32_t const* leaf_starts,
                                        uint32_t const* leaf_counts,
                                        uint32_t const* leaf_strides,
                                        int64_t leaf_offset,
                                        int64_t leaf_count,
                                        float* leaf_vectors);

template <typename T>
void launch_manyway_l2_norms(cudaStream_t stream,
                             T const* dataset,
                             int64_t rows,
                             int64_t dim,
                             int64_t row_stride,
                             float* norms);

cudaError_t sort_memberships(void* workspace,
                             size_t& bytes,
                             uint32_t* keys,
                             uint32_t* keys_tmp,
                             partition_membership* memberships,
                             partition_membership* memberships_tmp,
                             int64_t count,
                             cudaStream_t stream);

cudaError_t count_memberships(void* workspace,
                              size_t& bytes,
                              const uint32_t* keys,
                              int64_t count,
                              uint32_t* unique_keys,
                              uint32_t* counts,
                              int64_t* groups,
                              cudaStream_t stream);

}  // namespace cuvs::neighbors::cagra::detail::merge_scaffold
