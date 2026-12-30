/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace cuvs::neighbors::cagra::detail {

void launch_transform(const float* src,
                      float* dst,
                      int64_t n,
                      float scale,
                      bool take_sqrt,
                      const float* norms,
                      int64_t k,
                      cudaStream_t stream);

void launch_transpose(const float* src,
                      float* dst,
                      int64_t n,
                      int64_t row_stride,
                      int64_t per_partition,
                      int64_t partition_stride,
                      cudaStream_t stream);

void launch_decode(const uint32_t* intermediate,
                   const uint32_t* positions,
                   uint32_t* partitions,
                   uint32_t* neighbors,
                   int64_t n,
                   int64_t stride,
                   uint32_t per_partition,
                   int64_t topk,
                   cudaStream_t stream);

void launch_gather(uint32_t* dst,
                   const uint32_t* source,
                   const uint32_t* src,
                   size_t ld_src,
                   uint32_t rows,
                   uint32_t topk,
                   cudaStream_t stream);

void launch_decode(const uint32_t* intermediate,
                   const uint32_t* positions,
                   uint32_t* partitions,
                   int64_t* neighbors,
                   int64_t n,
                   int64_t stride,
                   uint32_t per_partition,
                   int64_t topk,
                   cudaStream_t stream);

void launch_gather(int64_t* dst,
                   const uint32_t* source,
                   const uint32_t* src,
                   size_t ld_src,
                   uint32_t rows,
                   uint32_t topk,
                   cudaStream_t stream);

}  // namespace cuvs::neighbors::cagra::detail

namespace cuvs::neighbors::cagra::detail::graph::optimization {

struct matrix {
  uint32_t* data;
  int64_t rows;
  int64_t columns;
  int64_t stride;
  __device__ static constexpr int rank() { return 2; }
  __device__ int64_t extent(int i) const { return i == 0 ? rows : columns; }
  __device__ uint32_t& operator()(int64_t row, int64_t col) const
  {
    return data[row * stride + col];
  }
};

struct vector {
  uint32_t* data;
  int64_t rows;
  __device__ static constexpr int rank() { return 1; }
  __device__ int64_t extent(int) const { return rows; }
  __device__ uint32_t* data_handle() const { return data; }
  __device__ uint32_t& operator()(int64_t row) const { return data[row]; }
};
void init_parents(vector parents, cudaStream_t stream);

void average_degree(vector degrees, double* result, cudaStream_t stream);

void components(
  dim3 grid, dim3 block, cudaStream_t stream, vector parent, vector sizes, uint32_t* stats);

void unite(
  dim3 grid, dim3 block, cudaStream_t stream, matrix batch, uint64_t offset, vector parent);

void reverse_edges(
  dim3 grid, dim3 block, cudaStream_t stream, matrix src, matrix dest, vector counts, uint64_t col);

void reverse_edges(
  dim3 grid, dim3 block, cudaStream_t stream, vector src, matrix dest, vector counts, uint64_t col);

void merge(dim3 grid,
           dim3 block,
           size_t smem,
           cudaStream_t stream,
           bool variable,
           matrix output,
           matrix rev,
           vector counts,
           matrix mst,
           matrix mst_counts,
           uint32_t batch_size,
           uint32_t batch_id,
           bool connected,
           uint32_t* check,
           vector degree);

void prune(dim3 grid,
           dim3 block,
           size_t smem,
           cudaStream_t stream,
           bool variable,
           matrix input,
           matrix output,
           uint32_t batch_size,
           uint32_t batch_id,
           uint32_t* invalid,
           uint64_t* stats,
           vector degree,
           uint32_t target);

void launch_mst_opt_update_graph(dim3 grid,
                                 dim3 block,
                                 cudaStream_t stream,
                                 uint32_t* mst_graph,
                                 const uint32_t* candidate_edges,
                                 uint32_t* outgoing_num_edges,
                                 uint32_t* incoming_num_edges,
                                 const uint32_t* outgoing_max_edges,
                                 const uint32_t* incoming_max_edges,
                                 const uint32_t* label,
                                 const uint32_t graph_size,
                                 const uint32_t graph_degree,
                                 uint64_t* stats);

void launch_mst_opt_labeling(dim3 grid,
                             dim3 block,
                             cudaStream_t stream,
                             uint32_t* label,
                             const uint32_t* mst_graph,
                             const uint32_t graph_size,
                             const uint32_t graph_degree,
                             uint64_t* stats);

void launch_mst_opt_cluster_size(dim3 grid,
                                 dim3 block,
                                 cudaStream_t stream,
                                 uint32_t* cluster_size,
                                 const uint32_t* label,
                                 const uint32_t graph_size,
                                 uint64_t* stats);

void launch_mst_opt_postprocessing(dim3 grid,
                                   dim3 block,
                                   cudaStream_t stream,
                                   uint32_t* outgoing_num_edges,
                                   uint32_t* incoming_num_edges,
                                   uint32_t* outgoing_max_edges,
                                   uint32_t* incoming_max_edges,
                                   const uint32_t* cluster_size,
                                   const uint32_t graph_size,
                                   const uint32_t graph_degree,
                                   uint64_t* stats);

}  // namespace cuvs::neighbors::cagra::detail::graph::optimization
