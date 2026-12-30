/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../core/detail/shared_thrust_ops.hpp"

#include <cuvs/core/export.hpp>

#ifndef __CUDA_ARCH__
#include <raft/util/cuda_rt_essentials.hpp>
#endif

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::neighbors::detail {
namespace {

__global__ void csr_row_slice_indptr_shift_kernel(
  const int* indptr, int* indptr_out, int start_row, int n_elems, int start_offset)
{
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n_elems) { indptr_out[i] = indptr[start_row + i] - start_offset; }
}

}  // namespace

cudaError_t launch_csr_row_slice_indptr_shift(const int* indptr,
                                              int* indptr_out,
                                              int start_row,
                                              int n_elems,
                                              int start_offset,
                                              cudaStream_t stream)
{
  if (n_elems <= 0) { return cudaSuccess; }
  constexpr int kBlock = 256;
  const int grid       = (n_elems + kBlock - 1) / kBlock;
  csr_row_slice_indptr_shift_kernel<<<grid, kBlock, 0, stream>>>(
    indptr, indptr_out, start_row, n_elems, start_offset);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::detail

namespace cuvs::neighbors::cagra::detail {

namespace {

template <typename IdxT>
inline constexpr IdxT kInvalidNeighborSentinel = IdxT(-1);

template <typename T, typename MathT>
__global__ void kern_reconstruct_vpq_queries(const uint8_t* encoded_data,
                                             uint32_t encoded_row_len,
                                             const MathT* vq_codebook,
                                             const MathT* pq_codebook,
                                             uint32_t dim,
                                             uint32_t pq_len,
                                             uint64_t offset,
                                             uint32_t batch_size,
                                             uint32_t output_ld,
                                             T* output)
{
  const uint64_t batch_idx = blockIdx.x;
  if (batch_idx >= batch_size) return;
  const uint64_t vec_idx       = offset + batch_idx;
  const uint8_t* vec_data      = encoded_data + vec_idx * encoded_row_len;
  const uint32_t vq_code       = *reinterpret_cast<const uint32_t*>(vec_data);
  const uint8_t* pq_codes      = vec_data + sizeof(uint32_t);
  const MathT* vq_centroid_ptr = vq_codebook + static_cast<uint64_t>(vq_code) * dim;

  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    uint32_t j = d / pq_len;
    uint32_t k = d % pq_len;
    float val  = static_cast<float>(vq_centroid_ptr[d]) +
                static_cast<float>(pq_codebook[static_cast<uint32_t>(pq_codes[j]) * pq_len + k]);
    output[batch_idx * output_ld + d] = static_cast<T>(val);
  }
}

template <typename GraphIdxT, typename IdxT>
__global__ void ace_adjust_sub_graph_ids_disk_kernel(const GraphIdxT* sub_search_graph,
                                                     IdxT* adjusted_search_graph,
                                                     size_t graph_edges,
                                                     size_t core_sub_dataset_size,
                                                     IdxT core_partition_offset,
                                                     const IdxT* augmented_reordered_ids)
{
  const size_t edge_id = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (edge_id >= graph_edges) { return; }

  const GraphIdxT neighbor = sub_search_graph[edge_id];
  if (neighbor == kInvalidNeighborSentinel<GraphIdxT>) {
    adjusted_search_graph[edge_id] = kInvalidNeighborSentinel<IdxT>;
  } else if (static_cast<size_t>(neighbor) < core_sub_dataset_size) {
    adjusted_search_graph[edge_id] = static_cast<IdxT>(neighbor) + core_partition_offset;
  } else {
    adjusted_search_graph[edge_id] =
      augmented_reordered_ids[static_cast<size_t>(neighbor) - core_sub_dataset_size];
  }
}

template <typename ValueT>
__device__ void write_unaligned_value(uint8_t* output, ValueT value)
{
  auto const* bytes = reinterpret_cast<uint8_t const*>(&value);
#pragma unroll
  for (size_t i = 0; i < sizeof(ValueT); ++i) {
    output[i] = bytes[i];
  }
}

template <typename T, typename IdxT, typename GraphT>
__global__ void pack_hnswlib_rows(uint8_t* output,
                                  size_t row_size,
                                  GraphT const* graph,
                                  T const* dataset,
                                  size_t first_row,
                                  size_t rows,
                                  uint32_t graph_degree,
                                  uint32_t dim,
                                  int64_t dataset_stride)
{
  auto const warps_per_block = blockDim.x / warpSize;
  auto const warp            = threadIdx.x / warpSize;
  auto const lane            = threadIdx.x % warpSize;
  auto const batch_row       = blockIdx.x * warps_per_block + warp;
  if (batch_row >= rows) { return; }

  auto const row   = first_row + batch_row;
  auto* row_output = output + batch_row * row_size;

  auto const graph_offset = sizeof(int);
  uint32_t first_invalid  = graph_degree;
  for (size_t col = lane; col < graph_degree; col += warpSize) {
    auto const neighbor = graph[row * static_cast<size_t>(graph_degree) + col];
    if (neighbor == kInvalidNeighborSentinel<GraphT>) {
      first_invalid = min(first_invalid, static_cast<uint32_t>(col));
    }
    write_unaligned_value(row_output + graph_offset + col * sizeof(IdxT),
                          static_cast<IdxT>(neighbor));
  }
  auto warp_tile = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
  first_invalid =
    cooperative_groups::reduce(warp_tile, first_invalid, cooperative_groups::less<uint32_t>());

  if (lane == 0) {
    write_unaligned_value(row_output, static_cast<int>(first_invalid));
    auto const label_offset = sizeof(int) + graph_degree * sizeof(IdxT) + dim * sizeof(T);
    write_unaligned_value(row_output + label_offset, row);
  }

  auto const dataset_offset = graph_offset + graph_degree * sizeof(IdxT);
  for (size_t col = lane; col < dim; col += warpSize) {
    write_unaligned_value(row_output + dataset_offset + col * sizeof(T),
                          dataset[row * static_cast<size_t>(dataset_stride) + col]);
  }
}

}  // namespace

template <typename T, typename MathT>
CUVS_EXPORT cudaError_t launch_reconstruct_vpq_queries_kernel(cudaStream_t stream,
                                                              const uint8_t* encoded_data,
                                                              uint32_t encoded_row_len,
                                                              const MathT* vq_codebook,
                                                              const MathT* pq_codebook,
                                                              uint32_t dim,
                                                              uint32_t pq_len,
                                                              uint64_t offset,
                                                              uint32_t batch_size,
                                                              uint32_t output_ld,
                                                              T* output)
{
  if (batch_size == 0 || dim == 0) { return cudaSuccess; }
  const uint32_t threads = std::min(dim, 256u);
  kern_reconstruct_vpq_queries<T, MathT><<<batch_size, threads, 0, stream>>>(encoded_data,
                                                                             encoded_row_len,
                                                                             vq_codebook,
                                                                             pq_codebook,
                                                                             dim,
                                                                             pq_len,
                                                                             offset,
                                                                             batch_size,
                                                                             output_ld,
                                                                             output);
  return cudaPeekAtLastError();
}

#define CUVS_INST_RECONSTRUCT_VPQ(T)                                                              \
  template CUVS_EXPORT cudaError_t launch_reconstruct_vpq_queries_kernel<T, half>(cudaStream_t,   \
                                                                                  const uint8_t*, \
                                                                                  uint32_t,       \
                                                                                  const half*,    \
                                                                                  const half*,    \
                                                                                  uint32_t,       \
                                                                                  uint32_t,       \
                                                                                  uint64_t,       \
                                                                                  uint32_t,       \
                                                                                  uint32_t,       \
                                                                                  T*);

CUVS_INST_RECONSTRUCT_VPQ(float);
CUVS_INST_RECONSTRUCT_VPQ(half);
CUVS_INST_RECONSTRUCT_VPQ(int8_t);
CUVS_INST_RECONSTRUCT_VPQ(uint8_t);

#undef CUVS_INST_RECONSTRUCT_VPQ

CUVS_EXPORT cudaError_t
launch_ace_adjust_sub_graph_ids_disk(cudaStream_t stream,
                                     const uint32_t* sub_search_graph,
                                     uint32_t* adjusted_search_graph,
                                     size_t graph_edges,
                                     size_t core_sub_dataset_size,
                                     uint32_t core_partition_offset,
                                     const uint32_t* augmented_reordered_ids)
{
  if (graph_edges == 0) { return cudaSuccess; }
  constexpr uint32_t block_size = 256;
  const uint32_t grid_size = static_cast<uint32_t>((graph_edges + block_size - 1) / block_size);
  ace_adjust_sub_graph_ids_disk_kernel<uint32_t, uint32_t>
    <<<grid_size, block_size, 0, stream>>>(sub_search_graph,
                                           adjusted_search_graph,
                                           graph_edges,
                                           core_sub_dataset_size,
                                           core_partition_offset,
                                           augmented_reordered_ids);
  return cudaPeekAtLastError();
}

template <typename T, typename IdxT, typename GraphT>
CUVS_EXPORT cudaError_t launch_pack_hnswlib_rows(cudaStream_t stream,
                                                 uint8_t* output,
                                                 size_t row_size,
                                                 GraphT const* graph,
                                                 T const* dataset,
                                                 size_t first_row,
                                                 size_t rows,
                                                 uint32_t graph_degree,
                                                 uint32_t dim,
                                                 int64_t dataset_stride)
{
  if (rows == 0) { return cudaSuccess; }
  constexpr int block_size      = 256;
  constexpr int warps_per_block = block_size / 32;
  const size_t blocks           = (rows + warps_per_block - 1) / warps_per_block;
  pack_hnswlib_rows<T, IdxT, GraphT><<<static_cast<unsigned int>(blocks), block_size, 0, stream>>>(
    output, row_size, graph, dataset, first_row, rows, graph_degree, dim, dataset_stride);
  return cudaPeekAtLastError();
}

#define CUVS_INST_PACK_HNSWLIB_ROWS(T)                                              \
  template CUVS_EXPORT cudaError_t launch_pack_hnswlib_rows<T, uint32_t, uint32_t>( \
    cudaStream_t,                                                                   \
    uint8_t*,                                                                       \
    size_t,                                                                         \
    uint32_t const*,                                                                \
    T const*,                                                                       \
    size_t,                                                                         \
    size_t,                                                                         \
    uint32_t,                                                                       \
    uint32_t,                                                                       \
    int64_t);

CUVS_INST_PACK_HNSWLIB_ROWS(float);
CUVS_INST_PACK_HNSWLIB_ROWS(half);
CUVS_INST_PACK_HNSWLIB_ROWS(int8_t);
CUVS_INST_PACK_HNSWLIB_ROWS(uint8_t);

#undef CUVS_INST_PACK_HNSWLIB_ROWS

}  // namespace cuvs::neighbors::cagra::detail
