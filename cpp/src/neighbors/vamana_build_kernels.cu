/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/vamana/greedy_search.cuh"
#include "detail/vamana/macros.cuh"
#include "detail/vamana/priority_queue.cuh"
#include "detail/vamana/robust_prune.cuh"
#include "detail/vamana/vamana_structs.cuh"

#include <cuda/stream>
#include <rmm/exec_policy.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <thrust/fill.h>
#include <thrust/transform.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuvs::neighbors::vamana::detail {

namespace {

constexpr int blockD = 32;

template <typename T>
struct vamana_cast_to_float_op {
  __device__ __forceinline__ float operator()(T x) const
  {
    if constexpr (std::is_same_v<T, __half>) {
      return __half2float(x);
    } else {
      return static_cast<float>(x);
    }
  }
};

template <typename IdxT, typename accT>
__global__ void init_query_candidate_list_kernel(QueryCandidates<IdxT, accT>* query_list,
                                                 IdxT* visited_id_ptr,
                                                 accT* visited_dist_ptr,
                                                 int num_queries,
                                                 int maxSize,
                                                 int extra_queries_in_list)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_queries * maxSize;
       i += blockDim.x * gridDim.x) {
    visited_id_ptr[i]   = cuvs::neighbors::detail::jit_device::upper_bound<IdxT>();
    visited_dist_ptr[i] = cuvs::neighbors::detail::jit_device::upper_bound<accT>();
  }

  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x;
       i < static_cast<size_t>(num_queries + extra_queries_in_list);
       i += blockDim.x * gridDim.x) {
    query_list[i].maxSize = maxSize;
    query_list[i].size    = 0;
    query_list[i].ids     = &visited_id_ptr[i * static_cast<size_t>(maxSize)];
    query_list[i].dists   = &visited_dist_ptr[i * static_cast<size_t>(maxSize)];
  }
}

template <typename IdxT, typename accT>
__global__ void set_query_ids_kernel(void* query_list_ptr, const IdxT* d_query_ids, int step_size)
{
  auto* query_list = static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < step_size; i += blockDim.x * gridDim.x) {
    query_list[i].queryId = d_query_ids[i];
    query_list[i].size    = 0;
  }
}

template <typename accT, typename IdxT>
__global__ void write_graph_edges_raw_kernel(IdxT* graph_ptr,
                                             int64_t degree,
                                             void* query_list_ptr,
                                             int num_queries)
{
  auto* query_list = static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);
  for (int i = blockIdx.x; i < num_queries; i += gridDim.x) {
    IdxT* row = graph_ptr + static_cast<size_t>(query_list[i].queryId) * degree;
    for (int j = threadIdx.x; j < query_list[i].size; j += blockDim.x) {
      row[j] = query_list[i].ids[j];
    }
  }
}

template <typename accT, typename IdxT>
__global__ void extract_edge_counts_kernel(const QueryCandidates<IdxT, accT>* query_list,
                                           int* edge_counts,
                                           int count)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < count) { edge_counts[idx] = query_list[idx].size; }
}

template <typename accT, typename IdxT>
__global__ void scatter_prefix_offsets_kernel(QueryCandidates<IdxT, accT>* query_list,
                                              const int* edge_offsets,
                                              int count)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
    query_list[i].size = edge_offsets[i];
  }
}

template <typename accT, typename IdxT>
__global__ void create_reverse_edge_list_kernel(void* query_list_ptr,
                                                int num_queries,
                                                IdxT* edge_src,
                                                DistPair<IdxT, accT>* edge_dest)
{
  auto* query_list = static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);
  for (int i = blockIdx.x; i < num_queries; i += gridDim.x) {
    const int base       = query_list[i].size;
    const int cand_count = query_list[i + 1].size - base;
    const IdxT qid       = static_cast<IdxT>(query_list[i].queryId);
    const IdxT* ids      = query_list[i].ids;
    const accT* dists    = query_list[i].dists;

    for (int j = threadIdx.x; j < cand_count; j += blockDim.x) {
      edge_src[base + j]       = qid;
      edge_dest[base + j].idx  = ids[j];
      edge_dest[base + j].dist = dists[j];
    }
  }
}

template <typename accT, typename IdxT>
__global__ void extract_edge_dests_kernel(const DistPair<IdxT, accT>* edge_dist_pair,
                                          IdxT* edge_dest,
                                          int total_edges)
{
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < total_edges) { edge_dest[idx] = edge_dist_pair[idx].idx; }
}

template <typename accT, typename IdxT>
__global__ void populate_reverse_list_struct_kernel(QueryCandidates<IdxT, accT>* reverse_list,
                                                    const IdxT* edge_src,
                                                    const IdxT* edge_dest,
                                                    const int* unique_indices,
                                                    int unique_dests,
                                                    int total_edges,
                                                    int rev_start,
                                                    int reverse_batch)
{
  for (int i = blockIdx.x; i < reverse_batch; i += gridDim.x) {
    const int start_idx = unique_indices[i + rev_start];
    const int end_idx =
      (rev_start + i == unique_dests - 1) ? total_edges : unique_indices[i + rev_start + 1];
    const int max_sz = reverse_list[i].maxSize;
    const int sz     = min(end_idx - start_idx, max_sz);
    if (threadIdx.x == 0) {
      reverse_list[i].queryId = static_cast<int>(edge_dest[start_idx]);
      reverse_list[i].size    = sz;
    }

    IdxT* out_ids   = reverse_list[i].ids;
    accT* out_dists = reverse_list[i].dists;
    for (int j = threadIdx.x; j < max_sz; j += blockDim.x) {
      if (j < sz) {
        out_ids[j] = edge_src[start_idx + j];
      } else {
        out_ids[j]   = cuvs::neighbors::detail::jit_device::upper_bound<IdxT>();
        out_dists[j] = cuvs::neighbors::detail::jit_device::upper_bound<accT>();
      }
    }
  }
}

__global__ void transpose_pq_encoding_table_kernel(
  const float* in, float* out, int pq_dim, int pq_codebook_size, int dim_per_subspace, size_t total)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) {
    const int row_idx        = static_cast<int>(i / dim_per_subspace);
    const int subspace_id    = row_idx / pq_codebook_size;
    const int codebook_id    = row_idx % pq_codebook_size;
    const int id_in_subspace = static_cast<int>(i % dim_per_subspace);
    out[i]                   = in[static_cast<size_t>(codebook_id) * pq_dim * dim_per_subspace +
                static_cast<size_t>(subspace_id) * dim_per_subspace + id_in_subspace];
  }
}

}  // namespace

template <typename T, typename accT, typename IdxT>
cudaError_t launch_greedy_search_raw(int grid_dim,
                                     int block_dim,
                                     size_t smem_bytes,
                                     IdxT* graph_ptr,
                                     int degree,
                                     const T* dataset_ptr,
                                     int dim,
                                     void* query_list_ptr,
                                     int num_queries,
                                     int medoid_id,
                                     int topk,
                                     bool is_l2_sqrt,
                                     int max_queue_size,
                                     Node<accT>* topk_pq_mem,
                                     cudaStream_t stream)
{
  if (smem_bytes > 48000) {
    cudaError_t err = cudaFuncSetAttribute(
      GreedySearchKernel<T, accT, IdxT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    if (err != cudaSuccess) { return err; }
  }
  GreedySearchKernel<T, accT, IdxT><<<grid_dim, block_dim, smem_bytes, stream>>>(graph_ptr,
                                                                                 degree,
                                                                                 dataset_ptr,
                                                                                 dim,
                                                                                 query_list_ptr,
                                                                                 num_queries,
                                                                                 medoid_id,
                                                                                 topk,
                                                                                 is_l2_sqrt,
                                                                                 max_queue_size,
                                                                                 topk_pq_mem);
  return cudaPeekAtLastError();
}

template <typename T, typename accT, typename IdxT>
cudaError_t launch_greedy_search_block_raw(int grid_dim,
                                           int block_dim,
                                           size_t smem_bytes,
                                           IdxT* graph_ptr,
                                           int degree,
                                           const T* dataset_ptr,
                                           int n_rows,
                                           int dim,
                                           void* query_list_ptr,
                                           int num_queries,
                                           int medoid_id,
                                           int topk,
                                           bool is_l2_sqrt,
                                           int max_queue_size,
                                           Node<accT>* topk_pq_mem,
                                           cudaStream_t stream)
{
  if (smem_bytes > 48000) {
    cudaError_t err = cudaFuncSetAttribute(GreedySearchBlockKernel<T, accT, IdxT>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           smem_bytes);
    if (err != cudaSuccess) { return err; }
  }
  GreedySearchBlockKernel<T, accT, IdxT>
    <<<grid_dim, block_dim, smem_bytes, stream>>>(graph_ptr,
                                                  degree,
                                                  dataset_ptr,
                                                  n_rows,
                                                  dim,
                                                  query_list_ptr,
                                                  num_queries,
                                                  medoid_id,
                                                  topk,
                                                  is_l2_sqrt,
                                                  max_queue_size,
                                                  topk_pq_mem);
  return cudaPeekAtLastError();
}

template <typename T, typename accT, typename IdxT>
cudaError_t launch_robust_prune_raw(int grid_dim,
                                    int block_dim,
                                    size_t smem_bytes,
                                    IdxT* graph_ptr,
                                    int degree,
                                    const T* dataset_ptr,
                                    int n,
                                    int dim,
                                    void* query_list_ptr,
                                    int num_queries,
                                    int visited_size,
                                    bool is_l2_sqrt,
                                    float alpha,
                                    typename greedy_search_query_coord<T>::type* s_coords_mem,
                                    cudaStream_t stream)
{
  if (smem_bytes > 48000) {
    cudaError_t err = cudaFuncSetAttribute(
      RobustPruneKernel<T, accT, IdxT>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
    if (err != cudaSuccess) { return err; }
  }
  RobustPruneKernel<T, accT, IdxT><<<grid_dim, block_dim, smem_bytes, stream>>>(graph_ptr,
                                                                                degree,
                                                                                dataset_ptr,
                                                                                n,
                                                                                dim,
                                                                                query_list_ptr,
                                                                                num_queries,
                                                                                visited_size,
                                                                                is_l2_sqrt,
                                                                                alpha,
                                                                                s_coords_mem);
  return cudaPeekAtLastError();
}

template <typename T, typename accT, typename IdxT>
cudaError_t launch_recompute_reverse_dists_raw(int grid_dim,
                                               int block_dim,
                                               QueryCandidates<IdxT, accT>* reverse_list,
                                               const T* dataset_ptr,
                                               int dim,
                                               int unique_dests,
                                               bool is_l2_sqrt,
                                               cudaStream_t stream)
{
  recompute_reverse_dists<T, accT, IdxT>
    <<<grid_dim, block_dim, 0, stream>>>(reverse_list, dataset_ptr, dim, unique_dests, is_l2_sqrt);
  return cudaPeekAtLastError();
}

template <typename T>
cudaError_t launch_cast_to_float_raw(const T* in, float* out, size_t n, cudaStream_t stream)
{
  if (n == 0) { return cudaSuccess; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    in,
                    in + n,
                    out,
                    vamana_cast_to_float_op<T>{});
  return cudaPeekAtLastError();
}

cudaError_t launch_fill_upper_bound_u32_raw(uint32_t* ptr, size_t n, cudaStream_t stream)
{
  if (n == 0) { return cudaSuccess; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                 ptr,
                 n,
                 cuvs::neighbors::detail::jit_device::upper_bound<uint32_t>());
  return cudaPeekAtLastError();
}

cudaError_t launch_init_query_candidate_list_raw(QueryCandidates<uint32_t, float>* query_list,
                                                 uint32_t* visited_ids,
                                                 float* visited_dists,
                                                 int num_queries,
                                                 int max_size,
                                                 int extra_queries_in_list,
                                                 cudaStream_t stream)
{
  init_query_candidate_list_kernel<uint32_t, float><<<256, blockD, 0, stream>>>(
    query_list, visited_ids, visited_dists, num_queries, max_size, extra_queries_in_list);
  return cudaPeekAtLastError();
}

cudaError_t launch_set_query_ids_raw(void* query_list_ptr,
                                     const uint32_t* d_query_ids,
                                     int num_blocks,
                                     int step_size,
                                     cudaStream_t stream)
{
  set_query_ids_kernel<uint32_t, float>
    <<<num_blocks, blockD, 0, stream>>>(query_list_ptr, d_query_ids, step_size);
  return cudaPeekAtLastError();
}

cudaError_t launch_write_graph_edges_raw(uint32_t* graph_ptr,
                                         int64_t degree,
                                         void* query_list_ptr,
                                         int num_blocks,
                                         int num_queries,
                                         cudaStream_t stream)
{
  write_graph_edges_raw_kernel<float, uint32_t>
    <<<num_blocks, blockD, 0, stream>>>(graph_ptr, degree, query_list_ptr, num_queries);
  return cudaPeekAtLastError();
}

cudaError_t launch_extract_edge_counts_raw(const QueryCandidates<uint32_t, float>* query_list,
                                           int* edge_counts,
                                           int count,
                                           cudaStream_t stream)
{
  if (count <= 0) { return cudaSuccess; }
  constexpr int kThreads = 256;
  const int blocks       = (count + kThreads - 1) / kThreads;
  extract_edge_counts_kernel<float, uint32_t>
    <<<blocks, kThreads, 0, stream>>>(query_list, edge_counts, count);
  return cudaPeekAtLastError();
}

cudaError_t launch_scatter_prefix_offsets_raw(QueryCandidates<uint32_t, float>* query_list,
                                              const int* edge_offsets,
                                              int count,
                                              int num_blocks,
                                              cudaStream_t stream)
{
  if (count <= 0) { return cudaSuccess; }
  scatter_prefix_offsets_kernel<float, uint32_t>
    <<<num_blocks, blockD, 0, stream>>>(query_list, edge_offsets, count);
  return cudaPeekAtLastError();
}

cudaError_t launch_create_reverse_edge_list_raw(void* query_list_ptr,
                                                int step_size,
                                                int num_blocks,
                                                uint32_t* edge_src,
                                                DistPair<uint32_t, float>* edge_dist_pair,
                                                cudaStream_t stream)
{
  if (step_size <= 0) { return cudaSuccess; }
  create_reverse_edge_list_kernel<float, uint32_t>
    <<<num_blocks, blockD, 0, stream>>>(query_list_ptr, step_size, edge_src, edge_dist_pair);
  return cudaPeekAtLastError();
}

cudaError_t launch_extract_edge_dests_raw(const DistPair<uint32_t, float>* edge_dist_pair,
                                          uint32_t* edge_dest,
                                          int total_edges,
                                          cudaStream_t stream)
{
  if (total_edges <= 0) { return cudaSuccess; }
  constexpr int kThreads = 256;
  const int blocks       = (total_edges + kThreads - 1) / kThreads;
  extract_edge_dests_kernel<float, uint32_t>
    <<<blocks, kThreads, 0, stream>>>(edge_dist_pair, edge_dest, total_edges);
  return cudaPeekAtLastError();
}

cudaError_t launch_populate_reverse_list_raw(QueryCandidates<uint32_t, float>* reverse_list,
                                             const uint32_t* edge_src,
                                             const uint32_t* edge_dest,
                                             const int* unique_indices,
                                             int unique_dests,
                                             int total_edges,
                                             int rev_start,
                                             int reverse_batch,
                                             int num_blocks,
                                             cudaStream_t stream)
{
  populate_reverse_list_struct_kernel<float, uint32_t>
    <<<num_blocks, blockD, 0, stream>>>(reverse_list,
                                        edge_src,
                                        edge_dest,
                                        unique_indices,
                                        unique_dests,
                                        total_edges,
                                        rev_start,
                                        reverse_batch);
  return cudaPeekAtLastError();
}

cudaError_t launch_transpose_pq_encoding_table_raw(const float* in,
                                                   float* out,
                                                   int pq_dim,
                                                   int pq_codebook_size,
                                                   int dim_per_subspace,
                                                   size_t total,
                                                   cudaStream_t stream)
{
  if (total == 0) { return cudaSuccess; }
  constexpr int kThreads = 256;
  const uint32_t blocks  = static_cast<uint32_t>((total + kThreads - 1) / kThreads);
  transpose_pq_encoding_table_kernel<<<blocks, kThreads, 0, stream>>>(
    in, out, pq_dim, pq_codebook_size, dim_per_subspace, total);
  return cudaPeekAtLastError();
}

#define INSTANTIATE_VAMANA_KERNELS(T)                                                    \
  template cudaError_t launch_greedy_search_raw<T, float, uint32_t>(int,                 \
                                                                    int,                 \
                                                                    size_t,              \
                                                                    uint32_t*,           \
                                                                    int,                 \
                                                                    const T*,            \
                                                                    int,                 \
                                                                    void*,               \
                                                                    int,                 \
                                                                    int,                 \
                                                                    int,                 \
                                                                    bool,                \
                                                                    int,                 \
                                                                    Node<float>*,        \
                                                                    cudaStream_t);       \
  template cudaError_t launch_greedy_search_block_raw<T, float, uint32_t>(int,           \
                                                                          int,           \
                                                                          size_t,        \
                                                                          uint32_t*,     \
                                                                          int,           \
                                                                          const T*,      \
                                                                          int,           \
                                                                          int,           \
                                                                          void*,         \
                                                                          int,           \
                                                                          int,           \
                                                                          int,           \
                                                                          bool,          \
                                                                          int,           \
                                                                          Node<float>*,  \
                                                                          cudaStream_t); \
  template cudaError_t launch_robust_prune_raw<T, float, uint32_t>(                      \
    int,                                                                                 \
    int,                                                                                 \
    size_t,                                                                              \
    uint32_t*,                                                                           \
    int,                                                                                 \
    const T*,                                                                            \
    int,                                                                                 \
    int,                                                                                 \
    void*,                                                                               \
    int,                                                                                 \
    int,                                                                                 \
    bool,                                                                                \
    float,                                                                               \
    typename greedy_search_query_coord<T>::type*,                                        \
    cudaStream_t);                                                                       \
  template cudaError_t launch_recompute_reverse_dists_raw<T, float, uint32_t>(           \
    int, int, QueryCandidates<uint32_t, float>*, const T*, int, int, bool, cudaStream_t);

INSTANTIATE_VAMANA_KERNELS(float)
INSTANTIATE_VAMANA_KERNELS(half)
INSTANTIATE_VAMANA_KERNELS(int8_t)
INSTANTIATE_VAMANA_KERNELS(uint8_t)
#undef INSTANTIATE_VAMANA_KERNELS

template cudaError_t launch_cast_to_float_raw<half>(const half*, float*, size_t, cudaStream_t);
template cudaError_t launch_cast_to_float_raw<int8_t>(const int8_t*, float*, size_t, cudaStream_t);
template cudaError_t launch_cast_to_float_raw<uint8_t>(const uint8_t*,
                                                       float*,
                                                       size_t,
                                                       cudaStream_t);

}  // namespace cuvs::neighbors::vamana::detail
