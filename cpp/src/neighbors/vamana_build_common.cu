/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/vamana/macros.cuh"
#include "detail/vamana/vamana_build.cuh"
#include "detail/vamana/vamana_structs.cuh"

#include <cub/block/block_merge_sort.cuh>
#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>

#include <cuda/iterator>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace cuvs::neighbors::vamana::detail {

namespace {

/* Combines edge and candidate lists, removes duplicates, and sorts by distance
 * Uses CUB primitives, so needs to be templated. Called with Macros for supported sizes above */
template <typename accT, typename IdxT, int CANDS, int BLOCK_DIM>
__forceinline__ __device__ void sort_visited(
  QueryCandidates<IdxT, accT>* query,
  typename cub::BlockMergeSort<DistPair<IdxT, accT>, BLOCK_DIM, (CANDS / BLOCK_DIM)>::TempStorage*
    sort_mem)
{
  constexpr int ELTS = CANDS / BLOCK_DIM;
  using BlockSortT   = cub::BlockMergeSort<DistPair<IdxT, accT>, BLOCK_DIM, ELTS>;
  DistPair<IdxT, accT> tmp[ELTS];
  for (int i = 0; i < ELTS; i++) {
    tmp[i].idx  = query->ids[ELTS * threadIdx.x + i];
    tmp[i].dist = query->dists[ELTS * threadIdx.x + i];
  }

  __syncthreads();
  BlockSortT(*sort_mem).Sort(tmp, CmpDist<IdxT, accT>());
  __syncthreads();

  for (int i = 0; i < ELTS; i++) {
    query->ids[ELTS * threadIdx.x + i]   = tmp[i].idx;
    query->dists[ELTS * threadIdx.x + i] = tmp[i].dist;
  }
  __syncthreads();
}

template <typename accT, typename IdxT, int CANDS, int BLOCK_DIM>
__global__ void SortPairsKernel(void* query_list_ptr, int num_queries)
{
  using BlockSortT = cub::BlockMergeSort<DistPair<IdxT, accT>, BLOCK_DIM, CANDS / BLOCK_DIM>;
  extern __shared__ __align__(alignof(typename BlockSortT::TempStorage)) char smem[];
  auto& sort_mem = reinterpret_cast<typename BlockSortT::TempStorage&>(smem);

  QueryCandidates<IdxT, accT>* query_list =
    static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);

  for (int i = blockIdx.x; i < num_queries; i += gridDim.x) {
    __syncthreads();
    sort_visited<accT, IdxT, CANDS, BLOCK_DIM>(&query_list[i], &sort_mem);
  }
}

// Initialize a list of QueryCandidates objects: assign memory to pointers and initialize values
template <typename IdxT, typename accT>
__global__ void init_query_candidate_list(QueryCandidates<IdxT, accT>* query_list,
                                          IdxT* visited_id_ptr,
                                          accT* visited_dist_ptr,
                                          int num_queries,
                                          int maxSize,
                                          int extra_queries_in_list = 0)
{
  IdxT* ids_ptr  = static_cast<IdxT*>(visited_id_ptr);
  accT* dist_ptr = static_cast<accT*>(visited_dist_ptr);

  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_queries * maxSize;
       i += blockDim.x * gridDim.x) {
    ids_ptr[i]  = raft::upper_bound<IdxT>();
    dist_ptr[i] = raft::upper_bound<accT>();
  }

  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < num_queries + extra_queries_in_list;
       i += blockDim.x * gridDim.x) {
    query_list[i].maxSize = maxSize;
    query_list[i].size    = 0;
    query_list[i].ids     = &ids_ptr[i * (size_t)(maxSize)];
    query_list[i].dists   = &dist_ptr[i * (size_t)(maxSize)];
  }
}

// Copy query ID values from input array
template <typename IdxT, typename accT>
__global__ void set_query_ids(void* query_list_ptr, IdxT* d_query_ids, int step_size)
{
  QueryCandidates<IdxT, accT>* query_list =
    static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);

  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < step_size; i += blockDim.x * gridDim.x) {
    query_list[i].queryId = d_query_ids[i];
    query_list[i].size    = 0;
  }
}

// Update the graph from the results of the query list (or reverse edge list)
template <typename accT, typename IdxT = uint32_t>
__global__ void write_graph_edges_kernel(raft::device_matrix_view<IdxT, int64_t> graph,
                                         void* query_list_ptr,
                                         int degree,
                                         int num_queries)
{
  QueryCandidates<IdxT, accT>* query_list =
    static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);

  for (int i = blockIdx.x; i < num_queries; i += gridDim.x) {
    for (int j = threadIdx.x; j < query_list[i].size; j += blockDim.x) {
      graph(query_list[i].queryId, j) = query_list[i].ids[j];
    }
  }
}

// Create src and dest edge lists used to sort and create reverse edges
template <typename accT, typename IdxT = uint32_t>
__global__ void create_reverse_edge_list(void* query_list_ptr,
                                         int num_queries,
                                         int degree,
                                         IdxT* edge_src,
                                         DistPair<IdxT, accT>* edge_dest)
{
  QueryCandidates<IdxT, accT>* query_list =
    static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);

  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < num_queries;
       i += blockDim.x * gridDim.x) {
    int cand_count = query_list[i + 1].size - query_list[i].size;

    for (int j = 0; j < cand_count; j++) {
      edge_src[query_list[i].size + j]       = query_list[i].queryId;
      edge_dest[query_list[i].size + j].idx  = query_list[i].ids[j];
      edge_dest[query_list[i].size + j].dist = query_list[i].dists[j];
    }
  }
}

// Populate reverse edge QueryCandidates structure based on sorted edge list and unique indices
// values
template <typename accT, typename IdxT = uint32_t>
__global__ void populate_reverse_list_struct(QueryCandidates<IdxT, accT>* reverse_list,
                                             IdxT* edge_src,
                                             IdxT* edge_dest,
                                             int* unique_indices,
                                             int unique_dests,
                                             int total_edges,
                                             int N,
                                             int rev_start,
                                             int reverse_batch)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < reverse_batch;
       i += blockDim.x * gridDim.x) {
    reverse_list[i].queryId = edge_dest[unique_indices[i + rev_start]];
    if (rev_start + i == unique_dests - 1) {
      reverse_list[i].size = total_edges - unique_indices[i + rev_start];
    } else {
      reverse_list[i].size = unique_indices[i + rev_start + 1] - unique_indices[i + rev_start];
    }
    if (reverse_list[i].size > reverse_list[i].maxSize) {
      reverse_list[i].size = reverse_list[i].maxSize;
    }

    for (int j = 0; j < reverse_list[i].size; j++) {
      reverse_list[i].ids[j] = edge_src[unique_indices[i + rev_start] + j];
    }
    for (int j = reverse_list[i].size; j < reverse_list[i].maxSize; j++) {
      reverse_list[i].ids[j]   = raft::upper_bound<IdxT>();
      reverse_list[i].dists[j] = raft::upper_bound<accT>();
    }
  }
}

template <typename accT, typename IdxT>
__global__ void scatter_prefix_offsets(QueryCandidates<IdxT, accT>* query_list,
                                       const int* edge_offsets,
                                       int count)
{
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += blockDim.x * gridDim.x) {
    query_list[i].size = edge_offsets[i];
  }
}

}  // namespace

template <typename IdxT>
CUVS_EXPORT void init_graph_upper_bound(raft::resources const& res,
                                        raft::device_matrix_view<IdxT, int64_t> d_graph)
{
  raft::linalg::map(res, d_graph, raft::const_op<IdxT>{raft::upper_bound<IdxT>()});
}

template <typename accT, typename IdxT>
CUVS_EXPORT int get_sort_smem_size(int degree, int visited_size)
{
  int sort_smem_size = 0;
  SELECT_SORT_SMEM_SIZE(degree, visited_size);
  return sort_smem_size;
}

template <typename IdxT, typename accT>
CUVS_EXPORT void launch_init_query_candidate_list(QueryCandidates<IdxT, accT>* query_list,
                                                  IdxT* visited_ids,
                                                  accT* visited_dists,
                                                  int num_queries,
                                                  int max_size,
                                                  int extra_queries_in_list,
                                                  cudaStream_t stream)
{
  init_query_candidate_list<IdxT, accT><<<256, blockD, 0, stream>>>(
    query_list, visited_ids, visited_dists, num_queries, max_size, extra_queries_in_list);
}

template <typename IdxT, typename accT>
CUVS_EXPORT void launch_set_query_ids(
  void* query_list_ptr, IdxT* d_query_ids, int num_blocks, int step_size, cudaStream_t stream)
{
  set_query_ids<IdxT, accT>
    <<<num_blocks, blockD, 0, stream>>>(query_list_ptr, d_query_ids, step_size);
}

template <typename accT, typename IdxT>
CUVS_EXPORT void launch_sort_pairs(void* query_list_ptr,
                                   int num_blocks,
                                   int sort_smem_size,
                                   int num_queries,
                                   int topk,
                                   cudaStream_t stream)
{
  auto launch = [&](auto cands_tag) {
    constexpr int kCands    = decltype(cands_tag)::value;
    constexpr int kBlockDim = sort_pairs_block_dim(kCands);
    SortPairsKernel<accT, IdxT, kCands, kBlockDim>
      <<<num_blocks, kBlockDim, sort_smem_size, stream>>>(query_list_ptr, num_queries);
  };
  if (topk <= 64 && topk > 32) {
    launch(std::integral_constant<int, 64>{});
  } else if (topk <= 128 && topk > 64) {
    launch(std::integral_constant<int, 128>{});
  } else if (topk <= 256 && topk > 128) {
    launch(std::integral_constant<int, 256>{});
  } else if (topk <= 512 && topk > 256) {
    launch(std::integral_constant<int, 512>{});
  } else if (topk <= 1024 && topk > 512) {
    launch(std::integral_constant<int, 1024>{});
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename accT, typename IdxT>
CUVS_EXPORT void launch_write_graph_edges(raft::device_matrix_view<IdxT, int64_t> d_graph,
                                          void* query_list_ptr,
                                          int num_blocks,
                                          int degree,
                                          int num_queries,
                                          cudaStream_t stream)
{
  write_graph_edges_kernel<accT, IdxT>
    <<<num_blocks, blockD, 0, stream>>>(d_graph, query_list_ptr, degree, num_queries);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename accT, typename IdxT>
CUVS_EXPORT std::pair<size_t, size_t> get_reverse_edge_temp_storage_bytes(
  DistPair<IdxT, accT>* edge_dist_pair,
  IdxT* edge_dest,
  IdxT* edge_src,
  int* edge_counts,
  int* edge_offsets,
  int64_t max_total_edges,
  int max_batchsize,
  cudaStream_t stream)
{
  RAFT_EXPECTS(max_total_edges <= std::numeric_limits<int>::max(),
               "max_total_edges (%ld) exceeds INT_MAX",
               static_cast<long>(max_total_edges));
  const int max_edges_i32        = static_cast<int>(max_total_edges);
  size_t temp_storage_bytes_dist = 0;
  size_t temp_storage_bytes_edge = 0;
  cub::DeviceMergeSort::SortPairs(nullptr,
                                  temp_storage_bytes_dist,
                                  edge_dist_pair,
                                  edge_src,
                                  max_edges_i32,
                                  CmpDist<IdxT, accT>(),
                                  stream);
  cub::DeviceMergeSort::SortPairs(
    nullptr, temp_storage_bytes_edge, edge_dest, edge_src, max_edges_i32, CmpEdge<IdxT>(), stream);
  size_t temp_storage_bytes = std::max(temp_storage_bytes_dist, temp_storage_bytes_edge);

  size_t scan_temp_bytes = 0;
  cub::DeviceScan::ExclusiveSum(
    nullptr, scan_temp_bytes, edge_counts, edge_offsets, max_batchsize + 1, stream);

  return {temp_storage_bytes, scan_temp_bytes};
}

template <typename accT, typename IdxT>
CUVS_EXPORT ReverseEdgesResult<IdxT> prepare_reverse_edges(raft::resources const& res,
                                                           QueryCandidates<IdxT, accT>* query_list,
                                                           int step_size,
                                                           int degree,
                                                           int num_blocks,
                                                           int* edge_counts,
                                                           int* edge_offsets,
                                                           uint8_t* scan_temp_storage,
                                                           size_t scan_temp_bytes,
                                                           IdxT* edge_src,
                                                           DistPair<IdxT, accT>* edge_dist_pair,
                                                           IdxT* edge_dest,
                                                           IdxT* edge_dest_vec,
                                                           uint8_t* temp_sort_storage,
                                                           size_t temp_storage_bytes)
{
  auto stream     = raft::resource::get_cuda_stream(res);
  cudaStream_t cs = stream.get();
  auto large_ws   = raft::resource::get_large_workspace_resource_ref(res);

  // compute prefix sums of query_list sizes
  const int prefix_count = step_size + 1;
  raft::linalg::map_offset(res,
                           raft::make_device_vector_view<int, int64_t>(edge_counts, prefix_count),
                           [query_list] __device__(int64_t i) { return query_list[i].size; });
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  cub::DeviceScan::ExclusiveSum(
    scan_temp_storage, scan_temp_bytes, edge_counts, edge_offsets, prefix_count, cs);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  scatter_prefix_offsets<accT, IdxT>
    <<<num_blocks, blockD, 0, cs>>>(query_list, edge_offsets, prefix_count);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  int total_edges;
  raft::copy(&total_edges, edge_offsets + step_size, 1, stream);
  raft::resource::sync_stream(res);

  // Create reverse edge list
  create_reverse_edge_list<accT, IdxT>
    <<<num_blocks, blockD, 0, cs>>>(query_list, step_size, degree, edge_src, edge_dist_pair);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  {
    // Sort by dists first so final edge lists are each sorted by dist
    cub::DeviceMergeSort::SortPairs(temp_sort_storage,
                                    temp_storage_bytes,
                                    edge_dist_pair,
                                    edge_src,
                                    total_edges,
                                    CmpDist<IdxT, accT>(),
                                    cs);
  }

  raft::linalg::map_offset(res,
                           raft::make_device_vector_view<IdxT, int64_t>(edge_dest, total_edges),
                           [edge_dist_pair] __device__(size_t i) { return edge_dist_pair[i].idx; });

  // Sort to group reverse edges by destination
  cub::DeviceMergeSort::SortPairs(
    temp_sort_storage, temp_storage_bytes, edge_dest, edge_src, total_edges, CmpEdge<IdxT>(), cs);

  // Find unique sorted destinations and the starting index of each run in one pass
  auto unique_indices = raft::make_device_vector<int>(res, total_edges);
  rmm::device_scalar<int> d_num_unique(stream, large_ws);
  auto idx_iter            = cuda::counting_iterator<int>{0};
  size_t unique_temp_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceSelect::UniqueByKey(nullptr,
                                               unique_temp_bytes,
                                               edge_dest,
                                               idx_iter,
                                               edge_dest_vec,
                                               unique_indices.data_handle(),
                                               d_num_unique.data(),
                                               total_edges,
                                               cs));
  rmm::device_uvector<uint8_t> unique_temp(unique_temp_bytes, stream, large_ws);
  RAFT_CUDA_TRY(cub::DeviceSelect::UniqueByKey(unique_temp.data(),
                                               unique_temp_bytes,
                                               edge_dest,
                                               idx_iter,
                                               edge_dest_vec,
                                               unique_indices.data_handle(),
                                               d_num_unique.data(),
                                               total_edges,
                                               cs));
  IdxT unique_dests = static_cast<IdxT>(d_num_unique.value(stream));

  return ReverseEdgesResult<IdxT>{total_edges, unique_dests, std::move(unique_indices)};
}

template <typename accT, typename IdxT>
CUVS_EXPORT void launch_populate_reverse_list(QueryCandidates<IdxT, accT>* reverse_list,
                                              IdxT* edge_src,
                                              IdxT* edge_dest,
                                              int* unique_indices,
                                              int unique_dests,
                                              int total_edges,
                                              int N,
                                              int rev_start,
                                              int reverse_batch,
                                              int num_blocks,
                                              cudaStream_t stream)
{
  populate_reverse_list_struct<accT, IdxT><<<num_blocks, blockD, 0, stream>>>(reverse_list,
                                                                              edge_src,
                                                                              edge_dest,
                                                                              unique_indices,
                                                                              unique_dests,
                                                                              total_edges,
                                                                              N,
                                                                              rev_start,
                                                                              reverse_batch);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

CUVS_EXPORT void transpose_pq_encoding_table(
  raft::resources const& res,
  raft::device_vector_view<float, uint32_t> pq_encoding_table_device_vec_view,
  raft::device_matrix_view<float, uint32_t> pq_codebook_view,
  int pq_dim,
  int pq_codebook_size,
  int dim_per_subspace)
{
  raft::linalg::map_offset(
    res,
    pq_codebook_view,
    [pq_encoding_table_device_vec_view, pq_dim, pq_codebook_size, dim_per_subspace] __device__(
      size_t i) {
      int row_idx        = i / dim_per_subspace;
      int subspace_id    = row_idx / pq_codebook_size;  // idx_pq_dim
      int codebook_id    = row_idx % pq_codebook_size;  // idx_pq_codebook_size
      int id_in_subspace = i % dim_per_subspace;        // idx_dim_per_subspace

      return pq_encoding_table_device_vec_view[codebook_id * pq_dim * dim_per_subspace +
                                               subspace_id * dim_per_subspace + id_in_subspace];
    });
}

template CUVS_EXPORT void init_graph_upper_bound<uint32_t>(
  raft::resources const& res, raft::device_matrix_view<uint32_t, int64_t> d_graph);
template CUVS_EXPORT int get_sort_smem_size<float, uint32_t>(int degree, int visited_size);
template CUVS_EXPORT void launch_init_query_candidate_list<uint32_t, float>(
  QueryCandidates<uint32_t, float>* query_list,
  uint32_t* visited_ids,
  float* visited_dists,
  int num_queries,
  int max_size,
  int extra_queries_in_list,
  cudaStream_t stream);
template CUVS_EXPORT void launch_set_query_ids<uint32_t, float>(
  void* query_list_ptr, uint32_t* d_query_ids, int num_blocks, int step_size, cudaStream_t stream);
template CUVS_EXPORT void launch_sort_pairs<float, uint32_t>(void* query_list_ptr,
                                                             int num_blocks,
                                                             int sort_smem_size,
                                                             int num_queries,
                                                             int topk,
                                                             cudaStream_t stream);
template CUVS_EXPORT void launch_write_graph_edges<float, uint32_t>(
  raft::device_matrix_view<uint32_t, int64_t> d_graph,
  void* query_list_ptr,
  int num_blocks,
  int degree,
  int num_queries,
  cudaStream_t stream);
template CUVS_EXPORT std::pair<size_t, size_t> get_reverse_edge_temp_storage_bytes<float, uint32_t>(
  DistPair<uint32_t, float>* edge_dist_pair,
  uint32_t* edge_dest,
  uint32_t* edge_src,
  int* edge_counts,
  int* edge_offsets,
  int64_t max_total_edges,
  int max_batchsize,
  cudaStream_t stream);
template CUVS_EXPORT ReverseEdgesResult<uint32_t> prepare_reverse_edges<float, uint32_t>(
  raft::resources const& res,
  QueryCandidates<uint32_t, float>* query_list,
  int step_size,
  int degree,
  int num_blocks,
  int* edge_counts,
  int* edge_offsets,
  uint8_t* scan_temp_storage,
  size_t scan_temp_bytes,
  uint32_t* edge_src,
  DistPair<uint32_t, float>* edge_dist_pair,
  uint32_t* edge_dest,
  uint32_t* edge_dest_vec,
  uint8_t* temp_sort_storage,
  size_t temp_storage_bytes);
template CUVS_EXPORT void launch_populate_reverse_list<float, uint32_t>(
  QueryCandidates<uint32_t, float>* reverse_list,
  uint32_t* edge_src,
  uint32_t* edge_dest,
  int* unique_indices,
  int unique_dests,
  int total_edges,
  int N,
  int rev_start,
  int reverse_batch,
  int num_blocks,
  cudaStream_t stream);

}  // namespace cuvs::neighbors::vamana::detail
