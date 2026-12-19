/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cub/block/block_merge_sort.cuh>
#include <cub/block/block_store.cuh>

#include "macros.cuh"
#include "priority_queue.cuh"
#include "vamana_structs.cuh"
#include <cuvs/neighbors/vamana.hpp>

#include <cuda/memory_resource>
#include <cuvs/distance/distance.hpp>
#include <raft/util/warp_primitives.cuh>

#include <chrono>
#include <cstdio>
#include <type_traits>
#include <vector>

namespace cuvs::neighbors::vamana::detail {

/* @defgroup greedy_search_detail greedy search
 * @{
 */

/* Compact pair used inside SortPairsKernel to avoid DistPair's 16-byte alignment padding
 * in registers and shared memory. */
template <typename IdxT, typename accT>
struct SortPair {
  accT dist;
  IdxT idx;
};

template <typename IdxT, typename accT>
struct CmpSortPair {
  __device__ __forceinline__ bool operator()(const SortPair<IdxT, accT>& a,
                                             const SortPair<IdxT, accT>& b) const
  {
    return a.dist < b.dist;
  }
};

namespace {

template <typename accT, typename IdxT, int CANDS, int BLOCK_DIM>
__global__ void SortPairsKernel(void* query_list_ptr, int num_queries)
{
  static_assert(CANDS % BLOCK_DIM == 0, "CANDS must be a multiple of BLOCK_DIM");
  constexpr int ELTS = CANDS / BLOCK_DIM;

  using PairT           = SortPair<IdxT, accT>;
  using BlockSortT      = cub::BlockMergeSort<PairT, BLOCK_DIM, ELTS>;
  using BlockStoreIdT   = cub::BlockStore<IdxT, BLOCK_DIM, ELTS, cub::BLOCK_STORE_WARP_TRANSPOSE>;
  using BlockStoreDistT = cub::BlockStore<accT, BLOCK_DIM, ELTS, cub::BLOCK_STORE_WARP_TRANSPOSE>;

  __shared__ union {
    typename BlockSortT::TempStorage sort;
    typename BlockStoreIdT::TempStorage store_id;
    typename BlockStoreDistT::TempStorage store_dist;
  } smem;

  QueryCandidates<IdxT, accT>* query_list =
    static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);

  for (int i = blockIdx.x; i < num_queries; i += gridDim.x) {
    QueryCandidates<IdxT, accT>* query = &query_list[i];
    PairT tmp[ELTS];

    // Input order does not affect the sorted output, so load striped for coalesced reads.
#pragma unroll
    for (int e = 0; e < ELTS; ++e) {
      const int idx = e * BLOCK_DIM + threadIdx.x;
      tmp[e].idx    = query->ids[idx];
      tmp[e].dist   = query->dists[idx];
    }

    BlockSortT(smem.sort).Sort(tmp, CmpSortPair<IdxT, accT>());
    __syncthreads();

    IdxT out_ids[ELTS];
    accT out_dists[ELTS];
#pragma unroll
    for (int e = 0; e < ELTS; ++e) {
      out_ids[e]   = tmp[e].idx;
      out_dists[e] = tmp[e].dist;
    }

    BlockStoreIdT(smem.store_id).Store(query->ids, out_ids);
    __syncthreads();
    BlockStoreDistT(smem.store_dist).Store(query->dists, out_dists);
    __syncthreads();
  }
}

template <typename accT, typename IdxT = uint32_t>
inline void launch_sort_pairs(
  void* query_list_ptr, int num_queries, int topk, int num_blocks, cudaStream_t stream)
{
  if (topk > 32 && topk <= 64) {
    SortPairsKernel<accT, IdxT, 64, 32><<<num_blocks, 32, 0, stream>>>(query_list_ptr, num_queries);
  } else if (topk > 64 && topk <= 128) {
    SortPairsKernel<accT, IdxT, 128, 64><<<num_blocks, 64, 0, stream>>>(
      query_list_ptr, num_queries);
  } else if (topk > 128 && topk <= 256) {
    SortPairsKernel<accT, IdxT, 256, 128><<<num_blocks, 128, 0, stream>>>(
      query_list_ptr, num_queries);
  } else if (topk > 256 && topk <= 512) {
    SortPairsKernel<accT, IdxT, 512, 128><<<num_blocks, 128, 0, stream>>>(
      query_list_ptr, num_queries);
  } else if (topk > 512 && topk <= 1024) {
    SortPairsKernel<accT, IdxT, 1024, 256><<<num_blocks, 256, 0, stream>>>(
      query_list_ptr, num_queries);
  }
}

/********************************************************************************************
  GPU kernel to perform a batched GreedySearch on a graph. Since this is used for
  Vamana construction, the entire visited list is kept and stored within the query_list.
  Uses 128 threads per block (4 warps), each warp processes one query independently
  with per-warp scratch space to avoid block synchronization overhead.

  Input - graph with edge lists, dataset vectors, query_list_ptr with the ids of dataset
          vectors to be searched. All inputs, including dataset,  must be device accessible.

  Output - the id and dist lists in query_list_ptr will be updated with the nodes visited
           during the GreedySearch.
**********************************************************************************************/
// GreedySearchKernel launches 128 threads/block and requests a minimum blocks-per-SM hint for
// occupancy. __launch_bounds__ must be a compile-time constant, and nvcc compiles this kernel
// once per entry in CMAKE_CUDA_ARCHITECTURES (independent of which GPU eventually runs the code),
// so the value must be selected per-architecture at compile time via __CUDA_ARCH__ -- a host-side
// runtime check (e.g. raft::resource::get_device_properties) cannot help, since every requested
// architecture still needs to compile successfully regardless of which branch would run at
// runtime. On SMs that cap at 1024 threads/SM (SM 7.2 Xavier / SM 7.5 Turing), 12 * 128 = 1536
// exceeds the limit and ptxas hard-errors ("value of threads per SM ... is out of range"). Use 8
// (8 * 128 = 1024) on those architectures and keep the tuned value of 12 elsewhere (>=1536
// threads/SM on every other currently supported architecture).
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 720 || __CUDA_ARCH__ == 750)
#define VAMANA_GREEDY_MIN_BLOCKS_PER_SM 8
#else
#define VAMANA_GREEDY_MIN_BLOCKS_PER_SM 12
#endif
template <typename T,
          typename accT,
          typename IdxT = uint32_t,
          typename Accessor =
            raft::host_device_accessor<cuda::std::default_accessor<T>, raft::memory_type::host>>
__global__ __launch_bounds__(128, VAMANA_GREEDY_MIN_BLOCKS_PER_SM) void GreedySearchKernel(
  raft::device_matrix_view<IdxT, int64_t> graph,
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> dataset,
  void* query_list_ptr,
  int num_queries,
  int medoid_id,
  int topk,
  cuvs::distance::DistanceType metric,
  int max_queue_size,
  Node<accT>* topk_pq_mem)
{
  const int warpIdx = threadIdx.x / raft::WarpSize;
  const int laneId  = threadIdx.x % raft::WarpSize;

  int dim    = dataset.extent(1);
  int degree = graph.extent(1);

  QueryCandidates<IdxT, accT>* query_list =
    static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);

  using QueryCoordT = typename greedy_search_query_coord<T>::type;

  int align_padding = raft::alignTo(dim, 16) - dim;

  // Only use fp16 coords in shared memory if type is fp16 and dim >= 512
  const bool fp16_query_smem = greedy_search_use_fp16_query_smem<T>(dim);

  extern __shared__ __align__(16) char smem[];

  // Per-warp shared memory layout: coords, neighbor_array, candidate_queue
  const int coords_size      = (dim + align_padding) * greedy_search_query_smem_elem_size<T>(dim);
  const int neighbor_size    = degree * sizeof(IdxT);
  const int queue_size_bytes = max_queue_size * sizeof(DistPair<IdxT, accT>);
  const int per_warp_size    = (coords_size + neighbor_size + queue_size_bytes + 15) & ~15;

  char* warp_smem       = &smem[warpIdx * per_warp_size];
  __half* s_coords_half = reinterpret_cast<__half*>(warp_smem);
  QueryCoordT* s_coords = reinterpret_cast<QueryCoordT*>(warp_smem);
  IdxT* neighbor_array  = reinterpret_cast<IdxT*>(warp_smem + coords_size);
  DistPair<IdxT, accT>* candidate_queue_smem =
    reinterpret_cast<DistPair<IdxT, accT>*>(warp_smem + coords_size + neighbor_size);

  // 4 warps per block
  static __shared__ int topk_q_size[4];
  static __shared__ int cand_q_size[4];
  static __shared__ accT cur_k_max[4];
  static __shared__ int k_max_idx[4];
  static __shared__ int num_neighbors[4];

  // Different code path for fp16 since it is gated by dim and datatype
  Point<__half, accT> s_query_half;
  Point<QueryCoordT, accT> s_query;
  if (fp16_query_smem) {
    s_query_half.Dim    = dim;
    s_query_half.coords = s_coords_half;
  } else {
    s_query.Dim    = dim;
    s_query.coords = s_coords;
  }

  PriorityQueue<IdxT, accT> heap_queue;
  if (laneId == 0) {
    heap_queue.initialize(candidate_queue_smem, max_queue_size, &cand_q_size[warpIdx]);
  }

  Node<accT>* topk_pq = &topk_pq_mem[(blockIdx.x * 4 + warpIdx) * topk];
  const T* vec_ptr    = &dataset(0, 0);

  for (int i = blockIdx.x * 4 + warpIdx; i < num_queries; i += gridDim.x * 4) {
    query_list[i].reset_warp(laneId);

    int cur_query_id = query_list[i].queryId;
    // fp16-query-in-smem never applies to a half dataset (see greedy_search_use_fp16_query_smem),
    // so the half branch is compile-time excluded to avoid instantiating the dead half-query path.
    if constexpr (is_cuda_fp16_v<T>) {
      update_shared_point_warp_half_to_float<accT>(&s_query, vec_ptr, cur_query_id, dim, laneId);
    } else if (fp16_query_smem) {
      if constexpr (std::is_same_v<T, float>) {
        update_shared_point_warp_fp16_query_smem<accT>(
          &s_query_half, vec_ptr, cur_query_id, dim, laneId);
      } else {
        update_shared_point_warp_fp16_query_smem<T, accT>(
          &s_query_half, vec_ptr, cur_query_id, dim, laneId);
      }
    } else {
      update_shared_point_warp<T, accT>(&s_query, vec_ptr, cur_query_id, dim, laneId);
    }

    if (laneId == 0) {
      topk_q_size[warpIdx] = 0;
      cand_q_size[warpIdx] = 0;
      if (fp16_query_smem) {
        s_query_half.id = cur_query_id;
      } else {
        s_query.id = cur_query_id;
      }
      cur_k_max[warpIdx] = 0;
      k_max_idx[warpIdx] = 0;
      heap_queue.reset();
    }

    accT medoid_dist;
    if constexpr (is_cuda_fp16_v<T>) {
      medoid_dist =
        dist_warp<accT>(s_coords, &vec_ptr[(size_t)medoid_id * (size_t)dim], dim, metric, laneId);
    } else if (fp16_query_smem) {
      medoid_dist = dist_warp_half_query<accT, T>(
        s_coords_half, &vec_ptr[(size_t)medoid_id * (size_t)dim], dim, metric, laneId);
    } else {
      medoid_dist = dist_warp<T, accT>(
        s_coords, &vec_ptr[(size_t)medoid_id * (size_t)dim], dim, metric, laneId);
    }

    if (laneId == 0) { heap_queue.insert_back(medoid_dist, medoid_id); }

    while (cand_q_size[warpIdx] != 0) {
      int cand_num;
      accT cur_distance;
      if (laneId == 0) {
        DistPair<IdxT, accT> test_cand_out = heap_queue.pop();
        cand_num                           = test_cand_out.idx;
        cur_distance                       = test_cand_out.dist;
      }
      cand_num     = raft::shfl(cand_num, 0);
      cur_distance = raft::shfl(cur_distance, 0);

      if (query_list[i].check_visited_warp(cand_num, cur_distance, laneId)) { continue; }

      bool done      = false;
      bool pass_flag = false;

      if (topk_q_size[warpIdx] == topk) {
        if (laneId == 0) {
          if (cur_k_max[warpIdx] <= cur_distance) { done = true; }
        }
        done = raft::shfl(done, 0);
        if (done) {
          if (query_list[i].size < topk) {
            pass_flag = true;
          } else if (query_list[i].size >= topk) {
            break;
          }
        }
      }

      Node<accT> new_cand;
      new_cand.distance = cur_distance;
      new_cand.nodeid   = cand_num;

      if (check_duplicate_warp(topk_pq, topk_q_size[warpIdx], new_cand, laneId) == false) {
        if (!pass_flag) {
          parallel_pq_max_enqueue_warp<accT>(topk_pq,
                                             &topk_q_size[warpIdx],
                                             topk,
                                             new_cand,
                                             &cur_k_max[warpIdx],
                                             &k_max_idx[warpIdx],
                                             laneId);
        }
      } else {
        continue;
      }

      num_neighbors[warpIdx] = degree;

      for (size_t j = laneId; j < degree; j += raft::WarpSize) {
        neighbor_array[j] = graph(cand_num, j);
        if (neighbor_array[j] == raft::upper_bound<IdxT>())
          atomicMin(&num_neighbors[warpIdx],
                    (int)j);  // warp-wide min to find the number of neighbors
      }
      __syncwarp();

      enqueue_all_neighbors_warp(num_neighbors[warpIdx],
                                 fp16_query_smem,
                                 s_coords_half,
                                 s_coords,
                                 vec_ptr,
                                 neighbor_array,
                                 heap_queue,
                                 dim,
                                 metric,
                                 laneId);
    }

    bool self_found = false;
    for (int j = laneId; j < query_list[i].size; j += raft::WarpSize) {
      if (query_list[i].ids[j] == cur_query_id) {
        query_list[i].dists[j] = raft::upper_bound<accT>();
        query_list[i].ids[j]   = raft::upper_bound<IdxT>();
        self_found             = true;  // Flag to reduce size by 1
      }
    }
    self_found = (raft::ballot(self_found) != 0);

    for (int j = query_list[i].size + laneId; j < query_list[i].maxSize; j += raft::WarpSize) {
      query_list[i].ids[j]   = raft::upper_bound<IdxT>();
      query_list[i].dists[j] = raft::upper_bound<accT>();
    }

    if (self_found && laneId == 0) { query_list[i].size--; }
  }

  return;
}
#undef VAMANA_GREEDY_MIN_BLOCKS_PER_SM

}  // namespace

/**
 * @}
 */

}  // namespace cuvs::neighbors::vamana::detail
