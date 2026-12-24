/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cub/block/block_merge_sort.cuh>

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

/* Combines edge and candidate lists, removes duplicates, and sorts by distance
 * Uses CUB primitives, so needs to be templated. Called with Macros for supported sizes above */
template <typename accT, typename IdxT, int CANDS>
__forceinline__ __device__ void sort_visited(
  QueryCandidates<IdxT, accT>* query,
  typename cub::BlockMergeSort<DistPair<IdxT, accT>, raft::WarpSize, (CANDS / raft::WarpSize)>::
    TempStorage* sort_mem)
{
  const int ELTS   = CANDS / raft::WarpSize;
  using BlockSortT = cub::BlockMergeSort<DistPair<IdxT, accT>, raft::WarpSize, ELTS>;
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

// Exact shared-memory bitset threshold shared between vamana_build.cuh and greedy_search.cuh.
// Used by GreedySearchBlockKernel when N <= kGreedyBlockBitsetMaxN (zero collisions, zero SMEM
// overhead in the high-occupancy 4-warp GreedySearchKernel for large-N production builds).
static constexpr int kGreedyBlockBitsetMaxN = 16384;
static constexpr int kGreedyBlockMaxSmem    = 48 * 1024;

__host__ __device__ inline int greedy_block_seen_words(int n_rows)
{
  return (n_rows <= kGreedyBlockBitsetMaxN) ? ((n_rows + 31) / 32) : 0;
}

namespace {

template <typename T, typename accT, typename IdxT = uint32_t>
__global__ void SortPairsKernel(void* query_list_ptr, int num_queries, int topk)
{
  extern __shared__ __align__(16) char smem[];

  QueryCandidates<IdxT, accT>* query_list =
    static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);

  for (int i = blockIdx.x; i < num_queries; i += gridDim.x) {
    __syncthreads();
    SEARCH_SELECT_SORT(topk);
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
  const int neighbor_size    = degree * static_cast<int>(sizeof(IdxT));
  const int queue_size_bytes = max_queue_size * static_cast<int>(sizeof(DistPair<IdxT, accT>));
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

  Node<accT>* topk_pq = &topk_pq_mem[static_cast<size_t>(blockIdx.x * 4 + warpIdx) * topk];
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

      const bool can_prune = (topk_q_size[warpIdx] == topk && query_list[i].size >= topk);
      enqueue_all_neighbors_warp(num_neighbors[warpIdx],
                                 fp16_query_smem,
                                 s_coords_half,
                                 s_coords,
                                 vec_ptr,
                                 neighbor_array,
                                 heap_queue,
                                 dim,
                                 metric,
                                 can_prune,
                                 cur_k_max[warpIdx],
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

// Cooperative multi-warp GreedySearch kernel: 1 query per threadblock (4 or 8 warps).
// Used for small batches (improves SM occupancy) and when visited_size > queue_size (shares one
// larger candidate heap, query vector, and seen-set across the block).
template <typename T,
          typename accT,
          typename IdxT = uint32_t,
          typename Accessor =
            raft::host_device_accessor<cuda::std::default_accessor<T>, raft::memory_type::host>>
__global__ __launch_bounds__(256) void GreedySearchBlockKernel(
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
  const int warpId    = threadIdx.x >> 5;
  const int laneId    = threadIdx.x & 31;
  const int num_warps = blockDim.x >> 5;

  const int n_rows = static_cast<int>(dataset.extent(0));
  const int dim    = static_cast<int>(dataset.extent(1));
  const int degree = static_cast<int>(graph.extent(1));

  QueryCandidates<IdxT, accT>* query_list =
    static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);

  using QueryCoordT = typename greedy_search_query_coord<T>::type;

  const int align_padding    = raft::alignTo(dim, 16) - dim;
  const bool fp16_query_smem = greedy_search_use_fp16_query_smem<T>(dim);

  extern __shared__ __align__(16) char smem[];

  const int coords_size   = (dim + align_padding) * greedy_search_query_smem_elem_size<T>(dim);
  const int neighbor_size = (degree * static_cast<int>(sizeof(IdxT)) + 15) & ~15;
  const int neighbor_dists_size = (degree * static_cast<int>(sizeof(accT)) + 15) & ~15;
  const int queue_size_bytes =
    (max_queue_size * static_cast<int>(sizeof(DistPair<IdxT, accT>)) + 15) & ~15;
  const int seen_words_count = greedy_block_seen_words(n_rows);

  __half* s_coords_half = reinterpret_cast<__half*>(smem);
  QueryCoordT* s_coords = reinterpret_cast<QueryCoordT*>(smem);
  IdxT* neighbor_array  = reinterpret_cast<IdxT*>(smem + coords_size);
  accT* neighbor_dists  = reinterpret_cast<accT*>(smem + coords_size + neighbor_size);
  DistPair<IdxT, accT>* candidate_queue_smem = reinterpret_cast<DistPair<IdxT, accT>*>(
    smem + coords_size + neighbor_size + neighbor_dists_size);
  uint32_t* seen_words = reinterpret_cast<uint32_t*>(smem + coords_size + neighbor_size +
                                                     neighbor_dists_size + queue_size_bytes);

  GreedySeenSet<IdxT> seen{seen_words, seen_words_count, n_rows <= kGreedyBlockBitsetMaxN};

  static __shared__ int s_topk_q_size;
  static __shared__ int s_cand_q_size;
  static __shared__ accT s_cur_k_max;
  static __shared__ int s_k_max_idx;
  static __shared__ int s_cand_num;
  static __shared__ int s_action;  // 0 = expand, 1 = skip, 2 = break
  static __shared__ int s_warp_counts[8];
  static __shared__ int s_self_found;

  PriorityQueue<IdxT, accT> heap_queue;
  heap_queue.init_ptrs(candidate_queue_smem, max_queue_size, &s_cand_q_size);

  Node<accT>* topk_pq = &topk_pq_mem[static_cast<size_t>(blockIdx.x) * topk];
  const T* vec_ptr    = &dataset(0, 0);

  for (int i = blockIdx.x; i < num_queries; i += gridDim.x) {
    query_list[i].reset();
    heap_queue.reset_parallel(threadIdx.x, blockDim.x);
    seen.reset(threadIdx.x, blockDim.x);

    const int cur_query_id = query_list[i].queryId;
    if constexpr (is_cuda_fp16_v<T>) {
      Point<float, accT> s_query{cur_query_id, dim, s_coords};
      update_shared_point_half_to_float<accT>(&s_query, vec_ptr, cur_query_id, dim);
    } else if (fp16_query_smem) {
      const size_t base = static_cast<size_t>(cur_query_id) * static_cast<size_t>(dim);
      if constexpr (std::is_same_v<T, float>) {
        if ((dim & 1) != 0) {
          for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            s_coords_half[d] = __float2half(vec_ptr[base + d]);
          }
        } else {
          for (int d = threadIdx.x * 2; d + 1 < dim; d += blockDim.x * 2) {
            float2 v = *reinterpret_cast<const float2*>(&vec_ptr[base + d]);
            *reinterpret_cast<half2*>(&s_coords_half[d]) = __float22half2_rn(v);
          }
        }
      } else {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
          s_coords_half[d] = __float2half(static_cast<float>(vec_ptr[base + d]));
        }
      }
    } else {
      Point<T, accT> s_query{cur_query_id, dim, s_coords};
      update_shared_point<T, accT>(&s_query, vec_ptr, cur_query_id, dim);
    }

    if (threadIdx.x == 0) {
      s_topk_q_size = 0;
      s_cand_q_size = 0;
      s_cur_k_max   = 0;
      s_k_max_idx   = 0;
      s_self_found  = 0;
    }
    __syncthreads();

    if (warpId == 0) {
      accT medoid_dist;
      const T* med_ptr = &vec_ptr[static_cast<size_t>(medoid_id) * static_cast<size_t>(dim)];
      if constexpr (is_cuda_fp16_v<T>) {
        medoid_dist = dist_warp<accT>(s_coords, med_ptr, dim, metric, laneId);
      } else if (fp16_query_smem) {
        medoid_dist = dist_warp_half_query<accT, T>(s_coords_half, med_ptr, dim, metric, laneId);
      } else {
        medoid_dist = dist_warp<T, accT>(s_coords, med_ptr, dim, metric, laneId);
      }
      if (laneId == 0) {
        seen.test_and_set(static_cast<IdxT>(medoid_id));
        heap_queue.insert_back(medoid_dist, static_cast<IdxT>(medoid_id));
      }
    }
    __syncthreads();

    while (true) {
      if (warpId == 0) {
        if (s_cand_q_size == 0) {
          if (laneId == 0) { s_action = 2; }
        } else {
          int cand_num;
          accT cur_distance;
          if (laneId == 0) {
            DistPair<IdxT, accT> test_cand_out = heap_queue.pop();
            cand_num                           = static_cast<int>(test_cand_out.idx);
            cur_distance                       = test_cand_out.dist;
            s_cand_num                         = cand_num;
            s_action                           = 0;
          }
          cand_num     = raft::shfl(cand_num, 0);
          cur_distance = raft::shfl(cur_distance, 0);

          bool skip         = false;
          bool was_appended = false;
          if (seen.exact_bitset) {
            if (laneId == 0 && query_list[i].size < query_list[i].maxSize) {
              query_list[i].ids[query_list[i].size]   = static_cast<IdxT>(cand_num);
              query_list[i].dists[query_list[i].size] = cur_distance;
              query_list[i].size++;
            }
            __syncwarp();
          } else {
            const int prev_size = query_list[i].size;
            if (query_list[i].check_visited_warp(
                  static_cast<IdxT>(cand_num), cur_distance, laneId)) {
              skip = true;
            } else {
              was_appended = (prev_size < query_list[i].maxSize);
            }
          }

          if (skip) {
            if (laneId == 0) { s_action = 1; }
          } else {
            bool pass_flag = false;
            bool do_break  = false;
            if (s_topk_q_size == topk && s_cur_k_max <= cur_distance) {
              if (query_list[i].size < topk) {
                pass_flag = true;
              } else {
                do_break = true;
              }
            }
            if (do_break) {
              if (laneId == 0) { s_action = 2; }
            } else {
              Node<accT> new_cand;
              new_cand.distance              = cur_distance;
              new_cand.nodeid                = cand_num;
              const bool need_topk_dup_check = !seen.exact_bitset && !was_appended;
              if (need_topk_dup_check &&
                  check_duplicate_warp(topk_pq, s_topk_q_size, new_cand, laneId)) {
                if (laneId == 0) { s_action = 1; }
              } else if (!pass_flag) {
                parallel_pq_max_enqueue_warp<accT>(
                  topk_pq, &s_topk_q_size, topk, new_cand, &s_cur_k_max, &s_k_max_idx, laneId);
              }
            }
          }
        }
      }
      __syncthreads();

      const int action = s_action;
      if (action == 2) { break; }
      if (action == 1) {
        __syncthreads();
        continue;
      }

      const int cand_num = s_cand_num;
      int num_new        = 0;
      for (int base = 0; base < degree; base += blockDim.x) {
        const int j = base + threadIdx.x;
        IdxT nbr    = raft::upper_bound<IdxT>();
        bool take   = false;
        if (j < degree) {
          nbr = graph(cand_num, j);
          if (nbr != raft::upper_bound<IdxT>()) { take = seen.test_and_set(nbr); }
        }
        const unsigned warp_mask = __ballot_sync(FULL_BITMASK, take);
        const int lane_rank      = __popc(warp_mask & ((1u << laneId) - 1u));
        if (laneId == 0) { s_warp_counts[warpId] = __popc(warp_mask); }
        __syncthreads();
        int warp_offset = num_new;
        int round_total = 0;
        for (int w = 0; w < num_warps; ++w) {
          if (w < warpId) { warp_offset += s_warp_counts[w]; }
          round_total += s_warp_counts[w];
        }
        if (take) { neighbor_array[warp_offset + lane_rank] = nbr; }
        num_new += round_total;
        __syncthreads();
      }

      if (num_new > 0) {
        for (int j = warpId; j < num_new; j += num_warps) {
          const T* nbr_ptr =
            &vec_ptr[static_cast<size_t>(neighbor_array[j]) * static_cast<size_t>(dim)];
          accT d;
          if constexpr (is_cuda_fp16_v<T>) {
            d = dist_warp<accT>(s_coords, nbr_ptr, dim, metric, laneId);
          } else if (fp16_query_smem) {
            d = dist_warp_half_query<accT, T>(s_coords_half, nbr_ptr, dim, metric, laneId);
          } else {
            d = dist_warp<T, accT>(s_coords, nbr_ptr, dim, metric, laneId);
          }
          if (laneId == 0) { neighbor_dists[j] = d; }
        }
        __syncthreads();

        if (threadIdx.x == 0) {
          const bool can_prune = (s_topk_q_size == topk && query_list[i].size >= topk);
          const accT cutoff    = s_cur_k_max;
          for (int j = 0; j < num_new; ++j) {
            const accT d = neighbor_dists[j];
            if (!can_prune || d < cutoff) { heap_queue.insert_back(d, neighbor_array[j]); }
          }
        }
        __syncthreads();
      }
    }

    const int final_size = query_list[i].size;
    for (int j = threadIdx.x; j < final_size; j += blockDim.x) {
      if (query_list[i].ids[j] == static_cast<IdxT>(cur_query_id)) {
        query_list[i].dists[j] = raft::upper_bound<accT>();
        query_list[i].ids[j]   = raft::upper_bound<IdxT>();
        s_self_found           = 1;
      }
    }
    for (int j = final_size + threadIdx.x; j < query_list[i].maxSize; j += blockDim.x) {
      query_list[i].ids[j]   = raft::upper_bound<IdxT>();
      query_list[i].dists[j] = raft::upper_bound<accT>();
    }
    __syncthreads();
    if (s_self_found && threadIdx.x == 0) { query_list[i].size--; }
    __syncthreads();
  }
}

}  // namespace

/**
 * @}
 */

}  // namespace cuvs::neighbors::vamana::detail
