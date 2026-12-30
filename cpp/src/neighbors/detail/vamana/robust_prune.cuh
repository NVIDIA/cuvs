/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "macros.cuh"
#include "vamana_structs.cuh"

#include <type_traits>

#ifdef __CUDACC__

namespace cuvs::neighbors::vamana::detail {

// Load candidates (from query) and previous edges (from nbh_list) into registers (tmp) spanning
// warp
template <typename accT, typename IdxT = uint32_t, int DEG, int CANDS>
__forceinline__ __device__ void load_to_registers(DistPair<IdxT, accT>* tmp,
                                                  QueryCandidates<IdxT, accT>* query,
                                                  DistPair<IdxT, accT>* nbh_list)
{
  int cands_per_thread = CANDS / 32;
  for (int i = 0; i < cands_per_thread; i++) {
    tmp[i].idx  = query->ids[cands_per_thread * threadIdx.x + i];
    tmp[i].dist = query->dists[cands_per_thread * threadIdx.x + i];

    if (cands_per_thread * threadIdx.x + i >= query->size) {
      tmp[i].idx  = cuvs::neighbors::detail::jit_device::upper_bound<IdxT>();
      tmp[i].dist = cuvs::neighbors::detail::jit_device::upper_bound<accT>();
    }
  }
  int nbh_per_thread = DEG / 32;
  for (int i = 0; i < nbh_per_thread; i++) {
    tmp[cands_per_thread + i] = nbh_list[nbh_per_thread * threadIdx.x + i];
  }
}

namespace {

/********************************************************************************************
  GPU kernel for RobustPrune operation for Vamana graph creation
  Input - *graph to be an edgelist of degree number of edges per vector,
  query_list should contain the list of visited nodes during GreedySearch.
  All inputs, including dataset, must be device accessible.

  Output - candidate_ptr contains the new set of *degree* new neighbors that each node
           should have.
**********************************************************************************************/
template <typename T, typename accT, typename IdxT = uint32_t>
__global__ __launch_bounds__(256, 4) void RobustPruneKernel(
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
  typename greedy_search_query_coord<T>::type* s_coords_mem)
{
  QueryCandidates<IdxT, accT>* query_list =
    static_cast<QueryCandidates<IdxT, accT>*>(query_list_ptr);

  using QueryCoordT = typename greedy_search_query_coord<T>::type;

  // Dynamic shared memory used for temp vector storage and neighborhood list
  extern __shared__ __align__(16) char smem[];

  int align_padding = ((dim + 15) & ~15) - dim;

  float* occlusion_list     = reinterpret_cast<float*>(smem);
  const int nbh_list_offset = (degree + visited_size) * sizeof(float);
  DistPair<IdxT, accT>* new_nbh_list =
    reinterpret_cast<DistPair<IdxT, accT>*>(&smem[nbh_list_offset]);
  const int query_cache_offset =
    nbh_list_offset + (degree + visited_size) * sizeof(DistPair<IdxT, accT>);
  DistPair<IdxT, accT>* query_cache =
    reinterpret_cast<DistPair<IdxT, accT>*>(&smem[query_cache_offset]);
  const int cand_coords_offset = query_cache_offset + visited_size * sizeof(DistPair<IdxT, accT>);
  const int coord_bytes        = (dim + align_padding) * static_cast<int>(sizeof(QueryCoordT));
  int graph_dists_offset       = cand_coords_offset;
  QueryCoordT* s_cand_coords   = nullptr;
  if (dim >= kRobustPruneCandCacheMinDim) {
    s_cand_coords      = reinterpret_cast<QueryCoordT*>(&smem[cand_coords_offset]);
    graph_dists_offset = cand_coords_offset + coord_bytes;
  }
  accT* graph_dists          = reinterpret_cast<accT*>(&smem[graph_dists_offset]);
  const int graph_ids_offset = graph_dists_offset + degree * sizeof(accT);
  IdxT* graph_ids            = reinterpret_cast<IdxT*>(&smem[graph_ids_offset]);

  static __shared__ Point<QueryCoordT, accT> s_query;
  s_query.coords = &s_coords_mem[blockIdx.x * (dim + align_padding)];
  s_query.Dim    = dim;
  static __shared__ int prev_edges;
  static __shared__ int s_res_size;

  const int laneId    = threadIdx.x & 31;
  const int warpId    = threadIdx.x >> 5;
  const int num_warps = blockDim.x >> 5;

  for (int i = blockIdx.x; i < num_queries; i += gridDim.x) {
    int queryId = query_list[i].queryId;

    if constexpr (is_cuda_fp16_v<T>) {
      update_shared_point_half_to_float<accT>(&s_query, dataset_ptr, queryId, dim);
    } else {
      update_shared_point<T, accT>(&s_query, dataset_ptr, queryId, dim, i);
    }

    // Count total valid edge candidates
    __syncthreads();
    if (threadIdx.x == 0) {
      prev_edges = degree;
      for (int j = 0; j < degree; j++) {
        if (graph_ptr[static_cast<size_t>(queryId) * degree + (j)] ==
            cuvs::neighbors::detail::jit_device::upper_bound<IdxT>()) {
          prev_edges = j;
          break;
        }
      }
    }
    for (int j = threadIdx.x; j < degree + visited_size; j += blockDim.x) {
      occlusion_list[j] = 0.0;
      if (j < visited_size) {
        query_cache[j].idx  = query_list[i].ids[j];
        query_cache[j].dist = query_list[i].dists[j];
      }
    }
    __syncthreads();

    // Precompute graph-edge distances in parallel; reuse GreedySearch dists from smem query_cache.
    const int visited_count       = query_list[i].size;
    const bool reuse_search_dists = (dim >= kRobustPruneCandCacheMinDim);
    for (int j = warpId; j < prev_edges; j += num_warps) {
      IdxT gid = graph_ptr[static_cast<size_t>(queryId) * degree + (j)];
      accT d;
      bool found = false;
      if (reuse_search_dists) {
        found = lookup_visited_dist_warp(query_cache, visited_count, gid, d, laneId);
      }
      if (!found) {
        if constexpr (is_cuda_fp16_v<T>) {
          d = dist_warp<accT>(s_query.coords,
                              &dataset_ptr[static_cast<size_t>((size_t)gid) * dim],
                              dim,
                              is_l2_sqrt,
                              laneId);
        } else {
          d = dist_warp<T, accT>(s_query.coords,
                                 &dataset_ptr[static_cast<size_t>((size_t)gid) * dim],
                                 dim,
                                 is_l2_sqrt,
                                 laneId);
        }
      }
      if (laneId == 0) {
        graph_dists[j] = d;
        graph_ids[j]   = gid;
      }
    }
    for (int j = threadIdx.x; j < degree; j += blockDim.x) {
      if (j >= prev_edges) {
        graph_ids[j] = cuvs::neighbors::detail::jit_device::upper_bound<IdxT>();
      }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
      int graphIdx    = 0;
      int listIdx     = 0;
      int merged_size = degree + visited_size;

      DistPair<IdxT, accT> next_cand;
      // Merge graph and candidate list from smem (no global reads during merge).
      for (int outIdx = 0; outIdx < degree + visited_size; outIdx++) {
        // Check if no more valid elements from graph or list
        if (graphIdx < degree &&
            graph_ids[graphIdx] == cuvs::neighbors::detail::jit_device::upper_bound<IdxT>()) {
          graphIdx = degree;
        }
        if (listIdx < visited_size &&
            query_cache[listIdx].idx == cuvs::neighbors::detail::jit_device::upper_bound<IdxT>()) {
          listIdx = visited_size;
        }

        // Get next candidate vector for list
        if (graphIdx >= degree) {
          if (listIdx >= visited_size) {                     // Fill remaining list if no candidates
            if (merged_size > outIdx) merged_size = outIdx;  // Set result size
            new_nbh_list[outIdx].idx  = cuvs::neighbors::detail::jit_device::upper_bound<IdxT>();
            new_nbh_list[outIdx].dist = cuvs::neighbors::detail::jit_device::upper_bound<accT>();
            continue;
          } else {
            next_cand = query_cache[listIdx];
            listIdx++;
          }
        } else if (listIdx >= visited_size) {
          next_cand.idx  = graph_ids[graphIdx];
          next_cand.dist = graph_dists[graphIdx];
          graphIdx++;
        } else {
          accT listDist = query_cache[listIdx].dist;
          IdxT listId   = query_cache[listIdx].idx;
          IdxT graphId  = graph_ids[graphIdx];

          if (graphId == listId) {
            next_cand.idx  = listId;
            next_cand.dist = listDist;
            graphIdx++;
            listIdx++;
          } else if (listDist <= graph_dists[graphIdx]) {
            next_cand.idx  = listId;
            next_cand.dist = listDist;
            listIdx++;
          } else {
            next_cand.idx  = graphId;
            next_cand.dist = graph_dists[graphIdx];
            graphIdx++;
          }
        }

        new_nbh_list[outIdx].idx  = next_cand.idx;
        new_nbh_list[outIdx].dist = next_cand.dist;
      }
      s_res_size = merged_size;
    }
    __syncthreads();

    // If we need to prune at all...
    if (s_res_size > degree) {
      int accept_count              = 0;
      const int res_size            = s_res_size;
      const bool cache_cand_in_smem = dim >= kRobustPruneCandCacheMinDim;
      Point<QueryCoordT, accT> s_cand;
      if (cache_cand_in_smem) {
        s_cand.coords = s_cand_coords;
        s_cand.Dim    = dim;
      }

      // Go through different alpha values. These constants are hard-coded in the MSFT DiskANN code.
      // Every thread reads occlusion_list[pass_start] directly so rejected candidates skip all
      // block barriers.
      for (float cur_alpha = 1.0f; cur_alpha <= alpha && accept_count < degree; cur_alpha *= 1.2f) {
        for (int pass_start = 0; pass_start < res_size && accept_count < degree; pass_start++) {
          const float occ     = occlusion_list[pass_start];
          const IdxT cand_idx = new_nbh_list[pass_start].idx;
          if (occ == cuvs::neighbors::detail::jit_device::lower_bound<float>() || occ > cur_alpha ||
              cand_idx == static_cast<IdxT>(queryId)) {
            continue;
          }

          accept_count++;
          if (cache_cand_in_smem && accept_count < degree) {
            if constexpr (is_cuda_fp16_v<T>) {
              update_shared_point_half_to_float<accT>(&s_cand, dataset_ptr, cand_idx, dim);
            } else {
              update_shared_point<T, accT>(&s_cand, dataset_ptr, cand_idx, dim);
            }
          }
          // Ensure every thread has read occlusion_list[pass_start] (and populated s_cand)
          // before thread 0 marks pass_start accepted.
          __syncthreads();
          if (threadIdx.x == 0) {
            occlusion_list[pass_start] = cuvs::neighbors::detail::jit_device::lower_bound<float>();
          }
          // Once degree neighbors are accepted, no further pass_start will run.
          if (accept_count == degree) { break; }

          const T* cand_ptr = &dataset_ptr[static_cast<size_t>(cand_idx) * dim];
          for (int occId = pass_start + 1 + warpId; occId < res_size; occId += num_warps) {
            const float cur_occ = occlusion_list[occId];
            if (cur_occ <= alpha &&
                cur_occ != cuvs::neighbors::detail::jit_device::lower_bound<float>()) {
              const T* k_ptr = &dataset_ptr[static_cast<size_t>(new_nbh_list[occId].idx) * dim];
              accT djk;
              if (cache_cand_in_smem) {
                if constexpr (is_cuda_fp16_v<T>) {
                  djk = dist_warp<accT>(s_cand.coords, k_ptr, dim, is_l2_sqrt, laneId);
                } else {
                  djk = dist_warp<QueryCoordT, accT>(s_cand.coords, k_ptr, dim, is_l2_sqrt, laneId);
                }
              } else {
                djk = dist_warp<T, accT>(cand_ptr, k_ptr, dim, is_l2_sqrt, laneId);
              }
              if (laneId == 0) {
                accT new_occ          = static_cast<float>(new_nbh_list[occId].dist / djk);
                occlusion_list[occId] = fmaxf(cur_occ, new_occ);
              }
            }
          }
          // Publish occId occlusion updates before the next pass_start reads occlusion_list.
          __syncthreads();
        }
      }
      __syncthreads();

      // Move all "accepted" candidates to front of list and fill the rest with upper_bound
      if (threadIdx.x == 0) {
        int out_idx = 0;
        for (int read_idx = 0; read_idx < res_size && out_idx < accept_count; read_idx++) {
          if (occlusion_list[read_idx] ==
              cuvs::neighbors::detail::jit_device::lower_bound<float>()) {  // If it is "accepted"
            new_nbh_list[out_idx].idx  = new_nbh_list[read_idx].idx;
            new_nbh_list[out_idx].dist = new_nbh_list[read_idx].dist;
            out_idx++;
          }
        }
        s_res_size = out_idx;
      }
      __syncthreads();
      for (int out_idx = s_res_size + threadIdx.x; out_idx < degree; out_idx += blockDim.x) {
        new_nbh_list[out_idx].idx  = cuvs::neighbors::detail::jit_device::upper_bound<IdxT>();
        new_nbh_list[out_idx].dist = cuvs::neighbors::detail::jit_device::upper_bound<accT>();
      }
      __syncthreads();
    }

    // Copy results out to graph
    for (int j = threadIdx.x; j < degree; j += blockDim.x) {
      query_list[i].ids[j]   = new_nbh_list[j].idx;
      query_list[i].dists[j] = new_nbh_list[j].dist;
    }
    if (threadIdx.x == 0) { query_list[i].size = s_res_size; }
    __syncthreads();
  }
}

}  // namespace

}  // namespace cuvs::neighbors::vamana::detail
#endif  // __CUDACC__
