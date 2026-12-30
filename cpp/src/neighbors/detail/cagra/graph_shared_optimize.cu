/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "graph_shared_optimize_kernels.hpp"

#include <cuvs/core/export.hpp>

#include <cuda/stream>
#include <rmm/exec_policy.hpp>

#include <cub/block/block_reduce.cuh>
#include <thrust/sequence.h>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <algorithm>
#include <cassert>
#include <limits>

namespace cuvs::neighbors::cagra::detail::graph::optimization {

namespace {

__device__ __forceinline__ uint32_t warp_allreduce_sum_u32(uint32_t v)
{
  auto warp = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
  return cooperative_groups::reduce(warp, v, cooperative_groups::plus<uint32_t>());
}

__device__ __forceinline__ uint32_t warp_allreduce_min_u32(uint32_t v)
{
  auto warp = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
  return cooperative_groups::reduce(warp, v, cooperative_groups::less<uint32_t>());
}
// `output_graph` may be either the full 2D graph ([graph_size, degree], indexed with column `k`)
// or a single pre-extracted column passed as a 1D vector ([graph_size], indexed by row only). The
// rank is inspected at compile time; `k` is always the logical column index and is used for the
// natural-degree mask regardless of the view rank.
template <typename IdxT, typename OutputView>
__global__ void kern_make_rev_graph_k(
  OutputView output_graph,  // [graph_size, degree] or [graph_size]
  matrix rev_graph,         // [graph_size, degree]
  vector rev_graph_count,   // [graph_size]
  uint64_t k)
{
  const uint64_t tid  = threadIdx.x + (blockDim.x * blockIdx.x);
  const uint64_t tnum = blockDim.x * gridDim.x;

  const uint64_t graph_size       = rev_graph.extent(0);
  const uint32_t rev_graph_degree = rev_graph.extent(1);

  for (uint64_t src_id = tid; src_id < graph_size; src_id += tnum) {
    IdxT dest_id;
    if constexpr (OutputView::rank() == 2) {
      dest_id = output_graph(src_id, k);
    } else {
      dest_id = output_graph(src_id);
    }
    if (dest_id >= graph_size) continue;

    const uint32_t pos = atomicAdd(&rev_graph_count(dest_id), 1);
    if (pos < rev_graph_degree) { rev_graph(dest_id, pos) = static_cast<IdxT>(src_id); }
  }
}

// KnnGraphView and OutputGraphView are mdspans with element type IdxT and
// dynamic 2D extents. They may have layout_right (raft::device_matrix_view) or
// layout_stride (the result of cuda::std::submdspan), and any accessor that is
// device-accessible (default_accessor, raft::host_device_accessor with a
// device-accessible memory_type, etc.).
//
// When VariableDegree is true, the kernel additionally writes a per-node
// "natural degree" (count of low-detour edges) into d_natural_degree.
// target_pruned_degree is the user-provided floor controlling where the natural
// detour-band boundary is detected (see comments in optimize()). When
// VariableDegree is false, d_natural_degree and target_pruned_degree are unused
// and the kernel behaves identically to its pre-feature form.
template <class IdxT,
          uint32_t num_warps,
          bool VariableDegree,
          class KnnGraphView,
          class OutputGraphView>
__global__ void kern_fused_prune(KnnGraphView knn_graph,        // [graph_chunk_size, graph_degree]
                                 OutputGraphView output_graph,  // [batch_size, output_graph_degree]
                                 const uint32_t batch_size,
                                 const uint32_t batch_id,
                                 uint32_t* const d_invalid_neighbor_list,
                                 uint64_t* const stats,
                                 vector d_natural_degree,
                                 const uint32_t target_pruned_degree)
{
  // Check assumption we have at least one warp per row of the batch
  assert(blockDim.x == 32 * num_warps);
  assert(gridDim.x * num_warps >= batch_size);

  extern __shared__ unsigned char smem_buf[];

  const uint32_t wid     = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;

  const uint64_t graph_size          = knn_graph.extent(0);
  const uint32_t knn_graph_degree    = knn_graph.extent(1);
  const uint32_t output_graph_degree = output_graph.extent(1);

  IdxT* const smem_indices =
    reinterpret_cast<IdxT*>(smem_buf + wid * knn_graph_degree * sizeof(IdxT));
  uint32_t* const smem_num_detour =
    reinterpret_cast<uint32_t*>(smem_buf + num_warps * knn_graph_degree * sizeof(IdxT) +
                                wid * knn_graph_degree * sizeof(uint32_t));

#ifndef NDEBUG
  uint64_t* const num_retain = stats;
  uint64_t* const num_full   = stats + 1;
#endif

  const uint32_t maxval16 = 0x0000ffff;

  const uint32_t nid_batch = blockIdx.x * num_warps + wid;
  const uint64_t nid       = static_cast<uint64_t>(nid_batch) +
                       (static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(batch_id));

  if (nid >= graph_size) { return; }

  // Load this node's neighbor row into shared memory to reduce global reads
  for (uint32_t k = lane_id; k < knn_graph_degree; k += 32) {
    smem_num_detour[k] = 0;
    smem_indices[k]    = knn_graph(nid, k);
    if (smem_indices[k] == nid) {
      // Lower the priority of self-edge
      smem_num_detour[k] = knn_graph_degree;
    }
  }
  __syncwarp();

  // count number of detours (A->D->B)
  for (uint32_t kAD = 0; kAD < knn_graph_degree - 1; kAD++) {
    const uint64_t iD = smem_indices[kAD];
    if (iD >= graph_size) { continue; }
    for (uint32_t kDB = lane_id; kDB < knn_graph_degree; kDB += 32) {
      const uint64_t iB_candidate = knn_graph(iD, kDB);
      for (uint32_t kAB = kAD + 1; kAB < knn_graph_degree; kAB++) {
        // if ( kDB < kAB )
        {
          const uint64_t iB = smem_indices[kAB];
          if (iB == iB_candidate) {
            atomicAdd(smem_num_detour + kAB, 1);
            break;
          }
        }
      }
    }
    __syncwarp();
  }

  uint32_t num_edges_no_detour = 0;
  for (uint32_t k = lane_id; k < knn_graph_degree; k += 32) {
    smem_num_detour[k] = min(smem_num_detour[k], maxval16);
    if (smem_num_detour[k] == 0) { num_edges_no_detour++; }
    if (smem_indices[k] >= graph_size) { smem_num_detour[k] = maxval16; }
  }

  __syncwarp();

  num_edges_no_detour = warp_allreduce_sum_u32(num_edges_no_detour);
  num_edges_no_detour = min(num_edges_no_detour, output_graph_degree);

#ifndef NDEBUG
  if (lane_id == 0) {
    atomicAdd((unsigned long long int*)num_retain, (unsigned long long int)num_edges_no_detour);
    if (num_edges_no_detour >= output_graph_degree) {
      atomicAdd((unsigned long long int*)num_full, 1);
    }
  }
#endif

  // Detour level recorded at iteration (target_pruned_degree - 1). The natural-degree boundary is
  // the first iteration `i >= target_pruned_degree` for which warp_min_count strictly exceeds
  // this level. Initialized to maxval16 so the comparison below is well-defined before we reach
  // the target index.
  uint32_t target_detour_level = maxval16;
  // Final natural degree to write back to global memory; the default `output_graph_degree` means
  // "all edges fit under the target detour level" (i.e. no padding will be needed).
  uint32_t natural_degree = output_graph_degree;

  for (uint32_t i = 0; i < output_graph_degree; i++) {
    uint32_t local_min = maxval16;
    uint32_t local_idx = maxval16;
    for (uint32_t k = lane_id; k < knn_graph_degree; k += 32) {
      if (smem_num_detour[k] < local_min) {
        local_min = smem_num_detour[k];
        local_idx = k;
      }
    }

    uint32_t local_min_with_tag = (local_min << 16) | ((uint32_t)local_idx);
    uint32_t warp_min_with_tag  = warp_allreduce_min_u32(local_min_with_tag);
    uint32_t warp_min_count     = warp_min_with_tag >> 16;
    uint32_t warp_local_idx     = warp_min_with_tag & 0xffff;

    if (warp_min_count == maxval16 || warp_local_idx == maxval16) {
      if (lane_id == 0) { atomicExch(d_invalid_neighbor_list, 1u); }
      break;
    }

    if constexpr (VariableDegree) {
      if (i + 1 == target_pruned_degree) {
        // Freeze the detour level after we've placed exactly target_pruned_degree edges.
        target_detour_level = warp_min_count;
      } else if (i >= target_pruned_degree && warp_min_count > target_detour_level &&
                 natural_degree == output_graph_degree) {
        // The detour level just rose above the target band. Record the natural degree once.
        natural_degree = i;
      }
    }

    IdxT selected_node = smem_indices[warp_local_idx];

    for (uint32_t k = lane_id; k < knn_graph_degree; k += 32) {
      if (smem_indices[k] == selected_node) { smem_num_detour[k] = maxval16; }
    }
    __syncwarp();

    if (lane_id == 0) { output_graph(nid_batch, i) = selected_node; }
  }

  if constexpr (VariableDegree) {
    if (lane_id == 0) { d_natural_degree(nid) = natural_degree; }
  }
}

// Cheap stateless integer hash (PCG-style mixing) used for deterministic, warp-uniform thinning of
// reverse-graph edges during the merge step.
__device__ __forceinline__ uint32_t mix_hash(uint32_t x)
{
  x             = x * 747796405u + 2891336453u;
  uint32_t word = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
  return (word >> 22u) ^ word;
}

// Helper functions for merging the graph
template <typename T>
__device__ unsigned int warp_pos_in_array(T val, const T* array, uint64_t num)
{
  unsigned int ret       = num;
  const uint32_t lane_id = threadIdx.x % 32;
  for (uint64_t i = lane_id; i < num; i += 32) {
    if (val == array[i]) {
      ret = i;
      break;
    }
  }

  ret = warp_allreduce_min_u32(ret);
  return ret;
}

template <typename T>
__device__ void warp_shift_array_one_right(uint32_t lane_id, T* array, uint64_t num)
{
  if (num == 0) { return; }
  for (auto chunk_end = static_cast<int64_t>(num); chunk_end >= 1; chunk_end -= 31) {
    const int64_t chunk_start_lo = chunk_end - 31;
    const int64_t chunk_start    = (chunk_start_lo > 0) ? chunk_start_lo : 0;
    const int64_t k              = chunk_start + static_cast<int64_t>(lane_id);
    T val{};
    const bool read_active = (k <= chunk_end);
    if (read_active) { val = array[k]; }
    const T shifted         = __shfl_up_sync(0xffffffffu, val, 1);
    const bool write_active = (lane_id > 0) && read_active;
    if (write_active) { array[k] = shifted; }
  }
}

// OutputGraphView, MstGraphView and MstNumEdgesView are 2D mdspans that may
// have layout_right or layout_stride and any device-accessible accessor; see
// the comment on kern_fused_prune for details.
//
// When VariableDegree is true, `d_natural_degree` (size graph_size) drives:
//   * the per-node `effective_degree` used to cap `num_protected_edges`
//   * the `kInvalidNeighbor` sentinel padding for slots past the final degree
//   * the write-back of the final effective degree
//   * popularity-based thinning of reverse-graph candidates (see the merge loop)
// When VariableDegree is false, the parameter is unused (and may be a default view).
template <typename IdxT,
          uint32_t num_warps,
          bool VariableDegree,
          class OutputGraphView,
          class MstGraphView,
          class MstNumEdgesView>
__global__ void kern_merge_graph(OutputGraphView output_graph,  // [batch_size, output_graph_degree]
                                 matrix rev_graph,              // [graph_size, output_graph_degree]
                                 vector rev_graph_count,        // [graph_size]
                                 MstGraphView mst_graph,        // [batch_size, output_graph_degree]
                                 MstNumEdgesView mst_graph_num_edges,  // [batch_size, 1]
                                 const uint32_t batch_size,
                                 const uint32_t batch_id,
                                 bool guarantee_connectivity,
                                 uint32_t* check_num_protected_edges,
                                 vector d_natural_degree)
{
  // Check assumption we have at least one warp per row of the batch
  assert(blockDim.x == 32 * num_warps);
  assert(gridDim.x * num_warps >= batch_size);

  const uint64_t graph_size          = rev_graph.extent(0);
  const uint32_t output_graph_degree = output_graph.extent(1);
  const uint32_t mst_graph_degree    = mst_graph.extent(1);

  extern __shared__ unsigned char smem_buf[];

  const uint32_t wid     = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x % 32;

  IdxT* smem_sorted_output_graph =
    reinterpret_cast<IdxT*>(smem_buf + wid * output_graph_degree * sizeof(IdxT));

  const uint32_t nid_batch = blockIdx.x * num_warps + wid;
  const uint64_t nid       = static_cast<uint64_t>(nid_batch) +
                       (static_cast<uint64_t>(batch_size) * static_cast<uint64_t>(batch_id));

  if (nid >= graph_size) { return; }

  // Per-node "in" degree before reverse-graph back-fill. In the constant-degree path this is just
  // `output_graph_degree`. In the variable-degree path it comes from the prune step.
  uint32_t effective_degree = VariableDegree ? d_natural_degree(nid) : output_graph_degree;

  const auto current_mst_graph_num_edges =
    guarantee_connectivity ? mst_graph_num_edges(nid_batch, 0) : 0;
  // If guarantee_connectivity == true, use a temporal list to merge the
  // neighbor lists of the graphs.
  if (guarantee_connectivity) {
    for (uint32_t i = lane_id; i < current_mst_graph_num_edges; i += 32) {
      smem_sorted_output_graph[i] = mst_graph(nid_batch, i);
    }
    __syncwarp();
    for (uint32_t pruned_j = 0, output_j = current_mst_graph_num_edges;
         (pruned_j < output_graph_degree) && (output_j < output_graph_degree);
         pruned_j++) {
      const auto v     = output_graph(nid_batch, pruned_j);
      unsigned int dup = 0;
      for (uint32_t m = lane_id; m < output_j; m += 32) {
        if (v == smem_sorted_output_graph[m]) {
          dup = 1;
          break;
        }
      }

      auto warp_dup = __ballot_sync(0xffffffffu, dup);
      if (warp_dup == 0) {
        if (lane_id == 0) smem_sorted_output_graph[output_j] = v;
        output_j++;
      }
      __syncwarp();
    }
  }

  else {
    for (uint32_t i = lane_id; i < output_graph_degree; i += 32) {
      smem_sorted_output_graph[i] = output_graph(nid_batch, i);
    }
    __syncwarp();
  }

  // In the variable-degree path, `num_protected_edges` is additionally capped by the per-node
  // `effective_degree`: protecting more than the natural degree would prevent rev-graph edges
  // from being inserted (since they always go into slot `num_protected_edges`) and would mask
  // them with the prune-step contents that have not yet been validated as kept.
  const auto num_protected_edges =
    max(current_mst_graph_num_edges, min(effective_degree, output_graph_degree / 2));

  if (num_protected_edges > effective_degree) {
    *check_num_protected_edges = 0u;
    return;
  }
  // Variable-degree path always needs to write the `kInvalidNeighbor` padding (and write-back
  // natural_degree),
  // so we cannot early-return like the constant-degree path does when there is no room to insert.
  if constexpr (!VariableDegree) {
    if (num_protected_edges == output_graph_degree) { return; }
  }

  const auto my_in_degree = rev_graph_count(nid);
  const auto ed0          = effective_degree;
  auto kr                 = min(my_in_degree, output_graph_degree);

  while (kr) {
    kr -= 1;
    const auto rev_graph_value = rev_graph(nid, kr);
    if (rev_graph_value < graph_size) {
      if constexpr (VariableDegree) {
        const uint32_t in_degree = rev_graph_count(rev_graph_value);
        if (my_in_degree < output_graph_degree * 2 || in_degree < output_graph_degree * 2) {
          // Don't prune highways (edges between high in-degree nodes)
          // P(skipping the edge) = a / b
          const uint32_t a = output_graph_degree + ed0;
          const uint32_t b = output_graph_degree * 2;
          const uint32_t r = mix_hash(static_cast<uint32_t>(nid) * 0x9e3779b9u ^
                                      static_cast<uint32_t>(rev_graph_value));
          if ((r % b) < a) { continue; }
        }
      }
      uint64_t pos =
        warp_pos_in_array<IdxT>(rev_graph_value, smem_sorted_output_graph, output_graph_degree);
      if (pos < num_protected_edges) { continue; }
      uint64_t num_shift = pos - num_protected_edges;
      if (pos >= output_graph_degree) { num_shift = output_graph_degree - num_protected_edges - 1; }
      warp_shift_array_one_right<IdxT>(
        lane_id, smem_sorted_output_graph + num_protected_edges, num_shift);
      if (lane_id == 0) { smem_sorted_output_graph[num_protected_edges] = rev_graph_value; }
      __syncwarp();
      // The rev-graph edge has been placed at position `num_protected_edges`, growing the node's
      // effective degree up to (but not beyond) the full output_graph_degree. The degree only
      // grows if the edge was not a neighbor already: for `pos < effective_degree` the edge is
      // merely promoted within the live prefix, and counting it would pull an already-cut entry
      // back into the neighbor list. In the constant-degree path effective_degree already equals
      // output_graph_degree, so this is a no-op and needs no VariableDegree guard.
      if (effective_degree < output_graph_degree && pos >= effective_degree) { effective_degree++; }
    }
  }

  // The write-back stays guarded: d_natural_degree is an empty view in the constant-degree path.
  if constexpr (VariableDegree) {
    if (lane_id == 0) { d_natural_degree(nid) = effective_degree; }
  }

  // Slots past the final effective degree are written with the kInvalidNeighbor sentinel that
  // downstream consumers (HNSW serialization, out-of-range check) recognize as "end of neighbor
  // list". In the constant-degree path effective_degree == output_graph_degree, so no slot is
  // padded.
  for (uint32_t i = lane_id; i < output_graph_degree; i += 32) {
    output_graph(nid_batch, i) =
      (i < effective_degree) ? smem_sorted_output_graph[i] : static_cast<IdxT>(-1);
  }
}

template <class IdxT, class LabelT>
__device__ __host__ LabelT get_root_label(IdxT i, const LabelT* label)
{
  LabelT l = label[i];
  while (l != label[l]) {
    l = label[l];
  }
  return l;
}

template <class IdxT>
__global__ void kern_mst_opt_update_graph(IdxT* mst_graph,  // [graph_size, graph_degree]
                                          const IdxT* candidate_edges,     // [graph_size]
                                          IdxT* outgoing_num_edges,        // [graph_size]
                                          IdxT* incoming_num_edges,        // [graph_size]
                                          const IdxT* outgoing_max_edges,  // [graph_size]
                                          const IdxT* incoming_max_edges,  // [graph_size]
                                          const IdxT* label,               // [graph_size]
                                          const uint32_t graph_size,
                                          const uint32_t graph_degree,
                                          uint64_t* stats)
{
  const uint64_t i = threadIdx.x + (blockDim.x * blockIdx.x);
  if (i >= graph_size) return;

  int ret = 0;  // 0: No edge, 1: Direct edge, 2: Alternate edge, 3: Failure

  if (outgoing_num_edges[i] >= outgoing_max_edges[i]) return;
  uint64_t j = candidate_edges[i];
  if (j >= graph_size) return;
  const uint32_t ri = get_root_label(i, label);
  const uint32_t rj = get_root_label(j, label);
  if (ri == rj) return;

  // Try to add a direct edge to destination node with different label.
  if (incoming_num_edges[j] < incoming_max_edges[j]) {
    ret = 1;
    // Check to avoid duplication
    for (uint64_t kj = 0; kj < graph_degree; kj++) {
      uint64_t l = mst_graph[(graph_degree * j) + kj];
      if (l >= graph_size) continue;
      const uint32_t rl = get_root_label(l, label);
      if (ri == rl) {
        ret = 0;
        break;
      }
    }
    if (ret == 0) return;

    ret     = 0;
    auto kj = atomicAdd(incoming_num_edges + j, (IdxT)1);
    if (kj < incoming_max_edges[j]) {
      auto ki                                      = outgoing_num_edges[i];
      outgoing_num_edges[i]                        = ki + 1;
      mst_graph[(graph_degree * (i)) + ki]         = j;  // outgoing
      mst_graph[(graph_degree * (j + 1)) - 1 - kj] = i;  // incoming
      ret                                          = 1;
    }
  }
  if (ret > 0) {
    atomicAdd((unsigned long long int*)stats + ret, 1);
    return;
  }

  // Try to add an edge to an alternate node instead
  ret = 3;
  for (uint64_t kj = 0; kj < graph_degree; kj++) {
    uint64_t l = mst_graph[(graph_degree * (j + 1)) - 1 - kj];
    if (l >= graph_size) continue;
    uint32_t rl = get_root_label(l, label);
    if (ri == rl) {
      ret = 0;
      break;
    }
    if (incoming_num_edges[l] >= incoming_max_edges[l]) continue;

    // Check to avoid duplication
    for (uint64_t kl = 0; kl < graph_degree; kl++) {
      uint64_t m = mst_graph[(graph_degree * l) + kl];
      if (m >= graph_size) continue;
      uint32_t rm = get_root_label(m, label);
      if (ri == rm) {
        ret = 0;
        break;
      }
    }
    if (ret == 0) { break; }

    auto kl = atomicAdd(incoming_num_edges + l, (IdxT)1);
    if (kl < incoming_max_edges[l]) {
      auto ki                                      = outgoing_num_edges[i]++;
      mst_graph[(graph_degree * (i)) + ki]         = l;  // outgoing
      mst_graph[(graph_degree * (l + 1)) - 1 - kl] = i;  // incoming
      ret                                          = 2;
      break;
    }
  }
  if (ret > 0) { atomicAdd((unsigned long long int*)stats + ret, 1); }
}

template <class IdxT>
__global__ void kern_mst_opt_labeling(IdxT* label,            // [graph_size]
                                      const IdxT* mst_graph,  // [graph_size, graph_degree]
                                      const uint32_t graph_size,
                                      const uint32_t graph_degree,
                                      uint64_t* stats)
{
  const uint64_t i = threadIdx.x + (blockDim.x * blockIdx.x);

  __shared__ uint32_t smem_updated[1];
  if (threadIdx.x == 0) { smem_updated[0] = 0; }
  __syncthreads();

  if (i < graph_size) {
    for (uint64_t ki = 0; ki < graph_degree; ki++) {
      uint64_t j = mst_graph[(graph_degree * i) + ki];
      if (j >= graph_size) continue;

      IdxT li = label[i];
      IdxT ri = get_root_label(i, label);
      if (ri < li) { atomicMin(label + i, ri); }
      IdxT lj = label[j];
      IdxT rj = get_root_label(j, label);
      if (rj < lj) { atomicMin(label + j, rj); }
      if (ri == rj) continue;

      if (ri > rj) {
        atomicCAS(label + i, ri, rj);
      } else if (rj > ri) {
        atomicCAS(label + j, rj, ri);
      }
      smem_updated[0] = 1;
    }
  }

  __syncthreads();
  if ((threadIdx.x == 0) && (smem_updated[0] > 0)) { stats[0] = 1; }
}

template <class IdxT>
__global__ void kern_mst_opt_cluster_size(IdxT* cluster_size,  // [graph_size]
                                          const IdxT* label,   // [graph_size]
                                          const uint32_t graph_size,
                                          uint64_t* stats)
{
  const uint64_t i = threadIdx.x + (blockDim.x * blockIdx.x);

  __shared__ uint64_t smem_num_clusters[1];
  if (threadIdx.x == 0) { smem_num_clusters[0] = 0; }
  __syncthreads();

  if (i < graph_size) {
    IdxT ri = get_root_label(i, label);
    if (ri == i) {
      atomicAdd((unsigned long long int*)smem_num_clusters, 1);
    } else {
      atomicAdd(cluster_size + ri, cluster_size[i]);
      cluster_size[i] = 0;
    }
  }

  __syncthreads();
  if ((threadIdx.x == 0) && (smem_num_clusters[0] > 0)) {
    atomicAdd((unsigned long long int*)stats, (unsigned long long int)(smem_num_clusters[0]));
  }
}

template <class IdxT>
__global__ void kern_mst_opt_postprocessing(IdxT* outgoing_num_edges,  // [graph_size]
                                            IdxT* incoming_num_edges,  // [graph_size]
                                            IdxT* outgoing_max_edges,  // [graph_size]
                                            IdxT* incoming_max_edges,  // [graph_size]
                                            const IdxT* cluster_size,  // [graph_size]
                                            const uint32_t graph_size,
                                            const uint32_t graph_degree,
                                            uint64_t* stats)
{
  const uint64_t i = threadIdx.x + (blockDim.x * blockIdx.x);
  __shared__ uint64_t smem_cluster_size_min[1];
  __shared__ uint64_t smem_cluster_size_max[1];
  __shared__ uint64_t smem_total_outgoing_edges[1];
  __shared__ uint64_t smem_total_incoming_edges[1];
  if (threadIdx.x == 0) {
    smem_cluster_size_min[0]     = stats[0];
    smem_cluster_size_max[0]     = stats[1];
    smem_total_outgoing_edges[0] = 0;
    smem_total_incoming_edges[0] = 0;
  }
  __syncthreads();

  if (i < graph_size) {
    // Adjust incoming_num_edges
    if (incoming_num_edges[i] > incoming_max_edges[i]) {
      incoming_num_edges[i] = incoming_max_edges[i];
    }

    // Calculate min/max of cluster_size
    if (cluster_size[i] > 0) {
      if (smem_cluster_size_min[0] > cluster_size[i]) {
        atomicMin((unsigned long long int*)smem_cluster_size_min,
                  (unsigned long long int)(cluster_size[i]));
      }
      if (smem_cluster_size_max[0] < cluster_size[i]) {
        atomicMax((unsigned long long int*)smem_cluster_size_max,
                  (unsigned long long int)(cluster_size[i]));
      }
    }

    // Calculate total number of outgoing/incoming edges
    atomicAdd((unsigned long long int*)smem_total_outgoing_edges,
              (unsigned long long int)(outgoing_num_edges[i]));
    atomicAdd((unsigned long long int*)smem_total_incoming_edges,
              (unsigned long long int)(incoming_num_edges[i]));

    // Adjust incoming/outgoing_max_edges
    if (outgoing_num_edges[i] == outgoing_max_edges[i]) {
      if (outgoing_num_edges[i] + incoming_num_edges[i] < graph_degree) {
        outgoing_max_edges[i] += 1;
        incoming_max_edges[i] -= 1;
      }
    }
  }

  __syncthreads();
  if (threadIdx.x == 0) {
    atomicMin((unsigned long long int*)stats + 0,
              (unsigned long long int)(smem_cluster_size_min[0]));
    atomicMax((unsigned long long int*)stats + 1,
              (unsigned long long int)(smem_cluster_size_max[0]));
    atomicAdd((unsigned long long int*)stats + 2,
              (unsigned long long int)(smem_total_outgoing_edges[0]));
    atomicAdd((unsigned long long int*)stats + 3,
              (unsigned long long int)(smem_total_incoming_edges[0]));
  }
}
// Union-find with parent[v] <= v, so that every root is the smallest id of its component. Path
// compression with plain stores is safe under concurrent hooking (ECL-CC).
template <typename IdxT>
__device__ auto uf_find(IdxT* parent, IdxT x) -> IdxT
{
  volatile IdxT* p = parent;
  IdxT cur         = p[x];
  if (cur == x) { return x; }
  IdxT prev = x;
  IdxT next;
  while (cur > (next = p[cur])) {
    p[prev] = next;
    prev    = cur;
    cur     = next;
  }
  return cur;
}

template <typename IdxT>
__device__ void uf_unite(IdxT* parent, IdxT a, IdxT b)
{
  IdxT ra = uf_find(parent, a);
  IdxT rb = uf_find(parent, b);
  while (ra != rb) {
    if (ra > rb) {
      const IdxT t = ra;
      ra           = rb;
      rb           = t;
    }
    const IdxT old = atomicCAS(parent + rb, rb, ra);
    if (old == rb) { return; }
    rb = uf_find(parent, old);
    ra = uf_find(parent, ra);
  }
}

// Unites the endpoints of every edge in a batch of graph rows starting at node `row_offset`.
template <typename IdxT, class GraphView>
__global__ void kern_union_edges(GraphView graph_batch,  // [batch_size, degree]
                                 uint64_t row_offset,
                                 vector parent)  // [graph_size]
{
  const uint64_t degree = graph_batch.extent(1);
  const uint64_t tid    = threadIdx.x + static_cast<uint64_t>(blockDim.x) * blockIdx.x;
  if (tid >= graph_batch.extent(0) * degree) { return; }
  const uint64_t row = tid / degree;
  const uint64_t src = row_offset + row;
  const uint64_t dst = graph_batch(row, tid % degree);
  if (dst >= static_cast<uint64_t>(parent.extent(0)) || dst == src) { return; }
  uf_unite(parent.data_handle(), static_cast<IdxT>(src), static_cast<IdxT>(dst));
}

// Writes the number of components to stats[0] and the size of the largest one to stats[1]. Lanes
// with the same root share one atomic, as most nodes belong to the largest component. Every
// root's last atomicAdd yields its final size and all earlier ones yield less, so the atomicMax
// over the post-add counts is the largest size. Requires blockDim.x to be a multiple of the warp
// size.
template <typename IdxT>
__global__ void kern_component_stats(vector parent, vector sizes, uint32_t* stats)
{
  const uint64_t n       = parent.extent(0);
  const uint64_t i       = threadIdx.x + static_cast<uint64_t>(blockDim.x) * blockIdx.x;
  const uint32_t lane_id = threadIdx.x % 32;
  // Out-of-range lanes must still reach the full-mask match; roots are < n, so n matches none.
  const IdxT root =
    i < n ? uf_find(parent.data_handle(), static_cast<IdxT>(i)) : static_cast<IdxT>(n);
  const uint32_t group     = __match_any_sync(0xffffffffu, root);
  const uint32_t num_roots = __popc(__ballot_sync(0xffffffffu, i < n && root == i));
  if (lane_id == 0 && num_roots > 0) { atomicAdd(stats, num_roots); }
  if (i < n && (group & ((1u << lane_id) - 1u)) == 0u) {
    const uint32_t count = __popc(group);
    atomicMax(stats + 1, atomicAdd(&sizes(root), count) + count);
  }
}

__global__ void average_degree_kernel(vector degrees, double* result)
{
  using BlockReduce = cub::BlockReduce<uint64_t, 256>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  uint64_t sum = 0;
  for (int64_t i = threadIdx.x; i < degrees.rows; i += blockDim.x) {
    sum += degrees(i);
  }
  const uint64_t total = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) { *result = static_cast<double>(total) / degrees.rows; }
}

}  // namespace
void init_parents(vector parents, cudaStream_t stream)
{
  if (parents.rows <= 0) { return; }
  thrust::sequence(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   parents.data,
                   parents.data + parents.rows,
                   uint32_t{0});
}

void average_degree(vector degrees, double* result, cudaStream_t stream)
{
  average_degree_kernel<<<1, 256, 0, stream>>>(degrees, result);
}

void components(
  dim3 grid, dim3 block, cudaStream_t stream, vector parent, vector sizes, uint32_t* stats)
{
  kern_component_stats<uint32_t><<<grid, block, 0, stream>>>(parent, sizes, stats);
}

void unite(dim3 grid, dim3 block, cudaStream_t stream, matrix batch, uint64_t offset, vector parent)
{
  kern_union_edges<uint32_t><<<grid, block, 0, stream>>>(batch, offset, parent);
}

void reverse_edges(
  dim3 grid, dim3 block, cudaStream_t stream, matrix src, matrix dest, vector counts, uint64_t col)
{
  kern_make_rev_graph_k<uint32_t><<<grid, block, 0, stream>>>(src, dest, counts, col);
}

void reverse_edges(
  dim3 grid, dim3 block, cudaStream_t stream, vector src, matrix dest, vector counts, uint64_t col)
{
  kern_make_rev_graph_k<uint32_t><<<grid, block, 0, stream>>>(src, dest, counts, col);
}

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
           vector degree)
{
  if (variable) {
    kern_merge_graph<uint32_t, 4, true><<<grid, block, smem, stream>>>(
      output, rev, counts, mst, mst_counts, batch_size, batch_id, connected, check, degree);
  } else {
    kern_merge_graph<uint32_t, 4, false><<<grid, block, smem, stream>>>(
      output, rev, counts, mst, mst_counts, batch_size, batch_id, connected, check, degree);
  }
}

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
           uint32_t target)
{
  if (variable) {
    kern_fused_prune<uint32_t, 4, true><<<grid, block, smem, stream>>>(
      input, output, batch_size, batch_id, invalid, stats, degree, target);
  } else {
    kern_fused_prune<uint32_t, 4, false><<<grid, block, smem, stream>>>(
      input, output, batch_size, batch_id, invalid, stats, degree, target);
  }
}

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
                                 uint64_t* stats)
{
  kern_mst_opt_update_graph<<<grid, block, 0, stream>>>(mst_graph,
                                                        candidate_edges,
                                                        outgoing_num_edges,
                                                        incoming_num_edges,
                                                        outgoing_max_edges,
                                                        incoming_max_edges,
                                                        label,
                                                        graph_size,
                                                        graph_degree,
                                                        stats);
}

void launch_mst_opt_labeling(dim3 grid,
                             dim3 block,
                             cudaStream_t stream,
                             uint32_t* label,
                             const uint32_t* mst_graph,
                             const uint32_t graph_size,
                             const uint32_t graph_degree,
                             uint64_t* stats)
{
  kern_mst_opt_labeling<<<grid, block, 0, stream>>>(
    label, mst_graph, graph_size, graph_degree, stats);
}

void launch_mst_opt_cluster_size(dim3 grid,
                                 dim3 block,
                                 cudaStream_t stream,
                                 uint32_t* cluster_size,
                                 const uint32_t* label,
                                 const uint32_t graph_size,
                                 uint64_t* stats)
{
  kern_mst_opt_cluster_size<<<grid, block, 0, stream>>>(cluster_size, label, graph_size, stats);
}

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
                                   uint64_t* stats)
{
  kern_mst_opt_postprocessing<<<grid, block, 0, stream>>>(outgoing_num_edges,
                                                          incoming_num_edges,
                                                          outgoing_max_edges,
                                                          incoming_max_edges,
                                                          cluster_size,
                                                          graph_size,
                                                          graph_degree,
                                                          stats);
}

}  // namespace cuvs::neighbors::cagra::detail::graph::optimization
namespace cuvs::neighbors::cagra::detail {

namespace {
__device__ uint32_t hash_size(uint32_t bits) { return 1u << bits; }
__device__ void init_table(uint32_t* table, uint32_t bits, uint32_t first)
{
  if (threadIdx.x < first) { return; }
  for (unsigned i = threadIdx.x - first; i < hash_size(bits); i += blockDim.x - first) {
    table[i] = 0xffffffffu;
  }
}
__device__ void insert_key(uint32_t* table, uint32_t bits, uint32_t key)
{
  auto mask = hash_size(bits) - 1;
  auto idx  = (key ^ (key >> bits)) & mask;
  for (unsigned i = 0; i <= mask; ++i) {
    auto old = atomicCAS(&table[idx], 0xffffffffu, key);
    if (old == 0xffffffffu || old == key) { return; }
    idx = (idx + 1) & mask;
  }
}
}  // namespace
template <class T>
__global__ void set_value_batch_kernel(T* const dev_ptr,
                                       const std::size_t ld,
                                       const T val,
                                       const std::size_t count,
                                       const std::size_t batch_size)
{
  const auto tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= count * batch_size) { return; }
  const auto batch_id              = tid / count;
  const auto elem_id               = tid % count;
  dev_ptr[elem_id + ld * batch_id] = val;
}

template <class T>
void set_value_batch(T* const dev_ptr,
                     const std::size_t ld,
                     const T val,
                     const std::size_t count,
                     const std::size_t batch_size,
                     cudaStream_t cuda_stream)
{
  constexpr std::uint32_t block_size = 256;
  const auto grid_size               = (count * batch_size + block_size - 1) / block_size;
  set_value_batch_kernel<T>
    <<<grid_size, block_size, 0, cuda_stream>>>(dev_ptr, ld, val, count, batch_size);
}

namespace multi_kernel_search {
template <class T>
__global__ void set_value_kernel(T* const dev_ptr, const T val)
{
  *dev_ptr = val;
}

template <class T>
__global__ void set_value_kernel(T* const dev_ptr, const T val, const std::size_t count)
{
  const auto tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= count) { return; }
  dev_ptr[tid] = val;
}

template <class T>
void set_value(T* const dev_ptr, const T val, cudaStream_t cuda_stream)
{
  set_value_kernel<T><<<1, 1, 0, cuda_stream>>>(dev_ptr, val);
}

template <class T>
void set_value(T* const dev_ptr, const T val, const std::size_t count, cudaStream_t cuda_stream)
{
  constexpr std::uint32_t block_size = 256;
  const auto grid_size               = (count + block_size - 1) / block_size;
  set_value_kernel<T><<<grid_size, block_size, 0, cuda_stream>>>(dev_ptr, val, count);
}

template <class INDEX_T, class DISTANCE_T>
__global__ void pickup_next_parents_kernel(
  INDEX_T* const parent_candidates_ptr,        // [num_queries, lds]
  const std::size_t lds,                       // (*) lds >= parent_candidates_size
  const std::uint32_t parent_candidates_size,  //
  INDEX_T* const visited_hashmap_ptr,          // [num_queries, 1 << hash_bitlen]
  const std::size_t hash_bitlen,
  const std::uint32_t small_hash_bitlen,
  INDEX_T* const parent_list_ptr,      // [num_queries, ldd]
  const std::size_t ldd,               // (*) ldd >= parent_list_size
  const std::size_t parent_list_size,  //
  std::uint32_t* const terminate_flag,
  INDEX_T* const neighbor_indices_ptr,
  DISTANCE_T* const neighbor_distances_ptr,
  const std::size_t neighbor_size)
{
  constexpr INDEX_T index_msb_1_mask = INDEX_T{1} << (sizeof(INDEX_T) * 8 - 1);

  const std::size_t ldb   = hash_size(hash_bitlen);
  const uint32_t query_id = blockIdx.x;
  if (threadIdx.x < 32) {
    // pickup next parents with single warp
    for (std::uint32_t i = threadIdx.x; i < parent_list_size; i += 32) {
      parent_list_ptr[i + (ldd * query_id)] = std::numeric_limits<INDEX_T>::max();
    }
    std::uint32_t parent_candidates_size_max = parent_candidates_size;
    if (parent_candidates_size % 32) {
      parent_candidates_size_max += 32 - (parent_candidates_size % 32);
    }
    std::uint32_t num_new_parents = 0;
    for (std::uint32_t j = threadIdx.x; j < parent_candidates_size_max; j += 32) {
      INDEX_T index;
      int new_parent = 0;
      if (j < parent_candidates_size) {
        index = parent_candidates_ptr[j + (lds * query_id)];
        if ((index & index_msb_1_mask) == 0) {  // check most significant bit
          new_parent = 1;
        }
      }
      const std::uint32_t ballot_mask = __ballot_sync(0xffffffff, new_parent);
      if (new_parent) {
        const auto i = __popc(ballot_mask & ((1 << threadIdx.x) - 1)) + num_new_parents;
        if (i < parent_list_size) {
          parent_list_ptr[i + (ldd * query_id)] = j;
          parent_candidates_ptr[j + (lds * query_id)] |=
            index_msb_1_mask;  // set most significant bit as used node
        }
      }
      num_new_parents += __popc(ballot_mask);
      if (num_new_parents >= parent_list_size) { break; }
    }
    if ((num_new_parents > 0) && (threadIdx.x == 0) && (terminate_flag != nullptr)) {
      *terminate_flag = 0;
    } else if (num_new_parents == 0 && neighbor_distances_ptr != nullptr) {
      for (std::uint32_t i = threadIdx.x; i < neighbor_size; i += 32) {
        neighbor_indices_ptr[i + (lds * query_id)]   = std::numeric_limits<INDEX_T>::max();
        neighbor_distances_ptr[i + (lds * query_id)] = std::numeric_limits<DISTANCE_T>::max();
      }
    }
  } else if (small_hash_bitlen) {
    // reset small-hash
    init_table(visited_hashmap_ptr + (ldb * query_id), hash_bitlen, 32);
  }

  if (small_hash_bitlen) {
    __syncthreads();
    // insert internal-topk indices into small-hash
    for (unsigned i = threadIdx.x; i < parent_candidates_size; i += blockDim.x) {
      auto key = parent_candidates_ptr[i + (lds * query_id)] &
                 ~index_msb_1_mask;  // clear most significant bit
      insert_key(visited_hashmap_ptr + (ldb * query_id), hash_bitlen, key);
    }
  }
}

template <class INDEX_T, class DISTANCE_T>
void pickup_next_parents(INDEX_T* const parent_candidates_ptr,
                         const std::size_t lds,
                         const std::size_t parent_candidates_size,
                         const std::size_t num_queries,
                         INDEX_T* const visited_hashmap_ptr,
                         const std::size_t hash_bitlen,
                         const std::size_t small_hash_bitlen,
                         INDEX_T* const parent_list_ptr,
                         const std::size_t ldd,
                         const std::size_t parent_list_size,
                         std::uint32_t* const terminate_flag,
                         INDEX_T* const neighbor_indices_ptr,
                         DISTANCE_T* const neighbor_distances_ptr,
                         const std::size_t neighbor_size,
                         cudaStream_t cuda_stream)
{
  std::uint32_t block_size = 32;
  if (small_hash_bitlen) {
    block_size = 128;
    while (parent_candidates_size > block_size) {
      block_size *= 2;
    }
    block_size = std::min(block_size, (uint32_t)512);
  }
  pickup_next_parents_kernel<INDEX_T, DISTANCE_T>
    <<<num_queries, block_size, 0, cuda_stream>>>(parent_candidates_ptr,
                                                  lds,
                                                  parent_candidates_size,
                                                  visited_hashmap_ptr,
                                                  hash_bitlen,
                                                  small_hash_bitlen,
                                                  parent_list_ptr,
                                                  ldd,
                                                  parent_list_size,
                                                  terminate_flag,
                                                  neighbor_indices_ptr,
                                                  neighbor_distances_ptr,
                                                  neighbor_size);
}

template <class INDEX_T>
void pickup_next_parents(INDEX_T* const parent_candidates_ptr,
                         const std::size_t lds,
                         const std::size_t parent_candidates_size,
                         const std::size_t num_queries,
                         INDEX_T* const visited_hashmap_ptr,
                         const std::size_t hash_bitlen,
                         const std::size_t small_hash_bitlen,
                         INDEX_T* const parent_list_ptr,
                         const std::size_t ldd,
                         const std::size_t parent_list_size,
                         std::uint32_t* const terminate_flag,
                         cudaStream_t cuda_stream)
{
  pickup_next_parents<INDEX_T, float>(parent_candidates_ptr,
                                      lds,
                                      parent_candidates_size,
                                      num_queries,
                                      visited_hashmap_ptr,
                                      hash_bitlen,
                                      small_hash_bitlen,
                                      parent_list_ptr,
                                      ldd,
                                      parent_list_size,
                                      terminate_flag,
                                      nullptr,
                                      nullptr,
                                      0,
                                      cuda_stream);
}

template <class INDEX_T>
__global__ void remove_parent_bit_kernel(const std::uint32_t num_queries,
                                         const std::uint32_t num_topk,
                                         INDEX_T* const topk_indices_ptr,  // [ld, num_queries]
                                         const std::uint32_t ld)
{
  constexpr INDEX_T index_msb_1_mask = INDEX_T{1} << (sizeof(INDEX_T) * 8 - 1);

  uint32_t i_query = blockIdx.x;
  if (i_query >= num_queries) return;

  for (unsigned i = threadIdx.x; i < num_topk; i += blockDim.x) {
    topk_indices_ptr[i + (ld * i_query)] &= ~index_msb_1_mask;  // clear most significant bit
  }
}

template <class INDEX_T>
void remove_parent_bit(const std::uint32_t num_queries,
                       const std::uint32_t num_topk,
                       INDEX_T* const topk_indices_ptr,
                       const std::uint32_t ld,
                       cudaStream_t cuda_stream)
{
  const std::size_t grid_size  = num_queries;
  const std::size_t block_size = 256;
  remove_parent_bit_kernel<<<grid_size, block_size, 0, cuda_stream>>>(
    num_queries, num_topk, topk_indices_ptr, ld);
}

template <class T, class S>
__global__ void batched_memcpy_kernel(T* const dst,  // [batch_size, ld_dst]
                                      const uint64_t ld_dst,
                                      const S* const src,  // [batch_size, ld_src]
                                      const uint64_t ld_src,
                                      const uint64_t count,
                                      const uint64_t batch_size)
{
  const auto tid = threadIdx.x + blockIdx.x * blockDim.x;
  if (tid >= count * batch_size) { return; }
  const auto i          = tid % count;
  const auto j          = tid / count;
  dst[i + (ld_dst * j)] = src[i + (ld_src * j)];
}

template <class T, class S>
void batched_memcpy(T* const dst,
                    const uint64_t ld_dst,
                    const S* const src,
                    const uint64_t ld_src,
                    const uint64_t count,
                    const uint64_t batch_size,
                    cudaStream_t cuda_stream)
{
  assert(ld_dst >= count);
  assert(ld_src >= count);
  constexpr uint32_t block_size = 256;
  const auto grid_size          = (batch_size * count + block_size - 1) / block_size;
  batched_memcpy_kernel<T, S>
    <<<grid_size, block_size, 0, cuda_stream>>>(dst, ld_dst, src, ld_src, count, batch_size);
}

}  // namespace multi_kernel_search

}  // namespace cuvs::neighbors::cagra::detail
namespace cuvs::neighbors::cagra::detail {
template CUVS_EXPORT void set_value_batch<uint32_t>(uint32_t* const,
                                                    const std::size_t,
                                                    const uint32_t,
                                                    const std::size_t,
                                                    const std::size_t,
                                                    cudaStream_t);

namespace multi_kernel_search {
template CUVS_EXPORT void set_value<uint32_t>(uint32_t* const, const uint32_t, cudaStream_t);
template CUVS_EXPORT void set_value<uint32_t>(uint32_t* const,
                                              const uint32_t,
                                              const std::size_t,
                                              cudaStream_t);
template CUVS_EXPORT void pickup_next_parents<uint32_t>(uint32_t* const,
                                                        const std::size_t,
                                                        const std::size_t,
                                                        const std::size_t,
                                                        uint32_t* const,
                                                        const std::size_t,
                                                        const std::size_t,
                                                        uint32_t* const,
                                                        const std::size_t,
                                                        const std::size_t,
                                                        std::uint32_t* const,
                                                        cudaStream_t);
template CUVS_EXPORT void pickup_next_parents<uint32_t, float>(uint32_t* const,
                                                               const std::size_t,
                                                               const std::size_t,
                                                               const std::size_t,
                                                               uint32_t* const,
                                                               const std::size_t,
                                                               const std::size_t,
                                                               uint32_t* const,
                                                               const std::size_t,
                                                               const std::size_t,
                                                               std::uint32_t* const,
                                                               uint32_t* const,
                                                               float* const,
                                                               const std::size_t,
                                                               cudaStream_t);
template CUVS_EXPORT void remove_parent_bit<uint32_t>(
  const std::uint32_t, const std::uint32_t, uint32_t* const, const std::uint32_t, cudaStream_t);
template CUVS_EXPORT void batched_memcpy<uint32_t, uint32_t>(uint32_t* const,
                                                             const uint64_t,
                                                             const uint32_t* const,
                                                             const uint64_t,
                                                             const uint64_t,
                                                             const uint64_t,
                                                             cudaStream_t);
template CUVS_EXPORT void batched_memcpy<int64_t, uint32_t>(int64_t* const,
                                                            const uint64_t,
                                                            const uint32_t* const,
                                                            const uint64_t,
                                                            const uint64_t,
                                                            const uint64_t,
                                                            cudaStream_t);
template CUVS_EXPORT void batched_memcpy<float, float>(float* const,
                                                       const uint64_t,
                                                       const float* const,
                                                       const uint64_t,
                                                       const uint64_t,
                                                       const uint64_t,
                                                       cudaStream_t);
}  // namespace multi_kernel_search

}  // namespace cuvs::neighbors::cagra::detail
