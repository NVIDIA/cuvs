/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The construction kernels below are adapted from Jasper's jasper/index/construct.cuh
 * (https://github.com/saltsystemslab/Jasper), Copyright (c) 2026, SALT Systems Lab,
 * BSD 3-Clause License.
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "jasper_search.cuh"
#include "jasper_types.cuh"

#include <cuvs/neighbors/jasper.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/block/block_merge_sort.cuh>
#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::jasper::detail {

/** Compile-time constants of graph construction for out-degree `R`. */
template <uint32_t R, cuvs::distance::DistanceType Metric>
struct build_config {
  static constexpr cuvs::distance::DistanceType kMetric = Metric;
  static constexpr uint32_t kGraphDegree                = R;
  static constexpr uint32_t kBlockSize                  = 64;
  static constexpr uint32_t kTileSize                   = 4;
  /** Nodes expanded per inserted vector, and the size of its visited list. */
  static constexpr uint32_t kMaxVisited = 256;
  /** Prune candidates per vector: its current edges plus its visited list or reverse edges. */
  static constexpr uint32_t kMaxCandidates = kMaxVisited + R;
  static_assert(R <= 64, "graph degree must fit one beam expansion");
};

inline constexpr uint32_t kMaxBuildBeamWidth =
  build_config<64, cuvs::distance::DistanceType::L2Expanded>::kMaxVisited - 64;

/** A reverse edge `source <- sink` packed as `source << 32 | sink`, so a radix sort groups by
 * source. */
using edge_key_t                    = uint64_t;
inline constexpr edge_key_t kNoEdge = std::numeric_limits<edge_key_t>::max();
__device__ __forceinline__ auto edge_source(edge_key_t e) -> uint32_t
{
  return static_cast<uint32_t>(e >> 32);
}
__device__ __forceinline__ auto edge_sink(edge_key_t e) -> uint32_t
{
  return static_cast<uint32_t>(e & 0xFFFFFFFFull);
}

/**
 * Robust prune (Vamana): walk `cands[0, count)` in distance order and keep a candidate unless an
 * already kept neighbor `s` occludes it, i.e. `alpha * d(cand, s) < d(v, cand)`. Writes the kept
 * neighbors to `v`'s edge list. Called by the whole block; `cands` is in shared or global memory
 * and sorted.
 */
template <typename Cfg>
__device__ void robust_prune_into(const graph_view& g,
                                  uint32_t v,
                                  const candidate* cands,
                                  uint32_t count,
                                  float alpha,
                                  uint32_t* s_selected,
                                  float* s_selected_dist,
                                  uint32_t* s_n_selected,
                                  bool* s_pruned)
{
  constexpr uint32_t R   = Cfg::kGraphDegree;
  auto tile              = cg::tiled_partition<Cfg::kTileSize>(cg::this_thread_block());
  const uint32_t tile_id = tile.meta_group_rank();
  const uint32_t n_tiles = tile.meta_group_size();

  if (threadIdx.x == 0) { *s_n_selected = 0; }
  __syncthreads();

  for (uint32_t i = 0; i < count; i++) {
    if (*s_n_selected >= R) { break; }
    const candidate c = cands[i];
    if (c.id == v || c.id >= g.n_slots) { continue; }
    const half* cand_vec = g.vector(c.id);

    if (threadIdx.x == 0) { *s_pruned = false; }
    __syncthreads();
    const uint32_t n_sel = *s_n_selected;
    for (uint32_t j = tile_id; j < n_sel; j += n_tiles) {
      const uint32_t sel = s_selected[j];
      const float d =
        compute_distance<Cfg::kMetric, Cfg::kTileSize>(cand_vec, g.vector(sel), g.padded_dim, tile);
      // alpha > 1 must relax the occlusion test. Inner-product distances are negated and can be
      // negative, where multiplying by alpha would tighten it instead.
      const float scaled = d >= 0.0f ? d * alpha : d / alpha;
      if (tile.thread_rank() == 0 && (sel == c.id || scaled < c.dist)) { *s_pruned = true; }
    }
    __syncthreads();
    if (threadIdx.x == 0 && !*s_pruned) {
      const uint32_t slot   = *s_n_selected;
      s_selected[slot]      = c.id;
      s_selected_dist[slot] = c.dist;
      *s_n_selected         = slot + 1;
    }
    __syncthreads();
  }

  const uint32_t n_final = *s_n_selected;
  for (uint32_t j = threadIdx.x; j < R; j += blockDim.x) {
    if (j < n_final) {
      g.set_edge(v, j, s_selected[j], s_selected_dist[j]);
    } else {
      g.clear_edge(v, j);
    }
  }
  if (threadIdx.x == 0) { g.set_degree(v, n_final); }
  __syncthreads();
}

/**
 * For each vector of the batch, gather its current edges (with their stored distances) and the
 * nodes its beam search expanded, and sort them by distance. One block per vector.
 */
template <typename Cfg>
RAFT_KERNEL __launch_bounds__(Cfg::kBlockSize)
  merge_candidates_kernel(graph_view g,
                          const candidate* visited,
                          const uint32_t* visited_counts,
                          uint32_t batch_offset,
                          uint32_t batch_size,
                          candidate* out_candidates,
                          uint32_t* out_counts)
{
  constexpr uint32_t kMaxCands       = Cfg::kMaxCandidates;
  constexpr uint32_t kItemsPerThread = (kMaxCands + Cfg::kBlockSize - 1) / Cfg::kBlockSize;
  using BlockMergeSortT = cub::BlockMergeSort<candidate, Cfg::kBlockSize, kItemsPerThread>;
  __shared__ typename BlockMergeSortT::TempStorage sort_storage;
  __shared__ uint32_t s_count;

  const uint32_t b = blockIdx.x;
  if (b >= batch_size) { return; }
  const uint32_t v = batch_offset + b;
  candidate* out   = out_candidates + static_cast<size_t>(b) * kMaxCands;

  if (threadIdx.x == 0) { s_count = 0; }
  __syncthreads();

  const uint32_t n_edges = g.degree(v);
  const uint32_t* edges  = g.edges_of(v);
  for (uint32_t i = threadIdx.x; i < n_edges; i += blockDim.x) {
    const uint32_t slot = atomicAdd(&s_count, 1u);
    if (slot < kMaxCands) { out[slot] = candidate{edges[i], g.edge_dist(v, i)}; }
  }
  __syncthreads();

  const uint32_t n_visited  = visited_counts[b];
  const candidate* my_visit = visited + static_cast<size_t>(b) * Cfg::kMaxVisited;
  for (uint32_t i = threadIdx.x; i < n_visited; i += blockDim.x) {
    const candidate c = my_visit[i];
    // Removed vectors (not yet consolidated) still route the search but never become edges.
    if (c.id != v && c.id < g.n_slots && !g.is_deleted(c.id)) {
      const uint32_t slot = atomicAdd(&s_count, 1u);
      if (slot < kMaxCands) { out[slot] = c; }
    }
  }
  __syncthreads();

  const uint32_t count = min(s_count, kMaxCands);
  candidate items[kItemsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < kItemsPerThread; i++) {
    const uint32_t pos = threadIdx.x * kItemsPerThread + i;
    items[i]           = pos < count ? out[pos] : invalid_candidate();
  }
  BlockMergeSortT(sort_storage).Sort(items, candidate_less{});
#pragma unroll
  for (uint32_t i = 0; i < kItemsPerThread; i++) {
    const uint32_t pos = threadIdx.x * kItemsPerThread + i;
    if (pos < count) { out[pos] = items[i]; }
  }
  if (threadIdx.x == 0) { out_counts[b] = count; }
}

/** Robust-prune each batch vector's sorted candidates into its edge list. One block per vector. */
template <typename Cfg>
RAFT_KERNEL __launch_bounds__(Cfg::kBlockSize) robust_prune_kernel(graph_view g,
                                                                   const candidate* candidates,
                                                                   const uint32_t* counts,
                                                                   uint32_t batch_offset,
                                                                   uint32_t batch_size,
                                                                   float alpha)
{
  __shared__ uint32_t s_selected[Cfg::kGraphDegree];
  __shared__ float s_selected_dist[Cfg::kGraphDegree];
  __shared__ uint32_t s_n_selected;
  __shared__ bool s_pruned;

  const uint32_t b = blockIdx.x;
  if (b >= batch_size) { return; }
  robust_prune_into<Cfg>(g,
                         batch_offset + b,
                         candidates + static_cast<size_t>(b) * Cfg::kMaxCandidates,
                         counts[b],
                         alpha,
                         s_selected,
                         s_selected_dist,
                         &s_n_selected,
                         &s_pruned);
}

/** Emit `neighbor <- v` for every edge `v -> neighbor` of the batch; one thread per edge slot. */
template <typename Cfg>
RAFT_KERNEL fill_reverse_edges_kernel(graph_view g,
                                      uint32_t batch_offset,
                                      uint32_t batch_size,
                                      edge_key_t* reverse_edges)
{
  constexpr uint32_t R = Cfg::kGraphDegree;
  const uint64_t tid   = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= static_cast<uint64_t>(batch_size) * R) { return; }
  const uint32_t v = batch_offset + static_cast<uint32_t>(tid / R);
  const uint32_t j = static_cast<uint32_t>(tid % R);
  reverse_edges[tid] =
    j < g.degree(v) ? (static_cast<edge_key_t>(g.edges_of(v)[j]) << 32) | v : kNoEdge;
}

/**
 * For each target of the grouped edge list, merge its current edges with the sinks of its new
 * edges and robust-prune the union back into its edge list. One block per target (grid-strided).
 *
 * Used for reverse edges during build and extend, and for repair edges during consolidate.
 */
template <typename Cfg>
RAFT_KERNEL __launch_bounds__(Cfg::kBlockSize) merge_and_prune_kernel(graph_view g,
                                                                      const edge_key_t* edges,
                                                                      const uint32_t* group_offsets,
                                                                      uint32_t n_groups,
                                                                      float alpha)
{
  constexpr uint32_t R               = Cfg::kGraphDegree;
  constexpr uint32_t kMaxCands       = Cfg::kMaxCandidates;
  constexpr uint32_t kItemsPerThread = (kMaxCands + Cfg::kBlockSize - 1) / Cfg::kBlockSize;
  using BlockMergeSortT = cub::BlockMergeSort<candidate, Cfg::kBlockSize, kItemsPerThread>;

  // The candidate list and the sort storage are never live at the same time.
  constexpr size_t kCandBytes   = sizeof(candidate) * kMaxCands;
  constexpr size_t kSortBytes   = sizeof(typename BlockMergeSortT::TempStorage);
  constexpr size_t kSharedBytes = kCandBytes > kSortBytes ? kCandBytes : kSortBytes;
  __shared__ __align__(16) uint8_t shared_buf[kSharedBytes];
  auto* s_cands      = reinterpret_cast<candidate*>(shared_buf);
  auto& sort_storage = *reinterpret_cast<typename BlockMergeSortT::TempStorage*>(shared_buf);

  __shared__ uint32_t s_count;
  __shared__ uint32_t s_selected[R];
  __shared__ float s_selected_dist[R];
  __shared__ uint32_t s_n_selected;
  __shared__ bool s_pruned;

  auto tile              = cg::tiled_partition<Cfg::kTileSize>(cg::this_thread_block());
  const uint32_t tile_id = tile.meta_group_rank();
  const uint32_t n_tiles = tile.meta_group_size();

  for (uint32_t grp = blockIdx.x; grp < n_groups; grp += gridDim.x) {
    const uint32_t begin = group_offsets[grp];
    const uint32_t end   = group_offsets[grp + 1];
    const uint32_t v     = edge_source(edges[begin]);
    const half* v_vec    = g.vector(v);

    if (threadIdx.x == 0) { s_count = 0; }
    __syncthreads();

    const uint32_t n_edges  = g.degree(v);
    const uint32_t* v_edges = g.edges_of(v);
    for (uint32_t i = threadIdx.x; i < n_edges; i += blockDim.x) {
      const uint32_t slot = atomicAdd(&s_count, 1u);
      if (slot < kMaxCands) { s_cands[slot] = candidate{v_edges[i], g.edge_dist(v, i)}; }
    }
    // Current edges take the first slots; only new edges are dropped if there are too many.
    __syncthreads();
    for (uint32_t i = begin + tile_id; i < end; i += n_tiles) {
      const uint32_t sink = edge_sink(edges[i]);
      if (sink == v || sink >= g.n_slots) { continue; }
      const float d =
        compute_distance<Cfg::kMetric, Cfg::kTileSize>(v_vec, g.vector(sink), g.padded_dim, tile);
      if (tile.thread_rank() == 0) {
        const uint32_t slot = atomicAdd(&s_count, 1u);
        if (slot < kMaxCands) { s_cands[slot] = candidate{sink, d}; }
      }
    }
    __syncthreads();

    const uint32_t count = min(s_count, kMaxCands);
    candidate items[kItemsPerThread];
#pragma unroll
    for (uint32_t i = 0; i < kItemsPerThread; i++) {
      const uint32_t pos = threadIdx.x * kItemsPerThread + i;
      items[i]           = pos < count ? s_cands[pos] : invalid_candidate();
    }
    __syncthreads();
    BlockMergeSortT(sort_storage).Sort(items, candidate_less{});
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < kItemsPerThread; i++) {
      const uint32_t pos = threadIdx.x * kItemsPerThread + i;
      if (pos < count) { s_cands[pos] = items[i]; }
    }
    __syncthreads();

    robust_prune_into<Cfg>(
      g, v, s_cands, count, alpha, s_selected, s_selected_dist, &s_n_selected, &s_pruned);
  }
}

/** True at the first edge of each source group in a sorted edge list. */
struct is_group_start {
  const edge_key_t* edges;
  __device__ auto operator()(uint32_t i) const -> bool
  {
    return i == 0 || edge_source(edges[i]) != edge_source(edges[i - 1]);
  }
};

/**
 * Sort `edges[0, n)` by source, drop the trailing `kNoEdge` entries, and robust-prune each
 * source's new edges into its edge list. `offsets` must hold at least `n + 1` entries.
 */
template <typename Cfg>
void merge_and_prune_edges(raft::resources const& res,
                           const graph_view& g,
                           edge_key_t* edges,
                           uint32_t* offsets,
                           uint64_t n,
                           float alpha)
{
  if (n == 0) { return; }
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  auto policy =
    rmm::exec_policy_nosync(stream, raft::resource::get_large_workspace_resource_ref(res));

  // Sorting groups edges by source; unique drops repeated (source, sink) pairs, which consolidate
  // produces once per removed neighbor the two share.
  thrust::sort(policy, edges, edges + n);
  auto* unique_end       = thrust::unique(policy, edges, edges + n);
  const uint64_t n_edges = thrust::lower_bound(policy, edges, unique_end, kNoEdge) - edges;
  if (n_edges == 0) { return; }
  RAFT_EXPECTS(n_edges < std::numeric_limits<uint32_t>::max(),
               "Jasper: too many edges in one batch; reduce the batch size");

  auto* offsets_end   = thrust::copy_if(policy,
                                      thrust::counting_iterator<uint32_t>(0),
                                      thrust::counting_iterator<uint32_t>(n_edges),
                                      offsets,
                                      is_group_start{edges});
  const auto n_groups = static_cast<uint32_t>(offsets_end - offsets);
  thrust::fill_n(policy, offsets + n_groups, 1, static_cast<uint32_t>(n_edges));

  constexpr uint32_t kMaxGrid = 65536;
  const uint32_t grid         = std::min(n_groups, kMaxGrid);
  merge_and_prune_kernel<Cfg>
    <<<grid, Cfg::kBlockSize, 0, stream>>>(g, edges, offsets, n_groups, alpha);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** Device buffers reused by every batch of one build or extend call. */
template <typename Cfg>
struct insert_workspace {
  uint32_t max_batch_size;
  rmm::device_uvector<candidate> visited;
  rmm::device_uvector<uint32_t> visited_counts;
  rmm::device_uvector<candidate> candidates;
  rmm::device_uvector<uint32_t> candidate_counts;
  rmm::device_uvector<edge_key_t> reverse_edges;
  rmm::device_uvector<uint32_t> reverse_offsets;

  insert_workspace(raft::resources const& res, uint32_t batch)
    : max_batch_size(batch),
      visited(size_t{batch} * Cfg::kMaxVisited,
              raft::resource::get_cuda_stream(res),
              raft::resource::get_large_workspace_resource_ref(res)),
      visited_counts(batch,
                     raft::resource::get_cuda_stream(res),
                     raft::resource::get_large_workspace_resource_ref(res)),
      candidates(size_t{batch} * Cfg::kMaxCandidates,
                 raft::resource::get_cuda_stream(res),
                 raft::resource::get_large_workspace_resource_ref(res)),
      candidate_counts(batch,
                       raft::resource::get_cuda_stream(res),
                       raft::resource::get_large_workspace_resource_ref(res)),
      reverse_edges(size_t{batch} * Cfg::kGraphDegree,
                    raft::resource::get_cuda_stream(res),
                    raft::resource::get_large_workspace_resource_ref(res)),
      reverse_offsets(size_t{batch} * Cfg::kGraphDegree + 1,
                      raft::resource::get_cuda_stream(res),
                      raft::resource::get_large_workspace_resource_ref(res))
  {
  }
};

/**
 * Insert the vectors already stored in slots `[offset, offset + batch_size)` into the graph:
 * beam-search each against the current graph, robust-prune its candidates into forward edges, then
 * merge and prune the reverse edges into their targets.
 */
template <typename Cfg>
void insert_batch(raft::resources const& res,
                  const graph_view& g,
                  insert_workspace<Cfg>& ws,
                  uint32_t medoid,
                  uint32_t offset,
                  uint32_t batch_size,
                  uint32_t beam_width,
                  float alpha)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();

  beam_search_args args;
  args.range_start    = offset;
  args.n_queries      = batch_size;
  args.medoid         = medoid;
  args.beam_width     = beam_width;
  args.max_iterations = Cfg::kMaxVisited;
  args.visited        = ws.visited.data();
  args.visited_counts = ws.visited_counts.data();
  args.max_visited    = Cfg::kMaxVisited;
  launch_beam_search<Cfg::kMetric>(g, args, no_filter{}, stream);

  merge_candidates_kernel<Cfg>
    <<<batch_size, Cfg::kBlockSize, 0, stream>>>(g,
                                                 ws.visited.data(),
                                                 ws.visited_counts.data(),
                                                 offset,
                                                 batch_size,
                                                 ws.candidates.data(),
                                                 ws.candidate_counts.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  robust_prune_kernel<Cfg><<<batch_size, Cfg::kBlockSize, 0, stream>>>(
    g, ws.candidates.data(), ws.candidate_counts.data(), offset, batch_size, alpha);
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  const uint64_t n_slots    = uint64_t{batch_size} * Cfg::kGraphDegree;
  constexpr uint32_t kBlock = 256;
  fill_reverse_edges_kernel<Cfg>
    <<<static_cast<uint32_t>(raft::ceildiv<uint64_t>(n_slots, kBlock)), kBlock, 0, stream>>>(
      g, offset, batch_size, ws.reverse_edges.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  merge_and_prune_edges<Cfg>(
    res, g, ws.reverse_edges.data(), ws.reverse_offsets.data(), n_slots, alpha);
}

/**
 * Insert slots `[begin, end)` in batches of at most `max_batch_size`. If `ramp_up` is set, batch
 * sizes start at one and double, which an empty graph needs so that early vectors have neighbors.
 */
template <typename Cfg, typename IndexT>
void insert_range(raft::resources const& res,
                  IndexT& idx,
                  uint32_t begin,
                  uint32_t end,
                  uint32_t max_batch_size,
                  bool ramp_up,
                  uint32_t beam_width,
                  float alpha)
{
  if (end <= begin) { return; }
  max_batch_size = std::max<uint32_t>(1, std::min(max_batch_size, end - begin));
  insert_workspace<Cfg> ws(res, max_batch_size);
  const graph_view g = make_graph_view(idx);
  uint32_t batch     = ramp_up ? 1 : max_batch_size;
  for (uint32_t offset = begin; offset < end;) {
    const uint32_t size = std::min(batch, end - offset);
    insert_batch<Cfg>(res, g, ws, idx.medoid(), offset, size, beam_width, alpha);
    offset += size;
    batch = std::min(max_batch_size, batch * 2);
  }
}

/** Call `f` with a `build_config` matching the graph degree and metric. */
template <typename F>
void dispatch_build_config(uint32_t graph_degree, cuvs::distance::DistanceType metric, F&& f)
{
  dispatch_metric(metric, [&](auto metric_c) {
    constexpr auto kMetric = decltype(metric_c)::value;
    switch (graph_degree) {
      case 16: f(build_config<16, kMetric>{}); break;
      case 32: f(build_config<32, kMetric>{}); break;
      case 64: f(build_config<64, kMetric>{}); break;
      default: RAFT_FAIL("Jasper: graph_degree must be 16, 32 or 64 (got %u)", graph_degree);
    }
  });
}

inline void check_build_beam_width(uint32_t beam_width)
{
  RAFT_EXPECTS(beam_width >= 16 && beam_width <= kMaxBuildBeamWidth,
               "Jasper: the build beam width must be between 16 and %u (got %u)",
               kMaxBuildBeamWidth,
               beam_width);
}

/** Copy `vectors` into slots starting at `first_slot`, padding each row with zeros. */
template <typename IndexT>
void copy_vectors_in(raft::resources const& res,
                     IndexT& idx,
                     raft::device_matrix_view<const half, int64_t, raft::row_major> vectors,
                     int64_t first_slot)
{
  using A         = index_access;
  auto& dataset   = A::dataset(idx);
  const auto pdim = dataset.extent(1);
  const auto n    = vectors.extent(0);
  const auto dim  = vectors.extent(1);
  if (n == 0) { return; }
  RAFT_CUDA_TRY(cudaMemcpy2DAsync(dataset.data_handle() + first_slot * pdim,
                                  sizeof(half) * pdim,
                                  vectors.data_handle(),
                                  sizeof(half) * dim,
                                  sizeof(half) * dim,
                                  n,
                                  cudaMemcpyDefault,
                                  raft::resource::get_cuda_stream(res).get()));
}

/** Device workspace that one vector of an insertion batch needs (see `insert_workspace`). */
template <typename Cfg>
constexpr auto insert_workspace_bytes_per_vector() -> size_t
{
  constexpr size_t R = Cfg::kGraphDegree;
  return Cfg::kMaxVisited * sizeof(candidate)           // visited
         + Cfg::kMaxCandidates * sizeof(candidate)      // candidates
         + 2 * sizeof(uint32_t)                         // visited and candidate counts
         + R * (sizeof(edge_key_t) + sizeof(uint32_t))  // reverse edges and offsets
         + R * sizeof(edge_key_t);                      // radix-sort scratch for the reverse edges
}

/**
 * Largest batch whose workspace fits in 1/8 of the device memory. Total rather than free memory
 * is used, so the limit does not depend on how much a pool allocator has already reserved.
 */
template <typename Cfg>
auto memory_max_batch_size() -> uint32_t
{
  const size_t budget = rmm::available_device_memory().second / 8;
  const size_t n      = budget / insert_workspace_bytes_per_vector<Cfg>();
  return static_cast<uint32_t>(std::clamp<uint64_t>(n, 1024, kMaxSlots));
}

/**
 * Batch size for inserting into a graph that will hold `n_graph` vectors: 10% of that size, at
 * least 1024, and no more than fits in memory. Within this range larger batches build faster at no
 * measurable cost in recall; at 20% and above, recall starts to drop.
 */
template <typename Cfg>
auto default_max_batch_size(int64_t n_graph) -> uint32_t
{
  const auto ten_percent = std::max<int64_t>(raft::ceildiv<int64_t>(n_graph, 10), 1024);
  return static_cast<uint32_t>(std::min<int64_t>(ten_percent, memory_max_batch_size<Cfg>()));
}

/** The requested batch size, or the default for 0; never more than fits in memory. */
template <typename Cfg>
auto resolve_max_batch_size(uint32_t requested, int64_t n_graph) -> uint32_t
{
  if (requested == 0) { return default_max_batch_size<Cfg>(n_graph); }
  return std::min(requested, memory_max_batch_size<Cfg>());
}

template <typename IndexT>
auto build(raft::resources const& res,
           const cuvs::neighbors::jasper::index_params& params,
           raft::device_matrix_view<const half, int64_t, raft::row_major> dataset) -> IndexT
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("jasper::build");
  using A           = index_access;
  const int64_t n   = dataset.extent(0);
  const int64_t dim = dataset.extent(1);
  RAFT_EXPECTS(dim > 0, "Jasper build: the dataset must have at least one column");
  RAFT_EXPECTS(params.alpha >= 1.0f, "Jasper build: alpha must be at least 1.0");
  RAFT_EXPECTS(params.build_passes >= 1, "Jasper build: build_passes must be at least 1");
  check_build_beam_width(params.build_beam_width);
  RAFT_EXPECTS(static_cast<uint64_t>(n) <= std::min(kMaxSlots, kMaxIds),
               "Jasper build: an index holds at most 2^31 - 1 vectors");

  IndexT idx(res, params.metric);
  A::dim(idx)          = static_cast<uint32_t>(dim);
  A::graph_degree(idx) = params.graph_degree;

  dispatch_build_config(params.graph_degree, params.metric, [&](auto cfg) {
    using Cfg = decltype(cfg);
    const int64_t capacity =
      std::min<int64_t>(std::max<int64_t>(n, params.initial_capacity), int64_t{kMaxSlots});
    resize_storage(res, idx, capacity);
    copy_vectors_in(res, idx, dataset, 0);

    cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
    auto policy = rmm::exec_policy_nosync(stream, raft::resource::get_workspace_resource_ref(res));
    thrust::sequence(policy, A::slot_ids(idx).data_handle(), A::slot_ids(idx).data_handle() + n);
    A::n_slots(idx) = n;
    A::next_id(idx) = static_cast<uint32_t>(n);
    A::medoid(idx)  = 0;

    const uint32_t max_batch = resolve_max_batch_size<Cfg>(params.max_batch_size, n);
    // Vamana: with several passes the first uses alpha 1.0 and the rest use `alpha`. A pass after
    // the first re-inserts every vector into the full graph: its beam search runs on that graph
    // and merge_candidates keeps its current edges, so no batch-size ramp-up is needed.
    for (uint32_t pass = 0; pass < params.build_passes; pass++) {
      const bool first  = pass == 0;
      const float alpha = first && params.build_passes > 1 ? 1.0f : params.alpha;
      insert_range<Cfg>(res,
                        idx,
                        0,
                        static_cast<uint32_t>(n),
                        max_batch,
                        /*ramp_up=*/first,
                        params.build_beam_width,
                        alpha);
    }
  });
  return idx;
}

template <typename IndexT>
void extend(raft::resources const& res,
            const cuvs::neighbors::jasper::extend_params& params,
            raft::device_matrix_view<const half, int64_t, raft::row_major> new_vectors,
            raft::device_vector_view<uint32_t, int64_t> new_ids,
            IndexT& idx)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("jasper::extend");
  using A             = index_access;
  const int64_t n_new = new_vectors.extent(0);
  const int64_t n_old = A::n_slots(idx);
  RAFT_EXPECTS(new_vectors.extent(1) == idx.dim(),
               "Jasper extend: new vectors have %ld columns but the index has dim %u",
               static_cast<long>(new_vectors.extent(1)),
               idx.dim());
  RAFT_EXPECTS(new_ids.extent(0) == n_new, "Jasper extend: new_ids must have one entry per vector");
  RAFT_EXPECTS(params.alpha >= 1.0f, "Jasper extend: alpha must be at least 1.0");
  check_build_beam_width(params.beam_width);
  if (n_new == 0) { return; }
  RAFT_EXPECTS(static_cast<uint64_t>(n_old + n_new) <= kMaxSlots,
               "Jasper extend: an index holds at most 2^31 - 1 slots");
  RAFT_EXPECTS(uint64_t{A::next_id(idx)} + static_cast<uint64_t>(n_new) <= kMaxIds,
               "Jasper extend: stable IDs are exhausted (at most 2^32 - 2 are ever assigned)");

  // With no live vectors there is no usable entry point: start the graph afresh from the first
  // new vector, ramping the batch size up as build does.
  const bool no_live = idx.size() == 0;

  dispatch_build_config(idx.graph_degree(), idx.metric(), [&](auto cfg) {
    using Cfg = decltype(cfg);
    if (n_old + n_new > static_cast<int64_t>(idx.capacity())) {
      const int64_t grown =
        std::max<int64_t>(2 * static_cast<int64_t>(idx.capacity()), n_old + n_new);
      resize_storage(res, idx, std::min<int64_t>(grown, int64_t{kMaxSlots}));
    }
    copy_vectors_in(res, idx, new_vectors, n_old);

    cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
    auto policy = rmm::exec_policy_nosync(stream, raft::resource::get_workspace_resource_ref(res));
    const uint32_t first = A::next_id(idx);
    thrust::sequence(policy,
                     A::slot_ids(idx).data_handle() + n_old,
                     A::slot_ids(idx).data_handle() + n_old + n_new,
                     first);
    thrust::sequence(policy, new_ids.data_handle(), new_ids.data_handle() + n_new, first);
    A::n_slots(idx) = n_old + n_new;
    A::next_id(idx) = first + static_cast<uint32_t>(n_new);
    if (no_live) { A::medoid(idx) = static_cast<uint32_t>(n_old); }

    const uint32_t max_batch =
      resolve_max_batch_size<Cfg>(params.max_batch_size, static_cast<int64_t>(idx.size()) + n_new);
    insert_range<Cfg>(res,
                      idx,
                      static_cast<uint32_t>(n_old),
                      static_cast<uint32_t>(n_old + n_new),
                      max_batch,
                      /*ramp_up=*/no_live,
                      params.beam_width,
                      params.alpha);
  });
}

}  // namespace cuvs::neighbors::jasper::detail
