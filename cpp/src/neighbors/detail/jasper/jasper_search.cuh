/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The beam search below is adapted from Jasper's jasper/beam_search/{beam_search,device_kernels,
 * entry}.cuh (https://github.com/saltsystemslab/Jasper), Copyright (c) 2026, SALT Systems Lab,
 * BSD 3-Clause License.
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "jasper_types.cuh"

#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/jasper.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/nvtx.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <cub/block/block_merge_sort.cuh>
#include <cub/block/block_scan.cuh>

#include <cstdint>
#include <limits>

namespace cuvs::neighbors::jasper::detail {

// ---------------------------------------------------------------------------------------------
// Beam entries: one 64-bit word per candidate.
//   bit 63      visited flag
//   bits 32-62  slot (31 bits; kEntryInvalid marks an empty entry)
//   bits 0-31   distance (float bits)
// ---------------------------------------------------------------------------------------------

using entry_t = uint64_t;

__device__ __forceinline__ auto create_entry(uint32_t index, float distance) -> entry_t
{
  entry_t entry = (static_cast<uint64_t>(index) & 0x7FFFFFFFull) << 32;
  entry |= static_cast<uint64_t>(__float_as_uint(distance));
  return entry;
}
__device__ __forceinline__ auto empty_entry() -> entry_t
{
  return create_entry(kEntryInvalid, std::numeric_limits<float>::max());
}
__device__ __forceinline__ auto is_visited(entry_t e) -> bool { return (e >> 63) & 1ull; }
__device__ __forceinline__ auto set_visited(entry_t e) -> entry_t { return e | (1ull << 63); }
__device__ __forceinline__ auto get_index(entry_t e) -> uint32_t
{
  return static_cast<uint32_t>((e >> 32) & 0x7FFFFFFFull);
}
__device__ __forceinline__ auto set_index(entry_t e, uint32_t index) -> entry_t
{
  return (e & 0xFFFFFFFFull) | (static_cast<uint64_t>(index) << 32);
}
__device__ __forceinline__ auto get_distance(entry_t e) -> float
{
  return __uint_as_float(static_cast<uint32_t>(e & 0xFFFFFFFFull));
}
__device__ __forceinline__ auto set_distance(entry_t e, float distance) -> entry_t
{
  return (e & 0xFFFFFFFF00000000ull) | static_cast<uint64_t>(__float_as_uint(distance));
}

/** Orders entries by distance, then by slot. The visited flag is ignored. */
struct entry_less {
  __device__ __forceinline__ auto operator()(const entry_t& a, const entry_t& b) const -> bool
  {
    float da = get_distance(a);
    float db = get_distance(b);
    if (da != db) { return da < db; }
    return get_index(a) < get_index(b);
  }
};

// ---------------------------------------------------------------------------------------------
// Filters. The cuVS filter objects have virtual functions and cannot be passed to kernels, so they
// are converted to these plain functors on the host. Both take a stable ID.
// ---------------------------------------------------------------------------------------------

struct no_filter {
  __device__ __forceinline__ auto operator()(uint32_t /*query*/, uint32_t /*id*/) const -> bool
  {
    return true;
  }
};

struct bitset_allow_filter {
  const uint32_t* bits;
  int64_t n_bits;
  __device__ __forceinline__ auto operator()(uint32_t /*query*/, uint32_t id) const -> bool
  {
    return static_cast<int64_t>(id) < n_bits && ((bits[id >> 5] >> (id & 31u)) & 1u);
  }
};

// ---------------------------------------------------------------------------------------------
// Block-cooperative steps of the beam search. `buf` and `count` live in shared memory.
// ---------------------------------------------------------------------------------------------

/** Compute the distance from the query to every entry in `buf[offset, count)`. */
template <cuvs::distance::DistanceType Metric, uint32_t TileSize>
__device__ void populate_distances(
  const half* query, const graph_view& g, entry_t* buf, const uint32_t* count, uint32_t offset)
{
  auto tile        = cg::tiled_partition<TileSize>(cg::this_thread_block());
  const uint32_t n = count[0];
  for (uint32_t i = tile.meta_group_rank() + offset; i < n; i += tile.meta_group_size()) {
    const entry_t e     = buf[i];
    const uint32_t dest = get_index(e);
    if (dest != kEntryInvalid) {
      float d = compute_distance<Metric, TileSize>(query, g.vector(dest), g.padded_dim, tile);
      // Every lane of the tile read buf[i] above; order those reads before lane 0 overwrites it.
      tile.sync();
      if (tile.thread_rank() == 0) { buf[i] = set_distance(e, d); }
    }
  }
  __syncthreads();
}

/**
 * Return the position of the closest unvisited entry, or kInvalid if all are visited. `buf` is
 * sorted, so this is the first unvisited position.
 */
template <uint32_t BlockSize, uint32_t MaxSearchWidth>
__device__ auto choose_new_frontier(const entry_t* buf, const uint32_t* count, uint32_t* first)
  -> uint32_t
{
  constexpr uint32_t kItemsPerThread = (MaxSearchWidth + BlockSize - 1) / BlockSize;
  if (threadIdx.x == 0) { *first = kInvalid; }
  __syncthreads();
  const uint32_t n = count[0];
#pragma unroll
  for (uint32_t i = 0; i < kItemsPerThread; i++) {
    const uint32_t pos   = i * BlockSize + threadIdx.x;
    const bool unvisited = pos < n && !is_visited(buf[pos]);
    const unsigned mask  = __ballot_sync(0xFFFFFFFFu, unvisited);
    if (mask != 0 && (threadIdx.x % 32) == static_cast<uint32_t>(__ffs(mask) - 1)) {
      atomicMin(first, pos);
    }
  }
  __syncthreads();
  return *first;
}

/** Append the neighbors of `frontier` to `buf`. Neighbors outside `[0, n_slots)` are skipped. */
__device__ inline void add_frontier_neighbors(const graph_view& g,
                                              entry_t* buf,
                                              uint32_t* count,
                                              uint32_t frontier)
{
  const uint32_t n_edges   = g.degree(frontier);
  const uint32_t offset    = count[0];
  const uint32_t* edge_ptr = g.edges_of(frontier);
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < n_edges; i += blockDim.x) {
    const uint32_t nb = edge_ptr[i];
    buf[offset + i]   = nb < g.n_slots ? set_index(empty_entry(), nb) : set_visited(empty_entry());
  }
  __syncthreads();
  if (threadIdx.x == 0) { count[0] += n_edges; }
  __syncthreads();
}

template <uint32_t BlockSize, uint32_t MaxSearchWidth, typename BlockMergeSortT>
__device__ void sort_entries(entry_t* buf,
                             const uint32_t* count,
                             typename BlockMergeSortT::TempStorage& temp)
{
  constexpr uint32_t kItemsPerThread = (MaxSearchWidth + BlockSize - 1) / BlockSize;
  const uint32_t n                   = count[0];
  entry_t items[kItemsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < kItemsPerThread; i++) {
    const uint32_t pos = threadIdx.x * kItemsPerThread + i;
    items[i]           = pos < n ? buf[pos] : empty_entry();
  }
  // Must be stable: dedup_entries keeps the first of equal entries, which is the visited copy.
  BlockMergeSortT(temp).StableSort(items, entry_less{});
#pragma unroll
  for (uint32_t i = 0; i < kItemsPerThread; i++) {
    const uint32_t pos = threadIdx.x * kItemsPerThread + i;
    if (pos < n) { buf[pos] = items[i]; }
  }
  __syncthreads();
}

/**
 * Remove duplicate slots from the sorted `buf`, keeping the first of each run. Equal slots have
 * equal distances, so they are adjacent after sorting; the stable sort keeps an already-visited
 * copy ahead of a newly added one.
 */
template <uint32_t BlockSize, uint32_t MaxSearchWidth, typename BlockScanT>
__device__ void dedup_entries(entry_t* buf,
                              uint32_t* count,
                              uint32_t* warp_last,
                              typename BlockScanT::TempStorage& temp)
{
  constexpr uint32_t kItemsPerThread = (MaxSearchWidth + BlockSize - 1) / BlockSize;
  const uint32_t n                   = count[0];

  entry_t items[kItemsPerThread];
  bool unique[kItemsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < kItemsPerThread; i++) {
    const uint32_t pos = threadIdx.x * kItemsPerThread + i;
    items[i]           = pos < n ? buf[pos] : empty_entry();
  }

  // Slot of the last item of the previous thread.
  const uint32_t my_last_pos = threadIdx.x * kItemsPerThread + kItemsPerThread - 1;
  const uint32_t my_last = my_last_pos < n ? get_index(items[kItemsPerThread - 1]) : kEntryInvalid;
  const uint32_t prev_in_warp = __shfl_up_sync(0xFFFFFFFFu, my_last, 1);
  const uint32_t lane         = threadIdx.x & 31u;
  const uint32_t warp         = threadIdx.x >> 5;
  if (lane == 31) { warp_last[warp] = my_last; }
  __syncthreads();
  uint32_t prev =
    threadIdx.x == 0 ? kEntryInvalid : (lane == 0 ? warp_last[warp - 1] : prev_in_warp);

  uint32_t flags[kItemsPerThread];
#pragma unroll
  for (uint32_t i = 0; i < kItemsPerThread; i++) {
    const uint32_t pos = threadIdx.x * kItemsPerThread + i;
    if (pos < n) {
      const uint32_t cur = get_index(items[i]);
      unique[i]          = cur != prev;
      prev               = cur;
    } else {
      unique[i] = false;
    }
    flags[i] = unique[i] ? 1u : 0u;
  }
  BlockScanT(temp).ExclusiveSum(flags, flags);
  __syncthreads();
#pragma unroll
  for (uint32_t i = 0; i < kItemsPerThread; i++) {
    if (unique[i]) { buf[flags[i]] = items[i]; }
  }
  if (threadIdx.x == blockDim.x - 1) {
    count[0] = flags[kItemsPerThread - 1] + (unique[kItemsPerThread - 1] ? 1u : 0u);
  }
  __syncthreads();
}

__device__ __forceinline__ void clip_entries(uint32_t* count, uint32_t beam_width)
{
  if (threadIdx.x == 0) { count[0] = min(count[0], beam_width); }
  __syncthreads();
}

/**
 * Greedy beam search, one thread block per query.
 *
 * Two modes:
 * - search: `queries != nullptr`, `out_neighbors != nullptr`. Writes the best `k` live,
 *   filter-passing results as stable IDs.
 * - build: `queries == nullptr`; query `i` is dataset slot `range_start + i`. Records the
 *   expanded nodes and their distances in `visited` (at most `max_visited` per query).
 *
 * Shared memory: `beam_width + 64` entries, a counter, then the padded query vector. Graph degree
 * must be at most 64 so that one expansion fits in the extra 64 entries.
 */
template <uint32_t BlockSize,
          uint32_t MaxSearchWidth,
          uint32_t TileSize,
          cuvs::distance::DistanceType Metric,
          typename FilterT>
RAFT_KERNEL __launch_bounds__(BlockSize) beam_search_kernel(graph_view g,
                                                            const half* queries,
                                                            int64_t query_ld,
                                                            uint32_t query_dim,
                                                            uint32_t range_start,
                                                            uint32_t medoid,
                                                            uint32_t beam_width,
                                                            uint32_t max_iterations,
                                                            candidate* visited,
                                                            uint32_t* visited_counts,
                                                            uint32_t max_visited,
                                                            uint32_t k,
                                                            uint32_t* out_neighbors,
                                                            float* out_distances,
                                                            FilterT filter)
{
  static_assert(BlockSize % 32 == 0);
  constexpr uint32_t kItemsPerThread = (MaxSearchWidth + BlockSize - 1) / BlockSize;
  using BlockMergeSortT              = cub::BlockMergeSort<entry_t, BlockSize, kItemsPerThread>;
  using BlockScanT                   = cub::BlockScan<uint32_t, BlockSize>;
  __shared__ union {
    typename BlockMergeSortT::TempStorage sort;
    typename BlockScanT::TempStorage scan;
  } temp_storage;
  __shared__ uint32_t first_unvisited;
  __shared__ uint32_t warp_last[BlockSize / 32];

  const uint32_t qid      = blockIdx.x;
  const uint32_t buf_size = beam_width + 64;

  extern __shared__ __align__(16) uint8_t jasper_smem[];
  auto* buf   = reinterpret_cast<entry_t*>(jasper_smem);
  auto* count = reinterpret_cast<uint32_t*>(buf + buf_size);
  auto q_addr = (reinterpret_cast<uintptr_t>(count + 1) + 15) & ~uintptr_t{15};
  auto* query = reinterpret_cast<half*>(q_addr);

  if (queries != nullptr) {
    const half* q = queries + static_cast<int64_t>(qid) * query_ld;
    for (uint32_t i = threadIdx.x; i < g.padded_dim; i += BlockSize) {
      query[i] = i < query_dim ? q[i] : __float2half(0.0f);
    }
  } else {
    const half* q = g.vector(range_start + qid);
    for (uint32_t i = threadIdx.x; i < g.padded_dim; i += BlockSize) {
      query[i] = q[i];
    }
  }
  for (uint32_t i = threadIdx.x; i < buf_size; i += BlockSize) {
    buf[i] = empty_entry();
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    buf[0]   = set_index(empty_entry(), medoid);
    count[0] = 1;
  }
  __syncthreads();
  populate_distances<Metric, TileSize>(query, g, buf, count, 0);

  uint32_t n_visited = 0;
  for (uint32_t iter = 0; iter < max_iterations; iter++) {
    const uint32_t pos =
      choose_new_frontier<BlockSize, MaxSearchWidth>(buf, count, &first_unvisited);
    if (pos == kInvalid) { break; }  // converged
    const entry_t frontier = buf[pos];
    __syncthreads();
    if (threadIdx.x == 0) {
      buf[pos] = set_visited(frontier);
      if (visited != nullptr) {
        visited[static_cast<size_t>(qid) * max_visited + n_visited] =
          candidate{get_index(frontier), get_distance(frontier)};
      }
    }
    __syncthreads();
    n_visited++;
    if (visited != nullptr && n_visited == max_visited) { break; }

    const uint32_t offset = count[0];
    add_frontier_neighbors(g, buf, count, get_index(frontier));
    populate_distances<Metric, TileSize>(query, g, buf, count, offset);
    sort_entries<BlockSize, MaxSearchWidth, BlockMergeSortT>(buf, count, temp_storage.sort);
    dedup_entries<BlockSize, MaxSearchWidth, BlockScanT>(buf, count, warp_last, temp_storage.scan);
    clip_entries(count, beam_width);
  }

  if (threadIdx.x == 0) {
    if (visited_counts != nullptr) { visited_counts[qid] = n_visited; }
    if (out_neighbors != nullptr) {
      constexpr bool kIp = Metric == cuvs::distance::DistanceType::InnerProduct;
      const uint32_t n   = count[0];
      uint32_t out       = 0;
      uint32_t* out_n    = out_neighbors + static_cast<size_t>(qid) * k;
      float* out_d       = out_distances + static_cast<size_t>(qid) * k;
      for (uint32_t i = 0; i < n && out < k; i++) {
        const uint32_t slot = get_index(buf[i]);
        if (slot >= g.n_slots || g.is_deleted(slot)) { continue; }
        const uint32_t id = g.slot_ids[slot];
        if (!filter(qid, id)) { continue; }
        const float d = get_distance(buf[i]);
        out_n[out]    = id;
        out_d[out]    = kIp ? -d : d;
        out++;
      }
      for (; out < k; out++) {
        out_n[out] = kInvalid;
        out_d[out] = kIp ? std::numeric_limits<float>::lowest() : std::numeric_limits<float>::max();
      }
    }
  }
}

/** Fill every result with the "not found" sentinel. Used when the index is empty. */
RAFT_KERNEL fill_empty_results_kernel(uint32_t* neighbors, float* distances, size_t n, float worst)
{
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    neighbors[i] = kInvalid;
    distances[i] = worst;
  }
}

inline constexpr uint32_t kSearchBlockSize = 64;
inline constexpr uint32_t kSearchTileSize  = 4;
inline constexpr uint32_t kMaxBeamWidth    = 2048 - 64 - 1;

inline auto beam_search_smem_bytes(uint32_t beam_width, uint32_t pdim) -> size_t
{
  size_t bytes = sizeof(entry_t) * (beam_width + 64) + sizeof(uint32_t);
  bytes        = (bytes + 15) & ~size_t{15};
  return bytes + sizeof(half) * pdim;
}

/** Arguments of one beam search launch; the defaults describe search mode with no outputs. */
struct beam_search_args {
  const half* queries      = nullptr;
  int64_t query_ld         = 0;
  uint32_t query_dim       = 0;
  uint32_t range_start     = 0;
  uint32_t n_queries       = 0;
  uint32_t medoid          = 0;
  uint32_t beam_width      = 64;
  uint32_t max_iterations  = kInvalid;
  candidate* visited       = nullptr;
  uint32_t* visited_counts = nullptr;
  uint32_t max_visited     = 0;
  uint32_t k               = 0;
  uint32_t* out_neighbors  = nullptr;
  float* out_distances     = nullptr;
};

template <uint32_t MaxSearchWidth, cuvs::distance::DistanceType Metric, typename FilterT>
void launch_beam_search_width(const graph_view& g,
                              const beam_search_args& a,
                              FilterT filter,
                              cudaStream_t stream)
{
  auto kernel =
    beam_search_kernel<kSearchBlockSize, MaxSearchWidth, kSearchTileSize, Metric, FilterT>;
  const size_t smem = beam_search_smem_bytes(a.beam_width, g.padded_dim);
  // The dynamic limit is shared with the kernel's static shared memory (the sort storage), so
  // always opt in, and check the total against the device's opt-in maximum.
  cudaFuncAttributes attrs{};
  RAFT_CUDA_TRY(cudaFuncGetAttributes(&attrs, kernel));
  int device    = 0;
  int max_optin = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  RAFT_CUDA_TRY(
    cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
  RAFT_EXPECTS(smem + attrs.sharedSizeBytes <= static_cast<size_t>(max_optin),
               "Jasper: beam_width %u with dim padded to %u needs %zu bytes of shared memory, "
               "more than the device supports (%d); reduce beam_width",
               a.beam_width,
               g.padded_dim,
               smem + attrs.sharedSizeBytes,
               max_optin);
  RAFT_CUDA_TRY(cudaFuncSetAttribute(
    kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  kernel<<<a.n_queries, kSearchBlockSize, smem, stream>>>(g,
                                                          a.queries,
                                                          a.query_ld,
                                                          a.query_dim,
                                                          a.range_start,
                                                          a.medoid,
                                                          a.beam_width,
                                                          a.max_iterations,
                                                          a.visited,
                                                          a.visited_counts,
                                                          a.max_visited,
                                                          a.k,
                                                          a.out_neighbors,
                                                          a.out_distances,
                                                          filter);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** Launch the beam search with the smallest shared buffer that fits `beam_width + 64`. */
template <cuvs::distance::DistanceType Metric, typename FilterT>
void launch_beam_search(const graph_view& g,
                        const beam_search_args& a,
                        FilterT filter,
                        cudaStream_t stream)
{
  if (a.n_queries == 0) { return; }
  RAFT_EXPECTS(g.graph_degree <= 64, "Jasper beam search requires graph_degree <= 64");
  const uint32_t width = a.beam_width + 64;
  if (width <= 128) {
    launch_beam_search_width<128, Metric>(g, a, filter, stream);
  } else if (width <= 256) {
    launch_beam_search_width<256, Metric>(g, a, filter, stream);
  } else if (width <= 512) {
    launch_beam_search_width<512, Metric>(g, a, filter, stream);
  } else if (width <= 1024) {
    launch_beam_search_width<1024, Metric>(g, a, filter, stream);
  } else {
    RAFT_EXPECTS(width < 2048, "Jasper: beam_width must be at most %u", kMaxBeamWidth);
    launch_beam_search_width<2048, Metric>(g, a, filter, stream);
  }
}

template <typename IndexT>
void search(raft::resources const& res,
            const cuvs::neighbors::jasper::search_params& params,
            const IndexT& idx,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("jasper::search");
  cudaStream_t stream     = raft::resource::get_cuda_stream(res).get();
  const auto metric       = idx.metric();
  const int64_t n_queries = queries.extent(0);
  const int64_t k         = neighbors.extent(1);

  RAFT_EXPECTS(queries.extent(1) == idx.dim(),
               "Jasper search: queries have %ld columns but the index has dim %u",
               static_cast<long>(queries.extent(1)),
               idx.dim());
  RAFT_EXPECTS(neighbors.extent(0) == n_queries && distances.extent(0) == n_queries,
               "Jasper search: neighbors and distances must have one row per query");
  RAFT_EXPECTS(distances.extent(1) == k, "Jasper search: neighbors and distances shapes differ");
  RAFT_EXPECTS(k >= 1, "Jasper search: k must be at least 1");
  RAFT_EXPECTS(static_cast<int64_t>(params.beam_width) >= k,
               "Jasper search: beam_width (%u) must be at least k (%ld)",
               params.beam_width,
               static_cast<long>(k));
  RAFT_EXPECTS(params.beam_width <= kMaxBeamWidth,
               "Jasper search: beam_width must be at most %u",
               kMaxBeamWidth);
  RAFT_EXPECTS(n_queries <= std::numeric_limits<int32_t>::max(),
               "Jasper search: too many queries in one call");
  if (n_queries == 0) { return; }

  if (idx.n_slots() == 0) {
    const float worst    = metric == cuvs::distance::DistanceType::InnerProduct
                             ? std::numeric_limits<float>::lowest()
                             : std::numeric_limits<float>::max();
    const size_t n       = static_cast<size_t>(n_queries) * k;
    constexpr int kBlock = 256;
    fill_empty_results_kernel<<<static_cast<uint32_t>(raft::ceildiv<size_t>(n, kBlock)),
                                kBlock,
                                0,
                                stream>>>(
      neighbors.data_handle(), distances.data_handle(), n, worst);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    return;
  }

  beam_search_args args;
  args.queries        = queries.data_handle();
  args.query_ld       = queries.extent(1);
  args.query_dim      = idx.dim();
  args.n_queries      = static_cast<uint32_t>(n_queries);
  args.medoid         = idx.medoid();
  args.beam_width     = params.beam_width;
  args.max_iterations = params.max_iterations == 0 ? kInvalid : params.max_iterations;
  args.k              = static_cast<uint32_t>(k);
  args.out_neighbors  = neighbors.data_handle();
  args.out_distances  = distances.data_handle();

  const graph_view g = make_graph_view(idx);
  using cuvs::neighbors::filtering::FilterType;
  dispatch_metric(metric, [&](auto metric_c) {
    constexpr auto kMetric = decltype(metric_c)::value;
    switch (sample_filter.get_filter_type()) {
      case FilterType::None: launch_beam_search<kMetric>(g, args, no_filter{}, stream); break;
      case FilterType::Bitset: {
        const auto& bitset =
          dynamic_cast<const cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>&>(
            sample_filter);
        auto view = bitset.view();
        RAFT_EXPECTS(view.size() >= static_cast<int64_t>(idx.next_id()),
                     "Jasper search: the bitset filter must cover stable IDs [0, next_id())");
        launch_beam_search<kMetric>(g, args, bitset_allow_filter{view.data(), view.size()}, stream);
        break;
      }
      default: RAFT_FAIL("Jasper search supports only none_sample_filter and bitset_filter");
    }
  });
}

}  // namespace cuvs::neighbors::jasper::detail
