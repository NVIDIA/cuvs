/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * The deletion kernels below are adapted from Jasper's jasper/index/{deletion,graph_ops}.cuh
 * (https://github.com/saltsystemslab/Jasper), Copyright (c) 2026, SALT Systems Lab,
 * BSD 3-Clause License. Jasper's WarpSpeed-backed stable-ID map is replaced by a transient
 * cuco::static_map sized to the batch.
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "jasper_build.cuh"
#include "jasper_types.cuh"

#include <cuvs/neighbors/jasper.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>
#include <rmm/mr/polymorphic_allocator.hpp>

#include <cuco/static_map.cuh>
#include <cuda/std/functional>
#include <cuda/stream_ref>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/find.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/sequence.h>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::jasper::detail {

// ---------------------------------------------------------------------------------------------
// remove
// ---------------------------------------------------------------------------------------------

using id_pair_t        = cuco::pair<uint32_t, uint32_t>;
using id_map_allocator = rmm::mr::polymorphic_allocator<id_pair_t>;
/** Stable ID -> position in the batch being removed. Built per call, sized to the batch. */
using id_map_t = cuco::static_map<uint32_t,
                                  uint32_t,
                                  cuco::extent<std::size_t>,
                                  cuda::thread_scope_device,
                                  cuda::std::equal_to<uint32_t>,
                                  cuco::linear_probing<1, cuco::default_hash_function<uint32_t>>,
                                  id_map_allocator,
                                  cuco::storage<1>>;

struct make_id_pair {
  const uint32_t* ids;
  __host__ __device__ auto operator()(uint32_t i) const -> id_pair_t { return {ids[i], i}; }
};

struct id_at_least {
  uint32_t bound;
  __host__ __device__ auto operator()(uint32_t id) const -> bool { return id >= bound; }
};

/** True for batch positions whose slot is unknown or already removed. */
struct slot_not_live {
  const uint32_t* slots;
  const uint32_t* tombstones;
  __device__ auto operator()(uint32_t i) const -> bool
  {
    const uint32_t s = slots[i];
    return s == kInvalid || ((tombstones[s >> 5] >> (s & 31u)) & 1u);
  }
};

struct slot_is_live {
  const uint32_t* tombstones;
  __device__ auto operator()(uint32_t s) const -> bool
  {
    return !((tombstones[s >> 5] >> (s & 31u)) & 1u);
  }
};

struct slot_is_deleted {
  const uint32_t* tombstones;
  __device__ auto operator()(uint32_t s) const -> bool
  {
    return (tombstones[s >> 5] >> (s & 31u)) & 1u;
  }
};

/** slots[found[s]] = s for every slot whose stable ID is in the batch. */
RAFT_KERNEL scatter_found_slots_kernel(const uint32_t* found, uint32_t n_slots, uint32_t* slots)
{
  const uint32_t s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= n_slots) { return; }
  const uint32_t pos = found[s];
  if (pos != kInvalid) { slots[pos] = s; }
}

RAFT_KERNEL mark_deleted_kernel(uint32_t* tombstones, const uint32_t* slots, uint32_t n)
{
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) { return; }
  const uint32_t s = slots[i];
  atomicOr(&tombstones[s >> 5], 1u << (s & 31u));
}

/** Write the first live neighbor of `v`, or kInvalid. Single thread. */
RAFT_KERNEL first_live_neighbor_kernel(graph_view g, uint32_t v, uint32_t* out)
{
  uint32_t result        = kInvalid;
  const uint32_t* edges  = g.edges_of(v);
  const uint32_t n_edges = g.degree(v);
  for (uint32_t j = 0; j < n_edges; j++) {
    const uint32_t nb = edges[j];
    if (nb < g.n_slots && !g.is_deleted(nb)) {
      result = nb;
      break;
    }
  }
  *out = result;
}

/** If the entry point was removed, move it to a live neighbor, or else to any live slot. */
template <typename IndexT>
void update_medoid_if_deleted(raft::resources const& res, IndexT& idx)
{
  using A             = index_access;
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  const auto medoid   = A::medoid(idx);
  const auto n        = static_cast<uint32_t>(A::n_slots(idx));
  if (n == 0 || idx.size() == 0) { return; }

  uint32_t word = 0;
  raft::copy(&word, A::tombstones(idx).data_handle() + (medoid >> 5), 1, stream);
  raft::resource::sync_stream(res);
  if (((word >> (medoid & 31u)) & 1u) == 0) { return; }

  rmm::device_scalar<uint32_t> d_nb(stream, raft::resource::get_workspace_resource_ref(res));
  first_live_neighbor_kernel<<<1, 1, 0, stream>>>(make_graph_view(idx), medoid, d_nb.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  uint32_t new_medoid = d_nb.value(stream);
  if (new_medoid == kInvalid) {
    auto policy = rmm::exec_policy_nosync(stream, raft::resource::get_workspace_resource_ref(res));
    auto it     = thrust::find_if(policy,
                              thrust::counting_iterator<uint32_t>(0),
                              thrust::counting_iterator<uint32_t>(n),
                              slot_is_live{A::tombstones(idx).data_handle()});
    new_medoid  = *it;
  }
  A::medoid(idx) = new_medoid;
}

template <typename IndexT>
void remove(raft::resources const& res,
            raft::device_vector_view<const uint32_t, int64_t> ids,
            IndexT& idx)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("jasper::remove");
  using A           = index_access;
  const int64_t n64 = ids.extent(0);
  if (n64 == 0) { return; }
  RAFT_EXPECTS(n64 <= static_cast<int64_t>(idx.size()),
               "Jasper remove: more IDs than live vectors");
  const auto n          = static_cast<uint32_t>(n64);
  const auto n_slots    = static_cast<uint32_t>(A::n_slots(idx));
  cudaStream_t stream   = raft::resource::get_cuda_stream(res).get();
  auto ws_mr            = raft::resource::get_workspace_resource_ref(res);
  auto policy           = rmm::exec_policy_nosync(stream, ws_mr);
  const uint32_t* d_ids = ids.data_handle();

  // 1. Every ID must have been assigned. This also rules out the cuco sentinels.
  const auto n_unknown = thrust::count_if(policy, d_ids, d_ids + n, id_at_least{A::next_id(idx)});
  RAFT_EXPECTS(n_unknown == 0, "Jasper remove: %ld IDs were never assigned", long(n_unknown));

  // 2. Map each ID to its position in the batch; the insert count reveals duplicates.
  // Capacity 2n keeps the load factor at 0.5.
  id_map_t map{std::size_t{2} * n,
               cuco::empty_key<uint32_t>{kInvalid},
               cuco::empty_value<uint32_t>{kInvalid},
               {},
               {},
               {},
               {},
               id_map_allocator{ws_mr},
               cuda::stream_ref{stream}};
  auto pairs =
    thrust::make_transform_iterator(thrust::counting_iterator<uint32_t>(0), make_id_pair{d_ids});
  const auto n_unique = map.insert(pairs, pairs + n, cuda::stream_ref{stream});
  RAFT_EXPECTS(n_unique == n, "Jasper remove: the IDs contain duplicates");

  // 3. Translate IDs to slots. Until a compact reclaims slots, the ID of every vector is its slot.
  rmm::device_uvector<uint32_t> slots(n, stream, ws_mr);
  if (A::next_id(idx) == n_slots) {
    thrust::copy(policy, d_ids, d_ids + n, slots.begin());
  } else {
    thrust::fill(policy, slots.begin(), slots.end(), kInvalid);
    rmm::device_uvector<uint32_t> found(n_slots, stream, ws_mr);
    map.find(A::slot_ids(idx).data_handle(),
             A::slot_ids(idx).data_handle() + n_slots,
             found.begin(),
             cuda::stream_ref{stream});
    constexpr uint32_t kBlock = 256;
    scatter_found_slots_kernel<<<raft::ceildiv(n_slots, kBlock), kBlock, 0, stream>>>(
      found.data(), n_slots, slots.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }

  // 4. Every slot must be live. Nothing has been modified yet, so failing here is safe.
  const auto n_dead =
    thrust::count_if(policy,
                     thrust::counting_iterator<uint32_t>(0),
                     thrust::counting_iterator<uint32_t>(n),
                     slot_not_live{slots.data(), A::tombstones(idx).data_handle()});
  RAFT_EXPECTS(n_dead == 0,
               "Jasper remove: %ld IDs are not live (already removed, or compacted away)",
               static_cast<long>(n_dead));

  // 5. Tombstone the slots.
  constexpr uint32_t kBlock = 256;
  mark_deleted_kernel<<<raft::ceildiv(n, kBlock), kBlock, 0, stream>>>(
    A::tombstones(idx).data_handle(), slots.data(), n);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  A::n_deleted(idx) += n;

  update_medoid_if_deleted(res, idx);
}

// ---------------------------------------------------------------------------------------------
// consolidate
// ---------------------------------------------------------------------------------------------

/**
 * Count repair edges for live sources in `[n_min, n_max)`: for every live `v` with a removed
 * neighbor `d`, every live neighbor `m != v` of `d` is a candidate edge `v -> m`.
 */
RAFT_KERNEL count_repair_edges_kernel(graph_view g,
                                      uint32_t n_min,
                                      uint32_t n_max,
                                      unsigned long long* total)
{
  const uint32_t v = n_min + blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n_max || g.is_deleted(v)) { return; }
  unsigned long long count = 0;
  const uint32_t* v_edges  = g.edges_of(v);
  const uint32_t v_deg     = g.degree(v);
  for (uint32_t j = 0; j < v_deg; j++) {
    const uint32_t d = v_edges[j];
    if (d >= g.n_slots || !g.is_deleted(d)) { continue; }
    const uint32_t* d_edges = g.edges_of(d);
    const uint32_t d_deg    = g.degree(d);
    for (uint32_t k = 0; k < d_deg; k++) {
      const uint32_t m = d_edges[k];
      if (m < g.n_slots && m != v && !g.is_deleted(m)) { count++; }
    }
  }
  if (count > 0) { atomicAdd(total, count); }
}

/** Write the repair edges counted above, as `v << 32 | m` keys. */
RAFT_KERNEL fill_repair_edges_kernel(
  graph_view g, uint32_t n_min, uint32_t n_max, edge_key_t* out, unsigned long long* cursor)
{
  const uint32_t v = n_min + blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n_max || g.is_deleted(v)) { return; }
  const uint32_t* v_edges = g.edges_of(v);
  const uint32_t v_deg    = g.degree(v);
  for (uint32_t j = 0; j < v_deg; j++) {
    const uint32_t d = v_edges[j];
    if (d >= g.n_slots || !g.is_deleted(d)) { continue; }
    const uint32_t* d_edges = g.edges_of(d);
    const uint32_t d_deg    = g.degree(d);
    for (uint32_t k = 0; k < d_deg; k++) {
      const uint32_t m = d_edges[k];
      if (m < g.n_slots && m != v && !g.is_deleted(m)) {
        const auto pos = atomicAdd(cursor, 1ull);
        out[pos]       = (static_cast<edge_key_t>(v) << 32) | m;
      }
    }
  }
}

/**
 * Drop removed neighbors from the edge lists of live sources in `[n_min, n_max)`, compacting in
 * place. Must run after `fill_repair_edges_kernel`, which reads those edges.
 */
RAFT_KERNEL drop_deleted_neighbors_kernel(graph_view g, uint32_t n_min, uint32_t n_max)
{
  const uint32_t v = n_min + blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n_max || g.is_deleted(v)) { return; }
  const uint32_t* edges  = g.edges_of(v);
  const uint32_t old_deg = g.degree(v);
  uint32_t new_deg       = 0;
  for (uint32_t j = 0; j < old_deg; j++) {
    const uint32_t nb = edges[j];
    if (nb < g.n_slots && !g.is_deleted(nb)) {
      // new_deg <= j, so this never overwrites an entry that is still to be read.
      g.set_edge(v, new_deg, nb, g.edge_dist(v, j));
      new_deg++;
    }
  }
  for (uint32_t j = new_deg; j < old_deg; j++) {
    g.clear_edge(v, j);
  }
  g.set_degree(v, new_deg);
}

/** Empty the edge lists of removed vectors. */
RAFT_KERNEL clear_deleted_edges_kernel(graph_view g)
{
  const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
  if (d >= g.n_slots || !g.is_deleted(d)) { return; }
  const uint32_t deg = g.degree(d);
  for (uint32_t j = 0; j < deg; j++) {
    g.clear_edge(d, j);
  }
  g.set_degree(d, 0);
}

template <typename IndexT>
void consolidate(raft::resources const& res,
                 const cuvs::neighbors::jasper::consolidate_params& params,
                 IndexT& idx)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("jasper::consolidate");
  RAFT_EXPECTS(params.alpha >= 1.0f, "Jasper consolidate: alpha must be at least 1.0");
  if (idx.n_deleted() == 0) { return; }

  cudaStream_t stream       = raft::resource::get_cuda_stream(res).get();
  auto ws_mr                = raft::resource::get_workspace_resource_ref(res);
  const graph_view g        = make_graph_view(idx);
  const uint32_t n          = g.n_slots;
  constexpr uint32_t kBlock = 256;
  const uint32_t grid_all   = raft::ceildiv(n, kBlock);

  dispatch_build_config(idx.graph_degree(), idx.metric(), [&](auto cfg) {
    using Cfg = decltype(cfg);
    rmm::device_scalar<unsigned long long> counter(stream, ws_mr);

    counter.set_value_to_zero_async(stream);
    count_repair_edges_kernel<<<grid_all, kBlock, 0, stream>>>(g, 0, n, counter.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    const uint64_t n_total = counter.value(stream);

    // Split the sources so that each chunk's edge list (8 bytes per edge, plus sort scratch)
    // stays modest; chunks also keep offsets within 32 bits.
    constexpr uint64_t kChunkEdges = uint64_t{1} << 26;
    const auto n_chunks =
      static_cast<uint32_t>(std::max<uint64_t>(1, raft::ceildiv(n_total, kChunkEdges)));
    const uint32_t stride = raft::ceildiv(n, n_chunks);

    for (uint32_t c = 0; c < n_chunks; c++) {
      const uint32_t n_min = c * stride;
      const uint32_t n_max = std::min(n, n_min + stride);
      if (n_min >= n_max) { break; }
      const uint32_t grid = raft::ceildiv(n_max - n_min, kBlock);

      uint64_t n_repair = n_total;
      if (n_chunks > 1) {
        counter.set_value_to_zero_async(stream);
        count_repair_edges_kernel<<<grid, kBlock, 0, stream>>>(g, n_min, n_max, counter.data());
        RAFT_CUDA_TRY(cudaPeekAtLastError());
        n_repair = counter.value(stream);
      }
      if (n_repair == 0) {
        drop_deleted_neighbors_kernel<<<grid, kBlock, 0, stream>>>(g, n_min, n_max);
        RAFT_CUDA_TRY(cudaPeekAtLastError());
        continue;
      }

      // Checked before the first change to this chunk's edge lists.
      RAFT_EXPECTS(n_repair < std::numeric_limits<uint32_t>::max(),
                   "Jasper consolidate: too many repair edges in one chunk");
      auto large_mr = raft::resource::get_large_workspace_resource_ref(res);
      rmm::device_uvector<edge_key_t> edges(n_repair, stream, large_mr);
      rmm::device_uvector<uint32_t> offsets(n_repair + 1, stream, large_mr);
      counter.set_value_to_zero_async(stream);
      fill_repair_edges_kernel<<<grid, kBlock, 0, stream>>>(
        g, n_min, n_max, edges.data(), counter.data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      // The sources' existing edges are merged into the prune below, so they must be clean.
      drop_deleted_neighbors_kernel<<<grid, kBlock, 0, stream>>>(g, n_min, n_max);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      merge_and_prune_edges<Cfg>(res, g, edges.data(), offsets.data(), n_repair, params.alpha);
    }

    clear_deleted_edges_kernel<<<grid_all, kBlock, 0, stream>>>(g);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  });
}

// ---------------------------------------------------------------------------------------------
// compact
// ---------------------------------------------------------------------------------------------

/**
 * Move each live vector above the live count into a hole below it: one thread per
 * (mover, hole) pair. Movers are at or above `n_live` and holes below it, so sources and
 * destinations never alias. Edges are copied as old slots and remapped afterwards.
 */
RAFT_KERNEL move_slots_kernel(
  graph_view g, const uint32_t* movers, const uint32_t* holes, uint32_t n_moves, uint32_t* mapping)
{
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_moves) { return; }
  const uint32_t src = movers[i];
  const uint32_t dst = holes[i];

  const uint32_t deg = g.degree(src);
  for (uint32_t j = 0; j < g.graph_degree; j++) {
    if (j < deg) {
      g.set_edge(dst, j, g.edges_of(src)[j], g.edge_dist(src, j));
    } else {
      g.clear_edge(dst, j);
    }
  }
  g.set_degree(dst, deg);

  const auto* s = reinterpret_cast<const uint4*>(g.vector(src));
  auto* d       = reinterpret_cast<uint4*>(g.vector(dst));
  for (uint32_t x = 0; x < g.padded_dim / kRowAlignElems; x++) {
    d[x] = s[x];
  }
  g.slot_ids[dst] = g.slot_ids[src];
  mapping[src]    = dst;
}

/** Rewrite every edge of the compacted slots `[0, n_live)` through `mapping`. */
RAFT_KERNEL remap_edges_kernel(graph_view g, const uint32_t* mapping, uint32_t n_live)
{
  const uint32_t v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= n_live) { return; }
  uint32_t* edges    = g.edges_of(v);
  const uint32_t deg = g.degree(v);
  for (uint32_t j = 0; j < deg; j++) {
    edges[j] = mapping[edges[j]];
  }
}

template <typename IndexT>
void compact(raft::resources const& res, IndexT& idx)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("jasper::compact");
  using A = index_access;
  if (idx.n_deleted() == 0) { return; }
  consolidate(res, cuvs::neighbors::jasper::consolidate_params{}, idx);

  cudaStream_t stream   = raft::resource::get_cuda_stream(res).get();
  auto ws_mr            = raft::resource::get_workspace_resource_ref(res);
  auto policy           = rmm::exec_policy_nosync(stream, ws_mr);
  const uint32_t n      = static_cast<uint32_t>(A::n_slots(idx));
  const uint32_t n_live = idx.size();
  const uint32_t* tomb  = A::tombstones(idx).data_handle();

  if (n_live > 0) {
    const uint32_t n_dead = n - n_live;
    rmm::device_uvector<uint32_t> holes(n_dead, stream, ws_mr);
    rmm::device_uvector<uint32_t> movers(n_dead, stream, ws_mr);
    auto holes_end     = thrust::copy_if(policy,
                                     thrust::counting_iterator<uint32_t>(0),
                                     thrust::counting_iterator<uint32_t>(n_live),
                                     holes.begin(),
                                     slot_is_deleted{tomb});
    auto movers_end    = thrust::copy_if(policy,
                                      thrust::counting_iterator<uint32_t>(n_live),
                                      thrust::counting_iterator<uint32_t>(n),
                                      movers.begin(),
                                      slot_is_live{tomb});
    const auto n_moves = static_cast<uint32_t>(holes_end - holes.begin());
    RAFT_EXPECTS(n_moves == static_cast<uint32_t>(movers_end - movers.begin()),
                 "Jasper compact: tombstone count is inconsistent with the deleted count");

    rmm::device_uvector<uint32_t> mapping(n, stream, ws_mr);
    thrust::sequence(policy, mapping.begin(), mapping.end());

    const graph_view g        = make_graph_view(idx);
    constexpr uint32_t kBlock = 256;
    if (n_moves > 0) {
      move_slots_kernel<<<raft::ceildiv(n_moves, kBlock), kBlock, 0, stream>>>(
        g, movers.data(), holes.data(), n_moves, mapping.data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    remap_edges_kernel<<<raft::ceildiv(n_live, kBlock), kBlock, 0, stream>>>(
      g, mapping.data(), n_live);
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    uint32_t new_medoid = 0;
    raft::copy(&new_medoid, mapping.data() + A::medoid(idx), 1, stream);
    raft::resource::sync_stream(res);
    A::medoid(idx) = new_medoid;

    // Every slot below n_live now holds a live vector.
    clear_tombstone_range_kernel<<<raft::ceildiv(tombstone_words(n_live), int64_t{kBlock}),
                                   kBlock,
                                   0,
                                   stream>>>(A::tombstones(idx).data_handle(), 0, n_live);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  } else {
    A::medoid(idx) = 0;
  }

  reset_slots(res, idx, n_live, n);
  A::n_slots(idx)   = n_live;
  A::n_deleted(idx) = 0;
}

}  // namespace cuvs::neighbors::jasper::detail
