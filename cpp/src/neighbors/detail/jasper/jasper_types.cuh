/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Portions of the kernels under this directory are adapted from Jasper
 * (https://github.com/saltsystemslab/Jasper), Copyright (c) 2026, SALT Systems Lab,
 * BSD 3-Clause License.
 */

#pragma once

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/jasper.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_dev_essentials.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

namespace cuvs::neighbors::jasper::detail {

namespace cg = cooperative_groups;

/** Marks an empty neighbor entry and an unassigned stable ID. Also the cuco empty-key sentinel. */
inline constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();
/** Reserved as the cuco erased-key sentinel, so it is never assigned as a stable ID. */
inline constexpr uint32_t kReservedId = kInvalid - 1;
/** Number of assignable stable IDs: every uint32_t except the two sentinels. */
inline constexpr uint64_t kMaxIds = uint64_t{kReservedId};
/**
 * Beam-search entries pack the slot into 31 bits and use 0x7FFFFFFF as their empty marker, so
 * slots must stay below that.
 */
inline constexpr uint32_t kEntryInvalid = 0x7FFFFFFFu;
inline constexpr uint64_t kMaxSlots     = uint64_t{kEntryInvalid};

/** Vectors are stored with rows padded to 16 bytes so distances can use 128-bit loads. */
inline constexpr uint32_t kRowAlignElems = 16 / sizeof(half);

inline constexpr auto padded_dim(uint32_t dim) -> uint32_t
{
  return raft::round_up_safe<uint32_t>(dim, kRowAlignElems);
}

inline constexpr auto tombstone_words(int64_t n_slots) -> int64_t
{
  return raft::ceildiv<int64_t>(n_slots, 32);
}

/** Gives the detail layer access to the index's private storage. */
struct index_access {
  template <typename I>
  static auto& dataset(I& i)
  {
    return i.dataset_;
  }
  template <typename I>
  static auto& graph(I& i)
  {
    return i.graph_;
  }
  template <typename I>
  static auto& graph_dists(I& i)
  {
    return i.graph_dists_;
  }
  template <typename I>
  static auto& degrees(I& i)
  {
    return i.degrees_;
  }
  template <typename I>
  static auto& slot_ids(I& i)
  {
    return i.slot_ids_;
  }
  template <typename I>
  static auto& tombstones(I& i)
  {
    return i.tombstones_;
  }
  template <typename I>
  static auto& metric(I& i)
  {
    return i.metric_;
  }
  template <typename I>
  static auto& dim(I& i)
  {
    return i.dim_;
  }
  template <typename I>
  static auto& graph_degree(I& i)
  {
    return i.graph_degree_;
  }
  template <typename I>
  static auto& n_slots(I& i)
  {
    return i.n_slots_;
  }
  template <typename I>
  static auto& n_deleted(I& i)
  {
    return i.n_deleted_;
  }
  template <typename I>
  static auto& next_id(I& i)
  {
    return i.next_id_;
  }
  template <typename I>
  static auto& medoid(I& i)
  {
    return i.medoid_;
  }
};

/** A candidate neighbor: slot and distance. Used for visited lists and prune candidates. */
struct candidate {
  uint32_t id;
  float dist;
};

struct candidate_less {
  __device__ __forceinline__ auto operator()(const candidate& a, const candidate& b) const -> bool
  {
    if (a.dist != b.dist) { return a.dist < b.dist; }
    return a.id < b.id;
  }
};

__device__ __forceinline__ auto invalid_candidate() -> candidate
{
  return candidate{kInvalid, std::numeric_limits<float>::max()};
}

/**
 * Non-owning device view of the index storage, passed by value to kernels.
 *
 * The graph stores slots. `degrees[s]` entries of row `s` are valid; the rest are `kInvalid`.
 */
struct graph_view {
  half* dataset;
  uint32_t* edges;
  uint16_t* edge_dists;
  uint8_t* degrees;
  uint32_t* slot_ids;
  uint32_t* tombstones;
  uint32_t padded_dim;
  uint32_t graph_degree;
  uint32_t n_slots;

  __device__ __forceinline__ auto vector(uint32_t s) const -> half*
  {
    return dataset + static_cast<size_t>(s) * padded_dim;
  }
  __device__ __forceinline__ auto edges_of(uint32_t s) const -> uint32_t*
  {
    return edges + static_cast<size_t>(s) * graph_degree;
  }
  __device__ __forceinline__ auto degree(uint32_t s) const -> uint32_t { return degrees[s]; }
  __device__ __forceinline__ auto edge_dist(uint32_t s, uint32_t j) const -> float
  {
    return __bfloat162float(
      __ushort_as_bfloat16(edge_dists[static_cast<size_t>(s) * graph_degree + j]));
  }
  __device__ __forceinline__ void set_edge(uint32_t s, uint32_t j, uint32_t nb, float d) const
  {
    edges[static_cast<size_t>(s) * graph_degree + j] = nb;
    edge_dists[static_cast<size_t>(s) * graph_degree + j] =
      __bfloat16_as_ushort(__float2bfloat16(d));
  }
  __device__ __forceinline__ void clear_edge(uint32_t s, uint32_t j) const
  {
    edges[static_cast<size_t>(s) * graph_degree + j] = kInvalid;
  }
  __device__ __forceinline__ void set_degree(uint32_t s, uint32_t d) const
  {
    degrees[s] = static_cast<uint8_t>(d);
  }
  __device__ __forceinline__ auto is_deleted(uint32_t s) const -> bool
  {
    return (tombstones[s >> 5] >> (s & 31u)) & 1u;
  }
};

template <typename IndexT>
auto make_graph_view(IndexT& idx) -> graph_view
{
  using A = index_access;
  return graph_view{const_cast<half*>(A::dataset(idx).data_handle()),
                    const_cast<uint32_t*>(A::graph(idx).data_handle()),
                    const_cast<uint16_t*>(A::graph_dists(idx).data_handle()),
                    const_cast<uint8_t*>(A::degrees(idx).data_handle()),
                    const_cast<uint32_t*>(A::slot_ids(idx).data_handle()),
                    const_cast<uint32_t*>(A::tombstones(idx).data_handle()),
                    static_cast<uint32_t>(A::dataset(idx).extent(1)),
                    A::graph_degree(idx),
                    static_cast<uint32_t>(A::n_slots(idx))};
}

// ---------------------------------------------------------------------------------------------
// Distances. Ported from jasper/distance/distance.cuh. Both operands are padded rows (the padding
// is zero), and `dim` is the padded dimension. Smaller is closer for both metrics: inner product
// is negated here and negated back when search writes its output.
// ---------------------------------------------------------------------------------------------

template <uint32_t TileSize, typename TileT>
__device__ __forceinline__ auto l2_distance(const half* a, const half* b, uint32_t dim, TileT& tile)
  -> float
{
  constexpr uint32_t kLoadsPerRound = 2;
  constexpr uint32_t kElemsPerLoad  = 16 / sizeof(half);
  const auto* l_ptr                 = reinterpret_cast<const uint4*>(a);
  const auto* r_ptr                 = reinterpret_cast<const uint4*>(b);
  const uint32_t total_loads        = dim / kElemsPerLoad;
  const uint32_t rounds =
    (total_loads + kLoadsPerRound * TileSize - 1) / (kLoadsPerRound * TileSize);

  float local_sum = 0.0f;
  uint4 l_data[kLoadsPerRound];
  uint4 r_data[kLoadsPerRound];
  for (uint32_t i = 0; i < rounds; i++) {
#pragma unroll
    for (uint32_t j = 0; j < kLoadsPerRound; j++) {
      uint32_t index = tile.thread_rank() + j * TileSize + i * TileSize * kLoadsPerRound;
      if (index < total_loads) {
        l_data[j] = l_ptr[index];
        r_data[j] = r_ptr[index];
      }
    }
#pragma unroll
    for (uint32_t j = 0; j < kLoadsPerRound; j++) {
      uint32_t index = tile.thread_rank() + j * TileSize + i * TileSize * kLoadsPerRound;
      if (index < total_loads) {
        const half* l = reinterpret_cast<const half*>(&l_data[j]);
        const half* r = reinterpret_cast<const half*>(&r_data[j]);
#pragma unroll
        for (uint32_t e = 0; e < kElemsPerLoad; e++) {
          float diff = __half2float(l[e]) - __half2float(r[e]);
          local_sum += diff * diff;
        }
      }
    }
  }
  return cg::reduce(tile, local_sum, cg::plus<float>());
}

template <uint32_t TileSize, typename TileT>
__device__ __forceinline__ auto negated_inner_product(const half* a,
                                                      const half* b,
                                                      uint32_t dim,
                                                      TileT& tile) -> float
{
  float sum = 0.0f;
  for (uint32_t i = tile.thread_rank(); i < dim; i += TileSize) {
    sum += __half2float(a[i]) * __half2float(b[i]);
  }
  return -cg::reduce(tile, sum, cg::plus<float>());
}

template <cuvs::distance::DistanceType Metric, uint32_t TileSize, typename TileT>
__device__ __forceinline__ auto compute_distance(const half* a,
                                                 const half* b,
                                                 uint32_t dim,
                                                 TileT& tile) -> float
{
  if constexpr (Metric == cuvs::distance::DistanceType::InnerProduct) {
    return negated_inner_product<TileSize>(a, b, dim, tile);
  } else {
    static_assert(Metric == cuvs::distance::DistanceType::L2Expanded);
    return l2_distance<TileSize>(a, b, dim, tile);
  }
}

/** Call `f` with the metric as a compile-time constant. */
template <typename F>
void dispatch_metric(cuvs::distance::DistanceType metric, F&& f)
{
  switch (metric) {
    case cuvs::distance::DistanceType::L2Expanded:
      f(std::integral_constant<cuvs::distance::DistanceType,
                               cuvs::distance::DistanceType::L2Expanded>{});
      break;
    case cuvs::distance::DistanceType::InnerProduct:
      f(std::integral_constant<cuvs::distance::DistanceType,
                               cuvs::distance::DistanceType::InnerProduct>{});
      break;
    default: RAFT_FAIL("Jasper supports only the L2Expanded and InnerProduct metrics");
  }
}

// ---------------------------------------------------------------------------------------------
// Storage management.
// ---------------------------------------------------------------------------------------------

/** Clear the tombstone bits of slots `[begin, end)`. One thread per 32-bit word. */
RAFT_KERNEL clear_tombstone_range_kernel(uint32_t* words, int64_t begin, int64_t end)
{
  const int64_t w = begin / 32 + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (w * 32 >= end) { return; }
  const int64_t lo        = std::max<int64_t>(begin, w * 32) - w * 32;     // in [0, 32)
  const int64_t hi        = std::min<int64_t>(end, w * 32 + 32) - w * 32;  // in (0, 32]
  const uint32_t upto_hi  = hi == 32 ? ~0u : ((1u << hi) - 1u);
  const uint32_t below_lo = (1u << lo) - 1u;
  const uint32_t mask     = upto_hi & ~below_lo;  // bits [lo, hi)
  words[w] &= ~mask;
}

/**
 * Reset slots `[begin, end)` to the empty state: no edges, not removed, no stable ID. Vector rows
 * are zeroed so the padding columns stay zero.
 */
template <typename IndexT>
void reset_slots(raft::resources const& res, IndexT& idx, int64_t begin, int64_t end)
{
  if (end <= begin) { return; }
  using A             = index_access;
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  const int64_t n     = end - begin;
  const auto pdim     = A::dataset(idx).extent(1);
  const auto deg      = A::graph(idx).extent(1);
  RAFT_CUDA_TRY(cudaMemsetAsync(
    A::dataset(idx).data_handle() + begin * pdim, 0, sizeof(half) * n * pdim, stream));
  RAFT_CUDA_TRY(cudaMemsetAsync(
    A::graph(idx).data_handle() + begin * deg, 0xFF, sizeof(uint32_t) * n * deg, stream));
  RAFT_CUDA_TRY(cudaMemsetAsync(
    A::graph_dists(idx).data_handle() + begin * deg, 0, sizeof(uint16_t) * n * deg, stream));
  RAFT_CUDA_TRY(
    cudaMemsetAsync(A::degrees(idx).data_handle() + begin, 0, sizeof(uint8_t) * n, stream));
  RAFT_CUDA_TRY(
    cudaMemsetAsync(A::slot_ids(idx).data_handle() + begin, 0xFF, sizeof(uint32_t) * n, stream));
  const int64_t n_words = tombstone_words(end) - begin / 32;
  constexpr int kBlock  = 256;
  clear_tombstone_range_kernel<<<static_cast<uint32_t>(raft::ceildiv<int64_t>(n_words, kBlock)),
                                 kBlock,
                                 0,
                                 stream>>>(A::tombstones(idx).data_handle(), begin, end);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/**
 * Reallocate the index storage to hold `new_capacity` slots, keeping the first `n_slots()`.
 * New slots are reset to the empty state.
 *
 * Invariant relied on here and elsewhere: tombstone bits of slots at or above `n_slots()` are
 * zero.
 */
template <typename IndexT>
void resize_storage(raft::resources const& res, IndexT& idx, int64_t new_capacity)
{
  using A             = index_access;
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  const int64_t n     = A::n_slots(idx);
  const auto pdim     = static_cast<int64_t>(padded_dim(A::dim(idx)));
  const auto deg      = static_cast<int64_t>(A::graph_degree(idx));
  RAFT_EXPECTS(new_capacity >= n, "Jasper: cannot shrink storage below the occupied slots");
  RAFT_EXPECTS(static_cast<uint64_t>(new_capacity) <= kMaxSlots,
               "Jasper: an index holds at most 2^31 - 1 slots");

  auto dataset     = raft::make_device_matrix<half, int64_t>(res, new_capacity, pdim);
  auto graph       = raft::make_device_matrix<uint32_t, int64_t>(res, new_capacity, deg);
  auto graph_dists = raft::make_device_matrix<uint16_t, int64_t>(res, new_capacity, deg);
  auto degrees     = raft::make_device_vector<uint8_t, int64_t>(res, new_capacity);
  auto slot_ids    = raft::make_device_vector<uint32_t, int64_t>(res, new_capacity);
  auto tombstones = raft::make_device_vector<uint32_t, int64_t>(res, tombstone_words(new_capacity));

  const int64_t n_words = tombstone_words(n);
  if (n > 0) {
    raft::copy(dataset.data_handle(), A::dataset(idx).data_handle(), n * pdim, stream);
    raft::copy(graph.data_handle(), A::graph(idx).data_handle(), n * deg, stream);
    raft::copy(graph_dists.data_handle(), A::graph_dists(idx).data_handle(), n * deg, stream);
    raft::copy(degrees.data_handle(), A::degrees(idx).data_handle(), n, stream);
    raft::copy(slot_ids.data_handle(), A::slot_ids(idx).data_handle(), n, stream);
    raft::copy(tombstones.data_handle(), A::tombstones(idx).data_handle(), n_words, stream);
  }
  if (tombstones.extent(0) > n_words) {
    RAFT_CUDA_TRY(cudaMemsetAsync(tombstones.data_handle() + n_words,
                                  0,
                                  sizeof(uint32_t) * (tombstones.extent(0) - n_words),
                                  stream));
  }

  A::dataset(idx)     = std::move(dataset);
  A::graph(idx)       = std::move(graph);
  A::graph_dists(idx) = std::move(graph_dists);
  A::degrees(idx)     = std::move(degrees);
  A::slot_ids(idx)    = std::move(slot_ids);
  A::tombstones(idx)  = std::move(tombstones);

  reset_slots(res, idx, n, new_capacity);
}

}  // namespace cuvs::neighbors::jasper::detail
