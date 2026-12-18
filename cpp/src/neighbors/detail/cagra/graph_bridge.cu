/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "graph_core.cuh"
#include "graph_shared.cuh"

#include "../../../core/nvtx.hpp"
#include "../ann_utils.cuh"

#include <cuvs/neighbors/brute_force.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/matrix/init.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>
#include <chrono>
#include <limits>
#include <new>
#include <utility>
#include <vector>

namespace cuvs::neighbors::cagra::detail::graph {
namespace {

constexpr uint32_t kNoLink       = std::numeric_limits<uint32_t>::max();
constexpr uint32_t kPruneWarps   = 4;
constexpr uint32_t kProjectWarps = 4;
constexpr uint64_t kMaxSample    = helpers::kBridgeMaxSample;

/** Limits the number of selected links per sample */
constexpr uint32_t kMaxLinks = 256;

/** Candidate list length in samples of a median-sized component, to reach other components. */
constexpr uint64_t kCandidateCoverage = 8;

/**
 * Bounds of the candidate list length per sampled node.
 * The ratio kMaxCandidates / kCandidateCoverage (= 128) also defines
 * the approximate per-component sampling cap.
 */
constexpr uint64_t kMinCandidates = 128;
constexpr uint64_t kMaxCandidates = 1024;

/**
 * Maximum number of bridging passes. Higher values can increase the chance of full connectivity,
 * but can also increase the build time.
 */
constexpr int kMaxPasses = 3;

/** Maximum share of a row's existing edges that bridge links may replace in one pass. */
constexpr double kMaxRowShare = 0.5;

struct is_nonzero {
  __device__ auto operator()(uint32_t v) const -> bool { return v != 0; }
};

struct key_row {
  __host__ __device__ auto operator()(uint64_t key) const -> uint64_t { return key >> 32; }
};

__host__ __device__ inline auto splitmix64(uint64_t x) -> uint64_t
{
  x += 0x9e3779b97f4a7c15ull;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
  return x ^ (x >> 31);
}

/** Sampling takes about every rate-th node of a component but at most about cap */
__host__ __device__ inline auto sample_rate(uint64_t ratio, uint64_t size, uint64_t cap) -> uint64_t
{
  const uint64_t capped = raft::ceildiv(size, cap);
  return ratio > capped ? ratio : capped;
}

__device__ __forceinline__ auto warp_sum(float v) -> float
{
  for (int offset = raft::WarpSize / 2; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

/** Smaller is closer: squared L2, or the negated inner product. */
template <bool InnerProduct>
__device__ __forceinline__ auto warp_distance(const float* a,
                                              const float* b,
                                              uint32_t dim,
                                              uint32_t lane) -> float
{
  float acc = 0.f;
  for (uint32_t j = lane; j < dim; j += raft::WarpSize) {
    if constexpr (InnerProduct) {
      acc += a[j] * b[j];
    } else {
      const float d = a[j] - b[j];
      acc += d * d;
    }
  }
  acc = warp_sum(acc);
  return InnerProduct ? -acc : acc;
}

/** Counts the in-edges of each node in a batch of graph rows starting at node `row_offset`. */
template <class GraphView>
__global__ void kern_count_in_degree(GraphView graph_batch,  // [batch_size, degree]
                                     uint64_t row_offset,
                                     uint64_t n,
                                     uint32_t* in_degree)  // [n]
{
  const uint64_t degree = graph_batch.extent(1);
  const uint64_t tid    = threadIdx.x + static_cast<uint64_t>(blockDim.x) * blockIdx.x;
  if (tid >= graph_batch.extent(0) * degree) { return; }
  const uint64_t row = tid / degree;
  const uint64_t dst = graph_batch(row, tid % degree);
  if (dst >= n || dst == row_offset + row) { return; }
  atomicAdd(in_degree + dst, 1u);
}

__global__ void kern_flatten(uint32_t* parent, uint64_t n)
{
  const uint64_t i = threadIdx.x + static_cast<uint64_t>(blockDim.x) * blockIdx.x;
  if (i < n) { parent[i] = uf_find(parent, static_cast<uint32_t>(i)); }
}

/** Takes each node with probability 1 / sample_rate of its component, and every root. */
struct is_sampled {
  const uint32_t* labels;
  const uint32_t* sizes;
  uint32_t ratio;
  uint32_t cap;
  uint64_t seed;

  __device__ auto operator()(uint32_t i) const -> bool
  {
    const uint32_t root = labels[i];
    const uint64_t rate = sample_rate(ratio, sizes[root], cap);
    return root == i || splitmix64(seed ^ splitmix64(i)) % rate == 0;
  }
};

/**
 * Copies the rows `ids` of `data` (rows 0..count-1 when `ids` is null) into the dense float matrix
 * `out` [count, dim], scaled to unit length when `normalize` (cosine).
 */
template <typename T>
__global__ void kern_gather_rows(const T* data,
                                 uint64_t stride,
                                 uint32_t dim,
                                 const uint32_t* ids,
                                 uint64_t count,
                                 bool normalize,
                                 float* out)
{
  const uint64_t row =
    (threadIdx.x + static_cast<uint64_t>(blockDim.x) * blockIdx.x) / raft::WarpSize;
  const uint32_t lane = threadIdx.x % raft::WarpSize;
  if (row >= count) { return; }
  const T* x = data + (ids == nullptr ? row : uint64_t(ids[row])) * stride;
  float* y   = out + row * dim;
  float norm = 0.f;
  for (uint32_t j = lane; j < dim; j += raft::WarpSize) {
    const float v = cuvs::spatial::knn::detail::utils::mapping<float>{}(x[j]);
    y[j]          = v;
    norm += v * v;
  }
  if (!normalize) { return; }
  norm = warp_sum(norm);
  if (norm <= 0.f) { return; }
  const float scale = rsqrtf(norm);
  for (uint32_t j = lane; j < dim; j += raft::WarpSize) {
    y[j] *= scale;
  }
}

/**
 * HNSW neighbor selection over a list of candidates, one warp per sample row q and kPruneWarps
 * rows per block. Candidates are visited nearest first; c is rejected if an accepted k has
 * dist(c, k) < dist(q, c). If no accepted link leaves q's component, the nearest candidate of
 * another component takes the last slot.
 */
template <bool InnerProduct>
__global__ void kern_prune(const float* __restrict__ vectors,  // [num_samples, dim]
                           uint32_t dim,
                           uint64_t num_samples,
                           const uint32_t* __restrict__ labels,     // [num_samples]
                           const int64_t* __restrict__ candidates,  // [rows, num_candidates]
                           const float* __restrict__ cand_dists,    // [rows, num_candidates]
                           uint32_t num_candidates,
                           uint64_t row_offset,
                           uint64_t rows,
                           uint32_t num_links,
                           uint32_t* __restrict__ links,    // [num_samples, num_links]
                           float* __restrict__ link_dists)  // [num_samples, num_links]
{
  extern __shared__ float warp_cand_smem[];  // kPruneWarps * dim, one candidate per warp
  __shared__ uint32_t warp_kept_cand[kPruneWarps][kMaxLinks];
  __shared__ float warp_kept_dists[kPruneWarps][kMaxLinks];

  const uint32_t warp = threadIdx.x / raft::WarpSize;
  const uint32_t lane = threadIdx.x % raft::WarpSize;
  const uint64_t row  = uint64_t(blockIdx.x) * kPruneWarps + warp;
  if (row >= rows) { return; }

  const uint64_t q              = row_offset + row;
  const int64_t* row_candidates = candidates + row * num_candidates;
  const float* row_dists        = cand_dists + row * num_candidates;
  float* cand_ptr               = warp_cand_smem + warp * dim;
  uint32_t* kept_cand_ptr       = warp_kept_cand[warp];
  float* kept_dist_ptr          = warp_kept_dists[warp];

  auto dist_to_q = [&](uint32_t i) { return InnerProduct ? -row_dists[i] : row_dists[i]; };

  uint32_t n_kept = 0;
  for (uint32_t i = 0; i < num_candidates && n_kept < num_links; i++) {
    const int64_t c = row_candidates[i];
    if (uint64_t(c) >= num_samples || uint64_t(c) == q) { continue; }
    const float d_qc = dist_to_q(i);

    for (uint32_t j = lane; j < dim; j += raft::WarpSize) {
      cand_ptr[j] = vectors[uint64_t(c) * dim + j];
    }
    __syncwarp();

    bool covered = false;
    for (uint32_t t = 0; t < n_kept && !covered; t++) {
      covered = warp_distance<InnerProduct>(
                  cand_ptr, vectors + uint64_t(kept_cand_ptr[t]) * dim, dim, lane) < d_qc;
    }
    if (!covered) {
      if (lane == 0) {
        kept_cand_ptr[n_kept] = static_cast<uint32_t>(c);
        kept_dist_ptr[n_kept] = d_qc;
      }
      n_kept++;
    }
    __syncwarp();
  }

  // If no link leaves q's component, the nearest foreign candidate takes the last slot.
  const uint32_t own_component = labels[q];
  bool has_foreign_link        = false;
  for (uint32_t t = lane; t < n_kept; t += raft::WarpSize) {
    has_foreign_link |= labels[kept_cand_ptr[t]] != own_component;
  }
  if (!__any_sync(0xffffffffu, has_foreign_link)) {
    for (uint32_t i = 0; i < num_candidates; i += raft::WarpSize) {
      const uint32_t idx = i + lane;
      const int64_t c    = idx < num_candidates ? row_candidates[idx] : int64_t{-1};
      const unsigned foreign_lanes_bitmask =
        __ballot_sync(0xffffffffu, uint64_t(c) < num_samples && labels[c] != own_component);
      if (foreign_lanes_bitmask == 0) { continue; }
      const uint32_t bridge_idx  = i + __ffs(foreign_lanes_bitmask) - 1;
      const uint32_t bridge_slot = min(n_kept, num_links - 1);
      if (lane == 0) {
        kept_cand_ptr[bridge_slot] = static_cast<uint32_t>(row_candidates[bridge_idx]);
        kept_dist_ptr[bridge_slot] = dist_to_q(bridge_idx);
      }
      n_kept = bridge_slot + 1;
      break;
    }
  }
  __syncwarp();

  for (uint32_t t = lane; t < num_links; t += raft::WarpSize) {
    links[q * num_links + t]      = t < n_kept ? kept_cand_ptr[t] : kNoLink;
    link_dists[q * num_links + t] = t < n_kept ? kept_dist_ptr[t] : INFINITY;
  }
}

/** Writes each link a -> b of `links` in both directions. */
__global__ void kern_emit_links(const uint32_t* links,
                                const float* link_dists,
                                uint64_t num_samples,
                                uint32_t num_links,
                                uint64_t* keys,
                                float* dists)
{
  const uint64_t i = threadIdx.x + static_cast<uint64_t>(blockDim.x) * blockIdx.x;
  if (i >= num_samples * num_links) { return; }
  const uint64_t a = i / num_links;
  const uint64_t b = links[i];
  if (b == kNoLink || b == a) {
    keys[2 * i]     = std::numeric_limits<uint64_t>::max();
    keys[2 * i + 1] = std::numeric_limits<uint64_t>::max();
    return;
  }
  keys[2 * i]      = (a << 32) | b;
  keys[2 * i + 1]  = (b << 32) | a;
  dists[2 * i]     = link_dists[i];
  dists[2 * i + 1] = link_dists[i];
}

/** The bits of `f` as an unsigned integer that sorts like the float, negative values included. */
__device__ __forceinline__ auto ordered_bits(float f) -> uint32_t
{
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

/**
 * Replaces the target in each key by the link's distance and moves the target to `targets`,
 * so that sorting the keys orders each row's links nearest first.
 */
__global__ void kern_rank_links(
  const uint64_t* keys, const float* dists, uint64_t count, uint64_t* rank_keys, uint32_t* targets)
{
  const uint64_t i = threadIdx.x + static_cast<uint64_t>(blockDim.x) * blockIdx.x;
  if (i >= count) { return; }
  rank_keys[i] = (keys[i] >> 32 << 32) | ordered_bits(dists[i]);
  targets[i]   = static_cast<uint32_t>(keys[i] & 0xffffffffull);
}

/** Shared memory per warp of kern_project_rows: row, fresh links, usable slots, slot classes. */
__host__ __device__ constexpr auto project_smem_per_warp(uint32_t degree) -> size_t
{
  return (size_t(degree) * (2 * sizeof(uint32_t) + sizeof(uint16_t) + 1) + 15) / 16 * 16;
}

/**
 * Writes the links of each sampled row into its graph row, one warp per row. Links whose target
 * is already in the row are dropped and keep that slot. The others fill the empty slots, then
 * replace up to `max_replace` edges from the end of the row, never the last in-edge of a node.
 * `rows` holds the sampled rows in sample order, or is the whole graph when `in_graph`.
 * counters: [0] links written, [1] edges replaced, [2] rows changed.
 */
__global__ void kern_project_rows(
  uint32_t* rows,  // [num_samples, degree], or [n, degree] when in_graph
  bool in_graph,
  uint32_t degree,
  uint64_t num_samples,
  uint64_t n,
  const uint32_t* sample_ids,
  const uint32_t* link_targets,  // sample positions, by row
  const uint64_t* row_start,     // [num_samples + 1]
  uint32_t max_replace,
  uint32_t* in_degree,
  unsigned long long* counters)
{
  extern __shared__ uint8_t project_smem[];
  const uint32_t warp = threadIdx.x / raft::WarpSize;
  const uint32_t lane = threadIdx.x % raft::WarpSize;
  const uint64_t a    = blockIdx.x * uint64_t(kProjectWarps) + warp;
  if (a >= num_samples) { return; }

  uint8_t* base = project_smem + warp * project_smem_per_warp(degree);
  auto* row     = reinterpret_cast<uint32_t*>(base);
  auto* fresh   = row + degree;
  auto* usable  = reinterpret_cast<uint16_t*>(fresh + degree);
  auto* cls     = reinterpret_cast<uint8_t*>(usable + degree);  // 0 empty, 1 replaceable, 2 keep
  uint32_t* g   = rows + (in_graph ? uint64_t(sample_ids[a]) : a) * degree;

  for (uint32_t j = lane; j < degree; j += raft::WarpSize) {
    const uint32_t w = g[j];
    row[j]           = w;
    cls[j]           = w >= n ? 0 : 1;
  }
  __syncwarp();

  uint32_t n_fresh  = 0;
  const uint64_t lo = row_start[a];
  const uint64_t hi = row_start[a + 1];
  for (uint64_t chunk = lo; chunk < hi; chunk += raft::WarpSize) {
    const uint64_t i = chunk + lane;
    const bool has   = i < hi;
    const uint32_t t = has ? sample_ids[link_targets[i]] : kNoLink;
    bool present     = false;
    if (has) {
      for (uint32_t j = 0; j < degree; j++) {
        if (row[j] == t) {
          present = true;
          cls[j]  = 2;
          break;
        }
      }
    }
    const bool is_fresh   = has && !present;
    const unsigned ballot = __ballot_sync(0xffffffffu, is_fresh);
    const uint32_t pos    = n_fresh + __popc(ballot & ((1u << lane) - 1u));
    if (is_fresh && pos < degree) { fresh[pos] = t; }
    n_fresh += __popc(ballot);
  }
  n_fresh = min(n_fresh, degree);
  __syncwarp();

  uint32_t writes = 0;
  if (lane == 0) {
    for (uint32_t j = 0; j < degree && writes < n_fresh; j++) {
      if (cls[j] == 0) { usable[writes++] = static_cast<uint16_t>(j); }
    }
    uint32_t replaced = 0;
    for (uint32_t j = degree; j-- > 0 && writes < n_fresh && replaced < max_replace;) {
      if (cls[j] != 1) { continue; }
      uint32_t* deg = in_degree + row[j];
      uint32_t old  = *deg;
      while (old > 1) {
        const uint32_t prev = atomicCAS(deg, old, old - 1);
        if (prev == old) { break; }
        old = prev;
      }
      if (old > 1) {
        usable[writes++] = static_cast<uint16_t>(j);
        replaced++;
      }
    }
    if (writes > 0) {
      atomicAdd(counters, static_cast<unsigned long long>(writes));
      atomicAdd(counters + 1, static_cast<unsigned long long>(replaced));
      atomicAdd(counters + 2, 1ull);
    }
  }
  writes = __shfl_sync(0xffffffffu, writes, 0);
  __syncwarp();

  for (uint32_t r = lane; r < writes; r += raft::WarpSize) {
    g[usable[r]] = fresh[r];
    atomicAdd(in_degree + fresh[r], 1u);
  }
}

/**
 * Weak components and in-degrees of a host or device graph, streamed to the device in row
 * batches. Each label becomes the smallest node id of its component.
 */
void label_components(raft::resources const& res,
                      const uint32_t* graph,
                      uint64_t n,
                      uint64_t degree,
                      raft::device_vector_view<uint32_t, int64_t> labels,
                      raft::device_vector_view<uint32_t, int64_t> in_degree)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> block_scope(
    "cagra::graph::bridge_components/label");
  auto stream = raft::resource::get_cuda_stream(res);
  thrust::sequence(
    raft::resource::get_thrust_policy(res), labels.data_handle(), labels.data_handle() + n);
  raft::matrix::fill(res, in_degree, 0u);
  const uint32_t num_threads = 256;
  auto batches = cuvs::spatial::knn::detail::utils::make_batch_load_iterator<uint32_t>(
    res, graph, n, degree, helpers::kOptimizeBatchSize, stream);
  for (const auto& batch : batches) {
    const uint32_t num_blocks = raft::ceildiv<uint64_t>(batch.size() * degree, num_threads);
    kern_union_edges<uint32_t>
      <<<num_blocks, num_threads, 0, stream.get()>>>(batch.view(), batch.offset(), labels);
    kern_count_in_degree<<<num_blocks, num_threads, 0, stream.get()>>>(
      batch.view(), batch.offset(), n, in_degree.data_handle());
  }
  const uint32_t num_blocks = raft::ceildiv<uint64_t>(n, num_threads);
  kern_flatten<<<num_blocks, num_threads, 0, stream.get()>>>(labels.data_handle(), n);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** The weakly connected components of a graph. */
struct component_stats {
  uint64_t count   = 0;
  uint32_t largest = 0;
  uint32_t median  = 0;
  std::vector<uint32_t> sizes;  // component sizes
};

/** Counts the components and their sizes; `sizes` gets the size of each root's component. */
auto component_sizes(raft::resources const& res,
                     raft::device_vector_view<uint32_t, int64_t> labels,
                     raft::device_vector_view<uint32_t, int64_t> sizes) -> component_stats
{
  const uint64_t n = labels.extent(0);
  auto stream      = raft::resource::get_cuda_stream(res);
  auto policy      = raft::resource::get_thrust_policy(res);
  raft::matrix::fill(res, sizes, 0u);
  auto d_stats = raft::make_device_vector<uint32_t, int64_t>(res, 2);
  raft::matrix::fill(res, d_stats.view(), 0u);
  const uint32_t num_threads = 256;
  const uint32_t num_blocks  = raft::ceildiv<uint64_t>(n, num_threads);
  kern_component_stats<uint32_t>
    <<<num_blocks, num_threads, 0, stream.get()>>>(labels, sizes, d_stats.data_handle());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  uint32_t stats[2];
  raft::copy(stats, d_stats.data_handle(), 2, stream);
  raft::resource::sync_stream(res);
  component_stats out{.count = stats[0], .largest = stats[1]};
  if (out.count <= 1) { return out; }

  // Copy all component sizes (unsorted) to the host
  const uint32_t* first = sizes.data_handle();
  auto d_nonzero_sizes  = raft::make_device_vector<uint32_t, int64_t>(res, out.count);
  thrust::copy_if(policy, first, first + n, d_nonzero_sizes.data_handle(), is_nonzero{});
  out.sizes.resize(out.count);
  raft::copy(out.sizes.data(), d_nonzero_sizes.data_handle(), out.count, stream);
  raft::resource::sync_stream(res);

  // Calculate median of component sizes on the host (without sorting)
  auto mid = out.sizes.begin() + out.sizes.size() / 2;
  std::nth_element(out.sizes.begin(), mid, out.sizes.end());
  out.median = *mid;
  return out;
}

struct sample_plan {
  uint64_t ratio          = 0;
  uint64_t num_candidates = 0;
  uint64_t num_expected   = 0;  // estimate of num_samples before drawing
};

/** Expected number of nodes is_sampled takes from a component */
auto expected_samples(uint64_t ratio, uint64_t size, uint64_t cap) -> uint64_t
{
  return 1 + size / sample_rate(ratio, size, cap);
}

/** Candidates per sample node: enough to reach beyond the query's own component. */
auto candidate_count(uint64_t median_size, uint64_t ratio, uint64_t cap) -> uint64_t
{
  const uint64_t median = expected_samples(ratio, median_size, cap);
  return std::clamp<uint64_t>(
    raft::round_up_safe<uint64_t>(kCandidateCoverage * median, 32), kMinCandidates, kMaxCandidates);
}

/**
 * Picks the sampling ratio and the number of candidates per node for one bridging pass.
 * The ratio doubles until the expected sample is at most kMaxSample.
 */
auto plan_sample(component_stats const& components, uint64_t ratio) -> sample_plan
{
  const uint64_t cap = kMaxCandidates / kCandidateCoverage;
  auto total_samples = [&](uint64_t r) {
    uint64_t total = 0;
    for (auto size : components.sizes) {
      total += expected_samples(r, size, cap);
    }
    return total;
  };

  sample_plan plan;
  plan.ratio        = ratio;
  plan.num_expected = total_samples(plan.ratio);
  while (plan.num_expected > kMaxSample && plan.ratio < components.largest) {
    plan.ratio *= 2;
    plan.num_expected = total_samples(plan.ratio);
  }
  plan.num_candidates = candidate_count(components.median, plan.ratio, cap);
  return plan;
}

template <typename T>
struct bridge_input {
  const T* dataset;
  bool on_device;
  // Row pitch and dimension; padding columns are zero.
  uint32_t dim;
  // Inner product, on unit vectors for cosine; squared L2 otherwise.
  bool ip;
  bool cosine;
};

struct node_sample {
  raft::device_vector<uint32_t, int64_t> ids;
  raft::device_vector<uint32_t, int64_t> labels;
  std::vector<uint32_t> h_ids;
};

/** The nodes is_sampled takes, with their component labels. */
auto draw_sample(raft::resources const& res,
                 raft::device_vector_view<uint32_t, int64_t> labels,
                 raft::device_vector_view<uint32_t, int64_t> sizes,
                 uint64_t ratio,
                 uint32_t cap,
                 uint64_t seed) -> node_sample
{
  const uint64_t n = labels.extent(0);
  auto stream      = raft::resource::get_cuda_stream(res);
  auto policy      = raft::resource::get_thrust_policy(res);
  const is_sampled sampled{labels.data_handle(),
                           sizes.data_handle(),
                           static_cast<uint32_t>(std::min<uint64_t>(ratio, kNoLink)),
                           cap,
                           seed};
  const thrust::counting_iterator<uint32_t> first(0);
  const thrust::counting_iterator<uint32_t> last(static_cast<uint32_t>(n));
  const uint64_t num_samples = thrust::count_if(policy, first, last, sampled);
  node_sample out{raft::make_device_vector<uint32_t, int64_t>(res, num_samples),
                  raft::make_device_vector<uint32_t, int64_t>(res, num_samples),
                  std::vector<uint32_t>(num_samples)};
  thrust::copy_if(policy, first, last, out.ids.data_handle(), sampled);
  thrust::gather(policy,
                 out.ids.data_handle(),
                 out.ids.data_handle() + num_samples,
                 labels.data_handle(),
                 out.labels.data_handle());
  raft::copy(out.h_ids.data(), out.ids.data_handle(), num_samples, stream);
  raft::resource::sync_stream(res);
  return out;
}

/** The sampled vectors as float, unit length for cosine. */
template <typename T>
auto gather_sample_vectors(raft::resources const& res,
                           bridge_input<T> const& in,
                           node_sample const& sample) -> raft::device_matrix<float, int64_t>
{
  const uint64_t num_samples = sample.h_ids.size();
  const uint32_t dim         = in.dim;
  const uint32_t num_threads = 256;
  const uint32_t num_blocks  = raft::ceildiv<uint64_t>(num_samples * raft::WarpSize, num_threads);
  auto stream                = raft::resource::get_cuda_stream(res);
  auto out                   = raft::make_device_matrix<float, int64_t>(res, num_samples, dim);
  if (in.on_device) {
    kern_gather_rows<T><<<num_blocks, num_threads, 0, stream.get()>>>(
      in.dataset, dim, dim, sample.ids.data_handle(), num_samples, in.cosine, out.data_handle());
  } else {
    auto h_rows = raft::make_host_matrix<T, int64_t>(num_samples, dim);
#pragma omp parallel for
    for (int64_t r = 0; r < static_cast<int64_t>(num_samples); r++) {
      const T* src = in.dataset + uint64_t(sample.h_ids[r]) * dim;
      std::copy(src, src + dim, &h_rows(r, 0));
    }
    auto d_rows = raft::make_device_matrix<T, int64_t>(res, num_samples, dim);
    raft::copy(d_rows.data_handle(), h_rows.data_handle(), num_samples * dim, stream);
    kern_gather_rows<T><<<num_blocks, num_threads, 0, stream.get()>>>(
      d_rows.data_handle(), dim, dim, nullptr, num_samples, in.cosine, out.data_handle());
    raft::resource::sync_stream(res);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  return out;
}

struct sample_links {
  raft::device_matrix<uint32_t, int64_t> ids;  // [num_samples, num_links], sample positions
  raft::device_matrix<float, int64_t> dists;   // [num_samples, num_links]
};

/**
 * Links of each sampled node: its brute-force candidates among the samples, searched and pruned in
 * batches. The nearest candidate is the row itself.
 */
template <typename T>
auto select_links(raft::resources const& res,
                  bridge_input<T> const& in,
                  node_sample const& sample,
                  uint64_t num_candidates,
                  uint32_t num_links,
                  size_t prune_smem) -> sample_links
{
  using cuvs::distance::DistanceType;
  const uint64_t num_samples = sample.h_ids.size();
  const uint32_t dim         = in.dim;
  auto stream                = raft::resource::get_cuda_stream(res);
  sample_links out{.ids = raft::make_device_matrix<uint32_t, int64_t>(res, num_samples, num_links),
                   .dists = raft::make_device_matrix<float, int64_t>(res, num_samples, num_links)};

  auto prune_kernel = in.ip ? &kern_prune<true> : &kern_prune<false>;
  RAFT_CUDA_TRY(cudaFuncSetAttribute(
    prune_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(prune_smem)));

  auto d_sample_vectors = gather_sample_vectors(res, in, sample);
  cuvs::neighbors::brute_force::index_params bf_params;
  bf_params.metric = in.ip ? DistanceType::InnerProduct : DistanceType::L2Expanded;
  auto bf_index    = cuvs::neighbors::brute_force::build(
    res, bf_params, raft::make_const_mdspan(d_sample_vectors.view()));

  const uint64_t max_batch_rows =
    helpers::kBridgeCandidateBatchBytes / (num_candidates * (sizeof(int64_t) + sizeof(float)));
  const uint64_t batch_rows = std::clamp<uint64_t>(max_batch_rows, 1, num_samples);
  auto d_cand_ids   = raft::make_device_matrix<int64_t, int64_t>(res, batch_rows, num_candidates);
  auto d_cand_dists = raft::make_device_matrix<float, int64_t>(res, batch_rows, num_candidates);
  for (uint64_t lo = 0; lo < num_samples; lo += batch_rows) {
    const uint64_t rows = std::min<uint64_t>(batch_rows, num_samples - lo);
    auto queries        = raft::make_device_matrix_view<const float, int64_t>(
      d_sample_vectors.data_handle() + lo * dim, rows, dim);
    auto ids = raft::make_device_matrix_view<int64_t, int64_t>(
      d_cand_ids.data_handle(), rows, num_candidates);
    auto dists = raft::make_device_matrix_view<float, int64_t>(
      d_cand_dists.data_handle(), rows, num_candidates);
    cuvs::neighbors::brute_force::search(
      res, cuvs::neighbors::brute_force::search_params{}, bf_index, queries, ids, dists);
    const uint32_t num_blocks = raft::ceildiv<uint64_t>(rows, kPruneWarps);
    prune_kernel<<<num_blocks, kPruneWarps * raft::WarpSize, prune_smem, stream.get()>>>(
      d_sample_vectors.data_handle(),
      dim,
      num_samples,
      sample.labels.data_handle(),
      d_cand_ids.data_handle(),
      d_cand_dists.data_handle(),
      static_cast<uint32_t>(num_candidates),
      lo,
      rows,
      num_links,
      out.ids.data_handle(),
      out.dists.data_handle());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  return out;
}

/** The links of each sample row in CSR form. */
struct link_rows {
  raft::device_vector<uint32_t, int64_t> targets;    // [num_edges], sample positions
  raft::device_vector<uint64_t, int64_t> row_start;  // [num_samples + 1]
};

/** Both directions of each link, deduplicated and grouped by row, each row's links nearest first.
 */
auto symmetrize_links(raft::resources const& res, sample_links links) -> link_rows
{
  const uint64_t num_samples = links.ids.extent(0);
  const uint64_t num_links   = links.ids.extent(1);
  auto stream                = raft::resource::get_cuda_stream(res);
  auto policy                = raft::resource::get_thrust_policy(res);

  const uint64_t e_max       = 2 * num_samples * num_links;
  auto d_keys                = raft::make_device_vector<uint64_t, int64_t>(res, e_max);
  auto d_dists               = raft::make_device_vector<float, int64_t>(res, e_max);
  const uint32_t num_threads = 256;
  kern_emit_links<<<raft::ceildiv<uint64_t>(num_samples * num_links, num_threads),
                    num_threads,
                    0,
                    stream.get()>>>(links.ids.data_handle(),
                                    links.dists.data_handle(),
                                    num_samples,
                                    static_cast<uint32_t>(num_links),
                                    d_keys.data_handle(),
                                    d_dists.data_handle());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  uint64_t* keys = d_keys.data_handle();
  thrust::sort_by_key(policy, keys, keys + e_max, d_dists.data_handle());
  const uint64_t e_unique =
    thrust::unique_by_key(policy, keys, keys + e_max, d_dists.data_handle()).first - keys;
  const uint64_t e_valid =
    thrust::lower_bound(policy, keys, keys + e_unique, std::numeric_limits<uint64_t>::max()) - keys;

  link_rows out{raft::make_device_vector<uint32_t, int64_t>(res, e_valid),
                raft::make_device_vector<uint64_t, int64_t>(res, num_samples + 1)};
  auto d_rank_keys = raft::make_device_vector<uint64_t, int64_t>(res, e_valid);
  if (e_valid > 0) {
    kern_rank_links<<<raft::ceildiv<uint64_t>(e_valid, num_threads),
                      num_threads,
                      0,
                      stream.get()>>>(
      keys, d_dists.data_handle(), e_valid, d_rank_keys.data_handle(), out.targets.data_handle());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  thrust::stable_sort_by_key(policy,
                             d_rank_keys.data_handle(),
                             d_rank_keys.data_handle() + e_valid,
                             out.targets.data_handle());
  auto row_of = thrust::make_transform_iterator(d_rank_keys.data_handle(), key_row{});
  thrust::lower_bound(policy,
                      row_of,
                      row_of + e_valid,
                      thrust::counting_iterator<uint64_t>(0),
                      thrust::counting_iterator<uint64_t>(num_samples + 1),
                      out.row_start.data_handle());
  return out;
}

/** What kern_project_rows changed in one pass. */
struct write_counts {
  unsigned long long links_written  = 0;
  unsigned long long edges_replaced = 0;
  unsigned long long rows_changed   = 0;
};

/**
 * Writes the links into the sampled graph rows: in place on a device-accessible graph, else the
 * sampled rows are staged through the device. Updates the in-degrees.
 */
template <typename Accessor>
auto write_links(
  raft::resources const& res,
  raft::mdspan<uint32_t, raft::matrix_extent<int64_t>, raft::row_major, Accessor> graph,
  node_sample const& sample,
  link_rows const& links,
  raft::device_vector_view<uint32_t, int64_t> in_degree,
  size_t project_smem) -> write_counts
{
  constexpr bool graph_on_device = Accessor::is_device_accessible;
  const uint64_t n               = graph.extent(0);
  const uint64_t degree          = graph.extent(1);
  const uint64_t num_samples     = sample.h_ids.size();
  auto stream                    = raft::resource::get_cuda_stream(res);

  RAFT_CUDA_TRY(cudaFuncSetAttribute(
    kern_project_rows, cudaFuncAttributeMaxDynamicSharedMemorySize, int(project_smem)));

  auto h_rows =
    raft::make_host_matrix<uint32_t, int64_t>(graph_on_device ? 0 : num_samples, degree);
  auto d_rows =
    raft::make_device_matrix<uint32_t, int64_t>(res, graph_on_device ? 0 : num_samples, degree);
  uint32_t* rows = d_rows.data_handle();
  if constexpr (graph_on_device) {
    rows = graph.data_handle();
  } else {
    raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> rows_scope(
      "cagra::graph::bridge_components/rows");
#pragma omp parallel for
    for (int64_t a = 0; a < static_cast<int64_t>(num_samples); a++) {
      std::copy(&graph(sample.h_ids[a], 0), &graph(sample.h_ids[a], 0) + degree, &h_rows(a, 0));
    }
    raft::copy(d_rows.data_handle(), h_rows.data_handle(), num_samples * degree, stream);
  }

  auto d_counters = raft::make_device_vector<unsigned long long, int64_t>(res, 3);
  raft::matrix::fill(res, d_counters.view(), 0ull);
  kern_project_rows<<<raft::ceildiv<uint64_t>(num_samples, kProjectWarps),
                      kProjectWarps * raft::WarpSize,
                      project_smem,
                      stream.get()>>>(rows,
                                      graph_on_device,
                                      static_cast<uint32_t>(degree),
                                      num_samples,
                                      n,
                                      sample.ids.data_handle(),
                                      links.targets.data_handle(),
                                      links.row_start.data_handle(),
                                      static_cast<uint32_t>(kMaxRowShare * degree),
                                      in_degree.data_handle(),
                                      d_counters.data_handle());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  unsigned long long counters[3];
  if constexpr (!graph_on_device) {
    raft::copy(h_rows.data_handle(), d_rows.data_handle(), num_samples * degree, stream);
  }
  raft::copy(counters, d_counters.data_handle(), 3, stream);
  raft::resource::sync_stream(res);
  if constexpr (!graph_on_device) {
    raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> rows_scope(
      "cagra::graph::bridge_components/rows");
#pragma omp parallel for
    for (int64_t a = 0; a < static_cast<int64_t>(num_samples); a++) {
      std::copy(&h_rows(a, 0), &h_rows(a, 0) + degree, &graph(sample.h_ids[a], 0));
    }
  }
  return write_counts{counters[0], counters[1], counters[2]};
}

/**
 * CAGRA bridging: Improvement of CAGRA graph connectivity through distance-based bridging of weakly
 * connected components.
 *
 * Motivation: On datasets with well-separated clusters, the intermediate kNN graph
 * may consist of multiple weakly connected components (WCCs).
 * CAGRA optimization cannot recover connectivity between disconnected components.
 * This can significantly reduce search recall, especially when the search
 * starts from a limited number of entry points, as in HNSW base-layer search
 * on a graph constructed by CAGRA (see cuVS issue #2955).
 *
 * This bridging pass intends to improve connectivity after CAGRA optimize.
 * The bridging pass is only applied if WCC>1, and does not guarantee connectivity.
 *
 * Algorithm: Each pass labels the WCCs with union-find and samples nodes from each WCC.
 * A brute-force search among the samples finds candidate links. The HNSW heuristic selects
 * diverse links, with at least one link leaving the WCC if possible. The links are inserted
 * in both directions into free or replaceable slots of the graph.
 * The algorithm is repeated while the number of WCCs decreases, at most kMaxPasses times.
 */
template <typename T, typename Accessor>
void bridge_graph(
  raft::resources const& res,
  cuvs::distance::DistanceType metric,
  const T* dataset,
  bool dataset_on_device,
  int64_t dataset_stride,
  raft::mdspan<uint32_t, raft::matrix_extent<int64_t>, raft::row_major, Accessor> graph)
{
  const uint64_t n      = graph.extent(0);
  const uint64_t degree = graph.extent(1);
  const auto dim        = static_cast<uint32_t>(dataset_stride);
  if (n < 2) { return; }
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "cagra::graph::bridge_components(%zu, %zu)", n, degree);

  using cuvs::distance::DistanceType;
  const bool cosine = metric == DistanceType::CosineExpanded;
  const bool ip     = metric == DistanceType::InnerProduct || cosine;
  const bool l2 = metric == DistanceType::L2Expanded || metric == DistanceType::L2SqrtExpanded ||
                  metric == DistanceType::L2Unexpanded || metric == DistanceType::L2SqrtUnexpanded;
  if (!ip && !l2) {
    RAFT_LOG_WARN("CAGRA graph bridging does not support metric %d", static_cast<int>(metric));
    return;
  }

  const uint32_t num_links =
    std::clamp<uint32_t>(degree / helpers::kBridgeDegreePerLink, 1, kMaxLinks);
  const bridge_input<T> in{dataset, dataset_on_device, dim, ip, cosine};
  component_stats components;
  try {
    auto d_labels    = raft::make_device_vector<uint32_t, int64_t>(res, n);
    auto d_in_degree = raft::make_device_vector<uint32_t, int64_t>(res, n);
    auto d_sizes     = raft::make_device_vector<uint32_t, int64_t>(res, n);
    auto relabel     = [&]() {
      label_components(res, graph.data_handle(), n, degree, d_labels.view(), d_in_degree.view());
      components = component_sizes(res, d_labels.view(), d_sizes.view());
    };
    relabel();
    if (components.count <= 1) { return; }

    int device     = 0;
    int smem_optin = 0;
    RAFT_CUDA_TRY(cudaGetDevice(&device));
    RAFT_CUDA_TRY(
      cudaDeviceGetAttribute(&smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    const size_t prune_smem   = size_t(kPruneWarps) * dim * sizeof(float);
    const size_t prune_static = kPruneWarps * kMaxLinks * (sizeof(uint32_t) + sizeof(float));
    const size_t project_smem = kProjectWarps * project_smem_per_warp(degree);
    if (prune_smem + prune_static > size_t(smem_optin) || project_smem > size_t(smem_optin)) {
      RAFT_LOG_WARN("CAGRA graph bridging does not support dim %u with degree %lu", dim, degree);
      return;
    }

    for (int pass = 0; pass < kMaxPasses && components.count > 1; pass++) {
      raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> pass_scope(
        "cagra::graph::bridge_components/pass(%d)", pass + 1);
      const auto start        = std::chrono::steady_clock::now();
      const uint64_t prev_wcc = components.count;
      const auto plan         = plan_sample(components, num_links);
      if (plan.num_expected > kMaxSample) { break; }
      auto sample                = draw_sample(res,
                                d_labels.view(),
                                d_sizes.view(),
                                plan.ratio,
                                kMaxCandidates / kCandidateCoverage,
                                0x2955ull + pass);
      const uint64_t num_samples = sample.h_ids.size();
      if (num_samples < 2) { break; }

      const uint64_t num_candidates = std::min<uint64_t>(plan.num_candidates + 1, num_samples);
      auto links = select_links(res, in, sample, num_candidates, num_links, prune_smem);
      const auto bridge_links = symmetrize_links(res, std::move(links));  // frees the pruned links
      const auto counts =
        write_links(res, graph, sample, bridge_links, d_in_degree.view(), project_smem);

      relabel();
      const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
      RAFT_LOG_INFO(
        "CAGRA graph bridging pass %d: %lu -> %lu weakly connected components; %lu of %lu nodes "
        "sampled, %lu candidates each, %llu links written (%llu edges replaced in %llu rows), "
        "%.0f ms",
        pass + 1,
        prev_wcc,
        components.count,
        num_samples,
        n,
        num_candidates - 1,
        counts.links_written,
        counts.edges_replaced,
        counts.rows_changed,
        ms);
      if (components.count >= prev_wcc) { break; }
    }
  } catch (std::bad_alloc const& e) {
    RAFT_LOG_WARN("CAGRA graph bridging stopped early, out of memory: %s", e.what());
  }

  if (components.count > 1) {
    RAFT_LOG_WARN(
      "CAGRA graph still has %lu weakly connected components after bridging, the largest has %u "
      "of %lu nodes",
      components.count,
      components.largest,
      n);
  }
}

}  // namespace

#define CUVS_DEFINE_CAGRA_GRAPH_BRIDGE_FUNC(DataT, DatasetView, GraphView)                         \
  void bridge_components(raft::resources const& res,                                               \
                         cuvs::distance::DistanceType metric,                                      \
                         raft::DatasetView<const DataT, int64_t, raft::row_major> dataset,         \
                         raft::GraphView<uint32_t, int64_t, raft::row_major> graph)                \
  {                                                                                                \
    constexpr bool dataset_on_device = decltype(dataset)::accessor_type::is_device_accessible;     \
    bridge_graph(res, metric, dataset.data_handle(), dataset_on_device, dataset.extent(1), graph); \
  }

#define CUVS_DEFINE_CAGRA_GRAPH_BRIDGE(DataT)                                        \
  CUVS_DEFINE_CAGRA_GRAPH_BRIDGE_FUNC(DataT, device_matrix_view, device_matrix_view) \
  CUVS_DEFINE_CAGRA_GRAPH_BRIDGE_FUNC(DataT, device_matrix_view, host_matrix_view)   \
  CUVS_DEFINE_CAGRA_GRAPH_BRIDGE_FUNC(DataT, host_matrix_view, host_matrix_view)

CUVS_DEFINE_CAGRA_GRAPH_BRIDGE(float)
CUVS_DEFINE_CAGRA_GRAPH_BRIDGE(half)
CUVS_DEFINE_CAGRA_GRAPH_BRIDGE(int8_t)
CUVS_DEFINE_CAGRA_GRAPH_BRIDGE(uint8_t)

#undef CUVS_DEFINE_CAGRA_GRAPH_BRIDGE
#undef CUVS_DEFINE_CAGRA_GRAPH_BRIDGE_FUNC

}  // namespace cuvs::neighbors::cagra::detail::graph
