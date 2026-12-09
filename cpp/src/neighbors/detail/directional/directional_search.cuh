/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "directional_types.cuh"

#include <cuvs/neighbors/directional.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <rmm/device_uvector.hpp>

#include <cfloat>
#include <cstdint>
#include <limits>

/*
 * Directional beam search over a directional index.
 *
 * One thread block per query. The candidate list holds (estimate, id) pairs sorted by estimate;
 * bit 31 of an id marks a candidate as expanded. Each step:
 *
 *   1. picks the first candidate not expanded yet, at position `pos`, and stops when there is
 *      none, when `pos >= beam_width`, or by the adaptive rule;
 *   2. marks it expanded and reads its vector: the exact distance enters the top-k, and for L2
 *      the first coordinates of q - u are kept as the estimator vector;
 *   3. scores every neighbor v of u from its edge code, by the law of cosines around u:
 *        L2: ||q-v||^2 ~ ||q-u||^2 + ||v-u||^2 - 2 ||q-u|| ||v-u|| cos(v-u, q-u)
 *        IP: <q,v>     ~ <q,u> + ||q|| ||v-u|| cos(v-u, q)
 *      with cos(v-u, w) ~ rescale(u,v) * <x(u,v), w[:coded]> / ||w[:coded]||, where x is the
 *      edge code with each bit mapped to +-1/2;
 *   4. drops neighbors listed twice in u's edges, neighbors already in the top-k, and the worse
 *      of two copies of a node that is already listed (a listed copy that was expanded wins);
 *   5. sorts the new candidates, merges them into the list and clips it to beam_width + rerank.
 *
 * After the loop, the best `rerank` candidates that were not expanded get exact distances and
 * compete for the top-k. Distances held in the list and the top-k are "smaller is closer": the
 * squared L2 distance, or the negated inner product.
 */

namespace cuvs::neighbors::experimental::directional::detail {

inline constexpr uint32_t kSearchBlock = 128;
/** Largest beam_width + rerank. The kernel's chunked prefix sum covers 32 chunks of 32. */
inline constexpr uint32_t kMaxListSize = 1024;

inline constexpr uint32_t kIdMask    = 0x7FFFFFFFu;
inline constexpr uint32_t kExpanded  = 0x80000000u;
inline constexpr uint32_t kInvalidId = 0x7FFFFFFFu;
inline constexpr uint32_t kDroppedId = 0x7FFFFFFEu;
inline constexpr uint32_t kNotFound  = 0xFFFFFFFFu;

template <typename T>
struct search_kernel_args {
  const float* queries;  // [n_queries, padded_dim], rotated
  const T* dataset;      // [n_rows, padded_dim], rotated
  const uint32_t* graph;
  const uint32_t* codes;
  const half* rescale;
  const uint16_t* mag_sq;
  uint32_t n_rows;
  uint32_t padded_dim;
  uint32_t coded;  // min(rq_dim, padded_dim)
  uint32_t medoid;
  uint32_t k;
  uint32_t beam_width;
  uint32_t rerank;
  uint32_t max_iterations;
  float slack;  // adaptive stop slack, < 0 when off
  uint32_t* out_ids;
  float* out_dists;
};

__host__ __device__ constexpr auto ceil_pow2(uint32_t x) -> uint32_t
{
  uint32_t p = 1;
  while (p < x) {
    p <<= 1;
  }
  return p;
}

__host__ __device__ constexpr auto log2_exact(uint32_t x) -> uint32_t
{
  uint32_t b = 0;
  while ((1u << b) < x) {
    ++b;
  }
  return b;
}

/** Sums two values over the block. Every thread gets the sums. */
template <uint32_t kWarps>
__device__ inline auto block_sum2(float a, float b, float* s_red) -> float2
{
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    a += __shfl_xor_sync(0xFFFFFFFFu, a, o);
    b += __shfl_xor_sync(0xFFFFFFFFu, b, o);
  }
  const uint32_t lane = threadIdx.x % 32;
  const uint32_t warp = threadIdx.x / 32;
  if (lane == 0) {
    s_red[warp]          = a;
    s_red[kWarps + warp] = b;
  }
  __syncthreads();
  float2 r{0.0f, 0.0f};
#pragma unroll
  for (uint32_t w = 0; w < kWarps; ++w) {
    r.x += s_red[w];
    r.y += s_red[kWarps + w];
  }
  __syncthreads();  // s_red can be reused
  return r;
}

/** Inserts (id, d) into the sorted top-k unless it is there already or not good enough. */
__device__ inline void topk_insert(
  float* t_dist, uint32_t* t_id, uint32_t* count, uint32_t k, uint32_t id, float d)
{
  const uint32_t n = *count;
  if (n == k && !(d < t_dist[n - 1])) { return; }
  for (uint32_t i = 0; i < n; ++i) {
    if (t_id[i] == id) { return; }
  }
  uint32_t i = n < k ? n : k - 1;
  while (i > 0 && t_dist[i - 1] > d) {
    t_dist[i] = t_dist[i - 1];
    t_id[i]   = t_id[i - 1];
    --i;
  }
  t_dist[i] = d;
  t_id[i]   = id;
  if (n < k) { *count = n + 1; }
}

/** Exact distance from the rotated query in shared memory to row v, by one warp. */
template <typename T, bool kIp>
__device__ inline auto warp_exact_distance(const float* s_q, const T* row, uint32_t pd) -> float
{
  const uint32_t lane = threadIdx.x % 32;
  float a             = 0.0f;
  for (uint32_t j = lane; j < pd; j += 32) {
    const float x = to_float(row[j]);
    if constexpr (kIp) {
      a += s_q[j] * x;
    } else {
      const float d = s_q[j] - x;
      a += d * d;
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    a += __shfl_xor_sync(0xFFFFFFFFu, a, o);
  }
  return kIp ? -a : a;
}

/** Dynamic shared memory of the search kernel, in bytes. */
inline auto search_smem_bytes(uint32_t padded_dim, uint32_t capacity, uint32_t k) -> size_t
{
  // query, list (estimate + id), merge scratch (estimate + id), top-k (distance + id)
  return sizeof(float) * (padded_dim + 4 * size_t{capacity} + 2 * size_t{k});
}

template <typename T, uint32_t kDegree, uint32_t kWords, bool kIp>
RAFT_KERNEL __launch_bounds__(kSearchBlock) search_kernel(search_kernel_args<T> args)
{
  constexpr uint32_t kRqDim     = 32 * kWords;
  constexpr uint32_t kWarps     = kSearchBlock / 32;
  constexpr uint32_t kHashSlots = ceil_pow2(2 * kDegree);
  constexpr uint32_t kHashBits  = log2_exact(kHashSlots);
  constexpr uint32_t kChunks    = kMaxListSize / 32;
  static_assert(kDegree <= kSearchBlock, "one thread per edge");

  const uint32_t tid  = threadIdx.x;
  const uint32_t lane = tid % 32;
  const uint32_t warp = tid / 32;
  const uint32_t pd   = args.padded_dim;
  const uint32_t k    = args.k;
  const uint32_t cap  = args.beam_width + args.rerank;

  extern __shared__ __align__(16) unsigned char smem_raw[];
  float* s_q     = reinterpret_cast<float*>(smem_raw);
  float* l_dist  = s_q + pd;
  uint32_t* l_id = reinterpret_cast<uint32_t*>(l_dist + cap);
  float* x_dist  = reinterpret_cast<float*>(l_id + cap);
  uint32_t* x_id = reinterpret_cast<uint32_t*>(x_dist + cap);
  float* t_dist  = reinterpret_cast<float*>(x_id + cap);
  uint32_t* t_id = reinterpret_cast<uint32_t*>(t_dist + k);

  __shared__ float s_est[kRqDim];
  __shared__ uint32_t s_code[kWords * kDegree];
  __shared__ uint32_t s_nbr[kDegree];
  __shared__ float s_resc[kDegree];
  __shared__ float s_mag[kDegree];
  __shared__ float n_dist[kDegree];  // new candidates, by edge
  __shared__ uint32_t n_id[kDegree];
  __shared__ float ns_dist[kDegree];  // the kept new candidates, sorted
  __shared__ uint32_t ns_id[kDegree];
  __shared__ uint32_t h_key[kHashSlots];
  __shared__ uint32_t h_pos[kHashSlots];
  __shared__ uint32_t c_mask[kChunks];
  __shared__ uint32_t c_pre[kChunks];
  __shared__ float s_red[2 * kWarps];
  __shared__ uint32_t s_count, s_topk_count, s_pos, s_head_kept, s_n_rerank;
  __shared__ float s_ip_scale;

  // ---- Setup ----
  const float* q = args.queries + int64_t{blockIdx.x} * pd;
  for (uint32_t j = tid; j < pd; j += kSearchBlock) {
    s_q[j] = q[j];
  }
  for (uint32_t j = tid; j < kRqDim; j += kSearchBlock) {
    s_est[j] = 0.0f;
  }
  if (tid == 0) {
    l_dist[0]    = 0.0f;
    l_id[0]      = args.medoid;
    s_count      = 1;
    s_topk_count = 0;
    s_ip_scale   = 0.0f;
  }
  __syncthreads();
  if constexpr (kIp) {
    // The estimator vector is the query prefix, the same for every node.
    float a = 0.0f, b = 0.0f;
    for (uint32_t j = tid; j < pd; j += kSearchBlock) {
      const float v = s_q[j];
      a += v * v;
      if (j < args.coded) {
        s_est[j] = v;
        b += v * v;
      }
    }
    const float2 r = block_sum2<kWarps>(a, b, s_red);
    if (tid == 0) { s_ip_scale = r.y > 0.0f ? sqrtf(r.x / r.y) : 0.0f; }
  }

  const auto slot_of = [](uint32_t id) { return (id * 0x9E3779B1u) >> (32u - kHashBits); };
  const auto lookup  = [&](uint32_t id) -> uint32_t {
    for (uint32_t s = slot_of(id);; s = (s + 1) & (kHashSlots - 1)) {
      const uint32_t key = h_key[s];
      if (key == id) { return h_pos[s]; }
      if (key == kNotFound) { return kNotFound; }
    }
  };

  // ---- Main loop ----
  uint32_t iterations = 0;
  while (args.max_iterations == 0 || iterations < args.max_iterations) {
    // 1. The first candidate not expanded yet.
    if (tid == 0) { s_pos = kNotFound; }
    __syncthreads();
    const uint32_t count = s_count;
    for (uint32_t i = tid; i < count; i += kSearchBlock) {
      if (!(l_id[i] & kExpanded)) {
        atomicMin(&s_pos, i);
        break;
      }
    }
    __syncthreads();
    const uint32_t pos = s_pos;
    if (pos >= count || pos >= args.beam_width) { break; }
    if (args.slack >= 0.0f) {
      // The k-th best of the other candidates; the test is the same in every thread.
      const uint32_t kth = pos < k ? k : k - 1;
      if (kth < count) {
        const float dk = l_dist[kth];
        if (l_dist[pos] >= dk + args.slack * fabsf(dk)) { break; }
      }
    }
    ++iterations;
    const uint32_t u = l_id[pos] & kIdMask;
    __syncthreads();  // every thread has read l_id[pos]
    if (tid == 0) { l_id[pos] |= kExpanded; }

    // 2. Stage u's edges and compute its exact distance.
    const int64_t ub = u;
    for (uint32_t e = tid; e < kDegree; e += kSearchBlock) {
      s_nbr[e]  = args.graph[ub * kDegree + e];
      s_resc[e] = __half2float(args.rescale[ub * kDegree + e]);
      s_mag[e]  = bf16_bits_to_float(args.mag_sq[ub * kDegree + e]);
    }
    for (uint32_t w = tid; w < kWords * kDegree; w += kSearchBlock) {
      s_code[w] = args.codes[ub * (kWords * kDegree) + w];
    }
    for (uint32_t s = tid; s < kHashSlots; s += kSearchBlock) {
      h_key[s] = kNotFound;
    }
    const T* xu = args.dataset + ub * pd;
    float a = 0.0f, b = 0.0f;
    for (uint32_t j = tid; j < pd; j += kSearchBlock) {
      const float x = to_float(xu[j]);
      if constexpr (kIp) {
        a += s_q[j] * x;
      } else {
        const float d = s_q[j] - x;
        a += d * d;
        if (j < args.coded) {
          s_est[j] = d;
          b += d * d;
        }
      }
    }
    const float2 r = block_sum2<kWarps>(a, b, s_red);  // also publishes the staged edges
    float node_scale;
    if constexpr (kIp) {
      node_scale = s_ip_scale;
    } else {
      node_scale = r.y > 0.0f ? 2.0f * sqrtf(r.x / r.y) : 0.0f;
    }
    if (tid == 0) { topk_insert(t_dist, t_id, &s_topk_count, k, u, kIp ? -r.x : r.x); }

    // 3. Estimate the neighbors.
    if (tid < kDegree) {
      const uint32_t v = s_nbr[tid];
      float est        = FLT_MAX;
      uint32_t id      = kInvalidId;
      if (v < args.n_rows) {
        float dot = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kWords; ++w) {
          const uint32_t word = s_code[w * kDegree + tid];
#pragma unroll
          for (uint32_t bit = 0; bit < 32; ++bit) {
            const float x = s_est[w * 32 + bit];
            dot += ((word >> bit) & 1u) ? x : -x;
          }
        }
        dot *= 0.5f;
        const float m    = s_mag[tid];
        const float term = node_scale * sqrtf(m) * s_resc[tid] * dot;
        if constexpr (kIp) {
          est = -(r.x + term);
        } else {
          est = r.x + m - term;
        }
        id = v;
      }
      n_dist[tid] = est;
      n_id[tid]   = id;
    }
    __syncthreads();

    // 4a. Neighbors listed twice in u's edges.
    if (tid < kDegree && n_id[tid] != kInvalidId) {
      const uint32_t id = n_id[tid];
      for (uint32_t s = slot_of(id);; s = (s + 1) & (kHashSlots - 1)) {
        const uint32_t prev = atomicCAS(&h_key[s], kNotFound, id);
        if (prev == kNotFound) {
          h_pos[s] = tid;
          break;
        }
        if (prev == id) {
          n_id[tid] = kInvalidId;
          break;
        }
      }
    }
    __syncthreads();

    // 4b. Copies of listed nodes and of top-k nodes.
    for (uint32_t i = tid; i < count; i += kSearchBlock) {
      const uint32_t raw = l_id[i];
      const uint32_t j   = lookup(raw & kIdMask);
      if (j == kNotFound) { continue; }
      if ((raw & kExpanded) || l_dist[i] <= n_dist[j]) {
        n_id[j] = kInvalidId;
      } else {
        l_id[i] = kDroppedId;  // keeps its estimate, so the list stays sorted
      }
    }
    const uint32_t topk_count = s_topk_count;
    for (uint32_t i = tid; i < topk_count; i += kSearchBlock) {
      const uint32_t j = lookup(t_id[i]);
      if (j != kNotFound) { n_id[j] = kInvalidId; }
    }
    __syncthreads();

    // 5a. Sort the kept new candidates by (estimate, id).
    bool keep    = false;
    float my_d   = 0.0f;
    uint32_t mid = 0;
    if (tid < kDegree) {
      mid  = n_id[tid];
      my_d = n_dist[tid];
      keep = mid != kInvalidId;
    }
    uint32_t rank = 0;
    if (keep) {
      for (uint32_t j = 0; j < kDegree; ++j) {
        const uint32_t oid = n_id[j];
        if (oid == kInvalidId) { continue; }
        const float od = n_dist[j];
        if (od < my_d || (od == my_d && oid < mid)) { ++rank; }
      }
    }
    const uint32_t n_new = __syncthreads_count(keep);
    if (keep) {
      ns_dist[rank] = my_d;
      ns_id[rank]   = mid;
    }

    // 5b. Positions of the list entries that are kept.
    const uint32_t n_chunks = (count + 31) / 32;
    for (uint32_t c = warp; c < n_chunks; c += kWarps) {
      const uint32_t i    = c * 32 + lane;
      const bool kept     = i < count && (l_id[i] & kIdMask) != kDroppedId;
      const uint32_t mask = __ballot_sync(0xFFFFFFFFu, kept);
      if (lane == 0) { c_mask[c] = mask; }
    }
    __syncthreads();
    if (warp == 0) {
      const uint32_t v = lane < n_chunks ? __popc(c_mask[lane]) : 0u;
      uint32_t incl    = v;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const uint32_t t = __shfl_up_sync(0xFFFFFFFFu, incl, o);
        if (lane >= static_cast<uint32_t>(o)) { incl += t; }
      }
      if (lane < n_chunks) { c_pre[lane] = incl - v; }
      if (lane == 31) { s_head_kept = incl; }
    }
    __syncthreads();
    const uint32_t head_kept = s_head_kept;
    const auto kept_before   = [&](uint32_t p) -> uint32_t {
      if (p >= count) { return head_kept; }
      return c_pre[p / 32] + __popc(c_mask[p / 32] & ((1u << (p % 32)) - 1u));
    };

    // 5c. Merge: on equal estimates the listed entry comes first.
    for (uint32_t i = tid; i < count; i += kSearchBlock) {
      const uint32_t raw = l_id[i];
      if ((raw & kIdMask) == kDroppedId) { continue; }
      const float d = l_dist[i];
      uint32_t lo = 0, hi = n_new;
      while (lo < hi) {
        const uint32_t m = (lo + hi) / 2;
        if (ns_dist[m] < d) {
          lo = m + 1;
        } else {
          hi = m;
        }
      }
      const uint32_t dst = kept_before(i) + lo;
      if (dst < cap) {
        x_dist[dst] = d;
        x_id[dst]   = raw;
      }
    }
    for (uint32_t j = tid; j < n_new; j += kSearchBlock) {
      const float d = ns_dist[j];
      uint32_t lo = 0, hi = count;
      while (lo < hi) {
        const uint32_t m = (lo + hi) / 2;
        if (l_dist[m] <= d) {
          lo = m + 1;
        } else {
          hi = m;
        }
      }
      const uint32_t dst = j + kept_before(lo);
      if (dst < cap) {
        x_dist[dst] = d;
        x_id[dst]   = ns_id[j];
      }
    }
    __syncthreads();
    const uint32_t new_count = min(head_kept + n_new, cap);
    for (uint32_t i = tid; i < new_count; i += kSearchBlock) {
      l_dist[i] = x_dist[i];
      l_id[i]   = x_id[i];
    }
    if (tid == 0) { s_count = new_count; }
    // The barrier at the top of the loop publishes the list.
  }
  __syncthreads();

  // ---- Re-rank the best candidates that were not expanded ----
  if (args.rerank > 0) {
    if (tid == 0) {
      uint32_t n = 0;
      for (uint32_t i = 0; i < s_count && n < args.rerank; ++i) {
        const uint32_t raw = l_id[i];
        if (!(raw & kExpanded)) { x_id[n++] = raw & kIdMask; }
      }
      s_n_rerank = n;
    }
    __syncthreads();
    const uint32_t n_rr = s_n_rerank;
    for (uint32_t c = warp; c < n_rr; c += kWarps) {
      const float d = warp_exact_distance<T, kIp>(s_q, args.dataset + int64_t{x_id[c]} * pd, pd);
      if (lane == 0) { x_dist[c] = d; }
    }
    __syncthreads();
    if (tid == 0) {
      for (uint32_t c = 0; c < n_rr; ++c) {
        topk_insert(t_dist, t_id, &s_topk_count, k, x_id[c], x_dist[c]);
      }
    }
    __syncthreads();
  }

  // ---- Output ----
  const uint32_t topk_count = s_topk_count;
  const int64_t out_row     = int64_t{blockIdx.x} * k;
  for (uint32_t i = tid; i < k; i += kSearchBlock) {
    uint32_t id = std::numeric_limits<uint32_t>::max();
    float d     = kIp ? -FLT_MAX : FLT_MAX;
    if (i < topk_count) {
      id = t_id[i];
      d  = kIp ? -t_dist[i] : t_dist[i];
    }
    args.out_ids[out_row + i]   = id;
    args.out_dists[out_row + i] = d;
  }
}

template <typename T, uint32_t kDegree, uint32_t kWords, bool kIp>
void launch_search_kernel(const search_kernel_args<T>& args,
                          uint32_t n_queries,
                          size_t smem,
                          cudaStream_t stream)
{
  auto kernel = search_kernel<T, kDegree, kWords, kIp>;
  RAFT_CUDA_TRY(cudaFuncSetAttribute(
    kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
  kernel<<<n_queries, kSearchBlock, smem, stream>>>(args);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename T, uint32_t kDegree, uint32_t kWords>
void dispatch_metric(
  bool ip, const search_kernel_args<T>& args, uint32_t n_queries, size_t smem, cudaStream_t stream)
{
  if (ip) {
    launch_search_kernel<T, kDegree, kWords, true>(args, n_queries, smem, stream);
  } else {
    launch_search_kernel<T, kDegree, kWords, false>(args, n_queries, smem, stream);
  }
}

template <typename T, uint32_t kDegree>
void dispatch_words(uint32_t words,
                    bool ip,
                    const search_kernel_args<T>& args,
                    uint32_t n_queries,
                    size_t smem,
                    cudaStream_t stream)
{
  switch (words) {
    case 1: dispatch_metric<T, kDegree, 1>(ip, args, n_queries, smem, stream); break;
    case 2: dispatch_metric<T, kDegree, 2>(ip, args, n_queries, smem, stream); break;
    case 4: dispatch_metric<T, kDegree, 4>(ip, args, n_queries, smem, stream); break;
    case 8: dispatch_metric<T, kDegree, 8>(ip, args, n_queries, smem, stream); break;
    default: RAFT_FAIL("directional::search: unsupported code width");
  }
}

template <typename T>
void search(raft::resources const& res,
            const search_params& params,
            const index<T, uint32_t>& idx,
            raft::device_matrix_view<const T, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("directional::search");

  const int64_t n_queries = queries.extent(0);
  const int64_t k         = neighbors.extent(1);
  RAFT_EXPECTS(idx.size() > 0, "directional::search: the index is empty");
  RAFT_EXPECTS(queries.extent(1) == idx.dim(),
               "directional::search: queries have %ld columns but the index has dim %u",
               static_cast<long>(queries.extent(1)),
               idx.dim());
  RAFT_EXPECTS(neighbors.extent(0) == n_queries && distances.extent(0) == n_queries &&
                 distances.extent(1) == k,
               "directional::search: neighbors and distances must both be [n_queries, k]");
  RAFT_EXPECTS(k >= 1, "directional::search: k must be at least 1");
  RAFT_EXPECTS(params.beam_width >= k,
               "directional::search: beam_width (%u) must be at least k (%ld)",
               params.beam_width,
               static_cast<long>(k));
  RAFT_EXPECTS(params.beam_width + params.rerank <= kMaxListSize,
               "directional::search: beam_width + rerank must be at most %u",
               kMaxListSize);
  if (n_queries == 0) { return; }

  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  // The per-batch query buffers are small and allocated on every call: take them from the pooled
  // workspace. The large workspace may be unpooled (for example managed memory), which would make
  // each call fault the buffers in again.
  auto mr = raft::resource::get_workspace_resource_ref(res);

  const uint32_t pd  = idx.padded_dim();
  const uint32_t dim = idx.dim();
  const uint32_t cap = params.beam_width + params.rerank;
  const bool ip      = idx.metric() == cuvs::distance::DistanceType::InnerProduct;
  float slack        = -1.0f;
  if (params.adaptive_gamma >= 0.0f) {
    const float g = params.adaptive_gamma;
    // L2 lists hold squared distances: a factor (1 + g) in distance is (1 + g)^2 squared.
    slack = ip ? g : (1.0f + g) * (1.0f + g) - 1.0f;
  }
  const size_t smem = search_smem_bytes(pd, cap, static_cast<uint32_t>(k));

  search_kernel_args<T> args{};
  args.dataset        = idx.rotated_dataset().data_handle();
  args.graph          = idx.graph().data_handle();
  args.codes          = idx.edge_codes().data_handle();
  args.rescale        = idx.edge_rescale().data_handle();
  args.mag_sq         = idx.edge_mag_sq().data_handle();
  args.n_rows         = idx.size();
  args.padded_dim     = pd;
  args.coded          = std::min(idx.rq_dim(), pd);
  args.medoid         = idx.medoid();
  args.k              = static_cast<uint32_t>(k);
  args.beam_width     = params.beam_width;
  args.rerank         = params.rerank;
  args.max_iterations = params.max_iterations;
  args.slack          = slack;

  const int64_t batch = std::clamp<int64_t>(
    kSearchBatchBytes / (2 * int64_t{pd} * static_cast<int64_t>(sizeof(float))), 1, n_queries);
  rmm::device_uvector<float> padded(batch * pd, stream, mr);
  rmm::device_uvector<float> rotated(batch * pd, stream, mr);

  for (int64_t q0 = 0; q0 < n_queries; q0 += batch) {
    const int64_t rows = std::min(batch, n_queries - q0);
    copy_pad_kernel<T, float><<<grid_for(rows * pd), kBlock, 0, stream>>>(
      queries.data_handle() + q0 * dim, dim, dim, padded.data(), pd, rows);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    cuvs::preprocessing::quantize::rabitq::rotate(
      res,
      idx.rotator(),
      raft::make_device_matrix_view<const float, int64_t>(padded.data(), rows, pd),
      raft::make_device_matrix_view<float, int64_t>(rotated.data(), rows, pd));

    args.queries   = rotated.data();
    args.out_ids   = neighbors.data_handle() + q0 * k;
    args.out_dists = distances.data_handle() + q0 * k;
    const auto nq  = static_cast<uint32_t>(rows);
    switch (idx.graph_degree()) {
      case 32: dispatch_words<T, 32>(idx.code_words(), ip, args, nq, smem, stream); break;
      case 64: dispatch_words<T, 64>(idx.code_words(), ip, args, nq, smem, stream); break;
      default: RAFT_FAIL("directional::search: unsupported graph degree %u", idx.graph_degree());
    }
  }
  // The rotated queries are freed on return.
  raft::resource::sync_stream(res);
}

}  // namespace cuvs::neighbors::experimental::directional::detail
