/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "../../detail/range/calibration.cuh"
#include "../../detail/range/owning.cuh"
#include "../../detail/range/pair_sink.cuh"
#include "../../detail/range/probe_plan.cuh"
#include "../../detail/range/range_common.cuh"
#include "../../detail/range/sample_filter.cuh"
#include "common.cuh"
#include "launch.cuh"
#include "level_file.cuh"
#include "prep_kernels.cuh"
#include "rotation.cuh"
#include "row_file.hpp"
#include "search_kernels.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/error.hpp>

#include <cooperative_groups.h>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

namespace rd = cuvs::neighbors::detail::range;

/** Queries per internal batch on the current device (see plan_batch in scan_planner.hpp). */
inline auto batch_queries(const range_search_params& params,
                          int64_t n_rows,
                          uint32_t n_lists,
                          uint32_t padded_dim,
                          uint32_t per_query,
                          int64_t budget) -> int64_t
{
  return plan_batch(params, n_rows, n_lists, padded_dim, per_query, budget, current_scan_device());
}

template <typename T>
void check_search_inputs(const range_search_params& params,
                         const bitplane_index<T, int64_t>& index,
                         raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                         raft::device_vector_view<const float, int64_t> radii,
                         std::optional<raft::device_vector_view<const float, int64_t>> margins)
{
  const int64_t b = queries.extent(0);
  // query indices are 32-bit in the pair sink and the pair keys
  RAFT_EXPECTS(b <= std::numeric_limits<uint32_t>::max(),
               "ivf_rabitq range_search: at most 2^32 - 1 queries per call");
  RAFT_EXPECTS(index.size() > 0, "ivf_rabitq range_search: the index is empty");
  RAFT_EXPECTS(index.rows().has_value() || index.row_file_data() != nullptr,
               "ivf_rabitq range_search: attach the rows first (bitplane_index::update_rows)");
  RAFT_EXPECTS(index.device_levels() == index.n_levels() ||
                 index.level_data(index.device_levels()) != nullptr ||
                 index.level_file_data() != nullptr,
               "ivf_rabitq range_search: attach the refine levels first "
               "(bitplane_index::update_levels)");
  RAFT_EXPECTS(queries.extent(1) == index.dim(),
               "ivf_rabitq range_search: the queries must have the index's dimension");
  RAFT_EXPECTS(radii.extent(0) == 1 || radii.extent(0) == b,
               "ivf_rabitq range_search: radii must hold one radius per query, or a single radius");
  RAFT_EXPECTS(!margins.has_value() || margins->extent(0) == 1 || margins->extent(0) == b,
               "ivf_rabitq range_search: probe margins must hold one margin per query, or one");
  RAFT_EXPECTS(params.failure_probability > 0 && params.failure_probability < 0.5,
               "ivf_rabitq range_search: failure_probability must be in (0, 0.5)");
  RAFT_EXPECTS(params.band_capacity >= 0 && params.max_batch >= 0,
               "ivf_rabitq range_search: band_capacity and max_batch must be >= 0");
  RAFT_EXPECTS(params.max_k >= 0, "ivf_rabitq range_search: max_k must not be negative");
  RAFT_EXPECTS(std::isfinite(params.eta) && params.eta >= 0,
               "ivf_rabitq range_search: eta must be finite and >= 0");
  RAFT_EXPECTS(params.select == cuvs::neighbors::range_select::any ||
                 params.select == cuvs::neighbors::range_select::best,
               "ivf_rabitq range_search: select must be range_select::any or range_select::best");
  RAFT_EXPECTS(params.total_neighbors.extent(0) == 0 || params.total_neighbors.extent(0) == b,
               "ivf_rabitq range_search: total_neighbors must hold one count per query, or be "
               "empty");
}

/**
 * The bits of a supported sample filter (none, or a bitset whose `original_nbits` is 0 or a power
 * of two: the scan tests 32-bit words, see rd::filter_bitset::keep), or throws.
 */
inline auto filter_bits(const cuvs::neighbors::filtering::base_filter& f) -> rd::filter_bitset
{
  const auto b = rd::filter_bits(f, "IVF-RaBitQ");
  RAFT_EXPECTS(b.native_bit_order(),
               "ivf_rabitq range_search: the bitset filter's original_nbits must be 0 or a power "
               "of two (got %lld)",
               static_cast<long long>(b.nbits));
  return b;
}

/**
 * The row (its dataset id, or its position with `by_position`, as unsigned) and the query (`q0` +
 * its index) of every pair of a key buffer.
 */
RAFT_KERNEL pair_rows_kernel(key_source in,
                             int64_t m,
                             const id_map_t* __restrict__ ids,
                             bool by_position,
                             uint64_t* __restrict__ rows,
                             uint32_t* __restrict__ queries,
                             uint32_t q0)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < m;
       i += int64_t{gridDim.x} * blockDim.x) {
    uint32_t q        = 0;
    const int64_t pos = key_position(key_at(in, i, q));
    rows[i]           = static_cast<uint64_t>(by_position ? pos : int64_t{ids[pos]});
    queries[i]        = q0 + q;
  }
}

/**
 * The regroup's count and scatter blocks over a key buffer: blocks of consecutive slots of one
 * query (x), queries (y; both loop past them), at most 1024 blocks in all whatever the buffer's
 * capacity per query, or one per query for more than 1024 queries (65535 at most). They are
 * virtual: the blocks of the cooperative grid take them in turn (see exact_regroup_kernel).
 */
inline auto regroup_grid(const key_source& in) -> dim3
{
  const unsigned y = std::max<unsigned>(1u, std::min<unsigned>(in.n_queries, 65535u));
  const int64_t x  = (int64_t{in.per_query} + 8 * kExactThreads - 1) / (8 * kExactThreads);
  return dim3(static_cast<unsigned>(std::clamp<int64_t>(x, 1, std::max<int64_t>(1, 1024 / y))), y);
}

/**
 * Groups of 32 consecutive keys a warp of the regroup takes per step: their loads, and the
 * scatter's atomics, are independent and in flight together, as the cooperative grid's 4 blocks per
 * SM leave fewer warps to hide them.
 */
constexpr int kRegroupGroups = 4;

/**
 * Pairs per bucket of the exact level's buffer (bucket = position >> kRegroupShift), by the
 * regroup's block (bx, by) of `g` (see regroup_grid): one atomic per bucket and warp group of 32
 * consecutive keys of one query (the level-0 scan appends a list's pairs together, so neighboring
 * keys mostly share a bucket), kRegroupGroups groups per warp step.
 */
__device__ inline void regroup_count(const key_source& in,
                                     unsigned long long* __restrict__ counts,
                                     uint32_t bx,
                                     uint32_t by,
                                     const dim3& g)
{
  constexpr uint32_t kNone = 0xffffffffu;  // no key's bucket (buckets are below 2^23)
  const int lane           = threadIdx.x & 31;
  for (uint32_t q = by; q < in.n_queries; q += g.y) {
    const int64_t n = in.offsets[q + 1] - in.offsets[q];
    const key_t* k  = in.keys + static_cast<int64_t>(q) * in.per_query;
    for (int64_t w = (bx * int64_t{blockDim.x} + (threadIdx.x & ~31u)) * kRegroupGroups; w < n;
         w += int64_t{g.x} * blockDim.x * kRegroupGroups) {
      uint32_t bucket[kRegroupGroups];
#pragma unroll
      for (int j = 0; j < kRegroupGroups; j++) {
        const int64_t i = w + j * 32 + lane;
        bucket[j] = i < n ? static_cast<uint32_t>(key_position(k[i])) >> kRegroupShift : kNone;
      }
#pragma unroll
      for (int j = 0; j < kRegroupGroups; j++) {
        const uint32_t same = __match_any_sync(0xffffffffu, bucket[j]);
        if (bucket[j] != kNone && lane == __ffs(same) - 1) {
          atomicAdd(counts + bucket[j], static_cast<unsigned long long>(__popc(same)));
        }
      }
    }
  }
}

/**
 * The pairs of the exact level's buffer by bucket, by the regroup's block (bx, by) of `g`: pair
 * (query, position) written as `(query << 32) | position` at its bucket's cursor (`starts`,
 * advanced), in no particular order within a bucket. One atomic per bucket and group of 32 keys,
 * kRegroupGroups groups per warp step; the lanes of a bucket write consecutive slots.
 */
__device__ inline void regroup_scatter(const key_source& in,
                                       unsigned long long* __restrict__ starts,
                                       uint64_t* __restrict__ pairs,
                                       uint32_t bx,
                                       uint32_t by,
                                       const dim3& g)
{
  constexpr uint32_t kNone = 0xffffffffu;  // no key's bucket (buckets are below 2^23)
  const int lane           = threadIdx.x & 31;
  for (uint32_t q = by; q < in.n_queries; q += g.y) {
    const int64_t n = in.offsets[q + 1] - in.offsets[q];
    const key_t* k  = in.keys + static_cast<int64_t>(q) * in.per_query;
    for (int64_t w = (bx * int64_t{blockDim.x} + (threadIdx.x & ~31u)) * kRegroupGroups; w < n;
         w += int64_t{g.x} * blockDim.x * kRegroupGroups) {
      uint32_t pos[kRegroupGroups], same[kRegroupGroups];
      bool valid[kRegroupGroups];
      unsigned long long base[kRegroupGroups];
#pragma unroll
      for (int j = 0; j < kRegroupGroups; j++) {
        const int64_t i = w + j * 32 + lane;
        valid[j]        = i < n;
        pos[j]          = valid[j] ? static_cast<uint32_t>(key_position(k[i])) : 0u;
      }
#pragma unroll
      for (int j = 0; j < kRegroupGroups; j++) {
        const uint32_t bucket = valid[j] ? pos[j] >> kRegroupShift : kNone;
        same[j]               = __match_any_sync(0xffffffffu, bucket);
        base[j]               = 0;
        if (valid[j] && lane == __ffs(same[j]) - 1) {
          base[j] = atomicAdd(starts + bucket, static_cast<unsigned long long>(__popc(same[j])));
        }
      }
#pragma unroll
      for (int j = 0; j < kRegroupGroups; j++) {
        const unsigned long long b0 = __shfl_sync(0xffffffffu, base[j], __ffs(same[j]) - 1);
        if (valid[j]) {
          pairs[b0 + __popc(same[j] & ((1u << lane) - 1u))] =
            (static_cast<uint64_t>(q) << 32) | pos[j];
        }
      }
    }
  }
}

/** The regroup's buffers (see exact_regroup_kernel and make_regroup_layout). */
struct regroup_args {
  int64_t n_buckets          = 0;
  unsigned long long* counts = nullptr;  ///< pairs per bucket [n_buckets]
  unsigned long long* starts = nullptr;  ///< first slot per bucket [n_buckets], then its cursor
  uint64_t* pairs            = nullptr;  ///< the regrouped pairs, `flat_pairs` of the exact level
  dim3 blocks;                           ///< the count's and the scatter's blocks (regroup_grid)
};

/**
 * The exact level's pairs `a.in` regrouped by row, then decided (`decide`), in one cooperative
 * grid. The regroup is a counting sort by bucket of 2^kRegroupShift positions into `r.pairs` (=
 * `a.flat_pairs`): the counters cleared, the pairs counted per bucket, the buckets' starts scanned
 * (block 0) and the pairs scattered, separated by grid.sync(). The exact level of the regrouped
 * pairs (exact_pairs) then reads the pairs that share a row close together, so that a row's later
 * reads hit the L2 cache; each pair's decision and distance do not depend on the order, so the
 * answer is the per-query level's. Only when the pairs read at least `a.regroup_min_bytes` of rows
 * (regroup_taken): every block reads the same count, and below it the whole grid exits at once
 * (the per-query exact_kernel, launched after it, then decides the pairs). The test hook
 * `a.regroup_probe` (null: none) adds the batch's exact-level pair count to [1]. At most 64
 * registers, so that 4 blocks fit on an SM, as for exact_kernel: the regrouped pairs pay off only
 * at the same occupancy. Launched by launch_exact_regroup only.
 */
template <typename T>
RAFT_KERNEL __launch_bounds__(kExactThreads, 4)
  exact_regroup_kernel(exact_args<T> a, regroup_args r, bool decide)
{
  using scan_t = cub::BlockScan<unsigned long long, kExactThreads>;
  __shared__ typename scan_t::TempStorage scan_tmp;
  auto grid = cooperative_groups::this_grid();
  if (a.regroup_probe != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
    atomicAdd(a.regroup_probe + 1, static_cast<unsigned long long>(key_count(a.in)));
  }
  if (!regroup_taken(a.in, uint64_t{a.dim} * sizeof(T), a.regroup_min_bytes)) {
    return;  // the whole grid: every block reads the same count
  }
  const int64_t thread    = blockIdx.x * int64_t{blockDim.x} + threadIdx.x;
  const int64_t n_threads = int64_t{gridDim.x} * blockDim.x;
  for (int64_t i = thread; i < r.n_buckets; i += n_threads) {
    r.counts[i] = 0;
  }
  grid.sync();
  const uint32_t n_blocks = r.blocks.x * r.blocks.y;
  for (uint32_t vb = blockIdx.x; vb < n_blocks; vb += gridDim.x) {
    regroup_count(a.in, r.counts, vb % r.blocks.x, vb / r.blocks.x, r.blocks);
  }
  grid.sync();
  if (blockIdx.x == 0) {  // starts[i] = counts[0] + ... + counts[i - 1], each thread a range
    const int64_t n        = r.n_buckets;
    const int64_t per      = (n + kExactThreads - 1) / kExactThreads;
    const int64_t lo       = threadIdx.x * per < n ? threadIdx.x * per : n;
    const int64_t hi       = lo + per < n ? lo + per : n;
    unsigned long long sum = 0;
    for (int64_t i = lo; i < hi; i++) {
      sum += r.counts[i];
    }
    unsigned long long start = 0;
    scan_t(scan_tmp).ExclusiveSum(sum, start);
    for (int64_t i = lo; i < hi; i++) {
      r.starts[i] = start;
      start += r.counts[i];
    }
  }
  grid.sync();
  for (uint32_t vb = blockIdx.x; vb < n_blocks; vb += gridDim.x) {
    regroup_scatter(a.in, r.starts, r.pairs, vb % r.blocks.x, vb / r.blocks.x, r.blocks);
  }
  if (!decide) { return; }
  grid.sync();
  exact_pairs<T, exact_input::flat, false>(a);
}

/** Logs, once per process, that a regroup's cooperative launch failed (debug level). */
inline void log_regroup_launch_failure(cudaError_t err)
{
  static std::once_flag once;
  std::call_once(once, [err]() {
    RAFT_LOG_DEBUG(
      "ivf_rabitq range_search: the exact level's regroup could not be launched cooperatively "
      "(%s); its pairs are decided query by query",
      cudaGetErrorString(err));
  });
}

/**
 * The errors of a cooperative launch the device cannot take as configured (no cooperative launch, a
 * grid larger than it holds at once, too few resources): the regroup falls back on these only.
 */
inline auto regroup_launch_fallback(cudaError_t err) -> bool
{
  return err == cudaErrorCooperativeLaunchTooLarge || err == cudaErrorNotSupported ||
         err == cudaErrorNotPermitted || err == cudaErrorLaunchOutOfResources ||
         err == cudaErrorInvalidConfiguration;
}

/**
 * Launches exact_regroup_kernel for `a` and `r` (`a.flat_pairs` = `r.pairs`) cooperatively, as
 * grid.sync() needs, on a grid of the kernel's resident blocks per SM times the SM count
 * (persistent_grid, from the occupancy API), the most cudaLaunchCooperativeKernel takes (CUDA
 * Runtime API). CUDA guarantees that a successful cooperative launch is atomic, the grid's blocks
 * all launch, and that they can synchronize across the grid (CUDA 13 Programming Guide, 4.4.8.1).
 * It does not document how the launch is scheduled beside other streams' work; that such work
 * (another search's cooperative launch included) can only delay the grid follows from that
 * guarantee, and the concurrent-search test exercises it. Returns false and launches nothing when
 * the device cannot take the launch as configured (regroup_launch_fallback; `simulated`, the unit
 * tests' hook, stands for the launch's result): the error is cleared and logged once at debug
 * level, and the caller decides the pairs query by query. Any other error, such as an earlier
 * launch's that the call returns, is thrown.
 */
template <typename T>
auto launch_exact_regroup(raft::resources const& res,
                          exact_args<T> a,
                          regroup_args r,
                          bool decide,
                          cudaError_t simulated = cudaSuccess) -> bool
{
  int dev = 0, cooperative = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, dev));
  cudaError_t err = cooperative == 0 ? cudaErrorNotSupported : simulated;
  if (cooperative != 0 && simulated == cudaSuccess) {
    const auto* kernel = reinterpret_cast<const void*>(exact_regroup_kernel<T>);
    const dim3 grid(persistent_grid(kernel, kExactThreads, 0));
    const auto stream = raft::resource::get_cuda_stream(res).get();
    void* args[]      = {&a, &r, &decide};
    err = cudaLaunchCooperativeKernel(kernel, grid, dim3(kExactThreads), args, 0, stream);
    if (err == cudaSuccess) { return true; }
  }
  if (!regroup_launch_fallback(err)) { RAFT_CUDA_TRY(err); }
  (void)cudaGetLastError();  // a configuration error is not sticky
  log_regroup_launch_failure(err);
  return false;
}

/**
 * The regroup alone, by the library's exact_regroup_kernel<float> without the exact level (exported
 * for the unit tests), every batch regrouped: the pairs of `in` into `pairs` by bucket
 * (`n_buckets`, see make_regroup_layout). Returns false when the cooperative launch fell back (see
 * launch_exact_regroup).
 */
CUVS_EXPORT auto regroup_exact_pairs(raft::resources const& res,
                                     const key_source& in,
                                     int64_t n_buckets,
                                     unsigned long long* counts,
                                     unsigned long long* starts,
                                     uint64_t* pairs) -> bool;

/** 1 where the sorted rows start a new row, else 0. */
RAFT_KERNEL row_heads_kernel(const uint64_t* __restrict__ sorted,
                             int64_t m,
                             int64_t* __restrict__ heads)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < m;
       i += int64_t{gridDim.x} * blockDim.x) {
    heads[i] = (i == 0 || sorted[i] != sorted[i - 1]) ? 1 : 0;
  }
}

/** The distinct rows of the sorted rows, by their slots (1 + the row's index among them). */
RAFT_KERNEL distinct_rows_kernel(const uint64_t* __restrict__ sorted,
                                 const int64_t* __restrict__ slots,
                                 int64_t m,
                                 int64_t* __restrict__ distinct)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < m;
       i += int64_t{gridDim.x} * blockDim.x) {
    if (i == 0 || sorted[i] != sorted[i - 1]) {
      distinct[slots[i] - 1] = static_cast<int64_t>(sorted[i]);
    }
  }
}

/**
 * bounds[c] = the first sorted pair whose row is in chunk c (the distinct rows
 * [c * rows_per_chunk, (c + 1) * rows_per_chunk)), for c = 0 .. n_chunks (bounds[n_chunks] = m).
 */
RAFT_KERNEL chunk_bounds_kernel(const int64_t* __restrict__ slots,
                                int64_t m,
                                int64_t rows_per_chunk,
                                int64_t n_chunks,
                                int64_t* __restrict__ bounds)
{
  const int64_t c = blockIdx.x * int64_t{blockDim.x} + threadIdx.x;
  if (c > n_chunks) { return; }
  const int64_t first = c * rows_per_chunk + 1;  // the chunk's first slot
  int64_t lo = 0, hi = m;                        // the first pair with slots >= first
  while (lo < hi) {
    const int64_t mid = (lo + hi) / 2;
    if (slots[mid] < first) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  bounds[c] = c == n_chunks ? m : lo;
}

/**
 * Optional device-side counters of a search, for the unit tests (see trace_range_search; not part
 * of the public API): `level_counts` receives the number of pairs each code level passed on (index
 * l for level l; the last level's count is the pairs the exact level received, with the accepted
 * pairs in exact mode), copied asynchronously by every batch (so the last batch's, when there are
 * several). `file_rows` (host) is increased by the rows the exact level reads from a row file.
 */
struct search_trace {
  int64_t* level_counts = nullptr;  ///< [n_levels]
  int64_t* file_rows    = nullptr;  ///< host, [1]
};

/** One block: offsets[i] = sum of min(counts[j], per_query) for j < i, for i = 0..n. */
constexpr int kBandScanThreads = 256;

RAFT_KERNEL __launch_bounds__(kBandScanThreads)
  band_offsets_kernel(const unsigned long long* __restrict__ counts,
                      uint32_t n,
                      uint32_t per_query,
                      int64_t* __restrict__ offsets)
{
  using scan_t = cub::BlockScan<int64_t, kBandScanThreads>;
  __shared__ typename scan_t::TempStorage tmp;
  __shared__ int64_t carry;
  if (threadIdx.x == 0) { carry = 0; }
  __syncthreads();
  for (uint32_t base = 0; base < n; base += kBandScanThreads) {
    const uint32_t i = base + threadIdx.x;
    const int64_t v  = i < n ? static_cast<int64_t>(min(counts[i], 1ull * per_query)) : 0;
    int64_t excl = 0, total = 0;
    scan_t(tmp).ExclusiveSum(v, excl, total);
    if (i < n) { offsets[i] = carry + excl; }
    __syncthreads();
    if (threadIdx.x == 0) { carry += total; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { offsets[n] = carry; }
}

/**
 * Sub-arrays of one workspace allocation: `add` reserves an aligned range of `n` elements and
 * returns its byte offset; `at` gives its address once the allocation exists. A search takes its
 * per-batch arrays from one allocation (one workspace call instead of one per array).
 */
struct carve_layout {
  static constexpr size_t kAlign = 256;
  size_t bytes                   = 0;
  template <typename T>
  auto add(size_t n) -> size_t
  {
    const size_t off = bytes;
    bytes            = (bytes + n * sizeof(T) + kAlign - 1) / kAlign * kAlign;
    return off;
  }
  template <typename T>
  static auto at(uint8_t* base, size_t off) -> T*
  {
    return reinterpret_cast<T*>(base + off);
  }
};

/** One per-query buffer of pair keys between levels (see key_sink / key_source). */
struct band {
  key_t* keys                = nullptr;
  unsigned long long* counts = nullptr;
  int64_t* offsets           = nullptr;
  float2* intervals          = nullptr;  ///< optional, see key_sink::intervals
  uint32_t n                 = 0;
  uint32_t pq                = 0;
  size_t keys_off = 0, counts_off = 0, offsets_off = 0, intervals_off = 0;
  bool with_intervals = false;

  /** Reserve the buffers of `n_queries` queries in a workspace layout (with score intervals). */
  band(carve_layout& layout, int64_t n_queries, uint32_t per_query, bool intervals = false)
    : n(static_cast<uint32_t>(n_queries)), pq(per_query), with_intervals(intervals)
  {
    keys_off    = layout.add<key_t>(static_cast<size_t>(n_queries) * per_query);
    counts_off  = layout.add<unsigned long long>(n_queries);
    offsets_off = layout.add<int64_t>(n_queries + 1);
    if (intervals) {
      intervals_off = layout.add<float2>(static_cast<size_t>(n_queries) * per_query);
    }
  }
  void attach(uint8_t* base)
  {
    keys      = carve_layout::at<key_t>(base, keys_off);
    counts    = carve_layout::at<unsigned long long>(base, counts_off);
    offsets   = carve_layout::at<int64_t>(base, offsets_off);
    intervals = with_intervals ? carve_layout::at<float2>(base, intervals_off) : nullptr;
  }
  void reset(cudaStream_t stream)
  {
    RAFT_CUDA_TRY(cudaMemsetAsync(counts, 0, sizeof(unsigned long long) * n, stream));
  }
  /** The flat view, after the level writing it has run. */
  void finish(cudaStream_t stream)
  {
    band_offsets_kernel<<<1, kBandScanThreads, 0, stream>>>(counts, n, pq, offsets);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  [[nodiscard]] auto sink() const -> key_sink { return key_sink{keys, counts, pq, intervals}; }
  [[nodiscard]] auto source() const -> key_source { return key_source{keys, offsets, pq, n}; }
};

/**
 * Under a cap with lower-bound counts: a query that already holds max_k decided pairs leaves a
 * level's buffer of undecided pairs (its count becomes 0, so the flat view built from the buffer
 * holds none of its pairs, and no later level, nor the file gather, reads them), and is marked
 * stopped (its count is then a lower bound).
 */
RAFT_KERNEL stop_full_kernel(unsigned long long* __restrict__ counts,
                             uint32_t n,
                             const unsigned long long* __restrict__ decided,
                             unsigned long long max_k,
                             unsigned int* __restrict__ stopped)
{
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && decided[i] >= max_k && counts[i] > 0) {
    counts[i]  = 0;
    stopped[i] = 1u;
  }
}

/** stop_full_kernel over the buffer `keys` of the queries of `out` (a no-op without the cap). */
inline void stop_full_queries(const key_sink& keys,
                              uint32_t n,
                              const accept_sink& out,
                              cudaStream_t stream)
{
  if (out.v.max_k == 0 || !out.v.lower_bound_totals || n == 0) { return; }
  stop_full_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
    keys.counts, n, out.v.query_counts + out.q0, out.v.max_k, out.v.stopped + out.q0);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** Threads of prune_kernel (one block per query). */
constexpr int kPruneThreads = 256;

/**
 * range_select::best under a cap, before the exact level, for one query of the batch (a block):
 * B, the max_k-th largest lower bound of the code-accepted pairs (lower >= t_strict, which the
 * exact rule keeps; with eta > 0 a pair accepted within eta of t counts as undecided here) of the
 * exact level's buffer, by radix selection. At least max_k pairs are then in range with a score of
 * at least B (as code levels decide), so a pair whose upper bound is below B - 2 e (e bounds the
 * exact level's rounding of an in-range score: the returned distances) ranks after them, and
 * leaves the buffer: it takes no row read. A code-accepted pair that leaves is still counted as in
 * range; with `exact_totals` only those leave (the other pairs are decided at their rows), else a
 * query that loses an undecided pair is marked stopped (its count is a lower bound). A query with
 * fewer than max_k accepted pairs keeps them all.
 */
RAFT_KERNEL __launch_bounds__(kPruneThreads) prune_kernel(key_sink in,
                                                          const query_params* __restrict__ qp,
                                                          uint32_t max_k,
                                                          int metric,
                                                          double gamma_dim,
                                                          const float* __restrict__ center_norms,
                                                          const float* __restrict__ residual_norms,
                                                          uint32_t n_lists,
                                                          bool exact_totals,
                                                          accept_sink out)
{
  using scan_t = cub::BlockScan<int, kPruneThreads>;
  __shared__ typename scan_t::TempStorage tmp;
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_prefix, s_mask, s_rank;
  __shared__ bool s_ok;
  __shared__ float s_xmax;
  __shared__ unsigned long long s_out, s_accepted_out, s_undecided_out;
  const uint32_t q   = blockIdx.x;
  const uint64_t m   = min(in.counts[q], static_cast<unsigned long long>(in.per_query));
  const int64_t base = static_cast<int64_t>(q) * in.per_query;
  const float t_in   = qp[q].t_strict;  // t_in at eta 0
  if (threadIdx.x == 0) {
    s_prefix = 0;
    s_mask   = 0;
    s_rank   = max_k;
    s_ok     = true;
  }
  // the order key of a lower bound: the largest first
  auto order = [](float v) -> uint32_t {
    const uint32_t b = __float_as_uint(v);
    return ~((b & 0x80000000u) != 0 ? ~b : b | 0x80000000u);
  };
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += kPruneThreads) {
      hist[i] = 0;
    }
    __syncthreads();
    const uint32_t prefix = s_prefix, mask = s_mask;
    for (uint64_t i = threadIdx.x; i < m; i += kPruneThreads) {
      const float lo = in.intervals[base + i].x;
      if (!(lo >= t_in)) { continue; }
      const uint32_t key = order(lo);
      if ((key & mask) == prefix) { atomicAdd(hist + ((key >> shift) & 255u), 1u); }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t below = 0;
      int d          = 0;
      while (d < 256 && below + hist[d] < s_rank) {
        below += hist[d];
        d++;
      }
      if (d == 256) {
        s_ok = false;  // fewer than max_k accepted pairs
      } else {
        s_rank -= below;
        s_prefix |= static_cast<uint32_t>(d) << shift;
        s_mask |= 255u << shift;
      }
    }
    __syncthreads();
    if (!s_ok) { return; }
  }
  // B, and the bound on the rounding of the exact level's in-range scores (see exact_decide)
  const uint32_t kb = ~s_prefix;
  const float bound = __uint_as_float((kb & 0x80000000u) != 0 ? kb & 0x7fffffffu : ~kb);
  const double g    = gamma_dim + 0x1p-22 + 8.0 * 0x1p-24;
  double e          = 0;
  if (metric == 2) {
    e = g * static_cast<double>(qp[q].radius);  // squared L2: relative to the distance
  } else if (metric == 1) {
    e = 4.0 * g;  // cosine: of the fp32 cosine
  } else {
    if (threadIdx.x == 0) { s_xmax = 0.f; }
    __syncthreads();
    float xm = 0.f;
    for (uint32_t l = threadIdx.x; l < n_lists; l += kPruneThreads) {
      xm = fmaxf(xm, __fadd_ru(center_norms[l], residual_norms[l]));
    }
    atomicMax(reinterpret_cast<unsigned int*>(&s_xmax), __float_as_uint(xm));  // xm >= 0
    __syncthreads();
    e = g * static_cast<double>(qp[q].qn) * static_cast<double>(s_xmax);  // <q, x>: g |q| |x|
  }
  const float tau = __double2float_rd(static_cast<double>(bound) - 2.0 * e * (1.0 + 1e-6));
  if (!(tau > -cuda::std::numeric_limits<float>::infinity())) { return; }
  if (threadIdx.x == 0) {
    s_out           = 0;
    s_accepted_out  = 0;
    s_undecided_out = 0;
  }
  __syncthreads();
  // the kept pairs to the front of the query's buffer (a chunk is read before it is written)
  for (uint64_t c0 = 0; c0 < m; c0 += kPruneThreads) {
    const uint64_t i = c0 + threadIdx.x;
    const bool valid = i < m;
    key_t key        = 0;
    float2 iv        = make_float2(0.f, 0.f);
    if (valid) {
      key = in.keys[base + i];
      iv  = in.intervals[base + i];
    }
    const bool accepted = valid && iv.x >= t_in;
    const bool keep     = valid && !(iv.y < tau && (accepted || !exact_totals));
    int excl = 0, total = 0;
    scan_t(tmp).ExclusiveSum(keep ? 1 : 0, excl, total);
    __syncthreads();
    if (keep) {
      in.keys[base + s_out + excl]      = key;
      in.intervals[base + s_out + excl] = iv;
    } else if (valid) {
      atomicAdd(accepted ? &s_accepted_out : &s_undecided_out, 1ull);
    }
    __syncthreads();
    if (threadIdx.x == 0) { s_out += static_cast<unsigned long long>(total); }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    in.counts[q] = s_out;  // the query's lost pairs, if any, are marked in the sink already
    if (s_accepted_out > 0) { atomicAdd(out.v.query_counts + out.q0 + q, s_accepted_out); }
    if (s_undecided_out > 0) { out.v.stopped[out.q0 + q] = 1u; }
  }
}

/** Two CUDA events (no timing), destroyed with the object. */
struct event_pair {
  cudaEvent_t e[2] = {nullptr, nullptr};
  event_pair()
  {
    for (auto& x : e) {
      RAFT_CUDA_TRY(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
    }
  }
  event_pair(const event_pair&)                    = delete;
  auto operator=(const event_pair&) -> event_pair& = delete;
  ~event_pair()
  {
    for (auto x : e) {
      if (x != nullptr) { cudaEventDestroy(x); }
    }
  }
};

/**
 * Launch the exact level for `ea`: compiled for rows gathered from a file or not
 * (`ea.pair_bounds`), and for a sink that refuses pairs or not. With `ea.flat_pairs` (after
 * launch_exact_regroup), the per-query level exits at once when the regroup was taken.
 */
template <typename T>
void launch_exact_kernel(raft::resources const& res, const exact_args<T>& ea)
{
  auto stream = raft::resource::get_cuda_stream(res);
  auto launch = [&](auto kernel) {
    const int grid = persistent_grid(reinterpret_cast<const void*>(kernel), kExactThreads, 0);
    kernel<<<grid, kExactThreads, 0, stream.get()>>>(ea);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  };
  const bool gathered = ea.pair_bounds != nullptr, refusing = ea.accept.refusing();
  if (ea.flat_pairs != nullptr) {
    RAFT_EXPECTS(!gathered && !refusing,
                 "ivf_rabitq range_search: the regrouped exact level takes rows in device memory "
                 "and a sink without a cap or a bound");
    // the device decides (regroup_taken): the regroup's kernel decided the pairs, or this does
    launch(exact_kernel<T, false, false>);
  } else if (gathered) {
    launch(refusing ? exact_kernel<T, true, true> : exact_kernel<T, true, false>);
  } else {
    launch(refusing ? exact_kernel<T, false, true> : exact_kernel<T, false, false>);
  }
}

/**
 * The exact level of pairs whose rows are read from a file: `m` pairs given by their dataset rows
 * `rows_in` and their queries `queries_in` (indices into `ea`'s query arrays). The pairs are sorted
 * by row on the device and their distinct rows read in chunks of consecutive rows. Each chunk takes
 * at most an eighth of the free workspace on the device (at least 1 MiB), and at most the row
 * file's chunk limit of pinned staging. Two chunks are in flight: while one is copied to the device
 * and decided, the next is read. A pair is decided once, in its row's chunk; the answer does not
 * depend on the chunks. The stream is synchronized to plan the reads, before a staging buffer is
 * reused, and at the end. `launch_exact` launches the exact level of `ea` for a chunk; `rows_read`
 * (host, or null) is increased by the distinct rows read.
 */
template <typename T, typename Launch>
void gather_and_decide(raft::resources const& res,
                       const bitplane_index<T, int64_t>& index,
                       row_file_source& file,
                       const uint64_t* rows_in,
                       const uint32_t* queries_in,
                       int64_t m,
                       exact_args<T>& ea,
                       Launch&& launch_exact,
                       int64_t* rows_read = nullptr)
{
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> stage("ivf_rabitq::range::gather");
  auto stream = raft::resource::get_cuda_stream(res);
  auto mr     = raft::resource::get_workspace_resource_ref(res);
  if (m == 0) { return; }
  // the pairs' rows and queries, sorted by row
  int end_bit = 1;
  while (end_bit < 64 && (uint64_t{1} << end_bit) < static_cast<uint64_t>(index.size())) {
    end_bit++;
  }
  rmm::device_uvector<uint64_t> rows(m, stream, mr);
  rmm::device_uvector<uint32_t> queries(m, stream, mr);
  {
    size_t temp_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                  temp_bytes,
                                                  rows_in,
                                                  rows.data(),
                                                  queries_in,
                                                  queries.data(),
                                                  m,
                                                  0,
                                                  end_bit,
                                                  stream.get()));
    rmm::device_buffer temp(temp_bytes, stream, mr);
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(temp.data(),
                                                  temp_bytes,
                                                  rows_in,
                                                  rows.data(),
                                                  queries_in,
                                                  queries.data(),
                                                  m,
                                                  0,
                                                  end_bit,
                                                  stream.get()));
  }
  // the slot of every pair's row: 1 + its index among the distinct rows
  rmm::device_uvector<int64_t> slots(m, stream, mr);
  {
    rmm::device_uvector<int64_t> heads(m, stream, mr);
    row_heads_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(rows.data(), m, heads.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    size_t temp_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
      nullptr, temp_bytes, heads.data(), slots.data(), m, stream.get()));
    rmm::device_buffer temp(temp_bytes, stream, mr);
    RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
      temp.data(), temp_bytes, heads.data(), slots.data(), m, stream.get()));
  }
  int64_t n_ids = 0;
  raft::copy(&n_ids, slots.data() + m - 1, 1, stream);
  raft::resource::sync_stream(res);
  if (rows_read != nullptr) { *rows_read += n_ids; }
  // the distinct rows, on the host for the read plans (pinned when the pool takes them)
  const uint64_t id_bytes = sizeof(int64_t) * static_cast<uint64_t>(n_ids);
  row_file_source::lease id_lease;
  std::vector<int64_t> id_vector;
  int64_t* ids = nullptr;
  if (id_bytes <= row_file_source::kMaxPooledBuffer) {
    id_lease = file.acquire(id_bytes);
    ids      = reinterpret_cast<int64_t*>(id_lease.data());
  } else {
    id_vector.resize(n_ids);
    ids = id_vector.data();
  }
  {
    rmm::device_uvector<int64_t> distinct(n_ids, stream, mr);
    distinct_rows_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(
      rows.data(), slots.data(), m, distinct.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    raft::copy(ids, distinct.data(), n_ids, stream);
  }
  // the chunks: their pairs' bounds
  constexpr uint64_t kAlign = 256;
  constexpr uint64_t kPage  = cuvs::util::file_record_reader::kAlignment;
  const uint64_t row_bytes  = file.reader.record_bytes();
  // an upper bound of a row's staging (its aligned extent) and offset
  const uint64_t per_row = (row_bytes + kPage - 1) / kPage * kPage + kPage + sizeof(uint64_t);
  const uint64_t budget  = std::min<uint64_t>(
    file.chunk_bytes_limit(),
    std::max<uint64_t>(uint64_t{1} << 20, raft::resource::get_workspace_free_bytes(res) / 8));
  const int64_t chunk_rows =
    budget > kAlign + per_row ? static_cast<int64_t>((budget - kAlign) / per_row) : 1;
  const int64_t n_chunks = (n_ids + chunk_rows - 1) / chunk_rows;
  rmm::device_uvector<int64_t> bounds(n_chunks + 1, stream, mr);
  chunk_bounds_kernel<<<grid_for(n_chunks + 1, 256), 256, 0, stream.get()>>>(
    slots.data(), m, chunk_rows, n_chunks, bounds.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  raft::resource::sync_stream(res);
  ea.pair_bounds  = bounds.data();
  ea.pair_rows    = rows.data();
  ea.pair_queries = queries.data();
  ea.pair_slots   = slots.data();
  // two chunks in flight: chunk c uses staging[c % 2] and device[c % 2] until done[c % 2]
  row_file_source::lease staging[2];
  rmm::device_uvector<uint8_t> device[2] = {rmm::device_uvector<uint8_t>(0, stream, mr),
                                            rmm::device_uvector<uint8_t>(0, stream, mr)};
  event_pair done;
  try {
    for (int64_t c = 0; c < n_chunks; c++) {
      const int k = static_cast<int>(c & 1);
      if (c >= 2) { RAFT_CUDA_TRY(cudaEventSynchronize(done.e[k])); }
      const int64_t c0        = c * chunk_rows;
      const auto n            = static_cast<uint64_t>(std::min(chunk_rows, n_ids - c0));
      const auto gather       = file.reader.make_plan(ids + c0, n);
      const uint64_t offs_off = (gather.staging_bytes + kAlign - 1) / kAlign * kAlign;
      const uint64_t bytes    = offs_off + sizeof(uint64_t) * n;
      if (staging[k].size() < bytes) { staging[k] = file.acquire(bytes); }
      file.reader.read(gather, staging[k].data());
      auto* offsets = reinterpret_cast<uint64_t*>(staging[k].data() + offs_off);
      for (uint64_t i = 0; i < n; i++) {
        offsets[i] = gather.record_offsets[i] / sizeof(T);
      }
      if (device[k].size() < bytes) { device[k].resize(bytes, stream); }
      raft::copy(device[k].data(), staging[k].data(), bytes, stream);
      ea.rows        = reinterpret_cast<const T*>(device[k].data());
      ea.row_offsets = reinterpret_cast<const uint64_t*>(device[k].data() + offs_off);
      ea.pair_bounds = bounds.data() + c;
      ea.slot0       = c0 + 1;
      launch_exact();
      RAFT_CUDA_TRY(cudaEventRecord(done.e[k], stream.get()));
    }
  } catch (...) {
    cudaStreamSynchronize(stream.get());  // the copies out of the staging buffers
    throw;
  }
  raft::resource::sync_stream(res);  // before the staging buffers return to the pool
}

/**
 * What the deferred exact level of the range-search calls on this thread held since the tests last
 * reset it (a public call may run several internal calls, as the owning form's reruns):
 * `peak_bytes`, the most bytes of prepared queries and pending pairs; `peak_share`, the largest
 * share of the budget (a quarter of the free workspace at the start of the call) that the window
 * and the pairs of the batches before the current one took; `peak_alloc_share`, the largest share
 * the buffers' capacities took (the window's capacity in queries and the pairs' capacity, counted
 * as the budget counts them, without the current batch's own pairs); `windows`, the gathers of a
 * window's pairs; and the counts below.
 */
struct deferred_stats {
  uint64_t peak_bytes     = 0;
  double peak_share       = 0;
  double peak_alloc_share = 0;
  int64_t windows         = 0;
  int64_t releases        = 0;  ///< old windows' buffers released by a new window
  int64_t shrinks         = 0;  ///< buffers shrunk to their contents to make room for the other's
  int64_t capped_batches  = 0;  ///< planned batch sizes capped at what one window holds

  /** Add a call's stats (the peaks of all, the sums of the counts). */
  void merge(const deferred_stats& o) noexcept
  {
    peak_bytes       = std::max(peak_bytes, o.peak_bytes);
    peak_share       = std::max(peak_share, o.peak_share);
    peak_alloc_share = std::max(peak_alloc_share, o.peak_alloc_share);
    windows += o.windows;
    releases += o.releases;
    shrinks += o.shrinks;
    capped_batches += o.capped_batches;
  }
};
/** This thread's deferred_stats (exported for the unit tests). */
CUVS_EXPORT auto last_deferred_stats() -> deferred_stats&;

/**
 * The regroup of the exact level's pairs by row on this thread (exported for the unit tests):
 * `mode` -1 the gate (`range_search_params::exact_regroup`, rows in device memory, a sink without
 * a cap or a bound, a stream that is not being captured, at least kRegroupMinQueries queries in the
 * batch), 0 never, 1 the gate at any batch size, with or without `exact_regroup`; `min_bytes` the
 * device-side threshold (regroup_taken; -1: kRegroupMinBytes); `simulate_oom` makes its allocation
 * fail (rmm::bad_alloc); `simulate_launch_error` (not cudaSuccess) stands for its cooperative
 * launch's result, without a launch (see launch_exact_regroup); `probe` (null: none) two device
 * counters: [0] the exact-level launches that decided regrouped pairs, [1] the exact-level pairs of
 * the batches whose regroup was launched. Counted since the tests last reset it: the batches whose
 * regroup was launched (the device then decides), those whose regroup could not be allocated, those
 * whose regroup could not be launched, and the bytes of the last regroup's allocation.
 */
struct regroup_control {
  int mode                          = -1;
  int64_t min_bytes                 = -1;
  bool simulate_oom                 = false;
  cudaError_t simulate_launch_error = cudaSuccess;
  unsigned long long* probe         = nullptr;
  int64_t batches                   = 0;
  int64_t fallbacks                 = 0;
  int64_t launch_fallbacks          = 0;
  uint64_t bytes                    = 0;
};
/** This thread's regroup_control (exported for the unit tests). */
CUVS_EXPORT auto exact_regroup_control() -> regroup_control&;

/**
 * The exact level of a range-search call with file rows, deferred to the end of the call. The call
 * runs as internal batches of queries (`batch_queries`), whose pairs share rows: decided batch by
 * batch, a row two batches need is read twice. Instead, each batch appends its exact-level pairs
 * (their dataset rows, read through the id map, and their queries) and its prepared queries, and
 * `decide` gathers the distinct rows of all of them once. The queries of the batches are disjoint,
 * so deciding a batch's pairs later gives the same answer.
 *
 * Memory: the prepared queries of a window of consecutive batches (`query_bytes()` each) and the
 * pending pairs (about 64 bytes each with the gather's sort) are bounded by a quarter of the free
 * workspace at the start of the call. A batch whose queries would pass it decides the pending pairs
 * and starts a new window first (`begin_batch`, outside the batch's out-of-memory retry, as any
 * gather is); a batch whose pairs would pass it decides the pairs before it, and its own pairs
 * (bounded by its undecided-pair buffers) come on top until the next batch. A deferred call's
 * internal batches hold at most `max_window_queries()` queries, so one batch's window fits too.
 * The buffers' capacities obey the same bound: they grow geometrically up to what the budget
 * leaves next to the other buffers' capacity, the other buffers shrink to their content when the
 * content alone needs it, and a new window releases the old window's buffers. While a buffer grows,
 * its old and new allocations coexist for the copy. The window grows inside the batch's retry,
 * before the batch pushes a pair (`reserve`); the pair buffers grow in `append`, after the batch's
 * scan, where an allocation failure fails the call (a batch that has pushed pairs is not retried).
 */
template <typename T>
struct deferred_exact {
  static constexpr uint64_t kBytesPerPair = 64;

  deferred_exact(raft::resources const& res,
                 const float* call_queries,
                 uint32_t dim,
                 uint32_t padded_dim)
    : dim(dim),
      pd(padded_dim),
      queries(call_queries),
      budget(raft::resource::get_workspace_free_bytes(res) / 4),
      qs(0, raft::resource::get_cuda_stream(res), raft::resource::get_workspace_resource_ref(res)),
      qp(0, raft::resource::get_cuda_stream(res), raft::resource::get_workspace_resource_ref(res)),
      rows(
        0, raft::resource::get_cuda_stream(res), raft::resource::get_workspace_resource_ref(res)),
      pair_queries(
        0, raft::resource::get_cuda_stream(res), raft::resource::get_workspace_resource_ref(res))
  {
  }

  /** Bytes of the window per query: its prepared fp32 query and its parameters. */
  [[nodiscard]] auto query_bytes() const noexcept -> uint64_t
  {
    return uint64_t{pd} * sizeof(float) + sizeof(query_params);
  }
  /** The most queries a window holds within the budget (at least 1): the largest batch. */
  [[nodiscard]] auto max_window_queries() const noexcept -> int64_t
  {
    return std::max<int64_t>(1, static_cast<int64_t>(budget / query_bytes()));
  }

  /**
   * Before the batch of the call's queries [q0, q0 + b): if the window with them and the pending
   * pairs would pass a quarter of the free workspace, decide the pending pairs and start a new
   * window at the batch.
   */
  void begin_batch(raft::resources const& res,
                   const bitplane_index<T, int64_t>& index,
                   row_file_source& file,
                   int64_t q0,
                   int64_t b)
  {
    if (wq > 0) {
      const uint64_t need = static_cast<uint64_t>(q0 + b - w0) * query_bytes() +
                            static_cast<uint64_t>(m) * kBytesPerPair;
      if (need > budget) {
        decide(res, index, file);
        wq = 0;
        // the old window's queries are no longer read: release its buffers
        if (qp.size() > 0) { stats.releases++; }
        auto stream = raft::resource::get_cuda_stream(res);
        qs.resize(0, stream);
        qs.shrink_to_fit(stream);
        qp.resize(0, stream);
        qp.shrink_to_fit(stream);
      }
    }
    if (wq == 0) { w0 = q0; }
  }

  /** Bytes the window's buffers take, per their capacity (as the budget counts them). */
  [[nodiscard]] auto window_capacity_bytes() const noexcept -> uint64_t
  {
    return static_cast<uint64_t>(qp.size()) * query_bytes();
  }
  /** Bytes the pair buffers take, per their capacity (as the budget counts them). */
  [[nodiscard]] auto pairs_capacity_bytes() const noexcept -> uint64_t
  {
    return static_cast<uint64_t>(rows.size()) * kBytesPerPair;
  }
  /**
   * Record the share of the budget that the buffers' capacities take, without `own` bytes (the
   * current batch's own pairs, which may pass the bound, as in note).
   */
  void note_capacity(uint64_t own = 0) noexcept
  {
    if (budget > 0) {
      const uint64_t held = window_capacity_bytes() + pairs_capacity_bytes();
      stats.peak_alloc_share =
        std::max(stats.peak_alloc_share,
                 static_cast<double>(held > own ? held - own : uint64_t{0}) / budget);
    }
  }

  /** Room in the window for the batch's queries [q0, q0 + b) (before the batch pushes a pair). */
  void reserve(raft::resources const& res, int64_t q0, int64_t b)
  {
    const int64_t need = q0 + b - w0;
    if (static_cast<int64_t>(qp.size()) >= need) { return; }
    auto stream = raft::resource::get_cuda_stream(res);
    auto mr     = raft::resource::get_workspace_resource_ref(res);
    if (static_cast<uint64_t>(need) * query_bytes() + pairs_capacity_bytes() > budget &&
        static_cast<int64_t>(rows.size()) > m) {
      // the pair buffers' spare capacity is in the way: shrink them to the pending pairs
      rmm::device_uvector<uint64_t> r(m, stream, mr);
      rmm::device_uvector<uint32_t> q(m, stream, mr);
      raft::copy(r.data(), rows.data(), m, stream);
      raft::copy(q.data(), pair_queries.data(), m, stream);
      rows         = std::move(r);
      pair_queries = std::move(q);
      stats.shrinks++;
    }
    // grow geometrically, up to what the budget leaves next to the pair buffers (begin_batch keeps
    // the window's queries and the pending pairs within it), copying the queries so far (the rest
    // is not written yet)
    const uint64_t left =
      budget > pairs_capacity_bytes() ? budget - pairs_capacity_bytes() : uint64_t{0};
    const int64_t cap = std::max(
      need,
      std::min(2 * static_cast<int64_t>(qp.size()), static_cast<int64_t>(left / query_bytes())));
    rmm::device_uvector<float> s(static_cast<size_t>(cap) * pd, stream, mr);
    rmm::device_uvector<query_params> p(cap, stream, mr);
    raft::copy(s.data(), qs.data(), static_cast<size_t>(wq) * pd, stream);
    raft::copy(p.data(), qp.data(), wq, stream);
    qs = std::move(s);
    qp = std::move(p);
    note_capacity();
  }

  /**
   * Append a batch's pairs (the call's queries `q0` + [0, b), in the window) and its prepared
   * queries. `rows_read` (host, or nullptr) counts the rows the gathers read.
   */
  void append(raft::resources const& res,
              const bitplane_index<T, int64_t>& index,
              row_file_source& file,
              key_source pairs,
              int64_t q0,
              int64_t b,
              const exact_args<T>& batch,
              int64_t* rows_read)
  {
    auto stream    = raft::resource::get_cuda_stream(res);
    const auto off = static_cast<size_t>(q0 - w0);
    raft::copy(qs.data() + off * pd, batch.qs, static_cast<size_t>(b) * pd, stream);
    raft::copy(qp.data() + off, batch.qp, b, stream);
    wq           = q0 + b - w0;
    reads        = rows_read;
    ea           = batch;
    ea.in        = key_source{};
    ea.queries   = queries + static_cast<size_t>(w0) * dim;
    ea.qs        = qs.data();
    ea.qp        = qp.data();
    ea.accept.q0 = static_cast<uint32_t>(w0);
    int64_t mb   = 0;
    raft::copy(&mb, pairs.offsets + pairs.n_queries, 1, stream);
    raft::resource::sync_stream(res);
    if (mb == 0) { return; }
    if (m > 0 &&
        static_cast<uint64_t>(wq) * query_bytes() + static_cast<uint64_t>(m + mb) * kBytesPerPair >
          budget) {
      decide(res, index, file);
    }
    if (static_cast<int64_t>(rows.size()) < m + mb) {
      auto mr = raft::resource::get_workspace_resource_ref(res);
      if (window_capacity_bytes() + static_cast<uint64_t>(m + mb) * kBytesPerPair > budget &&
          static_cast<int64_t>(qp.size()) > wq) {
        // the window's spare capacity is in the way: shrink it to the window's queries
        rmm::device_uvector<float> s(static_cast<size_t>(wq) * pd, stream, mr);
        rmm::device_uvector<query_params> p(wq, stream, mr);
        raft::copy(s.data(), qs.data(), static_cast<size_t>(wq) * pd, stream);
        raft::copy(p.data(), qp.data(), wq, stream);
        qs    = std::move(s);
        qp    = std::move(p);
        ea.qs = qs.data();
        ea.qp = qp.data();
        stats.shrinks++;
      }
      // grow geometrically, up to what the budget leaves next to the window, copying only the
      // pairs so far (the rest of a buffer is not written yet)
      const uint64_t left =
        budget > window_capacity_bytes() ? budget - window_capacity_bytes() : uint64_t{0};
      const auto cap =
        static_cast<size_t>(std::max(m + mb,
                                     std::min(2 * static_cast<int64_t>(rows.size()),
                                              static_cast<int64_t>(left / kBytesPerPair))));
      rmm::device_uvector<uint64_t> r(cap, stream, mr);
      rmm::device_uvector<uint32_t> q(cap, stream, mr);
      raft::copy(r.data(), rows.data(), m, stream);
      raft::copy(q.data(), pair_queries.data(), m, stream);
      rows         = std::move(r);
      pair_queries = std::move(q);
      note_capacity(static_cast<uint64_t>(mb) *
                    kBytesPerPair);  // the batch's own pairs come on top
    }
    pair_rows_kernel<<<grid_for(mb, 256), 256, 0, stream.get()>>>(pairs,
                                                                  mb,
                                                                  index.indices().data_handle(),
                                                                  batch.by_position,
                                                                  rows.data() + m,
                                                                  pair_queries.data() + m,
                                                                  static_cast<uint32_t>(off));
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    m += mb;
    note(mb);
  }

  /**
   * Record what the window and the pending pairs hold (deferred_stats): with the batch's own `mb`
   * pairs, and the share of the budget without them.
   */
  void note(int64_t mb) noexcept
  {
    const uint64_t window = static_cast<uint64_t>(wq) * query_bytes();
    const uint64_t prior  = static_cast<uint64_t>(m - mb) * kBytesPerPair;
    stats.peak_bytes = std::max(stats.peak_bytes, window + prior + uint64_t(mb) * kBytesPerPair);
    if (budget > 0) {
      stats.peak_share = std::max(stats.peak_share, static_cast<double>(window + prior) / budget);
    }
  }

  /** Gather the rows of the appended pairs and decide them. */
  void decide(raft::resources const& res,
              const bitplane_index<T, int64_t>& index,
              row_file_source& file)
  {
    if (m == 0) { return; }
    auto launch_exact = [&]() { launch_exact_kernel(res, ea); };
    gather_and_decide(
      res, index, file, rows.data(), pair_queries.data(), m, ea, launch_exact, reads);
    m = 0;
    stats.windows++;
  }

  uint32_t dim;
  uint32_t pd;
  const float* queries;           ///< the call's queries
  uint64_t budget;                ///< a quarter of the free workspace at the start of the call
  int64_t w0 = 0;                 ///< the window's first query (of the call)
  int64_t wq = 0;                 ///< the window's queries
  rmm::device_uvector<float> qs;  ///< the window's prepared queries
  rmm::device_uvector<query_params> qp;  ///< the window's query parameters
  rmm::device_uvector<uint64_t> rows;
  rmm::device_uvector<uint32_t> pair_queries;  ///< in the window
  int64_t m      = 0;
  int64_t* reads = nullptr;
  exact_args<T> ea{};
  deferred_stats stats{};
};

/** out[i] = i. */
RAFT_KERNEL iota_u32_kernel(uint32_t* __restrict__ out, int64_t n)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n;
       i += int64_t{gridDim.x} * blockDim.x) {
    out[i] = static_cast<uint32_t>(i);
  }
}

/** heads[t] = 1 where a run of equal keys of `sorted` [m] starts, else 0. */
RAFT_KERNEL run_heads_kernel(const uint64_t* __restrict__ sorted, int64_t m, uint32_t* heads)
{
  for (int64_t t = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; t < m;
       t += int64_t{gridDim.x} * blockDim.x) {
    heads[t] = t == 0 || sorted[t] != sorted[t - 1] ? 1u : 0u;
  }
}

/**
 * With rank = the inclusive sum of the heads: slots[order[t]] = rank[t] - 1, and the distinct keys
 * upos[rank[t] - 1] = sorted[t].
 */
RAFT_KERNEL scatter_slots_kernel(const uint64_t* __restrict__ sorted,
                                 const uint32_t* __restrict__ order,
                                 const uint32_t* __restrict__ rank,
                                 int64_t m,
                                 uint32_t* __restrict__ slots,
                                 int64_t* __restrict__ upos)
{
  for (int64_t t = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; t < m;
       t += int64_t{gridDim.x} * blockDim.x) {
    const uint32_t s = rank[t] - 1;
    slots[order[t]]  = s;
    if (t == 0 || sorted[t] != sorted[t - 1]) { upos[s] = static_cast<int64_t>(sorted[t]); }
  }
}

/** slots[i] = the index of rows[i] in upos [U] (sorted; it holds every rows[i]). */
RAFT_KERNEL find_slots_kernel(const uint64_t* __restrict__ rows,
                              int64_t m,
                              const int64_t* __restrict__ upos,
                              int64_t U,
                              uint32_t* __restrict__ slots)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < m;
       i += int64_t{gridDim.x} * blockDim.x) {
    const auto p = static_cast<int64_t>(rows[i]);
    int64_t lo = 0, hi = U;
    while (lo < hi) {
      const int64_t mid = (lo + hi) / 2;
      if (upos[mid] < p) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    slots[i] = static_cast<uint32_t>(lo);
  }
}

/** The records of a refine level gathered from a level file for an internal batch. */
struct gathered_level {
  rmm::device_uvector<uint8_t> records;    ///< one record per distinct position, compact
  rmm::device_uvector<int64_t> positions;  ///< the distinct positions (sorted)
};

/**
 * Before refine level `l` of an internal batch, with levels [src.first_level, l] on a level file:
 * gather level l's records for the distinct positions of the level's pairs (`in`), into device
 * memory, and point `ra` at them and at the records earlier levels gathered for their own pairs
 * (a superset of this level's), with each pair's slot in each. Synchronizes the stream.
 */
template <typename T>
void gather_file_levels(raft::resources const& res,
                        const bitplane_index<T, int64_t>& index,
                        level_file_source& src,
                        uint32_t l,
                        key_source in,
                        std::vector<std::optional<gathered_level>>& gathered,
                        std::vector<std::optional<rmm::device_uvector<uint32_t>>>& slots,
                        refine_args& ra)
{
  auto stream = raft::resource::get_cuda_stream(res);
  auto mr     = raft::resource::get_workspace_resource_ref(res);
  int64_t m   = 0;
  raft::copy(&m, in.offsets + in.n_queries, 1, stream);
  raft::resource::sync_stream(res);
  // the pairs' positions
  rmm::device_uvector<uint64_t> rows(m, stream, mr);
  {
    rmm::device_uvector<uint32_t> unused(m, stream, mr);
    if (m > 0) {
      pair_rows_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(
        in, m, index.indices().data_handle(), true, rows.data(), unused.data(), 0);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  }
  // level l: the distinct positions, and each pair's slot among them
  int64_t U = 0;
  rmm::device_uvector<uint32_t> slot_l(m, stream, mr);
  rmm::device_uvector<int64_t> upos(m, stream, mr);
  if (m > 0) {
    rmm::device_uvector<uint64_t> sorted(m, stream, mr);
    rmm::device_uvector<uint32_t> iota(m, stream, mr);
    rmm::device_uvector<uint32_t> order(m, stream, mr);
    rmm::device_uvector<uint32_t> rank(m, stream, mr);
    iota_u32_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(iota.data(), m);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    int end_bit = 1;
    while (end_bit < 63 && (int64_t{1} << end_bit) < index.size()) {
      end_bit++;
    }
    size_t tmp_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                  tmp_bytes,
                                                  rows.data(),
                                                  sorted.data(),
                                                  iota.data(),
                                                  order.data(),
                                                  m,
                                                  0,
                                                  end_bit,
                                                  stream.get()));
    rmm::device_uvector<char> tmp(tmp_bytes, stream, mr);
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(tmp.data(),
                                                  tmp_bytes,
                                                  rows.data(),
                                                  sorted.data(),
                                                  iota.data(),
                                                  order.data(),
                                                  m,
                                                  0,
                                                  end_bit,
                                                  stream.get()));
    run_heads_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(sorted.data(), m, iota.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    size_t scan_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
      nullptr, scan_bytes, iota.data(), rank.data(), m, stream.get()));
    rmm::device_uvector<char> scan_tmp(scan_bytes, stream, mr);
    RAFT_CUDA_TRY(cub::DeviceScan::InclusiveSum(
      scan_tmp.data(), scan_bytes, iota.data(), rank.data(), m, stream.get()));
    scatter_slots_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(
      sorted.data(), order.data(), rank.data(), m, slot_l.data(), upos.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    uint32_t u32 = 0;
    raft::copy(&u32, rank.data() + m - 1, 1, stream);
    raft::resource::sync_stream(res);
    U = u32;
  }
  upos.resize(U, stream);
  std::vector<int64_t> h_upos(U);
  if (U > 0) {
    raft::copy(h_upos.data(), upos.data(), U, stream);
    raft::resource::sync_stream(res);
  }
  // level j's records for the distinct positions: read on the host, compacted and copied to the
  // device a chunk of pages at a time
  auto read_level = [&](uint32_t j) {
    const uint32_t stride = index.level_record_bytes(j);
    rmm::device_uvector<uint8_t> records(static_cast<size_t>(U) * stride, stream, mr);
    read_level_records_to_device(res, src, j, stride, h_upos.data(), U, records.data());
    return records;
  };
  // the earlier levels read from the file: each pair's slot in the records an earlier level
  // gathered for its own pairs (a superset of these), or, where none are kept, records gathered
  // now for these pairs
  for (uint32_t j = src.first_level; j < l; j++) {
    rmm::device_uvector<uint32_t> s(m, stream, mr);
    if (gathered[j].has_value()) {
      if (m > 0) {
        find_slots_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(
          rows.data(),
          m,
          gathered[j]->positions.data(),
          static_cast<int64_t>(gathered[j]->positions.size()),
          s.data());
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      }
    } else {
      rmm::device_uvector<int64_t> p(U, stream, mr);
      raft::copy(p.data(), upos.data(), U, stream);
      raft::copy(s.data(), slot_l.data(), m, stream);
      gathered[j].emplace(gathered_level{read_level(j), std::move(p)});
    }
    slots[j].emplace(std::move(s));
  }
  gathered[l].emplace(gathered_level{read_level(l), std::move(upos)});
  slots[l].emplace(std::move(slot_l));
  for (uint32_t j = src.first_level; j <= l; j++) {
    ra.levels.p[j]         = gathered[j]->records.data();
    ra.levels.per_block[j] = 0;  // compact: slot x stride
    ra.slots[j]            = slots[j]->data();
  }
  ra.staged = true;
}

/**
 * Bytes a gather of levels [src.first_level, l] takes per pair, at most (see gather_file_levels).
 */
template <typename T>
auto file_levels_bytes_per_pair(const bitplane_index<T, int64_t>& index,
                                const level_file_source& src,
                                uint32_t l) -> uint64_t
{
  uint64_t bytes = 64;  // positions, the sort and its slots, the distinct positions
  for (uint32_t j = src.first_level; j <= l; j++) {
    bytes += 4 + 8 + index.level_record_bytes(j);  // a slot, a position and a record
  }
  return bytes;
}

/** `s` for the queries from `qa` on (key buffers are per query). */
inline auto shift_sink(key_sink s, uint32_t qa) -> key_sink
{
  s.keys += static_cast<int64_t>(qa) * s.per_query;
  s.counts += qa;
  if (s.intervals != nullptr) { s.intervals += static_cast<int64_t>(qa) * s.per_query; }
  return s;
}

/**
 * Refine level `l` of an internal batch with levels [src.first_level, l] on a level file: gather
 * their records for the level's pairs, then run the level. The gather takes about
 * `file_levels_bytes_per_pair` per pair of device memory: when all the level's pairs take more than
 * a quarter of the free workspace, the level runs on consecutive ranges of queries whose pairs fit
 * (at least one query each), each gathered on its own, and later levels gather their own records
 * again.
 */
template <typename T>
void refine_from_file(raft::resources const& res,
                      const bitplane_index<T, int64_t>& index,
                      level_file_source& src,
                      uint32_t l,
                      refine_args ra,
                      std::vector<std::optional<gathered_level>>& gathered,
                      std::vector<std::optional<rmm::device_uvector<uint32_t>>>& slots)
{
  auto stream       = raft::resource::get_cuda_stream(res);
  const uint32_t nq = ra.in.n_queries;
  std::vector<int64_t> off(static_cast<size_t>(nq) + 1);
  raft::copy(off.data(), ra.in.offsets, off.size(), stream);
  raft::resource::sync_stream(res);
  const uint64_t per_pair = file_levels_bytes_per_pair(index, src, l);
  const uint64_t budget   = std::min(raft::resource::get_workspace_free_bytes(res) / 4,
                                   src.gather_bytes_limit.load(std::memory_order_relaxed));
  if (static_cast<uint64_t>(off[nq]) * per_pair <= budget || nq <= 1) {
    gather_file_levels(res, index, src, l, ra.in, gathered, slots, ra);
    launch_refine(res, ra);
    return;
  }
  for (uint32_t j = src.first_level; j <= l; j++) {
    gathered[j].reset();  // a range's records serve that range only
  }
  src.split_levels.fetch_add(1, std::memory_order_relaxed);
  rmm::device_uvector<int64_t> sub_offsets(
    off.size(), stream, raft::resource::get_workspace_resource_ref(res));
  for (uint32_t qa = 0; qa < nq;) {
    uint32_t qb = qa + 1;
    while (qb < nq && static_cast<uint64_t>(off[qb + 1] - off[qa]) * per_pair <= budget) {
      qb++;
    }
    std::vector<int64_t> so(qb - qa + 1);
    for (uint32_t i = 0; i <= qb - qa; i++) {
      so[i] = off[qa + i] - off[qa];
    }
    // ordered after the previous range's level on the stream
    raft::copy(sub_offsets.data(), so.data(), so.size(), stream);
    refine_args rs = ra;
    rs.in          = key_source{ra.in.keys + static_cast<int64_t>(qa) * ra.in.per_query,
                       sub_offsets.data(),
                       ra.in.per_query,
                       qb - qa};
    rs.u += static_cast<int64_t>(qa) * ra.padded_dim;
    rs.qp += qa;
    rs.cq += static_cast<int64_t>(qa) * ra.n_lists;
    rs.qn2 += qa;
    rs.accept.q0 += qa;
    rs.undecided = shift_sink(ra.undecided, qa);
    rs.check     = shift_sink(ra.check, qa);
    std::vector<std::optional<gathered_level>> g(gathered.size());
    std::vector<std::optional<rmm::device_uvector<uint32_t>>> sl(slots.size());
    gather_file_levels(res, index, src, l, rs.in, g, sl, rs);
    launch_refine(res, rs);
    raft::resource::sync_stream(res);  // the range's buffers and offsets are reused or freed
    src.query_ranges.fetch_add(1, std::memory_order_relaxed);
    qa = qb;
  }
}

/**
 * The search of one batch into a pair sink: prep, plan, level-0 scan, refine levels, exact level.
 * Stream-ordered; it synchronizes the stream only to read rows or refine levels from a file. Pairs
 * go to `out` with query indices offset by the batch's first query; a query whose pairs overflow
 * one of its buffers is marked incomplete. `scanning` (optional) is set once pairs go to `out`,
 * after which an out-of-memory error cannot be retried; `defer` (with file rows) takes the exact
 * level's pairs for the call's deferred exact level.
 */
template <typename T>
void search_into_sink(raft::resources const& res,
                      const range_search_params& params,
                      const bitplane_index<T, int64_t>& index,
                      const std::shared_ptr<row_file_source>& row_file,
                      raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                      raft::device_vector_view<const float, int64_t> radii,
                      std::optional<raft::device_vector_view<const float, int64_t>> margins,
                      uint32_t per_query,
                      const accept_sink& out,
                      rd::filter_bitset bitset  = {},
                      const search_trace& trace = {},
                      bool* scanning            = nullptr,
                      bool prune_best           = true,
                      deferred_exact<T>* defer  = nullptr)
{
  const int64_t b = queries.extent(0);
  if (b == 0) { return; }
  // the deferred exact level's window takes the batch's queries before the batch pushes a pair
  if (defer != nullptr) { defer->reserve(res, out.q0, b); }
  auto stream             = raft::resource::get_cuda_stream(res);
  auto mr                 = raft::resource::get_workspace_resource_ref(res);
  const auto metric       = index.metric();
  const bool cosine       = metric == cuvs::distance::DistanceType::CosineExpanded;
  const bool l2           = is_l2_score(metric);
  const uint32_t dim      = index.dim();
  const uint32_t pd       = index.padded_dim();
  const uint32_t nl       = index.n_lists();
  const uint32_t n_levels = index.n_levels();
  const auto layout       = make_level_layout(index.level_bits());
  // eps0 of a level, rounded up to a float
  const double eps0_d = cached_error_multiplier(params.failure_probability / n_levels, pd);
  float eps0          = static_cast<float>(eps0_d);
  if (static_cast<double>(eps0) < eps0_d) { eps0 = std::nextafter(eps0, INFINITY); }
  const double gamma_dim    = fp32_gamma(dim) + 0x1p-23;
  const double gamma_padded = fp32_gamma(pd) + 0x1p-23;
  const float kappa         = index.rotation_error();

  // the per-batch arrays, from one workspace allocation: prepared queries, then the per-query
  // buffers of undecided pairs (two for the refine levels, ping-pong, one for the exact level,
  // which also gets every code-accepted pair in exact mode)
  const uint32_t n_refine = n_levels - 1;
  const int n_bands       = n_refine == 0 ? 0 : (n_refine == 1 ? 1 : 2);
  carve_layout cl;
  const size_t qs_off  = cl.add<float>(b * pd);
  const size_t u_off   = cl.add<float>(b * pd);
  const size_t q8_off  = cl.add<int8_t>(b * pd);
  const size_t qn2_off = cl.add<double>(b);
  const size_t qp_off  = cl.add<query_params>(b);
  const size_t qc_off  = cl.add<float>(cosine ? b * dim : 0);
  // with range_select::best under a cap, the exact level's buffer keeps the intervals the last
  // refine level gives its pairs (an index without refine levels ranks every candidate at its row)
  const bool prune = prune_best && params.select == cuvs::neighbors::range_select::best &&
                     params.max_k > 0 && n_refine > 0;
  band bands[3] = {band(cl, b, per_query, prune && n_bands == 0),
                   band(cl, n_bands >= 1 ? b : 0, per_query, prune && n_bands == 1),
                   band(cl, n_bands >= 2 ? b : 0, per_query, prune && n_bands == 2)};
  rmm::device_uvector<uint8_t> work(cl.bytes, stream, mr);
  for (int i = 0; i <= n_bands; i++) {
    bands[i].attach(work.data());
    bands[i].reset(stream.get());
  }
  auto* qs  = carve_layout::at<float>(work.data(), qs_off);
  auto* u   = carve_layout::at<float>(work.data(), u_off);
  auto* q8  = carve_layout::at<int8_t>(work.data(), q8_off);
  auto* qn2 = carve_layout::at<double>(work.data(), qn2_off);
  auto* qp  = carve_layout::at<query_params>(work.data(), qp_off);
  auto* qc  = carve_layout::at<float>(work.data(), qc_off);

  // the stages, one NVTX range each (compiled out unless CUVS_NVTX is set)
  std::optional<cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs>> stage;
  // 1. prep: the queries the scores use, rotated, quantized
  stage.emplace("ivf_rabitq::range::prep");
  prepare_queries_kernel<<<grid_for(b * 32, 256), 256, 0, stream.get()>>>(
    queries.data_handle(), b, dim, pd, cosine, qs, qn2);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  rotate_rows(res, index, qs, u, b);
  quantize_queries_kernel<256>
    <<<static_cast<unsigned>(b), 256, 0, stream.get()>>>(u,
                                                         qn2,
                                                         radii.data_handle(),
                                                         radii.extent(0),
                                                         pd,
                                                         layout.bits[0],
                                                         l2,
                                                         cosine,
                                                         params.eta,
                                                         q8,
                                                         qp);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  // the queries of the centroid scores: as given, or normalized (compact [b, dim])
  if (cosine) {
    RAFT_CUDA_TRY(cudaMemcpy2DAsync(qc,
                                    sizeof(float) * dim,
                                    qs,
                                    sizeof(float) * pd,
                                    sizeof(float) * dim,
                                    b,
                                    cudaMemcpyDeviceToDevice,
                                    stream.get()));
  }
  const auto qview = raft::make_device_matrix_view<const float, int64_t>(
    cosine ? qc : queries.data_handle(), b, dim);

  // 2. plan
  stage.reset();
  stage.emplace("ivf_rabitq::range::plan");
  const scan_choice choice       = choose_scan(params, b, pd);
  const rd::probe_plan_params pp = plan_params(choice);
  rd::probe_plan plan(res, b, nl, index.size(), pp, mr);
  if (margins.has_value()) {
    rd::make_probe_plan(res,
                        metric,
                        qview,
                        index.centers(),
                        index.center_norms(),
                        index.list_sizes(),
                        radii,
                        margins,
                        plan);
  } else {
    rd::compute_centroid_scores(res, qview, index.centers(), plan.centroid_scores.data());
    RAFT_CUDA_TRY(
      cudaMemsetAsync(plan.list_query_counts.data(), 0, sizeof(int32_t) * nl, stream.get()));
    dim3 block(32, 8);
    dim3 grid((nl + 31) / 32, static_cast<unsigned>((b + 7) / 8));
    certified_probe_kernel<<<grid, block, 0, stream.get()>>>(
      plan.centroid_scores.data(),
      qn2,
      qp,
      index.center_norms().data_handle(),
      index.max_residual_norms().data_handle(),
      index.list_sizes().data_handle(),
      kappa,
      gamma_dim,
      l2,
      static_cast<int>(b),
      static_cast<int>(nl),
      plan.probe_mask.data(),
      plan.list_query_counts.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    rd::make_plan_units(res, index.list_sizes(), b, plan);
  }

  // 3. the buffers of undecided pairs (reserved above)
  band& check = bands[n_bands];
  // level l writes its undecided pairs to the exact level's buffer after the last level, else to
  // band (l % 2)
  auto level_out = [&](uint32_t l) -> band& {
    return l == n_refine ? check : bands[static_cast<int>(l % 2)];
  };
  auto record = [&](uint32_t l, band& bd) {
    if (trace.level_counts != nullptr) {
      raft::copy(trace.level_counts + l, bd.offsets + b, 1, stream);
    }
  };

  // 4. level-0 scan
  stage.reset();
  stage.emplace("ivf_rabitq::range::level0_scan");
  scan_args sa{};
  sa.level0        = index.level_data(0);
  sa.factors       = reinterpret_cast<const float4*>(index.level0_factor_data());
  sa.factors_half  = index.level0_factors_half().data_handle();
  sa.factor_scales = sa.factors == nullptr ? index.level0_factor_scales().data_handle() : nullptr;
  sa.bitset        = bitset;
  sa.list_offsets  = index.list_offsets().data_handle();
  sa.list_sizes    = index.list_sizes().data_handle();
  sa.ids           = index.indices().data_handle();
  sa.unit_list     = plan.unit_list.data();
  sa.unit_row0     = plan.unit_row0.data();
  sa.unit_q0       = plan.unit_query0.data();
  sa.list_query_offsets = plan.list_query_offsets.data();
  sa.list_queries       = plan.list_queries.data();
  sa.n_units            = plan.n_units.data();
  sa.unit_capacity      = plan.unit_capacity;
  sa.q8                 = q8;
  sa.qp                 = qp;
  sa.cq                 = plan.centroid_scores.data();
  sa.qn2                = qn2;
  sa.center_norms       = index.center_norms().data_handle();
  sa.max_residual_norms = index.max_residual_norms().data_handle();
  sa.n_lists            = nl;
  sa.padded_dim         = pd;
  sa.eps0               = eps0;
  sa.kappa              = kappa;
  sa.gamma_dim          = gamma_dim;
  sa.l2                 = l2;
  sa.cosine             = cosine;
  sa.exact              = params.exact;
  sa.refine_accepted    = prune && params.exact;
  sa.accept             = out;
  sa.undecided          = level_out(0).sink();
  sa.check              = check.sink();
  if (scanning != nullptr) { *scanning = true; }  // pairs go to `out` from here on
  launch_scan(res, sa, choice, layout.bits[0]);

  // 5. refine levels: level l reads levels 0..l (the levels on a level file gathered first)
  const auto levels      = index_levels<const uint8_t*>(index);
  const auto levels_file = index.level_file_data();
  std::vector<std::optional<gathered_level>> gathered(n_levels);
  std::vector<std::optional<rmm::device_uvector<uint32_t>>> level_slots(n_levels);
  for (uint32_t l = 1; l <= n_refine; l++) {
    stage.reset();
    stage.emplace("ivf_rabitq::range::refine_level_%u", l);
    band& in = level_out(l - 1);
    stop_full_queries(in.sink(), in.n, out, stream.get());
    in.finish(stream.get());
    record(l - 1, in);
    band& next = level_out(l);
    if (l >= 2 && &next != &check) { next.reset(stream.get()); }  // band (l % 2) was level l-2's
    refine_args ra{};
    ra.in     = in.source();
    ra.levels = levels;
    ra.layout = layout;
    ra.level  = l;
    set_refine_slots(ra, pd, layout);
    ra.staged       = l >= index.device_levels();  // levels 1..l include a level in host memory
    ra.ids          = index.indices().data_handle();
    ra.u            = u;
    ra.qp           = qp;
    ra.cq           = plan.centroid_scores.data();
    ra.qn2          = qn2;
    ra.center_norms = index.center_norms().data_handle();
    ra.max_residual_norms = index.max_residual_norms().data_handle();
    ra.n_lists            = nl;
    ra.padded_dim         = pd;
    ra.eps0               = eps0;
    ra.kappa              = kappa;
    ra.gamma_dim          = gamma_dim;
    ra.gamma_padded       = gamma_padded;
    ra.l2                 = l2;
    ra.cosine             = cosine;
    ra.exact              = params.exact;
    ra.refine_accepted    = prune && params.exact;
    ra.accept             = out;
    ra.undecided          = next.sink();
    ra.check              = check.sink();
    if (levels_file && l >= levels_file->first_level) {
      refine_from_file(res, index, *levels_file, l, ra, gathered, level_slots);
    } else {
      launch_refine(res, ra);
    }
  }

  // 6. exact level (with range_select::best under a cap, of the pairs that can be among the best)
  stage.reset();
  stage.emplace("ivf_rabitq::range::exact");
  stop_full_queries(check.sink(), check.n, out, stream.get());
  if (prune && b > 0) {
    prune_kernel<<<static_cast<unsigned>(b), kPruneThreads, 0, stream.get()>>>(
      check.sink(),
      qp,
      static_cast<uint32_t>(std::min<int64_t>(params.max_k, int64_t{0xffffffff})),
      cosine ? 1 : (l2 ? 2 : 0),
      gamma_dim,
      index.center_norms().data_handle(),
      index.max_residual_norms().data_handle(),
      nl,
      params.exact_totals,
      out);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  check.finish(stream.get());
  record(n_refine, check);
  exact_args<T> ea{};
  ea.in             = check.source();
  ea.ids            = index.indices().data_handle();
  ea.by_position    = index.rows_order() == row_order::index;
  ea.queries        = queries.data_handle();
  ea.qs             = qs;
  ea.qp             = qp;
  ea.dim            = dim;
  ea.padded_dim     = pd;
  ea.gamma_dim      = gamma_dim;
  ea.metric         = cosine ? 1 : (l2 ? 2 : 0);
  ea.accept         = out;
  auto launch_exact = [&]() { launch_exact_kernel(res, ea); };
  if (row_file == nullptr) {
    ea.rows = index.rows()->data_handle();
    // the pairs regrouped by row (see exact_regroup_kernel), in a workspace allocated after every
    // other one of the batch; without it (or outside the gate), the pairs are read per query
    auto& rc = exact_regroup_control();
    // params.exact_regroup off (the default): the plain exact level, no regroup launch or workspace
    bool regroup = rc.mode != 0 &&
                   (rc.mode == 1 || (params.exact_regroup && b >= kRegroupMinQueries)) &&
                   !out.refusing();
    if (regroup) {  // not while the stream is captured, and only rows in device memory
      cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
      RAFT_CUDA_TRY(cudaStreamIsCapturing(stream.get(), &capture));
      regroup = capture == cudaStreamCaptureStatusNone;
    }
    if (regroup) {
      cudaPointerAttributes attr{};
      RAFT_CUDA_TRY(cudaPointerGetAttributes(&attr, ea.rows));
      regroup = attr.type == cudaMemoryTypeDevice;
    }
    std::optional<rmm::device_uvector<uint8_t>> regroup_ws;
    if (regroup) {
      const auto rl = make_regroup_layout(index.size(), per_query, b, n_bands == 0);
      try {
        if (rc.simulate_oom) { throw rmm::bad_alloc("simulated regroup allocation failure"); }
        regroup_ws.emplace(rl.bytes, stream, mr);
      } catch (const rmm::bad_alloc&) {  // rmm::out_of_memory too
        rc.fallbacks++;                  // the per-query exact level, the same answer
      }
      if (regroup_ws) {
        static_assert(sizeof(key_t) == sizeof(uint64_t));
        // without refine levels the pairs are owned; else band 0, which the levels have consumed
        auto* pairs = n_bands == 0 ? reinterpret_cast<uint64_t*>(regroup_ws->data() + rl.pairs)
                                   : reinterpret_cast<uint64_t*>(bands[0].keys);
        // the device takes the regroup only for enough rows (regroup_taken), with no host read
        ea.flat_pairs = pairs;
        ea.regroup_min_bytes =
          rc.min_bytes >= 0 ? static_cast<uint64_t>(rc.min_bytes) : kRegroupMinBytes;
        ea.regroup_probe = rc.probe;
        const regroup_args ra{rl.n_buckets,
                              reinterpret_cast<unsigned long long*>(regroup_ws->data() + rl.counts),
                              reinterpret_cast<unsigned long long*>(regroup_ws->data() + rl.starts),
                              pairs,
                              regroup_grid(check.source())};
        if (launch_exact_regroup(res, ea, ra, true, rc.simulate_launch_error)) {
          rc.batches++;
          rc.bytes = rl.bytes;
        } else {  // the per-query exact level, the same answer
          ea.flat_pairs    = nullptr;
          ea.regroup_probe = nullptr;
          rc.launch_fallbacks++;
        }
      }
    }
    launch_exact();
  } else if (defer != nullptr) {
    defer->append(res, index, *row_file, check.source(), out.q0, b, ea, trace.file_rows);
  } else {
    int64_t m = 0;
    raft::copy(&m, check.offsets + check.n, 1, stream);
    raft::resource::sync_stream(res);
    if (m > 0) {
      rmm::device_uvector<uint64_t> rows(m, stream, mr);
      rmm::device_uvector<uint32_t> pair_queries(m, stream, mr);
      pair_rows_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(check.source(),
                                                                   m,
                                                                   index.indices().data_handle(),
                                                                   ea.by_position,
                                                                   rows.data(),
                                                                   pair_queries.data(),
                                                                   0);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      gather_and_decide(res,
                        index,
                        *row_file,
                        rows.data(),
                        pair_queries.data(),
                        m,
                        ea,
                        launch_exact,
                        trace.file_rows);
    }
  }
}

/** A sub-range of a per-query (or broadcast) device vector. */
inline auto batch_slice(raft::device_vector_view<const float, int64_t> v, int64_t first, int64_t m)
  -> raft::device_vector_view<const float, int64_t>
{
  if (v.extent(0) == 1) { return v; }
  return raft::make_device_vector_view<const float, int64_t>(v.data_handle() + first, m);
}

/**
 * The staging bound of the calls with range_select::best on this thread (exported for the unit
 * tests): `pq` (0, the default: none) replaces the bound's pairs per query, for the next `pq_calls`
 * calls (-1: every call), to make it too low; since the tests last reset it, `calls` counts the
 * calls, and `last` and `last_bound` hold the last call's staging and n_queries x pq_max (see
 * best_staging_slots).
 */
struct best_staging_control {
  uint32_t pq         = 0;
  int64_t pq_calls    = -1;
  int64_t calls       = 0;
  uint64_t last       = 0;
  uint64_t last_bound = 0;
};
/** This thread's best_staging_control (exported for the unit tests). */
CUVS_EXPORT auto best_staging_test_control() -> best_staging_control&;

/**
 * The pairs a call with range_select::best over `n_queries` queries stages. Every accepted pair is
 * compared with its row: the scan and refine levels send it to the exact level's check buffer,
 * which holds band_per_query pairs per query (a query whose pairs do not fit is `incomplete`), and
 * the exact level stages at most those. pq_max, band_per_query at the workspace free before the
 * sink takes its share, is the most any batch of the call gets (band_per_query does not grow as its
 * budget shrinks; an explicit band_capacity is used as given), so n_queries x pq_max bounds what
 * the call stages; and at most best_staging_capacity (half the free workspace at
 * kBestStagingBytesPerPair per pair). A smaller staging stays correct (see make_pair_sink).
 * A call without a query stages none.
 */
inline auto best_staging_slots(raft::resources const& res,
                               const range_search_params& params,
                               int64_t n_queries,
                               int64_t capacity) -> uint64_t
{
  const uint64_t budget = rd::best_staging_capacity(res, capacity);
  const uint64_t nq     = static_cast<uint64_t>(std::max<int64_t>(n_queries, 0));
  const uint64_t bound =
    nq *
    band_per_query(params, n_queries, band_budget(raft::resource::get_workspace_free_bytes(res)));
  auto& tc         = best_staging_test_control();
  uint64_t staging = std::min(budget, bound);
  if (tc.pq > 0 && tc.pq_calls != 0) {
    staging = std::min(budget, nq * tc.pq);
    if (tc.pq_calls > 0) { tc.pq_calls--; }
  }
  tc.calls++;
  tc.last       = staging;
  tc.last_bound = bound;
  return staging;
}

/**
 * The caller-owned range search (see ivf_rabitq_bitplane.hpp), in internal query batches.
 * `staged` (optional, host) receives the pairs the call's staging holds when it had to be halved
 * for lack of memory (see make_pair_sink; for the owning form's chunks).
 * `band_need` (optional, [n_queries]) receives, per query, the capacity of the undecided-pair
 * buffers that keeps all of its pairs if it is `incomplete`, else 0 (for the owning form).
 * `best_bound` (optional, [n_queries], with range_select::best): every query's bound, in and out
 * (see pair_sink::set_bound and finalize_range_output's `best_bounds`; for the owning form).
 * `prune_best` false: with range_select::best, no pair leaves before the exact level (the owning
 * form's re-run of a query whose pruning dropped one of its best pairs, see finalize_range_output).
 */
template <typename T>
void range_search(
  raft::resources const& res,
  const range_search_params& params,
  const bitplane_index<T, int64_t>& index,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_vector_view<const float, int64_t> radii,
  std::optional<raft::device_vector_view<const float, int64_t>> margins,
  raft::device_vector_view<int64_t, int64_t> row_offsets,
  raft::device_vector_view<int64_t, int64_t> indices,
  std::optional<raft::device_vector_view<float, int64_t>> distances,
  raft::device_scalar_view<int64_t> n_neighbors,
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> status,
  const cuvs::neighbors::filtering::base_filter& sample_filter,
  int64_t* staged                = nullptr,
  int64_t* band_need             = nullptr,
  unsigned long long* best_bound = nullptr,
  bool prune_best                = true)
{
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_rabitq::range_search(n_queries = %zu, dim = %u)", size_t(queries.extent(0)), index.dim());
  check_search_inputs(params, index, queries, radii, margins);
  RAFT_EXPECTS(row_offsets.extent(0) == queries.extent(0) + 1,
               "ivf_rabitq range_search: row_offsets must have n_queries + 1 elements");
  RAFT_EXPECTS(params.query_status.extent(0) == 0,
               "ivf_rabitq range_search: query_status is an output of the owning form; the "
               "caller-owned form takes its statuses as an argument");
  RAFT_EXPECTS(!distances.has_value() || distances->extent(0) == indices.extent(0),
               "ivf_rabitq range_search: indices and distances must have the same extent");
  RAFT_EXPECTS(!status.has_value() || status->extent(0) == queries.extent(0),
               "ivf_rabitq range_search: status must have one element per query");
  const auto bits         = filter_bits(sample_filter);
  const int64_t n_queries = queries.extent(0);
  auto mr                 = raft::resource::get_workspace_resource_ref(res);
  // the row file of the whole call (and of its staging leases), even if the index's is replaced
  const auto row_file = index.row_file_data();
  // the best pairs are ranked by exact distances: every accepted pair is compared with its row,
  // and every pair is staged, with its distance
  const bool best = params.select == cuvs::neighbors::range_select::best;
  auto sp         = params;
  sp.exact        = params.exact || best;
  // with `best` under a cap, the owning form needs a staging above max_k (see range_search_owning);
  // with `best`, at most the call's check buffers (see best_staging_slots)
  const uint64_t staging = best ? best_staging_slots(res, params, n_queries, indices.extent(0))
                                : rd::staging_capacity(res, indices.extent(0));
  auto sink              = rd::make_pair_sink(res,
                                 n_queries,
                                 staging,
                                 distances.has_value() || best,
                                 best,
                                 mr,
                                 best ? static_cast<uint64_t>(params.max_k) + 1 : 1);
  // a staging halved for lack of memory (not one bounded by the output's capacity)
  if (staged != nullptr && sink.capacity < staging) {
    *staged = static_cast<int64_t>(sink.capacity);
  }
  // the cap (see "Result cap" in range_search.hpp)
  sink.max_k              = static_cast<uint64_t>(params.max_k);
  sink.lower_bound_totals = params.max_k > 0 && !params.exact_totals;
  sink.best               = best;
  sink.similarity         = rd::is_similarity(index.metric());
  sink.reset(res);
  if (best) { sink.set_bound(res, best_bound); }
  const uint64_t free_ws   = raft::resource::get_workspace_free_bytes(res);
  int64_t budget           = band_budget(raft::resource::get_workspace_free_bytes(res));
  uint32_t pq              = band_per_query(params, n_queries, budget);
  const uint64_t one_query = kBandBytesPerPair * uint64_t{pq} + 48;
  RAFT_EXPECTS(n_queries == 0 || one_query <= free_ws,
               "ivf_rabitq range_search: the undecided-pair buffers of one query (%u pairs per "
               "buffer, %llu bytes) do not fit in the free workspace (%llu bytes); probe fewer "
               "lists, use a smaller radius or a larger workspace",
               pq,
               static_cast<unsigned long long>(one_query),
               static_cast<unsigned long long>(free_ws));
  int64_t bq = batch_queries(params, index.size(), index.n_lists(), index.padded_dim(), pq, budget);
  // with file rows, the exact level is deferred: decided per window of batches (see deferred_exact)
  std::optional<deferred_exact<T>> defer;
  if (row_file != nullptr && n_queries > 0) {
    defer.emplace(res, queries.data_handle(), index.dim(), index.padded_dim());
  }
  // a deferred call's batch fits its window's budget (a one-batch window is not split)
  auto cap_batch = [&](int64_t q) {
    if (!defer || q <= defer->max_window_queries()) { return q; }
    defer->stats.capped_batches++;
    return defer->max_window_queries();
  };
  bq = cap_batch(bq);
  for (int64_t q0 = 0; q0 < n_queries;) {
    const int64_t m = std::min(bq, n_queries - q0);
    if (defer) { defer->begin_batch(res, index, *row_file, q0, m); }
    std::optional<raft::device_vector_view<const float, int64_t>> g;
    if (margins.has_value()) { g = batch_slice(*margins, q0, m); }
    bool scanning = false;
    try {
      search_into_sink(res,
                       sp,
                       index,
                       row_file,
                       raft::make_device_matrix_view<const float, int64_t>(
                         queries.data_handle() + q0 * index.dim(), m, index.dim()),
                       batch_slice(radii, q0, m),
                       g,
                       pq,
                       accept_sink{sink.view(), static_cast<uint32_t>(q0)},
                       bits,
                       {},
                       &scanning,
                       prune_best,
                       defer ? &*defer : nullptr);
    } catch (const rmm::out_of_memory&) {
      // the batch's buffers could not be allocated before it pushed a pair (the device has less
      // memory than the workspace limit allows, e.g. it holds a large index): halve their budget,
      // down to the default share's floor and to single queries, and search the batch again
      if (scanning || (bq == 1 && pq == band_per_query(params, n_queries, 0))) { throw; }
      budget /= 2;
      pq = band_per_query(params, n_queries, budget);
      bq = cap_batch(
        batch_queries(params, index.size(), index.n_lists(), index.padded_dim(), pq, budget));
      continue;
    }
    q0 += m;
  }
  if (defer) {
    defer->decide(res, index, *row_file);
    last_deferred_stats().merge(defer->stats);
  }
  rd::finalize_range_output(
    res,
    sink,
    row_offsets,
    indices,
    distances,
    n_neighbors,
    status,
    params.total_neighbors.extent(0) > 0 ? params.total_neighbors.data_handle() : nullptr,
    best ? best_bound : nullptr,
    true,
    rd::radix_id_bits(index.size()));
  if (band_need != nullptr && n_queries > 0) {
    static_assert(sizeof(unsigned long long) == sizeof(int64_t));
    raft::copy(band_need,
               reinterpret_cast<const int64_t*>(sink.incomplete.data()),
               n_queries,
               raft::resource::get_cuda_stream(res));
  }
}

/** Gathers the queries, radii and margins of a subset (one block per query). */
RAFT_KERNEL gather_subset_kernel(const float* __restrict__ queries,
                                 const float* __restrict__ radii,
                                 int64_t n_radii,
                                 const float* __restrict__ margins,
                                 int64_t n_margins,
                                 const int64_t* __restrict__ subset,
                                 int64_t m,
                                 uint32_t dim,
                                 float* __restrict__ q_out,
                                 float* __restrict__ r_out,
                                 float* __restrict__ g_out)
{
  const int64_t i = blockIdx.x;
  if (i >= m) { return; }
  const int64_t src = subset[i];
  for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    q_out[i * dim + d] = queries[src * dim + d];
  }
  if (threadIdx.x == 0) {
    r_out[i] = radii[n_radii == 1 ? 0 : src];
    if (margins != nullptr) { g_out[i] = margins[n_margins == 1 ? 0 : src]; }
  }
}

RAFT_KERNEL fill_radius_kernel(float* __restrict__ out, float radius) { *out = radius; }

/** A one-element device radius written by a kernel (stream-ordered and graph-capturable). */
inline auto device_radius(raft::resources const& res, float radius) -> rmm::device_uvector<float>
{
  auto stream = raft::resource::get_cuda_stream(res);
  rmm::device_uvector<float> r(1, stream, raft::resource::get_workspace_resource_ref(res));
  fill_radius_kernel<<<1, 1, 0, stream.get()>>>(r.data(), radius);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  return r;
}

/**
 * Default first-round capacity of the owning form: 65536 pairs per query (rows that overflow it are
 * searched again with their exact counts), at most what one call can stage with its output slots
 * (rd::owning_staging_capacity).
 */
inline auto default_capacity(raft::resources const& res, int64_t n_queries, bool best) -> int64_t
{
  constexpr int64_t kPairsPerQuery = int64_t{1} << 16;
  const auto stage                 = static_cast<int64_t>(rd::owning_staging_capacity(
    res, best, static_cast<uint64_t>(n_queries), rd::kOwningQueryBytes));
  return std::max<int64_t>(1, std::min(n_queries * kPairsPerQuery, stage));
}

/** The owning range search (see ivf_rabitq_bitplane.hpp). */
template <typename T>
void range_search(raft::resources const& res,
                  const range_search_params& params,
                  const bitplane_index<T, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  raft::device_vector_view<const float, int64_t> radii,
                  std::optional<raft::device_vector_view<const float, int64_t>> margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  check_search_inputs(params, index, queries, radii, margins);
  const int64_t n_queries = queries.extent(0);
  const uint32_t dim      = index.dim();
  auto stream             = raft::resource::get_cuda_stream(res);
  auto ws                 = raft::resource::get_workspace_resource_ref(res);
  const int64_t capacity =
    params.capacity_hint > 0
      ? params.capacity_hint
      : default_capacity(res, n_queries, params.select == cuvs::neighbors::range_select::best);
  // a re-run of incomplete queries searches with the band capacity they need
  auto search = [&](const int64_t* subset, int64_t m, const rd::range_outputs& out) {
    auto p            = params;
    p.total_neighbors = out.total_neighbors_view();
    p.query_status    = {};
    if (out.band_capacity > 0) { p.band_capacity = out.band_capacity; }
    if (subset == nullptr) {
      range_search<T>(res,
                      p,
                      index,
                      queries,
                      radii,
                      margins,
                      out.row_offsets_view(),
                      out.indices_view(),
                      out.distances_view(),
                      out.n_neighbors_view(),
                      out.status_view(),
                      sample_filter,
                      out.staged,
                      out.band_need,
                      out.best_bound,
                      !out.exact_rank);
      return;
    }
    rmm::device_uvector<float> q(m * dim, stream, ws);
    rmm::device_uvector<float> r(m, stream, ws);
    rmm::device_uvector<float> g(margins.has_value() ? m : 0, stream, ws);
    if (m > 0) {
      gather_subset_kernel<<<static_cast<unsigned>(m), 128, 0, stream.get()>>>(
        queries.data_handle(),
        radii.data_handle(),
        radii.extent(0),
        margins.has_value() ? margins->data_handle() : nullptr,
        margins.has_value() ? margins->extent(0) : 0,
        subset,
        m,
        dim,
        q.data(),
        r.data(),
        g.data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    std::optional<raft::device_vector_view<const float, int64_t>> gm;
    if (margins.has_value()) {
      gm = raft::make_device_vector_view<const float, int64_t>(g.data(), m);
    }
    range_search<T>(res,
                    p,
                    index,
                    raft::make_device_matrix_view<const float, int64_t>(q.data(), m, dim),
                    raft::make_device_vector_view<const float, int64_t>(r.data(), m),
                    gm,
                    out.row_offsets_view(),
                    out.indices_view(),
                    out.distances_view(),
                    out.n_neighbors_view(),
                    out.status_view(),
                    sample_filter,
                    out.staged,
                    out.band_need,
                    out.best_bound,
                    !out.exact_rank);
  };
  RAFT_EXPECTS(params.query_status.extent(0) == 0 || params.query_status.extent(0) == n_queries,
               "ivf_rabitq range_search: query_status must hold one status per query, or be empty");
  rd::range_search_owning(
    res,
    n_queries,
    capacity,
    search,
    result,
    params.max_k,
    params.total_neighbors.extent(0) > 0 ? params.total_neighbors.data_handle() : nullptr,
    params.query_status.extent(0) > 0 ? params.query_status.data_handle() : nullptr,
    params.select == cuvs::neighbors::range_select::best,
    // a call over a subset gathers its queries, radii and margins (see `search`)
    static_cast<uint64_t>(dim) * sizeof(float) + sizeof(float) +
      (margins.has_value() ? sizeof(float) : 0));
}

/** What a traced search did (see trace_range_search). */
struct range_trace {
  std::vector<int64_t> level_counts;  ///< pairs every code level passed on (see search_trace)
  int64_t file_rows = 0;              ///< rows the exact level read from a row file
  int64_t staged    = 0;              ///< pairs pushed to the pair sink (staged, or lost)
};

/**
 * A caller-owned search of `queries` in one batch that only records what its levels did (see
 * search_trace), with the counts and cap of `params`; nothing is written. Exported from libcuvs
 * only for its unit tests (the float instance); not public API.
 */
template <typename T>
auto trace_range_search_impl(
  raft::resources const& res,
  const range_search_params& params,
  const bitplane_index<T, int64_t>& index,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_vector_view<const float, int64_t> radii) -> range_trace
{
  check_search_inputs(params, index, queries, radii, std::nullopt);
  const int64_t n_queries = queries.extent(0);
  auto stream             = raft::resource::get_cuda_stream(res);
  auto mr                 = raft::resource::get_workspace_resource_ref(res);
  const bool best         = params.select == cuvs::neighbors::range_select::best;
  auto sp                 = params;
  sp.exact                = params.exact || best;
  auto sink =
    rd::make_pair_sink(res,
                       n_queries,
                       best ? best_staging_slots(res, params, n_queries, int64_t{1} << 30)
                            : rd::staging_capacity(res, int64_t{1} << 30, n_queries, params.max_k),
                       false,
                       best,
                       mr,
                       1);
  sink.max_k              = static_cast<uint64_t>(params.max_k);
  sink.lower_bound_totals = params.max_k > 0 && !params.exact_totals;
  sink.best               = best;
  sink.reset(res);
  const int64_t budget = band_budget(raft::resource::get_workspace_free_bytes(res));
  const uint32_t pq    = band_per_query(params, n_queries, budget);
  RAFT_EXPECTS(
    n_queries <=
      batch_queries(params, index.size(), index.n_lists(), index.padded_dim(), pq, budget),
    "trace_range_search: the queries must fit in one batch");
  range_trace out;
  rmm::device_uvector<int64_t> counts(index.n_levels(), stream, mr);
  RAFT_CUDA_TRY(cudaMemsetAsync(counts.data(), 0, counts.size() * sizeof(int64_t), stream.get()));
  search_trace trace;
  trace.level_counts = counts.data();
  trace.file_rows    = &out.file_rows;
  search_into_sink(res,
                   sp,
                   index,
                   index.row_file_data(),
                   queries,
                   radii,
                   std::nullopt,
                   pq,
                   accept_sink{sink.view(), 0},
                   rd::filter_bitset{},
                   trace);
  out.level_counts.resize(counts.size());
  raft::update_host(out.level_counts.data(), counts.data(), counts.size(), stream);
  unsigned long long staged = 0;
  raft::update_host(&staged, sink.counters.data(), 1, stream);
  raft::resource::sync_stream(res);
  out.staged = static_cast<int64_t>(staged);
  return out;
}

/** trace_range_search_impl for float rows, exported for the unit tests. */
CUVS_EXPORT auto trace_range_search(
  raft::resources const& res,
  const range_search_params& params,
  const bitplane_index<float, int64_t>& index,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_vector_view<const float, int64_t> radii) -> range_trace;

/** Whether `cal` was computed for `index`, or applies to any index. */
template <typename T>
auto is_calibration_of(raft::resources const& res,
                       const cuvs::neighbors::range_calibration& cal,
                       const bitplane_index<T, int64_t>& index) -> bool
{
  if (cal.metric != index.metric()) { return false; }
  if (cal.n_lists == 0 && cal.dim == 0 && cal.centroid_checksum == 0) { return true; }
  if (cal.n_lists != index.n_lists() || cal.dim != index.dim()) { return false; }
  return cal.centroid_checksum == rd::centers_checksum(res, index.centers());
}

/** Maps every ground-truth index to its list (-1 when the index has no such row). */
RAFT_KERNEL gt_lists_kernel(const int64_t* __restrict__ gt_indices,
                            int64_t n,
                            const int32_t* __restrict__ list_of_id,
                            int64_t n_rows,
                            int32_t* __restrict__ out)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n;
       i += int64_t{gridDim.x} * blockDim.x) {
    const int64_t id = gt_indices[i];
    out[i]           = (id >= 0 && id < n_rows) ? list_of_id[id] : -1;
  }
}

/** list_of_id[indices[pos]] = list of pos. */
RAFT_KERNEL list_of_id_kernel(const int64_t* __restrict__ offsets,
                              uint32_t n_lists,
                              const id_map_t* __restrict__ ids,
                              int64_t n_rows,
                              int32_t* __restrict__ out)
{
  for (int64_t pos = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; pos < n_rows;
       pos += int64_t{gridDim.x} * blockDim.x) {
    out[ids[pos]] = static_cast<int32_t>(find_list(offsets, n_lists, pos));
  }
}

/** Calibration of the probe margins (see ivf_rabitq_bitplane.hpp). */
template <typename T>
auto calibrate_range(raft::resources const& res,
                     const cuvs::neighbors::range_calibration_params& params,
                     const bitplane_index<T, int64_t>& index,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                     raft::device_vector_view<const int64_t, int64_t> gt_offsets,
                     raft::device_vector_view<const int64_t, int64_t> gt_indices,
                     raft::device_vector_view<const float, int64_t> gt_distances)
  -> cuvs::neighbors::range_calibration
{
  RAFT_EXPECTS(queries.extent(1) == index.dim(),
               "ivf_rabitq calibrate_range: the queries must have the index's dimension");
  RAFT_EXPECTS(gt_indices.extent(0) == gt_distances.extent(0),
               "ivf_rabitq calibrate_range: gt_indices and gt_distances must have the same size");
  auto stream       = raft::resource::get_cuda_stream(res);
  auto mr           = raft::resource::get_workspace_resource_ref(res);
  const int64_t b   = queries.extent(0);
  const int64_t n   = index.size();
  const bool cosine = index.metric() == cuvs::distance::DistanceType::CosineExpanded;
  rmm::device_uvector<int32_t> list_of_id(n, stream, mr);
  list_of_id_kernel<<<grid_for(n, 256), 256, 0, stream.get()>>>(index.list_offsets().data_handle(),
                                                                index.n_lists(),
                                                                index.indices().data_handle(),
                                                                n,
                                                                list_of_id.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  // the lists of the ground-truth entries, chunk by chunk (the ground truth may be in host memory)
  rd::gt_list_map map_lists;
  map_lists.map = [&](int64_t first, int64_t m, int32_t* lists) {
    gt_lists_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(
      gt_indices.data_handle() + first, m, list_of_id.data(), n, lists);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  };
  // the probe plan's queries: normalized for the cosine metric
  rmm::device_uvector<float> qc(cosine ? b * index.dim() : 0, stream, mr);
  rmm::device_uvector<double> qn2(cosine ? b : 0, stream, mr);
  if (cosine) {
    prepare_queries_kernel<<<grid_for(b * 32, 256), 256, 0, stream.get()>>>(
      queries.data_handle(), b, index.dim(), index.dim(), true, qc.data(), qn2.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  auto cal = rd::calibrate_margins(res,
                                   params,
                                   index.metric(),
                                   raft::make_device_matrix_view<const float, int64_t>(
                                     cosine ? qc.data() : queries.data_handle(), b, index.dim()),
                                   index.centers(),
                                   index.center_norms(),
                                   gt_offsets,
                                   map_lists,
                                   gt_distances);
  // the fingerprint of the index
  cal.n_lists           = index.n_lists();
  cal.dim               = index.dim();
  cal.centroid_checksum = rd::centers_checksum(res, index.centers());
  return cal;
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
