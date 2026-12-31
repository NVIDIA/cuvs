/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common.cuh"
#include "failure_budget.hpp"
#include "launch.cuh"
#include "scan_mma.cuh"
#include "scan_planner.hpp"
#include "search_kernels.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <algorithm>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

auto sm_count() -> int
{
  int dev = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev));
  static std::mutex mutex;
  static std::map<int, int> counts;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = counts.find(dev);
  if (it != counts.end()) { return it->second; }
  int n = 0;
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev));
  counts[dev] = n;
  return n;
}

auto persistent_grid(const void* kernel, int threads, size_t smem) -> int
{
  int dev = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev));
  using key_type = std::tuple<int, const void*, int, size_t>;
  static std::mutex mutex;
  static std::map<key_type, int> grids;
  static std::map<std::pair<int, const void*>, size_t> smem_limits;  // raised limits, never lowered
  const key_type key{dev, kernel, threads, smem};
  std::lock_guard<std::mutex> lock(mutex);
  auto it = grids.find(key);
  if (it != grids.end()) { return it->second; }
  if (smem > 48 * 1024) {
    auto& limit = smem_limits[{dev, kernel}];
    if (smem > limit) {
      RAFT_CUDA_TRY(cudaFuncSetAttribute(
        kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
      limit = smem;
    }
  }
  int per_sm = 0;
  RAFT_CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, threads, smem));
  const int grid = std::max(1, per_sm) * sm_count();
  grids[key]     = grid;
  return grid;
}

auto cached_error_multiplier(double probability, int64_t padded_dim) -> double
{
  static std::mutex mutex;
  static std::map<std::pair<double, int64_t>, double> cache;
  std::lock_guard<std::mutex> lock(mutex);
  const auto key = std::make_pair(probability, padded_dim);
  auto it        = cache.find(key);
  if (it != cache.end()) { return it->second; }
  const double e = error_multiplier(probability, padded_dim);
  cache[key]     = e;
  return e;
}

namespace {

/**
 * Whether the tensor-core scan was compiled for this device: an image JIT-compiled from PTX of an
 * architecture below sm_80 has a trapping body.
 */
auto mma_scan_compiled() -> bool
{
  cudaFuncAttributes attr{};
  RAFT_CUDA_TRY(cudaFuncGetAttributes(&attr, scan_mma_kernel<2, 2, false>));
  return attr.ptxVersion >= 80;
}

}  // namespace

auto current_scan_device() -> scan_device
{
  int dev = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev));
  static std::mutex mutex;
  static std::map<int, scan_device> devices;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = devices.find(dev);
  if (it != devices.end()) { return it->second; }
  int major = 0, minor = 0, smem = 0;
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  scan_device d;
  d.compute_capability = 10 * major + minor;
  if (!mma_scan_compiled()) { d.compute_capability = std::min(d.compute_capability, 79); }
  d.max_dynamic_smem = static_cast<size_t>(smem);
  devices[dev]       = d;
  return d;
}

auto choose_scan(const range_search_params& params, int64_t n_queries, uint32_t padded_dim)
  -> scan_choice
{
  return plan_scan_kernel(
    params.kernel, params.scan_group_size, n_queries, padded_dim, current_scan_device());
}

namespace {

static_assert(kScanThreads == 32 * kScanWarps, "scan block size");

template <int NT, int NB, bool Refusing, uint32_t PD, scan_epilogue E>
void launch_mma_instance(raft::resources const& res, const scan_args& args)
{
  auto kernel       = scan_mma_kernel<NT, NB, Refusing, PD, E>;
  const size_t smem = mma_scan_smem(8 * NT, args.padded_dim);
  const int threads = 32 * kScanWarps;
  const int grid    = persistent_grid(reinterpret_cast<const void*>(kernel), threads, smem);
  kernel<<<grid, threads, smem, raft::resource::get_cuda_stream(res).get()>>>(args);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** The instance of epilogue E with the compile-time padded dimension args.padded_dim. */
template <int NT, int NB, bool Refusing, scan_epilogue E, uint32_t D, uint32_t... More>
void launch_mma_padded(raft::resources const& res,
                       const scan_args& args,
                       std::integer_sequence<uint32_t, D, More...>)
{
  if (args.padded_dim == D) { return launch_mma_instance<NT, NB, Refusing, D, E>(res, args); }
  if constexpr (sizeof...(More) > 0) {
    launch_mma_padded<NT, NB, Refusing, E>(res, args, std::integer_sequence<uint32_t, More...>{});
  } else {
    RAFT_FAIL("ivf_rabitq range_search: no scan instance of padded dimension %u", args.padded_dim);
  }
}

/** The tensor-core scan instance of plan_mma_epilogue's dispatch table for this search. */
template <int NT, int NB, bool Refusing>
void launch_mma(raft::resources const& res, const scan_args& args)
{
  mma_scan_search s;
  s.level0_bits     = NB;
  s.group           = 8 * NT;
  s.padded_dim      = args.padded_dim;
  s.fp32_factors    = args.factors != nullptr;
  s.filtered        = args.bitset.bits != nullptr;
  s.exact           = args.exact;
  s.refine_accepted = args.refine_accepted;
  // only the table's (level-0 bits, group) pairs have specialized instances
  if constexpr (NB == 2 && (NT == 2 || NT == 4)) {
    switch (plan_mma_epilogue(s)) {
      case scan_epilogue::any:
        return launch_mma_padded<NT, NB, Refusing, scan_epilogue::any>(
          res, args, mma_scan_padded_dims{});
      case scan_epilogue::exact:  // writes nothing to the sink: one instance for both
        return launch_mma_padded<NT, NB, false, scan_epilogue::exact>(
          res, args, mma_scan_padded_dims{});
      case scan_epilogue::general: break;
    }
  } else {
    RAFT_EXPECTS(plan_mma_epilogue(s) == scan_epilogue::general,
                 "ivf_rabitq range_search: no specialized scan instance of this group");
  }
  launch_mma_instance<NT, NB, Refusing, 0, scan_epilogue::general>(res, args);
}

template <int NB, bool Refusing>
void launch_mma_group(raft::resources const& res, const scan_args& args, uint32_t group)
{
  switch (group) {
    case 16: return launch_mma<2, NB, Refusing>(res, args);
    case 32: return launch_mma<4, NB, Refusing>(res, args);
    case 64: return launch_mma<8, NB, Refusing>(res, args);
    default: RAFT_FAIL("ivf_rabitq range_search: unsupported tensor-core group size %u", group);
  }
}

template <int G, int NB, bool Refusing>
void launch_dp4a(raft::resources const& res, const scan_args& args)
{
  auto kernel       = scan_dp4a_kernel<G, NB, Refusing>;
  const size_t smem = static_cast<size_t>(G) * args.padded_dim;  // int8 queries
  const int threads = 32 * kScanWarps;
  const int grid    = persistent_grid(reinterpret_cast<const void*>(kernel), threads, smem);
  kernel<<<grid, threads, smem, raft::resource::get_cuda_stream(res).get()>>>(args);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <int NB, bool Refusing>
void launch_dp4a_group(raft::resources const& res, const scan_args& args, uint32_t group)
{
  switch (group) {
    case 1: return launch_dp4a<1, NB, Refusing>(res, args);
    case 2: return launch_dp4a<2, NB, Refusing>(res, args);
    case 4: return launch_dp4a<4, NB, Refusing>(res, args);
    case 8: return launch_dp4a<8, NB, Refusing>(res, args);
    default: RAFT_FAIL("ivf_rabitq range_search: unsupported dp4a group size %u", group);
  }
}

template <int NB, bool Refusing>
void launch_scan_nb(raft::resources const& res, const scan_args& args, const scan_choice& choice)
{
  auto a        = args;
  a.unit_bucket = 0;
  if (choice.kernel == scan_kernel::mma) {
    launch_mma_group<NB, Refusing>(res, a, choice.group);
  } else {
    launch_dp4a_group<NB, Refusing>(res, a, choice.group);
  }
  // the lists probed by more queries, bucket by bucket (see probe_plan_params::bucket_above)
  for (int k = 0; k + 1 < kScanBuckets && choice.bucket_group[k] > 0; k++) {
    a.unit_bucket = k + 1;
    launch_mma_group<NB, Refusing>(res, a, choice.bucket_group[k]);
  }
}

template <int NB>
void launch_scan_nb(raft::resources const& res, const scan_args& args, const scan_choice& choice)
{
  // a sink that stages every pair scans without the cap and bound paths
  if (args.accept.refusing()) {
    launch_scan_nb<NB, true>(res, args, choice);
  } else {
    launch_scan_nb<NB, false>(res, args, choice);
  }
}

}  // namespace

void launch_scan(raft::resources const& res,
                 const scan_args& args,
                 const scan_choice& choice,
                 uint32_t level0_bits)
{
  switch (level0_bits) {
    case 1: return launch_scan_nb<1>(res, args, choice);
    case 2: return launch_scan_nb<2>(res, args, choice);
    case 4: return launch_scan_nb<4>(res, args, choice);
    default: RAFT_FAIL("ivf_rabitq range_search: level 0 must have 1, 2 or 4 bits");
  }
}

namespace {

template <int S>
void launch_refine_lanes(raft::resources const& res, const refine_args& args)
{
  constexpr int kThreads = 256;
  auto stream            = raft::resource::get_cuda_stream(res).get();
  if (args.staged) {
    const size_t smem = refine_smem_bytes(args, kThreads, S);
    const int grid =
      persistent_grid(reinterpret_cast<const void*>(refine_kernel<S, true>), kThreads, smem);
    refine_kernel<S, true><<<grid, kThreads, smem, stream>>>(args);
  } else {
    const int grid =
      persistent_grid(reinterpret_cast<const void*>(refine_kernel<S, false>), kThreads, 0);
    refine_kernel<S, false><<<grid, kThreads, 0, stream>>>(args);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace

void launch_refine(raft::resources const& res, const refine_args& args)
{
  switch (refine_lanes(args.padded_dim)) {
    case 2: return launch_refine_lanes<2>(res, args);
    case 4: return launch_refine_lanes<4>(res, args);
    case 8: return launch_refine_lanes<8>(res, args);
    case 16: return launch_refine_lanes<16>(res, args);
    default: return launch_refine_lanes<32>(res, args);
  }
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane

namespace cuvs::neighbors::ivf_rabitq {

auto bitplane_memory(int64_t n_rows,
                     uint32_t dim,
                     const bitplane_index_params& params,
                     const range_search_params& search,
                     int64_t n_queries,
                     size_t row_size,
                     std::optional<uint32_t> host_levels) -> bitplane_memory_estimate
{
  namespace bp = detail::bitplane;
  auto est     = bitplane_memory(n_rows, dim, params, row_size, host_levels);
  RAFT_EXPECTS(n_queries > 0, "bitplane_memory: n_queries must be positive");
  const uint32_t pd = raft::round_up_safe<uint32_t>(dim, bp::kChunkDim);
  const uint64_t nl = params.n_lists;
  const bp::scan_device dev{80, 227 * 1024};  // a GPU with the tensor-core scan
  // the band budget of a workspace with 4 GiB free
  const uint32_t pq = bp::band_per_query(search, n_queries, bp::kBandBudget);
  const int64_t b   = std::min(
    n_queries, bp::plan_batch(search, n_rows, params.n_lists, pd, pq, bp::kBandBudget, dev));
  const auto pp =
    bp::plan_params(bp::plan_scan_kernel(search.kernel, search.scan_group_size, b, pd, dev));
  const uint64_t ub = static_cast<uint64_t>(b);
  bitplane_memory_estimate::search_workspace s;
  s.batch = b;
  s.group = pp.last_queries_per_unit();
  // three key buffers (8 bytes per pair) with their 64-bit counts and offsets
  s.band_bytes = ub * (3 * 8 * uint64_t{pq} + 3 * 16);
  // the plan the search allocates: unit arrays, centroid scores, the list -> query map, probe bits
  s.plan_bytes = cuvs::neighbors::detail::range::probe_plan::storage_bytes(
    b, static_cast<int64_t>(nl), n_rows, pp);
  // fp32, rotated and int8 queries, per-query constants (and the normalized queries for cosine)
  s.query_bytes =
    ub * (uint64_t{pd} * 9 + 64) +
    (params.metric == cuvs::distance::DistanceType::CosineExpanded ? ub * dim * 4 : 0);
  // the exact level's regroup (rows in device memory and no graph capture assumed): the pairs
  // (when the index has no refine levels) and the bucket counters
  const bool regroup = search.exact_regroup &&
                       search.select == cuvs::neighbors::range_select::any && search.max_k == 0 &&
                       b >= bp::kRegroupMinQueries;
  const bool own_pairs = est.levels.size() <= 1;  // no refine levels
  s.regroup_bytes      = regroup ? bp::make_regroup_layout(n_rows, pq, b, own_pairs).bytes : 0;
  s.total_bytes        = s.band_bytes + s.plan_bytes + s.query_bytes + s.regroup_bytes;
  // the owning form's outputs (see search_workspace::owning_bytes): the slots and per-query arrays
  // of its first search, which hold its rows while the queries that lost candidates are searched
  // again, and those of one later search, with the query, radius and margin it gathers
  {
    namespace rd      = cuvs::neighbors::detail::range;
    const bool best   = search.select == cuvs::neighbors::range_select::best;
    const uint64_t nq = static_cast<uint64_t>(n_queries);
    const uint64_t qb =
      rd::kOwningQueryBytes + (best && search.max_k > 0 ? rd::kOwningBoundBytes : 0);
    // one call's staging with 4 GiB free (see rd::owning_staging_capacity)
    const uint64_t ws_free = uint64_t{4} << 30;
    const uint64_t fixed   = rd::kOwningCallBytes + nq * qb;
    const uint64_t stage =
      ws_free > fixed ? (ws_free - fixed) / rd::owning_bytes_per_pair(best) : 0;
    const uint64_t per_query =
      search.max_k > 0 ? static_cast<uint64_t>(search.max_k) : uint64_t{1} << 16;
    uint64_t slots = per_query > stage / nq ? stage : nq * per_query;
    if (search.max_k <= 0 && search.capacity_hint > 0) {
      slots = static_cast<uint64_t>(search.capacity_hint);
    }
    const uint64_t later = search.max_k > 0 && per_query <= stage / nq ? nq * per_query : stage;
    const uint64_t later_query_bytes =
      qb + sizeof(int64_t) + uint64_t{dim} * sizeof(float) + 2 * sizeof(float);
    s.owning_bytes = rd::kOwningSlotBytes * std::max<uint64_t>(slots, 1) + nq * qb +
                     rd::kOwningSlotBytes * later + nq * later_query_bytes;
  }
  est.search = s;
  return est;
}

}  // namespace cuvs::neighbors::ivf_rabitq

namespace cuvs::neighbors::ivf_rabitq::helpers {

auto range_failure_probability(double eps0, int64_t padded_dim) -> double
{
  return detail::bitplane::failure_probability(eps0, padded_dim);
}

auto range_error_multiplier(double probability, int64_t padded_dim) -> double
{
  return detail::bitplane::error_multiplier(probability, padded_dim);
}

}  // namespace cuvs::neighbors::ivf_rabitq::helpers
