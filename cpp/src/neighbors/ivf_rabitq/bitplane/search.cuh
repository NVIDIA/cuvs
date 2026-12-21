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
#include "prep_kernels.cuh"
#include "rotation.cuh"
#include "row_file.hpp"
#include "search_kernels.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <rmm/device_uvector.hpp>

#include <cub/block/block_scan.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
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

/** Dataset ids of the pairs of a key buffer. */
RAFT_KERNEL pair_ids_kernel(key_source in,
                            int64_t m,
                            const int64_t* __restrict__ ids,
                            int64_t* __restrict__ out)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < m;
       i += int64_t{gridDim.x} * blockDim.x) {
    out[i] = ids[static_cast<uint32_t>(key_at(in, i))];
  }
}

/**
 * Optional device-side counters of a search, for benchmarks and diagnostics (not part of the
 * public API): `plan_stats` receives the probe plan's statistics (`rd::plan_stat`), and
 * `level_counts` the number of pairs each code level passed on (index l for level l; the last
 * level's count is the pairs the exact level received, with the accepted pairs in exact mode).
 * Copied asynchronously at the end of a batch (the last batch, when there are several).
 */
struct search_trace {
  int64_t* plan_stats   = nullptr;  ///< [rd::kNumPlanStats]
  int64_t* level_counts = nullptr;  ///< [n_levels]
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

/** One per-query buffer of pair keys between levels (see key_sink / key_source). */
struct band {
  band(raft::resources const& res, int64_t n_queries, uint32_t per_query)
    : keys(static_cast<size_t>(n_queries) * per_query,
           raft::resource::get_cuda_stream(res),
           raft::resource::get_workspace_resource_ref(res)),
      counts(n_queries,
             raft::resource::get_cuda_stream(res),
             raft::resource::get_workspace_resource_ref(res)),
      offsets(n_queries + 1,
              raft::resource::get_cuda_stream(res),
              raft::resource::get_workspace_resource_ref(res)),
      n(static_cast<uint32_t>(n_queries)),
      pq(per_query)
  {
  }
  void reset(cudaStream_t stream)
  {
    RAFT_CUDA_TRY(cudaMemsetAsync(counts.data(), 0, sizeof(unsigned long long) * n, stream));
  }
  /** The flat view, after the level writing it has run. */
  void finish(cudaStream_t stream)
  {
    band_offsets_kernel<<<1, kBandScanThreads, 0, stream>>>(counts.data(), n, pq, offsets.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  [[nodiscard]] auto sink() -> key_sink { return key_sink{keys.data(), counts.data(), pq}; }
  [[nodiscard]] auto source() const -> key_source
  {
    return key_source{keys.data(), offsets.data(), pq, n};
  }
  rmm::device_uvector<key_t> keys;
  rmm::device_uvector<unsigned long long> counts;
  rmm::device_uvector<int64_t> offsets;
  uint32_t n;
  uint32_t pq;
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

template <typename T>
void search_into_sink(raft::resources const& res,
                      const range_search_params& params,
                      const bitplane_index<T, int64_t>& index,
                      raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                      raft::device_vector_view<const float, int64_t> radii,
                      std::optional<raft::device_vector_view<const float, int64_t>> margins,
                      uint32_t per_query,
                      const accept_sink& out,
                      rd::filter_bitset bitset  = {},
                      const search_trace& trace = {})
{
  const int64_t b = queries.extent(0);
  if (b == 0) { return; }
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

  // 1. prep: the queries the scores use, rotated, quantized
  rmm::device_uvector<float> qs(b * pd, stream, mr);
  rmm::device_uvector<float> u(b * pd, stream, mr);
  rmm::device_uvector<int8_t> q8(b * pd, stream, mr);
  rmm::device_uvector<double> qn2(b, stream, mr);
  rmm::device_uvector<query_params> qp(b, stream, mr);
  prepare_queries_kernel<<<grid_for(b * 32, 256), 256, 0, stream.get()>>>(
    queries.data_handle(), b, dim, pd, cosine, qs.data(), qn2.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  rotate_rows(res, index, qs.data(), u.data(), b);
  quantize_queries_kernel<256>
    <<<static_cast<unsigned>(b), 256, 0, stream.get()>>>(u.data(),
                                                         qn2.data(),
                                                         radii.data_handle(),
                                                         radii.extent(0),
                                                         pd,
                                                         layout.bits[0],
                                                         l2,
                                                         cosine,
                                                         q8.data(),
                                                         qp.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  // the queries of the centroid scores: as given, or normalized (compact [b, dim])
  rmm::device_uvector<float> qc(cosine ? b * dim : 0, stream, mr);
  if (cosine) {
    RAFT_CUDA_TRY(cudaMemcpy2DAsync(qc.data(),
                                    sizeof(float) * dim,
                                    qs.data(),
                                    sizeof(float) * pd,
                                    sizeof(float) * dim,
                                    b,
                                    cudaMemcpyDeviceToDevice,
                                    stream.get()));
  }
  const auto qview = raft::make_device_matrix_view<const float, int64_t>(
    cosine ? qc.data() : queries.data_handle(), b, dim);

  // 2. plan
  const scan_choice choice = choose_scan(params, b, pd);
  rd::probe_plan_params pp;
  pp.rows_per_unit    = kRowsPerScanUnit;
  pp.queries_per_unit = choice.group;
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
      qn2.data(),
      qp.data(),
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

  // 3. per-query buffers of undecided pairs: two for the refine levels (ping-pong), one for the
  //    exact level (which also gets every code-accepted pair in exact mode)
  const uint32_t n_refine = n_levels - 1;
  const int n_bands       = n_refine == 0 ? 0 : (n_refine == 1 ? 1 : 2);
  std::vector<band> bands;
  bands.reserve(n_bands + 1);
  for (int i = 0; i <= n_bands; i++) {
    bands.emplace_back(res, b, per_query);
    bands.back().reset(stream.get());
  }
  band& check = bands[n_bands];
  // level l writes its undecided pairs to the exact level's buffer after the last level, else to
  // band (l % 2)
  auto level_out = [&](uint32_t l) -> band& {
    return l == n_refine ? check : bands[static_cast<int>(l % 2)];
  };
  auto record = [&](uint32_t l, band& bd) {
    if (trace.level_counts != nullptr) {
      raft::copy(trace.level_counts + l, bd.offsets.data() + b, 1, stream);
    }
  };

  // 4. level-0 scan
  scan_args sa{};
  sa.level0        = index.level_data(0);
  sa.factors       = reinterpret_cast<const float4*>(index.level_factor_data(0));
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
  sa.q8                 = q8.data();
  sa.qp                 = qp.data();
  sa.cq                 = plan.centroid_scores.data();
  sa.qn2                = qn2.data();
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
  sa.accept             = out;
  sa.undecided          = level_out(0).sink();
  sa.check              = check.sink();
  launch_scan(res, sa, choice, layout.bits[0]);

  // 5. refine levels: level l reads levels 0..l
  level_ptrs<const uint8_t*> levels{};
  for (uint32_t k = 0; k < n_levels; k++) {
    levels.p[k] = index.level_data(k);
  }
  for (uint32_t l = 1; l <= n_refine; l++) {
    band& in = level_out(l - 1);
    stop_full_queries(in.sink(), in.n, out, stream.get());
    in.finish(stream.get());
    record(l - 1, in);
    band& next = level_out(l);
    if (l >= 2 && &next != &check) { next.reset(stream.get()); }  // band (l % 2) was level l-2's
    refine_args ra{};
    ra.in                 = in.source();
    ra.levels             = levels;
    ra.layout             = layout;
    ra.level              = l;
    ra.factors            = reinterpret_cast<const float4*>(index.level_factor_data(l));
    ra.list_offsets       = index.list_offsets().data_handle();
    ra.ids                = index.indices().data_handle();
    ra.u                  = u.data();
    ra.qp                 = qp.data();
    ra.cq                 = plan.centroid_scores.data();
    ra.qn2                = qn2.data();
    ra.center_norms       = index.center_norms().data_handle();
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
    ra.accept             = out;
    ra.undecided          = next.sink();
    ra.check              = check.sink();
    launch_refine(res, ra);
  }

  // 6. exact level
  stop_full_queries(check.sink(), check.n, out, stream.get());
  check.finish(stream.get());
  record(n_refine, check);
  exact_args<T> ea{};
  ea.in  = check.source();
  ea.ids = index.indices().data_handle();
  // rows read from a file: the exact level's rows are gathered on the host (the stream is
  // synchronized here: twice for the pairs, once after the copy that frees the staging buffer)
  rmm::device_uvector<uint8_t> file_rows(0, stream, mr);
  rmm::device_uvector<int64_t> file_row_ids(0, stream, mr);
  rmm::device_uvector<uint64_t> file_row_offsets(0, stream, mr);
  bool run_exact = true;
  if (auto* file = index.row_file_data(); file != nullptr) {
    int64_t m = 0;
    raft::copy(&m, check.offsets.data() + check.n, 1, stream);
    raft::resource::sync_stream(res);
    run_exact = m > 0;
    if (run_exact) {
      rmm::device_uvector<int64_t> pair_ids(m, stream, mr);
      pair_ids_kernel<<<grid_for(m, 256), 256, 0, stream.get()>>>(
        check.source(), m, index.indices().data_handle(), pair_ids.data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      std::vector<int64_t> ids(m);
      raft::copy(ids.data(), pair_ids.data(), m, stream);
      raft::resource::sync_stream(res);
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      const auto gather = file->reader.make_plan(ids.data(), ids.size());
      auto staging      = file->acquire(res, gather.staging_bytes);
      file->reader.read(gather, staging.data());
      std::vector<uint64_t> offsets(ids.size());
      for (size_t i = 0; i < ids.size(); i++) {
        offsets[i] = gather.record_offsets[i] / sizeof(T);
      }
      file_rows.resize(gather.staging_bytes, stream);
      file_row_ids.resize(ids.size(), stream);
      file_row_offsets.resize(ids.size(), stream);
      raft::copy(file_rows.data(), staging.data(), gather.staging_bytes, stream);
      raft::copy(file_row_ids.data(), ids.data(), ids.size(), stream);
      raft::copy(file_row_offsets.data(), offsets.data(), offsets.size(), stream);
      raft::resource::sync_stream(res);  // before the staging buffer is reused
      ea.row_ids     = file_row_ids.data();
      ea.row_offsets = file_row_offsets.data();
      ea.n_row_ids   = static_cast<int64_t>(ids.size());
    }
    ea.rows = reinterpret_cast<const T*>(file_rows.data());
  } else {
    ea.rows = index.rows()->data_handle();
  }
  ea.queries    = queries.data_handle();
  ea.qs         = qs.data();
  ea.qp         = qp.data();
  ea.dim        = dim;
  ea.padded_dim = pd;
  ea.gamma_dim  = gamma_dim;
  ea.metric     = cosine ? 1 : (l2 ? 2 : 0);
  ea.accept     = out;
  if (run_exact) {
    constexpr int kThreads  = 256;
    static const int per_sm = [] {
      int v = 0;
      RAFT_CUDA_TRY(
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, exact_kernel<T>, kThreads, 0));
      return v;
    }();
    exact_kernel<T><<<std::max(1, per_sm) * sm_count(), kThreads, 0, stream.get()>>>(ea);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  if (trace.plan_stats != nullptr) {
    raft::copy(trace.plan_stats, plan.stats.data(), rd::kNumPlanStats, stream);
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
 * The caller-owned range search (see ivf_rabitq_bitplane.hpp), in internal query batches.
 * `band_need` (optional, [n_queries]) receives, per query, the capacity of the undecided-pair
 * buffers that keeps all of its pairs if it is `incomplete`, else 0 (for the owning form).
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
  int64_t* band_need = nullptr)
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
  rd::pair_sink sink(
    res, n_queries, rd::staging_capacity(res, indices.extent(0)), distances.has_value(), mr);
  sink.reset(res);
  // the cap (see "Result cap" in range_search.hpp)
  sink.max_k               = static_cast<uint64_t>(params.max_k);
  sink.lower_bound_totals  = params.max_k > 0 && !params.exact_totals;
  const uint64_t free_ws   = raft::resource::get_workspace_free_bytes(res);
  const int64_t budget     = band_budget(raft::resource::get_workspace_free_bytes(res));
  const uint32_t pq        = band_per_query(params, n_queries, budget);
  const uint64_t one_query = kBandBytesPerPair * uint64_t{pq} + 48;
  RAFT_EXPECTS(n_queries == 0 || one_query <= free_ws,
               "ivf_rabitq range_search: the undecided-pair buffers of one query (%u pairs per "
               "buffer, %llu bytes) do not fit in the free workspace (%llu bytes); probe fewer "
               "lists, use a smaller radius or a larger workspace",
               pq,
               static_cast<unsigned long long>(one_query),
               static_cast<unsigned long long>(free_ws));
  const int64_t bq =
    batch_queries(params, index.size(), index.n_lists(), index.padded_dim(), pq, budget);
  for (int64_t q0 = 0; q0 < n_queries; q0 += bq) {
    const int64_t m = std::min(bq, n_queries - q0);
    std::optional<raft::device_vector_view<const float, int64_t>> g;
    if (margins.has_value()) { g = batch_slice(*margins, q0, m); }
    search_into_sink(res,
                     params,
                     index,
                     raft::make_device_matrix_view<const float, int64_t>(
                       queries.data_handle() + q0 * index.dim(), m, index.dim()),
                     batch_slice(radii, q0, m),
                     g,
                     pq,
                     accept_sink{sink.view(), static_cast<uint32_t>(q0)},
                     bits);
  }
  rd::finalize_range_output(
    res,
    sink,
    row_offsets,
    indices,
    distances,
    n_neighbors,
    status,
    params.total_neighbors.extent(0) > 0 ? params.total_neighbors.data_handle() : nullptr);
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
 * searched again with their exact counts), at most what one call can stage.
 */
inline auto default_capacity(raft::resources const& res, int64_t n_queries) -> int64_t
{
  constexpr int64_t kPairsPerQuery = int64_t{1} << 16;
  const auto stage                 = static_cast<int64_t>(
    std::min<uint64_t>(rd::staging_capacity(res, std::numeric_limits<int64_t>::max()), 1ull << 62));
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
    params.capacity_hint > 0 ? params.capacity_hint : default_capacity(res, n_queries);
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
                      out.band_need);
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
                    out.band_need);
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
    params.query_status.extent(0) > 0 ? params.query_status.data_handle() : nullptr);
}

/** What a traced search did (see trace_range_search). */
struct range_trace {
  std::vector<int64_t> level_counts;  ///< pairs every code level passed on (see search_trace)
  int64_t file_rows = 0;              ///< rows the exact level read from a row file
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
  rd::pair_sink sink(res,
                     n_queries,
                     rd::staging_capacity(res, int64_t{1} << 30, n_queries, params.max_k),
                     false,
                     mr);
  sink.max_k              = static_cast<uint64_t>(params.max_k);
  sink.lower_bound_totals = params.max_k > 0 && !params.exact_totals;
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
  search_into_sink(res,
                   params,
                   index,
                   queries,
                   radii,
                   std::nullopt,
                   pq,
                   accept_sink{sink.view(), 0},
                   rd::filter_bitset{},
                   trace);
  out.level_counts.resize(counts.size());
  raft::update_host(out.level_counts.data(), counts.data(), counts.size(), stream);
  raft::resource::sync_stream(res);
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
                              const int64_t* __restrict__ ids,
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
