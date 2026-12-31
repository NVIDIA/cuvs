/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "calibration.cuh"

#include <raft/core/detail/macros.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_segmented_sort.cuh>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace cuvs::neighbors::detail::range {

namespace kernels {

/**
 * The gap of a ground-truth entry: of its list, for a match within the radius in a list of the
 * index (`counted`), +inf otherwise (and for a NaN gap: no NaN keys in the selection).
 */
__device__ inline float entry_gap(const float* __restrict__ scores,  // the query's [n_lists]
                                  float qn2,
                                  const float* __restrict__ center_norms,
                                  int32_t list,
                                  float distance,
                                  cuvs::distance::DistanceType metric,
                                  bool sim,
                                  const float* __restrict__ spreads,  // null: gap rule, else cap
                                  float radius,
                                  float center_scale,
                                  bool& counted)
{
  float g = std::numeric_limits<float>::infinity();
  counted = false;
  if (in_range(sim, distance, radius) && list >= 0) {
    // the planner's scaled terms (make_probe_plan's center_scale), bit for bit
    g = probe_gap_rule(metric,
                       spreads,
                       list,
                       center_scale * scores[list],
                       center_scale * center_norms[list],
                       qn2,
                       radius);
    if (g != g) { g = std::numeric_limits<float>::infinity(); }
    counted = true;
  }
  return g;
}

/**
 * One block per tuning query of a chunk: the gap of every ground-truth entry (see entry_gap), and
 * the number of matches within the radius.
 */
RAFT_KERNEL calibration_gaps(
  const float* __restrict__ centroid_scores,  // [chunk queries, n_lists]
  const float* __restrict__ query_sqnorms,    // [chunk queries] or null
  const float* __restrict__ center_norms,
  const int64_t* __restrict__ seg,       // [chunk queries + 1], entry offsets within the chunk
  const int32_t* __restrict__ gt_lists,  // [chunk entries]
  const float* __restrict__ gt_distances,
  int64_t n_lists,
  cuvs::distance::DistanceType metric,
  const float* __restrict__ spreads,  // null: gap rule, else cap rule
  float radius,
  float center_scale,
  float* __restrict__ gaps,  // [chunk entries]
  int32_t* __restrict__ counts)
{
  const int64_t qb    = blockIdx.x;
  const int64_t begin = seg[qb], end = seg[qb + 1];
  const bool sim  = is_similarity(metric);
  const float qn2 = query_sqnorms != nullptr ? query_sqnorms[qb] : 0.f;
  const float* qs = centroid_scores + qb * n_lists;
  int32_t c       = 0;
  for (int64_t e = begin + threadIdx.x; e < end; e += blockDim.x) {
    bool counted = false;
    gaps[e]      = entry_gap(qs,
                        qn2,
                        center_norms,
                        gt_lists[e],
                        gt_distances[e],
                        metric,
                        sim,
                        spreads,
                        radius,
                        center_scale,
                        counted);
    c += counted ? 1 : 0;
  }
  using reduce = cub::BlockReduce<int32_t, 256>;
  __shared__ typename reduce::TempStorage tmp;
  const int32_t total = reduce(tmp).Sum(c);
  if (threadIdx.x == 0) { counts[qb] = total; }
}

/**
 * The rank (1-based, at least 1) of a query's margin among its n gaps: ceil(coverage n), less a
 * tolerance of 1e-9 for products that should be integers. One fused multiply-add, on the device
 * (whole-query chunks) and on the host (split queries) alike, so the two paths agree bit for bit
 * whatever the compiler would contract.
 */
__host__ __device__ inline auto margin_rank(double coverage, int64_t n) -> int64_t
{
  const auto need = static_cast<int64_t>(::ceil(::fma(coverage, static_cast<double>(n), -1e-9)));
  return need < 1 ? 1 : need;
}

/**
 * The margin of every query of a chunk: the margin_rank-th smallest of its sorted gaps (NaN
 * without matches).
 */
RAFT_KERNEL pick_margins(const float* __restrict__ sorted,
                         const int64_t* __restrict__ seg,
                         const int32_t* __restrict__ counts,
                         int64_t n_queries,
                         double coverage,
                         float* __restrict__ out)
{
  const int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (j >= n_queries) { return; }
  const int32_t n = counts[j];
  if (n == 0) {
    out[j] = std::numeric_limits<float>::quiet_NaN();
    return;
  }
  out[j] = sorted[seg[j] + margin_rank(coverage, n) - 1];
}

/** Bits of a radix-selection digit, and digits of a float key. */
constexpr int kSelectBits    = 8;
constexpr int kSelectBins    = 1 << kSelectBits;
constexpr int kSelectPasses  = 32 / kSelectBits;
constexpr int kMaxRulePoints = 2 * kMaxCalibrationPoints;

/** The unsigned key of a float that orders as the float (as the radix sort orders it). */
__host__ __device__ inline uint32_t float_key(uint32_t bits)
{
  return (bits & 0x80000000u) != 0 ? ~bits : (bits | 0x80000000u);
}

/** The float bits of a key (inverse of float_key). */
__host__ __device__ inline uint32_t key_bits(uint32_t key)
{
  return (key & 0x80000000u) != 0 ? (key & 0x7fffffffu) : ~key;
}

/** A pass of the radix selection of one query's margins, by value. */
struct select_pass {
  int n_points;
  float radii[kMaxCalibrationPoints];
  uint32_t prefix[kMaxRulePoints];  // the digits selected so far, of every (rule, point)
  uint32_t mask[kMaxRulePoints];
  int shift;  // of this pass's digit
};

/**
 * One pass of the radix selection over a sub-chunk of one query's entries: the histogram of the
 * digit at `shift` of the gap keys that match the selected prefix, per (rule, point) =
 * blockIdx.y (rule = blockIdx.y / n_points, 1: cap with `spreads`). With `counts`, also the
 * number of matches within the radius.
 */
RAFT_KERNEL select_histogram(const float* __restrict__ scores,        // the query's [n_lists]
                             const float* __restrict__ query_sqnorm,  // [1] or null
                             const float* __restrict__ center_norms,
                             const int32_t* __restrict__ gt_lists,  // [n]
                             const float* __restrict__ gt_distances,
                             int64_t n,
                             cuvs::distance::DistanceType metric,
                             const float* __restrict__ spreads,
                             float center_scale,
                             select_pass pass,
                             unsigned long long* __restrict__ hist,  // [rule points, bins]
                             unsigned long long* __restrict__ counts)
{
  __shared__ uint32_t h[kSelectBins];
  for (int i = threadIdx.x; i < kSelectBins; i += blockDim.x) {
    h[i] = 0;
  }
  __syncthreads();
  const int pr          = blockIdx.y;
  const int p           = pr % pass.n_points;
  const float* sp       = pr >= pass.n_points ? spreads : nullptr;
  const bool sim        = is_similarity(metric);
  const float qn2       = query_sqnorm != nullptr ? query_sqnorm[0] : 0.f;
  const uint32_t prefix = pass.prefix[pr], mask = pass.mask[pr];
  uint32_t c = 0;
  for (int64_t e = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; e < n;
       e += int64_t(gridDim.x) * blockDim.x) {
    bool counted  = false;
    const float g = entry_gap(scores,
                              qn2,
                              center_norms,
                              gt_lists[e],
                              gt_distances[e],
                              metric,
                              sim,
                              sp,
                              pass.radii[p],
                              center_scale,
                              counted);
    c += counted ? 1 : 0;
    const uint32_t key = float_key(__float_as_uint(g));
    if ((key & mask) == prefix) { atomicAdd(h + ((key >> pass.shift) & (kSelectBins - 1)), 1u); }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kSelectBins; i += blockDim.x) {
    if (h[i] > 0) { atomicAdd(hist + pr * kSelectBins + i, (unsigned long long)h[i]); }
  }
  if (counts != nullptr) {
    using reduce = cub::BlockReduce<uint32_t, 256>;
    __shared__ typename reduce::TempStorage tmp;
    const uint32_t total = reduce(tmp).Sum(c);
    if (threadIdx.x == 0 && total > 0) { atomicAdd(counts + pr, (unsigned long long)total); }
  }
}

/** The calibration points and both rules' margins, by value. */
struct rule_points {
  int n_points;
  float radii[kMaxCalibrationPoints];
  float gap_margins[kMaxCalibrationPoints];
  float cap_margins[kMaxCalibrationPoints];
};

/**
 * Rows probed by a batch of tuning queries at every calibration point, under each rule with its
 * margin: rows[p] (gap) and rows[kMaxCalibrationPoints + p] (cap). Grid (lists / 256, queries,
 * points).
 */
RAFT_KERNEL probed_rows(const float* __restrict__ centroid_scores,  // [batch, n_lists]
                        const float* __restrict__ query_sqnorms,    // [batch] or null
                        const float* __restrict__ center_norms,
                        const uint32_t* __restrict__ list_sizes,
                        const float* __restrict__ spreads,
                        int64_t n_lists,
                        cuvs::distance::DistanceType metric,
                        float center_scale,
                        rule_points pts,
                        unsigned long long* __restrict__ rows)
{
  const int64_t list   = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const int64_t qb     = blockIdx.y;
  const int p          = blockIdx.z;
  unsigned long long g = 0, c = 0;
  if (list < n_lists) {
    const uint32_t size = list_sizes[list];
    if (size > 0) {
      const float cs  = center_scale * centroid_scores[qb * n_lists + list];
      const float cn  = center_scale * center_norms[list];
      const float qn2 = query_sqnorms != nullptr ? query_sqnorms[qb] : 0.f;
      if (probe_gap(metric, cs, cn, qn2, pts.radii[p]) <= pts.gap_margins[p]) { g = size; }
      if (probe_gap_cap(metric, cs, cn, qn2, pts.radii[p], spreads[list]) <= pts.cap_margins[p]) {
        c = size;
      }
    }
  }
  using reduce = cub::BlockReduce<unsigned long long, 256>;
  __shared__ typename reduce::TempStorage tmp;
  const unsigned long long sg = reduce(tmp).Sum(g);
  __syncthreads();
  const unsigned long long sc = reduce(tmp).Sum(c);
  if (threadIdx.x == 0) {
    if (sg > 0) { atomicAdd(rows + p, sg); }
    if (sc > 0) { atomicAdd(rows + kMaxCalibrationPoints + p, sc); }
  }
}

/** offsets[i] -= base. */
RAFT_KERNEL rebase_offsets(int64_t* offsets, int64_t n, int64_t base)
{
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { offsets[i] -= base; }
}

}  // namespace kernels

namespace kernels {

RAFT_KERNEL probe_margins(margin_table table,
                          const float* __restrict__ radii,
                          int64_t n,
                          float* __restrict__ out)
{
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { out[i] = table.margin(radii[i]); }
}

}  // namespace kernels

void margins_from_calibration(raft::resources const& res,
                              const cuvs::neighbors::range_calibration& calibration,
                              raft::device_vector_view<const float, int64_t> radii,
                              raft::device_vector_view<float, int64_t> margins)
{
  RAFT_EXPECTS(margins.extent(0) == radii.extent(0), "One margin per radius");
  check_range_metric(calibration.metric);
  const auto table = make_margin_table(calibration);
  const int64_t n  = radii.extent(0);
  if (n == 0) { return; }
  kernels::probe_margins<<<raft::div_rounding_up_safe<int64_t>(n, 256),
                           256,
                           0,
                           raft::resource::get_cuda_stream(res).get()>>>(
    table, radii.data_handle(), n, margins.data_handle());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

auto centers_checksum(raft::resources const& res,
                      raft::device_matrix_view<const float, int64_t, raft::row_major> centers)
  -> uint64_t
{
  const int64_t n  = centers.extent(0) * centers.extent(1);
  const float* ptr = centers.data_handle();
  const auto sum   = thrust::transform_reduce(
    raft::resource::get_thrust_policy(res),
    thrust::counting_iterator<int64_t>(0),
    thrust::counting_iterator<int64_t>(n),
    [ptr] __device__(int64_t i) -> unsigned long long {
      uint64_t x = (uint64_t(__float_as_uint(ptr[i])) << 32) ^ uint64_t(i);
      x += 0x9e3779b97f4a7c15ull;  // splitmix64
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
      return static_cast<unsigned long long>(x ^ (x >> 31));
    },
    0ull,
    thrust::plus<unsigned long long>());
  return static_cast<uint64_t>(sum) ^ (uint64_t(centers.extent(0)) << 40) ^
         uint64_t(centers.extent(1));
}

auto calibrate_margins(raft::resources const& res,
                       const cuvs::neighbors::range_calibration_params& params,
                       cuvs::distance::DistanceType metric,
                       raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                       raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
                       raft::device_vector_view<const float, int64_t> center_norms,
                       raft::device_vector_view<const int64_t, int64_t> gt_offsets,
                       const gt_list_map& map_lists,
                       raft::device_vector_view<const float, int64_t> gt_distances,
                       raft::device_vector_view<const uint32_t, int64_t> list_sizes,
                       raft::device_vector_view<const float, int64_t> list_spreads,
                       float center_scale) -> cuvs::neighbors::range_calibration
{
  check_range_metric(metric);
  check_calibration_params(params);
  const int64_t n_queries = queries.extent(0);
  const int64_t n_lists   = centers.extent(0);
  const int64_t dim       = centers.extent(1);
  const int64_t n_entries = gt_distances.extent(0);
  RAFT_EXPECTS(queries.extent(1) == dim, "Query and center dimensions differ");
  RAFT_EXPECTS(gt_offsets.extent(0) == n_queries + 1,
               "gt_offsets must have n_queries + 1 elements");
  // both rules (the cap rule needs the lists' spreads and sizes), or the gap rule alone
  const auto forced = params.rule;
  RAFT_EXPECTS(forced != cuvs::neighbors::range_probe_rule::cap || list_spreads.extent(0) > 0,
               "The cap rule needs the lists' spreads");
  const bool both = list_spreads.extent(0) > 0 && forced != cuvs::neighbors::range_probe_rule::gap;
  RAFT_EXPECTS(!both || (list_spreads.extent(0) == n_lists && list_sizes.extent(0) == n_lists),
               "The cap rule needs one spread and one size per list");
  const float* spreads = both ? list_spreads.data_handle() : nullptr;
  auto stream          = raft::resource::get_cuda_stream(res);
  auto mr              = raft::resource::get_workspace_resource_ref(res);
  const bool sim       = is_similarity(metric);
  const bool l2        = probe_needs_sqnorms(metric, spreads);  // |q|^2: L2, or InnerProduct cap

  // radii from the most to the least selective
  std::vector<float> radii = params.radii;
  std::sort(radii.begin(), radii.end(), [sim](float a, float b) { return sim ? a > b : a < b; });
  const auto n_points = radii.size();

  std::vector<int64_t> offsets_h(n_queries + 1);
  raft::update_host(offsets_h.data(), gt_offsets.data_handle(), n_queries + 1, stream);
  raft::resource::sync_stream(res);
  RAFT_EXPECTS(offsets_h[0] >= 0, "Ground truth: gt_offsets[0] must not be negative");
  for (int64_t q = 0; q < n_queries; q++) {
    RAFT_EXPECTS(offsets_h[q + 1] >= offsets_h[q],
                 "Ground truth: gt_offsets must be non-decreasing (query %ld)",
                 static_cast<long>(q));
  }
  RAFT_EXPECTS(offsets_h[n_queries] <= n_entries,
               "Ground truth: gt_offsets[n_queries] = %ld exceeds the %ld entries",
               static_cast<long>(offsets_h[n_queries]),
               static_cast<long>(n_entries));

  // per rule and point, the per-query margins of the queries with matches
  const int n_rules = both ? 2 : 1;
  const auto n_pr   = n_points * n_rules;  // (rule, point) = rule * n_points + point
  std::vector<std::vector<float>> dq(n_pr);
  std::vector<int64_t> with_matches(n_points, 0);
  constexpr int64_t kBatch = 1024;
  const int64_t bmax       = std::min(kBatch, n_queries);
  rmm::device_uvector<float> scores(bmax * n_lists, stream, mr);
  rmm::device_uvector<float> sqnorms(bmax, stream, mr);
  rmm::device_uvector<int64_t> seg(bmax + 1, stream, mr);
  rmm::device_uvector<int32_t> counts(n_pr * bmax, stream, mr);
  rmm::device_uvector<float> picked(n_pr * bmax, stream, mr);
  rmm::device_uvector<unsigned long long> hist(n_pr * kernels::kSelectBins + n_pr, stream, mr);
  std::vector<int32_t> counts_h(n_pr * bmax);
  std::vector<float> picked_h(n_pr * bmax);
  // the pairs of a chunk: half of what the workspace can still give (see calibration.cuh)
  const size_t bytes_per_pair = 8 + std::max<size_t>(map_lists.bytes_per_entry, 12);
  const int64_t budget        = std::clamp<int64_t>(
    static_cast<int64_t>(raft::resource::get_workspace_free_bytes(res) / 2 / bytes_per_pair),
    int64_t{256},
    int64_t{1} << 30);
  // the lists and distances of the ground-truth entries [first, first + n)
  auto load_entries = [&](int64_t first, int64_t n, int32_t* lists, float* distances) {
    if (n == 0) { return; }
    map_lists.map(first, n, lists);
    raft::copy(distances, gt_distances.data_handle() + first, n, stream);
  };

  // queries [qa, qc) of the batch at q0, whose entries fit the budget
  auto whole_queries = [&](int64_t q0, int64_t qa, int64_t qc) {
    const int64_t nq = qc - qa;
    const int64_t ea = offsets_h[qa];
    const int64_t m  = offsets_h[qc] - ea;
    rmm::device_uvector<int32_t> lists(m, stream, mr);
    rmm::device_uvector<float> distances(m, stream, mr);
    load_entries(ea, m, lists.data(), distances.data());
    raft::copy(seg.data(), gt_offsets.data_handle() + qa, nq + 1, stream);
    // segment offsets relative to the chunk's first entry
    kernels::
      rebase_offsets<<<raft::div_rounding_up_safe<int64_t>(nq + 1, 256), 256, 0, stream.get()>>>(
        seg.data(), nq + 1, ea);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    rmm::device_uvector<float> gaps(m, stream, mr);
    rmm::device_uvector<float> sorted(m, stream, mr);
    size_t bytes = 0;
    if (m > 0) {
      RAFT_CUDA_TRY(cub::DeviceSegmentedSort::SortKeys(nullptr,
                                                       bytes,
                                                       gaps.data(),
                                                       sorted.data(),
                                                       m,
                                                       nq,
                                                       seg.data(),
                                                       seg.data() + 1,
                                                       stream.get()));
    }
    rmm::device_uvector<char> tmp(bytes, stream, mr);
    for (size_t pr = 0; pr < n_pr; pr++) {
      const size_t p = pr % n_points;
      const int rule = static_cast<int>(pr / n_points);  // 0: gap, 1: cap
      kernels::calibration_gaps<<<nq, 256, 0, stream.get()>>>(
        scores.data() + (qa - q0) * n_lists,
        l2 ? sqnorms.data() + (qa - q0) : nullptr,
        center_norms.data_handle(),
        seg.data(),
        lists.data(),
        distances.data(),
        n_lists,
        metric,
        rule == 1 ? spreads : nullptr,
        radii[p],
        center_scale,
        gaps.data(),
        counts.data() + pr * nq);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      if (m > 0) {
        RAFT_CUDA_TRY(cub::DeviceSegmentedSort::SortKeys(tmp.data(),
                                                         bytes,
                                                         gaps.data(),
                                                         sorted.data(),
                                                         m,
                                                         nq,
                                                         seg.data(),
                                                         seg.data() + 1,
                                                         stream.get()));
      }
      kernels::pick_margins<<<raft::div_rounding_up_safe<int64_t>(nq, 256), 256, 0, stream.get()>>>(
        sorted.data(),
        seg.data(),
        counts.data() + pr * nq,
        nq,
        params.coverage,
        picked.data() + pr * nq);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    // the chunk's values are packed by (rule, point) with a stride of nq: only written values
    raft::update_host(counts_h.data(), counts.data(), n_pr * nq, stream);
    raft::update_host(picked_h.data(), picked.data(), n_pr * nq, stream);
    raft::resource::sync_stream(res);
    for (size_t pr = 0; pr < n_pr; pr++) {
      for (int64_t j = 0; j < nq; j++) {
        if (counts_h[pr * nq + j] == 0) { continue; }
        dq[pr].push_back(picked_h[pr * nq + j]);
        if (pr < n_points) { with_matches[pr]++; }
      }
    }
  };

  // query q of the batch at q0, whose entries exceed the budget: the margins of every rule and
  // point by radix selection over sub-chunks of its entries
  auto split_query = [&](int64_t q0, int64_t q) {
    const int64_t first = offsets_h[q], n = offsets_h[q + 1] - first;
    kernels::select_pass pass{};
    pass.n_points = static_cast<int>(n_points);
    for (size_t p = 0; p < n_points; p++) {
      pass.radii[p] = radii[p];
    }
    std::vector<int64_t> rank(n_pr, 0);  // 1-based, among the keys matching the prefix
    std::vector<unsigned long long> hist_h(hist.size());
    for (int it = 0; it < kernels::kSelectPasses; it++) {
      pass.shift = 32 - kernels::kSelectBits * (it + 1);
      RAFT_CUDA_TRY(
        cudaMemsetAsync(hist.data(), 0, hist.size() * sizeof(unsigned long long), stream.get()));
      for (int64_t s0 = 0; s0 < n; s0 += budget) {
        const int64_t m = std::min(budget, n - s0);
        rmm::device_uvector<int32_t> lists(m, stream, mr);
        rmm::device_uvector<float> distances(m, stream, mr);
        load_entries(first + s0, m, lists.data(), distances.data());
        dim3 grid(static_cast<unsigned>(
                    std::min<int64_t>(raft::div_rounding_up_safe<int64_t>(m, 256), 1024)),
                  static_cast<unsigned>(n_pr));
        kernels::select_histogram<<<grid, 256, 0, stream.get()>>>(
          scores.data() + (q - q0) * n_lists,
          l2 ? sqnorms.data() + (q - q0) : nullptr,
          center_norms.data_handle(),
          lists.data(),
          distances.data(),
          m,
          metric,
          spreads,
          center_scale,
          pass,
          hist.data(),
          it == 0 ? hist.data() + n_pr * kernels::kSelectBins : nullptr);
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      }
      raft::update_host(hist_h.data(), hist.data(), hist.size(), stream);
      raft::resource::sync_stream(res);
      for (size_t pr = 0; pr < n_pr; pr++) {
        if (it == 0) {
          const auto c = static_cast<int64_t>(hist_h[n_pr * kernels::kSelectBins + pr]);
          if (c > 0) { rank[pr] = kernels::margin_rank(params.coverage, c); }
        }
        if (rank[pr] == 0) { continue; }  // no matches
        const unsigned long long* h = hist_h.data() + pr * kernels::kSelectBins;
        int64_t below               = 0;
        int d                       = 0;
        while (d + 1 < kernels::kSelectBins && below + static_cast<int64_t>(h[d]) < rank[pr]) {
          below += static_cast<int64_t>(h[d]);
          d++;
        }
        rank[pr] -= below;
        pass.prefix[pr] |= uint32_t(d) << pass.shift;
        pass.mask[pr] |= uint32_t(kernels::kSelectBins - 1) << pass.shift;
      }
    }
    for (size_t pr = 0; pr < n_pr; pr++) {
      if (rank[pr] == 0) { continue; }
      const uint32_t bits = kernels::key_bits(pass.prefix[pr]);
      float v;
      std::memcpy(&v, &bits, sizeof(v));
      dq[pr].push_back(v);
      if (pr < n_points) { with_matches[pr]++; }
    }
  };

  for (int64_t q0 = 0; q0 < n_queries; q0 += kBatch) {
    const int64_t b = std::min(kBatch, n_queries - q0);
    compute_centroid_scores(
      res,
      raft::make_device_matrix_view<const float, int64_t>(queries.data_handle() + q0 * dim, b, dim),
      centers,
      scores.data());
    if (l2) {
      compute_row_sqnorms(res,
                          raft::make_device_matrix_view<const float, int64_t>(
                            queries.data_handle() + q0 * dim, b, dim),
                          sqnorms.data());
    }
    // chunks of whole queries within the budget; a query beyond it alone
    for (int64_t qa = q0; qa < q0 + b;) {
      if (offsets_h[qa + 1] - offsets_h[qa] > budget) {
        split_query(q0, qa);
        qa++;
        continue;
      }
      int64_t qc = qa + 1;
      while (qc < q0 + b && offsets_h[qc + 1] - offsets_h[qa] <= budget) {
        qc++;
      }
      whole_queries(q0, qa, qc);
      qa = qc;
    }
  }

  // the margin of each rule at each point: the split-conformal order statistic, rounded up
  auto conformal = [&](std::vector<float>& d) {
    const int64_t n = static_cast<int64_t>(d.size());
    const auto k    = static_cast<int64_t>(std::ceil((n + 1) * (1.0 - params.alpha) - 1e-12));
    float margin    = std::numeric_limits<float>::infinity();
    if (k >= 1 && k <= n) {
      std::nth_element(d.begin(), d.begin() + (k - 1), d.end());
      margin = std::nextafter(d[k - 1], std::numeric_limits<float>::infinity());
    }
    return margin;
  };
  std::vector<float> margins(n_points * n_rules);
  for (size_t pr = 0; pr < margins.size(); pr++) {
    margins[pr] = conformal(dq[pr]);
  }

  // with both rules: keep the one whose margins probe fewer rows for the tuning queries
  auto rule = forced.value_or(cuvs::neighbors::range_probe_rule::gap);
  if (both && !forced.has_value() && n_queries > 0) {
    kernels::rule_points pts{};
    pts.n_points = static_cast<int>(n_points);
    for (size_t p = 0; p < n_points; p++) {
      pts.radii[p]       = radii[p];
      pts.gap_margins[p] = margins[p];
      pts.cap_margins[p] = margins[n_points + p];
    }
    rmm::device_uvector<unsigned long long> rows(2 * kMaxCalibrationPoints, stream, mr);
    RAFT_CUDA_TRY(
      cudaMemsetAsync(rows.data(), 0, rows.size() * sizeof(unsigned long long), stream.get()));
    for (int64_t q0 = 0; q0 < n_queries; q0 += kBatch) {
      const int64_t b = std::min(kBatch, n_queries - q0);
      auto qv         = raft::make_device_matrix_view<const float, int64_t>(
        queries.data_handle() + q0 * dim, b, dim);
      compute_centroid_scores(res, qv, centers, scores.data());
      if (l2) { compute_row_sqnorms(res, qv, sqnorms.data()); }
      dim3 grid(raft::div_rounding_up_safe<int64_t>(n_lists, 256), b, n_points);
      kernels::probed_rows<<<grid, 256, 0, stream.get()>>>(scores.data(),
                                                           l2 ? sqnorms.data() : nullptr,
                                                           center_norms.data_handle(),
                                                           list_sizes.data_handle(),
                                                           spreads,
                                                           n_lists,
                                                           metric,
                                                           center_scale,
                                                           pts,
                                                           rows.data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    std::vector<unsigned long long> rows_h(rows.size());
    raft::update_host(rows_h.data(), rows.data(), rows.size(), stream);
    raft::resource::sync_stream(res);
    unsigned long long gap_rows = 0, cap_rows = 0;
    for (size_t p = 0; p < n_points; p++) {
      gap_rows += rows_h[p];
      cap_rows += rows_h[kMaxCalibrationPoints + p];
    }
    if (cap_rows < gap_rows) { rule = cuvs::neighbors::range_probe_rule::cap; }
  }

  cuvs::neighbors::range_calibration cal;
  cal.metric            = metric;
  cal.n_lists           = static_cast<uint32_t>(n_lists);
  cal.dim               = static_cast<uint32_t>(dim);
  cal.centroid_checksum = centers_checksum(res, centers);
  cal.radii             = radii;
  cal.coverage          = params.coverage;
  cal.alpha             = params.alpha;
  cal.rule              = rule;
  const size_t first    = rule == cuvs::neighbors::range_probe_rule::cap ? n_points : 0;
  for (size_t p = 0; p < n_points; p++) {
    cal.margins.push_back(margins[first + p]);
    cal.n_queries.push_back(with_matches[p]);
  }
  if (rule == cuvs::neighbors::range_probe_rule::cap) {
    cal.list_spreads.resize(n_lists);
    raft::update_host(cal.list_spreads.data(), spreads, n_lists, stream);
    raft::resource::sync_stream(res);
  }
  return cal;
}

auto calibrate_margins(raft::resources const& res,
                       const cuvs::neighbors::range_calibration_params& params,
                       cuvs::distance::DistanceType metric,
                       raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                       raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
                       raft::device_vector_view<const float, int64_t> center_norms,
                       raft::device_vector_view<const int64_t, int64_t> gt_offsets,
                       raft::device_vector_view<const int32_t, int64_t> gt_lists,
                       raft::device_vector_view<const float, int64_t> gt_distances,
                       raft::device_vector_view<const uint32_t, int64_t> list_sizes,
                       raft::device_vector_view<const float, int64_t> list_spreads,
                       float center_scale) -> cuvs::neighbors::range_calibration
{
  RAFT_EXPECTS(gt_lists.extent(0) == gt_distances.extent(0),
               "gt_lists and gt_distances must have the same size");
  auto stream = raft::resource::get_cuda_stream(res);
  gt_list_map map;
  map.map = [&](int64_t first, int64_t n, int32_t* lists) {
    raft::copy(lists, gt_lists.data_handle() + first, n, stream);
  };
  return calibrate_margins(res,
                           params,
                           metric,
                           queries,
                           centers,
                           center_norms,
                           gt_offsets,
                           map,
                           gt_distances,
                           list_sizes,
                           list_spreads,
                           center_scale);
}

namespace kernels {

/** Positions 0..n-1. */
RAFT_KERNEL iota(int32_t* __restrict__ out, int64_t n)
{
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { out[i] = static_cast<int32_t>(i); }
}

/**
 * For every row of the index (one block per list), the entries of the sorted `ids` equal to its
 * dataset index get the list. An entry claimed by two different lists sets `conflict[0]` and
 * records the index in `conflict[1]`.
 */
RAFT_KERNEL list_of_ids(const int64_t* const* __restrict__ list_ids,
                        const uint32_t* __restrict__ list_sizes,
                        const int64_t* __restrict__ sorted_ids,
                        const int32_t* __restrict__ positions,
                        int64_t n_ids,
                        int32_t* __restrict__ lists,
                        int64_t* __restrict__ conflict)
{
  const int32_t list = blockIdx.x;
  const uint32_t n   = list_sizes[list];
  for (uint32_t r = threadIdx.x; r < n; r += blockDim.x) {
    const int64_t id = list_ids[list][r];
    int64_t lo = 0, hi = n_ids;
    while (lo < hi) {
      const int64_t mid = (lo + hi) / 2;
      if (sorted_ids[mid] < id) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    for (int64_t k = lo; k < n_ids && sorted_ids[k] == id; k++) {
      const int32_t old = atomicCAS(lists + positions[k], int32_t(-1), list);
      if (old != -1 && old != list) {
        conflict[0] = 1;
        conflict[1] = id;
      }
    }
  }
}

}  // namespace kernels

void map_ids_to_lists(raft::resources const& res,
                      raft::device_vector_view<const uint32_t, int64_t> list_sizes,
                      const int64_t* const* list_ids,
                      raft::device_vector_view<const int64_t, int64_t> ids,
                      raft::device_vector_view<int32_t, int64_t> lists)
{
  auto stream        = raft::resource::get_cuda_stream(res);
  auto mr            = raft::resource::get_workspace_resource_ref(res);
  const int64_t n    = ids.extent(0);
  const auto n_lists = static_cast<uint32_t>(list_sizes.extent(0));
  RAFT_EXPECTS(lists.extent(0) == n, "One list per index");
  RAFT_EXPECTS(n <= std::numeric_limits<int32_t>::max(), "At most 2^31 - 1 indices at a time");
  if (n == 0) { return; }
  RAFT_CUDA_TRY(cudaMemsetAsync(lists.data_handle(), 0xff, n * sizeof(int32_t), stream.get()));
  // sort the ids with their positions
  rmm::device_uvector<int32_t> pos(n, stream, mr), pos_sorted(n, stream, mr);
  rmm::device_uvector<int64_t> ids_sorted(n, stream, mr);
  kernels::iota<<<raft::div_rounding_up_safe<int64_t>(n, 256), 256, 0, stream.get()>>>(pos.data(),
                                                                                       n);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  size_t bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                bytes,
                                                ids.data_handle(),
                                                ids_sorted.data(),
                                                pos.data(),
                                                pos_sorted.data(),
                                                n,
                                                0,
                                                64,
                                                stream.get()));
  rmm::device_uvector<char> tmp(bytes, stream, mr);
  RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(tmp.data(),
                                                bytes,
                                                ids.data_handle(),
                                                ids_sorted.data(),
                                                pos.data(),
                                                pos_sorted.data(),
                                                n,
                                                0,
                                                64,
                                                stream.get()));
  rmm::device_uvector<int64_t> conflict(2, stream, mr);
  RAFT_CUDA_TRY(cudaMemsetAsync(conflict.data(), 0, 2 * sizeof(int64_t), stream.get()));
  if (n_lists > 0) {
    kernels::list_of_ids<<<n_lists, 256, 0, stream.get()>>>(list_ids,
                                                            list_sizes.data_handle(),
                                                            ids_sorted.data(),
                                                            pos_sorted.data(),
                                                            n,
                                                            lists.data_handle(),
                                                            conflict.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  int64_t conflict_h[2] = {0, 0};
  raft::update_host(conflict_h, conflict.data(), 2, stream);
  raft::resource::sync_stream(res);
  RAFT_EXPECTS(conflict_h[0] == 0,
               "Range calibration: dataset index %ld is held by several lists (an index "
               "extended with duplicate indices); its list, and so its gap, is ambiguous",
               static_cast<long>(conflict_h[1]));
}

}  // namespace cuvs::neighbors::detail::range
