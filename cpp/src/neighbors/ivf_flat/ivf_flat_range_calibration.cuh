/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../detail/range/calibration.cuh"
#include "ivf_flat_range.cuh"

#include <cuvs/neighbors/ivf_flat.hpp>
#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cub/block/block_merge_sort.cuh>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

/** Probe-margin calibration of an IVF-Flat index for range search. */
namespace cuvs::neighbors::ivf_flat::detail::range {

constexpr int kSpreadThreads = 256;
constexpr int kSpreadItems   = 4;  // up to kSpreadThreads * kSpreadItems rows sampled per list

/**
 * The spreads of the cap rule (see "Probe margins" in range_search.hpp), one CTA per list: the
 * `quantile` of the spreads of up to 1024 of the list's rows (evenly spaced) about its centroid,
 * the angle between row and centroid (`angular`: InnerProduct, CosineExpanded) or their distance
 * (L2 metrics), in fp32, with the centroid and its norm scaled by `center_scale` into the units of
 * the rows (see center_scale).
 */
template <typename T>
RAFT_KERNEL __launch_bounds__(kSpreadThreads) list_spreads_kernel(const T* const* data_ptrs,
                                                                  const uint32_t* list_sizes,
                                                                  const float* centers,
                                                                  const float* center_norms,
                                                                  float center_scale,
                                                                  uint32_t dim,
                                                                  uint32_t veclen,
                                                                  bool angular,
                                                                  double quantile,
                                                                  float* out)
{
  using sort_t = cub::BlockMergeSort<float, kSpreadThreads, kSpreadItems>;
  __shared__ typename sort_t::TempStorage tmp;
  const int64_t list = blockIdx.x;
  const uint32_t n   = list_sizes[list];
  const uint32_t m   = min(n, uint32_t(kSpreadThreads * kSpreadItems));
  const T* data      = data_ptrs[list];
  const float* c     = centers + list * int64_t(dim);
  const float cn     = center_scale * center_norms[list];
  const float inf    = std::numeric_limits<float>::infinity();
  float v[kSpreadItems];
#pragma unroll
  for (int j = 0; j < kSpreadItems; j++) {
    const uint32_t i = threadIdx.x * kSpreadItems + j;
    v[j]             = inf;
    if (i < m) {
      const auto r     = static_cast<uint32_t>((uint64_t(i) * n) / m);  // evenly spaced rows
      const T* group   = data + size_t(r / 32) * 32 * dim;              // interleaved layout
      const uint32_t l = r % 32;
      float dot = 0.f, xx = 0.f, d2 = 0.f;
      for (uint32_t d = 0; d < dim; d++) {
        const float x  = to_float(group[(d / veclen) * 32 * veclen + l * veclen + d % veclen]);
        const float cd = center_scale * c[d];
        dot            = fmaf(x, cd, dot);
        xx             = fmaf(x, x, xx);
        const float e  = x - cd;
        d2             = fmaf(e, e, d2);
      }
      if (angular) {
        const float den = sqrtf(xx) * cn;
        v[j]            = den > 0.f ? acosf(rd::clamp_unit(dot / den)) : 0.f;
      } else {
        v[j] = sqrtf(d2);
      }
    }
  }
  sort_t(tmp).Sort(v, [](float a, float b) { return a < b; }, static_cast<int>(m), inf);
  // nearest rank: the ceil(quantile m)-th smallest
  const double rk = ceil(quantile * m - 1e-9) - 1;
  const auto rank = m == 0 ? 0u : static_cast<uint32_t>(rk < 0 ? 0 : (rk > m - 1 ? m - 1 : rk));
#pragma unroll
  for (int j = 0; j < kSpreadItems; j++) {
    if (threadIdx.x * kSpreadItems + j == rank) { out[list] = m == 0 ? 0.f : v[j]; }
  }
}

/**
 * The spreads of the lists of `idx` for the cap rule (see list_spreads_kernel), about its centers
 * in the units of its rows (center_scale), from the norms `center_norms` of its stored centers.
 */
template <typename T>
void compute_list_spreads(raft::resources const& res,
                          const index<T, int64_t>& idx,
                          const float* center_norms,
                          double quantile,
                          float* out)
{
  if (idx.n_lists() == 0) { return; }
  const bool angular = idx.metric() == cuvs::distance::DistanceType::InnerProduct ||
                       idx.metric() == cuvs::distance::DistanceType::CosineExpanded;
  list_spreads_kernel<T>
    <<<idx.n_lists(), kSpreadThreads, 0, raft::resource::get_cuda_stream(res).get()>>>(
      idx.data_ptrs().data_handle(),
      idx.list_sizes().data_handle(),
      idx.centers().data_handle(),
      center_norms,
      center_scale<T>(),
      idx.dim(),
      idx.veclen(),
      angular,
      quantile,
      out);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** Calibration from caller ground truth (see ivf_flat.hpp). */
template <typename T, typename Q>
auto calibrate_range(raft::resources const& res,
                     const cuvs::neighbors::range_calibration_params& params,
                     const index<T, int64_t>& idx,
                     raft::device_matrix_view<const Q, int64_t, raft::row_major> queries,
                     raft::device_vector_view<const int64_t, int64_t> gt_offsets,
                     raft::device_vector_view<const int64_t, int64_t> gt_indices,
                     raft::device_vector_view<const float, int64_t> gt_distances)
  -> cuvs::neighbors::range_calibration
{
  rd::check_range_metric(idx.metric());
  rd::check_calibration_params(params);
  RAFT_EXPECTS(!idx.adaptive_centers(),
               "Range calibration rejects indexes with adaptive centers: their centroids move on "
               "extend, which would invalidate the margins");
  RAFT_EXPECTS(queries.extent(1) == idx.dim(), "Query and index dimensions differ");
  auto stream             = raft::resource::get_cuda_stream(res);
  auto mr                 = raft::resource::get_workspace_resource_ref(res);
  const int64_t n_queries = queries.extent(0);
  const int64_t n_lists   = idx.n_lists();
  const int64_t dim       = idx.dim();
  const bool cosine       = idx.metric() == cuvs::distance::DistanceType::CosineExpanded;
  RAFT_EXPECTS(gt_indices.extent(0) == gt_distances.extent(0),
               "gt_indices and gt_distances must have the same size");
  // the lists of the ground-truth entries, chunk by chunk (the ground truth may be in host memory)
  rd::gt_list_map map_lists;
  map_lists.bytes_per_entry = rd::kMapIdsBytesPerEntry;
  map_lists.map             = [&](int64_t first, int64_t n, int32_t* lists) {
    rd::map_ids_to_lists(
      res,
      raft::make_device_vector_view<const uint32_t, int64_t>(idx.list_sizes().data_handle(),
                                                             n_lists),
      idx.inds_ptrs().data_handle(),
      raft::make_device_vector_view<const int64_t, int64_t>(gt_indices.data_handle() + first, n),
      raft::make_device_vector_view<int32_t, int64_t>(lists, n));
  };
  rmm::device_uvector<float> fq(n_queries * dim, stream, mr);
  if (n_queries > 0) {
    constexpr int kT = 256;
    queries_to_float<Q>
      <<<raft::div_rounding_up_safe<int64_t>(n_queries, kT / 32), kT, 0, stream.get()>>>(
        queries.data_handle(), n_queries, dim, cosine, fq.data(), nullptr);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  rmm::device_uvector<float> center_norms(n_lists, stream, mr);
  rd::compute_row_norms(
    res,
    raft::make_device_matrix_view<const float, int64_t>(idx.centers().data_handle(), n_lists, dim),
    raft::make_device_vector_view<float, int64_t>(center_norms.data(), n_lists));
  // the cap rule's spreads (unless the gap rule is forced): the calibration keeps the rule that
  // probes fewer rows
  const bool cap = params.rule != cuvs::neighbors::range_probe_rule::gap;
  rmm::device_uvector<float> spreads(cap ? n_lists : 0, stream, mr);
  if (cap) {
    compute_list_spreads(
      res, idx, center_norms.data(), params.list_spread_quantile, spreads.data());
  }
  return rd::calibrate_margins(
    res,
    params,
    idx.metric(),
    raft::make_device_matrix_view<const float, int64_t>(fq.data(), n_queries, dim),
    raft::make_device_matrix_view<const float, int64_t>(idx.centers().data_handle(), n_lists, dim),
    raft::make_device_vector_view<const float, int64_t>(center_norms.data(), n_lists),
    gt_offsets,
    map_lists,
    gt_distances,
    raft::make_device_vector_view<const uint32_t, int64_t>(idx.list_sizes().data_handle(), n_lists),
    raft::make_device_vector_view<const float, int64_t>(spreads.data(), cap ? n_lists : 0),
    center_scale<T>());
}

/** Calibration with the ground truth of an exact all-lists range search (see ivf_flat.hpp). */
template <typename T, typename Q>
auto calibrate_range(raft::resources const& res,
                     const cuvs::neighbors::range_calibration_params& params,
                     const index<T, int64_t>& idx,
                     raft::device_matrix_view<const Q, int64_t, raft::row_major> queries)
  -> cuvs::neighbors::range_calibration
{
  // reject before the exhaustive search below
  rd::check_range_metric(idx.metric());
  rd::check_calibration_params(params);
  RAFT_EXPECTS(!idx.adaptive_centers(),
               "Range calibration rejects indexes with adaptive centers: their centroids move on "
               "extend, which would invalidate the margins");
  const bool sim      = rd::is_similarity(idx.metric());
  const float loosest = sim ? *std::min_element(params.radii.begin(), params.radii.end())
                            : *std::max_element(params.radii.begin(), params.radii.end());
  auto gt             = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(
    res, queries.extent(0), idx.size());
  // the public overload: its kernels are instantiated in the range-search translation units
  cuvs::neighbors::ivf_flat::range_search(res,
                                          range_search_params{},
                                          idx,
                                          queries,
                                          loosest,
                                          std::nullopt,
                                          gt,
                                          cuvs::neighbors::filtering::none_sample_filter{});
  auto st           = gt.structure_view();
  const int64_t nnz = st.get_nnz();
  return calibrate_range(res,
                         params,
                         idx,
                         queries,
                         raft::make_device_vector_view<const int64_t, int64_t>(
                           st.get_indptr().data(), queries.extent(0) + 1),
                         raft::make_device_vector_view<const int64_t, int64_t>(
                           nnz > 0 ? st.get_indices().data() : nullptr, nnz),
                         raft::make_device_vector_view<const float, int64_t>(
                           nnz > 0 ? gt.get_elements().data() : nullptr, nnz));
}

/** Whether `cal` was computed for `idx`, or applies to any index (see ivf_flat.hpp). */
template <typename T>
auto is_calibration_of(raft::resources const& res,
                       const cuvs::neighbors::range_calibration& cal,
                       const index<T, int64_t>& idx) -> bool
{
  if (cal.metric != idx.metric()) { return false; }
  if (cal.n_lists == 0 && cal.dim == 0 && cal.centroid_checksum == 0) { return true; }
  if (cal.n_lists != idx.n_lists() || cal.dim != idx.dim()) { return false; }
  return cal.centroid_checksum ==
         rd::centers_checksum(res,
                              raft::make_device_matrix_view<const float, int64_t>(
                                idx.centers().data_handle(), idx.n_lists(), idx.dim()));
}

}  // namespace cuvs::neighbors::ivf_flat::detail::range
