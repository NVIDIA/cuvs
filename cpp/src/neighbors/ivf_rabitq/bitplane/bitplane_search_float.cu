/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "search.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

namespace cuvs::neighbors::ivf_rabitq {

// the test hooks and the traced search declared in search.cuh, defined once (in this unit)
namespace detail::bitplane {
auto last_deferred_stats() -> deferred_stats&
{
  thread_local deferred_stats stats;
  return stats;
}

auto exact_regroup_control() -> regroup_control&
{
  thread_local regroup_control control;
  return control;
}

auto regroup_exact_pairs(raft::resources const& res,
                         const key_source& in,
                         int64_t n_buckets,
                         unsigned long long* counts,
                         unsigned long long* starts,
                         uint64_t* pairs) -> bool
{
  exact_args<float> a{};
  a.in                = in;
  a.flat_pairs        = pairs;
  a.regroup_min_bytes = 0;
  return launch_exact_regroup(
    res, a, regroup_args{n_buckets, counts, starts, pairs, regroup_grid(in)}, false);
}

auto trace_range_search(raft::resources const& res,
                        const range_search_params& params,
                        const bitplane_index<float, int64_t>& index,
                        raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                        raft::device_vector_view<const float, int64_t> radii) -> range_trace
{
  return trace_range_search_impl<float>(res, params, index, queries, radii);
}

auto best_staging_test_control() -> best_staging_control&
{
  thread_local best_staging_control control;
  return control;
}
}  // namespace detail::bitplane

void range_search(
  raft::resources const& res,
  const range_search_params& params,
  const bitplane_index<float, int64_t>& index,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  raft::device_vector_view<const float, int64_t> radii,
  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
  raft::device_vector_view<int64_t, int64_t> row_offsets,
  raft::device_vector_view<int64_t, int64_t> indices,
  std::optional<raft::device_vector_view<float, int64_t>> distances,
  raft::device_scalar_view<int64_t> n_neighbors,
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> status,
  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  detail::bitplane::range_search<float>(res,
                                        params,
                                        index,
                                        queries,
                                        radii,
                                        probe_margins,
                                        row_offsets,
                                        indices,
                                        distances,
                                        n_neighbors,
                                        status,
                                        sample_filter);
}

void range_search(
  raft::resources const& res,
  const range_search_params& params,
  const bitplane_index<float, int64_t>& index,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  float radius,
  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
  raft::device_vector_view<int64_t, int64_t> row_offsets,
  raft::device_vector_view<int64_t, int64_t> indices,
  std::optional<raft::device_vector_view<float, int64_t>> distances,
  raft::device_scalar_view<int64_t> n_neighbors,
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> status,
  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  auto r = detail::bitplane::device_radius(res, radius);
  detail::bitplane::range_search<float>(
    res,
    params,
    index,
    queries,
    raft::make_device_vector_view<const float, int64_t>(r.data(), 1),
    probe_margins,
    row_offsets,
    indices,
    distances,
    n_neighbors,
    status,
    sample_filter);
}

void range_search(raft::resources const& res,
                  const range_search_params& params,
                  const bitplane_index<float, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  raft::device_vector_view<const float, int64_t> radii,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  detail::bitplane::range_search<float>(
    res, params, index, queries, radii, probe_margins, result, sample_filter);
}

void range_search(raft::resources const& res,
                  const range_search_params& params,
                  const bitplane_index<float, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  float radius,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  auto r = detail::bitplane::device_radius(res, radius);
  detail::bitplane::range_search<float>(
    res,
    params,
    index,
    queries,
    raft::make_device_vector_view<const float, int64_t>(r.data(), 1),
    probe_margins,
    result,
    sample_filter);
}

auto calibrate_range(raft::resources const& res,
                     const cuvs::neighbors::range_calibration_params& params,
                     const bitplane_index<float, int64_t>& index,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                     raft::device_vector_view<const int64_t, int64_t> gt_offsets,
                     raft::device_vector_view<const int64_t, int64_t> gt_indices,
                     raft::device_vector_view<const float, int64_t> gt_distances)
  -> cuvs::neighbors::range_calibration
{
  return detail::bitplane::calibrate_range<float>(
    res, params, index, queries, gt_offsets, gt_indices, gt_distances);
}

bool is_calibration_of(raft::resources const& res,
                       const cuvs::neighbors::range_calibration& calibration,
                       const bitplane_index<float, int64_t>& index)
{
  return detail::bitplane::is_calibration_of<float>(res, calibration, index);
}

}  // namespace cuvs::neighbors::ivf_rabitq
