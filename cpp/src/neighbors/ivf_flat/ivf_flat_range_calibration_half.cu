/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ivf_flat_range_calibration.cuh"

namespace cuvs::neighbors::ivf_flat {

auto calibrate_range(raft::resources const& handle,
                     const cuvs::neighbors::range_calibration_params& params,
                     const index<half, int64_t>& index,
                     raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
                     raft::device_vector_view<const int64_t, int64_t> gt_offsets,
                     raft::device_vector_view<const int64_t, int64_t> gt_indices,
                     raft::device_vector_view<const float, int64_t> gt_distances)
  -> cuvs::neighbors::range_calibration
{
  return detail::range::calibrate_range(
    handle, params, index, queries, gt_offsets, gt_indices, gt_distances);
}

auto calibrate_range(raft::resources const& handle,
                     const cuvs::neighbors::range_calibration_params& params,
                     const index<half, int64_t>& index,
                     raft::device_matrix_view<const half, int64_t, raft::row_major> queries)
  -> cuvs::neighbors::range_calibration
{
  return detail::range::calibrate_range(handle, params, index, queries);
}

auto calibrate_range(raft::resources const& handle,
                     const cuvs::neighbors::range_calibration_params& params,
                     const index<half, int64_t>& index,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                     raft::device_vector_view<const int64_t, int64_t> gt_offsets,
                     raft::device_vector_view<const int64_t, int64_t> gt_indices,
                     raft::device_vector_view<const float, int64_t> gt_distances)
  -> cuvs::neighbors::range_calibration
{
  return detail::range::calibrate_range(
    handle, params, index, queries, gt_offsets, gt_indices, gt_distances);
}

auto calibrate_range(raft::resources const& handle,
                     const cuvs::neighbors::range_calibration_params& params,
                     const index<half, int64_t>& index,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> queries)
  -> cuvs::neighbors::range_calibration
{
  return detail::range::calibrate_range(handle, params, index, queries);
}

bool is_calibration_of(raft::resources const& handle,
                       const cuvs::neighbors::range_calibration& calibration,
                       const index<half, int64_t>& index)
{
  return detail::range::is_calibration_of(handle, calibration, index);
}

}  // namespace cuvs::neighbors::ivf_flat
