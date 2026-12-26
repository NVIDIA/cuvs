/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/kde.cuh"

#include <cuvs/distance/kde.hpp>

namespace cuvs::distance {

void kde(raft::resources const& handle,
         raft::device_matrix_view<const double, std::int64_t, raft::layout_c_contiguous> query,
         raft::device_matrix_view<const double, std::int64_t, raft::layout_c_contiguous> train,
         std::optional<raft::device_vector_view<const double, std::int64_t>> weights,
         raft::device_vector_view<double, std::int64_t> output,
         double bandwidth,
         double sum_weights,
         DensityKernelType kernel,
         cuvs::distance::DistanceType metric,
         double metric_arg)
{
  detail::kde<double>(
    handle, query, train, weights, output, bandwidth, sum_weights, kernel, metric, metric_arg);
}

}  // namespace cuvs::distance
