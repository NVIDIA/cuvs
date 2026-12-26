/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/kde.cuh"

#include <cuvs/distance/kde.hpp>

namespace cuvs::distance {

void kde(raft::resources const& handle,
         raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> query,
         raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> train,
         std::optional<raft::device_vector_view<const float, std::int64_t>> weights,
         raft::device_vector_view<float, std::int64_t> output,
         float bandwidth,
         float sum_weights,
         DensityKernelType kernel,
         cuvs::distance::DistanceType metric,
         float metric_arg)
{
  detail::kde<float>(
    handle, query, train, weights, output, bandwidth, sum_weights, kernel, metric, metric_arg);
}

}  // namespace cuvs::distance
