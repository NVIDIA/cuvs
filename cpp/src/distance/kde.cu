/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/kde.cuh"

#include <cuvs/distance/kde.hpp>

namespace cuvs::distance {

#define CUVS_INSTANTIATE_KDE(T)                                                                   \
  void kde(raft::resources const& handle,                                                         \
           raft::device_matrix_view<const T, std::int64_t, raft::layout_c_contiguous> query,      \
           raft::device_matrix_view<const T, std::int64_t, raft::layout_c_contiguous> train,      \
           std::optional<raft::device_vector_view<const T, std::int64_t>> weights,                \
           raft::device_vector_view<T, std::int64_t> output,                                      \
           T bandwidth,                                                                           \
           T sum_weights,                                                                         \
           DensityKernelType kernel,                                                              \
           cuvs::distance::DistanceType metric,                                                   \
           T metric_arg)                                                                          \
  {                                                                                               \
    detail::kde<T>(                                                                               \
      handle, query, train, weights, output, bandwidth, sum_weights, kernel, metric, metric_arg); \
  }

CUVS_INSTANTIATE_KDE(float)
CUVS_INSTANTIATE_KDE(double)

#undef CUVS_INSTANTIATE_KDE

}  // namespace cuvs::distance
