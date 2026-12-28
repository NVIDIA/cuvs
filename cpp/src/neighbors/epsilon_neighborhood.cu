/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/epsilon_neighborhood.cuh"

#include <cuvs/neighbors/epsilon_neighborhood.hpp>

namespace cuvs::neighbors::epsilon_neighborhood {

#define CUVS_INST_EPSILON_NEIGHBORHOOD(ValueT, IdxT)                               \
  void compute(raft::resources const& handle,                                      \
               raft::device_matrix_view<const ValueT, int64_t, raft::row_major> x, \
               raft::device_matrix_view<const ValueT, int64_t, raft::row_major> y, \
               raft::device_matrix_view<bool, int64_t, raft::row_major> adj,       \
               raft::device_vector_view<IdxT, int64_t> vd,                         \
               ValueT eps,                                                         \
               cuvs::distance::DistanceType metric)                                \
  {                                                                                \
    detail::compute<ValueT, IdxT, int64_t>(handle, x, y, adj, vd, eps, metric);    \
  }

CUVS_INST_EPSILON_NEIGHBORHOOD(float, int)
CUVS_INST_EPSILON_NEIGHBORHOOD(float, int64_t)
CUVS_INST_EPSILON_NEIGHBORHOOD(double, int)
CUVS_INST_EPSILON_NEIGHBORHOOD(double, int64_t)

#undef CUVS_INST_EPSILON_NEIGHBORHOOD

}  // namespace cuvs::neighbors::epsilon_neighborhood
