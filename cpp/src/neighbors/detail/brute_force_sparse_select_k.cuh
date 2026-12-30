/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuvs/core/export.hpp>

#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>

namespace cuvs::neighbors::detail {

CUVS_EXPORT void brute_force_sparse_select_k(
  raft::resources const& handle,
  raft::device_csr_matrix_view<const float, int64_t, int64_t, int64_t> in_val,
  raft::device_matrix_view<float, int64_t, raft::row_major> out_val,
  raft::device_matrix_view<int64_t, int64_t, raft::row_major> out_idx,
  bool select_min,
  bool sorted);

}  // namespace cuvs::neighbors::detail
