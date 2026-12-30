/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/device_mdspan.hpp>
#include <variant>

namespace cuvs::neighbors::ivf_pq::detail {

template <typename IdxT>
void launch_process_and_fill_codes_kernel(
  raft::resources const& handle,
  index<IdxT>& index,
  raft::device_matrix_view<float, IdxT> new_vectors_residual,
  std::variant<IdxT, const IdxT*> src_offset_or_indices,
  const uint32_t* new_labels,
  IdxT n_rows);

}  // namespace cuvs::neighbors::ivf_pq::detail
