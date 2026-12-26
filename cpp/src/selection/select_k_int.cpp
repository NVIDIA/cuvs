/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "select_k_detail.hpp"

#include <cuvs/selection/select_k.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>

#include <rmm/device_uvector.hpp>

#include <cstdint>
#include <limits>
#include <optional>

namespace cuvs::selection {

void select_k(raft::resources const& handle,
              raft::device_matrix_view<const float, int64_t, raft::row_major> in_val,
              std::optional<raft::device_matrix_view<const int, int64_t, raft::row_major>> in_idx,
              raft::device_matrix_view<float, int64_t, raft::row_major> out_val,
              raft::device_matrix_view<int, int64_t, raft::row_major> out_idx,
              bool select_min,
              bool sorted,
              SelectAlgo algo,
              std::optional<raft::device_vector_view<const int, int64_t>> len_i)
{
  RAFT_EXPECTS(in_val.extent(1) <= static_cast<int64_t>(std::numeric_limits<int>::max()),
               "The `len` (%zd) does not fit the indexing type",
               in_val.extent(1));

  auto u32_out_idx = raft::make_device_matrix_view<uint32_t, int64_t, raft::row_major>(
    reinterpret_cast<uint32_t*>(out_idx.data_handle()), out_idx.extent(0), out_idx.extent(1));

  std::optional<raft::device_vector_view<const uint32_t, int64_t>> u32_len_i;
  if (len_i.has_value()) {
    u32_len_i = raft::make_device_vector_view<const uint32_t, int64_t>(
      reinterpret_cast<const uint32_t*>(len_i->data_handle()), len_i->extent(0));
  }

  // Non-stable algos treat payloads as opaque 32-bit values; stable tie-breaking compares
  // payloads, so XOR bit 31 to preserve signed int ordering in uint32_t.
  if (algo == SelectAlgo::kWarpDistributedShmStable && in_idx.has_value()) {
    RAFT_EXPECTS(in_val.extent(0) == in_idx->extent(0), "batch sizes must be equal");
    RAFT_EXPECTS(in_val.extent(1) == in_idx->extent(1),
                 "value and index input lengths must be equal");
    RAFT_EXPECTS(in_val.extent(0) == out_idx.extent(0), "batch sizes must be equal");
    RAFT_EXPECTS(out_val.extent(1) == out_idx.extent(1),
                 "value and index output lengths must be equal");

    auto stream = raft::resource::get_cuda_stream(handle);
    auto mr     = raft::resource::get_workspace_resource_ref(handle);
    rmm::device_uvector<uint32_t> tmp_in_idx(in_idx->size(), stream, mr);
    if (!raft::resource::get_dry_run_flag(handle)) {
      detail::xor_sign_bit_u32<float, uint32_t>(
        handle,
        reinterpret_cast<const uint32_t*>(in_idx->data_handle()),
        tmp_in_idx.data(),
        in_idx->size());
    }
    auto u32_in_idx = raft::make_device_matrix_view<const uint32_t, int64_t, raft::row_major>(
      tmp_in_idx.data(), in_idx->extent(0), in_idx->extent(1));
    select_k(handle, in_val, u32_in_idx, out_val, u32_out_idx, select_min, sorted, algo, u32_len_i);
    if (!raft::resource::get_dry_run_flag(handle)) {
      detail::xor_sign_bit_u32<float, uint32_t>(
        handle, u32_out_idx.data_handle(), u32_out_idx.data_handle(), u32_out_idx.size());
    }
    return;
  }

  std::optional<raft::device_matrix_view<const uint32_t, int64_t, raft::row_major>> u32_in_idx;
  if (in_idx.has_value()) {
    u32_in_idx = raft::make_device_matrix_view<const uint32_t, int64_t, raft::row_major>(
      reinterpret_cast<const uint32_t*>(in_idx->data_handle()),
      in_idx->extent(0),
      in_idx->extent(1));
  }
  select_k(handle, in_val, u32_in_idx, out_val, u32_out_idx, select_min, sorted, algo, u32_len_i);
}

}  // namespace cuvs::selection
