/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "ivf_flat_assign.hpp"

#include <cuvs/neighbors/ivf_flat.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>

#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <type_traits>

namespace cuvs::neighbors::ivf_flat::detail {

/**
 * @brief Assign each row of a dataset of any element type to its (approximately) nearest centroid.
 *
 * The centroids are the rows `idx` indexes and the search is `assign`. The assigner scores in
 * float, so float data is assigned in place and other types are first mapped to float, in chunks
 * bounded by the free workspace.
 *
 * @param[in] idx ivf_flat index over the centroids
 * @param[in] params assignment parameters (n_probes, ...)
 * @param[in] dataset Pointer to the data [n_rows, dim]; dim must equal idx.dim
 * @param[out] labels Output predictions [n_rows]
 * @param[in] mapping_op Mapping operation from T to float (not used when T is float)
 * @param[in] mr Resource for the staging chunk; the workspace resource if not given
 */
template <typename T, typename IdxT, typename MappingOpT>
void assign_dataset(const raft::resources& handle,
                    const cuvs::neighbors::ivf_flat::index<float, int64_t>& idx,
                    const assign_params& params,
                    const T* dataset,
                    IdxT n_rows,
                    IdxT dim,
                    uint32_t* labels,
                    MappingOpT mapping_op,
                    std::optional<rmm::device_async_resource_ref> mr = std::nullopt)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "assign_dataset(%zu, %zu)", static_cast<size_t>(n_rows), static_cast<size_t>(idx.size()));
  RAFT_EXPECTS(static_cast<int64_t>(dim) == static_cast<int64_t>(idx.dim()),
               "Number of features in dataset and IVF index are different");
  if (n_rows == 0) { return; }

  // The assigner loads rows 16 bytes at a time. Float data that is 16-byte aligned is used in
  // place; anything else (another type, or a float view that starts mid-allocation) goes through
  // aligned staging chunks.
  if constexpr (std::is_same_v<T, float>) {
    if (reinterpret_cast<uintptr_t>(dataset) % 16 == 0) {
      assign(
        handle,
        params,
        idx,
        raft::make_device_matrix_view<const float, int64_t, raft::row_major>(dataset, n_rows, dim),
        raft::make_device_vector_view<uint32_t, int64_t>(labels, n_rows));
      return;
    }
  }
  {
    auto mem_res = mr.value_or(raft::resource::get_workspace_resource_ref(handle));
    // The mapped chunk takes at most a quarter of the free workspace (but at least one row, so the
    // loop always progresses) and at most 1M rows.
    const int64_t row_bytes = static_cast<int64_t>(dim) * sizeof(float);
    const int64_t by_mem =
      static_cast<int64_t>(raft::resource::get_workspace_free_bytes(handle) / 4) / row_bytes;
    const int64_t chunk = std::min<int64_t>(
      static_cast<int64_t>(n_rows), std::max<int64_t>(1, std::min<int64_t>(by_mem, 1 << 20)));
    rmm::device_uvector<float> mapped(static_cast<size_t>(chunk) * dim, stream, mem_res);
    for (int64_t offset = 0; offset < static_cast<int64_t>(n_rows); offset += chunk) {
      const int64_t rows = std::min<int64_t>(chunk, static_cast<int64_t>(n_rows) - offset);
      if constexpr (std::is_same_v<T, float>) {
        raft::copy(mapped.data(), dataset + offset * dim, rows * dim, stream);
      } else {
        raft::linalg::map(
          handle,
          raft::make_device_vector_view<const T, int64_t>(dataset + offset * dim, rows * dim),
          raft::make_device_vector_view<float, int64_t>(mapped.data(), rows * dim),
          mapping_op);
      }
      assign(handle,
             params,
             idx,
             raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
               mapped.data(), rows, dim),
             raft::make_device_vector_view<uint32_t, int64_t>(labels + offset, rows));
    }
  }
}

}  // namespace cuvs::neighbors::ivf_flat::detail
