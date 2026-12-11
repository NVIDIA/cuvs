/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../detail/directional/directional_search.cuh"

#include <cuvs/neighbors/directional.hpp>

namespace cuvs::neighbors::experimental::directional {

void search(raft::resources const& res,
            const search_params& params,
            const index<float, uint32_t>& idx,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  detail::search<float>(res, params, idx, queries, neighbors, distances);
}

}  // namespace cuvs::neighbors::experimental::directional
