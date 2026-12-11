/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../detail/jasper/jasper_search.cuh"

#include <cuvs/neighbors/jasper.hpp>

namespace cuvs::neighbors::jasper {

void search(raft::resources const& res,
            const search_params& params,
            const index<half, uint32_t>& idx,
            raft::device_matrix_view<const half, int64_t, raft::row_major> queries,
            raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  detail::search(res, params, idx, queries, neighbors, distances, sample_filter);
}

}  // namespace cuvs::neighbors::jasper
