/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../detail/jasper/jasper_build.cuh"

#include <cuvs/neighbors/jasper.hpp>

namespace cuvs::neighbors::jasper {

auto build(raft::resources const& res,
           const index_params& params,
           raft::device_matrix_view<const half, int64_t, raft::row_major> dataset)
  -> index<half, uint32_t>
{
  return detail::build<index<half, uint32_t>>(res, params, dataset);
}

void extend(raft::resources const& res,
            const extend_params& params,
            raft::device_matrix_view<const half, int64_t, raft::row_major> new_vectors,
            raft::device_vector_view<uint32_t, int64_t> new_ids,
            index<half, uint32_t>* idx)
{
  RAFT_EXPECTS(idx != nullptr, "Jasper extend: idx must not be null");
  detail::extend(res, params, new_vectors, new_ids, *idx);
}

}  // namespace cuvs::neighbors::jasper
