/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../detail/jasper/jasper_delete.cuh"

#include <cuvs/neighbors/jasper.hpp>

namespace cuvs::neighbors::jasper {

void remove(raft::resources const& res,
            raft::device_vector_view<const uint32_t, int64_t> ids,
            index<half, uint32_t>* idx)
{
  RAFT_EXPECTS(idx != nullptr, "Jasper remove: idx must not be null");
  detail::remove(res, ids, *idx);
}

void consolidate(raft::resources const& res,
                 const consolidate_params& params,
                 index<half, uint32_t>* idx)
{
  RAFT_EXPECTS(idx != nullptr, "Jasper consolidate: idx must not be null");
  detail::consolidate(res, params, *idx);
}

void compact(raft::resources const& res, index<half, uint32_t>* idx)
{
  RAFT_EXPECTS(idx != nullptr, "Jasper compact: idx must not be null");
  detail::compact(res, *idx);
}

}  // namespace cuvs::neighbors::jasper
