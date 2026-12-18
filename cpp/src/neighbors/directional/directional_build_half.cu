/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../detail/directional/directional_build.cuh"

#include <cuvs/neighbors/directional.hpp>

namespace cuvs::neighbors::experimental::directional {

auto build(raft::resources const& res,
           const index_params& params,
           const cuvs::neighbors::cagra::index<half, uint32_t>& cagra_index)
  -> index<half, uint32_t>
{
  return detail::build<half>(res, params, cagra_index);
}

auto build(raft::resources const& res,
           const index_params& params,
           raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
           raft::device_matrix_view<const half, int64_t, raft::row_major> dataset)
  -> index<half, uint32_t>
{
  return detail::build<half>(res, params, graph, dataset);
}

}  // namespace cuvs::neighbors::experimental::directional
