/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuvs/neighbors/cagra.hpp>

namespace cuvs::neighbors::cagra::detail {

/**
 * @brief Unfiltered CAGRA search that starts each query from caller-provided graph nodes.
 *
 * Row `i` of @p seeds holds node ids of the index that query `i` uses as its first initial
 * candidates; the remaining initial candidates are sampled at random as in a regular search.
 * Instantiated for every data type in cagra_search_inst.cu.in.
 *
 * @param[in] res raft resources
 * @param[in] params search parameters
 * @param[in] index index over a padded device dataset
 * @param[in] queries [n_queries, dim]
 * @param[out] neighbors [n_queries, k]
 * @param[out] distances [n_queries, k]
 * @param[in] seeds [n_queries, num_seeds] node ids
 */
template <typename T>
void search_with_seeds(raft::resources const& res,
                       search_params const& params,
                       const device_padded_index<T, uint32_t>& index,
                       raft::device_matrix_view<const T, int64_t, raft::row_major> queries,
                       raft::device_matrix_view<uint32_t, int64_t, raft::row_major> neighbors,
                       raft::device_matrix_view<float, int64_t, raft::row_major> distances,
                       raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> seeds);

}  // namespace cuvs::neighbors::cagra::detail
