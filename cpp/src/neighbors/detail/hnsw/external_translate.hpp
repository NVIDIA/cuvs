/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuvs/core/export.hpp>

#include <raft/core/error.hpp>
#include <raft/core/resources.hpp>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::hnsw::detail::external {

CUVS_EXPORT void translate_graph_ids(raft::resources const& res,
                                     uint32_t* graph,
                                     size_t graph_size,
                                     const uint32_t* local_to_global,
                                     size_t mapping_size,
                                     uint32_t* error);

inline void check_translation(uint32_t error, uint32_t partition, uint64_t base)
{
  RAFT_EXPECTS(error == 0,
               "Invalid HNSW graph ID in partition %u at chunk offset %llu",
               partition,
               static_cast<unsigned long long>(base));
}

inline void validate_graph_row(const uint32_t* neighbors, size_t degree, uint64_t rows)
{
  bool padding = false;
  for (size_t edge = 0; edge < degree; ++edge) {
    if (neighbors[edge] == UINT32_MAX) {
      padding = true;
    } else {
      RAFT_EXPECTS(!padding, "External HNSW partition neighbor after padding");
      RAFT_EXPECTS(neighbors[edge] < rows, "External HNSW partition neighbor is out of range");
    }
  }
}

}  // namespace cuvs::neighbors::hnsw::detail::external
