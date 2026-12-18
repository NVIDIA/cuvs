/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cstdint>
#include <raft/core/detail/macros.hpp>
namespace cuvs::neighbors::cagra::detail {
struct seed_block_context {
  uint32_t block_id;
  uint32_t num_blocks;
};
/** Explicit seed rows are query-local; unseeded RNG identifiers are global. */
_RAFT_HOST_DEVICE constexpr seed_block_context initialization_block_context(uint32_t cta_id,
                                                                            uint32_t ctas_per_query,
                                                                            uint32_t global_row,
                                                                            uint32_t num_queries,
                                                                            uint32_t partitions,
                                                                            bool explicit_seeds)
{
  return explicit_seeds ? seed_block_context{cta_id, ctas_per_query}
                        : seed_block_context{cta_id + ctas_per_query * global_row,
                                             ctas_per_query * num_queries * partitions};
}
}  // namespace cuvs::neighbors::cagra::detail
