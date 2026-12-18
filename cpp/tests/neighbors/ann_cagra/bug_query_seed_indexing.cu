/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "../../../src/neighbors/detail/cagra/search_seed_context.cuh"
#include <gtest/gtest.h>
#include <set>
namespace cuvs::neighbors::cagra::detail {
TEST(CagraSeedContext, EveryQueryConsumesItsOwnCompleteSeedRow)
{
  constexpr uint32_t queries = 4, ctas = 2, seeds = 16;
  for (uint32_t partition = 0; partition < 2; ++partition) {
    for (uint32_t query = 0; query < queries; ++query) {
      std::set<uint32_t> consumed;
      for (uint32_t cta = 0; cta < ctas; ++cta) {
        auto context =
          initialization_block_context(cta, ctas, partition * queries + query, queries, 2, true);
        for (uint32_t i = 0; i < seeds / ctas; ++i) {
          auto index = context.block_id + context.num_blocks * i;
          ASSERT_LT(index, seeds);
          consumed.insert(index);
        }
      }
      EXPECT_EQ(consumed.size(), seeds);
      EXPECT_EQ(*consumed.begin(), 0);
      EXPECT_EQ(*consumed.rbegin(), seeds - 1);
    }
  }
}
TEST(CagraSeedContext, UnseededRandomStreamsRemainGlobal)
{
  std::set<uint32_t> streams;
  for (uint32_t row = 0; row < 8; ++row) {
    for (uint32_t cta = 0; cta < 2; ++cta) {
      auto context = initialization_block_context(cta, 2, row, 4, 2, false);
      EXPECT_EQ(context.num_blocks, 16);
      streams.insert(context.block_id);
    }
  }
  EXPECT_EQ(streams.size(), 16);
}
}  // namespace cuvs::neighbors::cagra::detail
