/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../src/common/dataset.hpp"

#include <gtest/gtest.h>

#include <array>

namespace cuvs::bench {
namespace {

TEST(GroundTruthMap, RanksOnlyEligibleNeighbors)
{
  blob_file<int32_t> neighbors{1, 6};
  auto* file = neighbors.descriptor().value();
  constexpr std::array<int32_t, 6> ids{0, 1, 2, 3, 4, 5};
  ASSERT_EQ(std::fwrite(ids.data(), sizeof(int32_t), ids.size(), file), ids.size());
  ASSERT_EQ(std::fflush(file), 0);

  blob_file<uint32_t> mask_file{1, 1};
  blob_mmap<uint32_t> mask{std::move(mask_file), false, HugePages::kDisable};
  *mask.data() = 0b101010;
  std::optional<blob<uint32_t>> filter{std::move(mask)};
  const auto path = "/proc/self/fd/" + std::to_string(fileno(file));
  const ground_truth_map<int32_t> filtered{path, 1, filter};

  constexpr std::array<int32_t, 2> exact{1, 3};
  constexpr std::array<int32_t, 2> includes_lower_rank{1, 5};
  EXPECT_EQ(filtered.count_matches(0, exact.data(), exact.size()),
            (std::pair<size_t, size_t>{2, 2}));
  EXPECT_EQ(filtered.count_matches(0, includes_lower_rank.data(), includes_lower_rank.size()),
            (std::pair<size_t, size_t>{1, 2}));

  constexpr std::array<int32_t, 4> fewer_than_k{1, 3, 5, -1};
  EXPECT_EQ(filtered.count_matches(0, fewer_than_k.data(), fewer_than_k.size()),
            (std::pair<size_t, size_t>{3, 3}));

  filter.reset();
  const ground_truth_map<int32_t> unfiltered{path, 1, filter};
  EXPECT_EQ(unfiltered.count_matches(0, ids.data(), 2), (std::pair<size_t, size_t>{2, 2}));
  EXPECT_EQ(unfiltered.count_matches(0, exact.data(), exact.size()),
            (std::pair<size_t, size_t>{1, 2}));
}

}  // namespace
}  // namespace cuvs::bench
