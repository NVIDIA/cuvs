/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <gtest/gtest.h>

#include "../ann_vamana.cuh"

namespace cuvs::neighbors::vamana {

typedef AnnVamanaTest<float, half, std::uint32_t> AnnVamanaTestF16_U32;
TEST_P(AnnVamanaTestF16_U32, AnnVamana) { this->testVamana(); }

INSTANTIATE_TEST_CASE_P(AnnVamanaTest, AnnVamanaTestF16_U32, ::testing::ValuesIn(inputs));
INSTANTIATE_TEST_CASE_P(AnnVamanaLargeDistanceTest,
                        AnnVamanaTestF16_U32,
                        ::testing::ValuesIn(generate_large_distance_inputs()));

}  // namespace cuvs::neighbors::vamana
