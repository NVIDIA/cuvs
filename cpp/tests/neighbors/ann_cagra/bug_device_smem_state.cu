/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "../../../src/neighbors/detail/smem_utils.cuh"
#include <gtest/gtest.h>
#include <thread>
namespace cuvs::neighbors::detail {
TEST(JitSmemState, DevicesHaveIndependentStateAndThreadsShareIt)
{
  int count = 0, original = 0;
  ASSERT_EQ(cudaGetDeviceCount(&count), cudaSuccess);
  if (count < 2) GTEST_SKIP() << "Requires two CUDA devices";
  ASSERT_EQ(cudaGetDevice(&original), cudaSuccess);
  ASSERT_EQ(cudaSetDevice(0), cudaSuccess);
  auto* first = &jit_kernel_smem_state_for<void (*)()>();
  ASSERT_EQ(cudaSetDevice(1), cudaSuccess);
  auto* second = &jit_kernel_smem_state_for<void (*)()>();
  EXPECT_NE(first, second);
  jit_kernel_smem_state<void (*)()>* shared = nullptr;
  std::thread worker([&] {
    EXPECT_EQ(cudaSetDevice(0), cudaSuccess);
    shared = &jit_kernel_smem_state_for<void (*)()>();
  });
  worker.join();
  EXPECT_EQ(first, shared);
  ASSERT_EQ(cudaSetDevice(original), cudaSuccess);
}
}  // namespace cuvs::neighbors::detail
