/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <gtest/gtest.h>
#include <neighbors/detail/cagra/jit_lto_kernels/search_single_cta_post_filter.cuh>

namespace cuvs::neighbors::cagra::detail::single_cta_search {
namespace {
constexpr uint32_t k      = 64;
constexpr uint32_t empty  = ~0u;
constexpr uint32_t canary = 0xabcdeu;

struct results {
  uint32_t ids[k];
  float distances[k];
};

template <bool Bitonic>
__global__ void exercise_post_filter(
  uint32_t count, uint32_t keep_count, bool reject_all, uint32_t* table, results* out)
{
  __shared__ uint32_t ids[k + 320];
  __shared__ float distances[k + 320];
  __shared__ uint32_t hint[3];
  __shared__ uint32_t scratch[topk_by_radix_sort_base::smem_size(256)];

  // Both selection paths leave a sorted prefix and a partially overwritten tail.
  for (auto i = threadIdx.x; i < k + 320; i += blockDim.x) {
    ids[i]       = empty;
    distances[i] = utils::get_max_value<float>();
  }
  __syncthreads();
  if (threadIdx.x < k) {
    auto i          = threadIdx.x;
    auto slot       = Bitonic ? device::swizzling(i) : i;
    ids[slot]       = i | (1u << 31);
    distances[slot] = static_cast<float>(i);
  }
  if (threadIdx.x == 0) {
    // A duplicate and a unique ID in the last partial warp, including 146/147 for 150.
    const auto put = [&](uint32_t i, uint32_t id) {
      auto slot       = k + (Bitonic && i < k ? device::swizzling(i) : i);
      ids[slot]       = id;
      distances[slot] = static_cast<float>(id);
    };
    put(count - 4, 1);
    put(count - 3, 100);
    put(count - 2, 1);
    put(count - 1, 101);
    hint[0]     = 0;
    table[1024] = canary;
  }
  __syncthreads();
  post_filter<Bitonic, false>(ids,
                              distances,
                              keep_count,
                              k,
                              Bitonic ? 64 : 256,
                              count,
                              256,
                              k + count,
                              table,
                              20,
                              hint,
                              scratch,
                              [=](uint32_t id) { return !reject_all && (id >= 100 || (id & 1u)); });
  if (threadIdx.x < k) {
    auto slot                   = Bitonic ? device::swizzling(threadIdx.x) : threadIdx.x;
    out->ids[threadIdx.x]       = ids[slot];
    out->distances[threadIdx.x] = distances[slot];
  }
}

template <bool Bitonic>
void check(uint32_t count, uint32_t requested = k, bool reject_all = false)
{
  uint32_t* table{};
  results* out{};
  RAFT_CUDA_TRY(cudaMallocManaged(&table, sizeof(uint32_t) << 20));
  RAFT_CUDA_TRY(cudaMallocManaged(&out, sizeof(results)));
  exercise_post_filter<Bitonic><<<1, 128>>>(count, requested, reject_all, table, out);
  RAFT_CUDA_TRY(cudaDeviceSynchronize());
  EXPECT_EQ(canary, table[1024]);
  for (uint32_t i = 0; i < requested; ++i) {
    auto expected = reject_all ? empty : i < 32 ? 2 * i + 1 : i < 34 ? 100 + i - 32 : empty;
    auto id       = out->ids[i];
    EXPECT_EQ(expected, id == empty ? empty : id & 0x7fffffffu) << i;
    if (expected != empty) EXPECT_EQ(static_cast<float>(expected), out->distances[i]) << i;
  }
  RAFT_CUDA_TRY(cudaFree(out));
  RAFT_CUDA_TRY(cudaFree(table));
}

TEST(CagraPostFilter, BitonicTail150) { check<true>(150); }
TEST(CagraPostFilter, PartialSortedWarp) { check<true>(33); }
TEST(CagraPostFilter, CompactWithoutFallback) { check<true>(150, 31); }
TEST(CagraPostFilter, RadixFallback) { check<false>(320); }
TEST(CagraPostFilter, AllRejected) { check<true>(150, k, true); }

__global__ void map_output(uint64_t* output)
{
  uint32_t map[] = {42, 97};
  output[0]      = output_id(empty, map);
  output[1]      = output_id(0x80000001u, map);
  output[2]      = output_id(empty, static_cast<const uint32_t*>(nullptr));
}

TEST(CagraPostFilter, MissingMappedResults)
{
  uint64_t* out{};
  RAFT_CUDA_TRY(cudaMallocManaged(&out, 3 * sizeof(uint64_t)));
  map_output<<<1, 1>>>(out);
  RAFT_CUDA_TRY(cudaDeviceSynchronize());
  EXPECT_EQ(out[0], ~uint64_t{0});
  EXPECT_EQ(out[1], 97);
  EXPECT_EQ(out[2], 0x7fffffffu);
  RAFT_CUDA_TRY(cudaFree(out));
}

}  // namespace
}  // namespace cuvs::neighbors::cagra::detail::single_cta_search
