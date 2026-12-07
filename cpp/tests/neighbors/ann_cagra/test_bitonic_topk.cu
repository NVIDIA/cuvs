/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../../src/neighbors/detail/cagra/bitonic.hpp"

#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace cuvs::neighbors::cagra {
namespace {

template <unsigned N>
__global__ void warp_sort_test_kernel(const float* in_k,
                                      const uint32_t* in_v,
                                      float* out_k,
                                      uint32_t* out_v)
{
  const unsigned lane_id = threadIdx.x % 32;
  const unsigned base    = blockIdx.x * (32 * N);
  float key[N];
  uint32_t val[N];
  for (unsigned i = 0; i < N; ++i) {
    unsigned j = lane_id + 32 * i;
    key[i]     = in_k[base + j];
    val[i]     = in_v[base + j];
  }
  detail::bitonic::warp_sort<float, uint32_t, N>(key, val);
  for (unsigned i = 0; i < N; ++i) {
    unsigned j      = N * lane_id + i;
    out_k[base + j] = key[i];
    out_v[base + j] = val[i];
  }
}

template <unsigned N, unsigned K_OUT>
__global__ void warp_topk_test_kernel(const float* in_k,
                                      const uint32_t* in_v,
                                      float* out_k,
                                      uint32_t* out_v)
{
  constexpr unsigned K_N  = K_OUT / 32;
  const unsigned lane_id  = threadIdx.x % 32;
  const unsigned in_base  = blockIdx.x * (32 * N);
  const unsigned out_base = blockIdx.x * K_OUT;
  float key[N];
  uint32_t val[N];
  for (unsigned i = 0; i < N; ++i) {
    unsigned j = lane_id + 32 * i;
    key[i]     = in_k[in_base + j];
    val[i]     = in_v[in_base + j];
  }
  const unsigned rank_lane = detail::bitonic::warp_topk<float, uint32_t, N, K_OUT>(key, val);
  for (unsigned i = 0; i < K_N; ++i) {
    unsigned j          = K_N * rank_lane + i;
    out_k[out_base + j] = key[i];
    out_v[out_base + j] = val[i];
  }
}

void fill_patterns(std::vector<float>& keys,
                   std::vector<uint32_t>& vals,
                   unsigned row_len,
                   unsigned num_rows)
{
  std::mt19937 rng(2026);
  std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
  keys.resize(static_cast<size_t>(num_rows) * row_len);
  vals.resize(static_cast<size_t>(num_rows) * row_len);

  for (unsigned r = 0; r < num_rows; ++r) {
    const size_t base = static_cast<size_t>(r) * row_len;
    for (unsigned i = 0; i < row_len; ++i) {
      vals[base + i] = i;
      if (r == 0) {
        keys[base + i] = static_cast<float>(row_len - 1 - i);  // strictly descending
      } else if (r == 1) {
        keys[base + i] = 3.14f;  // all equal
      } else if (r == 2) {
        keys[base + i] = static_cast<float>(i % 7);  // heavy ties
      } else if (r == 3) {
        keys[base + i] = (i < row_len / 2 + 3) ? dist(rng) : FLT_MAX;  // FLT_MAX padding
      } else {
        keys[base + i] = dist(rng);
      }
    }
  }
}

template <unsigned N>
void run_warp_sort_check()
{
  constexpr unsigned row_len  = 32 * N;
  constexpr unsigned num_rows = 64;
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);

  std::vector<float> h_in_k;
  std::vector<uint32_t> h_in_v;
  fill_patterns(h_in_k, h_in_v, row_len, num_rows);

  auto d_in_k  = raft::make_device_vector<float, int64_t>(res, h_in_k.size());
  auto d_in_v  = raft::make_device_vector<uint32_t, int64_t>(res, h_in_v.size());
  auto d_out_k = raft::make_device_vector<float, int64_t>(res, h_in_k.size());
  auto d_out_v = raft::make_device_vector<uint32_t, int64_t>(res, h_in_v.size());
  raft::copy(d_in_k.data_handle(), h_in_k.data(), h_in_k.size(), stream);
  raft::copy(d_in_v.data_handle(), h_in_v.data(), h_in_v.size(), stream);

  warp_sort_test_kernel<N><<<num_rows, 32, 0, stream>>>(
    d_in_k.data_handle(), d_in_v.data_handle(), d_out_k.data_handle(), d_out_v.data_handle());
  RAFT_CUDA_TRY(cudaGetLastError());

  std::vector<float> h_out_k(h_in_k.size());
  std::vector<uint32_t> h_out_v(h_in_v.size());
  raft::copy(h_out_k.data(), d_out_k.data_handle(), h_out_k.size(), stream);
  raft::copy(h_out_v.data(), d_out_v.data_handle(), h_out_v.size(), stream);
  raft::resource::sync_stream(res);

  for (unsigned r = 0; r < num_rows; ++r) {
    const size_t base = static_cast<size_t>(r) * row_len;
    std::vector<float> expected(h_in_k.begin() + base, h_in_k.begin() + base + row_len);
    std::sort(expected.begin(), expected.end());
    std::vector<bool> seen(row_len, false);
    for (unsigned i = 0; i < row_len; ++i) {
      EXPECT_EQ(h_out_k[base + i], expected[i]) << "N=" << N << " row=" << r << " i=" << i;
      const uint32_t idx = h_out_v[base + i];
      ASSERT_LT(idx, row_len);
      EXPECT_FALSE(seen[idx]) << "Duplicate value index at N=" << N << " row=" << r;
      seen[idx] = true;
      EXPECT_EQ(h_in_k[base + idx], h_out_k[base + i]);
    }
  }
}

template <unsigned N, unsigned K_OUT>
void run_warp_topk_check()
{
  constexpr unsigned row_len  = 32 * N;
  constexpr unsigned num_rows = 64;
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);

  std::vector<float> h_in_k;
  std::vector<uint32_t> h_in_v;
  fill_patterns(h_in_k, h_in_v, row_len, num_rows);

  auto d_in_k = raft::make_device_vector<float, int64_t>(res, h_in_k.size());
  auto d_in_v = raft::make_device_vector<uint32_t, int64_t>(res, h_in_v.size());
  auto d_out_k =
    raft::make_device_vector<float, int64_t>(res, static_cast<size_t>(num_rows) * K_OUT);
  auto d_out_v =
    raft::make_device_vector<uint32_t, int64_t>(res, static_cast<size_t>(num_rows) * K_OUT);
  raft::copy(d_in_k.data_handle(), h_in_k.data(), h_in_k.size(), stream);
  raft::copy(d_in_v.data_handle(), h_in_v.data(), h_in_v.size(), stream);

  warp_topk_test_kernel<N, K_OUT><<<num_rows, 32, 0, stream>>>(
    d_in_k.data_handle(), d_in_v.data_handle(), d_out_k.data_handle(), d_out_v.data_handle());
  RAFT_CUDA_TRY(cudaGetLastError());

  std::vector<float> h_out_k(static_cast<size_t>(num_rows) * K_OUT);
  std::vector<uint32_t> h_out_v(static_cast<size_t>(num_rows) * K_OUT);
  raft::copy(h_out_k.data(), d_out_k.data_handle(), h_out_k.size(), stream);
  raft::copy(h_out_v.data(), d_out_v.data_handle(), h_out_v.size(), stream);
  raft::resource::sync_stream(res);

  for (unsigned r = 0; r < num_rows; ++r) {
    const size_t in_base  = static_cast<size_t>(r) * row_len;
    const size_t out_base = static_cast<size_t>(r) * K_OUT;
    std::vector<float> expected(h_in_k.begin() + in_base, h_in_k.begin() + in_base + row_len);
    std::sort(expected.begin(), expected.end());
    std::vector<bool> seen(row_len, false);
    for (unsigned i = 0; i < K_OUT; ++i) {
      EXPECT_EQ(h_out_k[out_base + i], expected[i])
        << "N=" << N << " K_OUT=" << K_OUT << " row=" << r << " i=" << i;
      const uint32_t idx = h_out_v[out_base + i];
      ASSERT_LT(idx, row_len);
      EXPECT_FALSE(seen[idx]) << "Duplicate value index at N=" << N << " K_OUT=" << K_OUT;
      seen[idx] = true;
      EXPECT_EQ(h_in_k[in_base + idx], h_out_k[out_base + i]);
    }
  }
}

TEST(CagraBitonicTest, WarpSortOptimalInLane)
{
  run_warp_sort_check<2>();
  run_warp_sort_check<4>();
  run_warp_sort_check<8>();
}

TEST(CagraBitonicTest, WarpTopK)
{
  run_warp_topk_check<2, 32>();
  run_warp_topk_check<4, 32>();
  run_warp_topk_check<4, 64>();
  run_warp_topk_check<8, 32>();
  run_warp_topk_check<8, 64>();
  run_warp_topk_check<8, 128>();
}

TEST(CagraBitonicTest, WarpTopKSpecialValues)
{
  constexpr unsigned N       = 8;
  constexpr unsigned K_OUT   = 32;
  constexpr unsigned row_len = 32 * N;
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);

  // Row 0: all NaN (all output indices must remain distinct and in bounds)
  // Row 1: mix of -inf, -0.0f, +0.0f, finite values, FLT_MAX, and +inf
  std::vector<float> h_in_k(2 * row_len, std::numeric_limits<float>::quiet_NaN());
  std::vector<uint32_t> h_in_v(2 * row_len);
  for (unsigned r = 0; r < 2; ++r) {
    for (unsigned i = 0; i < row_len; ++i) {
      h_in_v[r * row_len + i] = i;
    }
  }
  for (unsigned i = 0; i < row_len; ++i) {
    if (i % 64 == 0) {
      h_in_k[row_len + i] = -std::numeric_limits<float>::infinity();
    } else if (i % 64 == 1) {
      h_in_k[row_len + i] = std::numeric_limits<float>::infinity();
    } else if (i % 64 == 2) {
      h_in_k[row_len + i] = -0.0f;
    } else if (i % 64 == 3) {
      h_in_k[row_len + i] = 0.0f;
    } else if (i % 64 == 4) {
      h_in_k[row_len + i] = FLT_MAX;
    } else {
      h_in_k[row_len + i] = static_cast<float>(row_len - i) * 0.25f - 10.0f;
    }
  }
  std::vector<float> expected(h_in_k.begin() + row_len, h_in_k.end());
  std::sort(expected.begin(), expected.end());

  auto d_in_k  = raft::make_device_vector<float, int64_t>(res, h_in_k.size());
  auto d_in_v  = raft::make_device_vector<uint32_t, int64_t>(res, h_in_v.size());
  auto d_out_k = raft::make_device_vector<float, int64_t>(res, 2 * K_OUT);
  auto d_out_v = raft::make_device_vector<uint32_t, int64_t>(res, 2 * K_OUT);
  raft::copy(d_in_k.data_handle(), h_in_k.data(), h_in_k.size(), stream);
  raft::copy(d_in_v.data_handle(), h_in_v.data(), h_in_v.size(), stream);

  warp_topk_test_kernel<N, K_OUT><<<2, 32, 0, stream>>>(
    d_in_k.data_handle(), d_in_v.data_handle(), d_out_k.data_handle(), d_out_v.data_handle());
  RAFT_CUDA_TRY(cudaGetLastError());

  std::vector<float> h_out_k(2 * K_OUT);
  std::vector<uint32_t> h_out_v(2 * K_OUT);
  raft::copy(h_out_k.data(), d_out_k.data_handle(), h_out_k.size(), stream);
  raft::copy(h_out_v.data(), d_out_v.data_handle(), h_out_v.size(), stream);
  raft::resource::sync_stream(res);

  // Row 0: all-NaN query must only produce distinct, valid in-bounds indices
  std::vector<bool> seen_nan(row_len, false);
  for (unsigned i = 0; i < K_OUT; ++i) {
    const uint32_t idx = h_out_v[i];
    ASSERT_LT(idx, row_len);
    EXPECT_FALSE(seen_nan[idx]) << "Duplicate value index in all-NaN row at i=" << i;
    seen_nan[idx] = true;
  }
  // Row 1: exact match for inf / signed-zero / FLT_MAX mix
  std::vector<bool> seen_special(row_len, false);
  for (unsigned i = 0; i < K_OUT; ++i) {
    EXPECT_EQ(h_out_k[K_OUT + i], expected[i]);
    const uint32_t idx = h_out_v[K_OUT + i];
    ASSERT_LT(idx, row_len);
    EXPECT_FALSE(seen_special[idx]);
    seen_special[idx] = true;
    EXPECT_EQ(h_in_k[row_len + idx], h_out_k[K_OUT + i]);
  }
}

}  // namespace
}  // namespace cuvs::neighbors::cagra
