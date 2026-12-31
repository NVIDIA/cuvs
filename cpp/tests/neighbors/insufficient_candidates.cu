/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <random>
#include <vector>

namespace cuvs::neighbors {

TEST(InsufficientCandidates, DenseBitsetAndBitmap)
{
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  auto data   = raft::make_device_matrix<float, int64_t>(res, 4, 2);
  auto ids    = raft::make_device_matrix<int64_t, int64_t>(res, 2, 2);
  auto scores = raft::make_device_matrix<float, int64_t>(res, 2, 2);
  auto bits   = raft::make_device_vector<uint32_t, int64_t>(res, 1);
  const std::vector<float> x{1, 0, 2, 0, 3, 0, 4, 0};
  const uint32_t mask = (1u << 2) | (1u << 5);
  raft::update_device(data.data_handle(), x.data(), x.size(), stream);
  raft::update_device(bits.data_handle(), &mask, 1, stream);
  auto index = brute_force::build(
    res, raft::make_const_mdspan(data.view()), distance::DistanceType::InnerProduct);
  auto queries = raft::make_device_matrix_view<const float, int64_t>(data.data_handle(), 2, 2);
  auto check   = [&](const auto& filter, int64_t second) {
    brute_force::search(res, index, queries, ids.view(), scores.view(), filter);
    std::vector<int64_t> result(4);
    raft::update_host(result.data(), ids.data_handle(), result.size(), stream);
    raft::resource::sync_stream(res);
    EXPECT_EQ(result, (std::vector<int64_t>{2, -1, second, -1}));
  };
  check(filtering::bitset_filter<uint32_t, int64_t>({bits.data_handle(), 4}), 2);
  check(filtering::bitmap_filter<uint32_t, int64_t>({bits.data_handle(), 2, 4}), 1);
}

class IvfShortList : public ::testing::Test {
 protected:
  static constexpr int64_t rows = 1024;
  static constexpr int64_t dim  = 32;
  raft::resources res;
  raft::device_matrix<float, int64_t> data =
    raft::make_device_matrix<float, int64_t>(res, rows, dim);

  void SetUp() override
  {
    std::vector<float> x(rows * dim);
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    std::generate(x.begin(), x.end(), [&] { return normal(rng); });
    raft::update_device(
      data.data_handle(), x.data(), x.size(), raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
  }
};

TEST_F(IvfShortList, MaskedOffsetsAreNotDatabaseIds)
{
  auto stream = raft::resource::get_cuda_stream(res);
  auto bits   = raft::make_device_vector<uint32_t, int64_t>(res, rows / 32);
  std::vector<uint32_t> mask(rows / 32, 0);
  mask[607 / 32] = 1u << (607 % 32);
  raft::update_device(bits.data_handle(), mask.data(), mask.size(), stream);
  filtering::bitset_filter<uint32_t, int64_t> filter({bits.data_handle(), rows});
  auto check = [&](auto params, auto search_params) {
    params.n_lists = search_params.n_probes = 8;
    params.metric                           = distance::DistanceType::InnerProduct;
    auto index = build(res, params, raft::make_const_mdspan(data.view()));
    auto q     = raft::make_device_matrix_view<const float, int64_t>(data.data_handle(), 1, dim);
    for (int k : {5, 257}) {
      auto ids    = raft::make_device_matrix<int64_t, int64_t>(res, 1, k);
      auto scores = raft::make_device_matrix<float, int64_t>(res, 1, k);
      search(res, search_params, index, q, ids.view(), scores.view(), filter);
      std::vector<int64_t> result(k);
      raft::update_host(result.data(), ids.data_handle(), result.size(), stream);
      raft::resource::sync_stream(res);
      EXPECT_EQ(std::count(result.begin(), result.end(), 607), 1);
      EXPECT_EQ(std::count(result.begin(), result.end(), std::numeric_limits<int64_t>::max()),
                k - 1);
    }
  };
  check(ivf_flat::index_params{}, ivf_flat::search_params{});
  ivf_pq::index_params pq;
  pq.pq_dim = 8;
  check(pq, ivf_pq::search_params{});
}

TEST_F(IvfShortList, PqTopKExceedsAlignedProbeWidth)
{
  ivf_pq::index_params params;
  params.n_lists = 8;
  params.pq_dim  = 8;
  auto index     = ivf_pq::build(res, params, raft::make_const_mdspan(data.view()));
  ivf_pq::search_params sp;
  sp.n_probes = 1;
  ASSERT_LE(index.accum_sorted_sizes()(sp.n_probes), 256);
  auto q       = raft::make_device_matrix_view<const float, int64_t>(data.data_handle(), 1, dim);
  auto collect = [&](int k) {
    auto ids    = raft::make_device_matrix<int64_t, int64_t>(res, 1, k);
    auto scores = raft::make_device_matrix<float, int64_t>(res, 1, k);
    ivf_pq::search(res, sp, index, q, ids.view(), scores.view());
    std::vector<int64_t> result(k);
    raft::update_host(
      result.data(), ids.data_handle(), result.size(), raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
    std::erase(result, std::numeric_limits<int64_t>::max());
    std::sort(result.begin(), result.end());
    return result;
  };
  const auto reference = collect(256);
  ASSERT_FALSE(reference.empty());
  EXPECT_EQ(collect(519), reference);
}

}  // namespace cuvs::neighbors
