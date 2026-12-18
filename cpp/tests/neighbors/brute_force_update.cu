/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/brute_force.hpp>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/cuda_stream.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <utility>
#include <vector>

namespace cuvs::neighbors::brute_force {
namespace {

template <typename T>
class BruteForceUpdateTest : public ::testing::Test {};

using UpdateTypes = ::testing::Types<float, half>;
TYPED_TEST_SUITE(BruteForceUpdateTest, UpdateTypes);

TYPED_TEST(BruteForceUpdateTest, RecomputesNormsAndSearchResults)
{
  using T = TypeParam;
  using cuvs::distance::DistanceType;
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  raft::resources res;
  raft::resource::set_cuda_stream(res, stream.value());

  for (auto metric : {DistanceType::L2Expanded,
                      DistanceType::L2SqrtExpanded,
                      DistanceType::CosineExpanded,
                      DistanceType::L1}) {
    for (bool host_update : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "metric=" << int(metric) << " host=" << host_update);
      std::vector<T> initial(64 * 2, T(1.0f));
      // Host construction gives the index owned storage, which a later device update must preserve.
      index_params params;
      params.metric = metric;
      auto idx =
        build(res, params, raft::make_host_matrix_view<const T, int64_t>(initial.data(), 64, 2));
      // Same row count, growth, shrinkage, and a dimension change all invalidate the old norms.
      for (auto shape : {std::pair{int64_t{64}, int64_t{2}}, {96, 2}, {16, 8}}) {
        auto [rows, cols] = shape;
        SCOPED_TRACE(::testing::Message() << "rows=" << rows << " cols=" << cols);
        std::vector<T> data(rows * cols, T(0.0f));
        std::vector<T> query(cols, T(0.0f));
        query[0] = query[1] = T(1.0f);
        for (int64_t i = 0; i < rows; ++i) {
          data[i * cols]     = T(1.0f);
          data[i * cols + 1] = T(float(rows - i));
        }
        auto device_data = raft::make_device_matrix<T, int64_t>(res, rows, cols);
        raft::update_device(device_data.data_handle(), data.data(), data.size(), stream.value());
        if (host_update) {
          idx.update_dataset(
            res, raft::make_host_matrix_view<const T, int64_t>(data.data(), rows, cols));
        } else {
          idx.update_dataset(res, raft::make_const_mdspan(device_data.view()));
        }
        ASSERT_EQ(idx.size(), rows);
        ASSERT_EQ(idx.dim(), cols);
        ASSERT_EQ(idx.metric(), metric);
        ASSERT_EQ(idx.has_norms(), metric != DistanceType::L1);
        if (idx.has_norms()) {
          ASSERT_EQ(idx.norms().extent(0), rows);
          std::vector<float> norms(rows);
          raft::update_host(norms.data(), idx.norms().data_handle(), rows, stream.value());
          raft::resource::sync_stream(res);
          for (int64_t i = 0; i < rows; ++i) {
            auto expected = float(1 + (rows - i) * (rows - i));
            if (metric == DistanceType::CosineExpanded) { expected = std::sqrt(expected); }
            EXPECT_NEAR(norms[i], expected, 1e-4f);
          }
        }

        auto queries = raft::make_device_matrix<T, int64_t>(res, 1, cols);
        raft::update_device(queries.data_handle(), query.data(), cols, stream.value());
        auto neighbors = raft::make_device_matrix<int64_t, int64_t>(res, 1, 1);
        auto distances = raft::make_device_matrix<float, int64_t>(res, 1, 1);
        auto mask      = raft::make_device_vector<uint32_t, int64_t>(res, (rows + 31) / 32);
        RAFT_CUDA_TRY(cudaMemsetAsync(
          mask.data_handle(), 0xff, mask.size() * sizeof(uint32_t), stream.value()));
        auto filter = filtering::bitset_filter(
          cuvs::core::bitset_view<uint32_t, int64_t>(mask.data_handle(), rows, rows));
        for (bool filtered : {false, true}) {
          // Filtered brute force only supports the expanded metrics used above.
          if (filtered && metric == DistanceType::L1) { continue; }
          SCOPED_TRACE(::testing::Message() << "filtered=" << filtered);
          if (filtered) {
            search(res,
                   search_params{},
                   idx,
                   raft::make_const_mdspan(queries.view()),
                   neighbors.view(),
                   distances.view(),
                   filter);
          } else {
            search(res,
                   search_params{},
                   idx,
                   raft::make_const_mdspan(queries.view()),
                   neighbors.view(),
                   distances.view());
          }
          int64_t neighbor;
          float distance;
          raft::update_host(&neighbor, neighbors.data_handle(), 1, stream.value());
          raft::update_host(&distance, distances.data_handle(), 1, stream.value());
          raft::resource::sync_stream(res);
          EXPECT_EQ(neighbor, rows - 1);
          EXPECT_NEAR(distance, 0.0f, 1e-3f);
        }
        // Finish using externally owned device_data before its allocation is released.
        raft::resource::sync_stream(res);
      }
    }
  }
}

TYPED_TEST(BruteForceUpdateTest, RetainsOwnedDatasetAndReplacesBorrowedNorms)
{
  using T = TypeParam;
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  raft::resources res;
  raft::resource::set_cuda_stream(res, stream.value());
  std::vector<T> data{T(1.0f), T(2.0f), T(3.0f), T(4.0f)};
  index_params params;
  params.metric = cuvs::distance::DistanceType::L2Expanded;
  auto idx   = build(res, params, raft::make_host_matrix_view<const T, int64_t>(data.data(), 2, 2));
  auto owned = idx.dataset().data_handle();
  // Mutate the owned storage, then update using a view that aliases it.
  data = {T(5.0f), T(6.0f), T(7.0f), T(8.0f)};
  raft::update_device(const_cast<T*>(owned), data.data(), data.size(), stream.value());
  idx.update_dataset(res, idx.dataset());
  ASSERT_EQ(idx.dataset().data_handle(), owned);
  std::vector<T> actual(4);
  float norms[2];
  raft::update_host(actual.data(), idx.dataset().data_handle(), 4, stream.value());
  raft::update_host(norms, idx.norms().data_handle(), 2, stream.value());
  raft::resource::sync_stream(res);
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(float(actual[i]), float(data[i]));
  }
  EXPECT_FLOAT_EQ(norms[0], 61.0f);
  EXPECT_FLOAT_EQ(norms[1], 113.0f);

  index<T, float> borrowed(res, idx.dataset(), std::make_optional(idx.norms()), idx.metric());
  auto replacement = raft::make_device_matrix<T, int64_t>(res, 2, 2);
  data             = {T(1.0f), T(1.0f), T(2.0f), T(2.0f)};
  raft::update_device(replacement.data_handle(), data.data(), data.size(), stream.value());
  borrowed.update_dataset(res, raft::make_const_mdspan(replacement.view()));
  ASSERT_NE(borrowed.norms().data_handle(), idx.norms().data_handle());
  raft::update_host(norms, borrowed.norms().data_handle(), 2, stream.value());
  raft::resource::sync_stream(res);
  EXPECT_FLOAT_EQ(norms[0], 2.0f);
  EXPECT_FLOAT_EQ(norms[1], 8.0f);
  raft::update_host(norms, idx.norms().data_handle(), 2, stream.value());
  raft::resource::sync_stream(res);
  EXPECT_FLOAT_EQ(norms[0], 61.0f);
  EXPECT_FLOAT_EQ(norms[1], 113.0f);
}

TYPED_TEST(BruteForceUpdateTest, EmptyDataset)
{
  using T = TypeParam;
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  raft::resources res;
  raft::resource::set_cuda_stream(res, stream.value());
  std::vector<T> data{T(1.0f), T(2.0f), T(3.0f), T(4.0f)};
  index_params params;
  for (auto metric : {distance::DistanceType::L2Expanded,
                      distance::DistanceType::L2SqrtExpanded,
                      distance::DistanceType::CosineExpanded}) {
    params.metric  = metric;
    auto host_data = raft::make_host_matrix_view<const T, int64_t>(data.data(), 2, 2);
    auto idx       = build(res, params, host_data);
    idx.update_dataset(
      res, raft::make_device_matrix_view<const T, int64_t>(idx.dataset().data_handle(), 0, 2));
    ASSERT_EQ(idx.size(), 0);
    ASSERT_TRUE(idx.has_norms());
    EXPECT_EQ(idx.norms().extent(0), 0);
    idx.update_dataset(res, host_data);
    EXPECT_EQ(idx.norms().extent(0), 2);
    idx.update_dataset(res, raft::make_host_matrix_view<const T, int64_t>(data.data(), 0, 2));
    EXPECT_EQ(idx.size(), 0);
    EXPECT_EQ(idx.norms().extent(0), 0);
    raft::resource::sync_stream(res);
  }
}

}  // namespace
}  // namespace cuvs::neighbors::brute_force
