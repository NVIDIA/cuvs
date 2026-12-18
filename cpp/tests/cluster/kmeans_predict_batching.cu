/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/cluster/kmeans.hpp>

#include "../../src/cluster/detail/kmeans_common.cuh"

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/memory_stats_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace cuvs::cluster::kmeans {

struct BatchConfig {
  char const* name;
  int batch_samples;
  int batch_centroids;
};

constexpr int test_n_samples  = 8;
constexpr int test_n_clusters = 8;
constexpr int test_n_features = 2;

template <typename IndexT>
std::size_t run_predict_with_batching(raft::resources const& handle,
                                      BatchConfig config,
                                      cuvs::distance::DistanceType metric)
{
  SCOPED_TRACE(config.name);
  SCOPED_TRACE(static_cast<int>(metric));

  using DataT = float;

  constexpr IndexT n_samples  = test_n_samples;
  constexpr IndexT n_clusters = test_n_clusters;
  constexpr IndexT n_features = test_n_features;

  // The nearest centroids span all three centroid tiles. The batched configurations also have
  // partial final tiles, exercising the tile-local index adjustment and the minima merge.
  constexpr std::array<DataT, n_samples * n_features> h_x{0.0f,
                                                          0.0f,
                                                          0.5f,
                                                          0.5f,
                                                          3.0f,
                                                          3.0f,
                                                          3.25f,
                                                          3.25f,
                                                          6.0f,
                                                          6.0f,
                                                          5.75f,
                                                          5.75f,
                                                          2.0f,
                                                          2.0f,
                                                          4.0f,
                                                          4.0f};
  constexpr std::array<DataT, n_clusters * n_features> h_centroids{0.0f,
                                                                   0.0f,
                                                                   100.0f,
                                                                   100.0f,
                                                                   200.0f,
                                                                   200.0f,
                                                                   3.0f,
                                                                   3.0f,
                                                                   400.0f,
                                                                   400.0f,
                                                                   500.0f,
                                                                   500.0f,
                                                                   6.0f,
                                                                   6.0f,
                                                                   700.0f,
                                                                   700.0f};
  constexpr std::array<IndexT, n_samples> expected_clusters{0, 0, 3, 3, 6, 6, 3, 3};
  constexpr DataT expected_inertia = 4.75f;

  auto stream    = raft::resource::get_cuda_stream(handle);
  auto x         = raft::make_device_matrix<DataT, IndexT>(handle, n_samples, n_features);
  auto centroids = raft::make_device_matrix<DataT, IndexT>(handle, n_clusters, n_features);
  auto labels    = raft::make_device_vector<IndexT, IndexT>(handle, n_samples);

  raft::update_device(x.data_handle(), h_x.data(), h_x.size(), stream);
  raft::update_device(centroids.data_handle(), h_centroids.data(), h_centroids.size(), stream);

  params kmeans_params;
  kmeans_params.n_clusters      = n_clusters;
  kmeans_params.batch_samples   = config.batch_samples;
  kmeans_params.batch_centroids = config.batch_centroids;
  kmeans_params.metric          = metric;

  DataT inertia                  = 0;
  std::size_t total_device_bytes = 0;
  {
    raft::memory_stats_resources tracked_handle{handle};
    predict(tracked_handle,
            kmeans_params,
            raft::make_const_mdspan(x.view()),
            std::optional<raft::device_vector_view<const DataT, IndexT>>{std::nullopt},
            raft::make_const_mdspan(centroids.view()),
            labels.view(),
            false,
            raft::make_host_scalar_view(&inertia));
    total_device_bytes = tracked_handle.get_bytes_total_allocated().device_global;
  }

  std::array<IndexT, n_samples> h_labels;
  raft::update_host(h_labels.data(), labels.data_handle(), h_labels.size(), stream);
  raft::resource::sync_stream(handle);

  EXPECT_NEAR(inertia, expected_inertia, 1e-4f);
  for (std::size_t i = 0; i < h_labels.size(); ++i) {
    EXPECT_EQ(h_labels[i], expected_clusters[i]) << "sample " << i;
  }

  return total_device_bytes;
}

TEST(KMeansPredict, BatchParametersPreserveResults)
{
  raft::resources handle;
  constexpr std::array<BatchConfig, 4> batch_configs{{
    {"no batching", 0, 0},
    {"samples only", 3, 0},
    {"centroids only", 0, 3},
    {"samples and centroids", 3, 3},
  }};
  constexpr std::array metrics{cuvs::distance::DistanceType::L2Expanded,
                               cuvs::distance::DistanceType::L2SqrtExpanded};

  for (auto metric : metrics) {
    for (auto config : batch_configs) {
      run_predict_with_batching<int>(handle, config, metric);
      run_predict_with_batching<int64_t>(handle, config, metric);
    }
  }
}

TEST(KMeansPredict, FitPredictReturnsSquaredInertiaForL2Sqrt)
{
  raft::resources handle;

  using DataT                 = float;
  using IndexT                = int;
  constexpr IndexT n_samples  = 6;
  constexpr IndexT n_clusters = 2;
  constexpr IndexT n_features = 2;
  constexpr std::array<DataT, n_samples * n_features> h_x{
    0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 10.0f, 10.0f, 9.0f, 10.0f, 10.0f, 9.0f};
  constexpr std::array<DataT, n_clusters * n_features> h_initial_centroids{
    0.0f, 0.0f, 10.0f, 10.0f};

  auto stream    = raft::resource::get_cuda_stream(handle);
  auto x         = raft::make_device_matrix<DataT, IndexT>(handle, n_samples, n_features);
  auto centroids = raft::make_device_matrix<DataT, IndexT>(handle, n_clusters, n_features);
  auto labels    = raft::make_device_vector<IndexT, IndexT>(handle, n_samples);
  raft::update_device(x.data_handle(), h_x.data(), h_x.size(), stream);
  raft::update_device(
    centroids.data_handle(), h_initial_centroids.data(), h_initial_centroids.size(), stream);

  params kmeans_params;
  kmeans_params.n_clusters      = n_clusters;
  kmeans_params.init            = params::Array;
  kmeans_params.n_init          = 1;
  kmeans_params.max_iter        = 2;
  kmeans_params.batch_samples   = 2;
  kmeans_params.batch_centroids = 1;
  kmeans_params.metric          = cuvs::distance::DistanceType::L2SqrtExpanded;

  DataT inertia = 0;
  IndexT n_iter = 0;
  fit_predict(handle,
              kmeans_params,
              raft::make_const_mdspan(x.view()),
              std::optional<raft::device_vector_view<const DataT, IndexT>>{std::nullopt},
              centroids.view(),
              labels.view(),
              raft::make_host_scalar_view(&inertia),
              raft::make_host_scalar_view(&n_iter));

  std::array<DataT, n_clusters * n_features> h_centroids;
  std::array<IndexT, n_samples> h_labels;
  raft::update_host(h_centroids.data(), centroids.data_handle(), h_centroids.size(), stream);
  raft::update_host(h_labels.data(), labels.data_handle(), h_labels.size(), stream);
  raft::resource::sync_stream(handle);

  DataT expected_inertia = 0;
  for (IndexT sample = 0; sample < n_samples; ++sample) {
    for (IndexT feature = 0; feature < n_features; ++feature) {
      auto delta =
        h_x[sample * n_features + feature] - h_centroids[h_labels[sample] * n_features + feature];
      expected_inertia += delta * delta;
    }
  }
  EXPECT_NEAR(inertia, expected_inertia, 1e-4f * expected_inertia);
}

// The automatic batch size: 4 GiB per batch, in steps of 512 rows per SM.
namespace {
constexpr std::int64_t h100_row_step = 512 * 132;
constexpr std::size_t GiB            = std::size_t{1} << 30;
}  // namespace

TEST(KMeansBatchRows, UserSizeOverrides)
{
  EXPECT_EQ(detail::batch_rows(1000, 8, 32, h100_row_step, 7), 7);
  EXPECT_EQ(detail::batch_rows(5, 8, 32, h100_row_step, 7), 5);
  EXPECT_EQ(detail::batch_rows(0, 8, 32, h100_row_step), 0);
}

TEST(KMeansBatchRows, SplitsIntoEqualWaveAlignedBatches)
{
  // FP32, d = 128: at most 8,388,608 rows fit, 8,380,416 rows once aligned.
  EXPECT_EQ(detail::batch_rows(1'000'000, 128, 512, h100_row_step), 1'000'000);
  EXPECT_EQ(detail::batch_rows(10'000'000, 128, 512, h100_row_step), 5'001'216);
  EXPECT_EQ(detail::batch_rows(100'000'000, 128, 512, h100_row_step), 8'380'416);
  // FP32, d = 1024, and FP16, d = 3072
  EXPECT_EQ(detail::batch_rows(10'000'000, 1024, 4096, h100_row_step), 1'013'760);
  EXPECT_EQ(detail::batch_rows(1'000'000, 3072, 6144, h100_row_step), 540'672);
  // FP16, d = 128: native rows (2 bytes per element) or promoted to FP32 (twice as many)
  EXPECT_EQ(detail::batch_rows(20'000'000, 128, 256, h100_row_step), 10'002'432);
  EXPECT_EQ(detail::batch_rows(20'000'000, 128, 512, h100_row_step), 6'690'816);

  // More rows than one batch holds: as few batches as fit, each but the last a whole number of
  // steps, and the last one short by less than one step per batch.
  for (std::int64_t n_rows : {8'380'417, 25'000'000, 123'456'789}) {
    const auto batch     = detail::batch_rows(n_rows, 128, 512, h100_row_step);
    const auto n_batches = (n_rows + batch - 1) / batch;
    EXPECT_EQ(batch % h100_row_step, 0) << n_rows;
    EXPECT_LE(batch, 8'380'416) << n_rows;
    EXPECT_EQ(n_batches, (n_rows + 8'380'416 - 1) / 8'380'416) << n_rows;
    EXPECT_GT(n_rows - (n_batches - 1) * batch, batch - n_batches * h100_row_step) << n_rows;
  }
}

TEST(KMeansBatchRows, UsesFinerStepsWhenAWaveDoesNotFit)
{
  // 1 MiB rows: 4096 fit, fewer than one 67,584-row step, so steps of 64 rows.
  EXPECT_EQ(detail::batch_rows(10'000, 1, std::size_t{1} << 20, h100_row_step), 3'392);
  // 128 MiB rows: 32 fit, fewer than one 64-row step.
  EXPECT_EQ(detail::batch_rows(100, 1, std::size_t{128} << 20, h100_row_step), 32);
  // A row larger than the cap: one row per batch.
  EXPECT_EQ(detail::batch_rows(100, 1, 8 * GiB, h100_row_step), 1);
  EXPECT_EQ(detail::batch_rows(100, 1, 32, h100_row_step, 0, 64 * 32), 64);
}

TEST(KMeansBatchRows, KeepsBatchElementsWithin32BitIndexing)
{
  // 2^20 elements per row: at most 2047 rows; 1,984 once rounded to 64-row steps.
  constexpr std::int64_t n_cols = std::int64_t{1} << 20;
  EXPECT_EQ(detail::batch_rows(1'000'000, n_cols, 1, h100_row_step), 1'984);
  EXPECT_EQ(detail::batch_rows(1'000'000, n_cols, 1, h100_row_step, 1'000'000), 2'047);
  const auto batch = detail::batch_rows(std::int64_t{1} << 33, 1, 1, h100_row_step);
  EXPECT_LE(batch, std::numeric_limits<int>::max());
}

TEST(KMeansPromotedBatchRows, FitsTheFp32CopyInL2)
{
  constexpr std::size_t l2 = std::size_t{50} << 20;  // 50 MiB
  // d = 32: 409,600 FP32 rows fit in L2, 204,800 in half of it: three whole steps.
  EXPECT_EQ(detail::promoted_batch_rows(10'000'000, 32, h100_row_step, l2), 3 * h100_row_step);
  // d = 64: 102,400 rows fit in half of L2, one whole step.
  EXPECT_EQ(detail::promoted_batch_rows(10'000'000, 64, h100_row_step, l2), h100_row_step);
  // d = 128: no step fits in half of L2, but one fits in all of it (102,400 rows).
  EXPECT_EQ(detail::promoted_batch_rows(10'000'000, 128, h100_row_step, l2), h100_row_step);
  // An FP16 copy has half the bytes: d = 64 then fits as many rows as an FP32 copy of d = 32.
  EXPECT_EQ(detail::promoted_batch_rows(10'000'000, 64, h100_row_step, l2, sizeof(half)),
            3 * h100_row_step);
  // Fewer rows than one chunk: all of them.
  EXPECT_EQ(detail::promoted_batch_rows(1000, 128, h100_row_step, l2), 1000);
  EXPECT_EQ(detail::promoted_batch_rows(0, 128, h100_row_step, l2), 0);
}

TEST(KMeansPromotedBatchRows, FallsBackWhenOneStepDoesNotFit)
{
  constexpr std::size_t l2 = std::size_t{50} << 20;
  // d = 1024: 12,800 rows fit, less than one step.
  EXPECT_EQ(detail::promoted_batch_rows(10'000'000, 1024, h100_row_step, l2),
            detail::kmeans_promoted_fallback_rows);
  // 2^20 elements per row: the fallback is clamped to INT_MAX elements.
  EXPECT_EQ(detail::promoted_batch_rows(1'000'000, std::int64_t{1} << 20, h100_row_step, l2), 2047);
}

TEST(KMeansFitsIndex, ChecksTheWholeElementCount)
{
  constexpr std::int64_t int_max = std::numeric_limits<int>::max();
  EXPECT_TRUE(detail::fits_index<int>(int_max, 1));
  EXPECT_FALSE(detail::fits_index<int>(int_max + 1, 1));
  // 2M x 2048 is 4.1e9 elements: int32 overflows, int64 does not.
  EXPECT_FALSE(detail::fits_index<int>(2'000'000, 2048));
  EXPECT_TRUE(detail::fits_index<std::int64_t>(2'000'000, 2048));
  EXPECT_TRUE(detail::fits_index<int>(1'000'000, 2048));
  EXPECT_TRUE(detail::fits_index<int>(0, 0));
}

}  // namespace cuvs::cluster::kmeans
