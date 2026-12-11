/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "../../src/cluster/detail/kmeans_fp16_input.cuh"
#include "../../src/distance/top_1_nn.cuh"
#include <cuvs/cluster/kmeans.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

namespace cuvs::cluster::kmeans {
template <typename IndexT>
void run_fp16_fit(int dimensions,
                  bool weighted,
                  bool sqrt_metric,
                  params::InitMethod initialization,
                  int sample_tile,
                  int candidate_tile)
{
  constexpr IndexT rows = 30;
  const IndexT clusters = initialization == params::Array ? 4 : 3;
  const IndexT d        = dimensions;
  raft::resources handle;
  auto stream = raft::resource::get_cuda_stream(handle);
  std::vector<half> input(rows * d);
  std::vector<float> initial(clusters * d), weights(rows, 1.f), result(clusters * d);
  for (IndexT i = 0; i < rows; ++i) {
    if (weighted) weights[i] = 1.f + float(i % 4) * .25f;
    for (IndexT j = 0; j < d; ++j)
      input[i * d + j] = half(float(i / 10) * 32 + float(i % 10) * .125f + float(j) * .03125f);
  }
  for (IndexT c = 0; c < clusters; ++c)
    for (IndexT j = 0; j < d; ++j)
      initial[c * d + j] = c == 3 ? 10000.f : float(input[c * 10 * d + j]);
  rmm::device_uvector<half> dx(input.size(), stream);
  rmm::device_uvector<float> dc(initial.size(), stream), dw(rows, stream);
  RAFT_CUDA_TRY(cudaMemcpyAsync(
    dx.data(), input.data(), input.size() * sizeof(half), cudaMemcpyHostToDevice, stream.get()));
  RAFT_CUDA_TRY(cudaMemcpyAsync(dc.data(),
                                initial.data(),
                                initial.size() * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  RAFT_CUDA_TRY(cudaMemcpyAsync(dw.data(),
                                weights.data(),
                                weights.size() * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  params p;
  p.n_clusters      = clusters;
  p.init            = initialization;
  p.max_iter        = 10;
  p.n_init          = 1;
  p.batch_samples   = sample_tile;
  p.batch_centroids = candidate_tile;
  p.tol             = std::numeric_limits<float>::min();
  p.metric          = sqrt_metric ? cuvs::distance::DistanceType::L2SqrtExpanded
                                  : cuvs::distance::DistanceType::L2Expanded;
  std::optional<raft::device_vector_view<const float, IndexT>> sw = std::nullopt;
  if (weighted) sw = raft::make_device_vector_view<const float, IndexT>(dw.data(), rows);
  float inertia;
  IndexT iterations;
  fit(handle,
      p,
      raft::make_device_matrix_view<const half, IndexT>(dx.data(), rows, d),
      sw,
      raft::make_device_matrix_view<float, IndexT>(dc.data(), clusters, d),
      raft::make_host_scalar_view(&inertia),
      raft::make_host_scalar_view(&iterations));
  RAFT_CUDA_TRY(cudaMemcpyAsync(
    result.data(), dc.data(), result.size() * sizeof(float), cudaMemcpyDeviceToHost, stream.get()));
  raft::resource::sync_stream(handle);
  EXPECT_GE(iterations, 1);
  EXPECT_LE(iterations, p.max_iter);
  std::vector<double> sums(clusters * d), counts(clusters);
  std::vector<IndexT> expected_labels(rows);
  double cost = 0, weight_sum = 0;
  for (auto w : weights)
    weight_sum += w;
  for (IndexT i = 0; i < rows; ++i) {
    double best     = std::numeric_limits<double>::infinity();
    IndexT selected = 0;
    for (IndexT c = 0; c < clusters; ++c) {
      double distance = 0;
      for (IndexT j = 0; j < d; ++j) {
        const double delta = float(input[i * d + j]) - result[c * d + j];
        distance += delta * delta;
      }
      if (distance < best) {
        best     = distance;
        selected = c;
      }
    }
    expected_labels[i] = selected;
    counts[selected] += weights[i];
    cost += weights[i] * best * rows / weight_sum;
    for (IndexT j = 0; j < d; ++j)
      sums[selected * d + j] += weights[i] * float(input[i * d + j]);
  }
  EXPECT_NEAR(inertia, cost, std::max(1.e-4, cost * 2.e-5));
  bool non_half_centroid = false;
  for (IndexT c = 0; c < clusters; ++c) {
    for (IndexT j = 0; j < d; ++j) {
      const float actual = result[c * d + j];
      ASSERT_TRUE(std::isfinite(actual));
      if (counts[c] > 0) {
        EXPECT_NEAR(actual, sums[c * d + j] / counts[c], 2.e-5);
        non_half_centroid |= actual != float(half(actual));
      } else if (initialization == params::Array) {
        EXPECT_EQ(actual, initial[c * d + j]);
      }
    }
  }
  if (weighted) EXPECT_TRUE(non_half_centroid);

  // Predict on the same FP16 input against the fitted FP32 centroids. Chunked promotion
  // (batch_samples rows per chunk) must reproduce the reference labels, and must match the
  // FP32 predict on the promoted input, whose inertia uses the same assignment distances.
  rmm::device_uvector<IndexT> dl(rows, stream), dl32(rows, stream);
  float predict_inertia = 0, predict_inertia32 = 0;
  predict(handle,
          p,
          raft::make_device_matrix_view<const half, IndexT>(dx.data(), rows, d),
          sw,
          raft::make_device_matrix_view<const float, IndexT>(dc.data(), clusters, d),
          raft::make_device_vector_view<IndexT, IndexT>(dl.data(), rows),
          true,
          raft::make_host_scalar_view(&predict_inertia));
  std::vector<float> promoted(input.size());
  std::transform(input.begin(), input.end(), promoted.begin(), [](half v) { return float(v); });
  rmm::device_uvector<float> dx32(promoted.size(), stream);
  RAFT_CUDA_TRY(cudaMemcpyAsync(dx32.data(),
                                promoted.data(),
                                promoted.size() * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  predict(handle,
          p,
          raft::make_device_matrix_view<const float, IndexT>(dx32.data(), rows, d),
          sw,
          raft::make_device_matrix_view<const float, IndexT>(dc.data(), clusters, d),
          raft::make_device_vector_view<IndexT, IndexT>(dl32.data(), rows),
          true,
          raft::make_host_scalar_view(&predict_inertia32));
  std::vector<IndexT> labels(rows), labels32(rows);
  RAFT_CUDA_TRY(cudaMemcpyAsync(
    labels.data(), dl.data(), rows * sizeof(IndexT), cudaMemcpyDeviceToHost, stream.get()));
  RAFT_CUDA_TRY(cudaMemcpyAsync(
    labels32.data(), dl32.data(), rows * sizeof(IndexT), cudaMemcpyDeviceToHost, stream.get()));
  raft::resource::sync_stream(handle);
  EXPECT_EQ(labels, expected_labels);
  EXPECT_EQ(labels, labels32);
  EXPECT_NEAR(predict_inertia, predict_inertia32, std::max(1.e-4, predict_inertia32 * 1.e-5));
  // FP32 predict may use TF32 assignment distances, so its inertia is only approximate.
  EXPECT_NEAR(predict_inertia, cost, cost * 5.e-3);
}

TEST(KMeansFp16, Int32WeightedTailAndEmptyCluster)
{
  run_fp16_fit<int>(19, true, false, params::Array, 7, 2);
}
TEST(KMeansFp16, Int64WeightedAligned)
{
  run_fp16_fit<int64_t>(96, true, false, params::Array, 0, 0);
}
TEST(KMeansFp16, SquaredInertiaWithSqrtMetric)
{
  run_fp16_fit<int64_t>(8, false, true, params::Array, 5, 1);
}
TEST(KMeansFp16, RandomInitialization) { run_fp16_fit<int>(8, true, false, params::Random, 7, 2); }
TEST(KMeansFp16, KMeansPlusPlusInitialization)
{
  run_fp16_fit<int64_t>(8, true, false, params::KMeansPlusPlus, 7, 2);
}
TEST(KMeansFp16, RejectsInt32StorageOverflowBeforeReadingInput)
{
  raft::resources handle;
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<half> input(1, stream);
  rmm::device_uvector<float> centroids(4, stream);
  params p;
  p.n_clusters   = 2;
  p.init         = params::Array;
  float inertia  = 0;
  int iterations = 0;
  EXPECT_THROW(fit(handle,
                   p,
                   raft::make_device_matrix_view<const half, int>(
                     input.data(), std::numeric_limits<int>::max(), 2),
                   std::optional<raft::device_vector_view<const float, int>>{},
                   raft::make_device_matrix_view<float, int>(centroids.data(), 2, 2),
                   raft::make_host_scalar_view(&inertia),
                   raft::make_host_scalar_view(&iterations)),
               raft::logic_error);
}

TEST(KMeansFp16, PredictRejectsMismatchedCentroids)
{
  raft::resources handle;
  auto x       = raft::make_device_matrix<half, int>(handle, 4, 8);
  auto centers = raft::make_device_matrix<float, int>(handle, 2, 7);
  auto labels  = raft::make_device_vector<int, int>(handle, 4);
  params p;
  p.n_clusters = 2;
  float inertia{};
  EXPECT_THROW(predict(handle,
                       p,
                       raft::make_const_mdspan(x.view()),
                       std::optional<raft::device_vector_view<const float, int>>{},
                       raft::make_const_mdspan(centers.view()),
                       labels.view(),
                       false,
                       raft::make_host_scalar_view(&inertia)),
               raft::logic_error);
}

TEST(KMeansFp16, BalancedFitReportsInertia)
{
  raft::resources handle;
  auto stream            = raft::resource::get_cuda_stream(handle);
  constexpr int64_t rows = 3000, d = 13, clusters = 10;
  std::vector<half> input(rows * d);
  std::vector<float> promoted(rows * d);
  for (int64_t i = 0; i < rows; ++i) {
    for (int64_t j = 0; j < d; ++j) {
      input[i * d + j]    = half(float((i % clusters) * 4) + float((i * 7 + j * 3) % 11) * 0.1f);
      promoted[i * d + j] = float(input[i * d + j]);
    }
  }
  rmm::device_uvector<half> dx(input.size(), stream);
  rmm::device_uvector<float> dx32(promoted.size(), stream), dc(clusters * d, stream),
    dc32(clusters * d, stream);
  raft::copy(dx.data(), input.data(), input.size(), stream);
  raft::copy(dx32.data(), promoted.data(), promoted.size(), stream);

  balanced_params p;
  float inertia = 0, inertia32 = 0, cost = 0;
  fit(handle,
      p,
      raft::make_device_matrix_view<const half, int64_t>(dx.data(), rows, d),
      raft::make_device_matrix_view<float, int64_t>(dc.data(), clusters, d),
      raft::make_host_scalar_view(&inertia));
  fit(handle,
      p,
      raft::make_device_matrix_view<const float, int64_t>(dx32.data(), rows, d),
      raft::make_device_matrix_view<float, int64_t>(dc32.data(), clusters, d),
      raft::make_host_scalar_view(&inertia32));
  cluster_cost(handle,
               raft::make_device_matrix_view<const float, int64_t>(dx32.data(), rows, d),
               raft::make_device_matrix_view<const float, int64_t>(dc.data(), clusters, d),
               raft::make_host_scalar_view(&cost));
  std::vector<float> centroids(clusters * d), centroids32(clusters * d);
  raft::copy(centroids.data(), dc.data(), centroids.size(), stream);
  raft::copy(centroids32.data(), dc32.data(), centroids32.size(), stream);
  raft::resource::sync_stream(handle);

  EXPECT_GT(inertia, 0.f);
  EXPECT_NEAR(inertia, cost, cost * 1.e-5);
  EXPECT_NEAR(inertia, inertia32, inertia32 * 1.e-3);
  for (std::size_t i = 0; i < centroids.size(); ++i) {
    ASSERT_NEAR(centroids[i], centroids32[i], 1.e-2) << "centroid element " << i;
  }
}

TEST(KMeansFp16, RejectsAnnAssignment)
{
  raft::resources handle;
  auto x       = raft::make_device_matrix<half, int>(handle, 2, 8);
  auto centers = raft::make_device_matrix<float, int>(handle, 2, 8);
  params p;
  p.n_clusters             = 2;
  p.init                   = params::Array;
  p.use_ann_for_assignment = true;
  float inertia{};
  int iterations{};
  EXPECT_THROW(fit(handle,
                   p,
                   raft::make_const_mdspan(x.view()),
                   std::optional<raft::device_vector_view<const float, int>>{},
                   centers.view(),
                   raft::make_host_scalar_view(&inertia),
                   raft::make_host_scalar_view(&iterations)),
               raft::logic_error);
}
}  // namespace cuvs::cluster::kmeans
