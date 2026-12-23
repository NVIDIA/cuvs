/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuvs/cluster/kmeans.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>

namespace cuvs::cluster::kmeans {

// Fits three well separated groups of byte rows and checks the result against a host reference:
// every centroid is the weighted mean of its rows (rounded to FP16 for FP16 centroids), and the
// inertia is that of the returned centroids.
template <typename InputT, typename CentroidT>
void run_byte_fit(int dimensions,
                  bool weighted,
                  bool sqrt_metric,
                  params::InitMethod initialization,
                  int sample_tile)
{
  constexpr int64_t rows = 30;
  const int64_t clusters = initialization == params::Array ? 4 : 3;
  const int64_t d        = dimensions;
  const int shift        = std::is_same_v<InputT, uint8_t> ? 100 : -40;
  rmm::cuda_stream stream;
  raft::resources handle;
  raft::resource::set_cuda_stream(handle, stream);
  std::vector<InputT> input(rows * d);
  std::vector<float> weights(rows, 1.f);
  std::vector<CentroidT> initial(clusters * d), result(clusters * d);
  for (int64_t i = 0; i < rows; ++i) {
    if (weighted) weights[i] = 1.f + float(i % 4) * .25f;
    for (int64_t j = 0; j < d; ++j)
      input[i * d + j] = static_cast<InputT>(shift + (i / 10) * 40 + (i % 10) + (j % 5));
  }
  for (int64_t c = 0; c < clusters; ++c)
    for (int64_t j = 0; j < d; ++j)
      initial[c * d + j] = static_cast<CentroidT>(c == 3 ? 1000.f : float(input[c * 10 * d + j]));
  rmm::device_uvector<InputT> dx(input.size(), stream);
  rmm::device_uvector<CentroidT> dc(initial.size(), stream);
  rmm::device_uvector<float> dw(rows, stream);
  raft::copy(dx.data(), input.data(), input.size(), stream);
  raft::copy(dc.data(), initial.data(), initial.size(), stream);
  raft::copy(dw.data(), weights.data(), weights.size(), stream);
  params p;
  p.n_clusters    = clusters;
  p.init          = initialization;
  p.max_iter      = 10;
  p.n_init        = 1;
  p.batch_samples = sample_tile;
  p.tol           = std::numeric_limits<float>::min();
  p.metric        = sqrt_metric ? cuvs::distance::DistanceType::L2SqrtExpanded
                                : cuvs::distance::DistanceType::L2Expanded;
  std::optional<raft::device_vector_view<const float, int64_t>> sw = std::nullopt;
  if (weighted) sw = raft::make_device_vector_view<const float, int64_t>(dw.data(), rows);
  float inertia;
  int64_t iterations;
  fit(handle,
      p,
      raft::make_device_matrix_view<const InputT, int64_t>(dx.data(), rows, d),
      sw,
      raft::make_device_matrix_view<CentroidT, int64_t>(dc.data(), clusters, d),
      raft::make_host_scalar_view(&inertia),
      raft::make_host_scalar_view(&iterations));
  raft::copy(result.data(), dc.data(), result.size(), stream);
  stream.synchronize();
  EXPECT_GE(iterations, 1);
  EXPECT_LE(iterations, p.max_iter);
  std::vector<double> sums(clusters * d), counts(clusters);
  double cost = 0, weight_sum = 0;
  for (auto w : weights)
    weight_sum += w;
  for (int64_t i = 0; i < rows; ++i) {
    double best      = std::numeric_limits<double>::infinity();
    int64_t selected = 0;
    for (int64_t c = 0; c < clusters; ++c) {
      double distance = 0;
      for (int64_t j = 0; j < d; ++j) {
        const double delta = double(input[i * d + j]) - float(result[c * d + j]);
        distance += delta * delta;
      }
      if (distance < best) {
        best     = distance;
        selected = c;
      }
    }
    counts[selected] += weights[i];
    cost += weights[i] * best * rows / weight_sum;
    for (int64_t j = 0; j < d; ++j)
      sums[selected * d + j] += weights[i] * double(input[i * d + j]);
  }
  EXPECT_NEAR(inertia, cost, std::max(1.e-4, cost * 2.e-5));
  // The means are accumulated in FP32 (a few FP32 ulps); FP16 centroids are those means rounded
  // to nearest, within half an FP16 ulp more.
  constexpr double rounding = std::is_same_v<CentroidT, half> ? 1. / 2048 + 1.e-6 : 1.e-6;
  for (int64_t c = 0; c < clusters; ++c) {
    for (int64_t j = 0; j < d; ++j) {
      const float actual = float(result[c * d + j]);
      ASSERT_TRUE(std::isfinite(actual));
      if (counts[c] > 0) {
        const double mean = sums[c * d + j] / counts[c];
        EXPECT_NEAR(actual, mean, 2.e-5 + std::abs(mean) * rounding);
      } else if (initialization == params::Array) {
        EXPECT_EQ(actual, float(initial[c * d + j]));
      }
    }
  }
}

TEST(KMeansByte, Int8WeightedTailAndEmptyCluster)
{
  run_byte_fit<int8_t, float>(19, true, false, params::Array, 7);
}
TEST(KMeansByte, Int8Fp16WeightedTailAndEmptyCluster)
{
  run_byte_fit<int8_t, half>(19, true, false, params::Array, 7);
}
TEST(KMeansByte, Uint8WeightedAligned)
{
  run_byte_fit<uint8_t, float>(96, true, false, params::Array, 0);
}
TEST(KMeansByte, Uint8Fp16WeightedAligned)
{
  run_byte_fit<uint8_t, half>(96, true, false, params::Array, 0);
}
TEST(KMeansByte, Int8Fp16SquaredInertiaWithSqrtMetric)
{
  run_byte_fit<int8_t, half>(8, false, true, params::Array, 5);
}
TEST(KMeansByte, Uint8RandomInitialization)
{
  run_byte_fit<uint8_t, float>(8, true, false, params::Random, 7);
}
TEST(KMeansByte, Int8Fp16KMeansPlusPlusInitialization)
{
  run_byte_fit<int8_t, half>(8, true, false, params::KMeansPlusPlus, 7);
}

TEST(KMeansByte, RejectsAnnAssignment)
{
  raft::resources handle;
  auto x       = raft::make_device_matrix<int8_t, int64_t>(handle, 2, 8);
  auto centers = raft::make_device_matrix<half, int64_t>(handle, 2, 8);
  params p;
  p.n_clusters             = 2;
  p.init                   = params::Array;
  p.use_ann_for_assignment = true;
  float inertia{};
  int64_t iterations{};
  EXPECT_THROW(fit(handle,
                   p,
                   raft::make_const_mdspan(x.view()),
                   std::optional<raft::device_vector_view<const float, int64_t>>{},
                   centers.view(),
                   raft::make_host_scalar_view(&inertia),
                   raft::make_host_scalar_view(&iterations)),
               raft::logic_error);
}
}  // namespace cuvs::cluster::kmeans
