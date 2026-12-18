/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuvs/cluster/kmeans.hpp>
#include <raft/core/device_mdarray.hpp>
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
#include <string>
#include <vector>

namespace cuvs::cluster::kmeans {
namespace {

using cuvs::distance::DistanceType;

struct Fp16FitCase {
  int dims;
  bool weighted;
  DistanceType metric;
  params::InitMethod init;
  int batch_samples;
  int batch_centroids;
};

template <typename T, typename IndexT>
auto to_device(raft::resources const& handle, const std::vector<T>& host, IndexT rows, IndexT cols)
{
  auto out = raft::make_device_matrix<T, IndexT>(handle, rows, cols);
  raft::copy(out.data_handle(), host.data(), host.size(), raft::resource::get_cuda_stream(handle));
  return out;
}

/** Host reference in double: nearest fitted centroid of each row, and weighted totals. */
struct Fp16Reference {
  std::vector<int> labels;
  double cost = 0;                     // normalized-weight cost against the FP32 centroids
  std::vector<double> weighted_sums;   // per cluster and feature
  std::vector<double> cluster_weight;  // per cluster
};

template <typename IndexT>
Fp16Reference host_reference(const std::vector<float>& x,
                             const std::vector<float>& weights,
                             const std::vector<float>& centroids,
                             IndexT rows,
                             IndexT d,
                             IndexT clusters)
{
  auto sq_distance = [&](IndexT i, IndexT c) {
    double sum = 0;
    for (IndexT j = 0; j < d; ++j) {
      const double delta = x[i * d + j] - centroids[c * d + j];
      sum += delta * delta;
    }
    return sum;
  };
  Fp16Reference ref;
  ref.labels.resize(rows);
  ref.weighted_sums.assign(clusters * d, 0);
  ref.cluster_weight.assign(clusters, 0);
  double weight_sum = 0;
  for (auto w : weights)
    weight_sum += w;
  for (IndexT i = 0; i < rows; ++i) {
    double best     = std::numeric_limits<double>::infinity();
    IndexT selected = 0;
    for (IndexT c = 0; c < clusters; ++c) {
      const double distance = sq_distance(i, c);
      if (distance < best) {
        best     = distance;
        selected = c;
      }
    }
    ref.labels[i] = selected;
    ref.cluster_weight[selected] += weights[i];
    ref.cost += weights[i] * best * rows / weight_sum;
    for (IndexT j = 0; j < d; ++j)
      ref.weighted_sums[selected * d + j] += weights[i] * x[i * d + j];
  }
  return ref;
}

}  // namespace

template <typename IndexT>
void run_fp16_fit(const Fp16FitCase& test)
{
  raft::resources handle;
  auto stream           = raft::resource::get_cuda_stream(handle);
  constexpr IndexT rows = 30;
  const IndexT d        = test.dims;
  // Array init adds a 4th centroid far from the data, which must stay empty.
  const IndexT clusters    = test.init == params::Array ? 4 : 3;
  constexpr float far_away = 10000.f;

  // 3 well-separated groups of 10 FP16 rows (32 apart), their exact FP32 copy, and cyclic weights.
  std::vector<half> input(rows * d);
  std::vector<float> promoted(rows * d), weights(rows, 1.f), initial(clusters * d);
  for (IndexT i = 0; i < rows; ++i) {
    if (test.weighted) weights[i] = 1.f + float(i % 4) * .25f;
    for (IndexT j = 0; j < d; ++j) {
      input[i * d + j]    = half(float(i / 10) * 32 + float(i % 10) * .125f + float(j) * .03125f);
      promoted[i * d + j] = float(input[i * d + j]);
    }
  }
  // Initial centroids for Array init: the first row of each group, plus the far-away 4th one.
  for (IndexT c = 0; c < clusters; ++c) {
    for (IndexT j = 0; j < d; ++j) {
      initial[c * d + j] = c == 3 ? far_away : promoted[c * 10 * d + j];
    }
  }

  auto d_input     = to_device(handle, input, rows, d);
  auto d_input32   = to_device(handle, promoted, rows, d);
  auto d_weights   = to_device(handle, weights, rows, IndexT{1});
  auto d_centroids = to_device(handle, initial, clusters, d);
  std::optional<raft::device_vector_view<const float, IndexT>> sample_weight;
  if (test.weighted) {
    sample_weight =
      raft::make_device_vector_view<const float, IndexT>(d_weights.data_handle(), rows);
  }

  params p;
  p.n_clusters      = clusters;
  p.init            = test.init;
  p.max_iter        = 10;
  p.n_init          = 1;
  p.batch_samples   = test.batch_samples;
  p.batch_centroids = test.batch_centroids;
  p.tol             = std::numeric_limits<float>::min();  // never stop early on tolerance
  p.metric          = test.metric;

  // Fit, then check the inertia and centroids against the host reference.
  float inertia;
  IndexT iterations;
  fit(handle,
      p,
      raft::make_const_mdspan(d_input.view()),
      sample_weight,
      d_centroids.view(),
      raft::make_host_scalar_view(&inertia),
      raft::make_host_scalar_view(&iterations));
  std::vector<float> fitted(clusters * d);
  raft::copy(fitted.data(), d_centroids.data_handle(), fitted.size(), stream);
  raft::resource::sync_stream(handle);
  EXPECT_GE(iterations, 1);
  EXPECT_LE(iterations, p.max_iter);

  // verify inertia
  const auto ref = host_reference(promoted, weights, fitted, rows, d, clusters);
  EXPECT_NEAR(inertia, ref.cost, std::max(1.e-4, ref.cost * 2.e-5));

  // verify centroids
  bool has_non_fp16_value = false;
  for (IndexT c = 0; c < clusters; ++c) {
    for (IndexT j = 0; j < d; ++j) {
      const float actual = fitted[c * d + j];
      ASSERT_TRUE(std::isfinite(actual));
      if (ref.cluster_weight[c] > 0) {
        EXPECT_NEAR(actual, ref.weighted_sums[c * d + j] / ref.cluster_weight[c], 2.e-5);
        has_non_fp16_value |= actual != float(half(actual));
      } else if (test.init == params::Array) {
        EXPECT_EQ(actual, initial[c * d + j]);
      }
    }
  }
  if (test.weighted) EXPECT_TRUE(has_non_fp16_value);

  // Predict the FP16 input and its FP32 promotion against the fitted centroids.
  const auto fitted_view = raft::make_const_mdspan(d_centroids.view());
  auto predict_inertia   = [&](auto x, auto labels) {
    float result = 0;
    predict(
      handle, p, x, sample_weight, fitted_view, labels, true, raft::make_host_scalar_view(&result));
    return result;
  };
  auto d_labels   = raft::make_device_vector<int, IndexT>(handle, rows);
  auto d_labels32 = raft::make_device_vector<IndexT, IndexT>(handle, rows);
  const float fp16_inertia =
    predict_inertia(raft::make_const_mdspan(d_input.view()), d_labels.view());
  const float fp32_inertia =
    predict_inertia(raft::make_const_mdspan(d_input32.view()), d_labels32.view());
  std::vector<int> labels(rows);
  raft::copy(labels.data(), d_labels.data_handle(), rows, stream);
  raft::resource::sync_stream(handle);
  EXPECT_EQ(labels, ref.labels);

  // FP16 predict inertia must match one of, depending on the backend:
  // - Native FP16: matches the true cost (3% covers the FP32 rounding of fast, expanded L2);
  // - Non-native FP32: matches the FP32 predict on the promoted input
  struct Expected {
    const char* name;
    double value;
    double rel_tol;
  };
  const Expected expected[] = {{"FP32-centroid cost", ref.cost, 3.e-2},
                               {"FP32 predict inertia", fp32_inertia, 1.e-3}};
  const bool matches  = std::any_of(std::begin(expected), std::end(expected), [&](const auto& e) {
    return std::abs(fp16_inertia - e.value) <= e.value * e.rel_tol;
  });
  std::string message = "predict inertia " + std::to_string(fp16_inertia);
  for (const auto& e : expected)
    message += std::string(", ") + e.name + " " + std::to_string(e.value);
  EXPECT_TRUE(matches) << message;
}

TEST(KMeansFp16, Int32WeightedTailAndEmptyCluster)
{
  run_fp16_fit<int>({.dims            = 19,
                     .weighted        = true,
                     .metric          = DistanceType::L2Expanded,
                     .init            = params::Array,
                     .batch_samples   = 7,
                     .batch_centroids = 2});
}
TEST(KMeansFp16, Int64WeightedAligned)
{
  run_fp16_fit<int64_t>({.dims            = 96,
                         .weighted        = true,
                         .metric          = DistanceType::L2Expanded,
                         .init            = params::Array,
                         .batch_samples   = 0,
                         .batch_centroids = 0});
}
TEST(KMeansFp16, SquaredInertiaWithSqrtMetric)
{
  run_fp16_fit<int64_t>({.dims            = 8,
                         .weighted        = false,
                         .metric          = DistanceType::L2SqrtExpanded,
                         .init            = params::Array,
                         .batch_samples   = 5,
                         .batch_centroids = 1});
}
TEST(KMeansFp16, RandomInitialization)
{
  run_fp16_fit<int>({.dims            = 8,
                     .weighted        = true,
                     .metric          = DistanceType::L2Expanded,
                     .init            = params::Random,
                     .batch_samples   = 7,
                     .batch_centroids = 2});
}
TEST(KMeansFp16, KMeansPlusPlusInitialization)
{
  run_fp16_fit<int64_t>({.dims            = 8,
                         .weighted        = true,
                         .metric          = DistanceType::L2Expanded,
                         .init            = params::KMeansPlusPlus,
                         .batch_samples   = 7,
                         .batch_centroids = 2});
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

TEST(KMeansFp16, RejectsCentroidsOutsideFp16Range)
{
  raft::resources handle;
  auto stream        = raft::resource::get_cuda_stream(handle);
  constexpr int rows = 8, d = 4, clusters = 2;
  std::vector<half> input(rows * d, half(1.f));
  // One centroid value beyond the largest finite FP16 value (65504).
  std::vector<float> centers(clusters * d, 1.f);
  centers[5] = 7.e4f;
  rmm::device_uvector<half> dx(input.size(), stream);
  rmm::device_uvector<float> dc(centers.size(), stream);
  rmm::device_uvector<int> labels(rows, stream);
  raft::copy(dx.data(), input.data(), input.size(), stream);
  raft::copy(dc.data(), centers.data(), centers.size(), stream);

  const auto x = raft::make_device_matrix_view<const half, int>(dx.data(), rows, d);
  const auto c = raft::make_device_matrix_view<const float, int>(dc.data(), clusters, d);
  params p;
  p.n_clusters   = clusters;
  p.init         = params::Array;
  float inertia  = 0;
  int iterations = 0;
  EXPECT_THROW(fit(handle,
                   p,
                   x,
                   std::nullopt,
                   raft::make_device_matrix_view<float, int>(dc.data(), clusters, d),
                   raft::make_host_scalar_view(&inertia),
                   raft::make_host_scalar_view(&iterations)),
               raft::logic_error);
  EXPECT_THROW(predict(handle,
                       p,
                       x,
                       std::nullopt,
                       c,
                       raft::make_device_vector_view<int, int>(labels.data(), rows),
                       false,
                       raft::make_host_scalar_view(&inertia)),
               raft::logic_error);
  EXPECT_THROW(cluster_cost(handle, x, c, raft::make_host_scalar_view(&inertia)),
               raft::logic_error);
}

// cluster_cost must measure against the FP32 centroids even when the native FP16 kernel exists
template <typename IndexT>
void expect_cost_uses_fp32_centroids()
{
  raft::resources handle;
  constexpr IndexT rows = 100, d = 32, clusters = 8;
  std::vector<half> input(rows * d);
  // 2049: FP32, FP16 will round it to 2048 or 2050.
  const std::vector<float> centers(clusters * d, 2049.f);
  for (IndexT i = 0; i < rows; ++i) {
    // rows 0–49 are all 2048 (2049 - 1) and rows 50–99 are all 2050 (2049 + 1)
    std::fill_n(input.begin() + i * d, d, half(i < rows / 2 ? 2048.f : 2050.f));
  }
  const auto x = to_device(handle, input, rows, d);
  const auto c = to_device(handle, centers, clusters, d);

  float cost = 0;
  cluster_cost(handle,
               raft::make_const_mdspan(x.view()),
               raft::make_const_mdspan(c.view()),
               raft::make_host_scalar_view(&cost));
  // Expect centroids not rounded to FP16. So cost = rows * d * 1, not rows/2 * d * 2^2.
  EXPECT_FLOAT_EQ(cost, rows * d * 1);
}

TEST(KMeansFp16, ClusterCostUsesFp32CentroidsInt32) { expect_cost_uses_fp32_centroids<int>(); }

TEST(KMeansFp16, ClusterCostUsesFp32CentroidsInt64) { expect_cost_uses_fp32_centroids<int64_t>(); }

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
                       std::nullopt,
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
  float inertia = 0, inertia32 = 0, cost = 0, cost16 = 0;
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
  cluster_cost(handle,
               raft::make_device_matrix_view<const half, int64_t>(dx.data(), rows, d),
               raft::make_device_matrix_view<const float, int64_t>(dc.data(), clusters, d),
               raft::make_host_scalar_view(&cost16));
  std::vector<float> centroids(clusters * d), centroids32(clusters * d);
  raft::copy(centroids.data(), dc.data(), centroids.size(), stream);
  raft::copy(centroids32.data(), dc32.data(), centroids32.size(), stream);
  raft::resource::sync_stream(handle);

  EXPECT_GT(inertia, 0.f);
  EXPECT_NEAR(inertia, cost16, cost16 * 1.e-6);
  EXPECT_NEAR(inertia, cost, cost * 1.e-3);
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
