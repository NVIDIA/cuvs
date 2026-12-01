/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "../../src/cluster/detail/kmeans_emeans.cuh"
#include "../../src/cluster/detail/kmeans_fp16_input.cuh"
#include "../../src/distance/top_1_nn.cuh"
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
  rmm::cuda_stream stream;
  raft::resources handle;
  raft::resource::set_cuda_stream(handle, stream.view());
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
  rmm::device_uvector<half> dx(input.size(), stream.view());
  rmm::device_uvector<float> dc(initial.size(), stream.view()), dw(rows, stream.view());
  RAFT_CUDA_TRY(cudaMemcpyAsync(
    dx.data(), input.data(), input.size() * sizeof(half), cudaMemcpyHostToDevice, stream.value()));
  RAFT_CUDA_TRY(cudaMemcpyAsync(dc.data(),
                                initial.data(),
                                initial.size() * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream.value()));
  RAFT_CUDA_TRY(cudaMemcpyAsync(dw.data(),
                                weights.data(),
                                weights.size() * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream.value()));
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
  RAFT_CUDA_TRY(cudaMemcpyAsync(result.data(),
                                dc.data(),
                                result.size() * sizeof(float),
                                cudaMemcpyDeviceToHost,
                                stream.value()));
  stream.synchronize();
  EXPECT_GE(iterations, 1);
  EXPECT_LE(iterations, p.max_iter);
  std::vector<double> sums(clusters * d), counts(clusters);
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
  rmm::cuda_stream stream;
  raft::resources handle;
  raft::resource::set_cuda_stream(handle, stream.view());
  rmm::device_uvector<half> input(1, stream.view());
  rmm::device_uvector<float> centroids(4, stream.view());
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

template <typename IndexT>
void run_fp16_emeans(int dimensions)
{
  // The moving decision boundary changes assignments between logical batches. Reusing the
  // initial centroid shadow would therefore fail even though the finalizer computes exact means.
  constexpr IndexT n = 13, k = 2;
  const IndexT d           = dimensions;
  const float positions[n] = {0, .25f, 2.5f, 5, 7.5f, 8, 4.25f, 3.75f, 1, 7, 2, 6, 4};
  std::vector<half> input(n * d);
  std::vector<float> initial(k * d), actual(k * d);
  for (IndexT row = 0; row < n; ++row) {
    std::fill_n(input.begin() + row * d, d, half(positions[row]));
  }
  std::fill_n(initial.begin(), d, 0.f);
  std::fill_n(initial.begin() + d, d, 8.f);
  rmm::cuda_stream stream;
  raft::resources handle;
  raft::resource::set_cuda_stream(handle, stream.view());
  auto x       = raft::make_device_matrix<half, IndexT>(handle, n, d);
  auto centers = raft::make_device_matrix<float, IndexT>(handle, k, d);
  // Availability depends on pointer alignment, not values. This allocation models the
  // implementation's aligned FP16 centroid shadow without inspecting its private storage.
  auto shadow = raft::make_device_matrix<half, IndexT>(handle, k, d);
  raft::update_device(x.data_handle(), input.data(), input.size(), stream.view());
  raft::update_device(centers.data_handle(), initial.data(), initial.size(), stream.view());
  params p;
  p.n_clusters = k;
  p.init       = params::Array;
  p.emeans.emplace();
  p.emeans->epochs           = 1.5;
  p.emeans->batch_size       = 5;
  p.emeans->alpha0           = .5;
  p.emeans->unused_threshold = 0;
  auto schedule              = detail::resolve_emeans(*p.emeans, n, d, k);
  std::vector<float> running{0, 8}, mass(k, 0x1p-16f), closing(k, 0);
  std::vector<int> closing_count(k, 0);
  uint64_t step = 0;
  std::mt19937 run_rng(0);
  const uint64_t run_seed = run_rng();
  std::vector<IndexT> order(n);
  for (size_t epoch = 0; epoch < schedule.epoch_rows.size(); ++epoch) {
    std::iota(order.begin(), order.end(), IndexT{0});
    std::mt19937 epoch_rng(static_cast<uint32_t>(run_seed * 1000003 + epoch));
    std::shuffle(order.begin(), order.end(), epoch_rng);
    for (IndexT offset = 0; offset < schedule.epoch_rows[epoch];) {
      const IndexT rows = std::min<IndexT>(5, schedule.epoch_rows[epoch] - offset);
      auto plan         = cuvs::distance::probe_top_1_nn(handle,
                                                 x.data_handle(),
                                                 shadow.data_handle(),
                                                 rows,
                                                 k,
                                                 d,
                                                 cuvs::distance::detail::Top1nnTuning{},
                                                 cuvs::distance::DistanceType::L2Expanded,
                                                 cuvs::distance::detail::Top1nnBackend::Auto);
      float represented[k];
      for (IndexT c = 0; c < k; ++c) {
        represented[c] = plan.available ? float(half(running[c])) : running[c];
      }
      float sums[k]{}, counts[k]{};
      for (IndexT row = offset; row < offset + rows; ++row) {
        float a         = positions[order[row]] - represented[0],
              b         = positions[order[row]] - represented[1];
        const int label = b * b < a * a ? 1 : 0;
        sums[label] += positions[order[row]];
        counts[label]++;
      }
      const float alpha = static_cast<float>(schedule.alpha(step++));
      for (IndexT c = 0; c < k; ++c) {
        const float incoming = alpha * counts[c], retained = (1 - alpha) * mass[c];
        mass[c] = retained + incoming;
        if (counts[c]) { running[c] += incoming / mass[c] * (sums[c] / counts[c] - running[c]); }
        if (epoch + 1 == schedule.epoch_rows.size()) {
          closing[c] += sums[c];
          closing_count[c] += static_cast<int>(counts[c]);
        }
      }
      offset += rows;
    }
  }
  for (IndexT c = 0; c < k; ++c) {
    if (closing_count[c]) { running[c] = closing[c] / closing_count[c]; }
  }
  float inertia{};
  IndexT iterations{};
  fit(handle,
      p,
      raft::make_const_mdspan(x.view()),
      std::optional<raft::device_vector_view<const float, IndexT>>{},
      centers.view(),
      raft::make_host_scalar_view(&inertia),
      raft::make_host_scalar_view(&iterations));
  raft::update_host(actual.data(), centers.data_handle(), actual.size(), stream.view());
  raft::resource::sync_stream(handle);
  EXPECT_EQ(iterations, 2);
  double expected_inertia = 0;
  for (auto position : positions) {
    double a = double(position) - running[0], b = double(position) - running[1];
    expected_inertia += std::min(a * a, b * b) * d;
  }
  EXPECT_NEAR(inertia, expected_inertia, std::max(1e-4, expected_inertia * 2e-5));
  for (IndexT c = 0; c < k; ++c) {
    for (IndexT col = 0; col < d; ++col) {
      EXPECT_NEAR(actual[c * d + col], running[c], 1e-6);
    }
  }
}

TEST(KMeansFp16, EMeansAlignedInt64) { run_fp16_emeans<int64_t>(96); }
TEST(KMeansFp16, EMeansRelaxedInt32) { run_fp16_emeans<int>(19); }

TEST(KMeansFp16, EMeansRevivalSurvivesRounding)
{
  rmm::cuda_stream stream;
  raft::resources handle;
  raft::resource::set_cuda_stream(handle, stream.view());
  auto centers   = raft::make_device_matrix<float, int>(handle, 2, 3);
  auto masses    = raft::make_device_vector<float, int>(handle, 2);
  auto donors    = raft::make_device_vector<int, int>(handle, 1);
  auto targets   = raft::make_device_vector<int, int>(handle, 1);
  auto unused    = raft::make_device_vector<int, int>(handle, 1);
  const int from = 0, to = 1, count = 1;
  raft::update_device(donors.data_handle(), &from, 1, stream.view());
  raft::update_device(targets.data_handle(), &to, 1, stream.view());
  raft::update_device(unused.data_handle(), &count, 1, stream.view());
  for (float value : {0.f, 1.f, -1.f}) {
    std::vector<float> input{value, value, value, -5.f, -5.f, -5.f}, mass{8, 0};
    raft::update_device(centers.data_handle(), input.data(), input.size(), stream.view());
    raft::update_device(masses.data_handle(), mass.data(), mass.size(), stream.view());
    raft::launch_kernel(handle,
                        1u,
                        256,
                        detail::emeans_split<float, int, half>,
                        centers.data_handle(),
                        masses.data_handle(),
                        donors.data_handle(),
                        targets.data_handle(),
                        unused.data_handle(),
                        2,
                        3);
    raft::update_host(input.data(), centers.data_handle(), input.size(), stream.view());
    raft::update_host(mass.data(), masses.data_handle(), mass.size(), stream.view());
    stream.synchronize();
    bool distinct = false;
    for (int j = 0; j < 3; ++j) {
      distinct |= float(half(input[j])) != float(half(input[3 + j]));
    }
    EXPECT_TRUE(distinct) << value;
    EXPECT_EQ(mass[0], 4);
    EXPECT_EQ(mass[1], 4);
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
