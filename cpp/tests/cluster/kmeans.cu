/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../src/cluster/detail/kmeans.cuh"
#include "../../src/cluster/detail/kmeans_batch_loader.cuh"
#include "../test_utils.cuh"
#include "kmeans_test_blobs.cuh"

#include <cuvs/cluster/kmeans.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng.cuh>
#include <raft/stats/adjusted_rand_index.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace cuvs {

template <typename T>
class KmeansTransformTest : public ::testing::Test {};

using KmeansTransformTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(KmeansTransformTest, KmeansTransformTypes);

TYPED_TEST(KmeansTransformTest, DistancesAndBatching)
{
  using T                  = TypeParam;
  constexpr int n_samples  = 5;
  constexpr int n_clusters = 3;
  constexpr int n_features = 100;
  raft::resources handle;
  auto stream = raft::resource::get_cuda_stream(handle);
  std::vector<T> centers(n_clusters * n_features);
  std::vector<T> samples(n_samples * n_features);
  // Duplicate centers also exercise exact zero distances off the diagonal.
  for (int center = 0; center < n_clusters; ++center) {
    for (int col = 0; col < n_features; ++col) {
      centers[center * n_features + col] = T(center == 2 ? 300 : 100) + T(col) / T{10};
    }
  }
  auto X         = raft::make_device_matrix<T, int>(handle, n_samples, n_features);
  auto C         = raft::make_device_matrix<T, int>(handle, n_clusters, n_features);
  auto distances = raft::make_device_matrix<T, int>(handle, n_samples, n_clusters);
  raft::update_device(C.data_handle(), centers.data(), centers.size(), stream);

  for (auto metric : {distance::DistanceType::L2Expanded,
                      distance::DistanceType::L2SqrtExpanded,
                      distance::DistanceType::L2Unexpanded,
                      distance::DistanceType::L2SqrtUnexpanded}) {
    bool unexpanded = metric == distance::DistanceType::L2Unexpanded ||
                      metric == distance::DistanceType::L2SqrtUnexpanded;
    // Keep a well-separated smoke case for expanded metrics. Unexpanded metrics
    // must also handle copied centers and small, nonzero distances accurately.
    for (int row = 0; row < n_samples; ++row) {
      auto offset = row < n_clusters ? T{0} : std::sqrt(std::numeric_limits<T>::epsilon());
      for (int col = 0; col < n_features; ++col) {
        samples[row * n_features + col] =
          unexpanded ? centers[((row + 1) % n_clusters) * n_features + col] + offset : T(row - col);
      }
    }
    raft::update_device(X.data_handle(), samples.data(), samples.size(), stream);
    // Five rows leave a partial final batch when batch_samples is two.
    for (int batch_samples : {2, 32768}) {
      SCOPED_TRACE(::testing::Message()
                   << "metric=" << static_cast<int>(metric) << " batch=" << batch_samples);
      cluster::kmeans::params params;
      params.n_clusters    = n_clusters;
      params.metric        = metric;
      params.batch_samples = batch_samples;
      cluster::kmeans::transform(handle,
                                 params,
                                 raft::make_const_mdspan(X.view()),
                                 raft::make_const_mdspan(C.view()),
                                 distances.view());
      std::vector<T> actual(distances.size());
      raft::update_host(actual.data(), distances.data_handle(), actual.size(), stream);
      raft::resource::sync_stream(handle);
      for (int row = 0; row < n_samples; ++row) {
        for (int center = 0; center < n_clusters; ++center) {
          long double expected = 0;
          for (int col = 0; col < n_features; ++col) {
            auto delta = static_cast<long double>(samples[row * n_features + col]) -
                         static_cast<long double>(centers[center * n_features + col]);
            expected += delta * delta;
          }
          if (metric == distance::DistanceType::L2SqrtExpanded ||
              metric == distance::DistanceType::L2SqrtUnexpanded) {
            expected = std::sqrt(expected);
          }
          auto value = actual[row * n_clusters + center];
          if (expected == 0) {
            EXPECT_EQ(value, T{0}) << "row=" << row << " center=" << center;
          } else {
            auto tolerance = expected * (n_features + 2) * std::numeric_limits<T>::epsilon();
            EXPECT_NEAR(value, expected, tolerance) << "row=" << row << " center=" << center;
          }
        }
      }
    }
  }
}

template <typename T>
class KmeansScalableSeedingTest : public ::testing::Test {};

TYPED_TEST_SUITE(KmeansScalableSeedingTest, KmeansTransformTypes);

// k-means|| weights each candidate by the number of samples closest to it, so the single seed must
// be the dense point: neither one of the outliers nor an average of the candidates.
TYPED_TEST(KmeansScalableSeedingTest, PicksDenseCandidate)
{
  using T                  = TypeParam;
  constexpr int n_dense    = 10000;
  constexpr int n_outliers = 4;
  constexpr int n_samples  = n_dense + n_outliers;
  constexpr int n_features = 2;
  raft::resources handle;
  auto stream = raft::resource::get_cuda_stream(handle);

  // n_dense copies of the origin, then outliers at (100, 100), (200, 100), ...
  std::vector<T> h_X(n_samples * n_features, T{0});
  for (int i = 0; i < n_outliers; ++i) {
    h_X[(n_dense + i) * n_features]     = T(100 * (i + 1));
    h_X[(n_dense + i) * n_features + 1] = T{100};
  }
  auto X        = raft::make_device_matrix<T, int>(handle, n_samples, n_features);
  auto centroid = raft::make_device_matrix<T, int>(handle, 1, n_features);
  raft::update_device(X.data_handle(), h_X.data(), h_X.size(), stream);

  for (uint64_t seed : {0, 1, 2}) {
    SCOPED_TRACE(::testing::Message() << "seed=" << seed);
    cluster::kmeans::params params;
    params.n_clusters = 1;
    params.init       = cluster::kmeans::params::KMeansPlusPlus;
    // Large enough to sample every outlier as a candidate
    params.oversampling_factor = 100;
    // Without Lloyd iterations, fit returns the seeds
    params.max_iter       = 0;
    params.rng_state.seed = seed;

    T inertia  = 0;
    int n_iter = 0;
    cluster::kmeans::fit(handle,
                         params,
                         raft::make_const_mdspan(X.view()),
                         std::optional<raft::device_vector_view<const T, int>>{std::nullopt},
                         centroid.view(),
                         raft::make_host_scalar_view(&inertia),
                         raft::make_host_scalar_view(&n_iter));

    std::vector<T> h_centroid(n_features);
    raft::update_host(h_centroid.data(), centroid.data_handle(), n_features, stream);
    raft::resource::sync_stream(handle);
    EXPECT_EQ(h_centroid[0], T{0});
    EXPECT_EQ(h_centroid[1], T{0});
  }
}

template <typename T>
struct KmeansInputs {
  int n_row;
  int n_col;
  int n_clusters;
  T tol;
  bool weighted;
  bool use_ann = false;  // CAGRA ANN nearest-centroid assignment (float data only)
};

// template <typename DataT, typename IndexT>
// void run_cluster_cost(const raft::resources& handle,
//                       raft::device_vector_view<DataT, IndexT> minClusterDistance,
//                       rmm::device_uvector<char>& workspace,
//                       raft::device_scalar_view<DataT> clusterCost)
//{
//   cuvs::cluster::kmeans::cluster_cost(
//     handle, minClusterDistance, workspace, clusterCost, raft::add_op{});
// }

template <typename T>
class KmeansTest : public ::testing::TestWithParam<KmeansInputs<T>> {
 protected:
  KmeansTest()
    : d_labels(0, raft::resource::get_cuda_stream(handle)),
      d_labels_ref(0, raft::resource::get_cuda_stream(handle)),
      d_centroids(0, raft::resource::get_cuda_stream(handle)),
      d_sample_weight(0, raft::resource::get_cuda_stream(handle))
  {
  }

  //  void apiTest()
  //  {
  //    testparams = ::testing::TestWithParam<KmeansInputs<T>>::GetParam();
  //
  //    auto stream                = raft::resource::get_cuda_stream(handle);
  //    int n_samples              = testparams.n_row;
  //    int n_features             = testparams.n_col;
  //    params.n_clusters          = testparams.n_clusters;
  //    params.tol                 = testparams.tol;
  //    params.n_init              = 1;
  //    params.rng_state.seed      = 1;
  //    params.oversampling_factor = 0;
  //
  //    raft::random::RngState rng(params.rng_state.seed, params.rng_state.type);
  //
  //    auto X      = raft::make_device_matrix<T, int>(handle, n_samples, n_features);
  //    auto labels = raft::make_device_vector<int, int>(handle, n_samples);
  //
  //    raft::random::make_blobs<T, int>(X.data_handle(),
  //                                     labels.data_handle(),
  //                                     n_samples,
  //                                     n_features,
  //                                     params.n_clusters,
  //                                     stream,
  //                                     true,
  //                                     nullptr,
  //                                     nullptr,
  //                                     T(1.0),
  //                                     false,
  //                                     (T)-10.0f,
  //                                     (T)10.0f,
  //                                     (uint64_t)1234);
  //    d_labels.resize(n_samples, stream);
  //    d_labels_ref.resize(n_samples, stream);
  //    d_centroids.resize(params.n_clusters * n_features, stream);
  //    raft::copy(d_labels_ref.data(), labels.data_handle(), n_samples, stream);
  //    rmm::device_uvector<T> d_sample_weight(n_samples, stream);
  //    thrust::fill(
  //      thrust::cuda::par.on(stream), d_sample_weight.data(), d_sample_weight.data() + n_samples,
  //      1);
  //    auto weight_view =
  //      raft::make_device_vector_view<const T, int>(d_sample_weight.data(), n_samples);
  //
  //    T inertia  = 0;
  //    int n_iter = 0;
  //    rmm::device_uvector<char> workspace(0, stream);
  //    rmm::device_uvector<T> L2NormBuf_OR_DistBuf(0, stream);
  //    rmm::device_uvector<T> inRankCp(0, stream);
  //    auto X_view = raft::make_const_mdspan(X.view());
  //    auto centroids_view =
  //      raft::make_device_matrix_view<T, int>(d_centroids.data(), params.n_clusters, n_features);
  //    auto miniX = raft::make_device_matrix<T, int>(handle, n_samples / 4, n_features);
  //
  //    // Initialize kmeans on a portion of X
  //    raft::cluster::kmeans::shuffle_and_gather(
  //      handle,
  //      X_view,
  //      raft::make_device_matrix_view<T, int>(miniX.data_handle(), miniX.extent(0),
  //      miniX.extent(1)), miniX.extent(0), params.rng_state.seed);
  //
  //    raft::cluster::kmeans::init_plus_plus(
  //      handle, params, raft::make_const_mdspan(miniX.view()), centroids_view, workspace);
  //
  //    auto minClusterDistance = raft::make_device_vector<T, int>(handle, n_samples);
  //    auto minClusterAndDistance =
  //      raft::make_device_vector<raft::KeyValuePair<int, T>, int>(handle, n_samples);
  //    auto L2NormX           = raft::make_device_vector<T, int>(handle, n_samples);
  //    auto clusterCostBefore = raft::make_device_scalar<T>(handle, 0);
  //    auto clusterCostAfter  = raft::make_device_scalar<T>(handle, 0);
  //
  //    raft::linalg::rowNorm(L2NormX.data_handle(),
  //                          X.data_handle(),
  //                          X.extent(1),
  //                          X.extent(0),
  //                          raft::linalg::L2Norm,
  //                          true,
  //                          stream);
  //
  //    raft::cluster::kmeans::min_cluster_distance(handle,
  //                                                X_view,
  //                                                centroids_view,
  //                                                minClusterDistance.view(),
  //                                                L2NormX.view(),
  //                                                L2NormBuf_OR_DistBuf,
  //                                                params.metric,
  //                                                params.batch_samples,
  //                                                params.batch_centroids,
  //                                                workspace);
  //
  //    run_cluster_cost(handle, minClusterDistance.view(), workspace, clusterCostBefore.view());
  //
  //    // Run a fit of kmeans
  //    raft::cluster::kmeans::fit_main(handle,
  //                                    params,
  //                                    X_view,
  //                                    weight_view,
  //                                    centroids_view,
  //                                    raft::make_host_scalar_view(&inertia),
  //                                    raft::make_host_scalar_view(&n_iter),
  //                                    workspace);
  //
  //    // Check that the cluster cost decreased
  //    raft::cluster::kmeans::min_cluster_distance(handle,
  //                                                X_view,
  //                                                centroids_view,
  //                                                minClusterDistance.view(),
  //                                                L2NormX.view(),
  //                                                L2NormBuf_OR_DistBuf,
  //                                                params.metric,
  //                                                params.batch_samples,
  //                                                params.batch_centroids,
  //                                                workspace);
  //
  //    run_cluster_cost(handle, minClusterDistance.view(), workspace, clusterCostAfter.view());
  //    T h_clusterCostBefore = T(0);
  //    T h_clusterCostAfter  = T(0);
  //    raft::update_host(&h_clusterCostBefore, clusterCostBefore.data_handle(), 1, stream);
  //    raft::update_host(&h_clusterCostAfter, clusterCostAfter.data_handle(), 1, stream);
  //    ASSERT_TRUE(h_clusterCostAfter < h_clusterCostBefore);
  //
  //    // Count samples in clusters using 2 methods and compare them
  //    // Fill minClusterAndDistance
  //    raft::cluster::kmeans::min_cluster_and_distance(
  //      handle,
  //      X_view,
  //      raft::make_device_matrix_view<const T, int>(
  //        d_centroids.data(), params.n_clusters, n_features),
  //      minClusterAndDistance.view(),
  //      L2NormX.view(),
  //      L2NormBuf_OR_DistBuf,
  //      params.metric,
  //      params.batch_samples,
  //      params.batch_centroids,
  //      workspace);
  //    raft::cluster::kmeans::KeyValueIndexOp<int, T> conversion_op;
  //    thrust::transform_iterator<raft::cluster::kmeans::KeyValueIndexOp<int, T>,
  //                               raft::KeyValuePair<int, T>*>
  //      itr(minClusterAndDistance.data_handle(), conversion_op);
  //
  //    auto sampleCountInCluster = raft::make_device_vector<T, int>(handle, params.n_clusters);
  //    auto weigthInCluster      = raft::make_device_vector<T, int>(handle, params.n_clusters);
  //    auto newCentroids = raft::make_device_matrix<T, int>(handle, params.n_clusters, n_features);
  //    raft::cluster::kmeans::update_centroids(handle,
  //                                            X_view,
  //                                            weight_view,
  //                                            raft::make_device_matrix_view<const T, int>(
  //                                              d_centroids.data(), params.n_clusters,
  //                                              n_features),
  //                                            itr,
  //                                            weigthInCluster.view(),
  //                                            newCentroids.view());
  //    raft::cluster::kmeans::count_samples_in_cluster(handle,
  //                                                    params,
  //                                                    X_view,
  //                                                    L2NormX.view(),
  //                                                    newCentroids.view(),
  //                                                    workspace,
  //                                                    sampleCountInCluster.view());
  //
  //    ASSERT_TRUE(devArrMatch(sampleCountInCluster.data_handle(),
  //                            weigthInCluster.data_handle(),
  //                            params.n_clusters,
  //                            CompareApprox<T>(params.tol)));
  //  }

  void basicTest()
  {
    testparams = ::testing::TestWithParam<KmeansInputs<T>>::GetParam();

    int n_samples                 = testparams.n_row;
    int n_features                = testparams.n_col;
    params.n_clusters             = testparams.n_clusters;
    params.tol                    = testparams.tol;
    params.use_ann_for_assignment = testparams.use_ann;
    params.n_init                 = 5;
    params.rng_state.seed         = 1;
    params.oversampling_factor    = 0;

    auto stream = raft::resource::get_cuda_stream(handle);
    auto bi     = make_kmeans_blob_inputs<T>(
      handle, n_samples, n_features, params.n_clusters, /* with_host_mirror */ false);

    d_labels.resize(n_samples, stream);
    d_labels_ref.resize(n_samples, stream);
    d_centroids.resize(params.n_clusters * n_features, stream);

    std::optional<raft::device_vector_view<const T, int>> d_sw = std::nullopt;
    auto d_centroids_view =
      raft::make_device_matrix_view<T, int>(d_centroids.data(), params.n_clusters, n_features);
    if (testparams.weighted) {
      d_sample_weight.resize(n_samples, stream);
      auto d_sw_view = raft::make_device_vector_view<T, int>(d_sample_weight.data(), n_samples);
      fill_kmeans_test_weights(handle, d_sw_view, kmeans_weight_mode::uniform);
      d_sw = std::make_optional(
        raft::make_device_vector_view<const T, int>(d_sample_weight.data(), n_samples));
    }

    raft::copy(d_labels_ref.data(), bi.d_labels_ref.data_handle(), n_samples, stream);

    T inertia   = 0;
    int n_iter  = 0;
    auto X_view = raft::make_const_mdspan(bi.d_X.view());

    cuvs::cluster::kmeans::fit_predict(
      handle,
      params,
      X_view,
      d_sw,
      d_centroids_view,
      raft::make_device_vector_view<int, int>(d_labels.data(), n_samples),
      raft::make_host_scalar_view<T>(&inertia),
      raft::make_host_scalar_view<int>(&n_iter));

    raft::resource::sync_stream(handle, stream);

    score = raft::stats::adjusted_rand_index(d_labels_ref.data(),
                                             d_labels.data(),
                                             n_samples,
                                             raft::resource::get_cuda_stream(handle).get());

    if (score < 1.0) {
      std::stringstream ss;
      ss << "Expected: " << raft::arr2Str(d_labels_ref.data(), 25, "d_labels_ref", stream.get());
      std::cout << (ss.str().c_str()) << '\n';
      ss.str(std::string());
      ss << "Actual: " << raft::arr2Str(d_labels.data(), 25, "d_labels", stream.get());
      std::cout << (ss.str().c_str()) << '\n';
      std::cout << "Score = " << score << '\n';
    }
  }

  void SetUp() override
  {
    basicTest();
    //    apiTest();
  }

 protected:
  raft::resources handle;
  KmeansInputs<T> testparams;
  rmm::device_uvector<int> d_labels;
  rmm::device_uvector<int> d_labels_ref;
  rmm::device_uvector<T> d_centroids;
  rmm::device_uvector<T> d_sample_weight;
  double score;
  cuvs::cluster::kmeans::params params;
};

const std::vector<KmeansInputs<float>> inputsf2 = {{1000, 32, 5, 0.0001f, true},
                                                   {1000, 32, 5, 0.0001f, false},
                                                   {1000, 100, 20, 0.0001f, true},
                                                   {1000, 100, 20, 0.0001f, false},
                                                   {10000, 32, 10, 0.0001f, true},
                                                   {10000, 32, 10, 0.0001f, false},
                                                   {10000, 100, 50, 0.0001f, true},
                                                   {10000, 100, 50, 0.0001f, false},
                                                   {10000, 500, 100, 0.0001f, true},
                                                   {10000, 500, 100, 0.0001f, false},
                                                   // CAGRA ANN assignment (aligned and unaligned
                                                   // number of features)
                                                   {1000, 32, 5, 0.0001f, true, true},
                                                   {1000, 32, 5, 0.0001f, false, true},
                                                   {1000, 10, 20, 0.0001f, false, true},
                                                   {10000, 32, 10, 0.0001f, true, true},
                                                   {10000, 100, 50, 0.0001f, false, true},
                                                   {10000, 30, 100, 0.0001f, true, true},
                                                   {10000, 500, 100, 0.0001f, false, true}};

const std::vector<KmeansInputs<double>> inputsd2 = {{1000, 32, 5, 0.0001, true},
                                                    {1000, 32, 5, 0.0001, false},
                                                    {1000, 100, 20, 0.0001, true},
                                                    {1000, 100, 20, 0.0001, false},
                                                    {10000, 32, 10, 0.0001, true},
                                                    {10000, 32, 10, 0.0001, false},
                                                    {10000, 100, 50, 0.0001, true},
                                                    {10000, 100, 50, 0.0001, false},
                                                    {10000, 500, 100, 0.0001, true},
                                                    {10000, 500, 100, 0.0001, false}};

typedef KmeansTest<float> KmeansTestF;

TEST_P(KmeansTestF, Result) { ASSERT_TRUE(score == 1.0); }

INSTANTIATE_TEST_CASE_P(KmeansTests, KmeansTestF, ::testing::ValuesIn(inputsf2));

// ============================================================================
// Batched KMeans Tests (fit + predict with host data)
// ============================================================================

template <typename T>
struct KmeansBatchedInputs {
  int n_row;
  int n_col;
  int n_clusters;
  T tol;
  bool weighted;
  int device_buffer_samples;
  bool use_ann = false;  // CAGRA ANN nearest-centroid assignment (float data only)
};

template <typename T>
class KmeansFitBatchedTest : public ::testing::TestWithParam<KmeansBatchedInputs<T>> {
 protected:
  KmeansFitBatchedTest() = default;

  void prepareBlobInputs()
  {
    testparams     = ::testing::TestWithParam<KmeansBatchedInputs<T>>::GetParam();
    int n_samples  = testparams.n_row;
    int n_features = testparams.n_col;
    int n_clusters = testparams.n_clusters;

    auto bi = make_kmeans_blob_inputs<T>(handle, n_samples, n_features, n_clusters);
    d_X.emplace(std::move(bi.d_X));
    d_labels_ref.emplace(std::move(bi.d_labels_ref));
    h_X = std::move(bi.h_X);

    if (testparams.weighted) {
      d_sample_weight.emplace(raft::make_device_vector<T, int>(handle, n_samples));
      fill_kmeans_test_weights(handle, d_sample_weight->view(), kmeans_weight_mode::uniform);
    } else {
      d_sample_weight.reset();
    }
  }

  std::optional<raft::device_vector_view<const T, int>> d_sw_view() const
  {
    if (!d_sample_weight.has_value()) return std::nullopt;
    return std::make_optional(raft::make_const_mdspan(d_sample_weight->view()));
  }

  void fitBatchedTest()
  {
    int n_samples                 = testparams.n_row;
    int n_features                = testparams.n_col;
    params.n_clusters             = testparams.n_clusters;
    params.tol                    = testparams.tol;
    params.use_ann_for_assignment = testparams.use_ann;
    params.rng_state.seed         = 1;
    params.oversampling_factor    = 0;

    auto stream = raft::resource::get_cuda_stream(handle);

    d_labels.emplace(raft::make_device_vector<int, int>(handle, n_samples));
    d_centroids.emplace(raft::make_device_matrix<T, int>(handle, params.n_clusters, n_features));
    d_centroids_ref.emplace(
      raft::make_device_matrix<T, int>(handle, params.n_clusters, n_features));

    raft::random::RngState rng(params.rng_state.seed);
    raft::random::uniform(
      handle, rng, d_centroids->data_handle(), params.n_clusters * n_features, T(-1), T(1));
    raft::copy(d_centroids_ref->data_handle(),
               d_centroids->data_handle(),
               params.n_clusters * n_features,
               stream);

    auto d_centroids_view = raft::make_device_matrix_view<T, int64_t>(
      d_centroids->data_handle(), params.n_clusters, n_features);

    auto d_sw = d_sw_view();

    params.init     = cuvs::cluster::kmeans::params::Array;
    params.max_iter = 20;

    T ref_inertia  = 0;
    int ref_n_iter = 0;
    cuvs::cluster::kmeans::fit(handle,
                               params,
                               raft::make_const_mdspan(d_X->view()),
                               d_sw,
                               d_centroids_ref->view(),
                               raft::make_host_scalar_view<T>(&ref_inertia),
                               raft::make_host_scalar_view<int>(&ref_n_iter));

    cuvs::cluster::kmeans::params batched_params = params;
    batched_params.device_buffer_samples         = testparams.device_buffer_samples;

    std::optional<raft::host_vector_view<const T, int64_t>> h_sw = std::nullopt;
    auto h_sample_weight = raft::make_host_vector<T, int64_t>(testparams.weighted ? n_samples : 0);
    if (testparams.weighted) {
      std::fill_n(h_sample_weight.data_handle(), n_samples, T(1));
      h_sw = std::make_optional(raft::make_const_mdspan(h_sample_weight.view()));
    }

    T inertia      = 0;
    int64_t n_iter = 0;

    cuvs::cluster::kmeans::fit(handle,
                               batched_params,
                               raft::make_const_mdspan(h_X->view()),
                               h_sw,
                               d_centroids_view,
                               raft::make_host_scalar_view<T>(&inertia),
                               raft::make_host_scalar_view<int64_t>(&n_iter));

    raft::resource::sync_stream(handle, stream);

    centroids_match = devArrMatch(d_centroids_ref->data_handle(),
                                  d_centroids->data_handle(),
                                  params.n_clusters,
                                  n_features,
                                  CompareApprox<T>(T(1e-2)),
                                  stream.get());

    T ref_pred_inertia = 0;
    cuvs::cluster::kmeans::predict(handle,
                                   params,
                                   raft::make_const_mdspan(d_X->view()),
                                   d_sw,
                                   raft::make_const_mdspan(d_centroids_ref->view()),
                                   d_labels_ref->view(),
                                   true,
                                   raft::make_host_scalar_view<T>(&ref_pred_inertia));

    T pred_inertia = 0;
    cuvs::cluster::kmeans::predict(handle,
                                   params,
                                   raft::make_const_mdspan(d_X->view()),
                                   d_sw,
                                   raft::make_const_mdspan(d_centroids->view()),
                                   d_labels->view(),
                                   true,
                                   raft::make_host_scalar_view<T>(&pred_inertia));

    raft::resource::sync_stream(handle, stream);

    score = raft::stats::adjusted_rand_index(d_labels_ref->data_handle(),
                                             d_labels->data_handle(),
                                             n_samples,
                                             raft::resource::get_cuda_stream(handle).get());

    if (score < 0.99) {
      std::stringstream ss;
      ss << "Expected: "
         << raft::arr2Str(d_labels_ref->data_handle(), 25, "d_labels_ref", stream.get());
      std::cout << (ss.str().c_str()) << '\n';
      ss.str(std::string());
      ss << "Actual: " << raft::arr2Str(d_labels->data_handle(), 25, "d_labels", stream.get());
      std::cout << (ss.str().c_str()) << '\n';
      std::cout << "Score = " << score << '\n';
    }

    inertia_match = (std::abs(ref_inertia - inertia) < T(1e-2) * std::abs(ref_inertia));

    if (!inertia_match) {
      std::cout << "Inertia mismatch: ref=" << ref_inertia << " batched=" << inertia << '\n';
    }
  }

  T fitWithInitSize(bool data_on_host, int64_t init_size_value, int max_iter = 20)
  {
    int n_features = testparams.n_col;
    int n_clusters = testparams.n_clusters;
    auto stream    = raft::resource::get_cuda_stream(handle);

    cuvs::cluster::kmeans::params p;
    p.n_clusters             = n_clusters;
    p.tol                    = testparams.tol;
    p.use_ann_for_assignment = testparams.use_ann;
    p.n_init                 = 3;
    p.init                   = cuvs::cluster::kmeans::params::KMeansPlusPlus;
    p.max_iter               = max_iter;
    p.rng_state.seed         = 1;
    p.oversampling_factor    = 0;
    p.device_buffer_samples  = testparams.device_buffer_samples;
    p.init_size              = init_size_value;

    auto d_centroids_buf = raft::make_device_matrix<T, int64_t>(handle, n_clusters, n_features);
    T inertia            = 0;
    int64_t n_iter       = 0;
    if (data_on_host) {
      cuvs::cluster::kmeans::fit(
        handle,
        p,
        raft::make_const_mdspan(h_X->view()),
        std::optional<raft::host_vector_view<const T, int64_t>>{std::nullopt},
        d_centroids_buf.view(),
        raft::make_host_scalar_view<T>(&inertia),
        raft::make_host_scalar_view<int64_t>(&n_iter));
    } else {
      auto d_X_view = raft::make_device_matrix_view<const T, int64_t>(
        d_X->data_handle(), testparams.n_row, n_features);
      cuvs::cluster::kmeans::fit(
        handle,
        p,
        d_X_view,
        std::optional<raft::device_vector_view<const T, int64_t>>{std::nullopt},
        d_centroids_buf.view(),
        raft::make_host_scalar_view<T>(&inertia),
        raft::make_host_scalar_view<int64_t>(&n_iter));
    }
    raft::resource::sync_stream(handle, stream);
    return inertia;
  }

  void runInitSizeCompare()
  {
    int n_samples         = testparams.n_row;
    int n_clusters        = testparams.n_clusters;
    int default_init_size = std::min(3 * n_clusters, n_samples);

    T inertia_default          = fitWithInitSize(true, 0);
    T inertia_explicit         = fitWithInitSize(true, default_init_size);
    T inertia_full             = fitWithInitSize(true, n_samples);
    T inertia_full_host_init   = fitWithInitSize(true, n_samples, 0);
    T inertia_full_device_init = fitWithInitSize(false, n_samples, 0);

    ASSERT_TRUE(std::isfinite(inertia_default));
    ASSERT_TRUE(std::isfinite(inertia_explicit));
    ASSERT_TRUE(std::isfinite(inertia_full));
    ASSERT_TRUE(std::isfinite(inertia_full_host_init));
    ASSERT_TRUE(std::isfinite(inertia_full_device_init));
    ASSERT_GT(inertia_default, T(0));
    ASSERT_GT(inertia_explicit, T(0));
    ASSERT_GT(inertia_full, T(0));
    ASSERT_GT(inertia_full_host_init, T(0));
    ASSERT_GT(inertia_full_device_init, T(0));

    // cuTile's TF32 assignment path can introduce small FP32 convergence variation between
    // otherwise equivalent runs; keep the original tighter tolerance for double precision.
    const T rel = std::is_same_v<T, float> ? T(1e-4) : T(1e-5);

    // init_size = 0 must resolve to the documented default (min(3*k, n));
    // feeding that value explicitly should reproduce the same inertia.
    ASSERT_NEAR(inertia_default, inertia_explicit, std::abs(inertia_default) * rel);

    // Lloyd iterations should not increase inertia from the same initialization.
    // Different init_size values can converge to different local minima.
    ASSERT_LE(inertia_full, inertia_full_host_init * (T(1) + rel));

    // With the full dataset, host and device initialization use the same rows
    // in the same order and select the same seeded centers.
    ASSERT_NEAR(
      inertia_full_host_init, inertia_full_device_init, std::abs(inertia_full_device_init) * rel);
  }

  T fitKMeansPlusPlus(int n_init_value)
  {
    int n_features = testparams.n_col;
    int n_clusters = testparams.n_clusters;
    auto stream    = raft::resource::get_cuda_stream(handle);

    cuvs::cluster::kmeans::params p;
    p.n_clusters          = n_clusters;
    p.tol                 = testparams.tol;
    p.n_init              = n_init_value;
    p.init                = cuvs::cluster::kmeans::params::KMeansPlusPlus;
    p.max_iter            = 10;
    p.rng_state.seed      = 7;
    p.oversampling_factor = 0;

    auto d_centroids_buf = raft::make_device_matrix<T, int>(handle, n_clusters, n_features);
    T inertia            = 0;
    int n_iter           = 0;
    cuvs::cluster::kmeans::fit(handle,
                               p,
                               raft::make_const_mdspan(d_X->view()),
                               std::optional<raft::device_vector_view<const T, int>>{std::nullopt},
                               d_centroids_buf.view(),
                               raft::make_host_scalar_view<T>(&inertia),
                               raft::make_host_scalar_view<int>(&n_iter));
    raft::resource::sync_stream(handle, stream);
    return inertia;
  }

  void runMultiSeedCheck()
  {
    T inertia1 = fitKMeansPlusPlus(1);
    T inertia3 = fitKMeansPlusPlus(3);
    ASSERT_GT(inertia1, T(0));
    ASSERT_GT(inertia3, T(0));
    // n_init > 1 keeps the best trial, so it should not be worse than
    // n_init == 1.
    const T rel = T(1e-5);
    ASSERT_LE(inertia3, inertia1 * (T(1) + rel));
  }

  void runZeroCost()
  {
    int n_samples  = testparams.n_row;
    int n_features = testparams.n_col;
    int n_clusters = n_samples;
    auto stream    = raft::resource::get_cuda_stream(handle);

    auto d_centroids_buf = raft::make_device_matrix<T, int>(handle, n_clusters, n_features);
    raft::copy(d_centroids_buf.data_handle(),
               d_X->data_handle(),
               static_cast<size_t>(n_samples) * n_features,
               stream);

    cuvs::cluster::kmeans::params p;
    p.n_clusters          = n_clusters;
    p.tol                 = testparams.tol;
    p.n_init              = 1;
    p.init                = cuvs::cluster::kmeans::params::Array;
    p.max_iter            = 5;
    p.rng_state.seed      = 1;
    p.oversampling_factor = 0;

    T inertia  = 0;
    int n_iter = 0;
    ASSERT_NO_THROW(cuvs::cluster::kmeans::fit(
      handle,
      p,
      raft::make_const_mdspan(d_X->view()),
      std::optional<raft::device_vector_view<const T, int>>{std::nullopt},
      d_centroids_buf.view(),
      raft::make_host_scalar_view<T>(&inertia),
      raft::make_host_scalar_view<int>(&n_iter)));
    raft::resource::sync_stream(handle, stream);

    // The expanded L2 formula ||x||^2 - 2 x.c + ||c||^2 does not cancel to
    // exactly 0 even when x == c due to float roundoff. The largest residual
    // inertia observed across parameterized blob shapes is ~27.95; use an
    // absolute upper bound of 100 for headroom.
    ASSERT_LE(inertia, T(100));
  }

 protected:
  raft::resources handle;
  KmeansBatchedInputs<T> testparams;
  std::optional<raft::device_vector<int, int>> d_labels;
  std::optional<raft::device_vector<int, int>> d_labels_ref;
  std::optional<raft::device_matrix<T, int>> d_centroids;
  std::optional<raft::device_matrix<T, int>> d_centroids_ref;
  std::optional<raft::device_matrix<T, int>> d_X;
  std::optional<raft::device_vector<T, int>> d_sample_weight;
  std::optional<raft::host_matrix<T, int64_t>> h_X;
  double score;
  testing::AssertionResult centroids_match = testing::AssertionSuccess();
  bool inertia_match                       = false;
  cuvs::cluster::kmeans::params params;
};

// ============================================================================
// Test inputs for batched tests
// ============================================================================

const std::vector<KmeansBatchedInputs<float>> batched_inputsf2 = {
  {1000, 32, 5, 0.0001f, true, 256},
  {1000, 64, 5, 0.0001f, false, 500},
  {1000, 100, 20, 0.0001f, true, 30},
  {1000, 10, 20, 0.0001f, false, 30},
  {10000, 16, 10, 0.00001f, true, 1000},
  {10000, 96, 10, 0.0001f, false, 10000},
  // CAGRA ANN assignment (aligned and unaligned number of features)
  {1000, 32, 5, 0.0001f, true, 256, true},
  {1000, 10, 20, 0.0001f, false, 30, true},
  {10000, 96, 10, 0.0001f, false, 1000, true},
};

const std::vector<KmeansBatchedInputs<double>> batched_inputsd2 = {
  {1000, 32, 5, 0.0001, true, 256},
  {1000, 64, 5, 0.0001, false, 500},
  {1000, 100, 20, 0.0001, true, 30},
  {1000, 10, 20, 0.0001, false, 30},
  {10000, 16, 10, 0.0001, true, 1000},
  {10000, 96, 10, 0.0001, false, 10000},
};

// ============================================================================
// fit (host/batched) tests
// ============================================================================
typedef KmeansFitBatchedTest<float> KmeansFitBatchedTestF;
typedef KmeansFitBatchedTest<double> KmeansFitBatchedTestD;

TEST_P(KmeansFitBatchedTestF, Result)
{
  prepareBlobInputs();
  fitBatchedTest();
  // AUTO may select cuTile, whose TF32 assignment arithmetic can converge to slightly different
  // centroid values when accumulation is split into outer host batches. Equivalent assignments and
  // clustering cost are the stable behavioral contract.
  ASSERT_TRUE(score >= 0.99);
  ASSERT_TRUE(inertia_match);
  runInitSizeCompare();
  runMultiSeedCheck();
  runZeroCost();
}

TEST_P(KmeansFitBatchedTestD, Result)
{
  prepareBlobInputs();
  fitBatchedTest();
  ASSERT_TRUE(centroids_match);
  ASSERT_TRUE(score >= 0.99);
  ASSERT_TRUE(inertia_match);
  runInitSizeCompare();
  runMultiSeedCheck();
  runZeroCost();
}

INSTANTIATE_TEST_CASE_P(KmeansFitBatchedTests,
                        KmeansFitBatchedTestF,
                        ::testing::ValuesIn(batched_inputsf2));
INSTANTIATE_TEST_CASE_P(KmeansFitBatchedTests,
                        KmeansFitBatchedTestD,
                        ::testing::ValuesIn(batched_inputsd2));

class KmeansBatchLoaderTest : public ::testing::TestWithParam<bool> {};

TEST_P(KmeansBatchLoaderTest, CyclicFourPasses)
{
  constexpr int64_t n_rows     = 257;
  constexpr int64_t n_cols     = 17;
  constexpr int64_t batch_size = 64;
  constexpr int n_passes       = 4;

  raft::resources handle;
  rmm::cuda_stream copy_stream(rmm::cuda_stream::flags::non_blocking);
  std::vector<int64_t> host_data(n_rows * n_cols);
  for (int64_t row = 0; row < n_rows; ++row) {
    for (int64_t col = 0; col < n_cols; ++col) {
      host_data[row * n_cols + col] = row * n_cols + col;
    }
  }

  auto host_view =
    raft::make_host_matrix_view<const int64_t, int64_t>(host_data.data(), n_rows, n_cols);
  const bool enable_prefetch = GetParam();
  cluster::kmeans::detail::kmeans_batch_loader<int64_t, int64_t, false> loader(
    handle,
    host_view,
    batch_size,
    copy_stream,
    raft::resource::get_workspace_resource_ref(handle),
    enable_prefetch);
  auto device_readback =
    raft::make_device_vector<int64_t, int64_t>(handle, n_passes * n_rows * n_cols);

  loader.start();
  // Starting an active pipeline is a no-op.
  loader.start();
  for (int pass = 0; pass < n_passes; ++pass) {
    for (std::size_t pos = 0; pos < loader.num_batches(); ++pos) {
      const auto batch = loader.acquire(pos);
      const auto output_offset =
        (static_cast<std::size_t>(pass) * n_rows + batch.offset()) * n_cols;
      raft::copy(device_readback.data_handle() + output_offset,
                 batch.data(),
                 batch.size() * n_cols,
                 raft::resource::get_cuda_stream(handle));

      if (enable_prefetch && (pos + 1 < loader.num_batches() || pass + 1 < n_passes)) {
        loader.prefetch((pos + 1) % loader.num_batches());
      }
      const std::size_t recycle_offset = enable_prefetch ? 2 : 1;
      const bool needs_future_batch =
        pos + recycle_offset < loader.num_batches() || pass + 1 < n_passes;
      if (needs_future_batch) {
        loader.recycle(batch, (pos + recycle_offset) % loader.num_batches());
      } else {
        loader.release(batch);
      }
    }
  }

  std::vector<int64_t> readback(device_readback.size());
  raft::copy(readback.data(),
             device_readback.data_handle(),
             device_readback.size(),
             raft::resource::get_cuda_stream(handle));
  raft::resource::sync_stream(handle);
  for (int pass = 0; pass < n_passes; ++pass) {
    for (std::size_t i = 0; i < host_data.size(); ++i) {
      EXPECT_EQ(readback[static_cast<std::size_t>(pass) * host_data.size() + i], host_data[i]);
    }
  }
}

INSTANTIATE_TEST_CASE_P(WithAndWithoutPrefetch,
                        KmeansBatchLoaderTest,
                        ::testing::Values(false, true));

TEST(KmeansAutoPadDryRun, PaddedCopy)
{
  constexpr int n_samples = 250000;
  raft::resources handle;
  raft::random::RngState rng(42ULL);
  cuvs::cluster::kmeans::params params;
  params.n_clusters        = 40;
  params.auto_pad_features = true;

  // Unaligned K <= 128 pads (to 20 / 64) when cuTile runs the 1-NN; aligned K = 32 never does.
  for (int n_features : {17, 61, 32}) {
    SCOPED_TRACE(n_features);
    auto X = raft::make_device_matrix<float, int>(handle, n_samples, n_features);
    raft::random::uniform(handle, rng, X.data_handle(), X.size(), -1.0f, 1.0f);

    std::vector<int> decisions;
    auto pad_x = [&](raft::resources const& res) {
      const int padded = cuvs::cluster::kmeans::detail::kmeans_padded_features(
        res, params, X.data_handle(), n_samples, n_features, false);
      decisions.push_back(padded);
      if (padded > 0) {
        auto X_padded = cuvs::cluster::kmeans::detail::make_padded_copy(
          res, raft::make_const_mdspan(X.view()), padded);
      }
    };
    cuvs::execute_with_dry_run_check(handle, pad_x, alloc_behavior::ARGUMENT_DRIVEN);
    ASSERT_EQ(decisions.size(), 2u);
    EXPECT_EQ(decisions[0], decisions[1]);  // the dry run decides like the real run

    // Padding only helps cuTile, which may be unavailable (e.g. CUDA 12 builds).
    const int padded = raft::round_up_safe(n_features, 4);
    const auto plan  = cuvs::cluster::kmeans::detail::probe_kmeans_top_1_nn(
      handle,
      X.data_handle(),
      X.data_handle(),
      n_samples,
      params.n_clusters,
      padded,
      params.metric,
      params.batch_samples,
      params.batch_centroids,
      cuvs::distance::detail::Top1nnBackend::Auto);
    const bool cutile =
      plan.available && plan.backend == cuvs::distance::detail::Top1nnBackend::Cutile;
    const int expected = n_features % 4 == 0 || !cutile ? 0 : padded;
    EXPECT_EQ(decisions[1], expected);
    if (expected > 0) {
      EXPECT_GE(raft::util::dry_run_execute(handle, pad_x).device_large_workspace,
                sizeof(float) * static_cast<std::size_t>(n_samples) * expected);
    }
  }
}

}  // namespace cuvs
