/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#include <cuvs/cluster/kmeans.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/linalg/unary_op.cuh>
#include <raft/matrix/sample_rows.cuh>
#include <raft/random/make_blobs.cuh>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuda_fp16.h>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace cuvs {

namespace {

constexpr int64_t kRows              = 4000;
constexpr int64_t kDim               = 1536;
constexpr int64_t kClusters          = 300;
constexpr int64_t kRowAlignmentBytes = 16;

double sq_dist(const float* a, const float* b, int64_t dim)
{
  double s = 0;
  for (int64_t j = 0; j < dim; j++) {
    const double d = double(a[j]) - double(b[j]);
    s += d * d;
  }
  return s;
}

double sq_norm(const float* a, int64_t dim)
{
  double s = 0;
  for (int64_t j = 0; j < dim; j++) {
    s += double(a[j]) * a[j];
  }
  return s;
}

/**
 * Host SuperKMeans without pruning: Lloyd's from the given start centroids, an empty cluster
 * keeping its centroid.
 */
void reference_superkmeans(const std::vector<float>& X,
                           int64_t n_rows,
                           int64_t dim,
                           int64_t n_clusters,
                           uint32_t n_iters,
                           std::vector<float> start,
                           std::vector<float>& centroids,
                           std::vector<uint32_t>& labels,
                           double& inertia)
{
  centroids = std::move(start);
  labels.resize(n_rows);
  auto assign = [&]() {
    inertia = 0;
    for (int64_t r = 0; r < n_rows; r++) {
      double best = std::numeric_limits<double>::max();
      for (int64_t c = 0; c < n_clusters; c++) {
        const double d = sq_dist(&X[r * dim], &centroids[c * dim], dim);
        if (d < best) {
          best      = d;
          labels[r] = c;
        }
      }
      inertia += best;
    }
  };
  std::vector<double> sums(n_clusters * dim);
  std::vector<uint32_t> sizes(n_clusters);
  for (uint32_t iter = 0; iter < n_iters; iter++) {
    assign();
    std::fill(sums.begin(), sums.end(), 0.0);
    std::fill(sizes.begin(), sizes.end(), 0u);
    for (int64_t r = 0; r < n_rows; r++) {
      sizes[labels[r]]++;
      for (int64_t j = 0; j < dim; j++) {
        sums[labels[r] * dim + j] += X[r * dim + j];
      }
    }
    for (int64_t c = 0; c < n_clusters; c++) {
      if (sizes[c] == 0) { continue; }
      for (int64_t j = 0; j < dim; j++) {
        centroids[c * dim + j] = float(sums[c * dim + j] / sizes[c]);
      }
    }
  }
  assign();
}

/** Well separated blobs as T, and the same values as float on the host. */
template <typename T>
auto make_data(raft::handle_t& handle, std::vector<float>& host)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  auto blobs          = raft::make_device_matrix<float, int64_t>(handle, kRows, kDim);
  auto blob_labels    = raft::make_device_vector<int64_t, int64_t>(handle, kRows);
  raft::random::make_blobs<float, int64_t>(blobs.data_handle(),
                                           blob_labels.data_handle(),
                                           kRows,
                                           kDim,
                                           kClusters,
                                           stream,
                                           true,
                                           nullptr,
                                           nullptr,
                                           0.1f,
                                           true,
                                           -1.0f,
                                           1.0f,
                                           uint64_t{1234});
  auto X = raft::make_device_matrix<T, int64_t>(handle, kRows, kDim);
  raft::linalg::unaryOp(
    X.data_handle(), blobs.data_handle(), kRows * kDim, raft::cast_op<T>(), stream);
  raft::linalg::unaryOp(
    blobs.data_handle(), X.data_handle(), kRows * kDim, raft::cast_op<float>(), stream);
  host.resize(kRows * kDim);
  raft::copy(host.data(), blobs.data_handle(), host.size(), stream);
  raft::resource::sync_stream(handle);
  return X;
}

/** The start centroids SuperKMeans draws for `seed`: rows sampled with raft::matrix::sample_rows.
 */
std::vector<float> start_centroids(raft::handle_t& handle,
                                   const std::vector<float>& host,
                                   uint64_t seed)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  auto X              = raft::make_device_matrix<float, int64_t>(handle, kRows, kDim);
  auto start          = raft::make_device_matrix<float, int64_t>(handle, kClusters, kDim);
  raft::copy(X.data_handle(), host.data(), host.size(), stream);
  raft::matrix::sample_rows(
    handle, raft::random::RngState(seed), raft::make_const_mdspan(X.view()), start.view());
  std::vector<float> out(kClusters * kDim);
  raft::copy(out.data(), start.data_handle(), out.size(), stream);
  raft::resource::sync_stream(handle);
  return out;
}

template <typename T>
void fit_predict(raft::handle_t& handle,
                 raft::device_matrix_view<const T, int64_t> X,
                 uint32_t n_iters,
                 std::vector<float>& centroids,
                 std::vector<uint32_t>& labels,
                 float& inertia)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  cuvs::cluster::kmeans::experimental::superkmeans_params params;
  params.n_iters   = n_iters;
  auto d_centroids = raft::make_device_matrix<float, int64_t>(handle, kClusters, kDim);
  auto d_labels    = raft::make_device_vector<uint32_t, int64_t>(handle, kRows);
  cuvs::cluster::kmeans::experimental::fit_predict(
    handle, params, X, d_centroids.view(), d_labels.view(), raft::make_host_scalar_view(&inertia));
  centroids.resize(kClusters * kDim);
  labels.resize(kRows);
  raft::copy(centroids.data(), d_centroids.data_handle(), centroids.size(), stream);
  raft::copy(labels.data(), d_labels.data_handle(), labels.size(), stream);
  raft::resource::sync_stream(handle);
}

}  // namespace

TEST(KmeansSuperKMeans, FitAndPredict)
{
  raft::handle_t handle;

  // Half values are exact in TF32 and one iteration assigns against the start rows, so the start
  // rows, the assignment and the update must match the reference.
  {
    std::vector<float> h_X, centroids, ref_centroids;
    std::vector<uint32_t> labels, ref_labels;
    float inertia;
    double ref_inertia;
    auto X = make_data<half>(handle, h_X);
    try {
      fit_predict<half>(handle, raft::make_const_mdspan(X.view()), 1, centroids, labels, inertia);
    } catch (const raft::logic_error& e) {
      if (std::string{e.what()}.find("SuperKMeans pruning kernel is unavailable") !=
          std::string::npos) {
        GTEST_SKIP() << e.what();
      }
      throw;
    }
    reference_superkmeans(
      h_X,
      kRows,
      kDim,
      kClusters,
      1,
      start_centroids(
        handle, h_X, cuvs::cluster::kmeans::experimental::superkmeans_params{}.rng_state.seed),
      ref_centroids,
      ref_labels,
      ref_inertia);
    ASSERT_TRUE(
      cuvs::hostVecMatch(ref_centroids, centroids, cuvs::CompareApproxNoScaling<float>(1e-5f)));
    int64_t same_label = 0;
    for (int64_t r = 0; r < kRows; r++) {
      same_label += labels[r] == ref_labels[r];
    }
    EXPECT_GE(double(same_label) / kRows, 0.999);
    EXPECT_NEAR(inertia, ref_inertia, 1e-4 * ref_inertia);
  }

  // Float data, several iterations: each row's label is its nearest centroid (up to the TF32
  // rounding of the distances), the inertia is that of the labels, and each centroid is the mean of
  // its rows.
  {
    constexpr uint32_t n_iters = 5;
    std::vector<float> h_X, centroids;
    std::vector<uint32_t> labels;
    float inertia;
    auto X = make_data<float>(handle, h_X);
    fit_predict<float>(
      handle, raft::make_const_mdspan(X.view()), n_iters, centroids, labels, inertia);

    double host_inertia = 0;
    for (int64_t r = 0; r < kRows; r++) {
      const float* row = &h_X[r * kDim];
      const float* own = &centroids[int64_t(labels[r]) * kDim];
      double best      = std::numeric_limits<double>::max();
      for (int64_t c = 0; c < kClusters; c++) {
        best = std::min(best, sq_dist(row, &centroids[c * kDim], kDim));
      }
      const double own_dist = sq_dist(row, own, kDim);
      ASSERT_LE(own_dist, best + 1e-3 * (sq_norm(row, kDim) + sq_norm(own, kDim))) << "row " << r;
      host_inertia += own_dist;
    }
    EXPECT_NEAR(inertia, host_inertia, 1e-4 * host_inertia);

    std::vector<double> sums(kClusters * kDim, 0.0);
    std::vector<int64_t> sizes(kClusters, 0);
    for (int64_t r = 0; r < kRows; r++) {
      sizes[labels[r]]++;
      for (int64_t j = 0; j < kDim; j++) {
        sums[int64_t(labels[r]) * kDim + j] += h_X[r * kDim + j];
      }
    }
    for (int64_t c = 0; c < kClusters; c++) {
      if (sizes[c] == 0) { continue; }
      for (int64_t j = 0; j < kDim; j++) {
        ASSERT_NEAR(centroids[c * kDim + j], sums[c * kDim + j] / sizes[c], 1e-4)
          << "centroid " << c;
      }
    }

    // predict on the returned centroids gives fit_predict's labels.
    auto d_centroids_fp = raft::make_device_matrix<float, int64_t>(handle, kClusters, kDim);
    auto d_labels       = raft::make_device_vector<uint32_t, int64_t>(handle, kRows);
    cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
    raft::copy(d_centroids_fp.data_handle(), centroids.data(), centroids.size(), stream);
    cuvs::cluster::kmeans::experimental::predict(
      handle,
      cuvs::cluster::kmeans::experimental::superkmeans_params{},
      raft::make_const_mdspan(X.view()),
      raft::make_const_mdspan(d_centroids_fp.view()),
      d_labels.view());
    std::vector<uint32_t> predicted(kRows);
    raft::copy(predicted.data(), d_labels.data_handle(), kRows, stream);
    raft::resource::sync_stream(handle);
    EXPECT_EQ(predicted, labels);

    // fit runs the same iterations; its centroids may differ in the last bits (atomic sums).
    cuvs::cluster::kmeans::experimental::superkmeans_params params;
    params.n_iters    = n_iters;
    auto d_centroids  = raft::make_device_matrix<float, int64_t>(handle, kClusters, kDim);
    float fit_inertia = 0;
    cuvs::cluster::kmeans::experimental::fit(handle,
                                             params,
                                             raft::make_const_mdspan(X.view()),
                                             d_centroids.view(),
                                             raft::make_host_scalar_view(&fit_inertia));
    raft::resource::sync_stream(handle);
    EXPECT_NEAR(fit_inertia, inertia, 1e-3 * inertia);
  }
}

/* Exercise pruned assignment with whole dimension tiles and a partial tail. The pruning bound
 * is a heuristic without a rotation, so compare with Lloyd's from the same start rows rather than
 * exactly. The labels and inertia come from a full assignment.
 */
class KmeansSuperKMeansPruned : public ::testing::TestWithParam<int64_t> {};

TEST_P(KmeansSuperKMeansPruned, Pruned)
{
  // Multiple row and centroid batches, with partial final batches and several tail dimension tiles
  constexpr int64_t n_rows     = 300000;
  const int64_t dim            = GetParam();
  constexpr int64_t n_clusters = 2200;
  constexpr uint32_t n_iters   = 8;
  constexpr uint64_t seed      = 42;
  raft::handle_t handle;
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();

  auto blobs       = raft::make_device_matrix<float, int64_t>(handle, n_rows, dim);
  auto blob_labels = raft::make_device_vector<int64_t, int64_t>(handle, n_rows);
  raft::random::make_blobs<float, int64_t>(blobs.data_handle(),
                                           blob_labels.data_handle(),
                                           n_rows,
                                           dim,
                                           n_clusters,
                                           stream,
                                           true,
                                           nullptr,
                                           nullptr,
                                           1.0f,
                                           true,
                                           -2.0f,
                                           2.0f,
                                           uint64_t{1234});
  auto X_half = raft::make_device_matrix<half, int64_t>(handle, n_rows, dim);
  raft::linalg::unaryOp(
    X_half.data_handle(), blobs.data_handle(), n_rows * dim, raft::cast_op<half>(), stream);
  // Lloyd's runs on the half values too, so both data types are compared with the same reference
  raft::linalg::unaryOp(
    blobs.data_handle(), X_half.data_handle(), n_rows * dim, raft::cast_op<float>(), stream);
  auto X = raft::make_const_mdspan(blobs.view());

  // Lloyd's from SuperKMeans' start rows (its own Random init draws other rows for the same seed)
  auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, dim);
  raft::matrix::sample_rows(handle, raft::random::RngState(seed), X, centroids.view());
  cuvs::cluster::kmeans::params lloyd;
  lloyd.n_clusters    = n_clusters;
  lloyd.init          = cuvs::cluster::kmeans::params::Array;
  lloyd.max_iter      = n_iters;
  lloyd.tol           = 1e-30;  // must be positive; this small, all iterations run
  float lloyd_inertia = 0;
  int64_t lloyd_iters = 0;
  cuvs::cluster::kmeans::fit(handle,
                             lloyd,
                             X,
                             std::nullopt,
                             centroids.view(),
                             raft::make_host_scalar_view(&lloyd_inertia),
                             raft::make_host_scalar_view(&lloyd_iters));

  cuvs::cluster::kmeans::experimental::superkmeans_params params;
  params.n_iters   = n_iters;
  params.rng_state = raft::random::RngState(seed);
  auto labels      = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows);
  auto check       = [&](auto data) {
    float inertia = 0;
    cuvs::cluster::kmeans::experimental::fit_predict(
      handle, params, data, centroids.view(), labels.view(), raft::make_host_scalar_view(&inertia));
    raft::resource::sync_stream(handle);
    EXPECT_NEAR(inertia, lloyd_inertia, 0.01 * lloyd_inertia);
  };

  try {
    check(X);
    check(raft::make_const_mdspan(X_half.view()));
  } catch (const raft::logic_error& e) {
    if (std::string{e.what()}.find("SuperKMeans pruning kernel is unavailable") !=
        std::string::npos) {
      GTEST_SKIP() << e.what();
    }
    throw;
  }
}

INSTANTIATE_TEST_SUITE_P(DimensionTails,
                         KmeansSuperKMeansPruned,
                         ::testing::Values(kDim, kDim + kRowAlignmentBytes / sizeof(half)));

TEST(KmeansSuperKMeans, ShrinksBatchWithLimitedWorkspace)
{
  constexpr int64_t n_rows              = 64 * 1024 + 1;
  constexpr std::size_t workspace_bytes = 32 * 1024 * 1024;
  raft::handle_t handle;
  // The FP16 row prefixes alone would consume the entire pool in a single batch.
  raft::resource::set_workspace_to_pool_resource(handle, workspace_bytes);
  auto X         = raft::make_device_matrix<float, int64_t>(handle, n_rows, kDim);
  auto centroids = raft::make_device_matrix<float, int64_t>(handle, kClusters, kDim);
  RAFT_CUDA_TRY(cudaMemsetAsync(
    X.data_handle(), 0, X.size() * sizeof(float), raft::resource::get_cuda_stream(handle).get()));

  cuvs::cluster::kmeans::experimental::superkmeans_params params;
  params.n_iters = 2;
  float inertia  = -1;
  try {
    cuvs::cluster::kmeans::experimental::fit(handle,
                                             params,
                                             raft::make_const_mdspan(X.view()),
                                             centroids.view(),
                                             raft::make_host_scalar_view(&inertia));
  } catch (const raft::logic_error& e) {
    if (std::string{e.what()}.find("SuperKMeans pruning kernel is unavailable") !=
        std::string::npos) {
      GTEST_SKIP() << e.what();
    }
    throw;
  }
  raft::resource::sync_stream(handle);
  EXPECT_EQ(inertia, 0.0f);
}

TEST(KmeansSuperKMeans, HalfCentroidCopyOutsideRowBatchBudget)
{
  constexpr int64_t n_rows      = kClusters + 3;
  constexpr auto centroid_bytes = n_rows * kDim * sizeof(half);
  raft::handle_t handle;
  // The pool fits the copy and row scratch, but the copy alone exceeds the old batch budget.
  raft::resource::set_workspace_to_pool_resource(handle, 3 * centroid_bytes + 64 * 1024);
  auto X         = raft::make_device_matrix<half, int64_t>(handle, n_rows, kDim);
  auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_rows, kDim);
  RAFT_CUDA_TRY(cudaMemsetAsync(
    X.data_handle(), 0, X.size() * sizeof(half), raft::resource::get_cuda_stream(handle).get()));

  cuvs::cluster::kmeans::experimental::superkmeans_params params;
  params.n_iters = 1;
  float inertia  = -1;
  try {
    cuvs::cluster::kmeans::experimental::fit(handle,
                                             params,
                                             raft::make_const_mdspan(X.view()),
                                             centroids.view(),
                                             raft::make_host_scalar_view(&inertia));
  } catch (const raft::logic_error& e) {
    if (std::string{e.what()}.find("SuperKMeans pruning kernel is unavailable") !=
        std::string::npos) {
      GTEST_SKIP() << e.what();
    }
    throw;
  }
  raft::resource::sync_stream(handle);
  EXPECT_EQ(inertia, 0.0f);
}

TEST(KmeansSuperKMeans, PredictAcceptsUnalignedInputs)
{
  constexpr int64_t n_rows     = 5;
  constexpr int64_t n_clusters = 2;
  raft::handle_t handle;
  auto stream  = raft::resource::get_cuda_stream(handle);
  auto rows    = raft::make_device_vector<float, int64_t>(handle, n_rows * kDim + 1);
  auto centers = raft::make_device_vector<float, int64_t>(handle, n_clusters * kDim + 1);
  auto labels  = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows + 2);
  const std::vector<float> h_rows(rows.size(), 0.0f);
  std::vector<float> h_centers(centers.size(), 0.0f);
  std::vector<uint32_t> h_labels(labels.size(), 0);
  std::fill_n(h_centers.begin() + 1, kDim, 1.0f);
  raft::copy(rows.data_handle(), h_rows.data(), rows.size(), stream);
  raft::copy(centers.data_handle(), h_centers.data(), centers.size(), stream);
  raft::copy(labels.data_handle(), h_labels.data(), labels.size(), stream);

  auto X =
    raft::make_device_matrix_view<const float, int64_t>(rows.data_handle() + 1, n_rows, kDim);
  auto C = raft::make_device_matrix_view<const float, int64_t>(
    centers.data_handle() + 1, n_clusters, kDim);
  auto output = raft::make_device_vector_view<uint32_t, int64_t>(labels.data_handle() + 1, n_rows);
  cuvs::cluster::kmeans::experimental::superkmeans_params params;
  cuvs::cluster::kmeans::experimental::predict(handle, params, X, C, output);

  raft::copy(h_labels.data(), labels.data_handle(), labels.size(), stream);
  raft::resource::sync_stream(handle);
  EXPECT_EQ(h_labels, (std::vector<uint32_t>{0, 1, 1, 1, 1, 1, 0}));
}

TEST(KmeansSuperKMeans, AlignmentRequirements)
{
  constexpr int64_t n_rows = 1024;
  raft::handle_t handle;
  auto check = [&](auto value) {
    using T      = decltype(value);
    auto storage = raft::make_device_vector<T, int64_t>(handle, n_rows * kDim + 1);
    auto centers = raft::make_device_vector<float, int64_t>(handle, kClusters * kDim + 1);
    auto labels  = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows);
    cuvs::cluster::kmeans::experimental::superkmeans_params params;
    for (auto [row_offset, centroid_offset] : {std::pair{1, 0}, std::pair{0, 1}}) {
      SCOPED_TRACE(sizeof(T));
      SCOPED_TRACE(row_offset);
      SCOPED_TRACE(centroid_offset);
      auto X = raft::make_device_matrix_view<const T, int64_t>(
        storage.data_handle() + row_offset, n_rows, kDim);
      auto C = raft::make_device_matrix_view<float, int64_t>(
        centers.data_handle() + centroid_offset, kClusters, kDim);
      EXPECT_THROW(
        cuvs::cluster::kmeans::experimental::fit_predict(handle, params, X, C, labels.view()),
        raft::logic_error);
    }
  };
  check(float{});
  check(half{});
}

TEST(KmeansSuperKMeans, RejectsUnprunableShape)
{
  raft::handle_t handle;
  cuvs::cluster::kmeans::experimental::superkmeans_params params;
  for (auto [dim, n_clusters] :
       {std::pair<int64_t, int64_t>{1024, kClusters}, std::pair<int64_t, int64_t>{kDim, 256}}) {
    SCOPED_TRACE(dim);
    SCOPED_TRACE(n_clusters);
    auto X         = raft::make_device_matrix<float, int64_t>(handle, 1000, dim);
    auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, dim);
    RAFT_CUDA_TRY(cudaMemsetAsync(
      X.data_handle(), 0, X.size() * sizeof(float), raft::resource::get_cuda_stream(handle).get()));
    EXPECT_THROW(cuvs::cluster::kmeans::experimental::fit(
                   handle, params, raft::make_const_mdspan(X.view()), centroids.view()),
                 raft::logic_error);
  }
}

TEST(KmeansSuperKMeans, RejectsUnsupported)
{
  raft::handle_t handle;
  cuvs::cluster::kmeans::experimental::superkmeans_params params;
  auto X         = raft::make_device_matrix<float, int64_t>(handle, 1000, kDim);
  auto centroids = raft::make_device_matrix<float, int64_t>(handle, kClusters, kDim);
  params.metric  = cuvs::distance::DistanceType::InnerProduct;
  EXPECT_THROW(cuvs::cluster::kmeans::experimental::fit(
                 handle, params, raft::make_const_mdspan(X.view()), centroids.view()),
               raft::logic_error);
  auto labels = raft::make_device_vector<uint32_t, int64_t>(handle, X.extent(0));
  EXPECT_THROW(
    cuvs::cluster::kmeans::experimental::predict(handle,
                                                 params,
                                                 raft::make_const_mdspan(X.view()),
                                                 raft::make_const_mdspan(centroids.view()),
                                                 labels.view()),
    raft::logic_error);

  params.metric                        = cuvs::distance::DistanceType::L2Expanded;
  constexpr int64_t invalid_stride_dim = kDim + 1;
  auto X_odd = raft::make_device_matrix<float, int64_t>(handle, 1000, invalid_stride_dim);
  auto C_odd = raft::make_device_matrix<float, int64_t>(handle, 300, invalid_stride_dim);
  EXPECT_THROW(cuvs::cluster::kmeans::experimental::fit(
                 handle, params, raft::make_const_mdspan(X_odd.view()), C_odd.view()),
               raft::logic_error);
  auto too_many = raft::make_device_matrix<float, int64_t>(handle, 1001, kDim);
  EXPECT_THROW(cuvs::cluster::kmeans::experimental::fit(
                 handle, params, raft::make_const_mdspan(X.view()), too_many.view()),
               raft::logic_error);

  params.n_iters = 0;
  EXPECT_THROW(cuvs::cluster::kmeans::experimental::fit(
                 handle, params, raft::make_const_mdspan(X.view()), centroids.view()),
               raft::logic_error);
}

TEST(KmeansSuperKMeans, ValidatesShapes)
{
  constexpr int64_t n_rows = 1024;
  raft::handle_t handle;
  cuvs::cluster::kmeans::experimental::superkmeans_params params;
  auto X         = raft::make_device_matrix<float, int64_t>(handle, n_rows, kDim);
  auto centroids = raft::make_device_matrix<float, int64_t>(handle, kClusters, kDim);
  auto labels    = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows);
  auto rows      = raft::make_const_mdspan(X.view());
  auto bad_centroids =
    raft::make_device_matrix_view<float, int64_t>(centroids.data_handle(), kClusters, kDim - 1);
  auto bad_labels =
    raft::make_device_vector_view<uint32_t, int64_t>(labels.data_handle(), n_rows - 1);
  const auto check = [&](auto centers, auto output) {
    EXPECT_THROW(
      cuvs::cluster::kmeans::experimental::fit_predict(handle, params, rows, centers, output),
      raft::logic_error);
    EXPECT_THROW(cuvs::cluster::kmeans::experimental::predict(
                   handle, params, rows, raft::make_const_mdspan(centers), output),
                 raft::logic_error);
  };
  check(bad_centroids, labels.view());
  check(centroids.view(), bad_labels);

  auto empty_rows   = raft::make_device_matrix_view<const float, int64_t>(nullptr, 0, kDim);
  auto empty_labels = raft::make_device_vector_view<uint32_t, int64_t>(nullptr, 0);
  EXPECT_NO_THROW(cuvs::cluster::kmeans::experimental::predict(
    handle, params, empty_rows, raft::make_const_mdspan(centroids.view()), empty_labels));
}

}  // namespace cuvs
