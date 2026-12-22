/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../src/cluster/detail/kmeans_balanced.cuh"
#include "../test_utils.h"

#include <cuvs/cluster/kmeans.hpp>

#include <raft/core/handle.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/unary_op.cuh>
#include <raft/random/make_blobs.cuh>
#include <raft/random/rng.cuh>
#include <raft/stats/adjusted_rand_index.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <thrust/fill.h>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <vector>

/* This test takes advantage of the fact that make_blobs generates balanced clusters.
 * It doesn't currently test whether the algorithm can make balanced clusters with an imbalanced
 * dataset.
 */

namespace cuvs {

template <typename MathT, typename IdxT>
struct KmeansBalancedInputs {
  IdxT n_rows;
  IdxT n_cols;
  IdxT n_clusters;
  cuvs::cluster::kmeans::balanced_params kb_params;
  MathT tol;
};

template <typename MathT, typename IdxT>
::std::ostream& operator<<(::std::ostream& os, const KmeansBalancedInputs<MathT, IdxT>& p)
{
  os << "{ " << p.n_rows << ", " << p.n_cols << ", " << p.n_clusters << ", " << p.kb_params.n_iters
     << static_cast<int>(p.kb_params.metric) << '}';
  return os;
}

template <typename DataT,
          typename MathT,
          typename LabelT,
          typename IdxT,
          typename MappingOpT,
          bool SeparateFitPredict>
class KmeansBalancedTest : public ::testing::TestWithParam<KmeansBalancedInputs<MathT, IdxT>> {
 protected:
  KmeansBalancedTest()
    : stream(raft::resource::get_cuda_stream(handle).get()),
      d_labels(0, stream),
      d_labels_ref(0, stream),
      d_centroids(0, stream)
  {
  }

  void basicTest()
  {
    MappingOpT op{};

    auto p = ::testing::TestWithParam<KmeansBalancedInputs<MathT, IdxT>>::GetParam();

    auto X           = raft::make_device_matrix<DataT, IdxT>(handle, p.n_rows, p.n_cols);
    auto blob_labels = raft::make_device_vector<IdxT, IdxT>(handle, p.n_rows);

    MathT* blobs_ptr;
    rmm::device_uvector<MathT> blobs(0, stream);
    if constexpr (!std::is_same_v<DataT, MathT>) {
      blobs.resize(p.n_rows * p.n_cols, stream);
      blobs_ptr = blobs.data();
    } else {
      blobs_ptr = X.data_handle();
    }

    raft::random::make_blobs<MathT, IdxT>(blobs_ptr,
                                          blob_labels.data_handle(),
                                          p.n_rows,
                                          p.n_cols,
                                          p.n_clusters,
                                          stream,
                                          true,
                                          nullptr,
                                          nullptr,
                                          MathT{0.1},
                                          true,
                                          MathT{-1},
                                          MathT{1},
                                          (uint64_t)1234);

    // Convert blobs dataset to DataT if necessary
    if constexpr (!std::is_same_v<DataT, MathT>) {
      raft::linalg::unaryOp(
        X.data_handle(), blobs.data(), p.n_rows * p.n_cols, op.reverse_op, stream);
      // Free the MathT staging copy now; keeping it alive during clustering more than
      // quadruples the peak device memory for the int8 cases.
      blobs.resize(0, stream);
      blobs.shrink_to_fit(stream);
    }

    d_labels.resize(p.n_rows, stream);
    d_labels_ref.resize(p.n_rows, stream);
    d_centroids.resize(p.n_clusters * p.n_cols, stream);

    raft::linalg::unaryOp(
      d_labels_ref.data(), blob_labels.data_handle(), p.n_rows, raft::cast_op<LabelT>(), stream);

    auto X_view =
      raft::make_device_matrix_view<const DataT, IdxT>(X.data_handle(), X.extent(0), X.extent(1));
    auto d_centroids_view =
      raft::make_device_matrix_view<MathT, IdxT>(d_centroids.data(), p.n_clusters, p.n_cols);
    auto d_labels_view = raft::make_device_vector_view<LabelT, IdxT>(d_labels.data(), p.n_rows);

    if constexpr (SeparateFitPredict) {
      cuvs::cluster::kmeans::fit(handle, p.kb_params, X_view, d_centroids_view);
      cuvs::cluster::kmeans::predict(
        handle, p.kb_params, X_view, raft::make_const_mdspan(d_centroids_view), d_labels_view);
    } else {
      cuvs::cluster::kmeans::fit_predict(
        handle, p.kb_params, X_view, d_centroids_view, d_labels_view);
    }

    raft::resource::sync_stream(handle, stream);

    score = raft::stats::adjusted_rand_index(d_labels_ref.data(),
                                             d_labels.data(),
                                             p.n_rows,
                                             raft::resource::get_cuda_stream(handle).get());

    if (score < 1.0) {
      std::stringstream ss;
      ss << "Expected: " << raft::arr2Str(d_labels_ref.data(), 25, "d_labels_ref", stream);
      std::cout << (ss.str().c_str()) << '\n';
      ss.str(std::string());
      ss << "Actual: " << raft::arr2Str(d_labels.data(), 25, "d_labels", stream);
      std::cout << (ss.str().c_str()) << '\n';
      std::cout << "Score = " << score << '\n';
    }
  }

  void SetUp() override { basicTest(); }

 protected:
  raft::handle_t handle;
  cudaStream_t stream;
  rmm::device_uvector<LabelT> d_labels;
  rmm::device_uvector<LabelT> d_labels_ref;
  rmm::device_uvector<MathT> d_centroids;
  double score;
};

template <typename MathT, typename IdxT>
std::vector<KmeansBalancedInputs<MathT, IdxT>> get_kmeans_balanced_inputs()
{
  std::vector<KmeansBalancedInputs<MathT, IdxT>> out;
  KmeansBalancedInputs<MathT, IdxT> p;
  p.kb_params.n_iters = 20;
  p.kb_params.metric  = cuvs::distance::DistanceType::L2Expanded;
  p.tol               = MathT{0.0001};
  std::vector<std::tuple<size_t, size_t, size_t>> row_cols_k = {
    {1000, 32, 5},
    {1000, 100, 20},
    {10000, 32, 10},
    {10000, 100, 50},
    {10000, 500, 100},
    {1000000, 128, 10},
    {10000000, 128, 10},
  };
  for (auto& rck : row_cols_k) {
    p.n_rows     = static_cast<IdxT>(std::get<0>(rck));
    p.n_cols     = static_cast<IdxT>(std::get<1>(rck));
    p.n_clusters = static_cast<IdxT>(std::get<2>(rck));
    out.push_back(p);
  }
  return out;
}

template <typename MathT, typename IdxT>
std::vector<KmeansBalancedInputs<MathT, IdxT>> get_kmeans_balanced_cosine_inputs()
{
  std::vector<KmeansBalancedInputs<MathT, IdxT>> out;
  KmeansBalancedInputs<MathT, IdxT> p;
  p.kb_params.n_iters = 20;
  p.kb_params.metric  = cuvs::distance::DistanceType::CosineExpanded;
  p.tol               = MathT{0.0001};
  std::vector<std::tuple<size_t, size_t, size_t>> row_cols_k = {
    {1000, 32, 5},
    {1000, 100, 20},
    {10000, 32, 10},
    {10000, 100, 50},
  };
  for (auto& rck : row_cols_k) {
    p.n_rows     = static_cast<IdxT>(std::get<0>(rck));
    p.n_cols     = static_cast<IdxT>(std::get<1>(rck));
    p.n_clusters = static_cast<IdxT>(std::get<2>(rck));
    out.push_back(p);
  }
  return out;
}

const auto inputsf_i32 = get_kmeans_balanced_inputs<float, int>();
// const auto inputsd_i32 = get_kmeans_balanced_inputs<double, int>();
const auto inputsf_i64 = get_kmeans_balanced_inputs<float, int64_t>();
// const auto inputsd_i64 = get_kmeans_balanced_inputs<double, int64_t>();
const auto inputsf_cosine_i32 = get_kmeans_balanced_cosine_inputs<float, int>();
const std::vector<KmeansBalancedInputs<float, int64_t>> inputsh_i64 = [] {
  KmeansBalancedInputs<float, int64_t> l2{};
  l2.n_rows               = 1000;
  l2.n_cols               = 32;
  l2.n_clusters           = 5;
  l2.kb_params.n_iters    = 20;
  l2.kb_params.metric     = cuvs::distance::DistanceType::L2Expanded;
  l2.tol                  = 0.001f;
  auto cosine             = l2;
  cosine.kb_params.metric = cuvs::distance::DistanceType::CosineExpanded;
  return std::vector<KmeansBalancedInputs<float, int64_t>>{l2, cosine};
}();

struct half_to_float {
  raft::cast_op<half> reverse_op{};
  RAFT_INLINE_FUNCTION float operator()(half value) const { return static_cast<float>(value); }
};

#define KB_TEST(test_type, test_name, test_inputs)         \
  typedef RAFT_DEPAREN(test_type) test_name;               \
  TEST_P(test_name, Result) { ASSERT_TRUE(score == 1.0); } \
  INSTANTIATE_TEST_CASE_P(KmeansBalancedTests, test_name, ::testing::ValuesIn(test_inputs))

/*
 * First set of tests: no conversion
 */

KB_TEST((KmeansBalancedTest<float, float, uint32_t, int, raft::identity_op, false>),
        KmeansBalancedTestFFU32I32,
        inputsf_i32);
KB_TEST((KmeansBalancedTest<float, float, int, int, raft::identity_op, true>),
        KmeansBalancedTestFFI32I32_SEP,
        inputsf_i32);
// KB_TEST((KmeansBalancedTest<double, double, uint32_t, int, raft::identity_op>),
//         KmeansBalancedTestDDU32I32,
//         inputsd_i32);
KB_TEST((KmeansBalancedTest<float, float, uint32_t, int64_t, raft::identity_op, false>),
        KmeansBalancedTestFFU32I64,
        inputsf_i64);
KB_TEST((KmeansBalancedTest<float, float, int, int64_t, raft::identity_op, true>),
        KmeansBalancedTestFFI32I64_SEP,
        inputsf_i64);
// KB_TEST((KmeansBalancedTest<double, double, uint32_t, int64_t, raft::identity_op>),
//         KmeansBalancedTestDDU32I64,
//         inputsd_i64);
// KB_TEST((KmeansBalancedTest<float, float, int, int, raft::identity_op>),
//         KmeansBalancedTestFFI32I32,
//         inputsf_i32);
// KB_TEST((KmeansBalancedTest<float, float, int, int64_t, raft::identity_op>),
//         KmeansBalancedTestFFI32I64,
//         inputsf_i64);
// KB_TEST((KmeansBalancedTest<float, float, int64_t, int, raft::identity_op>),
//         KmeansBalancedTestFFI64I32,
//         inputsf_i32);
// KB_TEST((KmeansBalancedTest<float, float, int64_t, int64_t, raft::identity_op>),
//         KmeansBalancedTestFFI64I64,
//         inputsf_i64);
KB_TEST((KmeansBalancedTest<float, float, uint32_t, int, raft::identity_op, false>),
        KmeansBalancedTestCosineFFU32I32,
        inputsf_cosine_i32);

/*
 * Second set of tests: integer dataset with conversion
 */

template <typename DataT, typename MathT>
struct i2f_scaler {
  // Note: with a scaling factor of 42, and generating blobs with centers between -1 and 1 with a
  // standard deviation of 0.1, it's statistically very unlikely that we'd overflow
  const raft::compose_op<raft::div_const_op<MathT>, raft::cast_op<MathT>> op{
    raft::div_const_op<MathT>{42}, raft::cast_op<MathT>{}};
  const raft::compose_op<raft::cast_op<DataT>, raft::mul_const_op<MathT>> reverse_op{
    raft::cast_op<DataT>{}, raft::mul_const_op<MathT>{42}};

  RAFT_INLINE_FUNCTION auto operator()(const DataT& x) const { return op(x); };
};

KB_TEST((KmeansBalancedTest<half, float, uint32_t, int64_t, half_to_float, true>),
        KmeansBalancedTestHFU32I64_SEP,
        inputsh_i64);

KB_TEST((KmeansBalancedTest<int8_t, float, uint32_t, int, i2f_scaler<int8_t, float>, false>),
        KmeansBalancedTestFI8U32I32,
        inputsf_i32);
KB_TEST((KmeansBalancedTest<int8_t, float, int, int, i2f_scaler<int8_t, float>, true>),
        KmeansBalancedTestFI8I32I32_SEP,
        inputsf_i32);

/*
 * The balancing step must pick the same donor points for identical inputs: they may depend neither
 * on the order in which the GPU runs the warps nor on how many fits ran before in the process.
 * Most rows are packed in a few clusters and many clusters are empty, so that many receivers need a
 * donor.
 */
void check_adjust_centers_reproducible(cuvs::cluster::kmeans::balanced_donor_selection donor)
{
  raft::resources handle;
  auto stream           = raft::resource::get_cuda_stream(handle);
  const int64_t n_rows  = 10007;
  const int64_t dim     = 8;
  const int64_t n_lists = 200;
  auto dataset          = raft::make_device_matrix<float, int64_t>(handle, n_rows, dim);
  raft::random::RngState rng(1234ULL);
  raft::random::uniform(handle, rng, dataset.data_handle(), n_rows * dim, -1.0f, 1.0f);
  std::vector<float> h_centers(n_lists * dim);
  for (size_t i = 0; i < h_centers.size(); i++) {
    h_centers[i] = static_cast<float>(i % 97) / 97.0f;
  }

  // 95% of the rows in clusters [0, 10), the rest spread over [10, 60); clusters [60, 200) empty.
  std::vector<uint32_t> h_labels(n_rows);
  std::vector<uint32_t> h_sizes(n_lists, 0);
  for (int64_t i = 0; i < n_rows; i++) {
    h_labels[i] = i < n_rows * 95 / 100 ? i % 10 : 10 + i % 50;
    h_sizes[h_labels[i]]++;
  }
  auto labels = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows);
  auto sizes  = raft::make_device_vector<uint32_t, int64_t>(handle, n_lists);
  raft::update_device(labels.data_handle(), h_labels.data(), n_rows, stream);
  raft::update_device(sizes.data_handle(), h_sizes.data(), n_lists, stream);

  const bool random     = donor == cuvs::cluster::kmeans::balanced_donor_selection::Random;
  const float lower_tol = random ? 0.25f : 0.7f;
  const float upper_tol = random ? 4.0f : 1.5f;
  const float offset    = random ? 0.05f : 0.2f;

  std::vector<std::vector<float>> results;
  for (int run = 0; run < 3; run++) {
    auto centers = raft::make_device_matrix<float, int64_t>(handle, n_lists, dim);
    raft::update_device(centers.data_handle(), h_centers.data(), h_centers.size(), stream);
    bool adjusted =
      cuvs::cluster::kmeans::detail::adjust_centers(handle,
                                                    centers.data_handle(),
                                                    n_lists,
                                                    dim,
                                                    dataset.data_handle(),
                                                    n_rows,
                                                    labels.data_handle(),
                                                    sizes.data_handle(),
                                                    lower_tol,
                                                    upper_tol,
                                                    offset,
                                                    donor,
                                                    /*balancing_step=*/3u,
                                                    raft::identity_op{},
                                                    rmm::mr::get_current_device_resource_ref());
    ASSERT_TRUE(adjusted);
    std::vector<float> h(centers.size());
    raft::update_host(h.data(), centers.data_handle(), h.size(), stream);
    raft::resource::sync_stream(handle);
    results.push_back(std::move(h));
  }
  // Both strategies move (at least) the first 60 empty clusters.
  for (int64_t c = 60; c < 120; c++) {
    ASSERT_NE(0, std::memcmp(&results[0][c * dim], &h_centers[c * dim], dim * sizeof(float)))
      << "cluster " << c << " was not moved";
  }
  for (int run = 1; run < 3; run++) {
    ASSERT_EQ(
      0, std::memcmp(results[0].data(), results[run].data(), results[0].size() * sizeof(float)))
      << "adjust_centers moved the centers differently for identical inputs (call " << run << ")";
  }
}

TEST(KmeansBalancedAdjustCenters, ReproducibleSizeSorted)
{
  check_adjust_centers_reproducible(cuvs::cluster::kmeans::balanced_donor_selection::SizeSorted);
}

TEST(KmeansBalancedAdjustCenters, ReproducibleRandomDonor)
{
  check_adjust_centers_reproducible(cuvs::cluster::kmeans::balanced_donor_selection::Random);
}

/*
 * With 109 rows in 10 clusters the rounded-down average size is 10, but the receiver threshold is
 * 10.9 * 0.99. Clusters 0-8 (10 rows each) are receivers and must not be used as donors, because
 * other warps overwrite their centers. Only cluster 9 (19 rows) may donate, so every receiver
 * center must be computed from the original center of cluster 9 and one of its rows.
 */
TEST(KmeansBalancedAdjustCenters, RandomDonorExcludesReceivers)
{
  raft::resources handle;
  auto stream              = raft::resource::get_cuda_stream(handle);
  const int64_t n_rows     = 109;
  const int64_t dim        = 4;
  const int64_t n_clusters = 10;
  const float offset       = 0.5f;
  std::vector<float> h_data(n_rows * dim);
  for (size_t i = 0; i < h_data.size(); i++) {
    h_data[i] = 1000.0f + static_cast<float>(i);
  }
  std::vector<float> h_centers(n_clusters * dim);
  for (size_t i = 0; i < h_centers.size(); i++) {
    h_centers[i] = static_cast<float>(100 * (i / dim) + i % dim);
  }
  std::vector<uint32_t> h_labels(n_rows);
  std::vector<uint32_t> h_sizes(n_clusters, 0);
  for (int64_t i = 0; i < n_rows; i++) {
    h_labels[i] = i < 90 ? i / 10 : 9;
    h_sizes[h_labels[i]]++;
  }
  auto dataset = raft::make_device_matrix<float, int64_t>(handle, n_rows, dim);
  auto centers = raft::make_device_matrix<float, int64_t>(handle, n_clusters, dim);
  auto labels  = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows);
  auto sizes   = raft::make_device_vector<uint32_t, int64_t>(handle, n_clusters);
  raft::update_device(dataset.data_handle(), h_data.data(), h_data.size(), stream);
  raft::update_device(centers.data_handle(), h_centers.data(), h_centers.size(), stream);
  raft::update_device(labels.data_handle(), h_labels.data(), n_rows, stream);
  raft::update_device(sizes.data_handle(), h_sizes.data(), n_clusters, stream);

  for (uint32_t step = 0; step < 4; step++) {
    SCOPED_TRACE(step);
    raft::update_device(centers.data_handle(), h_centers.data(), h_centers.size(), stream);
    ASSERT_TRUE(cuvs::cluster::kmeans::detail::adjust_centers(
      handle,
      centers.data_handle(),
      n_clusters,
      dim,
      dataset.data_handle(),
      n_rows,
      labels.data_handle(),
      sizes.data_handle(),
      0.99f,
      4.0f,
      offset,
      cuvs::cluster::kmeans::balanced_donor_selection::Random,
      step,
      raft::identity_op{},
      rmm::mr::get_current_device_resource_ref()));
    std::vector<float> h(centers.size());
    raft::update_host(h.data(), centers.data_handle(), h.size(), stream);
    raft::resource::sync_stream(handle);
    for (int64_t d = 0; d < dim; d++) {
      ASSERT_EQ(h[9 * dim + d], h_centers[9 * dim + d]) << "the donor center changed";
    }
    for (int64_t receiver = 0; receiver < 9; receiver++) {
      bool from_donor = false;
      for (int64_t row = 90; row < n_rows && !from_donor; row++) {
        from_donor = true;
        for (int64_t d = 0; d < dim; d++) {
          auto c = h_centers[9 * dim + d];
          from_donor &=
            std::abs(h[receiver * dim + d] - (c + offset * (h_data[row * dim + d] - c))) < 1e-3f;
        }
      }
      EXPECT_TRUE(from_donor) << "receiver " << receiver
                              << " did not take its donor from cluster 9";
    }
  }
}

TEST(KmeansBalancedBinary, PredictMatchesExpandedInput)
{
  raft::resources handle;
  auto stream                  = raft::resource::get_cuda_stream(handle);
  constexpr int64_t n_rows     = 97;
  constexpr int64_t n_clusters = 7;
  for (int64_t packed_dim : {int64_t{1}, int64_t{3}, int64_t{192}}) {
    SCOPED_TRACE(packed_dim);
    const int64_t dim = packed_dim * 8;
    std::vector<uint8_t> packed(n_rows * packed_dim);
    std::vector<float> expanded(n_rows * dim);
    std::vector<float> centers(n_clusters * dim);
    for (size_t i = 0; i < packed.size(); ++i) {
      packed[i] = uint8_t((i * 73 + i / 7 + 19) % 256);
    }
    for (size_t i = 0; i < expanded.size(); ++i) {
      expanded[i] = ((packed[i / 8] >> (i % 8)) & 1) ? 1.0f : -1.0f;
    }
    for (size_t i = 0; i < centers.size(); ++i) {
      centers[i] = (int((i * 19 + i / dim * 5) % 31) - 15) / 16.0f;
    }
    auto X          = raft::make_device_matrix<uint8_t, int64_t>(handle, n_rows, packed_dim);
    auto X_expanded = raft::make_device_matrix<float, int64_t>(handle, n_rows, dim);
    auto C          = raft::make_device_matrix<float, int64_t>(handle, n_clusters, dim);
    auto labels     = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows);
    auto expected   = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows);
    raft::update_device(X.data_handle(), packed.data(), packed.size(), stream);
    raft::update_device(X_expanded.data_handle(), expanded.data(), expanded.size(), stream);
    raft::update_device(C.data_handle(), centers.data(), centers.size(), stream);
    for (auto metric : {cuvs::distance::DistanceType::L2Expanded,
                        cuvs::distance::DistanceType::L2SqrtExpanded,
                        cuvs::distance::DistanceType::InnerProduct}) {
      SCOPED_TRACE(int(metric));
      cuvs::cluster::kmeans::balanced_params params;
      params.metric           = metric;
      params.is_packed_binary = true;
      cuvs::cluster::kmeans::predict(handle,
                                     params,
                                     raft::make_const_mdspan(X.view()),
                                     raft::make_const_mdspan(C.view()),
                                     labels.view());
      params.is_packed_binary = false;
      cuvs::cluster::kmeans::predict(handle,
                                     params,
                                     raft::make_const_mdspan(X_expanded.view()),
                                     raft::make_const_mdspan(C.view()),
                                     expected.view());
      std::vector<uint32_t> actual_labels(n_rows), expected_labels(n_rows);
      raft::update_host(actual_labels.data(), labels.data_handle(), n_rows, stream);
      raft::update_host(expected_labels.data(), expected.data_handle(), n_rows, stream);
      raft::resource::sync_stream(handle);
      EXPECT_EQ(actual_labels, expected_labels);
    }
  }
}

TEST(KmeansBalancedBinary, HierarchicalCentersPreserveEveryExpandedCoordinate)
{
  raft::resources handle;
  auto stream              = raft::resource::get_cuda_stream(handle);
  constexpr int64_t n_rows = 4096, packed_dim = 32, dim = 256, n_clusters = 256;
  std::vector<uint8_t> packed(n_rows * packed_dim);
  for (int64_t row = 0; row < n_rows; ++row) {
    // Initial mesocluster labels select the low four bits of the prototype ID.
    // Within each mesocluster, fine-cluster labels select its high four bits.
    // Every true centroid therefore has an exact {-1,+1} CPU oracle, with no
    // dependence on centroid ordering or on private library symbols.
    for (int64_t byte = 0; byte < packed_dim; ++byte) {
      packed[row * packed_dim + byte] = (row & (int64_t{1} << (byte / 4))) ? 0xff : 0;
    }
  }
  auto X      = raft::make_device_matrix<uint8_t, int64_t>(handle, n_rows, packed_dim);
  auto C      = raft::make_device_matrix<float, int64_t>(handle, n_clusters, dim);
  auto labels = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows);
  raft::update_device(X.data_handle(), packed.data(), packed.size(), stream);
  raft::matrix::fill(handle, C.view(), 123.0f);
  cuvs::cluster::kmeans::balanced_params params;
  params.is_packed_binary = true;
  params.n_iters          = 1;
  cuvs::cluster::kmeans::fit(handle, params, raft::make_const_mdspan(X.view()), C.view());
  cuvs::cluster::kmeans::predict(handle,
                                 params,
                                 raft::make_const_mdspan(X.view()),
                                 raft::make_const_mdspan(C.view()),
                                 labels.view());
  std::vector<float> centers(n_clusters * dim);
  std::vector<uint32_t> actual_labels(n_rows);
  raft::update_host(centers.data(), C.data_handle(), centers.size(), stream);
  raft::update_host(actual_labels.data(), labels.data_handle(), actual_labels.size(), stream);
  raft::resource::sync_stream(handle);
  std::vector<bool> seen(n_clusters, false);
  for (int64_t row = 0; row < n_rows; ++row) {
    ASSERT_LT(actual_labels[row], n_clusters);
    seen[actual_labels[row]] = true;
    for (int64_t bit = 0; bit < dim; ++bit) {
      const auto byte = packed[row * packed_dim + bit / 8];
      ASSERT_EQ(centers[actual_labels[row] * dim + bit], ((byte >> (bit % 8)) & 1) ? 1.0f : -1.0f)
        << "row=" << row << ", bit=" << bit;
    }
  }
  EXPECT_EQ(std::count(seen.begin(), seen.end(), true), n_clusters);
}

TEST(KmeansBalancedBinary, FitAndPredictRecoverPackedClusters)
{
  raft::resources handle;
  auto stream              = raft::resource::get_cuda_stream(handle);
  constexpr int64_t n_rows = 128, packed_dim = 3, dim = 24, n_clusters = 4;
  std::vector<uint8_t> packed(n_rows * packed_dim);
  for (int64_t row = 0; row < n_rows; ++row) {
    packed[row * packed_dim]     = (row & 1) ? 0xff : 0;
    packed[row * packed_dim + 1] = (row & 2) ? 0xff : 0;
    packed[row * packed_dim + 2] = (row & 2) ? 0xa5 : 0x5a;
  }
  auto X      = raft::make_device_matrix<uint8_t, int64_t>(handle, n_rows, packed_dim);
  auto C      = raft::make_device_matrix<float, int64_t>(handle, n_clusters, dim);
  auto labels = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows);
  raft::update_device(X.data_handle(), packed.data(), packed.size(), stream);
  cuvs::cluster::kmeans::balanced_params params;
  params.is_packed_binary = true;
  params.n_iters          = 2;
  cuvs::cluster::kmeans::fit(handle, params, raft::make_const_mdspan(X.view()), C.view());
  cuvs::cluster::kmeans::predict(handle,
                                 params,
                                 raft::make_const_mdspan(X.view()),
                                 raft::make_const_mdspan(C.view()),
                                 labels.view());
  std::vector<uint32_t> actual_labels(n_rows);
  std::vector<float> centers(n_clusters * dim);
  raft::update_host(actual_labels.data(), labels.data_handle(), n_rows, stream);
  raft::update_host(centers.data(), C.data_handle(), centers.size(), stream);
  raft::resource::sync_stream(handle);
  for (int64_t row = 0; row < n_rows; ++row) {
    ASSERT_LT(actual_labels[row], n_clusters);
    for (int64_t bit = 0; bit < dim; ++bit) {
      const auto byte = packed[row * packed_dim + bit / 8];
      EXPECT_EQ(centers[actual_labels[row] * dim + bit], ((byte >> (bit % 8)) & 1) ? 1.0f : -1.0f);
    }
  }
}

TEST(KmeansBalancedBinary, IncrementalCentersMatchSinglePass)
{
  raft::resources handle;
  auto stream              = raft::resource::get_cuda_stream(handle);
  constexpr int64_t n_rows = 9, packed_dim = 3, dim = 24, n_clusters = 3;
  std::vector<uint8_t> packed(n_rows * packed_dim);
  std::vector<uint32_t> labels(n_rows);
  for (size_t i = 0; i < packed.size(); ++i) {
    packed[i] = uint8_t(i * 73 + 19);
  }
  for (int64_t row = 0; row < n_rows; ++row) {
    labels[row] = row % n_clusters;
  }
  auto X     = raft::make_device_matrix<uint8_t, int64_t>(handle, n_rows, packed_dim);
  auto L     = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows);
  auto C     = raft::make_device_matrix<float, int64_t>(handle, n_clusters, dim);
  auto sizes = raft::make_device_vector<uint32_t, int64_t>(handle, n_clusters);
  raft::update_device(X.data_handle(), packed.data(), packed.size(), stream);
  raft::update_device(L.data_handle(), labels.data(), labels.size(), stream);
  auto update = [&](int64_t offset, int64_t rows, bool reset) {
    cuvs::cluster::kmeans::detail::calc_centers_and_sizes(
      handle,
      C.data_handle(),
      sizes.data_handle(),
      n_clusters,
      packed_dim,
      X.data_handle() + offset * packed_dim,
      rows,
      L.data_handle() + offset,
      reset,
      true,
      raft::identity_op{},
      raft::resource::get_workspace_resource_ref(handle));
  };
  update(0, 4, true);
  update(4, 5, false);
  std::vector<float> actual(n_clusters * dim);
  std::vector<uint32_t> actual_sizes(n_clusters);
  raft::update_host(actual.data(), C.data_handle(), actual.size(), stream);
  raft::update_host(actual_sizes.data(), sizes.data_handle(), actual_sizes.size(), stream);
  raft::resource::sync_stream(handle);
  for (int64_t cluster = 0; cluster < n_clusters; ++cluster) {
    EXPECT_EQ(actual_sizes[cluster], 3);
    for (int64_t bit = 0; bit < dim; ++bit) {
      float expected = 0;
      for (int64_t row = cluster; row < n_rows; row += n_clusters) {
        const auto byte = packed[row * packed_dim + bit / 8];
        expected += ((byte >> (bit % 8)) & 1) ? 1.0f : -1.0f;
      }
      EXPECT_NEAR(actual[cluster * dim + bit], expected / 3.0f, 1e-6f);
    }
  }
}

/*
 * predict labels every row with a center that is nearest up to rounding, for each input type and
 * metric: FP32 rows, FP16 rows, and 8-bit rows (FP16 and 8-bit rows go through the FP16 kernel
 * where it exists; 8-bit rows are converted in several L2-sized chunks at this shape).
 */
template <typename DataT>
void check_predict_assigns_nearest(cuvs::distance::DistanceType metric)
{
  raft::resources handle;
  auto stream                = raft::resource::get_cuda_stream(handle);
  constexpr int64_t n_rows   = 80000;
  constexpr int64_t dim      = 256;
  constexpr int64_t n_center = 16;
  std::mt19937 gen(42);

  // Values the public API maps exactly: 8-bit inputs are scaled by 1/128 (int8) or 1/256 (uint8).
  std::vector<DataT> x(n_rows * dim);
  std::vector<float> mapped(n_rows * dim);
  for (std::size_t i = 0; i < x.size(); ++i) {
    if constexpr (std::is_same_v<DataT, uint8_t>) {
      const int v = std::uniform_int_distribution<int>(0, 255)(gen);
      x[i]        = static_cast<uint8_t>(v);
      mapped[i]   = v / 256.0f;
    } else {
      const int v = std::uniform_int_distribution<int>(-127, 127)(gen);
      mapped[i]   = v / 128.0f;
      if constexpr (std::is_same_v<DataT, int8_t>) {
        x[i] = static_cast<int8_t>(v);
      } else {
        x[i] = static_cast<DataT>(mapped[i]);
      }
    }
  }
  std::vector<float> centers(n_center * dim);
  for (auto& c : centers) {
    c = std::uniform_real_distribution<float>(-1.0f, 1.0f)(gen);
  }

  auto d_x       = raft::make_device_matrix<DataT, int64_t>(handle, n_rows, dim);
  auto d_centers = raft::make_device_matrix<float, int64_t>(handle, n_center, dim);
  auto d_labels  = raft::make_device_vector<uint32_t, int64_t>(handle, n_rows);
  raft::update_device(d_x.data_handle(), x.data(), x.size(), stream);
  raft::update_device(d_centers.data_handle(), centers.data(), centers.size(), stream);
  cuvs::cluster::kmeans::balanced_params params;
  params.metric = metric;
  cuvs::cluster::kmeans::predict(handle,
                                 params,
                                 raft::make_const_mdspan(d_x.view()),
                                 raft::make_const_mdspan(d_centers.view()),
                                 d_labels.view());
  std::vector<uint32_t> labels(n_rows);
  raft::update_host(labels.data(), d_labels.data_handle(), n_rows, stream);
  raft::resource::sync_stream(handle);

  // Smaller is nearer. The tolerance covers FP16 centers and TF32 products, far below the gap to a
  // wrong center in all but near-ties.
  auto score = [&](int64_t row, int64_t center) {
    double dot = 0, xx = 0, cc = 0;
    for (int64_t j = 0; j < dim; ++j) {
      const double a = mapped[row * dim + j];
      const double b = centers[center * dim + j];
      dot += a * b;
      xx += a * a;
      cc += b * b;
    }
    switch (metric) {
      case cuvs::distance::DistanceType::InnerProduct: return -dot;
      case cuvs::distance::DistanceType::CosineExpanded: return 1 - dot / std::sqrt(xx * cc);
      default: return xx - 2 * dot + cc;
    }
  };
  const double tol   = metric == cuvs::distance::DistanceType::CosineExpanded ? 2e-3 : 5e-2;
  int64_t mislabeled = 0;
  for (int64_t row = 0; row < n_rows; ++row) {
    ASSERT_LT(labels[row], n_center);
    double best = score(row, 0);
    for (int64_t c = 1; c < n_center; ++c) {
      best = std::min(best, score(row, c));
    }
    if (score(row, labels[row]) > best + tol) { ++mislabeled; }
  }
  EXPECT_EQ(mislabeled, 0);
}

class KmeansBalancedPredictNearest : public ::testing::TestWithParam<cuvs::distance::DistanceType> {
};

TEST_P(KmeansBalancedPredictNearest, Float) { check_predict_assigns_nearest<float>(GetParam()); }
TEST_P(KmeansBalancedPredictNearest, Half) { check_predict_assigns_nearest<half>(GetParam()); }
TEST_P(KmeansBalancedPredictNearest, Int8) { check_predict_assigns_nearest<int8_t>(GetParam()); }
TEST_P(KmeansBalancedPredictNearest, Uint8) { check_predict_assigns_nearest<uint8_t>(GetParam()); }

INSTANTIATE_TEST_CASE_P(KmeansBalancedTests,
                        KmeansBalancedPredictNearest,
                        ::testing::Values(cuvs::distance::DistanceType::L2Expanded,
                                          cuvs::distance::DistanceType::CosineExpanded,
                                          cuvs::distance::DistanceType::InnerProduct));

}  // namespace cuvs
