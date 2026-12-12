/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"
#include "./knn_utils.cuh"
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/selection/select_k.hpp>

#include <cuvs/neighbors/brute_force.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/transpose.cuh>
#include <raft/matrix/init.cuh>

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <vector>

namespace cuvs::neighbors::brute_force {

template <typename T>
struct KNNInputs {
  std::vector<std::vector<T>> input;
  int k;
  std::vector<int> labels;
};

template <typename IdxT>
RAFT_KERNEL build_actual_output(
  int* output, int n_rows, int k, const int* idx_labels, const IdxT* indices)
{
  int element = threadIdx.x + blockDim.x * blockIdx.x;
  if (element >= n_rows * k) return;

  output[element] = idx_labels[indices[element]];
}

RAFT_KERNEL build_expected_output(int* output, int n_rows, int k, const int* labels)
{
  int row = threadIdx.x + blockDim.x * blockIdx.x;
  if (row >= n_rows) return;

  int cur_label = labels[row];
  for (int i = 0; i < k; i++) {
    output[row * k + i] = cur_label;
  }
}

template <typename T, typename DistT, typename IdxT>
class KNNTest : public ::testing::TestWithParam<KNNInputs<T>> {
 public:
  KNNTest()
    : params_(::testing::TestWithParam<KNNInputs<T>>::GetParam()),
      stream(raft::resource::get_cuda_stream(handle).get()),
      actual_labels_(0, stream),
      expected_labels_(0, stream),
      input_(0, stream),
      search_data_(0, stream),
      indices_(0, stream),
      distances_(0, stream),
      search_labels_(0, stream)
  {
  }

 protected:
  void testBruteForce()
  {
    raft::print_device_vector("Input array: ", input_.data(), rows_ * cols_, std::cout);
    std::cout << "K: " << k_ << std::endl;
    raft::print_device_vector("Labels array: ", search_labels_.data(), rows_, std::cout);

    auto index = raft::make_device_matrix_view<const T, IdxT, raft::row_major>(
      (const T*)(input_.data()), rows_, cols_);
    auto search = raft::make_device_matrix_view<const T, IdxT, raft::row_major>(
      (const T*)(search_data_.data()), rows_, cols_);
    auto indices =
      raft::make_device_matrix_view<IdxT, IdxT, raft::row_major>(indices_.data(), rows_, k_);
    auto distances =
      raft::make_device_matrix_view<DistT, IdxT, raft::row_major>(distances_.data(), rows_, k_);

    cuvs::neighbors::brute_force::index_params index_params;
    index_params.metric = cuvs::distance::DistanceType::L2Unexpanded;

    auto idx = cuvs::neighbors::brute_force::build(handle, index_params, index);
    cuvs::neighbors::brute_force::search_params search_params;
    cuvs::neighbors::brute_force::search(handle,
                                         search_params,
                                         idx,
                                         search,
                                         indices,
                                         distances,
                                         cuvs::neighbors::filtering::none_sample_filter{});

    build_actual_output<<<raft::ceildiv(rows_ * k_, 32), 32, 0, stream>>>(
      actual_labels_.data(), rows_, k_, search_labels_.data(), indices_.data());

    build_expected_output<<<raft::ceildiv(rows_ * k_, 32), 32, 0, stream>>>(
      expected_labels_.data(), rows_, k_, search_labels_.data());

    ASSERT_TRUE(devArrMatch(
      expected_labels_.data(), actual_labels_.data(), rows_ * k_, cuvs::Compare<int>(), stream));
  }

  void SetUp() override
  {
    rows_ = params_.input.size();
    cols_ = params_.input[0].size();
    k_    = params_.k;

    actual_labels_.resize(rows_ * k_, stream);
    expected_labels_.resize(rows_ * k_, stream);
    input_.resize(rows_ * cols_, stream);
    search_data_.resize(rows_ * cols_, stream);
    indices_.resize(rows_ * k_, stream);
    distances_.resize(rows_ * k_, stream);
    search_labels_.resize(rows_, stream);

    RAFT_CUDA_TRY(
      cudaMemsetAsync(actual_labels_.data(), 0, actual_labels_.size() * sizeof(int), stream));
    RAFT_CUDA_TRY(
      cudaMemsetAsync(expected_labels_.data(), 0, expected_labels_.size() * sizeof(int), stream));
    RAFT_CUDA_TRY(cudaMemsetAsync(input_.data(), 0, input_.size() * sizeof(T), stream));
    RAFT_CUDA_TRY(cudaMemsetAsync(search_data_.data(), 0, search_data_.size() * sizeof(T), stream));
    RAFT_CUDA_TRY(cudaMemsetAsync(indices_.data(), 0, indices_.size() * sizeof(IdxT), stream));
    RAFT_CUDA_TRY(cudaMemsetAsync(distances_.data(), 0, distances_.size() * sizeof(DistT), stream));
    RAFT_CUDA_TRY(
      cudaMemsetAsync(search_labels_.data(), 0, search_labels_.size() * sizeof(int), stream));

    std::vector<T> row_major_input;
    for (std::size_t i = 0; i < params_.input.size(); ++i) {
      for (std::size_t j = 0; j < params_.input[i].size(); ++j) {
        row_major_input.push_back(params_.input[i][j]);
      }
    }
    rmm::device_buffer input_d =
      rmm::device_buffer(row_major_input.data(), row_major_input.size() * sizeof(T), stream);
    T* input_ptr = static_cast<T*>(input_d.data());

    rmm::device_buffer labels_d =
      rmm::device_buffer(params_.labels.data(), params_.labels.size() * sizeof(int), stream);
    int* labels_ptr = static_cast<int*>(labels_d.data());

    raft::copy(input_.data(), input_ptr, rows_ * cols_, stream);
    raft::copy(search_data_.data(), input_ptr, rows_ * cols_, stream);
    raft::copy(search_labels_.data(), labels_ptr, rows_, stream);
    raft::resource::sync_stream(handle, stream);
  }

 private:
  raft::resources handle;
  cudaStream_t stream;

  KNNInputs<T> params_;
  int rows_;
  int cols_;
  rmm::device_uvector<T> input_;
  rmm::device_uvector<T> search_data_;
  rmm::device_uvector<IdxT> indices_;
  rmm::device_uvector<DistT> distances_;
  int k_;

  rmm::device_uvector<int> search_labels_;
  rmm::device_uvector<int> actual_labels_;
  rmm::device_uvector<int> expected_labels_;
};

template <typename T>
const std::vector<KNNInputs<T>> inputs = {
  // 2D
  {{
     {2.7810836, 2.550537003},
     {1.465489372, 2.362125076},
     {3.396561688, 4.400293529},
     {1.38807019, 1.850220317},
     {3.06407232, 3.005305973},
     {7.627531214, 2.759262235},
     {5.332441248, 2.088626775},
     {6.922596716, 1.77106367},
     {8.675418651, -0.242068655},
     {7.673756466, 3.508563011},
   },
   2,
   {0, 0, 0, 0, 0, 1, 1, 1, 1, 1}}};

typedef KNNTest<float, float, int64_t> KNNTest_float_int64_t;
TEST_P(KNNTest_float_int64_t, BruteForce) { this->testBruteForce(); }

typedef KNNTest<half, float, int64_t> KNNTest_half_int64_t;
TEST_P(KNNTest_half_int64_t, BruteForce) { this->testBruteForce(); }

INSTANTIATE_TEST_CASE_P(KNNTest, KNNTest_float_int64_t, ::testing::ValuesIn(inputs<float>));
INSTANTIATE_TEST_CASE_P(KNNTest, KNNTest_half_int64_t, ::testing::ValuesIn(inputs<half>));

TEST(BruteForceEqualNorms, PreservesNeighborOrdering)
{
  raft::resources handle;
  auto stream                  = raft::resource::get_cuda_stream(handle);
  constexpr int64_t n_database = 128;
  constexpr int64_t n_queries  = 1;
  constexpr int64_t dim        = 2;
  constexpr double angle_step  = 2e-3;

  std::vector<float> h_database(n_database * dim);
  for (int64_t i = 0; i < n_database; ++i) {
    auto rank               = (i * 73) % n_database;
    double angle            = static_cast<double>(rank) * angle_step;
    h_database[i * dim]     = static_cast<float>(std::cos(angle));
    h_database[i * dim + 1] = static_cast<float>(std::sin(angle));
  }
  std::vector<float> h_queries{1.0f, 0.0f};

  struct reference_neighbor {
    double squared_distance;
    int64_t index;
  };
  std::vector<reference_neighbor> reference(n_database);
  for (int64_t i = 0; i < n_database; ++i) {
    double dx    = static_cast<double>(h_queries[0]) - static_cast<double>(h_database[i * dim]);
    double dy    = static_cast<double>(h_queries[1]) - static_cast<double>(h_database[i * dim + 1]);
    reference[i] = {.squared_distance = dx * dx + dy * dy, .index = i};
  }
  std::ranges::sort(
    reference, [](const reference_neighbor& lhs, const reference_neighbor& rhs) -> bool {
      return lhs.squared_distance < rhs.squared_distance ||
             (lhs.squared_distance == rhs.squared_distance && lhs.index < rhs.index);
    });

  auto database = raft::make_device_matrix<float, int64_t>(handle, n_database, dim);
  auto queries  = raft::make_device_matrix<float, int64_t>(handle, n_queries, dim);
  raft::update_device(database.data_handle(), h_database.data(), h_database.size(), stream);
  raft::update_device(queries.data_handle(), h_queries.data(), h_queries.size(), stream);

  for (auto metric :
       {cuvs::distance::DistanceType::L2Expanded, cuvs::distance::DistanceType::L2SqrtExpanded}) {
    index_params index_params;
    index_params.metric = metric;
    auto index          = build(handle, index_params, raft::make_const_mdspan(database.view()));

    for (int64_t k : {int64_t{15}, int64_t{65}}) {
      auto neighbors = raft::make_device_matrix<int64_t, int64_t>(handle, n_queries, k);
      auto distances = raft::make_device_matrix<float, int64_t>(handle, n_queries, k);
      search(handle,
             search_params{},
             index,
             raft::make_const_mdspan(queries.view()),
             neighbors.view(),
             distances.view(),
             filtering::none_sample_filter{});

      std::vector<int64_t> h_neighbors(k);
      std::vector<float> h_distances(k);
      raft::update_host(h_neighbors.data(), neighbors.data_handle(), k, stream);
      raft::update_host(h_distances.data(), distances.data_handle(), k, stream);
      raft::resource::sync_stream(handle, stream);

      for (int64_t i = 0; i < k; ++i) {
        auto expected_distance = metric == cuvs::distance::DistanceType::L2Expanded
                                   ? reference[i].squared_distance
                                   : std::sqrt(reference[i].squared_distance);
        EXPECT_EQ(h_neighbors[i], reference[i].index)
          << "metric=" << static_cast<int>(metric) << " k=" << k << " rank=" << i;
        EXPECT_NEAR(h_distances[i],
                    expected_distance,
                    metric == cuvs::distance::DistanceType::L2Expanded ? 5e-7 : 5e-5)
          << "metric=" << static_cast<int>(metric) << " k=" << k << " rank=" << i;
      }
    }
  }
}

TEST(BruteForceSmallIndex, PadsMissingNeighbors)
{
  raft::resources handle;
  auto stream                  = raft::resource::get_cuda_stream(handle);
  constexpr int64_t n_database = 4;
  constexpr int64_t n_queries  = 5;
  constexpr int64_t k          = 6;

  // 1-d points, so the expected neighbors of each query are unambiguous.
  std::vector<float> database_x{0.0f, 1.0f, 2.0f, 3.0f};
  std::vector<float> queries_x{0.125f, 1.125f, 2.125f, 3.125f, -1.0f};
  std::vector<half> h_database(n_database);
  std::vector<half> h_queries(n_queries);
  std::ranges::transform(database_x, h_database.begin(), [](float v) { return __float2half(v); });
  std::ranges::transform(queries_x, h_queries.begin(), [](float v) { return __float2half(v); });

  auto database = raft::make_device_matrix<half, int64_t>(handle, n_database, 1);
  auto queries  = raft::make_device_matrix<half, int64_t>(handle, n_queries, 1);
  raft::update_device(database.data_handle(), h_database.data(), h_database.size(), stream);
  raft::update_device(queries.data_handle(), h_queries.data(), h_queries.size(), stream);

  index_params index_params;
  index_params.metric = cuvs::distance::DistanceType::L2Expanded;
  auto index          = build(handle, index_params, raft::make_const_mdspan(database.view()));

  auto neighbors = raft::make_device_matrix<int64_t, int64_t>(handle, n_queries, k);
  auto distances = raft::make_device_matrix<float, int64_t>(handle, n_queries, k);
  search(handle,
         search_params{},
         index,
         raft::make_const_mdspan(queries.view()),
         neighbors.view(),
         distances.view(),
         filtering::none_sample_filter{});

  std::vector<int64_t> expected_neighbors(n_queries * k, -1);
  std::vector<float> expected_distances(n_queries * k, std::numeric_limits<float>::max());
  for (int64_t q = 0; q < n_queries; ++q) {
    std::vector<int64_t> order(n_database);
    std::iota(order.begin(), order.end(), int64_t{0});
    std::ranges::sort(order, [&](int64_t lhs, int64_t rhs) -> bool {
      return std::abs(queries_x[q] - database_x[lhs]) < std::abs(queries_x[q] - database_x[rhs]);
    });
    for (int64_t i = 0; i < n_database; ++i) {
      float diff                    = queries_x[q] - database_x[order[i]];
      expected_neighbors[q * k + i] = order[i];
      expected_distances[q * k + i] = diff * diff;
    }
  }

  ASSERT_TRUE(devArrMatchHost(expected_neighbors.data(),
                              neighbors.data_handle(),
                              expected_neighbors.size(),
                              Compare<int64_t>(),
                              stream.get()));
  ASSERT_TRUE(devArrMatchHost(expected_distances.data(),
                              distances.data_handle(),
                              expected_distances.size(),
                              CompareApprox<float>(1e-4f),
                              stream.get()));
}

// int8 inputs are searched with one cuBLAS GEMM per tile; compare against exact host distances.
TEST(BruteForceInt8, MatchesHostDistances)
{
  raft::resources handle;
  auto stream = raft::resource::get_cuda_stream(handle);

  struct shape {
    int64_t n_database, n_queries, dim, k;
  };
  for (auto const& [n_database, n_queries, dim, k] :
       {shape{5000, 100, 64, 10}, shape{4999, 37, 36, 65}}) {
    std::vector<int8_t> h_database(n_database * dim);
    std::vector<int8_t> h_queries(n_queries * dim);
    // A fixed linear congruential sequence covering the whole int8 range.
    uint32_t state = 12345;
    auto next      = [&state]() {
      state = state * 1664525u + 1013904223u;
      return static_cast<int8_t>(state >> 24);
    };
    std::ranges::generate(h_database, next);
    std::ranges::generate(h_queries, next);

    auto database = raft::make_device_matrix<int8_t, int64_t>(handle, n_database, dim);
    auto queries  = raft::make_device_matrix<int8_t, int64_t>(handle, n_queries, dim);
    raft::update_device(database.data_handle(), h_database.data(), h_database.size(), stream);
    raft::update_device(queries.data_handle(), h_queries.data(), h_queries.size(), stream);

    for (auto metric : {cuvs::distance::DistanceType::L2Expanded,
                        cuvs::distance::DistanceType::L2SqrtExpanded,
                        cuvs::distance::DistanceType::L2Unexpanded,
                        cuvs::distance::DistanceType::L2SqrtUnexpanded,
                        cuvs::distance::DistanceType::InnerProduct,
                        cuvs::distance::DistanceType::CosineExpanded}) {
      index_params index_params;
      index_params.metric = metric;
      auto index          = build(handle, index_params, raft::make_const_mdspan(database.view()));

      auto neighbors = raft::make_device_matrix<int64_t, int64_t>(handle, n_queries, k);
      auto distances = raft::make_device_matrix<float, int64_t>(handle, n_queries, k);
      search(handle,
             search_params{},
             index,
             raft::make_const_mdspan(queries.view()),
             neighbors.view(),
             distances.view());

      std::vector<int64_t> h_neighbors(n_queries * k);
      std::vector<float> h_distances(n_queries * k);
      raft::update_host(h_neighbors.data(), neighbors.data_handle(), h_neighbors.size(), stream);
      raft::update_host(h_distances.data(), distances.data_handle(), h_distances.size(), stream);
      raft::resource::sync_stream(handle, stream);

      bool const select_min = cuvs::distance::is_min_close(metric);
      std::vector<double> all(n_database);
      for (int64_t q = 0; q < n_queries; ++q) {
        for (int64_t i = 0; i < n_database; ++i) {
          int64_t dot = 0, q_sq = 0, x_sq = 0;
          for (int64_t l = 0; l < dim; ++l) {
            int64_t const a = h_queries[q * dim + l];
            int64_t const b = h_database[i * dim + l];
            dot += a * b;
            q_sq += a * a;
            x_sq += b * b;
          }
          if (metric == cuvs::distance::DistanceType::InnerProduct) {
            all[i] = static_cast<double>(dot);
          } else if (metric == cuvs::distance::DistanceType::CosineExpanded) {
            all[i] = 1.0 - dot / (std::sqrt(static_cast<double>(q_sq)) *
                                  std::sqrt(static_cast<double>(x_sq)));
          } else {
            auto const sq        = static_cast<double>(q_sq + x_sq - 2 * dot);
            bool const take_sqrt = metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                                   metric == cuvs::distance::DistanceType::L2SqrtUnexpanded;
            all[i] = take_sqrt ? std::sqrt(sq) : sq;
          }
        }
        auto expected = all;
        std::ranges::sort(expected, [select_min](double lhs, double rhs) -> bool {
          return select_min ? lhs < rhs : lhs > rhs;
        });
        for (int64_t i = 0; i < k; ++i) {
          auto const got = static_cast<double>(h_distances[q * k + i]);
          // The k nearest distances, in order, and each neighbor is at the distance reported.
          ASSERT_NEAR(got, expected[i], 1e-5 * std::max(1.0, std::abs(expected[i])))
            << "metric " << cuvs::neighbors::print_metric{metric} << " query " << q << " rank "
            << i;
          auto const neighbor = h_neighbors[q * k + i];
          ASSERT_GE(neighbor, 0);
          ASSERT_LT(neighbor, n_database);
          ASSERT_NEAR(got, all[neighbor], 1e-5 * std::max(1.0, std::abs(got)));
        }
      }
    }
  }
}

// Squared L2 of int8 rows is combined in integers, so distances that differ by one stay distinct
// even when the norms are near 2^24.
TEST(BruteForceInt8, KeepsCloseDistancesDistinct)
{
  raft::resources handle;
  auto stream                  = raft::resource::get_cuda_stream(handle);
  constexpr int64_t n_database = 4;
  constexpr int64_t dim        = 1024;
  constexpr int64_t k          = 4;

  // Row i differs from the all-127 query in i components by one, so its distance is i.
  std::vector<int8_t> h_database(n_database * dim, int8_t{127});
  std::vector<int8_t> h_query(dim, int8_t{127});
  std::vector<int64_t> expected_neighbors{3, 2, 0, 1};
  for (int64_t i = 0; i < n_database; ++i) {
    for (int64_t l = 0; l < expected_neighbors[i]; ++l) {
      h_database[i * dim + l] = 126;
    }
  }
  std::vector<int64_t> order{2, 3, 1, 0};
  std::vector<float> expected_distances{0.0f, 1.0f, 2.0f, 3.0f};

  auto database = raft::make_device_matrix<int8_t, int64_t>(handle, n_database, dim);
  auto query    = raft::make_device_matrix<int8_t, int64_t>(handle, 1, dim);
  raft::update_device(database.data_handle(), h_database.data(), h_database.size(), stream);
  raft::update_device(query.data_handle(), h_query.data(), h_query.size(), stream);

  index_params index_params;
  index_params.metric = cuvs::distance::DistanceType::L2Expanded;
  auto index          = build(handle, index_params, raft::make_const_mdspan(database.view()));
  auto neighbors      = raft::make_device_matrix<int64_t, int64_t>(handle, 1, k);
  auto distances      = raft::make_device_matrix<float, int64_t>(handle, 1, k);
  search(handle,
         search_params{},
         index,
         raft::make_const_mdspan(query.view()),
         neighbors.view(),
         distances.view());

  ASSERT_TRUE(devArrMatchHost(
    order.data(), neighbors.data_handle(), order.size(), Compare<int64_t>(), stream.get()));
  ASSERT_TRUE(devArrMatchHost(expected_distances.data(),
                              distances.data_handle(),
                              expected_distances.size(),
                              Compare<float>(),
                              stream.get()));
}

// Also test with larger random inputs, including col-major inputs
struct RandomKNNInputs {
  int num_queries;
  int num_db_vecs;
  int dim;
  int k;
  cuvs::distance::DistanceType metric;
  bool row_major;
  bool host_dataset;
};

std::ostream& operator<<(std::ostream& os, const RandomKNNInputs& input)
{
  return os << "num_queries:" << input.num_queries << " num_vecs:" << input.num_db_vecs
            << " dim:" << input.dim << " k:" << input.k
            << " metric:" << cuvs::neighbors::print_metric{input.metric}
            << " row_major:" << input.row_major << " host_dataset:" << input.host_dataset;
}

template <typename T, typename DistT = T>
class RandomBruteForceKNNTest : public ::testing::TestWithParam<RandomKNNInputs> {
 public:
  RandomBruteForceKNNTest()
    : stream_(raft::resource::get_cuda_stream(handle_).get()),
      params_(::testing::TestWithParam<RandomKNNInputs>::GetParam()),
      database(params_.num_db_vecs * params_.dim, stream_),
      search_queries(params_.num_queries * params_.dim, stream_),
      cuvs_indices_(params_.num_queries * params_.k, stream_),
      cuvs_distances_(params_.num_queries * params_.k, stream_),
      ref_indices_(params_.num_queries * params_.k, stream_),
      ref_distances_(params_.num_queries * params_.k, stream_)
  {
    raft::matrix::fill(
      handle_,
      raft::make_device_matrix_view(database.data(), params_.num_db_vecs, params_.dim),
      T{0.0});
    raft::matrix::fill(
      handle_,
      raft::make_device_matrix_view(search_queries.data(), params_.num_queries, params_.dim),
      T{0.0});
    raft::matrix::fill(
      handle_,
      raft::make_device_matrix_view(cuvs_distances_.data(), params_.num_queries, params_.k),
      DistT{0.0});
    raft::matrix::fill(
      handle_,
      raft::make_device_matrix_view(ref_distances_.data(), params_.num_queries, params_.k),
      DistT{0.0});
  }

 protected:
  // Computes the expanded L2 / cosine distances between the queries A and the database B on the
  // host, writing a row-major [num_queries, num_db_vecs] matrix to d_vals.
  void cpu_distance(const T* d_A,
                    const T* d_B,
                    DistT* d_vals,
                    bool is_row_major_A,
                    bool is_row_major_B,
                    cudaStream_t stream)
  {
    int64_t const n_queries = params_.num_queries;
    int64_t const n_db      = params_.num_db_vecs;
    int64_t const dim       = params_.dim;

    std::vector<T> h_A(n_queries * dim);
    std::vector<T> h_B(n_db * dim);
    cudaMemcpyAsync(h_A.data(), d_A, h_A.size() * sizeof(T), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_B.data(), d_B, h_B.size() * sizeof(T), cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);

    auto to_dist = [](T v) -> DistT {
      if constexpr (sizeof(T) == 2) {
        return __half2float(v);
      } else {
        return v;
      }
    };

    // Convert the inputs once, storing A as [n_queries, dim] and B as [dim, n_db]. The inner loop
    // below then runs over contiguous database vectors and vectorizes, while each dot product and
    // norm is still accumulated over the dimensions in order.
    std::vector<DistT> A(n_queries * dim);
    std::vector<DistT> B(dim * n_db);
    for (int64_t i = 0; i < n_queries; ++i) {
      for (int64_t l = 0; l < dim; ++l) {
        A[i * dim + l] = to_dist(h_A[is_row_major_A ? i * dim + l : l * n_queries + i]);
      }
    }
    for (int64_t j = 0; j < n_db; ++j) {
      for (int64_t l = 0; l < dim; ++l) {
        B[l * n_db + j] = to_dist(h_B[is_row_major_B ? j * dim + l : l * n_db + j]);
      }
    }

    std::vector<DistT> norms_A(n_queries, DistT{0});
    std::vector<DistT> norms_B(n_db, DistT{0});
    for (int64_t i = 0; i < n_queries; ++i) {
      for (int64_t l = 0; l < dim; ++l) {
        norms_A[i] += A[i * dim + l] * A[i * dim + l];
      }
    }
    for (int64_t l = 0; l < dim; ++l) {
      for (int64_t j = 0; j < n_db; ++j) {
        norms_B[j] += B[l * n_db + j] * B[l * n_db + j];
      }
    }

    std::vector<DistT> h_vals(n_queries * n_db);
    // Process the database in blocks so that the block of B being reused by every query stays
    // in cache.
    constexpr int64_t kBlock = 512;
    for (int64_t j0 = 0; j0 < n_db; j0 += kBlock) {
      int64_t const nj = std::min(kBlock, n_db - j0);
      for (int64_t i = 0; i < n_queries; ++i) {
        DistT* __restrict__ out = h_vals.data() + i * n_db + j0;
        std::fill(out, out + nj, DistT{0});
        for (int64_t l = 0; l < dim; ++l) {
          DistT const a                 = A[i * dim + l];
          DistT const* __restrict__ b_l = B.data() + l * n_db + j0;
          for (int64_t jj = 0; jj < nj; ++jj) {
            out[jj] += a * b_l[jj];
          }
        }
        for (int64_t jj = 0; jj < nj; ++jj) {
          DistT const norm_A = norms_A[i];
          DistT const norm_B = norms_B[j0 + jj];
          if (params_.metric == cuvs::distance::DistanceType::L2Expanded) {
            out[jj] = DistT(-2.0) * out[jj] + norm_A + norm_B;
          } else if (params_.metric == cuvs::distance::DistanceType::L2SqrtExpanded) {
            out[jj] = std::sqrt(DistT(-2.0) * out[jj] + norm_A + norm_B);
          } else if (params_.metric == cuvs::distance::DistanceType::CosineExpanded) {
            out[jj] = DistT(1.0) - out[jj] / std::sqrt(norm_A * norm_B);
          }
        }
      }
    }
    cudaMemcpyAsync(
      d_vals, h_vals.data(), h_vals.size() * sizeof(DistT), cudaMemcpyHostToDevice, stream);
    cudaStreamSynchronize(stream);
  }

  void testBruteForce()
  {
    DistT metric_arg = 3.0;

    // calculate the naive knn, by calculating the full pairwise distances and doing a k-select
    rmm::device_uvector<DistT> temp_distances(num_db_vecs * num_queries, stream_);
    rmm::device_uvector<char> workspace(0, stream_);

    auto temp_dist = temp_distances.data();
    rmm::device_uvector<DistT> temp_row_major_dist(num_db_vecs * num_queries, stream_);

    // For the complex post processes in these algorithms, we use CPU logic to make the baseline.
    if (metric == cuvs::distance::DistanceType::L2Expanded ||
        metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
        metric == cuvs::distance::DistanceType::CosineExpanded) {
      cpu_distance(search_queries.data(),
                   database.data(),
                   temp_distances.data(),
                   params_.row_major,
                   params_.row_major,
                   stream_);
    } else {
      if (params_.row_major) {
        distance::pairwise_distance(handle_,
                                    raft::make_device_matrix_view<const T, int64_t>(
                                      search_queries.data(), params_.num_queries, params_.dim),
                                    raft::make_device_matrix_view<const T, int64_t>(
                                      database.data(), params_.num_db_vecs, params_.dim),
                                    raft::make_device_matrix_view<DistT, int64_t>(
                                      temp_distances.data(), num_queries, num_db_vecs),
                                    metric,
                                    metric_arg);

      } else {
        distance::pairwise_distance(
          handle_,
          raft::make_device_matrix_view<const T, int64_t, raft::col_major>(
            search_queries.data(), params_.num_queries, params_.dim),
          raft::make_device_matrix_view<const T, int64_t, raft::col_major>(
            database.data(), params_.num_db_vecs, params_.dim),
          raft::make_device_matrix_view<DistT, int64_t, raft::col_major>(
            temp_distances.data(), num_queries, num_db_vecs),
          metric,
          metric_arg);

        // the pairwise_distance call assumes that the inputs and outputs are all either row-major
        // or col-major - meaning we have to transpose the output back for col-major queries
        // for comparison
        raft::linalg::transpose(
          handle_, temp_dist, temp_row_major_dist.data(), num_queries, num_db_vecs, stream_);
        temp_dist = temp_row_major_dist.data();
      }
    }

    cuvs::selection::select_k(
      handle_,
      raft::make_device_matrix_view<const DistT, int64_t>(temp_dist, num_queries, num_db_vecs),
      std::nullopt,
      raft::make_device_matrix_view(ref_distances_.data(), params_.num_queries, params_.k),
      raft::make_device_matrix_view(ref_indices_.data(), params_.num_queries, params_.k),
      cuvs::distance::is_min_close(metric),
      true);

    auto indices = raft::make_device_matrix_view<int64_t, int64_t, raft::row_major>(
      cuvs_indices_.data(), params_.num_queries, params_.k);
    auto distances = raft::make_device_matrix_view<DistT, int64_t, raft::row_major>(
      cuvs_distances_.data(), params_.num_queries, params_.k);

    cuvs::neighbors::brute_force::index_params index_params;
    index_params.metric     = metric;
    index_params.metric_arg = metric_arg;

    cuvs::neighbors::brute_force::search_params search_params;

    if (params_.host_dataset) {
      // test building from a dataset in host memory
      auto host_database =
        raft::make_host_matrix<T, int64_t, raft::row_major>(params_.num_db_vecs, params_.dim);
      raft::copy(
        host_database.data_handle(), database.data(), params_.num_db_vecs * params_.dim, stream_);

      auto idx = cuvs::neighbors::brute_force::build(
        handle_, index_params, raft::make_const_mdspan(host_database.view()));

      cuvs::neighbors::brute_force::search(
        handle_,
        search_params,
        idx,
        raft::make_device_matrix_view<const T, int64_t>(
          search_queries.data(), params_.num_queries, params_.dim),
        indices,
        distances,
        cuvs::neighbors::filtering::none_sample_filter{});
    } else {
      if (params_.row_major) {
        auto idx =
          cuvs::neighbors::brute_force::build(handle_,
                                              index_params,
                                              raft::make_device_matrix_view<const T, int64_t>(
                                                database.data(), params_.num_db_vecs, params_.dim));

        cuvs::neighbors::brute_force::search(
          handle_,
          search_params,
          idx,
          raft::make_device_matrix_view<const T, int64_t>(
            search_queries.data(), params_.num_queries, params_.dim),
          indices,
          distances,
          cuvs::neighbors::filtering::none_sample_filter{});
      } else {
        auto idx = cuvs::neighbors::brute_force::build(
          handle_,
          index_params,
          raft::make_device_matrix_view<const T, int64_t, raft::col_major>(
            database.data(), params_.num_db_vecs, params_.dim));

        cuvs::neighbors::brute_force::search(
          handle_,
          search_params,
          idx,
          raft::make_device_matrix_view<const T, int64_t, raft::col_major>(
            search_queries.data(), params_.num_queries, params_.dim),
          indices,
          distances,
          cuvs::neighbors::filtering::none_sample_filter{});
      }
    }

    ASSERT_TRUE(cuvs::neighbors::devArrMatchKnnPair(ref_indices_.data(),
                                                    cuvs_indices_.data(),
                                                    ref_distances_.data(),
                                                    cuvs_distances_.data(),
                                                    num_queries,
                                                    k_,
                                                    DistT(0.001),
                                                    stream_,
                                                    true));
  }

  void SetUp() override
  {
    num_queries = params_.num_queries;
    num_db_vecs = params_.num_db_vecs;
    dim         = params_.dim;
    k_          = params_.k;
    metric      = params_.metric;

    unsigned long long int seed = 1234ULL;
    raft::random::RngState r(seed);

    // JensenShannon distance requires positive values
    T min_val = metric == cuvs::distance::DistanceType::JensenShannon ? T(0.0) : T(-1.0);
    uniform(handle_, r, database.data(), num_db_vecs * dim, min_val, T(1.0));
    uniform(handle_, r, search_queries.data(), num_queries * dim, min_val, T(1.0));
  }

 private:
  raft::resources handle_;
  cudaStream_t stream_ = 0;
  RandomKNNInputs params_;
  int num_queries;
  int num_db_vecs;
  int dim;
  rmm::device_uvector<T> database;
  rmm::device_uvector<T> search_queries;
  rmm::device_uvector<int64_t> cuvs_indices_;
  rmm::device_uvector<DistT> cuvs_distances_;
  rmm::device_uvector<int64_t> ref_indices_;
  rmm::device_uvector<DistT> ref_distances_;
  int k_;
  cuvs::distance::DistanceType metric;
};

const std::vector<RandomKNNInputs> random_inputs = {
  // test each distance metric on a small-ish input, with row-major inputs
  {100, 256, 2, 65, cuvs::distance::DistanceType::L2Expanded, true, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::L2Unexpanded, true, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::L2SqrtExpanded, true, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::L2SqrtUnexpanded, true, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::L1, true, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::Linf, true, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::InnerProduct, true, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::CorrelationExpanded, true, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::CosineExpanded, true, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::LpUnexpanded, true, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::JensenShannon, true, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::L2SqrtExpanded, true, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::Canberra, true, false},
  // test each distance metric with col-major inputs
  {256, 512, 16, 7, cuvs::distance::DistanceType::L2Expanded, false, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::L2Unexpanded, false, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::L2SqrtExpanded, false, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::L2SqrtUnexpanded, false, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::L1, false, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::Linf, false, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::InnerProduct, false, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::CorrelationExpanded, false, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::CosineExpanded, false, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::LpUnexpanded, false, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::JensenShannon, false, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::L2SqrtExpanded, false, false},
  {256, 512, 16, 8, cuvs::distance::DistanceType::Canberra, false, false},
  // larger tests on different sized data / k values
  {10000, 40000, 32, 30, cuvs::distance::DistanceType::L2Expanded, false, false},
  {345, 1023, 16, 128, cuvs::distance::DistanceType::CosineExpanded, true, false},
  {789, 20516, 64, 256, cuvs::distance::DistanceType::L2SqrtExpanded, false, false},
  {1000, 200000, 128, 128, cuvs::distance::DistanceType::L2Expanded, true, false},
  {1000, 200000, 128, 128, cuvs::distance::DistanceType::L2Expanded, false, false},
  {1000, 5000, 128, 128, cuvs::distance::DistanceType::LpUnexpanded, true, false},
  {1000, 5000, 128, 128, cuvs::distance::DistanceType::L2SqrtExpanded, false, false},
  {1000, 5000, 128, 128, cuvs::distance::DistanceType::InnerProduct, false, false},
  // test with datasets on host memory
  {256, 512, 16, 8, cuvs::distance::DistanceType::L2Expanded, true, true},
  {256, 512, 32, 16, cuvs::distance::DistanceType::L2Unexpanded, true, true},
  {256, 512, 8, 8, cuvs::distance::DistanceType::L2SqrtExpanded, true, true},
  {256, 128, 32, 8, cuvs::distance::DistanceType::L2SqrtUnexpanded, true, true},
  {256, 512, 16, 8, cuvs::distance::DistanceType::L1, true, true},
  {256, 512, 16, 8, cuvs::distance::DistanceType::Linf, true, true},
  {256, 512, 16, 8, cuvs::distance::DistanceType::InnerProduct, true, true},
  {256, 512, 16, 7, cuvs::distance::DistanceType::L2Expanded, true, true}};

typedef RandomBruteForceKNNTest<float, float> RandomBruteForceKNNTestF;
TEST_P(RandomBruteForceKNNTestF, BruteForce) { this->testBruteForce(); }

typedef RandomBruteForceKNNTest<half, float> RandomBruteForceKNNTestH;
TEST_P(RandomBruteForceKNNTestH, BruteForce) { this->testBruteForce(); }

INSTANTIATE_TEST_CASE_P(RandomBruteForceKNNTest,
                        RandomBruteForceKNNTestF,
                        ::testing::ValuesIn(random_inputs));

INSTANTIATE_TEST_CASE_P(RandomBruteForceKNNTest,
                        RandomBruteForceKNNTestH,
                        ::testing::ValuesIn(random_inputs));

}  // namespace cuvs::neighbors::brute_force
