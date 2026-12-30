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
#include <raft/util/cuda_utils.cuh>

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <type_traits>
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

template <typename T, typename DistT>
__device__ inline DistT bf_to_dist(T v)
{
  if constexpr (std::is_same_v<T, half>) {
    return static_cast<DistT>(__half2float(v));
  } else {
    return static_cast<DistT>(v);
  }
}

template <typename T, typename DistT>
RAFT_KERNEL bf_row_sq_norm_kernel(
  DistT* norms, const T* data, int64_t n_rows, int64_t dim, bool is_row_major)
{
  const int64_t row =
    static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (row >= n_rows) { return; }
  DistT acc = DistT{0};
  for (int64_t l = 0; l < dim; ++l) {
    const int64_t idx = is_row_major ? row * dim + l : l * n_rows + row;
    const DistT v     = bf_to_dist<T, DistT>(data[idx]);
    acc += v * v;
  }
  norms[row] = acc;
}

template <typename T, typename DistT>
RAFT_KERNEL bf_ref_expanded_distance_kernel(DistT* out,
                                            const T* A,
                                            const T* B,
                                            const DistT* norms_A,
                                            const DistT* norms_B,
                                            int64_t total_queries,
                                            int64_t query_offset,
                                            int64_t batch_size,
                                            int64_t n_db,
                                            int64_t dim,
                                            bool is_row_major_A,
                                            bool is_row_major_B,
                                            cuvs::distance::DistanceType metric)
{
  const int64_t midx =
    static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) + threadIdx.x;
  if (midx >= batch_size) { return; }
  const int64_t global_q = query_offset + midx;
  const DistT norm_A     = norms_A[global_q];
  const int64_t stride_y = static_cast<int64_t>(blockDim.y) * static_cast<int64_t>(gridDim.y);
  for (int64_t nidx =
         static_cast<int64_t>(blockIdx.y) * static_cast<int64_t>(blockDim.y) + threadIdx.y;
       nidx < n_db;
       nidx += stride_y) {
    DistT dot = DistT{0};
    for (int64_t l = 0; l < dim; ++l) {
      const int64_t a_idx = is_row_major_A ? global_q * dim + l : l * total_queries + global_q;
      const int64_t b_idx = is_row_major_B ? nidx * dim + l : l * n_db + nidx;
      dot += bf_to_dist<T, DistT>(A[a_idx]) * bf_to_dist<T, DistT>(B[b_idx]);
    }
    const DistT norm_B = norms_B[nidx];
    DistT val          = dot;
    if (metric == cuvs::distance::DistanceType::L2Expanded) {
      val = DistT(-2.0) * dot + norm_A + norm_B;
    } else if (metric == cuvs::distance::DistanceType::L2SqrtExpanded) {
      val = raft::sqrt(DistT(-2.0) * dot + norm_A + norm_B);
    } else if (metric == cuvs::distance::DistanceType::CosineExpanded) {
      val = DistT(1.0) - dot / raft::sqrt(norm_A * norm_B);
    }
    out[midx * n_db + nidx] = val;
  }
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
  void testBruteForce()
  {
    DistT metric_arg = 3.0;

    // For expanded metrics, compute an independent reference distance matrix in bounded query
    // batches on GPU and run select_k per batch so peak memory stays bounded even for large inputs.
    if (metric == cuvs::distance::DistanceType::L2Expanded ||
        metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
        metric == cuvs::distance::DistanceType::CosineExpanded) {
      rmm::device_uvector<DistT> norms_A(num_queries, stream_);
      rmm::device_uvector<DistT> norms_B(num_db_vecs, stream_);
      constexpr int kNormThreads = 256;
      bf_row_sq_norm_kernel<T, DistT>
        <<<raft::ceildiv(num_queries, kNormThreads), kNormThreads, 0, stream_>>>(
          norms_A.data(), search_queries.data(), num_queries, dim, params_.row_major);
      bf_row_sq_norm_kernel<T, DistT>
        <<<raft::ceildiv(num_db_vecs, kNormThreads), kNormThreads, 0, stream_>>>(
          norms_B.data(), database.data(), num_db_vecs, dim, params_.row_major);
      RAFT_CUDA_TRY(cudaPeekAtLastError());

      constexpr size_t kMaxBatchElements = size_t{1} << 26;  // 256 MiB for float
      const size_t max_batch_size =
        std::min<size_t>(num_queries, raft::ceildiv<size_t>(kMaxBatchElements, num_db_vecs));
      rmm::device_uvector<DistT> temp_distances(max_batch_size * static_cast<size_t>(num_db_vecs),
                                                stream_);

      const dim3 block_dim(16, 32, 1);
      const auto grid_y = static_cast<unsigned int>(
        std::min<size_t>(raft::ceildiv<size_t>(num_db_vecs, block_dim.y), 32768));

      for (size_t offset = 0; offset < static_cast<size_t>(num_queries); offset += max_batch_size) {
        const size_t batch_size =
          std::min<size_t>(max_batch_size, static_cast<size_t>(num_queries) - offset);
        const dim3 grid_dim(
          static_cast<unsigned int>(raft::ceildiv<size_t>(batch_size, block_dim.x)), grid_y, 1);
        bf_ref_expanded_distance_kernel<T, DistT>
          <<<grid_dim, block_dim, 0, stream_>>>(temp_distances.data(),
                                                search_queries.data(),
                                                database.data(),
                                                norms_A.data(),
                                                norms_B.data(),
                                                num_queries,
                                                static_cast<int64_t>(offset),
                                                static_cast<int64_t>(batch_size),
                                                num_db_vecs,
                                                dim,
                                                params_.row_major,
                                                params_.row_major,
                                                metric);
        RAFT_CUDA_TRY(cudaPeekAtLastError());

        cuvs::selection::select_k(
          handle_,
          raft::make_device_matrix_view<const DistT, int64_t>(
            temp_distances.data(), static_cast<int64_t>(batch_size), num_db_vecs),
          std::nullopt,
          raft::make_device_matrix_view(ref_distances_.data() + offset * static_cast<size_t>(k_),
                                        static_cast<int64_t>(batch_size),
                                        static_cast<int64_t>(k_)),
          raft::make_device_matrix_view(ref_indices_.data() + offset * static_cast<size_t>(k_),
                                        static_cast<int64_t>(batch_size),
                                        static_cast<int64_t>(k_)),
          cuvs::distance::is_min_close(metric),
          true);
      }
    } else {
      rmm::device_uvector<DistT> temp_distances(
        static_cast<size_t>(num_db_vecs) * static_cast<size_t>(num_queries), stream_);
      rmm::device_uvector<DistT> temp_row_major_dist(0, stream_);
      auto temp_dist = temp_distances.data();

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
        temp_row_major_dist.resize(
          static_cast<size_t>(num_db_vecs) * static_cast<size_t>(num_queries), stream_);
        raft::linalg::transpose(
          handle_, temp_dist, temp_row_major_dist.data(), num_queries, num_db_vecs, stream_);
        temp_dist = temp_row_major_dist.data();
      }

      cuvs::selection::select_k(
        handle_,
        raft::make_device_matrix_view<const DistT, int64_t>(temp_dist, num_queries, num_db_vecs),
        std::nullopt,
        raft::make_device_matrix_view(ref_distances_.data(), params_.num_queries, params_.k),
        raft::make_device_matrix_view(ref_indices_.data(), params_.num_queries, params_.k),
        cuvs::distance::is_min_close(metric),
        true);
    }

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
