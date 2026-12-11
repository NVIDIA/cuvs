/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/brute_force.hpp>

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_uvector.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace cuvs::neighbors {
namespace {

__global__ void delay_default_stream(unsigned long long cycles)
{
  auto start = clock64();
  while (clock64() - start < cycles) {}
}

// Make an accidental default-stream write occur after the caller has finished using the scratch
// allocation. A finite delay avoids a deadlock even with a synchronizing memory resource.
template <typename Work>
void check_stream_ordering(raft::resources const& res, Work work)
{
  auto stream = raft::resource::get_cuda_stream(res);
  delay_default_stream<<<1, 1, 0, cudaStreamPerThread>>>(0);
  work();
  RAFT_CUDA_TRY(
    cudaDeviceSynchronize());  // Warm up kernels, library handles, and allocation pools.
  constexpr unsigned long long cycles = 1'000'000'000;
  delay_default_stream<<<1, 1, 0, cudaStreamPerThread>>>(cycles);
  delay_default_stream<<<1, 1, 0, cudaStreamLegacy>>>(cycles);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  work();
  raft::resource::sync_stream(res);

  // Reuse freed scratch storage on the caller's stream. It must remain intact after that stream
  // completes, even if unrelated work on the default streams finishes later.
  std::vector<rmm::device_uvector<uint32_t>> canaries;
  canaries.reserve(128);
  for (int i = 0; i < 128; ++i) {
    canaries.emplace_back(32, stream);
    RAFT_CUDA_TRY(cudaMemsetAsync(
      canaries.back().data(), 0x5a, canaries.back().size() * sizeof(uint32_t), stream.get()));
  }
  raft::resource::sync_stream(res);
  RAFT_CUDA_TRY(cudaStreamSynchronize(cudaStreamPerThread));
  RAFT_CUDA_TRY(cudaStreamSynchronize(cudaStreamLegacy));
  std::vector<uint32_t> host(canaries.size() * 32);
  for (size_t i = 0; i < canaries.size(); ++i) {
    raft::update_host(host.data() + i * 32, canaries[i].data(), 32, stream);
  }
  raft::resource::sync_stream(res);
  for (size_t i = 0; i < host.size(); ++i) {
    ASSERT_EQ(host[i], 0x5a5a5a5au) << "late write to caller allocation, word " << i;
  }
}

template <typename T>
class SparseStreamTest : public ::testing::Test {};

using SparseTypes = ::testing::Types<float, double>;
TYPED_TEST_SUITE(SparseStreamTest, SparseTypes);

TYPED_TEST(SparseStreamTest, PairwiseDistance)
{
  using T = TypeParam;
  using cuvs::distance::DistanceType;
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  raft::resources res;
  raft::resource::set_cuda_stream(res, stream.value());
  constexpr int rows = 6, queries = 2, dimensions = 8;
  const int indptr_h[]        = {0, 1, 3, 4, 5, 8, 10};
  const int indices_h[]       = {0, 0, 1, 1, 2, 0, 2, 3, 4, 5};
  const T values_h[]          = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
  const int query_indptr_h[]  = {0, 2, 4};
  const int query_indices_h[] = {0, 1, 2, 3};
  const T query_values_h[]    = {1, 1, 1, 1};
  auto indptr                 = raft::make_device_vector<int, int>(res, 7);
  auto indices                = raft::make_device_vector<int, int>(res, 10);
  auto values                 = raft::make_device_vector<T, int>(res, 10);
  auto query_indptr           = raft::make_device_vector<int, int>(res, 3);
  auto query_indices          = raft::make_device_vector<int, int>(res, 4);
  auto query_values           = raft::make_device_vector<T, int>(res, 4);
  raft::update_device(indptr.data_handle(), indptr_h, 7, stream.value());
  raft::update_device(indices.data_handle(), indices_h, 10, stream.value());
  raft::update_device(values.data_handle(), values_h, 10, stream.value());
  raft::update_device(query_indptr.data_handle(), query_indptr_h, 3, stream.value());
  raft::update_device(query_indices.data_handle(), query_indices_h, 4, stream.value());
  raft::update_device(query_values.data_handle(), query_values_h, 4, stream.value());
  auto dataset = raft::make_device_csr_matrix_view<const T>(
    values.data_handle(),
    raft::make_device_compressed_structure_view<int, int, int>(
      indptr.data_handle(), indices.data_handle(), rows, dimensions, 10));
  auto query = raft::make_device_csr_matrix_view<const T>(
    query_values.data_handle(),
    raft::make_device_compressed_structure_view<int, int, int>(
      query_indptr.data_handle(), query_indices.data_handle(), queries, dimensions, 4));
  auto distances = raft::make_device_matrix<T, int>(res, queries, rows);
  for (auto metric : {DistanceType::L2Expanded,
                      DistanceType::L2SqrtExpanded,
                      DistanceType::CosineExpanded,
                      DistanceType::CorrelationExpanded,
                      DistanceType::JaccardExpanded,
                      DistanceType::DiceExpanded}) {
    SCOPED_TRACE(::testing::Message() << "metric=" << int(metric));
    check_stream_ordering(res, [&] {
      cuvs::distance::pairwise_distance(res, query, dataset, distances.view(), metric);
    });
    std::vector<T> actual(queries * rows);
    raft::update_host(actual.data(), distances.data_handle(), actual.size(), stream.value());
    raft::resource::sync_stream(res);
    for (int q = 0; q < queries; ++q) {
      for (int r = 0; r < rows; ++r) {
        double dot = 0;
        double a   = query_indptr_h[q + 1] - query_indptr_h[q];
        double b   = indptr_h[r + 1] - indptr_h[r];
        for (int i = query_indptr_h[q]; i < query_indptr_h[q + 1]; ++i) {
          for (int j = indptr_h[r]; j < indptr_h[r + 1]; ++j) {
            dot += query_indices_h[i] == indices_h[j];
          }
        }
        double expected = 0;
        switch (metric) {
          case DistanceType::L2Expanded: expected = a + b - 2 * dot; break;
          case DistanceType::L2SqrtExpanded: expected = std::sqrt(a + b - 2 * dot); break;
          case DistanceType::CosineExpanded: expected = 1 - dot / std::sqrt(a * b); break;
          case DistanceType::CorrelationExpanded:
            expected = 1 - (dot - a * b / dimensions) /
                             std::sqrt((a - a * a / dimensions) * (b - b * b / dimensions));
            break;
          case DistanceType::JaccardExpanded: expected = 1 - dot / (a + b - dot); break;
          case DistanceType::DiceExpanded: expected = 1 - 2 * dot / (a + b); break;
          default: FAIL() << "Unexpected metric";
        }
        EXPECT_NEAR(double(actual[q * rows + r]), expected, 1e-5);
      }
    }
  }
}

TEST(SparseSearchStreamTest, InnerProduct)
{
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  raft::resources res;
  raft::resource::set_cuda_stream(res, stream.value());
  const int indptr_h[]         = {0, 1, 2, 3, 4, 5, 6};
  const int indices_h[]        = {0, 0, 0, 0, 0, 0};
  const float values_h[]       = {1, 2, 3, 4, 5, 6};
  const int query_indptr_h[]   = {0, 1, 2};
  const int query_indices_h[]  = {0, 0};
  const float query_values_h[] = {1, -1};
  auto indptr                  = raft::make_device_vector<int, int>(res, 7);
  auto indices                 = raft::make_device_vector<int, int>(res, 6);
  auto values                  = raft::make_device_vector<float, int>(res, 6);
  auto query_indptr            = raft::make_device_vector<int, int>(res, 3);
  auto query_indices           = raft::make_device_vector<int, int>(res, 2);
  auto query_values            = raft::make_device_vector<float, int>(res, 2);
  raft::update_device(indptr.data_handle(), indptr_h, 7, stream.value());
  raft::update_device(indices.data_handle(), indices_h, 6, stream.value());
  raft::update_device(values.data_handle(), values_h, 6, stream.value());
  raft::update_device(query_indptr.data_handle(), query_indptr_h, 3, stream.value());
  raft::update_device(query_indices.data_handle(), query_indices_h, 2, stream.value());
  raft::update_device(query_values.data_handle(), query_values_h, 2, stream.value());
  auto dataset = raft::make_device_csr_matrix_view<const float>(
    values.data_handle(),
    raft::make_device_compressed_structure_view<int, int, int>(
      indptr.data_handle(), indices.data_handle(), 6, 8, 6));
  auto query = raft::make_device_csr_matrix_view<const float>(
    query_values.data_handle(),
    raft::make_device_compressed_structure_view<int, int, int>(
      query_indptr.data_handle(), query_indices.data_handle(), 2, 8, 2));
  // Inner product isolates the batch-distance initialization from the norm initializations.
  auto idx       = brute_force::build(res, dataset, cuvs::distance::DistanceType::InnerProduct);
  auto neighbors = raft::make_device_matrix<int, int64_t>(res, 2, 1);
  auto distances = raft::make_device_matrix<float, int64_t>(res, 2, 1);
  brute_force::sparse_search_params params;
  params.batch_size_index = 6;
  params.batch_size_query = 2;
  check_stream_ordering(
    res, [&] { brute_force::search(res, params, idx, query, neighbors.view(), distances.view()); });
  int actual_neighbors[2];
  float actual_distances[2];
  raft::update_host(actual_neighbors, neighbors.data_handle(), 2, stream.value());
  raft::update_host(actual_distances, distances.data_handle(), 2, stream.value());
  raft::resource::sync_stream(res);
  EXPECT_EQ(actual_neighbors[0], 5);
  EXPECT_EQ(actual_neighbors[1], 0);
  EXPECT_FLOAT_EQ(actual_distances[0], 6);
  EXPECT_FLOAT_EQ(actual_distances[1], -1);
}

}  // namespace
}  // namespace cuvs::neighbors
