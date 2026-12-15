/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#if CUVS_CUTILE_ENABLED

#include "../../src/neighbors/detail/bounded_gemm/cutile/bounded_gemm_tile.hpp"

#include <cuvs/neighbors/epsilon_neighborhood.hpp>
#include <raft/core/device_coo_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <random>
#include <type_traits>
#include <vector>

namespace cuvs::neighbors {

struct BoundedGemmInputs {
  int64_t n_queries;
  int64_t n_rows;
  int64_t dim;
  int64_t k;
  size_t max_mask_bytes;
};

/**
 * The vectors are random int8 codes c; the FP16 tests use c / 64. Dot products, norms, and
 * distances of those FP16 vectors are exact in FP32, so both types have an exact survivor set.
 */
template <typename DataT>
class BoundedGemmTest : public ::testing::TestWithParam<BoundedGemmInputs> {
 public:
  using distance_t = detail::bounded_gemm_cutile_distance_t<DataT>;

  static distance_t to_distance(int64_t code_distance)
  {
    if constexpr (std::is_same_v<DataT, int8_t>) {
      return static_cast<distance_t>(code_distance);
    } else {
      return static_cast<float>(code_distance) / 4096.0f;
    }
  }

  raft::device_matrix<DataT, int64_t> to_device(const std::vector<int8_t>& codes,
                                                int64_t n_rows,
                                                int64_t dim)
  {
    auto stream = raft::resource::get_cuda_stream(handle_);
    auto out    = raft::make_device_matrix<DataT, int64_t>(handle_, n_rows, dim);
    if constexpr (std::is_same_v<DataT, int8_t>) {
      raft::update_device(out.data_handle(), codes.data(), codes.size(), stream);
    } else {
      auto device_codes = raft::make_device_matrix<int8_t, int64_t>(handle_, n_rows, dim);
      raft::update_device(device_codes.data_handle(), codes.data(), codes.size(), stream);
      raft::linalg::map(
        handle_,
        out.view(),
        [] __device__(int8_t c) { return __float2half(static_cast<float>(c) / 64.0f); },
        raft::make_const_mdspan(device_codes.view()));
    }
    return out;
  }

  auto to_device(const std::vector<int64_t>& code_distances)
  {
    std::vector<distance_t> host(code_distances.size());
    std::transform(code_distances.begin(), code_distances.end(), host.begin(), to_distance);
    auto out = raft::make_device_vector<distance_t, int64_t>(handle_, host.size());
    raft::update_device(
      out.data_handle(), host.data(), host.size(), raft::resource::get_cuda_stream(handle_));
    return out;
  }

  /** Random codes and the exact code distance of every (query, dataset row) pair. */
  void make_data()
  {
    auto const p = GetParam();
    std::mt19937 rng(1234);
    std::uniform_int_distribution<int> code(-128, 127);
    dataset_codes_.resize(p.n_rows * p.dim);
    query_codes_.resize(p.n_queries * p.dim);
    for (auto& c : dataset_codes_) {
      c = static_cast<int8_t>(code(rng));
    }
    for (auto& c : query_codes_) {
      c = static_cast<int8_t>(code(rng));
    }
    distances_.resize(p.n_queries * p.n_rows);
    kth_distances_.resize(p.n_queries);
    std::vector<int64_t> sorted(p.n_rows);
    for (int64_t q = 0; q < p.n_queries; ++q) {
      for (int64_t x = 0; x < p.n_rows; ++x) {
        int64_t distance = 0;
        for (int64_t j = 0; j < p.dim; ++j) {
          int64_t const delta =
            int64_t{query_codes_[q * p.dim + j]} - dataset_codes_[x * p.dim + j];
          distance += delta * delta;
        }
        distances_[q * p.n_rows + x] = distance;
        sorted[x]                    = distance;
      }
      std::nth_element(sorted.begin(), sorted.begin() + (p.k - 1), sorted.end());
      kth_distances_[q] = sorted[p.k - 1];
    }
  }

  /** The pairs within `limits[q]` of their query, as `query * n_rows + dataset row`, sorted. */
  std::vector<int64_t> expected_pairs(const std::vector<int64_t>& limits) const
  {
    std::vector<int64_t> pairs;
    for (size_t i = 0; i < distances_.size(); ++i) {
      if (distances_[i] <= limits[i / GetParam().n_rows]) { pairs.push_back(i); }
    }
    return pairs;
  }

  // Each query's limit is its k-th smallest distance; every row at or under it survives.
  void run()
  {
    auto const p = GetParam();
    auto stream  = raft::resource::get_cuda_stream(handle_);
    make_data();

    auto squared_norms = [&](const std::vector<int8_t>& codes, int64_t n) {
      std::vector<int64_t> norms(n, 0);
      for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < p.dim; ++j) {
          norms[i] += int64_t{codes[i * p.dim + j]} * codes[i * p.dim + j];
        }
      }
      return norms;
    };

    auto dataset = to_device(dataset_codes_, p.n_rows, p.dim);
    auto queries = to_device(query_codes_, p.n_queries, p.dim);
    if (!detail::is_bounded_gemm_tile_available(
          dataset.data_handle(), queries.data_handle(), p.dim)) {
      GTEST_SKIP() << "cuTile bounded GEMM is unavailable on this device";
    }
    auto dataset_norms = to_device(squared_norms(dataset_codes_, p.n_rows));
    auto query_norms   = to_device(squared_norms(query_codes_, p.n_queries));
    auto limits        = to_device(kth_distances_);

    auto pairs = detail::launch_bounded_gemm_tile(handle_,
                                                  dataset.data_handle(),
                                                  dataset_norms.data_handle(),
                                                  p.n_rows,
                                                  queries.data_handle(),
                                                  query_norms.data_handle(),
                                                  limits.data_handle(),
                                                  p.n_queries,
                                                  p.dim,
                                                  p.max_mask_bytes);

    std::vector<int64_t> actual(pairs.size());
    raft::update_host(actual.data(), pairs.data(), pairs.size(), stream);
    raft::resource::sync_stream(handle_, stream);
    std::sort(actual.begin(), actual.end());
    ASSERT_EQ(actual, expected_pairs(kth_distances_));
  }

  // The public API, with the median of the queries' k-th smallest distances as its radius or,
  // per row, each query's own k-th smallest distance.
  void run_epsilon_neighborhood(bool per_row)
  {
    auto const p = GetParam();
    auto stream  = raft::resource::get_cuda_stream(handle_);
    make_data();

    auto sorted = kth_distances_;
    std::nth_element(sorted.begin(), sorted.begin() + p.n_queries / 2, sorted.end());
    int64_t const eps   = sorted[p.n_queries / 2];
    auto const limits   = per_row ? kth_distances_ : std::vector<int64_t>(p.n_queries, eps);
    auto const expected = expected_pairs(limits);

    auto x = to_device(query_codes_, p.n_queries, p.dim);
    auto y = to_device(dataset_codes_, p.n_rows, p.dim);
    if (!detail::is_bounded_gemm_tile_available(y.data_handle(), x.data_handle(), int64_t{16})) {
      GTEST_SKIP() << "cuTile bounded GEMM is unavailable on this device";
    }
    auto adj =
      raft::make_device_coo_matrix<bool, int64_t, int64_t, int64_t>(handle_, p.n_queries, p.n_rows);
    std::vector<float> host_radii(p.n_queries);
    std::transform(limits.begin(), limits.end(), host_radii.begin(), [](int64_t limit) {
      return static_cast<float>(to_distance(limit));
    });
    auto radii = raft::make_device_vector<float, int64_t>(handle_, p.n_queries);
    raft::update_device(radii.data_handle(), host_radii.data(), host_radii.size(), stream);
    auto const n_expected = static_cast<int64_t>(expected.size());
    auto const metric     = cuvs::distance::DistanceType::L2Expanded;
    auto search           = [&](int64_t max_neighbors) {
      return per_row ? epsilon_neighborhood::compute(handle_,
                                                     raft::make_const_mdspan(x.view()),
                                                     raft::make_const_mdspan(y.view()),
                                                     adj,
                                                     raft::make_const_mdspan(radii.view()),
                                                     metric,
                                                     max_neighbors)
                               : epsilon_neighborhood::compute(handle_,
                                                     raft::make_const_mdspan(x.view()),
                                                     raft::make_const_mdspan(y.view()),
                                                     adj,
                                                     static_cast<float>(to_distance(eps)),
                                                     metric,
                                                     max_neighbors);
    };
    // One neighbor too many for the cap: they are counted, and none is returned.
    ASSERT_GT(n_expected, 0);
    ASSERT_EQ(search(n_expected - 1), n_expected);
    ASSERT_EQ(adj.get_elements().size(), 0u);
    ASSERT_EQ(search(n_expected), n_expected);

    auto structure = adj.structure_view();
    ASSERT_EQ(structure.get_nnz(), static_cast<int64_t>(expected.size()));
    std::vector<int64_t> rows(expected.size()), cols(expected.size());
    std::vector<uint8_t> elements(expected.size());
    raft::update_host(rows.data(), structure.get_rows().data(), rows.size(), stream);
    raft::update_host(cols.data(), structure.get_cols().data(), cols.size(), stream);
    raft::update_host(elements.data(),
                      reinterpret_cast<const uint8_t*>(adj.get_elements().data()),
                      elements.size(),
                      stream);
    raft::resource::sync_stream(handle_, stream);

    // The elements are ordered by row and then by column, as the expected pairs are.
    std::vector<int64_t> actual(expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      ASSERT_TRUE(rows[i] >= 0 && rows[i] < p.n_queries && cols[i] >= 0 && cols[i] < p.n_rows);
      actual[i] = rows[i] * p.n_rows + cols[i];
    }
    ASSERT_EQ(actual, expected);
    ASSERT_TRUE(std::all_of(elements.begin(), elements.end(), [](uint8_t e) { return e == 1; }));
  }

  // The public API that appends to buffers, with each query's k-th smallest distance as its
  // radius: into buffers with room to spare, then into ones too small.
  void run_epsilon_neighborhood_into(bool with_norms)
  {
    auto const p = GetParam();
    auto stream  = raft::resource::get_cuda_stream(handle_);
    make_data();
    auto const expected   = expected_pairs(kth_distances_);
    auto const n_expected = static_cast<int64_t>(expected.size());

    auto x = to_device(query_codes_, p.n_queries, p.dim);
    auto y = to_device(dataset_codes_, p.n_rows, p.dim);
    if (!detail::is_bounded_gemm_tile_available(y.data_handle(), x.data_handle(), int64_t{16})) {
      GTEST_SKIP() << "cuTile bounded GEMM is unavailable on this device";
    }
    std::vector<float> host_radii(p.n_queries);
    std::transform(
      kth_distances_.begin(), kth_distances_.end(), host_radii.begin(), [](int64_t limit) {
        return static_cast<float>(to_distance(limit));
      });
    auto radii = raft::make_device_vector<float, int64_t>(handle_, p.n_queries);
    raft::update_device(radii.data_handle(), host_radii.data(), host_radii.size(), stream);
    auto squared_norms = [&](const std::vector<int8_t>& codes, int64_t n) {
      std::vector<int64_t> norms(n, 0);
      for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < p.dim; ++j) {
          norms[i] += int64_t{codes[i * p.dim + j]} * codes[i * p.dim + j];
        }
      }
      return to_device(norms);
    };
    auto x_norms = squared_norms(query_codes_, p.n_queries);
    auto y_norms = squared_norms(dataset_codes_, p.n_rows);

    // Three slots are taken before the search, which must leave them as they are.
    int64_t const held = 3;
    for (int64_t capacity : {held + n_expected + 7, held + n_expected / 2}) {
      std::vector<int64_t> host_rows(capacity, -1), host_cols(capacity, -1);
      auto rows  = raft::make_device_vector<int64_t, int64_t>(handle_, capacity);
      auto cols  = raft::make_device_vector<int64_t, int64_t>(handle_, capacity);
      auto count = raft::make_device_scalar<int64_t>(handle_, held);
      raft::update_device(rows.data_handle(), host_rows.data(), capacity, stream);
      raft::update_device(cols.data_handle(), host_cols.data(), capacity, stream);
      if (with_norms) {
        epsilon_neighborhood::compute(handle_,
                                      raft::make_const_mdspan(x.view()),
                                      raft::make_const_mdspan(y.view()),
                                      rows.view(),
                                      cols.view(),
                                      count.view(),
                                      raft::make_const_mdspan(radii.view()),
                                      raft::make_const_mdspan(x_norms.view()),
                                      raft::make_const_mdspan(y_norms.view()));
      } else {
        epsilon_neighborhood::compute(handle_,
                                      raft::make_const_mdspan(x.view()),
                                      raft::make_const_mdspan(y.view()),
                                      rows.view(),
                                      cols.view(),
                                      count.view(),
                                      raft::make_const_mdspan(radii.view()));
      }
      int64_t host_count = 0;
      raft::update_host(&host_count, count.data_handle(), 1, stream);
      raft::update_host(host_rows.data(), rows.data_handle(), capacity, stream);
      raft::update_host(host_cols.data(), cols.data_handle(), capacity, stream);
      raft::resource::sync_stream(handle_, stream);

      ASSERT_EQ(host_count, held + n_expected);
      for (int64_t s = 0; s < capacity; ++s) {
        if (s < held || s >= held + n_expected) {
          ASSERT_EQ(host_rows[s], -1);
          ASSERT_EQ(host_cols[s], -1);
        } else {
          // The search is one batch, so its pairs come ordered as the expected ones are.
          ASSERT_EQ(host_rows[s] * p.n_rows + host_cols[s], expected[s - held]);
        }
      }
    }
  }

  raft::resources handle_;
  std::vector<int8_t> dataset_codes_, query_codes_;
  std::vector<int64_t> distances_, kth_distances_;
};

// The last case splits the search into 2 batches of queries by 33 batches of dataset rows.
const std::vector<BoundedGemmInputs> bounded_gemm_inputs = {
  {300, 5000, 64, 10, detail::kBoundedGemmCutileMaskBytes},
  {1, 129, 16, 3, detail::kBoundedGemmCutileMaskBytes},
  {257, 4097, 128, 10, 4096},
};

// The last case has rows that the API pads to a multiple of 16 bytes.
const std::vector<BoundedGemmInputs> epsilon_neighborhood_inputs = {
  {300, 5000, 64, 10, detail::kBoundedGemmCutileMaskBytes},
  {37, 1000, 20, 5, detail::kBoundedGemmCutileMaskBytes},
};

using BoundedGemmTestInt8 = BoundedGemmTest<int8_t>;
TEST_P(BoundedGemmTestInt8, Survivors) { this->run(); }
INSTANTIATE_TEST_SUITE_P(BoundedGemmTest,
                         BoundedGemmTestInt8,
                         ::testing::ValuesIn(bounded_gemm_inputs));

using BoundedGemmTestHalf = BoundedGemmTest<half>;
TEST_P(BoundedGemmTestHalf, Survivors) { this->run(); }
INSTANTIATE_TEST_SUITE_P(BoundedGemmTest,
                         BoundedGemmTestHalf,
                         ::testing::ValuesIn(bounded_gemm_inputs));

using SparseEpsilonNeighborhoodTestInt8 = BoundedGemmTest<int8_t>;
TEST_P(SparseEpsilonNeighborhoodTestInt8, Neighbors) { this->run_epsilon_neighborhood(false); }
TEST_P(SparseEpsilonNeighborhoodTestInt8, NeighborsPerRow) { this->run_epsilon_neighborhood(true); }
TEST_P(SparseEpsilonNeighborhoodTestInt8, AppendedNeighbors)
{
  this->run_epsilon_neighborhood_into(false);
}
TEST_P(SparseEpsilonNeighborhoodTestInt8, AppendedNeighborsWithNorms)
{
  this->run_epsilon_neighborhood_into(true);
}
INSTANTIATE_TEST_SUITE_P(BoundedGemmTest,
                         SparseEpsilonNeighborhoodTestInt8,
                         ::testing::ValuesIn(epsilon_neighborhood_inputs));

using SparseEpsilonNeighborhoodTestHalf = BoundedGemmTest<half>;
TEST_P(SparseEpsilonNeighborhoodTestHalf, Neighbors) { this->run_epsilon_neighborhood(false); }
TEST_P(SparseEpsilonNeighborhoodTestHalf, NeighborsPerRow) { this->run_epsilon_neighborhood(true); }
TEST_P(SparseEpsilonNeighborhoodTestHalf, AppendedNeighbors)
{
  this->run_epsilon_neighborhood_into(false);
}
TEST_P(SparseEpsilonNeighborhoodTestHalf, AppendedNeighborsWithNorms)
{
  this->run_epsilon_neighborhood_into(true);
}
INSTANTIATE_TEST_SUITE_P(BoundedGemmTest,
                         SparseEpsilonNeighborhoodTestHalf,
                         ::testing::ValuesIn(epsilon_neighborhood_inputs));

}  // namespace cuvs::neighbors

#endif  // CUVS_CUTILE_ENABLED
