/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../cuvs_test_helpers.hpp"
#include "../test_utils.cuh"
#include "knn_utils.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/brute_force.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/random/rng_state.hpp>
#include <raft/util/integer_utils.hpp>

#include <cusparse.h>
#include <gtest/gtest.h>

#include <cuda_fp16.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <queue>
#include <random>
#include <string>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace cuvs::neighbors::brute_force {

template <typename index_t>
struct PrefilteredBruteForceInputs {
  index_t n_queries;
  index_t n_dataset;
  index_t dim;
  index_t top_k;
  float sparsity;
  cuvs::distance::DistanceType metric;
  bool select_min = true;
};

template <typename T>
struct CompareApproxWithInf {
  CompareApproxWithInf(T eps_) : eps(eps_) {}
  bool operator()(const T& a, const T& b) const
  {
    if (std::isinf(a) && std::isinf(b)) return true;
    T diff  = std::abs(a - b);
    T m     = std::max(std::abs(a), std::abs(b));
    T ratio = diff > eps ? diff / m : diff;

    return (ratio <= eps);
  }

 private:
  T eps;
};

inline cuvs::test_helpers::BfExpandedMetric to_sddmm_metric(cuvs::distance::DistanceType m)
{
  if (m == cuvs::distance::DistanceType::L2Expanded) {
    return cuvs::test_helpers::BfExpandedMetric::L2Expanded;
  } else if (m == cuvs::distance::DistanceType::L2SqrtExpanded) {
    return cuvs::test_helpers::BfExpandedMetric::L2SqrtExpanded;
  } else if (m == cuvs::distance::DistanceType::CosineExpanded) {
    return cuvs::test_helpers::BfExpandedMetric::CosineExpanded;
  }
  return cuvs::test_helpers::BfExpandedMetric::InnerProduct;
}

template <typename value_t, typename dist_t, typename index_t>
void gpu_sddmm(const value_t* queries_d,
               const value_t* dataset_d,
               std::vector<dist_t>& vals_h,
               const std::vector<index_t>& cols_h,
               const std::vector<index_t>& indptr_h,
               index_t n_queries,
               index_t n_dataset,
               index_t dim,
               cuvs::distance::DistanceType metric,
               cudaStream_t stream)
{
  const index_t nnz = static_cast<index_t>(cols_h.size());
  if (nnz == 0 || n_queries == 0) { return; }

  rmm::device_uvector<dist_t> q_norms(n_queries, stream);
  rmm::device_uvector<dist_t> d_norms(n_dataset, stream);
  rmm::device_uvector<index_t> cols_d(nnz, stream);
  rmm::device_uvector<index_t> indptr_d(indptr_h.size(), stream);
  rmm::device_uvector<dist_t> vals_d(nnz, stream);

  raft::update_device(cols_d.data(), cols_h.data(), cols_h.size(), stream);
  raft::update_device(indptr_d.data(), indptr_h.data(), indptr_h.size(), stream);

  cuvs::test_helpers::bf_row_sq_norm<value_t, dist_t>(q_norms.data(),
                                                      queries_d,
                                                      static_cast<int64_t>(n_queries),
                                                      static_cast<int64_t>(dim),
                                                      true,
                                                      stream);
  cuvs::test_helpers::bf_row_sq_norm<value_t, dist_t>(d_norms.data(),
                                                      dataset_d,
                                                      static_cast<int64_t>(n_dataset),
                                                      static_cast<int64_t>(dim),
                                                      true,
                                                      stream);
  cuvs::test_helpers::ref_sddmm<value_t, dist_t, index_t>(queries_d,
                                                          dataset_d,
                                                          q_norms.data(),
                                                          d_norms.data(),
                                                          vals_d.data(),
                                                          cols_d.data(),
                                                          indptr_d.data(),
                                                          n_queries,
                                                          nnz,
                                                          dim,
                                                          to_sddmm_metric(metric),
                                                          stream);

  raft::update_host(vals_h.data(), vals_d.data(), vals_h.size(), stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
}

template <typename bitmap_t, typename index_t>
void bitmap_to_csr_host(const std::vector<bitmap_t>& bitmap,
                        index_t rows,
                        index_t cols,
                        std::vector<index_t>& indices,
                        std::vector<index_t>& indptr)
{
  index_t cur_row            = 0;
  index_t offset_values      = 0;
  indptr[0]                  = 0;
  const size_t total_bits    = static_cast<size_t>(rows) * static_cast<size_t>(cols);
  constexpr size_t kWordBits = 8 * sizeof(bitmap_t);
  for (size_t w_idx = 0; w_idx < bitmap.size(); ++w_idx) {
    bitmap_t w = bitmap[w_idx];
    while (w != 0) {
      const int bit = std::countr_zero(w);
      w &= static_cast<bitmap_t>(w - 1);
      const size_t g = w_idx * kWordBits + static_cast<size_t>(bit);
      if (g >= total_bits) { break; }
      const index_t r = static_cast<index_t>(g / static_cast<size_t>(cols));
      const index_t c = static_cast<index_t>(g % static_cast<size_t>(cols));
      while (cur_row < r) {
        indptr[++cur_row] = offset_values;
      }
      indices[offset_values++] = c;
    }
  }
  while (cur_row < rows) {
    indptr[++cur_row] = offset_values;
  }
}

bool isCuSparseVersionGreaterThan_12_0_1()
{
  int version;
  cusparseHandle_t handle;
  cusparseCreate(&handle);
  cusparseGetVersion(handle, &version);

  int major = version / 1000;
  int minor = (version % 1000) / 100;
  int patch = version % 100;

  cusparseDestroy(handle);

  return (major > 12) || (major == 12 && minor > 0) || (major == 12 && minor == 0 && patch >= 2);
}

template <typename value_t, typename dist_t, typename index_t, typename bitmap_t = uint32_t>
class PrefilteredBruteForceOnBitmapTest
  : public ::testing::TestWithParam<PrefilteredBruteForceInputs<index_t>> {
 public:
  PrefilteredBruteForceOnBitmapTest()
    : stream(raft::resource::get_cuda_stream(handle).get()),
      params(::testing::TestWithParam<PrefilteredBruteForceInputs<index_t>>::GetParam()),
      filter_d(0, stream),
      dataset_d(0, stream),
      queries_d(0, stream),
      out_val_d(0, stream),
      out_val_expected_d(0, stream),
      out_idx_d(0, stream),
      out_idx_expected_d(0, stream)
  {
  }

 protected:
  index_t create_sparse_matrix_with_rmat(index_t m,
                                         index_t n,
                                         float sparsity,
                                         rmm::device_uvector<bitmap_t>& filter_d)
  {
    return cuvs::test_helpers::rmat_generate_bitmap<index_t>(
      handle, m, n, sparsity, filter_d.data(), filter_d.size());
  }

  void cpu_select_k(const std::vector<index_t>& indptr_h,
                    const std::vector<index_t>& indices_h,
                    const std::vector<dist_t>& values_h,
                    std::optional<std::vector<index_t>>& in_idx_h,
                    index_t n_queries,
                    index_t n_dataset,
                    index_t top_k,
                    std::vector<dist_t>& out_values_h,
                    std::vector<index_t>& out_indices_h,
                    bool select_min = true)
  {
    auto comp = [select_min](const std::pair<dist_t, index_t>& a,
                             const std::pair<dist_t, index_t>& b) {
      return select_min ? a.first < b.first : a.first >= b.first;
    };

    for (index_t row = 0; row < n_queries; ++row) {
      std::priority_queue<std::pair<dist_t, index_t>,
                          std::vector<std::pair<dist_t, index_t>>,
                          decltype(comp)>
        pq(comp);
      for (index_t idx = indptr_h[row]; idx < indptr_h[row + 1]; ++idx) {
        pq.push({values_h[idx], (in_idx_h.has_value()) ? (*in_idx_h)[idx] : indices_h[idx]});
        if (pq.size() > size_t(top_k)) { pq.pop(); }
      }

      std::vector<std::pair<dist_t, index_t>> row_pairs;
      while (!pq.empty()) {
        row_pairs.push_back(pq.top());
        pq.pop();
      }

      if (select_min) {
        std::sort(row_pairs.begin(), row_pairs.end(), [](const auto& a, const auto& b) {
          return a.first <= b.first;
        });
      } else {
        std::sort(row_pairs.begin(), row_pairs.end(), [](const auto& a, const auto& b) {
          return a.first >= b.first;
        });
      }
      for (index_t col = 0; col < top_k; col++) {
        if (col < index_t(row_pairs.size())) {
          out_values_h[row * top_k + col]  = row_pairs[col].first;
          out_indices_h[row * top_k + col] = row_pairs[col].second;
        }
      }
    }
  }

  void SetUp() override
  {
    if (std::is_same_v<value_t, half> && !isCuSparseVersionGreaterThan_12_0_1()) {
      GTEST_SKIP() << "Skipping all tests for half-float as cuSparse doesn't support it.";
    }
    index_t element = raft::div_rounding_up_safe(params.n_queries * params.n_dataset,
                                                 index_t(sizeof(bitmap_t) * 8));
    std::vector<bitmap_t> filter_h(element);
    filter_d.resize(element, stream);
    // set_bitmap only sets bits, so the filter must start out empty
    RAFT_CUDA_TRY(cudaMemsetAsync(filter_d.data(), 0, filter_d.size() * sizeof(bitmap_t), stream));

    nnz =
      create_sparse_matrix_with_rmat(params.n_queries, params.n_dataset, params.sparsity, filter_d);

    raft::update_host(filter_h.data(), filter_d.data(), filter_d.size(), stream);
    raft::resource::sync_stream(handle, stream);

    index_t dataset_size = params.n_dataset * params.dim;
    index_t queries_size = params.n_queries * params.dim;

    dataset_d.resize(dataset_size, stream);
    queries_d.resize(queries_size, stream);

    auto blobs_in_val =
      raft::make_device_matrix<dist_t, index_t>(handle, 1, dataset_size + queries_size);
    auto labels = raft::make_device_vector<index_t, index_t>(handle, 1);

    cuvs::test_helpers::make_blobs<dist_t, index_t>(handle,
                                                    blobs_in_val.data_handle(),
                                                    labels.data_handle(),
                                                    index_t{1},
                                                    dataset_size + queries_size,
                                                    index_t{1},
                                                    dist_t(1.0),
                                                    false,
                                                    dist_t(-1.0f),
                                                    dist_t(1.0f),
                                                    uint64_t(2024),
                                                    false);

    if constexpr (std::is_same_v<value_t, half>) {
      cuvs::test_helpers::cast_array<half, float>(dataset_d.data(),
                                                  blobs_in_val.data_handle(),
                                                  static_cast<std::size_t>(dataset_size),
                                                  stream);
      cuvs::test_helpers::cast_array<half, float>(queries_d.data(),
                                                  blobs_in_val.data_handle() + dataset_size,
                                                  static_cast<std::size_t>(queries_size),
                                                  stream);
    } else {
      raft::copy(dataset_d.data(), blobs_in_val.data_handle(), dataset_size, stream);
      raft::copy(queries_d.data(), blobs_in_val.data_handle() + dataset_size, queries_size, stream);
    }

    std::vector<dist_t> values_h(nnz);
    std::vector<index_t> indices_h(nnz);
    std::vector<index_t> indptr_h(params.n_queries + 1);

    bitmap_to_csr_host(filter_h, params.n_queries, params.n_dataset, indices_h, indptr_h);

    gpu_sddmm(queries_d.data(),
              dataset_d.data(),
              values_h,
              indices_h,
              indptr_h,
              params.n_queries,
              params.n_dataset,
              params.dim,
              params.metric,
              stream);

    bool select_min = cuvs::distance::is_min_close(params.metric);

    std::vector<dist_t> out_val_h(
      params.n_queries * params.top_k,
      select_min ? std::numeric_limits<dist_t>::infinity() : std::numeric_limits<dist_t>::lowest());
    std::vector<index_t> out_idx_h(params.n_queries * params.top_k, static_cast<index_t>(0));

    out_val_d.resize(params.n_queries * params.top_k, stream);
    out_idx_d.resize(params.n_queries * params.top_k, stream);

    raft::update_device(out_val_d.data(), out_val_h.data(), out_val_h.size(), stream);
    raft::update_device(out_idx_d.data(), out_idx_h.data(), out_idx_h.size(), stream);

    raft::resource::sync_stream(handle);

    std::optional<std::vector<index_t>> optional_indices_h = std::nullopt;
    cpu_select_k(indptr_h,
                 indices_h,
                 values_h,
                 optional_indices_h,
                 params.n_queries,
                 params.n_dataset,
                 params.top_k,
                 out_val_h,
                 out_idx_h,
                 select_min);
    out_val_expected_d.resize(params.n_queries * params.top_k, stream);
    out_idx_expected_d.resize(params.n_queries * params.top_k, stream);

    raft::update_device(out_val_expected_d.data(), out_val_h.data(), out_val_h.size(), stream);
    raft::update_device(out_idx_expected_d.data(), out_idx_h.data(), out_idx_h.size(), stream);

    raft::resource::sync_stream(handle);
  }

  void Run()
  {
    auto dataset_raw = raft::make_device_matrix_view<const value_t, index_t, raft::row_major>(
      (const value_t*)dataset_d.data(), params.n_dataset, params.dim);

    auto queries = raft::make_device_matrix_view<const value_t, index_t, raft::row_major>(
      (const value_t*)queries_d.data(), params.n_queries, params.dim);

    auto dataset = brute_force::build(handle, dataset_raw, params.metric);

    auto filter = cuvs::core::bitmap_view<bitmap_t, index_t>(
      (bitmap_t*)filter_d.data(), params.n_queries, params.n_dataset);

    auto out_val = raft::make_device_matrix_view<dist_t, index_t, raft::row_major>(
      out_val_d.data(), params.n_queries, params.top_k);
    auto out_idx = raft::make_device_matrix_view<index_t, index_t, raft::row_major>(
      out_idx_d.data(), params.n_queries, params.top_k);

    brute_force::search(handle,
                        dataset,
                        queries,
                        out_idx,
                        out_val,
                        cuvs::neighbors::filtering::bitmap_filter(filter));
    ASSERT_TRUE(cuvs::neighbors::devArrMatchKnnPair(out_idx_expected_d.data(),
                                                    out_idx.data_handle(),
                                                    out_val_expected_d.data(),
                                                    out_val.data_handle(),
                                                    params.n_queries,
                                                    params.top_k,
                                                    0.001f,
                                                    stream,
                                                    true));
  }

 protected:
  raft::resources handle;
  cudaStream_t stream;

  PrefilteredBruteForceInputs<index_t> params;

  index_t nnz;

  rmm::device_uvector<value_t> dataset_d;
  rmm::device_uvector<value_t> queries_d;
  rmm::device_uvector<bitmap_t> filter_d;

  rmm::device_uvector<dist_t> out_val_d;
  rmm::device_uvector<dist_t> out_val_expected_d;

  rmm::device_uvector<index_t> out_idx_d;
  rmm::device_uvector<index_t> out_idx_expected_d;
};

template <typename value_t, typename dist_t, typename index_t, typename bitset_t = uint32_t>
class PrefilteredBruteForceOnBitsetTest
  : public ::testing::TestWithParam<PrefilteredBruteForceInputs<index_t>> {
 public:
  PrefilteredBruteForceOnBitsetTest()
    : stream(raft::resource::get_cuda_stream(handle).get()),
      params(::testing::TestWithParam<PrefilteredBruteForceInputs<index_t>>::GetParam()),
      filter_d(0, stream),
      dataset_d(0, stream),
      queries_d(0, stream),
      out_val_d(0, stream),
      out_val_expected_d(0, stream),
      out_idx_d(0, stream),
      out_idx_expected_d(0, stream)
  {
  }

 protected:
  index_t create_sparse_matrix_with_rmat(index_t m,
                                         index_t n,
                                         float sparsity,
                                         rmm::device_uvector<bitset_t>& filter_d)
  {
    return cuvs::test_helpers::rmat_generate_bitmap<index_t>(
      handle, m, n, sparsity, filter_d.data(), filter_d.size());
  }

  void cpu_select_k(const std::vector<index_t>& indptr_h,
                    const std::vector<index_t>& indices_h,
                    const std::vector<dist_t>& values_h,
                    std::optional<std::vector<index_t>>& in_idx_h,
                    index_t n_queries,
                    index_t n_dataset,
                    index_t top_k,
                    std::vector<dist_t>& out_values_h,
                    std::vector<index_t>& out_indices_h,
                    bool select_min = true)
  {
    auto comp = [select_min](const std::pair<dist_t, index_t>& a,
                             const std::pair<dist_t, index_t>& b) {
      return select_min ? a.first < b.first : a.first >= b.first;
    };

    for (index_t row = 0; row < n_queries; ++row) {
      std::priority_queue<std::pair<dist_t, index_t>,
                          std::vector<std::pair<dist_t, index_t>>,
                          decltype(comp)>
        pq(comp);
      for (index_t idx = indptr_h[row]; idx < indptr_h[row + 1]; ++idx) {
        pq.push({values_h[idx], (in_idx_h.has_value()) ? (*in_idx_h)[idx] : indices_h[idx]});
        if (pq.size() > size_t(top_k)) { pq.pop(); }
      }

      std::vector<std::pair<dist_t, index_t>> row_pairs;
      while (!pq.empty()) {
        row_pairs.push_back(pq.top());
        pq.pop();
      }

      if (select_min) {
        std::sort(row_pairs.begin(), row_pairs.end(), [](const auto& a, const auto& b) {
          return a.first <= b.first;
        });
      } else {
        std::sort(row_pairs.begin(), row_pairs.end(), [](const auto& a, const auto& b) {
          return a.first >= b.first;
        });
      }
      for (index_t col = 0; col < top_k; col++) {
        if (col < index_t(row_pairs.size())) {
          out_values_h[row * top_k + col]  = row_pairs[col].first;
          out_indices_h[row * top_k + col] = row_pairs[col].second;
        }
      }
    }
  }

  void SetUp() override
  {
    if (std::is_same_v<value_t, half> && !isCuSparseVersionGreaterThan_12_0_1()) {
      GTEST_SKIP() << "Skipping all tests for half-float as cuSparse doesn't support it.";
    }
    index_t element =
      raft::div_rounding_up_safe(1 * params.n_dataset, index_t(sizeof(bitset_t) * 8));
    std::vector<bitset_t> filter_h(element);

    filter_d.resize(element, stream);
    // set_bitmap only sets bits, so the filter must start out empty
    RAFT_CUDA_TRY(cudaMemsetAsync(filter_d.data(), 0, filter_d.size() * sizeof(bitset_t), stream));

    const index_t row_nnz =
      create_sparse_matrix_with_rmat(1, params.n_dataset, params.sparsity, filter_d);
    raft::update_host(filter_h.data(), filter_d.data(), filter_d.size(), stream);
    raft::resource::sync_stream(handle, stream);

    nnz = row_nnz * params.n_queries;

    index_t dataset_size = params.n_dataset * params.dim;
    index_t queries_size = params.n_queries * params.dim;

    dataset_d.resize(dataset_size, stream);
    queries_d.resize(queries_size, stream);

    auto blobs_in_val =
      raft::make_device_matrix<dist_t, index_t>(handle, 1, dataset_size + queries_size);
    auto labels = raft::make_device_vector<index_t, index_t>(handle, 1);

    cuvs::test_helpers::make_blobs<dist_t, index_t>(handle,
                                                    blobs_in_val.data_handle(),
                                                    labels.data_handle(),
                                                    index_t{1},
                                                    dataset_size + queries_size,
                                                    index_t{1},
                                                    dist_t(1.0),
                                                    false,
                                                    dist_t(-1.0f),
                                                    dist_t(1.0f),
                                                    uint64_t(2024),
                                                    false);

    if constexpr (std::is_same_v<value_t, half>) {
      cuvs::test_helpers::cast_array<half, float>(dataset_d.data(),
                                                  blobs_in_val.data_handle(),
                                                  static_cast<std::size_t>(dataset_size),
                                                  stream);
      cuvs::test_helpers::cast_array<half, float>(queries_d.data(),
                                                  blobs_in_val.data_handle() + dataset_size,
                                                  static_cast<std::size_t>(queries_size),
                                                  stream);
    } else {
      raft::copy(dataset_d.data(), blobs_in_val.data_handle(), dataset_size, stream);
      raft::copy(queries_d.data(), blobs_in_val.data_handle() + dataset_size, queries_size, stream);
    }

    std::vector<dist_t> values_h(nnz);
    std::vector<index_t> indices_h(nnz);
    std::vector<index_t> indptr_h(params.n_queries + 1);

    std::vector<index_t> row0_cols(row_nnz);
    std::vector<index_t> row0_indptr(2);
    bitmap_to_csr_host(filter_h, index_t{1}, params.n_dataset, row0_cols, row0_indptr);
    for (index_t i = 0; i < params.n_queries; ++i) {
      indptr_h[i] = i * row_nnz;
      std::copy(row0_cols.begin(), row0_cols.end(), indices_h.begin() + i * row_nnz);
    }
    indptr_h[params.n_queries] = nnz;

    gpu_sddmm(queries_d.data(),
              dataset_d.data(),
              values_h,
              indices_h,
              indptr_h,
              params.n_queries,
              params.n_dataset,
              params.dim,
              params.metric,
              stream);

    bool select_min = cuvs::distance::is_min_close(params.metric);

    std::vector<dist_t> out_val_h(
      params.n_queries * params.top_k,
      select_min ? std::numeric_limits<dist_t>::infinity() : std::numeric_limits<dist_t>::lowest());
    std::vector<index_t> out_idx_h(params.n_queries * params.top_k, static_cast<index_t>(0));

    out_val_d.resize(params.n_queries * params.top_k, stream);
    out_idx_d.resize(params.n_queries * params.top_k, stream);

    raft::update_device(out_val_d.data(), out_val_h.data(), out_val_h.size(), stream);
    raft::update_device(out_idx_d.data(), out_idx_h.data(), out_idx_h.size(), stream);

    raft::resource::sync_stream(handle);

    std::optional<std::vector<index_t>> optional_indices_h = std::nullopt;
    cpu_select_k(indptr_h,
                 indices_h,
                 values_h,
                 optional_indices_h,
                 params.n_queries,
                 params.n_dataset,
                 params.top_k,
                 out_val_h,
                 out_idx_h,
                 select_min);
    out_val_expected_d.resize(params.n_queries * params.top_k, stream);
    out_idx_expected_d.resize(params.n_queries * params.top_k, stream);

    raft::update_device(out_val_expected_d.data(), out_val_h.data(), out_val_h.size(), stream);
    raft::update_device(out_idx_expected_d.data(), out_idx_h.data(), out_idx_h.size(), stream);

    raft::resource::sync_stream(handle);
  }

  void Run()
  {
    auto dataset_raw = raft::make_device_matrix_view<const value_t, index_t, raft::row_major>(
      (const value_t*)dataset_d.data(), params.n_dataset, params.dim);

    auto queries = raft::make_device_matrix_view<const value_t, index_t, raft::row_major>(
      (const value_t*)queries_d.data(), params.n_queries, params.dim);

    auto dataset = brute_force::build(handle, dataset_raw, params.metric);

    auto filter =
      cuvs::core::bitset_view<bitset_t, index_t>((bitset_t*)filter_d.data(), params.n_dataset);

    auto out_val = raft::make_device_matrix_view<dist_t, index_t, raft::row_major>(
      out_val_d.data(), params.n_queries, params.top_k);
    auto out_idx = raft::make_device_matrix_view<index_t, index_t, raft::row_major>(
      out_idx_d.data(), params.n_queries, params.top_k);

    brute_force::search(handle,
                        dataset,
                        queries,
                        out_idx,
                        out_val,
                        cuvs::neighbors::filtering::bitset_filter(filter));
    ASSERT_TRUE(cuvs::neighbors::devArrMatchKnnPair(out_idx_expected_d.data(),
                                                    out_idx.data_handle(),
                                                    out_val_expected_d.data(),
                                                    out_val.data_handle(),
                                                    params.n_queries,
                                                    params.top_k,
                                                    0.001f,
                                                    stream,
                                                    true));
  }

 protected:
  raft::resources handle;
  cudaStream_t stream;

  PrefilteredBruteForceInputs<index_t> params;

  index_t nnz;

  rmm::device_uvector<value_t> dataset_d;
  rmm::device_uvector<value_t> queries_d;
  rmm::device_uvector<bitset_t> filter_d;

  rmm::device_uvector<dist_t> out_val_d;
  rmm::device_uvector<dist_t> out_val_expected_d;

  rmm::device_uvector<index_t> out_idx_d;
  rmm::device_uvector<index_t> out_idx_expected_d;
};

using PrefilteredBruteForceTestOnBitmap_float_int64 =
  PrefilteredBruteForceOnBitmapTest<float, float, int64_t>;
TEST_P(PrefilteredBruteForceTestOnBitmap_float_int64, Result) { Run(); }

using PrefilteredBruteForceTestOnBitmap_half_int64 =
  PrefilteredBruteForceOnBitmapTest<half, float, int64_t>;
TEST_P(PrefilteredBruteForceTestOnBitmap_half_int64, Result) { Run(); }

using PrefilteredBruteForceTestOnBitset_float_int64 =
  PrefilteredBruteForceOnBitsetTest<float, float, int64_t>;
TEST_P(PrefilteredBruteForceTestOnBitset_float_int64, Result) { Run(); }

using PrefilteredBruteForceTestOnBitset_half_int64 =
  PrefilteredBruteForceOnBitsetTest<half, float, int64_t>;
TEST_P(PrefilteredBruteForceTestOnBitset_half_int64, Result) { Run(); }

template <typename index_t>
const std::vector<PrefilteredBruteForceInputs<index_t>> selectk_inputs = {
  // Large enough (n_dataset, dim) to reach each of the three dispatch paths in
  // select_filtered_search_path. With a bitset filter these land on, respectively:
  // sddmm (300 rows pass), gather (24000 pass), and dense (90000 pass).
  {4, 300000, 128, 16, 0.001, cuvs::distance::DistanceType::L2Expanded},
  {4, 300000, 128, 16, 0.08, cuvs::distance::DistanceType::L2Expanded},
  {4, 300000, 128, 16, 0.08, cuvs::distance::DistanceType::InnerProduct},
  {4, 300000, 128, 16, 0.08, cuvs::distance::DistanceType::L2SqrtExpanded},
  {4, 300000, 128, 16, 0.08, cuvs::distance::DistanceType::CosineExpanded},
  {4, 300000, 128, 16, 0.30, cuvs::distance::DistanceType::L2Expanded},

  {8, 131072, 255, 255, 0.01, cuvs::distance::DistanceType::L2Expanded},
  {8, 131072, 255, 255, 0.01, cuvs::distance::DistanceType::InnerProduct},
  {8, 131072, 255, 255, 0.01, cuvs::distance::DistanceType::L2SqrtExpanded},
  {8, 131072, 255, 255, 0.01, cuvs::distance::DistanceType::CosineExpanded},
  {2, 131072, 255, 255, 0.4, cuvs::distance::DistanceType::L2Expanded},

  {8, 131072, 512, 16, 0.5, cuvs::distance::DistanceType::L2Expanded},
  {16, 131072, 2052, 16, 0.2, cuvs::distance::DistanceType::L2Expanded},
  {2, 8192, 255, 16, 0.01, cuvs::distance::DistanceType::InnerProduct},
  {2, 8192, 255, 16, 0.4, cuvs::distance::DistanceType::InnerProduct},
  {16, 8192, 512, 16, 0.5, cuvs::distance::DistanceType::InnerProduct},

  {128, 8192, 2052, 16, 0.2, cuvs::distance::DistanceType::InnerProduct},
  {1024, 8192, 1, 0, 0.1, cuvs::distance::DistanceType::L2Expanded},
  {1024, 8192, 3, 0, 0.1, cuvs::distance::DistanceType::InnerProduct},
  {1024, 8192, 5, 0, 0.1, cuvs::distance::DistanceType::L2SqrtExpanded},
  {1024, 8192, 8, 0, 0.1, cuvs::distance::DistanceType::CosineExpanded},

  {1024, 8192, 1, 1, 0.1, cuvs::distance::DistanceType::L2Expanded},
  {1024, 8192, 3, 1, 0.1, cuvs::distance::DistanceType::InnerProduct},
  {1024, 8192, 5, 1, 0.1, cuvs::distance::DistanceType::L2SqrtExpanded},
  {1024, 8192, 8, 1, 0.1, cuvs::distance::DistanceType::CosineExpanded},

  {1024, 8192, 34, 16, 0.1, cuvs::distance::DistanceType::L2Expanded},
  {1024, 8192, 35, 16, 0.15, cuvs::distance::DistanceType::L2Expanded},
  {1024, 8192, 36, 16, 0.135, cuvs::distance::DistanceType::L2Expanded},

  {1024, 8192, 34, 16, 0.1, cuvs::distance::DistanceType::InnerProduct},
  {1024, 8192, 35, 16, 0.15, cuvs::distance::DistanceType::InnerProduct},
  {1024, 8192, 36, 16, 0.135, cuvs::distance::DistanceType::InnerProduct},

  {1024, 8192, 34, 16, 0.1, cuvs::distance::DistanceType::L2SqrtExpanded},
  {1024, 8192, 35, 16, 0.15, cuvs::distance::DistanceType::L2SqrtExpanded},
  {1024, 8192, 36, 16, 0.135, cuvs::distance::DistanceType::L2SqrtExpanded},

  {1024, 8192, 34, 16, 0.1, cuvs::distance::DistanceType::CosineExpanded},
  {1024, 8192, 35, 16, 0.15, cuvs::distance::DistanceType::CosineExpanded},
  {1024, 8192, 36, 16, 0.135, cuvs::distance::DistanceType::CosineExpanded},

  {1024, 8192, 1, 16, 0.5, cuvs::distance::DistanceType::L2Expanded},
  {1024, 8192, 2, 16, 0.2, cuvs::distance::DistanceType::L2Expanded},

  {1024, 8192, 3, 16, 0.4, cuvs::distance::DistanceType::InnerProduct},
  {1024, 8192, 4, 16, 0.5, cuvs::distance::DistanceType::InnerProduct},
  {1024, 8192, 5, 16, 0.2, cuvs::distance::DistanceType::L2SqrtExpanded},
  {1024, 8192, 8, 16, 0.4, cuvs::distance::DistanceType::L2SqrtExpanded},
  {1024, 8192, 5, 16, 0.5, cuvs::distance::DistanceType::CosineExpanded},
  {1024, 8192, 8, 16, 0.2, cuvs::distance::DistanceType::CosineExpanded}};

INSTANTIATE_TEST_CASE_P(PrefilteredBruteForceOnBitmapTest,
                        PrefilteredBruteForceTestOnBitmap_float_int64,
                        ::testing::ValuesIn(selectk_inputs<int64_t>));

INSTANTIATE_TEST_CASE_P(PrefilteredBruteForceOnBitmapTest,
                        PrefilteredBruteForceTestOnBitmap_half_int64,
                        ::testing::ValuesIn(selectk_inputs<int64_t>));

INSTANTIATE_TEST_CASE_P(PrefilteredBruteForceOnBitsetTest,
                        PrefilteredBruteForceTestOnBitset_float_int64,
                        ::testing::ValuesIn(selectk_inputs<int64_t>));

INSTANTIATE_TEST_CASE_P(PrefilteredBruteForceOnBitsetTest,
                        PrefilteredBruteForceTestOnBitset_half_int64,
                        ::testing::ValuesIn(selectk_inputs<int64_t>));

}  // namespace cuvs::neighbors::brute_force
