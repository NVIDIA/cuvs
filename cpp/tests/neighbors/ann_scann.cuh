/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../test_utils.cuh"
#include "ann_utils.cuh"
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/scann.hpp>
#include <cuvs/preprocessing/quantize/pq.hpp>

#include <algorithm>
#include <cmath>
#include <cuda/stream>
#include <memory>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/linalg/add.cuh>
#include <raft/linalg/map.cuh>
#include <raft/matrix/gather.cuh>
#include <rmm/cuda_stream_pool.hpp>
#include <rmm/mr/managed_memory_resource.hpp>
#include <thrust/sequence.h>
#include <vector>

namespace cuvs::neighbors::experimental::scann {

template <int BlockSize, typename DataT, typename IdxT>
__launch_bounds__(BlockSize) RAFT_KERNEL
  scann_recon_error_kernel(raft::device_matrix_view<const DataT, int64_t> database,
                           raft::device_matrix_view<const uint8_t, int64_t> codes,
                           raft::device_matrix_view<const float, uint32_t> codebook,
                           raft::device_matrix_view<const float, IdxT> centers,
                           raft::device_vector_view<const uint32_t, IdxT> labels,
                           raft::device_vector_view<float, int64_t> errors,
                           int64_t sub_dim)
{
  constexpr int kWarpSize      = 32;
  constexpr int kWarpsPerBlock = BlockSize / kWarpSize;
  const int lane_id            = threadIdx.x % kWarpSize;
  const int64_t row            = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock +
                      static_cast<int64_t>(threadIdx.x / kWarpSize);
  if (row >= database.extent(0)) { return; }

  const int64_t dim    = database.extent(1);
  const uint32_t label = labels(row);
  double sq_err        = 0.0;
  double norm_sq       = 0.0;
  for (int64_t d = lane_id; d < dim; d += kWarpSize) {
    const uint32_t code = codes(row, d / sub_dim);
    const float x_hat   = centers(label, d) + codebook(code, d);
    const double x      = database(row, d);
    const double err    = x - x_hat;
    sq_err += err * err;
    norm_sq += x * x;
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    sq_err += __shfl_xor_sync(0xFFFFFFFFu, sq_err, offset);
    norm_sq += __shfl_xor_sync(0xFFFFFFFFu, norm_sq, offset);
  }
  if (lane_id == 0) {
    const float norm = sqrtf(static_cast<float>(norm_sq));
    errors(row)      = sqrtf(static_cast<float>(sq_err)) / norm;
  }
}

struct scann_inputs {
  uint32_t num_db_vecs = 4096;
  uint32_t dim         = 64;

  cuvs::neighbors::experimental::scann::index_params index_params;

  scann_inputs()
  {
    index_params.n_leaves            = max(32u, min(1024u, num_db_vecs / 128u));
    index_params.kmeans_n_rows_train = num_db_vecs;
    index_params.pq_n_rows_train     = num_db_vecs;
  }
};
inline ::std::ostream& operator<<(::std::ostream& os, const scann_inputs& p)
{
  os << "dataset shape=" << p.num_db_vecs << "x" << p.dim
     << ", n_leaves=" << p.index_params.n_leaves
     << ", partitioning_eta=" << p.index_params.partitioning_eta
     << ", soar_lambda=" << p.index_params.soar_lambda << ", pq_dim=" << p.index_params.pq_dim
     << ", pq_bits=" << p.index_params.pq_bits
     << ", reordering_bf16=" << p.index_params.reordering_bf16
     << ", reordering_noise_shaping_threshold="
     << p.index_params.reordering_noise_shaping_threshold;

  return os;
}

template <typename DataT, typename IdxT>
class scann_test : public ::testing::TestWithParam<scann_inputs> {
 public:
  scann_test()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<scann_inputs>::GetParam())
  {
  }

  void gen_data()
  {
    const size_t n_elems = size_t{ps.num_db_vecs} * size_t{ps.dim};
    if (!cached_data_ || cached_data_->num_db_vecs != ps.num_db_vecs ||
        cached_data_->dim != ps.dim) {
      cached_data_.reset();
      auto entry        = std::make_shared<cached_dataset>(ps.num_db_vecs, ps.dim);
      auto entry_stream = raft::resource::get_cuda_stream(entry->res);
      entry->database.resize(n_elems, entry_stream);

      raft::random::RngState r(1234ULL);
      if constexpr (std::is_same<DataT, float>{}) {
        raft::random::uniform(
          entry->res, r, entry->database.data(), n_elems, DataT(0.1), DataT(2.0));
      } else {
        raft::random::uniformInt(
          entry->res, r, entry->database.data(), n_elems, DataT(1), DataT(20));
      }
      entry->h_database.resize(n_elems);
      raft::copy(entry->h_database.data(), entry->database.data(), n_elems, entry_stream);
      raft::resource::sync_stream(entry->res);
      cached_data_ = std::move(entry);
    }
    data_ = cached_data_;
  }

  auto build_only()
  {
    auto ipams = ps.index_params;

    auto db_view = raft::make_device_matrix_view<const DataT, int64_t>(
      data_->database.data(), ps.num_db_vecs, ps.dim);

    return cuvs::neighbors::experimental::scann::build(handle_, ipams, db_view);
  }

  auto build_only_host_input()
  {
    auto ipams = ps.index_params;

    auto db_view = raft::make_host_matrix_view<const DataT, int64_t>(
      data_->h_database.data(), ps.num_db_vecs, ps.dim);

    return cuvs::neighbors::experimental::scann::build(handle_, ipams, db_view);
  }

  auto build_only_host_input_overlap()
  {
    auto ipams = ps.index_params;

    // additional stream for overlapping HtoD copy
    size_t n_streams = 2;
    raft::resource::set_cuda_stream_pool(handle_,
                                         std::make_shared<rmm::cuda_stream_pool>(n_streams));

    auto db_view = raft::make_host_matrix_view<const DataT, int64_t>(
      data_->h_database.data(), ps.num_db_vecs, ps.dim);

    return cuvs::neighbors::experimental::scann::build(handle_, ipams, db_view);
  }

  template <typename BuildIndex>
  void run(BuildIndex build_index)
  {
    index<DataT, IdxT> index = build_index();

    // Simple checking of dimensions of index artifacts
    auto num_subspaces   = ps.dim / ps.index_params.pq_dim;
    auto num_pq_clusters = 1 << ps.index_params.pq_bits;

    ASSERT_EQ(index.quantized_residuals().extent(0), ps.num_db_vecs);
    ASSERT_EQ(index.quantized_residuals().extent(1), num_subspaces);

    ASSERT_EQ(index.quantized_soar_residuals().extent(0), ps.num_db_vecs);
    ASSERT_EQ(index.quantized_soar_residuals().extent(1), num_subspaces);

    ASSERT_EQ(index.pq_codebook().extent(0), num_pq_clusters);
    ASSERT_EQ(index.pq_codebook().extent(1), ps.dim);

    IdxT expected_bf16_size = ps.index_params.reordering_bf16 ? ps.dim * ps.num_db_vecs : 0;

    ASSERT_EQ(index.bf16_dataset().size(), expected_bf16_size);
    check_code_validity(index, num_subspaces, num_pq_clusters);
    check_reconstruction(index, num_subspaces);
  }

  void check_code_validity(const index<DataT, IdxT>& idx, int num_subspaces, int num_pq_clusters)
  {
    auto quant_res_host  = idx.quantized_residuals();
    auto quant_soar_host = idx.quantized_soar_residuals();

    bool all_zeros       = true;
    auto n_vecs_to_check = std::min(ps.num_db_vecs, 50u);
    for (IdxT i = 0; i < n_vecs_to_check * num_subspaces; i++) {
      if (quant_res_host.data_handle()[i] != 0) { all_zeros = false; }
      if (quant_soar_host.data_handle()[i] != 0) { all_zeros = false; }
      // Check that unpacked codes are in valid range
      if (ps.index_params.pq_bits == 4) {
        ASSERT_LT(quant_res_host.data_handle()[i], num_pq_clusters)
          << "AVQ quantized code out of range at position " << i;
        ASSERT_LT(quant_soar_host.data_handle()[i], num_pq_clusters)
          << "SOAR quantized code out of range at position " << i;
      }
    }
    ASSERT_FALSE(all_zeros) << "Quantized output contains all zeros";
  }

  void check_reconstruction(const index<DataT, IdxT>& idx, int num_subspaces)
  {
    const int64_t n_rows      = ps.num_db_vecs;
    const int64_t dim         = ps.dim;
    const int64_t sub_dim     = ps.index_params.pq_dim;
    const int64_t n_codes     = idx.pq_codebook().extent(0);
    const int64_t n_leaves    = idx.centers().extent(0);
    const int64_t n_subspaces = num_subspaces;

    ASSERT_EQ(static_cast<int64_t>(idx.pq_codebook().extent(1)), dim);
    ASSERT_EQ(static_cast<int64_t>(idx.centers().extent(1)), dim);
    ASSERT_EQ(sub_dim * n_subspaces, dim);

    // Check codes and labels for out-of-range values
    {
      auto h_codes  = idx.quantized_residuals();
      auto h_labels = raft::make_host_vector<uint32_t, int64_t>(handle_, n_rows);
      raft::copy(h_labels.data_handle(), idx.labels().data_handle(), h_labels.size(), stream_);
      raft::resource::sync_stream(handle_);
      for (int64_t r = 0; r < n_rows; r++) {
        ASSERT_LT(h_labels(r), n_leaves) << "Label out of range at row " << r;
        for (int64_t s = 0; s < n_subspaces; s++) {
          ASSERT_LT(h_codes(r, s), n_codes)
            << "PQ code out of range at row " << r << ", subspace " << s;
        }
      }
    }

    auto codes = raft::make_device_matrix<uint8_t, int64_t>(handle_, n_rows, n_subspaces);
    raft::copy(codes.data_handle(), idx.quantized_residuals().data_handle(), codes.size(), stream_);

    auto database_view =
      raft::make_device_matrix_view<const DataT, int64_t>(data_->database.data(), n_rows, dim);
    auto errors = raft::make_device_vector<float, int64_t>(handle_, n_rows);

    constexpr int kBlockSize     = 256;
    constexpr int kWarpsPerBlock = kBlockSize / 32;
    const int64_t n_blocks       = raft::ceildiv<int64_t>(n_rows, kWarpsPerBlock);
    scann_recon_error_kernel<kBlockSize, DataT, IdxT>
      <<<static_cast<uint32_t>(n_blocks), kBlockSize, 0, stream_.get()>>>(
        database_view,
        raft::make_const_mdspan(codes.view()),
        idx.pq_codebook(),
        idx.centers(),
        idx.labels(),
        errors.view(),
        sub_dim);
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    auto errors_host = raft::make_host_vector<float, int64_t>(handle_, n_rows);
    raft::copy(errors_host.data_handle(), errors.data_handle(), n_rows, stream_);
    raft::resource::sync_stream(handle_);

    double mean_error = 0.0;
    for (int64_t r = 0; r < n_rows; r++) {
      mean_error += errors_host(r);
    }
    mean_error /= static_cast<double>(n_rows);

    const double max_allowed_mean = (ps.index_params.pq_bits == 4) ? 0.45 : 0.275;
    ASSERT_LT(mean_error, max_allowed_mean)
      << "Mean relative reconstruction error too large: " << mean_error;
  }

  void SetUp() override  // NOLINT
  {
    gen_data();
  }

  void TearDown() override  // NOLINT
  {
    cudaGetLastError();
    raft::resource::sync_stream(handle_);
    data_.reset();
  }

  static void TearDownTestSuite() { cached_data_.reset(); }

 private:
  struct cached_dataset {
    uint32_t num_db_vecs;
    uint32_t dim;
    raft::resources res;
    rmm::device_uvector<DataT> database;
    std::vector<DataT> h_database;

    cached_dataset(uint32_t n, uint32_t d)
      : num_db_vecs(n), dim(d), database(0, raft::resource::get_cuda_stream(res))
    {
    }
  };

  inline static std::shared_ptr<cached_dataset> cached_data_;

  raft::resources handle_;
  cuda::stream_ref stream_;
  scann_inputs ps;                        // NOLINT
  std::shared_ptr<cached_dataset> data_;  // NOLINT
};

/* Test cases */
using test_cases_t = std::vector<scann_inputs>;

// concatenate parameter sets for different type
template <typename T>
auto operator+(const std::vector<T>& a, const std::vector<T>& b) -> std::vector<T>
{
  std::vector<T> res = a;
  res.insert(res.end(), b.begin(), b.end());
  return res;
}

template <typename B, typename A, typename F>
auto map(const std::vector<A>& xs, F f) -> std::vector<B>
{
  std::vector<B> ys(xs.size());
  std::transform(xs.begin(), xs.end(), ys.begin(), f);
  return ys;
}

inline auto with_dims(const std::vector<uint32_t>& dims) -> test_cases_t
{
  return map<scann_inputs>(dims, [](uint32_t d) {
    scann_inputs x;
    x.dim = d;
    return x;
  });
}

inline auto defaults() -> test_cases_t { return {scann_inputs{}}; }

inline auto small_dims_all_pq_bits() -> test_cases_t
{
  auto four_bit_ts = with_dims({2, 4, 6, 8, 10, 12, 14, 16, 18});

  for (auto& ts : four_bit_ts) {
    ts.index_params.pq_dim  = 2;
    ts.index_params.pq_bits = 4;
  }

  auto eight_bit_ts = with_dims({2, 4, 6, 8, 10, 12, 14, 16, 18});

  for (auto& ts : eight_bit_ts) {
    ts.index_params.pq_dim  = 2;
    ts.index_params.pq_bits = 8;
  }

  return four_bit_ts + eight_bit_ts;
}

inline auto big_dims_all_pq_bits() -> test_cases_t
{
  auto four_bit_ts = with_dims({64, 128, 256, 512, 1024, 2048});

  for (auto& ts : four_bit_ts) {
    ts.index_params.pq_dim  = 8;
    ts.index_params.pq_bits = 4;
  }

  auto eight_bit_ts = with_dims({64, 128, 256, 512, 1024, 2048});

  for (auto& ts : eight_bit_ts) {
    ts.index_params.pq_dim  = 8;
    ts.index_params.pq_bits = 8;
  }

  return four_bit_ts + eight_bit_ts;
}

inline auto bf16() -> test_cases_t
{
  scann_inputs ts;
  ts.index_params.reordering_bf16 = true;

  return {ts};
}

inline auto bf16_avq() -> test_cases_t
{
  scann_inputs ts;
  ts.index_params.reordering_bf16                    = true;
  ts.index_params.reordering_noise_shaping_threshold = 0.2;

  return {ts};
}

inline auto avq() -> test_cases_t
{
  scann_inputs ts;
  ts.index_params.partitioning_eta = 2;

  return {ts};
}

inline auto soar() -> test_cases_t
{
  scann_inputs ts;
  ts.index_params.soar_lambda = 1.5;

  return {ts};
}

/* Test instantiations */

#define TEST_BUILD(type)                                \
  TEST_P(type, build) /* NOLINT */                      \
  {                                                     \
    this->run([this]() { return this->build_only(); }); \
  }

#define TEST_BUILD_HOST_INPUT(type)                                \
  TEST_P(type, build_host_input) /* NOLINT */                      \
  {                                                                \
    this->run([this]() { return this->build_only_host_input(); }); \
  }

#define TEST_BUILD_HOST_INPUT_OVERLAP(type)                                \
  TEST_P(type, build_host_input_overlap) /* NOLINT */                      \
  {                                                                        \
    this->run([this]() { return this->build_only_host_input_overlap(); }); \
  }

#define INSTANTIATE(type, vals) \
  INSTANTIATE_TEST_SUITE_P(ScaNN, type, ::testing::ValuesIn(vals)); /* NOLINT */

}  // namespace cuvs::neighbors::experimental::scann
