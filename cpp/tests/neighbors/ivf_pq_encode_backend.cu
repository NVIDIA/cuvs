/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/serialize.hpp>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_pq {

namespace {

constexpr int64_t kRows   = 20000;
constexpr uint32_t kLists = 64;

bool device_supports_tensor_cores()
{
  int device = 0;
  int major  = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&device));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
  return major >= 8;
}

}  // namespace

class IvfPqEncodeBackend : public ::testing::Test {
 protected:
  raft::device_resources res_;

  auto make_dataset(int64_t n_rows, int64_t dim) -> raft::device_matrix<float, int64_t>
  {
    auto data = raft::make_device_matrix<float, int64_t>(res_, n_rows, dim);
    raft::random::RngState rng(7);
    raft::random::normal(res_, rng, data.data_handle(), n_rows * dim, 0.0f, 1.0f);
    return data;
  }

  auto make_params(uint32_t pq_dim, pq_encode_backend backend) -> index_params
  {
    index_params params;
    params.metric                   = cuvs::distance::DistanceType::L2Expanded;
    params.n_lists                  = kLists;
    params.pq_dim                   = pq_dim;
    params.kmeans_n_iters           = 10;
    params.kmeans_trainset_fraction = 1.0;
    params.encode_backend           = backend;
    return params;
  }

  // An index with the trained model of `trained` and a possibly different backend.
  auto with_backend(const index<int64_t>& trained, pq_encode_backend backend, uint32_t pq_dim)
    -> index<int64_t>
  {
    return build(res_,
                 make_params(pq_dim, backend),
                 trained.dim(),
                 trained.pq_centers(),
                 trained.centers(),
                 trained.centers_rot(),
                 trained.rotation_matrix());
  }

  auto transform_codes(const index<int64_t>& idx,
                       raft::device_matrix_view<const float, int64_t, raft::row_major> data)
    -> std::vector<uint8_t>
  {
    auto n_rows = data.extent(0);
    auto labels = raft::make_device_vector<uint32_t, int64_t>(res_, n_rows);
    auto codes  = raft::make_device_matrix<uint8_t, int64_t>(
      res_, n_rows, raft::ceildiv<int64_t>(idx.pq_dim() * idx.pq_bits(), 8));
    transform(res_, idx, data, labels.view(), codes.view());
    std::vector<uint8_t> out(codes.size());
    raft::update_host(
      out.data(), codes.data_handle(), out.size(), raft::resource::get_cuda_stream(res_));
    raft::resource::sync_stream(res_);
    return out;
  }

  static double mismatch_fraction(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b)
  {
    EXPECT_EQ(a.size(), b.size());
    size_t differ = 0;
    for (size_t i = 0; i < a.size(); i++) {
      differ += a[i] != b[i];
    }
    return static_cast<double>(differ) / static_cast<double>(a.size());
  }
};

// The codes of each backend against the baseline, for the same trained model. pq_len is 8, 16 and
// 32 here, which are the shapes all the backends accept.
TEST_F(IvfPqEncodeBackend, TransformCodes)
{
  struct config {
    pq_encode_backend backend;
    double max_mismatch;
  };
  // SIMT only differs from the baseline on exact ties; the tensor paths compute the distances
  // with TF32 (one pass) or close to FP32 (three passes).
  const std::vector<config> configs = {{pq_encode_backend::SIMT, 1e-4},
                                       {pq_encode_backend::TENSOR, 5e-3},
                                       {pq_encode_backend::TENSOR3, 1e-4}};
  // (dim, pq_dim) pairs with pq_len 8, 16 and 32
  for (auto [dim, pq_dim] :
       std::vector<std::pair<int64_t, uint32_t>>{{128, 16}, {256, 16}, {512, 16}}) {
    SCOPED_TRACE("dim " + std::to_string(dim) + ", pq_dim " + std::to_string(pq_dim));
    auto data = make_dataset(kRows, dim);
    auto view = raft::make_const_mdspan(data.view());
    auto base = build(res_, make_params(pq_dim, pq_encode_backend::BASELINE), view);
    ASSERT_EQ(base.encode_backend(), pq_encode_backend::BASELINE);
    const auto expected = transform_codes(base, view);
    for (const auto& c : configs) {
      SCOPED_TRACE("backend " + std::to_string(static_cast<int>(c.backend)));
      if (c.backend != pq_encode_backend::SIMT && !device_supports_tensor_cores()) {
        GTEST_SKIP() << "the tensor backends need compute capability 8.0";
      }
      auto idx = with_backend(base, c.backend, pq_dim);
      ASSERT_EQ(idx.encode_backend(), c.backend);
      const double mismatch = mismatch_fraction(expected, transform_codes(idx, view));
      EXPECT_LE(mismatch, c.max_mismatch);
      // One TF32 pass changes some codes, which shows that the backend is the one that ran
      if (c.backend == pq_encode_backend::TENSOR) { EXPECT_GT(mismatch, 0.0); }
    }
  }
}

// The setting needs a PER_SUBSPACE codebook with pq_bits == 8 and a pq_len the backend supports.
TEST_F(IvfPqEncodeBackend, UnsupportedIndexIsRejected)
{
  auto data = make_dataset(kRows, 128);
  auto view = raft::make_const_mdspan(data.view());

  auto params          = make_params(16, pq_encode_backend::TENSOR);
  params.codebook_kind = codebook_gen::PER_CLUSTER;
  EXPECT_THROW(build(res_, params, view), raft::logic_error);

  params         = make_params(16, pq_encode_backend::SIMT);
  params.pq_bits = 6;
  EXPECT_THROW(build(res_, params, view), raft::logic_error);

  // pq_len 4: the tensor backends need a multiple of 8, SIMT accepts it
  EXPECT_THROW(build(res_, make_params(32, pq_encode_backend::TENSOR), view), raft::logic_error);
  EXPECT_THROW(build(res_, make_params(32, pq_encode_backend::TENSOR3), view), raft::logic_error);
  EXPECT_NO_THROW(build(res_, make_params(32, pq_encode_backend::SIMT), view));

  // pq_len 64: beyond what any backend handles
  EXPECT_THROW(build(res_, make_params(2, pq_encode_backend::SIMT), view), raft::logic_error);

  // The same checks apply to the constructor
  index_params bad  = make_params(16, pq_encode_backend::TENSOR);
  bad.codebook_kind = codebook_gen::PER_CLUSTER;
  EXPECT_THROW(index<int64_t>(res_, bad, 128), raft::logic_error);
}

// The baseline accepts any index, as before.
TEST_F(IvfPqEncodeBackend, BaselineAcceptsEveryIndex)
{
  auto data            = make_dataset(kRows, 128);
  auto view            = raft::make_const_mdspan(data.view());
  auto params          = make_params(16, pq_encode_backend::BASELINE);
  params.codebook_kind = codebook_gen::PER_CLUSTER;
  params.pq_bits       = 6;
  auto idx             = build(res_, params, view);
  EXPECT_EQ(idx.encode_backend(), pq_encode_backend::BASELINE);
}

TEST_F(IvfPqEncodeBackend, SerializeRoundTrip)
{
  auto data = make_dataset(kRows, 128);
  auto view = raft::make_const_mdspan(data.view());
  for (auto backend : {pq_encode_backend::BASELINE,
                       pq_encode_backend::SIMT,
                       pq_encode_backend::TENSOR,
                       pq_encode_backend::TENSOR3}) {
    SCOPED_TRACE("backend " + std::to_string(static_cast<int>(backend)));
    auto idx = build(res_, make_params(16, backend), view);
    std::stringstream stream;
    serialize(res_, stream, idx);
    index<int64_t> loaded(res_);
    deserialize(res_, stream, &loaded);
    EXPECT_EQ(loaded.encode_backend(), backend);
  }
}

// A file in the previous format (version 4) has no setting: it loads with the baseline. The file
// is made from a current one by cutting out the setting and writing the old version number.
TEST_F(IvfPqEncodeBackend, VersionFourFileLoadsWithBaseline)
{
  auto data = make_dataset(kRows, 128);
  auto view = raft::make_const_mdspan(data.view());
  auto idx  = build(res_, make_params(16, pq_encode_backend::SIMT), view);
  std::stringstream stream;
  serialize(res_, stream, idx);
  const std::string current = stream.str();

  auto scalar_bytes = [&](auto value) {
    std::stringstream s;
    raft::serialize_scalar(res_, s, value);
    return s.str();
  };
  // The fields in front of the setting, in the order the serializer writes them
  std::stringstream prefix;
  raft::serialize_scalar(res_, prefix, 5);
  raft::serialize_scalar(res_, prefix, idx.size());
  raft::serialize_scalar(res_, prefix, idx.dim());
  raft::serialize_scalar(res_, prefix, idx.pq_bits());
  raft::serialize_scalar(res_, prefix, idx.pq_dim());
  raft::serialize_scalar(res_, prefix, idx.conservative_memory_allocation());
  raft::serialize_scalar(res_, prefix, idx.metric());
  raft::serialize_scalar(res_, prefix, idx.codebook_kind());
  raft::serialize_scalar(res_, prefix, idx.codes_layout());
  raft::serialize_scalar(res_, prefix, idx.n_lists());
  const size_t setting_at   = prefix.str().size();
  const size_t setting_size = scalar_bytes(pq_encode_backend::SIMT).size();
  const size_t version_size = scalar_bytes(5).size();
  ASSERT_EQ(scalar_bytes(4).size(), version_size);
  ASSERT_EQ(current.compare(0, setting_at, prefix.str()), 0);

  std::string v4 = scalar_bytes(4) + current.substr(version_size, setting_at - version_size) +
                   current.substr(setting_at + setting_size);
  std::stringstream old_stream(v4);
  index<int64_t> loaded(res_);
  deserialize(res_, old_stream, &loaded);
  EXPECT_EQ(loaded.encode_backend(), pq_encode_backend::BASELINE);
  EXPECT_EQ(loaded.size(), idx.size());
}

// The setting stays on an index that `extend` makes from another one.
TEST_F(IvfPqEncodeBackend, ExtendKeepsTheSetting)
{
  auto data                = make_dataset(kRows, 128);
  auto view                = raft::make_const_mdspan(data.view());
  auto params              = make_params(16, pq_encode_backend::TENSOR3);
  params.add_data_on_build = false;
  auto idx                 = build(res_, params, view);
  auto extended            = extend(res_, view, std::nullopt, idx);
  EXPECT_EQ(extended.encode_backend(), pq_encode_backend::TENSOR3);
  EXPECT_EQ(extended.size(), kRows);
}

}  // namespace cuvs::neighbors::ivf_pq
