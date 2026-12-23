/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#include <cuvs/preprocessing/rotate.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/util/itertools.hpp>

#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

namespace cuvs::preprocessing::rotation {

struct RotationInputs {
  int rows;
  int dim;
  rotator_kind rotator_type;
};

class RotationTest : public ::testing::TestWithParam<RotationInputs> {
 protected:
  raft::resources handle_;
  RotationInputs ps_   = GetParam();
  cudaStream_t stream_ = raft::resource::get_cuda_stream(handle_).get();

  std::vector<float> to_host(const float* data, size_t size)
  {
    std::vector<float> result(size);
    raft::update_host(result.data(), data, size, stream_);
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream_));
    return result;
  }

  static std::vector<double> row_norms(const std::vector<float>& h, int64_t rows, int64_t cols)
  {
    std::vector<double> norms(rows);
    for (int64_t i = 0; i < rows; ++i) {
      double sum = 0.0;
      for (int64_t j = 0; j < cols; ++j) {
        const double v = h[static_cast<size_t>(i) * static_cast<size_t>(cols) + j];
        sum += v * v;
      }
      norms[i] = std::sqrt(sum);
    }
    return norms;
  }

  void testRotate()
  {
    auto owner       = rotator<float>(handle_, ps_.dim, ps_.rotator_type, 137ULL);
    auto rot         = owner.view();
    const int64_t pd = rot.padded_dim;
    const int64_t n  = ps_.rows;

    auto in  = raft::make_device_matrix<float, int64_t>(handle_, n, pd);
    auto out = raft::make_device_matrix<float, int64_t>(handle_, n, pd);
    raft::random::RngState r(4242ULL);
    raft::random::uniform(handle_, r, in.data_handle(), in.size(), -1.0f, 1.0f);
    RAFT_CUDA_TRY(cudaMemsetAsync(out.data_handle(), 0, out.size() * sizeof(float), stream_));
    raft::resource::sync_stream(handle_, stream_);

    rotate(handle_, rot, raft::make_const_mdspan(in.view()), out.view());
    raft::resource::sync_stream(handle_, stream_);

    auto h_in      = to_host(in.data_handle(), in.size());
    auto h_out     = to_host(out.data_handle(), out.size());
    auto norms_in  = row_norms(h_in, n, pd);
    auto norms_out = row_norms(h_out, n, pd);
    for (int64_t i = 0; i < n; ++i) {
      ASSERT_GT(norms_in[i], 0.0) << " row " << i;
      // Orthogonal transform: ||Rx|| == ||x||. The tolerance is float32 slack
      // over pd accumulations, not a modelling allowance.
      ASSERT_NEAR(norms_out[i], norms_in[i], 1e-3 * norms_in[i]) << " row " << i;
    }

    // ...and it must actually mix the coordinates rather than copy them.
    size_t n_same = 0;
    for (size_t i = 0; i < h_in.size(); ++i) {
      if (h_in[i] == h_out[i]) { ++n_same; }
    }
    EXPECT_LT(n_same, h_in.size() / 2) << "rotate() left most coordinates untouched";

    if (ps_.rotator_type == rotator_kind::fht_kac) {
      // In-place rotation is documented as supported for fht_kac only.
      auto inplace = raft::make_device_matrix<float, int64_t>(handle_, n, pd);
      raft::copy(inplace.data_handle(), in.data_handle(), in.size(), stream_);
      raft::resource::sync_stream(handle_, stream_);
      rotate(handle_, rot, raft::make_const_mdspan(inplace.view()), inplace.view());
      raft::resource::sync_stream(handle_, stream_);
      ASSERT_TRUE(devArrMatch(out.data_handle(),
                              inplace.data_handle(),
                              out.size(),
                              cuvs::CompareApprox<float>(1e-5f),
                              stream_));
    } else {
      EXPECT_THROW(rotate(handle_, rot, raft::make_const_mdspan(in.view()), in.view()),
                   raft::logic_error);
    }

    // Compare automatic padding with explicitly zero-padded rows. Keep the
    // row count unchanged so matmul uses the same GEMM shape in both calls.
    const int64_t dim = static_cast<int64_t>(ps_.dim) - 1;
    auto unpadded     = raft::make_device_matrix<float, int64_t>(handle_, n, dim);
    auto automatic    = raft::make_device_matrix<float, int64_t>(handle_, n, pd);
    std::vector<float> h_unpadded(n * dim);
    std::vector<float> h_padded(n * pd, 0.0f);
    for (int64_t row = 0; row < n; ++row) {
      for (int64_t col = 0; col < dim; ++col) {
        h_unpadded[row * dim + col] = h_padded[row * pd + col] = h_in[row * pd + col];
      }
    }
    raft::update_device(unpadded.data_handle(), h_unpadded.data(), h_unpadded.size(), stream_);
    raft::update_device(in.data_handle(), h_padded.data(), h_padded.size(), stream_);
    rotate(handle_, rot, raft::make_const_mdspan(in.view()), out.view());
    rotate(handle_, rot, raft::make_const_mdspan(unpadded.view()), automatic.view());
    ASSERT_TRUE(devArrMatch(out.data_handle(),
                            automatic.data_handle(),
                            out.size(),
                            cuvs::CompareApprox<float>(1e-5f),
                            stream_));

    auto unpadded_out = raft::make_device_matrix_view<float, int64_t>(out.data_handle(), n, dim);
    EXPECT_THROW(rotate(handle_, rot, raft::make_const_mdspan(unpadded.view()), unpadded_out),
                 raft::logic_error);
    // Expanding tightly packed rows in place would overwrite unread input rows.
    auto aliased_in =
      raft::make_device_matrix_view<const float, int64_t>(out.data_handle(), n, dim);
    EXPECT_THROW(rotate(handle_, rot, aliased_in, out.view()), raft::logic_error);
    auto too_wide =
      raft::make_device_matrix_view<const float, int64_t>(in.data_handle(), n, pd + 1);
    EXPECT_THROW(rotate(handle_, rot, too_wide, out.view()), raft::logic_error);
    auto zero_width = raft::make_device_matrix_view<const float, int64_t>(in.data_handle(), n, 0);
    EXPECT_THROW(rotate(handle_, rot, zero_width, out.view()), raft::logic_error);
    auto fewer_rows = raft::make_device_matrix_view<float, int64_t>(out.data_handle(), n - 1, pd);
    EXPECT_THROW(rotate(handle_, rot, raft::make_const_mdspan(in.view()), fewer_rows),
                 raft::logic_error);
  }
};

TEST_P(RotationTest, Rotate) { testRotate(); }

INSTANTIATE_TEST_SUITE_P(
  RotationTest,
  RotationTest,
  ::testing::ValuesIn(raft::util::itertools::product<RotationInputs>(
    {13, 1000}, {64, 96, 100, 128, 960}, {rotator_kind::matmul, rotator_kind::fht_kac})));

TEST(RotationBasicTest, BufferValidation)
{
  raft::resources handle;
  auto owner             = rotator<float>(handle, 128);
  auto rot               = owner.view();
  constexpr int64_t rows = 1000, width = 128;
  auto storage = raft::make_device_vector<float, int64_t>(handle, 3 * rows * width + 4);
  auto* base   = storage.data_handle();
  auto input   = raft::make_device_matrix_view<const float, int64_t>(base, rows, width);
  auto output = raft::make_device_matrix_view<float, int64_t>(base + rows * width + 1, rows, width);
  EXPECT_THROW(rotate(handle, rot, input, output), raft::logic_error);
  output      = raft::make_device_matrix_view<float, int64_t>(base + rows * width + 4, rows, width);
  auto offset = raft::make_device_matrix_view<const float, int64_t>(base + 1, rows, width);
  EXPECT_THROW(rotate(handle, rot, offset, output), raft::logic_error);
  auto compact = raft::make_device_matrix_view<const float, int64_t>(base, rows, 127);
  auto overlap = raft::make_device_matrix_view<float, int64_t>(base + 4, rows, width);
  EXPECT_THROW(rotate(handle, rot, compact, overlap), raft::logic_error);
  auto bad_rot       = rot;
  bad_rot.padded_dim = 65536;
  EXPECT_THROW(rotate(handle, bad_rot, input, output), raft::logic_error);
}

TEST(RotationBasicTest, StateValidation)
{
  raft::resources handle;
  EXPECT_THROW(rotator<float>(handle, 0), raft::logic_error);
  EXPECT_THROW(rotator<float>(handle, -1), raft::logic_error);
  EXPECT_THROW(rotator<float>(handle, 65505), raft::logic_error);
  EXPECT_THROW(rotator<float>(handle, 128, static_cast<rotator_kind>(99)), raft::logic_error);
  rotator_view<const float> empty{};
  auto input  = raft::make_device_matrix_view<const float, int64_t>(nullptr, 0, 128);
  auto output = raft::make_device_matrix_view<float, int64_t>(nullptr, 0, 128);
  EXPECT_THROW(rotate(handle, empty, input, output), raft::logic_error);
}

TEST(RotationBasicTest, AutomaticSelection)
{
  raft::resources handle;
  auto automatic    = rotator<float>(handle, 256);
  auto explicit_fht = rotator<float>(handle, 256, rotator_kind::fht_kac);
  EXPECT_EQ(automatic.kind(), rotator_kind::fht_kac);
  ASSERT_TRUE(devArrMatch(automatic.flip_bits().data_handle(),
                          explicit_fht.flip_bits().data_handle(),
                          automatic.flip_bits().size(),
                          cuvs::Compare<uint8_t>(),
                          raft::resource::get_cuda_stream(handle).get()));

  // Model a device whose shared-memory budget cannot accommodate this FHT.
  auto& props             = raft::resource::get_device_properties(handle);
  props.sharedMemPerBlock = props.sharedMemPerBlockOptin = 512;
  EXPECT_THROW((rotator<float>(handle, 256, rotator_kind::fht_kac)), raft::logic_error);
  auto fallback        = rotator<float>(handle, 256);
  auto explicit_matmul = rotator<float>(handle, 256, rotator_kind::matmul);
  EXPECT_EQ(fallback.kind(), rotator_kind::matmul);
  ASSERT_TRUE(devArrMatch(fallback.rotation_matrix().data_handle(),
                          explicit_matmul.rotation_matrix().data_handle(),
                          fallback.rotation_matrix().size(),
                          cuvs::CompareApprox<float>(1e-6f),
                          raft::resource::get_cuda_stream(handle).get()));
}

TEST(RotationBasicTest, AdoptState)
{
  raft::resources handle;
  auto original = rotator<float>(handle, 128);
  auto* data    = original.flip_bits().data_handle();
  auto adopted  = rotator<float>(handle, std::move(original.state));
  EXPECT_EQ(adopted.kind(), rotator_kind::fht_kac);
  EXPECT_EQ(adopted.padded_dim, 128);
  EXPECT_EQ(adopted.flip_bits().data_handle(), data);
  auto invalid = raft::make_device_matrix<float, int64_t>(handle, 32, 64);
  EXPECT_THROW((rotator<float>(handle, std::move(invalid))), raft::logic_error);
  auto empty = raft::make_device_vector<uint8_t, int64_t>(handle, 0);
  EXPECT_THROW((rotator<float>(handle, std::move(empty))), raft::logic_error);
}

}  // namespace cuvs::preprocessing::rotation
