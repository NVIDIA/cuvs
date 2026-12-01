/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../test_utils.cuh"

#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/util/itertools.hpp>

#include <rmm/cuda_stream_pool.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <type_traits>
#include <vector>

namespace cuvs::preprocessing::quantize::rabitq {

/** Mirrors detail::padded_dim(): the working dimension is `dim` rounded up to 32. */
constexpr int64_t expected_padded_dim(int64_t dim) { return raft::ceildiv<int64_t>(dim, 32) * 32; }

/** Mirrors detail::flip_bytes(): four sign-flip passes of `padded_dim` bits each. */
constexpr int64_t expected_flip_bytes(int64_t padded_dim) { return 4 * padded_dim / 8; }

struct RabitqQuantizationInputs {
  int rows;
  int dim;
  rotator_kind rotator_type;
  uint32_t ex_bits;
  bool use_fast;
};

std::ostream& operator<<(std::ostream& os, const RabitqQuantizationInputs& inputs)
{
  return os << "rows:" << inputs.rows << " dim:" << inputs.dim
            << " padded_dim:" << expected_padded_dim(inputs.dim)
            << " rotator:" << (inputs.rotator_type == rotator_kind::matmul ? "matmul" : "fht_kac")
            << " ex_bits:" << inputs.ex_bits << " use_fast:" << inputs.use_fast;
}

template <typename CodeT>
class RabitqQuantizationTest : public ::testing::TestWithParam<RabitqQuantizationInputs> {
 public:
  RabitqQuantizationTest()
    : ps_(::testing::TestWithParam<RabitqQuantizationInputs>::GetParam()),
      stream_(raft::resource::get_cuda_stream(handle_).get()),
      dataset_(raft::make_device_matrix<float, int64_t>(handle_, ps_.rows, ps_.dim)),
      centroid_(raft::make_device_vector<float, int64_t>(handle_, ps_.dim))
  {
  }

 protected:
  void SetUp() override
  {
    raft::random::RngState r(1234ULL);
    raft::random::uniform(handle_, r, dataset_.data_handle(), dataset_.size(), -1.0f, 1.0f);
    raft::random::uniform(handle_, r, centroid_.data_handle(), centroid_.size(), -0.5f, 0.5f);
    raft::resource::sync_stream(handle_, stream_);
  }

  // -------------------------------------------------------------------------
  // helpers
  // -------------------------------------------------------------------------

  params make_params() const
  {
    params p;
    p.ex_bits    = ps_.ex_bits;
    p.rotator    = ps_.rotator_type;
    p.seed       = 137ULL;
    p.delta_mode = delta_kind::reconstruction;
    p.use_fast   = ps_.use_fast;
    // The per-vector rescale search only runs when use_fast is false; keep it cheap.
    p.coarse_samples = 16;
    p.fine_samples   = 16;
    return p;
  }

  template <typename T>
  std::vector<T> to_host(const T* d_ptr, size_t len)
  {
    std::vector<T> h(len);
    raft::update_host(h.data(), d_ptr, len, stream_);
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream_));
    return h;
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

  /** The two peers must agree on the documented padding rule. */
  void verify_shape(rotator_view<const float> rot, encoder const& quant)
  {
    const int64_t padded = expected_padded_dim(ps_.dim);
    ASSERT_EQ(quant.dim, ps_.dim);
    ASSERT_EQ(quant.padded_dim, padded);
    ASSERT_EQ(rot.padded_dim, padded);
    ASSERT_EQ(padded % 32, 0);
    ASSERT_GE(padded, ps_.dim);
    ASSERT_LT(padded - ps_.dim, 32);
    ASSERT_EQ(static_cast<int>(rot.kind), static_cast<int>(ps_.rotator_type));
    ASSERT_EQ(quant.params_quantizer.ex_bits, ps_.ex_bits);
    if (ps_.use_fast) {
      ASSERT_TRUE(std::isfinite(quant.const_scaling_factor));
      ASSERT_GT(quant.const_scaling_factor, 0.0f);
    } else {
      // Unused on the slow path; the kernel substitutes 1.0 itself.
      ASSERT_EQ(quant.const_scaling_factor, 1.0f);
    }
  }

  /** The dense rotation matrix must be padded_dim x padded_dim and orthonormal. */
  void verify_matmul_state(rotator_view<const float> rot)
  {
    const int64_t padded = rot.padded_dim;
    ASSERT_EQ(rot.rotation_matrix.extent(0), padded);
    ASSERT_EQ(rot.rotation_matrix.extent(1), padded);
    ASSERT_EQ(rot.flip_bits.extent(0), 0);

    auto h = to_host(rot.rotation_matrix.data_handle(),
                     static_cast<size_t>(padded) * static_cast<size_t>(padded));
    // Spot-check the leading rows: unit norm and mutually orthogonal.
    const int64_t n_check = std::min<int64_t>(padded, 8);
    for (int64_t i = 0; i < n_check; ++i) {
      for (int64_t j = i; j < n_check; ++j) {
        double dot = 0.0;
        for (int64_t k = 0; k < padded; ++k) {
          dot += double(h[static_cast<size_t>(i) * padded + k]) *
                 double(h[static_cast<size_t>(j) * padded + k]);
        }
        ASSERT_NEAR(dot, (i == j) ? 1.0 : 0.0, 1e-4)
          << "rotation_matrix rows " << i << " and " << j << " are not orthonormal";
      }
    }
  }

  /** The packed Kac's-walk sign bits must have the documented size and be mixed. */
  void verify_fht_kac_state(rotator_view<const float> rot)
  {
    const int64_t n_bytes = expected_flip_bytes(rot.padded_dim);
    ASSERT_EQ(rot.flip_bits.extent(0), n_bytes);
    ASSERT_EQ(rot.rotation_matrix.extent(0), 0);
    ASSERT_EQ(rot.rotation_matrix.extent(1), 0);

    auto h            = to_host(rot.flip_bits.data_handle(), static_cast<size_t>(n_bytes));
    size_t n_set_bits = 0;
    for (auto byte : h) {
      for (int k = 0; k < 8; ++k) {
        n_set_bits += (byte >> k) & 1u;
      }
    }
    // An all-zero or all-one flip pattern would degenerate the random rotation
    // into a plain Hadamard transform.
    ASSERT_GT(n_set_bits, 0u);
    ASSERT_LT(n_set_bits, static_cast<size_t>(n_bytes) * 8);
  }

  void verify_state(rotator_view<const float> rot)
  {
    if (ps_.rotator_type == rotator_kind::matmul) {
      verify_matmul_state(rot);
    } else {
      verify_fht_kac_state(rot);
    }
  }

  /** Codes hold `ex_bits + 1` bit unsigned values and must not be all zero. */
  std::vector<CodeT> verify_codes(const CodeT* d_codes, size_t len)
  {
    auto h                  = to_host(d_codes, len);
    const uint32_t max_code = (1u << (ps_.ex_bits + 1)) - 1u;
    size_t n_out_of_range   = 0;
    bool all_zero           = true;
    for (size_t i = 0; i < len; ++i) {
      if (static_cast<uint32_t>(h[i]) > max_code) { ++n_out_of_range; }
      if (h[i] != CodeT{0}) { all_zero = false; }
    }
    EXPECT_EQ(n_out_of_range, 0u) << n_out_of_range << " of " << len << " codes exceed the "
                                  << (ps_.ex_bits + 1) << "-bit range [0, " << max_code << "]";
    EXPECT_FALSE(all_zero) << "quantized codes are all zero";
    return h;
  }

  void verify_finite(const float* d_ptr, size_t len, const char* what, bool positive = false)
  {
    auto h       = to_host(d_ptr, len);
    size_t n_bad = 0;
    for (size_t i = 0; i < len; ++i) {
      if (!std::isfinite(h[i]) || (positive && !(h[i] > 0.0f))) { ++n_bad; }
    }
    EXPECT_EQ(n_bad, 0u) << n_bad << " of " << len << " " << what << " values are not finite"
                         << (positive ? " and strictly positive" : "");
  }

  /** vl is documented as `delta * -(2^ex_bits - 0.5)`. */
  void verify_vl(const float* d_delta, const float* d_vl, int64_t rows)
  {
    auto h_delta   = to_host(d_delta, static_cast<size_t>(rows));
    auto h_vl      = to_host(d_vl, static_cast<size_t>(rows));
    const float cb = -(static_cast<float>(1u << ps_.ex_bits) - 0.5f);
    for (int64_t i = 0; i < rows; ++i) {
      const float expected = h_delta[i] * cb;
      ASSERT_NEAR(h_vl[i], expected, 1e-5f * std::fabs(expected) + 1e-20f) << " row " << i;
    }
  }

  void expect_same_codes(std::vector<CodeT> const& a, std::vector<CodeT> const& b, const char* what)
  {
    ASSERT_EQ(a.size(), b.size());
    size_t n_diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
      if (a[i] != b[i]) { ++n_diff; }
    }
    EXPECT_EQ(n_diff, 0u) << what << ": " << n_diff << " of " << a.size() << " codes differ";
  }

  // -------------------------------------------------------------------------
  // 1. factories: consistent padded_dim, non-degenerate + reproducible state
  // -------------------------------------------------------------------------
  void testInit()
  {
    auto p = make_params();
    auto empty =
      raft::make_device_matrix_view<const float, int64_t>(dataset_.data_handle(), 0, ps_.dim);
    auto first  = quantize<CodeT>(handle_, p, empty);
    auto second = quantize<CodeT>(handle_, p, empty);
    auto a      = first.const_manifest_view();
    auto b      = second.const_manifest_view();
    verify_shape(a.rotator, a.encoder);
    verify_state(a.rotator);
    ASSERT_EQ(a.encoder.const_scaling_factor, b.encoder.const_scaling_factor);
    ASSERT_FALSE(a.centroid.has_value());
    if (p.rotator == rotator_kind::matmul) {
      ASSERT_TRUE(devArrMatch(a.rotator.rotation_matrix.data_handle(),
                              b.rotator.rotation_matrix.data_handle(),
                              a.rotator.rotation_matrix.size(),
                              cuvs::Compare<float>(),
                              stream_));
    } else {
      ASSERT_TRUE(devArrMatch(a.rotator.flip_bits.data_handle(),
                              b.rotator.flip_bits.data_handle(),
                              a.rotator.flip_bits.size(),
                              cuvs::Compare<uint8_t>(),
                              stream_));
    }
    p.ex_bits = 9;
    EXPECT_THROW(quantize<CodeT>(handle_, p, empty), raft::logic_error);
  }

  void testRotate()
  {
    const auto p = make_params();
    auto empty =
      raft::make_device_matrix_view<const float, int64_t>(dataset_.data_handle(), 0, ps_.dim);
    auto encoded     = quantize<CodeT>(handle_, p, empty);
    auto rot         = encoded.const_manifest_view().rotator;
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

  void testTransform()
  {
    auto p          = make_params();
    const int64_t n = ps_.rows;
    auto h_input    = raft::make_host_matrix<float, int64_t>(n, ps_.dim);
    raft::copy(h_input.data_handle(), dataset_.data_handle(), dataset_.size(), stream_);
    raft::resource::sync_stream(handle_);
    std::vector<CodeT> uncentered;
    for (auto rule : {delta_kind::reconstruction, delta_kind::unbiased, delta_kind::plain}) {
      p.delta_mode = rule;
      for (bool center : {false, true}) {
        std::optional<raft::device_vector_view<const float, int64_t>> c;
        if (center) { c = raft::make_const_mdspan(centroid_.view()); }
        auto device = quantize<CodeT>(handle_,
                                      p,
                                      raft::make_const_mdspan(dataset_.view()),
                                      factor_mode::distance_and_reconstruction,
                                      c);
        auto host   = quantize<CodeT>(
          handle_, p, raft::make_const_mdspan(h_input.view()), factor_mode::distance, c);
        auto a = device.data_const_view();
        auto b = host.data_const_view();
        ASSERT_TRUE(a.delta.has_value());
        ASSERT_TRUE(a.vl.has_value());
        EXPECT_FALSE(b.delta.has_value());
        EXPECT_FALSE(b.vl.has_value());
        EXPECT_EQ(device.n_rows(), n);
        EXPECT_EQ(device.dim(), ps_.dim);
        ASSERT_TRUE(a.factors && a.delta && a.vl);
        ASSERT_TRUE(b.factors.has_value());
        auto codes = verify_codes(a.codes.data_handle(), a.codes.size());
        expect_same_codes(
          codes, to_host(b.codes.data_handle(), b.codes.size()), "host/device codes");
        ASSERT_TRUE(devArrMatch(a.factors->data_handle(),
                                b.factors->data_handle(),
                                a.factors->size(),
                                cuvs::Compare<float>(),
                                stream_));
        verify_finite(a.factors->data_handle(), a.factors->size(), "distance factors");
        verify_finite(a.delta->data_handle(), n, "delta", true);
        verify_vl(a.delta->data_handle(), a.vl->data_handle(), n);
        auto reconstruction = quantize<CodeT>(
          handle_, p, raft::make_const_mdspan(dataset_.view()), factor_mode::reconstruction, c);
        auto reconstruction_data = reconstruction.data_const_view();
        EXPECT_FALSE(reconstruction_data.factors.has_value());
        ASSERT_TRUE(reconstruction_data.delta && reconstruction_data.vl);
        EXPECT_TRUE(devArrMatch(a.codes.data_handle(),
                                reconstruction_data.codes.data_handle(),
                                a.codes.size(),
                                cuvs::Compare<CodeT>(),
                                stream_));
        EXPECT_TRUE(devArrMatch(a.delta->data_handle(),
                                reconstruction_data.delta->data_handle(),
                                n,
                                cuvs::Compare<float>(),
                                stream_));
        EXPECT_TRUE(devArrMatch(a.vl->data_handle(),
                                reconstruction_data.vl->data_handle(),
                                n,
                                cuvs::Compare<float>(),
                                stream_));
        auto state = device.const_manifest_view();
        EXPECT_EQ(state.centroid.has_value(), center);
        if (center) {
          ASSERT_TRUE(state.centroid.has_value());
          EXPECT_NE(state.centroid->data_handle(), centroid_.data_handle());
          ASSERT_TRUE(devArrMatch(state.centroid->data_handle(),
                                  centroid_.data_handle(),
                                  ps_.dim,
                                  cuvs::Compare<float>(),
                                  stream_));
          EXPECT_NE(codes, uncentered);
        } else {
          uncentered = codes;
        }
        check_math(device, raft::make_const_mdspan(dataset_.view()));
      }
    }
  }

  template <typename DatasetT>
  void check_math(DatasetT const& result, raft::device_matrix_view<const float, int64_t> input)
  {
    auto state      = result.const_manifest_view();
    auto data       = result.data_const_view();
    const int64_t n = result.n_rows(), dim = state.encoder.padded_dim;
    auto rotated   = raft::make_device_matrix<float, int64_t>(handle_, n, dim);
    auto rotated_c = raft::make_device_matrix<float, int64_t>(handle_, 1, dim);
    rotate(handle_, state.rotator, input, rotated.view());
    std::vector<float> c(dim, 0.0f);
    if (state.centroid) {
      rotate(handle_,
             state.rotator,
             raft::make_device_matrix_view<const float, int64_t>(
               state.centroid->data_handle(), 1, result.dim()),
             rotated_c.view());
      c = to_host(rotated_c.data_handle(), dim);
    }
    auto x     = to_host(rotated.data_handle(), rotated.size());
    auto codes = to_host(data.codes.data_handle(), data.codes.size());
    ASSERT_TRUE(data.factors && data.delta && data.vl);
    auto factors    = to_host(data.factors->data_handle(), data.factors->size());
    auto delta      = to_host(data.delta->data_handle(), n);
    auto vl         = to_host(data.vl->data_handle(), n);
    const double cb = -(double(1u << state.encoder.params_quantizer.ex_bits) - 0.5);
    for (int64_t row = 0; row < n; ++row) {
      double norm2 = 0, dot = 0, cent_dot = 0, code_norm2 = 0;
      for (int64_t col = 0; col < dim; ++col) {
        double residual = float(x[row * dim + col] - c[col]);
        double level    = double(codes[row * dim + col]) + cb;
        norm2 += residual * residual;
        dot += residual * level;
        cent_dot += c[col] * level;
        code_norm2 += level * level;
      }
      double denom          = dot + 1e-30;
      double expected_add   = norm2 + 2 * norm2 * cent_dot / denom;
      double expected_scale = -2 * norm2 / denom;
      double error =
        2 * std::sqrt(norm2) * 1.9 *
        std::sqrt(std::max(0.0, (norm2 * code_norm2 / (denom * denom) - 1) / (dim - 1)));
      EXPECT_NEAR(factors[3 * row], expected_add, 3e-4 * std::abs(expected_add) + 2e-5);
      EXPECT_NEAR(factors[3 * row + 1], expected_scale, 3e-4 * std::abs(expected_scale) + 2e-5);
      EXPECT_NEAR(factors[3 * row + 2], error, 3e-4 * std::abs(error) + 1e-3);
      double norm = std::sqrt(norm2), code_norm = std::sqrt(code_norm2);
      double cos = dot / (norm * code_norm + 1e-30), ratio = norm / (code_norm + 1e-30);
      double expected_delta = ratio * cos;
      if (state.encoder.params_quantizer.delta_mode == delta_kind::unbiased)
        expected_delta = ratio / (cos + 1e-30);
      if (state.encoder.params_quantizer.delta_mode == delta_kind::plain) expected_delta = ratio;
      EXPECT_NEAR(delta[row], expected_delta, 1e-5 * std::abs(expected_delta) + 1e-7);
      EXPECT_NEAR(vl[row], expected_delta * cb, 1e-5 * std::abs(expected_delta * cb) + 1e-7);
    }
    for (int64_t row = 0; row < n; ++row) {
      for (int64_t col = 0; col < dim; ++col) {
        x[row * dim + col] -= c[col];
      }
    }
    raft::copy(rotated.data_handle(), x.data(), x.size(), stream_);
    for (auto mode : {factor_mode::distance,
                      factor_mode::reconstruction,
                      factor_mode::distance_and_reconstruction}) {
      auto residual_output =
        quantize_residuals<CodeT>(handle_, state, raft::make_const_mdspan(rotated.view()), mode);
      auto out = residual_output.data_const_view();
      EXPECT_EQ(out.factors.has_value(), mode != factor_mode::reconstruction);
      EXPECT_EQ(out.delta.has_value(), mode != factor_mode::distance);
      EXPECT_EQ(out.vl.has_value(), mode != factor_mode::distance);
      EXPECT_TRUE(devArrMatch(out.codes.data_handle(),
                              data.codes.data_handle(),
                              out.codes.size(),
                              cuvs::Compare<CodeT>(),
                              stream_));
      if (out.factors) {
        EXPECT_TRUE(devArrMatch(out.factors->data_handle(),
                                data.factors->data_handle(),
                                out.factors->size(),
                                cuvs::Compare<float>(),
                                stream_));
      }
      if (out.delta) {
        EXPECT_TRUE(devArrMatch(
          out.delta->data_handle(), data.delta->data_handle(), n, cuvs::Compare<float>(), stream_));
        EXPECT_TRUE(devArrMatch(
          out.vl->data_handle(), data.vl->data_handle(), n, cuvs::Compare<float>(), stream_));
      }
    }
  }

 private:
  raft::resources handle_;
  RabitqQuantizationInputs ps_;
  cudaStream_t stream_;
  raft::device_matrix<float, int64_t, raft::row_major> dataset_;
  raft::device_vector<float, int64_t> centroid_;
};

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

/**
 * Codes of `ex_bits + 1 <= 8` bits fit uint8_t. The dim sweep covers
 * power-of-two padded dims (64, 128), non-power-of-two ones (96, 960 -> the
 * truncated FHT plus Kac's walk) and one dim that actually gets padded
 * (100 -> 128). The two row counts straddle the FHT warp/cooperative kernel
 * switch (1000 vectors).
 */
const std::vector<RabitqQuantizationInputs> generate_inputs_narrow()
{
  auto inputs = raft::util::itertools::product<RabitqQuantizationInputs>(
    {13, 1000},
    {64, 96, 100, 128},
    {rotator_kind::matmul, rotator_kind::fht_kac},
    {1u, 3u},
    {true});
  // dim = 960 exercises the non-power-of-two FHT with trunc_dim = 512, and one
  // matmul instance covers the same width.
  auto fht_960 = raft::util::itertools::product<RabitqQuantizationInputs>(
    {13, 1000}, {960}, {rotator_kind::fht_kac}, {3u}, {true});
  auto matmul_960 = raft::util::itertools::product<RabitqQuantizationInputs>(
    {1000}, {960}, {rotator_kind::matmul}, {3u}, {true});
  // use_fast = false runs the per-vector rescale search instead of the shared
  // pre-estimated scaling factor.
  auto slow = raft::util::itertools::product<RabitqQuantizationInputs>(
    {64}, {96, 128}, {rotator_kind::fht_kac}, {1u, 3u}, {false});

  inputs.insert(inputs.end(), fht_960.begin(), fht_960.end());
  inputs.insert(inputs.end(), matmul_960.begin(), matmul_960.end());
  inputs.insert(inputs.end(), slow.begin(), slow.end());
  return inputs;
}

/** ex_bits = 8 needs 9 code bits, so those configurations require uint16_t. */
const std::vector<RabitqQuantizationInputs> generate_inputs_wide()
{
  return raft::util::itertools::product<RabitqQuantizationInputs>(
    {512}, {96, 128}, {rotator_kind::matmul, rotator_kind::fht_kac}, {5u, 8u}, {true});
}

typedef RabitqQuantizationTest<uint8_t> RabitqQuantizationTest_uint8t;
TEST_P(RabitqQuantizationTest_uint8t, Init) { this->testInit(); }
TEST_P(RabitqQuantizationTest_uint8t, Rotate) { this->testRotate(); }
TEST_P(RabitqQuantizationTest_uint8t, Transform) { this->testTransform(); }

typedef RabitqQuantizationTest<uint16_t> RabitqQuantizationTest_uint16t;
TEST_P(RabitqQuantizationTest_uint16t, Init) { this->testInit(); }
TEST_P(RabitqQuantizationTest_uint16t, Rotate) { this->testRotate(); }
TEST_P(RabitqQuantizationTest_uint16t, Transform) { this->testTransform(); }

INSTANTIATE_TEST_CASE_P(RabitqQuantizationTest,
                        RabitqQuantizationTest_uint8t,
                        ::testing::ValuesIn(generate_inputs_narrow()));
INSTANTIATE_TEST_CASE_P(RabitqQuantizationTest,
                        RabitqQuantizationTest_uint16t,
                        ::testing::ValuesIn(generate_inputs_wide()));

// ---------------------------------------------------------------------------
// Checks that do not depend on the sweep
// ---------------------------------------------------------------------------

TEST(RabitqQuantizationBasicTest, CodeWidthValidation)
{
  raft::resources handle;
  auto input = raft::make_device_matrix<float, int64_t>(handle, 0, 128);
  params p;
  p.ex_bits = 8;
  auto data = raft::make_const_mdspan(input.view());
  EXPECT_THROW(quantize(handle, p, data), raft::logic_error);
  EXPECT_NO_THROW(quantize<uint16_t>(handle, p, data));
}

TEST(RabitqQuantizationBasicTest, Validation)
{
  raft::resources handle;
  auto input = raft::make_device_matrix<float, int64_t>(handle, 0, 33);
  auto data  = raft::make_const_mdspan(input.view());
  params p;
  p.use_fast = false;
  EXPECT_THROW(quantize(handle, p, data, static_cast<factor_mode>(99)), raft::logic_error);
  auto c = raft::make_device_vector<float, int64_t>(handle, 32);
  EXPECT_THROW(quantize(handle,
                        p,
                        data,
                        factor_mode::distance,
                        std::make_optional(raft::make_const_mdspan(c.view()))),
               raft::logic_error);
  auto bad = raft::make_device_matrix_view<const float, int64_t>(input.data_handle(), 0, 0);
  EXPECT_THROW(quantize(handle, p, bad), raft::logic_error);
  p.coarse_samples = 0;
  EXPECT_THROW(quantize(handle, p, data), raft::logic_error);
  p.coarse_samples = 64;
  auto initialized = quantize(handle, p, data);
  auto state       = initialized.const_manifest_view();
  EXPECT_THROW(quantize_residuals(handle, state, data), raft::logic_error);
  auto residuals = raft::make_device_matrix_view<const float, int64_t>(nullptr, 0, 64);
  auto bad_state = state;
  bad_state.encoder.padded_dim = 96;
  EXPECT_THROW(quantize(handle, bad_state, data), raft::logic_error);
  EXPECT_THROW(quantize_residuals(handle, bad_state, residuals), raft::logic_error);
  bad_state          = state;
  bad_state.centroid = raft::make_const_mdspan(c.view());
  EXPECT_THROW(quantize(handle, bad_state, data), raft::logic_error);
  bad_state                                   = state;
  bad_state.encoder.const_scaling_factor      = std::numeric_limits<float>::quiet_NaN();
  bad_state.encoder.params_quantizer.use_fast = true;
  EXPECT_THROW(quantize(handle, bad_state, data), raft::logic_error);
  for (auto mode : {factor_mode::distance,
                    factor_mode::reconstruction,
                    factor_mode::distance_and_reconstruction}) {
    auto empty = quantize_residuals(handle, state, residuals, mode);
    EXPECT_EQ(empty.n_rows(), 0);
    EXPECT_EQ(empty.dim(), 33);
    EXPECT_EQ(empty.data_const_view().factors.has_value(), mode != factor_mode::reconstruction);
    EXPECT_EQ(empty.data_const_view().delta.has_value(), mode != factor_mode::distance);
  }
}

TEST(RabitqQuantizationBasicTest, RotationBufferValidation)
{
  raft::resources handle;
  params p;
  p.use_fast             = false;
  auto seed              = raft::make_device_matrix_view<const float, int64_t>(nullptr, 0, 128);
  auto encoded           = quantize(handle, p, seed);
  auto rot               = encoded.const_manifest_view().rotator;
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
  auto too_wide = raft::make_device_matrix_view<const float, int64_t>(nullptr, 0, 65505);
  EXPECT_THROW(quantize(handle, p, too_wide), raft::logic_error);
  auto bad_rot       = rot;
  bad_rot.padded_dim = 65536;
  EXPECT_THROW(rotate(handle, bad_rot, input, output), raft::logic_error);
}

TEST(RabitqQuantizationBasicTest, EmptyInput)
{
  raft::resources handle;
  auto input  = raft::make_device_matrix<float, int64_t>(handle, 0, 33);
  auto output = raft::make_device_matrix<float, int64_t>(handle, 0, 64);
  for (auto kind : {rotator_kind::matmul, rotator_kind::fht_kac}) {
    for (auto mode : {factor_mode::distance,
                      factor_mode::reconstruction,
                      factor_mode::distance_and_reconstruction}) {
      params p;
      p.rotator   = kind;
      p.use_fast  = false;
      auto result = quantize(handle, p, raft::make_const_mdspan(input.view()), mode);
      EXPECT_EQ(result.n_rows(), 0);
      EXPECT_EQ(result.dim(), 33);
      EXPECT_EQ(result.data_const_view().factors.has_value(), mode != factor_mode::reconstruction);
      EXPECT_EQ(result.data_const_view().vl.has_value(), mode != factor_mode::distance);
      EXPECT_EQ(result.data_const_view().delta.has_value(), mode != factor_mode::distance);
      EXPECT_NO_THROW(rotate(handle,
                             result.const_manifest_view().rotator,
                             raft::make_const_mdspan(input.view()),
                             output.view()));
    }
  }
}

TEST(RabitqQuantizationBasicTest, ZeroVectors)
{
  raft::resources handle;
  auto stream = raft::resource::get_cuda_stream(handle);
  auto input  = raft::make_device_matrix<float, int64_t>(handle, 3, 96);
  RAFT_CUDA_TRY(
    cudaMemsetAsync(input.data_handle(), 0, input.size() * sizeof(float), stream.get()));
  for (uint32_t bits = 0; bits <= 8; ++bits) {
    for (auto mode : {delta_kind::reconstruction, delta_kind::unbiased, delta_kind::plain}) {
      params p;
      p.ex_bits    = bits;
      p.delta_mode = mode;
      p.use_fast   = false;
      auto result  = quantize<uint16_t>(
        handle, p, raft::make_const_mdspan(input.view()), factor_mode::distance_and_reconstruction);
      auto data = result.data_const_view();
      ASSERT_TRUE(data.factors && data.delta && data.vl);
      std::vector<float> values(15);
      raft::copy(values.data(), data.factors->data_handle(), 9, stream);
      raft::copy(values.data() + 9, data.delta->data_handle(), 3, stream);
      raft::copy(values.data() + 12, data.vl->data_handle(), 3, stream);
      raft::resource::sync_stream(handle);
      for (float value : values) {
        EXPECT_TRUE(std::isfinite(value));
        EXPECT_EQ(value, 0.0f);
      }
    }
  }
}

TEST(RabitqQuantizationBasicTest, DatasetOwnership)
{
  using dataset_t = cuvs::device_rabitq_dataset<float, int64_t>;
  static_assert(std::is_trivially_copyable_v<dataset_t::const_view_type>);
  static_assert(std::is_default_constructible_v<dataset_t::const_view_type>);
  raft::resources handle;
  auto stream = raft::resource::get_cuda_stream(handle);
  auto input  = raft::make_device_matrix<float, int64_t>(handle, 2, 33);
  auto c      = raft::make_device_vector<float, int64_t>(handle, 33);
  std::vector<float> zeros(input.size(), 0), center(33, 0.25f);
  raft::copy(input.data_handle(), zeros.data(), zeros.size(), stream);
  raft::copy(c.data_handle(), center.data(), center.size(), stream);
  auto result                     = quantize(handle,
                         params{},
                         raft::make_const_mdspan(input.view()),
                         factor_mode::distance_and_reconstruction,
                         std::make_optional(raft::make_const_mdspan(c.view())));
  dataset_t::const_view_type view = result.view();
  ASSERT_TRUE(view.manifest_view().centroid.has_value());
  EXPECT_NE(view.manifest_view().centroid->data_handle(), c.data_handle());
  auto ptr   = view.data_view().codes.data_handle();
  auto moved = std::move(result);
  EXPECT_EQ(moved.n_rows(), 2);
  EXPECT_EQ(moved.dim(), 33);
  EXPECT_EQ(moved.data_const_view().codes.data_handle(), ptr);
  RAFT_CUDA_TRY(cudaMemsetAsync(c.data_handle(), 0, c.size() * sizeof(float), stream.get()));
  std::vector<float> copied(33);
  raft::copy(copied.data(), view.manifest_view().centroid->data_handle(), copied.size(), stream);
  raft::resource::sync_stream(handle);
  EXPECT_EQ(copied, center);
}

TEST(RabitqQuantizationBasicTest, QuantizeMatchesIndependentChunks)
{
  raft::resources handle;
  auto stream = raft::resource::get_cuda_stream(handle);
  raft::resources pooled(handle);
  raft::resource::set_cuda_stream_pool(pooled, std::make_shared<rmm::cuda_stream_pool>(1));
  constexpr int64_t rows = 2 * 32768 + 123;
  for (int64_t dim : {96, 128, 960}) {
    auto input = raft::make_device_matrix<float, int64_t>(handle, rows, dim);
    auto c     = raft::make_device_vector<float, int64_t>(handle, dim);
    raft::random::RngState rng(99ULL);
    raft::random::uniform(handle, rng, input.data_handle(), input.size(), -1.0f, 1.0f);
    raft::random::uniform(handle, rng, c.data_handle(), c.size(), -0.5f, 0.5f);
    std::vector<float> host(input.size());
    raft::copy(host.data(), input.data_handle(), input.size(), stream);
    raft::resource::sync_stream(handle);
    auto pinned = raft::make_pinned_matrix<float, int64_t>(handle, rows, dim);
    for (bool centered : {false, true}) {
      params p;
      std::optional<raft::device_vector_view<const float, int64_t>> centroid;
      if (centered) centroid = raft::make_const_mdspan(c.view());
      auto reference = quantize(handle,
                                p,
                                raft::make_const_mdspan(input.view()),
                                factor_mode::distance_and_reconstruction,
                                centroid);
      auto state     = reference.const_manifest_view();
      auto expected  = reference.data_const_view();
      auto compare   = [&](auto const& actual, int64_t offset = 0) {
        auto a     = actual.data_const_view();
        auto count = a.codes.extent(0);
        EXPECT_TRUE(devArrMatch(expected.codes.data_handle() + offset * expected.codes.extent(1),
                                a.codes.data_handle(),
                                a.codes.size(),
                                cuvs::Compare<uint8_t>(),
                                stream.get()));
        EXPECT_TRUE(devArrMatch(expected.factors->data_handle() + offset * 3,
                                a.factors->data_handle(),
                                a.factors->size(),
                                cuvs::Compare<float>(),
                                stream.get()));
        EXPECT_TRUE(devArrMatch(expected.delta->data_handle() + offset,
                                a.delta->data_handle(),
                                count,
                                cuvs::Compare<float>(),
                                stream.get()));
        EXPECT_TRUE(devArrMatch(expected.vl->data_handle() + offset,
                                a.vl->data_handle(),
                                count,
                                cuvs::Compare<float>(),
                                stream.get()));
      };
      // Uneven chunks exercise different row boundaries while reusing identical state.
      constexpr int64_t chunk_rows = 2039;
      for (int64_t offset = 0; offset < rows; offset += chunk_rows) {
        auto count = std::min(chunk_rows, rows - offset);
        auto chunk = raft::make_device_matrix_view<const float, int64_t>(
          input.data_handle() + offset * dim, count, dim);
        auto result = quantize(handle, state, chunk, factor_mode::distance_and_reconstruction);
        compare(result, offset);
      }
      auto pageable = raft::make_host_matrix_view<const float, int64_t>(host.data(), rows, dim);
      auto from_host =
        quantize(handle, p, pageable, factor_mode::distance_and_reconstruction, centroid);
      compare(from_host);
      auto prefetched =
        quantize(pooled, p, pageable, factor_mode::distance_and_reconstruction, centroid);
      compare(prefetched);
      std::copy(host.begin(), host.end(), pinned.data_handle());
      auto from_pinned =
        quantize(pooled,
                 p,
                 raft::make_host_matrix_view<const float, int64_t>(pinned.data_handle(), rows, dim),
                 factor_mode::distance_and_reconstruction,
                 centroid);
      std::fill_n(pinned.data_handle(), host.size(), std::numeric_limits<float>::quiet_NaN());
      compare(from_pinned);
    }
  }
}

template <typename CodeT>
void check_reused_state(uint32_t ex_bits)
{
  raft::resources handle;
  auto stream            = raft::resource::get_cuda_stream(handle);
  constexpr int64_t rows = 7, dim = 33, padded = 64;
  auto input = raft::make_device_matrix<float, int64_t>(handle, rows, dim);
  auto host  = raft::make_host_matrix<float, int64_t>(rows, dim);
  raft::random::RngState rng(52);
  raft::random::uniform(handle, rng, input.data_handle(), input.size(), -1.0f, 1.0f);
  raft::copy(host.data_handle(), input.data_handle(), input.size(), stream);
  raft::resource::sync_stream(handle);
  for (auto kind : {rotator_kind::fht_kac, rotator_kind::matmul}) {
    for (bool fast : {false, true}) {
      for (bool centered : {false, true}) {
        for (auto mode : {factor_mode::distance,
                          factor_mode::reconstruction,
                          factor_mode::distance_and_reconstruction}) {
          std::vector<CodeT> expected(rows * padded);
          std::vector<float> expected_factors(rows * 3), expected_rotated(rows * padded);
          auto result = [&] {
            params p;
            p.rotator    = kind;
            p.use_fast   = fast;
            p.ex_bits    = ex_bits;
            auto initial = quantize<CodeT>(handle, p, raft::make_const_mdspan(input.view()), mode);
            auto state   = initial.const_manifest_view();
            // A view may carry restored metadata that cannot regenerate its buffers.
            state.encoder.params_quantizer.seed += 1;
            if (fast) { state.encoder.const_scaling_factor *= 1.25f; }
            auto c = raft::make_device_vector<float, int64_t>(handle, dim);
            if (centered) {
              raft::random::uniform(handle, rng, c.data_handle(), dim, -0.5f, 0.5f);
              state.centroid = raft::make_const_mdspan(c.view());
            }
            auto output =
              quantize<CodeT>(handle, state, raft::make_const_mdspan(input.view()), mode);
            auto host_output =
              quantize<CodeT>(handle, state, raft::make_const_mdspan(host.view()), mode);
            auto a = output.data_const_view(), b = host_output.data_const_view();
            EXPECT_TRUE(devArrMatch(a.codes.data_handle(),
                                    b.codes.data_handle(),
                                    a.codes.size(),
                                    cuvs::Compare<CodeT>(),
                                    stream.get()));
            if (a.factors) {
              EXPECT_TRUE(devArrMatch(a.factors->data_handle(),
                                      b.factors->data_handle(),
                                      a.factors->size(),
                                      cuvs::Compare<float>(),
                                      stream.get()));
              raft::copy(
                expected_factors.data(), a.factors->data_handle(), expected_factors.size(), stream);
            }
            if (a.delta) {
              EXPECT_TRUE(devArrMatch(a.delta->data_handle(),
                                      b.delta->data_handle(),
                                      rows,
                                      cuvs::Compare<float>(),
                                      stream.get()));
              EXPECT_TRUE(devArrMatch(a.vl->data_handle(),
                                      b.vl->data_handle(),
                                      rows,
                                      cuvs::Compare<float>(),
                                      stream.get()));
            }
            EXPECT_EQ(output.const_manifest_view().encoder.params_quantizer.seed, p.seed + 1);
            EXPECT_EQ(output.const_manifest_view().encoder.const_scaling_factor,
                      state.encoder.const_scaling_factor);
            if (centered) {
              EXPECT_NE(output.const_manifest_view().centroid->data_handle(), c.data_handle());
            }
            auto rotated = raft::make_device_matrix<float, int64_t>(handle, rows, padded);
            rotate(handle, state.rotator, raft::make_const_mdspan(input.view()), rotated.view());
            raft::copy(expected.data(), a.codes.data_handle(), expected.size(), stream);
            raft::copy(
              expected_rotated.data(), rotated.data_handle(), expected_rotated.size(), stream);
            // Destroying the source must not invalidate the output's rotation or centroid.
            raft::resource::sync_stream(handle);
            return output;
          }();
          std::vector<CodeT> actual(expected.size());
          std::vector<float> actual_factors(expected_factors.size()),
            actual_rotated(expected_rotated.size());
          auto data    = result.data_const_view();
          auto rotated = raft::make_device_matrix<float, int64_t>(handle, rows, padded);
          rotate(handle,
                 result.const_manifest_view().rotator,
                 raft::make_const_mdspan(input.view()),
                 rotated.view());
          raft::copy(actual.data(), data.codes.data_handle(), actual.size(), stream);
          if (data.factors) {
            raft::copy(
              actual_factors.data(), data.factors->data_handle(), actual_factors.size(), stream);
          }
          raft::copy(actual_rotated.data(), rotated.data_handle(), actual_rotated.size(), stream);
          raft::resource::sync_stream(handle);
          EXPECT_EQ(actual, expected);
          if (data.factors) { EXPECT_EQ(actual_factors, expected_factors); }
          EXPECT_EQ(actual_rotated, expected_rotated);
        }
      }
    }
  }
}

TEST(RabitqQuantizationBasicTest, ReuseUint8State) { check_reused_state<uint8_t>(3); }
TEST(RabitqQuantizationBasicTest, ReuseUint16State) { check_reused_state<uint16_t>(8); }

}  // namespace cuvs::preprocessing::quantize::rabitq
