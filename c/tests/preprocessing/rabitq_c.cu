/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../src/core/interop.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuvs/preprocessing/quantize/rabitq.h>
#include <cuvs/preprocessing/quantize/rabitq.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/matrix/linewise_op.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_uvector.hpp>
#include <utility>
#include <vector>

namespace {
namespace rq = cuvs::preprocessing::quantize::rabitq;

template <typename T>
DLManagedTensor make_row_major_tensor(T* data, int64_t rows, int64_t cols)
{
  DLManagedTensor tensor{};
  cuvs::core::to_dlpack(
    raft::make_device_matrix_view<T, int64_t, raft::row_major>(data, rows, cols), &tensor);
  return tensor;
}

template <typename T>
DLManagedTensor make_vector_tensor(T* data, int64_t size)
{
  DLManagedTensor tensor{};
  cuvs::core::to_dlpack(raft::make_device_vector_view<T, int64_t>(data, size), &tensor);
  return tensor;
}

void free_tensor(DLManagedTensor& t)
{
  if (t.deleter) { t.deleter(&t); }
}

template <typename T>
std::vector<T> to_host(raft::device_resources const& handle, T const* d_ptr, size_t len)
{
  std::vector<T> h(len);
  raft::copy(h.data(), d_ptr, len, raft::resource::get_cuda_stream(handle));
  handle.sync_stream();
  return h;
}

/** Mirrors detail::padded_dim(): the working dimension is `dim` rounded up to 32. */
constexpr int64_t expected_padded_dim(int64_t dim) { return ((dim + 31) / 32) * 32; }

/** Mirrors detail::flip_bytes(): four sign-flip passes of `padded_dim` bits each. */
constexpr int64_t expected_flip_bytes(int64_t padded_dim) { return 4 * padded_dim / 8; }

/**
 * Restores `rotator` with cuvsRabitqRotatorMakeFromState, once from its device
 * state view and once from a host copy of it, and checks that both restored
 * rotators rotate bit-identically to the original. State of the other kind
 * must be rejected.
 */
void check_restore(raft::device_resources const& handle,
                   cuvsResources_t res,
                   cuvsRabitqRotator_t rotator,
                   enum cuvsRabitqRotatorKind kind,
                   DLManagedTensor* state,
                   int64_t padded_dim)
{
  auto stream              = raft::resource::get_cuda_stream(handle);
  constexpr int64_t n_rows = 16;
  rmm::device_uvector<float> in(n_rows * padded_dim, stream);
  rmm::device_uvector<float> ref(n_rows * padded_dim, stream);
  rmm::device_uvector<float> got(n_rows * padded_dim, stream);
  raft::random::RngState rng(77ULL);
  raft::random::uniform(handle, rng, in.data(), in.size(), -1.0f, 1.0f);
  handle.sync_stream();
  auto in_t  = make_row_major_tensor(in.data(), n_rows, padded_dim);
  auto ref_t = make_row_major_tensor(ref.data(), n_rows, padded_dim);
  auto got_t = make_row_major_tensor(got.data(), n_rows, padded_dim);
  ASSERT_EQ(cuvsRabitqRotate(res, rotator, &in_t, &ref_t), CUVS_SUCCESS);
  ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
  auto h_ref = to_host(handle, ref.data(), ref.size());

  // A host copy of the state, as a caller would load it from its own storage.
  const bool matmul = kind == CUVS_RABITQ_ROTATOR_KIND_MATMUL;
  std::vector<float> h_matrix;
  std::vector<uint8_t> h_flip;
  DLManagedTensor host_state{};
  if (matmul) {
    h_matrix = to_host(
      handle, static_cast<float const*>(state->dl_tensor.data), padded_dim * padded_dim);
    cuvs::core::to_dlpack(raft::make_host_matrix_view<float, int64_t, raft::row_major>(
                            h_matrix.data(), padded_dim, padded_dim),
                          &host_state);
  } else {
    h_flip = to_host(handle,
                     static_cast<uint8_t const*>(state->dl_tensor.data),
                     static_cast<size_t>(expected_flip_bytes(padded_dim)));
    cuvs::core::to_dlpack(
      raft::make_host_vector_view<uint8_t, int64_t>(h_flip.data(), expected_flip_bytes(padded_dim)),
      &host_state);
  }

  // Both restored rotators stay alive until the end, so the host-path check
  // cannot reuse the device-path rotator's freed buffer.
  std::vector<cuvsRabitqRotator_t> restored_rotators;
  for (DLManagedTensor* saved : {state, &host_state}) {
    cuvsRabitqRotator_t restored;
    ASSERT_EQ(cuvsRabitqRotatorCreate(&restored), CUVS_SUCCESS);
    restored_rotators.push_back(restored);
    ASSERT_EQ(cuvsRabitqRotatorMakeFromState(res, kind, saved, restored), CUVS_SUCCESS);
    enum cuvsRabitqRotatorKind read_kind = matmul ? CUVS_RABITQ_ROTATOR_KIND_FHT_KAC
                                                  : CUVS_RABITQ_ROTATOR_KIND_MATMUL;
    int64_t read_padded_dim              = 0;
    ASSERT_EQ(cuvsRabitqRotatorGetKind(restored, &read_kind), CUVS_SUCCESS);
    ASSERT_EQ(cuvsRabitqRotatorGetPaddedDim(restored, &read_padded_dim), CUVS_SUCCESS);
    EXPECT_EQ(read_kind, kind);
    EXPECT_EQ(read_padded_dim, padded_dim);

    ASSERT_EQ(cuvsRabitqRotate(res, restored, &in_t, &got_t), CUVS_SUCCESS);
    ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
    auto h_got = to_host(handle, got.data(), got.size());
    EXPECT_EQ(std::memcmp(h_got.data(), h_ref.data(), h_ref.size() * sizeof(float)), 0)
      << "restored rotator (from " << (saved == state ? "device" : "host")
      << " state) does not rotate like the original";
  }
  for (auto restored : restored_rotators) {
    EXPECT_EQ(cuvsRabitqRotatorDestroy(restored), CUVS_SUCCESS);
  }

  // State that does not match `kind` is rejected.
  cuvsRabitqRotator_t mismatched;
  ASSERT_EQ(cuvsRabitqRotatorCreate(&mismatched), CUVS_SUCCESS);
  auto other_kind = matmul ? CUVS_RABITQ_ROTATOR_KIND_FHT_KAC : CUVS_RABITQ_ROTATOR_KIND_MATMUL;
  EXPECT_NE(cuvsRabitqRotatorMakeFromState(res, other_kind, state, mismatched), CUVS_SUCCESS);
  EXPECT_EQ(cuvsRabitqRotatorDestroy(mismatched), CUVS_SUCCESS);

  free_tensor(host_state);
  free_tensor(in_t);
  free_tensor(ref_t);
  free_tensor(got_t);
}

/**
 * Runs cuvsRabitqTransform and cuvsRabitqTransformFull on the device `dataset`
 * and on a host (kDLCPU) copy of it, and checks that both give bit-identical
 * output. Only the dataset may be on host, so host codes must be rejected.
 */
void check_host_input(raft::device_resources const& handle,
                      cuvsResources_t res,
                      cuvsRabitqEncoder_t encoder,
                      cuvsRabitqRotator_t rotator,
                      DLManagedTensor* dataset,
                      DLManagedTensor* centroid,
                      int64_t padded_dim)
{
  auto stream          = raft::resource::get_cuda_stream(handle);
  const int64_t n_rows = dataset->dl_tensor.shape[0];
  const int64_t dim    = dataset->dl_tensor.shape[1];
  auto h_rows = to_host(handle, static_cast<float const*>(dataset->dl_tensor.data), n_rows * dim);
  DLManagedTensor host_dataset{};
  cuvs::core::to_dlpack(
    raft::make_host_matrix_view<float, int64_t, raft::row_major>(h_rows.data(), n_rows, dim),
    &host_dataset);

  rmm::device_uvector<uint8_t> codes(n_rows * padded_dim, stream);
  rmm::device_uvector<float> delta(n_rows, stream);
  rmm::device_uvector<float> vl(n_rows, stream);
  rmm::device_uvector<float> factors(n_rows * 3, stream);
  auto codes_t   = make_row_major_tensor(codes.data(), n_rows, padded_dim);
  auto delta_t   = make_vector_tensor(delta.data(), n_rows);
  auto vl_t      = make_vector_tensor(vl.data(), n_rows);
  auto factors_t = make_row_major_tensor(factors.data(), n_rows, 3);
  // Outputs are poisoned before each call, so an element left unwritten cannot match.
  auto poison = [&]() {
    RAFT_CUDA_TRY(cudaMemsetAsync(codes.data(), 0xff, codes.size(), stream.get()));
    RAFT_CUDA_TRY(cudaMemsetAsync(delta.data(), 0xff, delta.size() * sizeof(float), stream.get()));
    RAFT_CUDA_TRY(cudaMemsetAsync(vl.data(), 0xff, vl.size() * sizeof(float), stream.get()));
    RAFT_CUDA_TRY(
      cudaMemsetAsync(factors.data(), 0xff, factors.size() * sizeof(float), stream.get()));
    handle.sync_stream();
  };

  // [0]: from the device dataset, [1]: from the host one.
  std::vector<std::vector<uint8_t>> out_codes, out_ff_codes;
  std::vector<std::vector<float>> out_delta, out_vl, out_factors;
  for (DLManagedTensor* input : {dataset, &host_dataset}) {
    poison();
    ASSERT_EQ(
      cuvsRabitqTransform(res, encoder, rotator, input, centroid, &codes_t, &delta_t, &vl_t),
      CUVS_SUCCESS);
    ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
    out_codes.push_back(to_host(handle, codes.data(), codes.size()));
    out_delta.push_back(to_host(handle, delta.data(), delta.size()));
    out_vl.push_back(to_host(handle, vl.data(), vl.size()));

    poison();
    ASSERT_EQ(cuvsRabitqTransformFull(res, encoder, rotator, input, centroid, &codes_t, &factors_t),
              CUVS_SUCCESS);
    ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
    out_ff_codes.push_back(to_host(handle, codes.data(), codes.size()));
    out_factors.push_back(to_host(handle, factors.data(), factors.size()));
  }
  EXPECT_TRUE(out_codes[0] == out_codes[1]) << "codes differ between device and host input";
  EXPECT_TRUE(out_delta[0] == out_delta[1]) << "delta differs between device and host input";
  EXPECT_TRUE(out_vl[0] == out_vl[1]) << "vl differs between device and host input";
  EXPECT_TRUE(out_ff_codes[0] == out_ff_codes[1])
    << "full-factor codes differ between device and host input";
  EXPECT_TRUE(out_factors[0] == out_factors[1]) << "factors differ between device and host input";

  std::vector<uint8_t> h_codes(codes.size());
  DLManagedTensor host_codes{};
  cuvs::core::to_dlpack(raft::make_host_matrix_view<uint8_t, int64_t, raft::row_major>(
                          h_codes.data(), n_rows, padded_dim),
                        &host_codes);
  EXPECT_NE(cuvsRabitqTransform(
              res, encoder, rotator, &host_dataset, centroid, &host_codes, &delta_t, &vl_t),
            CUVS_SUCCESS);

  free_tensor(host_codes);
  free_tensor(host_dataset);
  free_tensor(codes_t);
  free_tensor(delta_t);
  free_tensor(vl_t);
  free_tensor(factors_t);
}

/**
 * Exercises the whole C surface for one rotator kind: params -> quantizer ->
 * getters -> transform (device and host input) -> state readback -> restore ->
 * teardown.
 */
void run_rabitq_c_smoke(enum cuvsRabitqRotatorKind kind)
{
  raft::device_resources handle;
  auto stream = raft::resource::get_cuda_stream(handle);

  constexpr int64_t n_rows = 64;
  // Deliberately not a multiple of 32, so the dim -> padded_dim padding is exercised.
  constexpr int64_t dim        = 40;
  constexpr int64_t padded_dim = expected_padded_dim(dim);
  constexpr uint32_t ex_bits   = 3;
  // Codes hold `ex_bits + 1` bit unsigned values, so this is the largest legal code.
  constexpr uint32_t max_code = (1u << (ex_bits + 1)) - 1u;
  // Pre-fill `codes` with a byte larger than max_code: any element the transform
  // fails to write stays out of range and is caught by the range check below.
  constexpr int unwritten_sentinel = 0xEE;

  static_assert(padded_dim == 64, "test expects dim=40 to pad up to 64");
  static_assert(unwritten_sentinel > static_cast<int>(max_code), "sentinel must be detectable");

  rmm::device_uvector<float> dataset(n_rows * dim, stream);
  rmm::device_uvector<float> centroid(dim, stream);
  raft::random::RngState rng(1234ULL);
  raft::random::uniform(handle, rng, dataset.data(), n_rows * dim, -1.0f, 1.0f);
  raft::random::uniform(handle, rng, centroid.data(), dim, -0.5f, 0.5f);
  handle.sync_stream();

  cuvsResources_t res;
  ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);

  // --- params: defaults must mirror the C++ member initializers ---
  cuvsRabitqQuantizerParams_t params;
  ASSERT_EQ(cuvsRabitqQuantizerParamsCreate(&params), CUVS_SUCCESS);
  EXPECT_EQ(params->ex_bits, 3u);
  EXPECT_EQ(params->rotator, CUVS_RABITQ_ROTATOR_KIND_FHT_KAC);
  EXPECT_EQ(params->seed, 12345ULL);
  EXPECT_EQ(params->delta_mode, CUVS_RABITQ_DELTA_KIND_RECONSTRUCTION);
  EXPECT_TRUE(params->use_fast);
  EXPECT_EQ(params->coarse_samples, 64u);
  EXPECT_EQ(params->fine_samples, 64u);

  params->ex_bits = ex_bits;
  params->rotator = kind;
  params->seed    = 42ULL;

  // --- factories: one call populates both peers ---
  cuvsRabitqRotator_t rotator;
  cuvsRabitqEncoder_t encoder;
  ASSERT_EQ(cuvsRabitqRotatorCreate(&rotator), CUVS_SUCCESS);
  ASSERT_EQ(cuvsRabitqEncoderCreate(&encoder), CUVS_SUCCESS);
  ASSERT_EQ(cuvsRabitqQuantizerMake(res, params, dim, rotator, encoder), CUVS_SUCCESS);

  // --- metadata getters ---
  enum cuvsRabitqRotatorKind read_kind = CUVS_RABITQ_ROTATOR_KIND_MATMUL;
  ASSERT_EQ(cuvsRabitqRotatorGetKind(rotator, &read_kind), CUVS_SUCCESS);
  EXPECT_EQ(read_kind, kind);

  int64_t rotator_padded_dim = 0;
  int64_t encoder_padded_dim = 0;
  int64_t encoder_dim        = 0;
  ASSERT_EQ(cuvsRabitqRotatorGetPaddedDim(rotator, &rotator_padded_dim), CUVS_SUCCESS);
  ASSERT_EQ(cuvsRabitqEncoderGetPaddedDim(encoder, &encoder_padded_dim), CUVS_SUCCESS);
  ASSERT_EQ(cuvsRabitqEncoderGetDim(encoder, &encoder_dim), CUVS_SUCCESS);
  EXPECT_EQ(rotator_padded_dim, padded_dim);
  EXPECT_EQ(encoder_padded_dim, padded_dim);
  EXPECT_EQ(encoder_dim, dim);

  // use_fast is on, so the factor was actually estimated on the GPU.
  float const_scaling_factor = 0.0f;
  ASSERT_EQ(cuvsRabitqEncoderGetConstScalingFactor(encoder, &const_scaling_factor), CUVS_SUCCESS);
  EXPECT_TRUE(std::isfinite(const_scaling_factor));
  EXPECT_GT(const_scaling_factor, 0.0f);

  // --- transform ---
  rmm::device_uvector<uint8_t> codes(n_rows * padded_dim, stream);
  rmm::device_uvector<float> delta(n_rows, stream);
  rmm::device_uvector<float> vl(n_rows, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(codes.data(), unwritten_sentinel, codes.size(), stream.get()));
  handle.sync_stream();

  auto dataset_t  = make_row_major_tensor(dataset.data(), n_rows, dim);
  auto centroid_t = make_vector_tensor(centroid.data(), dim);
  auto codes_t    = make_row_major_tensor(codes.data(), n_rows, padded_dim);
  auto delta_t    = make_vector_tensor(delta.data(), n_rows);
  auto vl_t       = make_vector_tensor(vl.data(), n_rows);

  // A NULL centroid must be accepted and mean "no centering".
  ASSERT_EQ(
    cuvsRabitqTransform(res, encoder, rotator, &dataset_t, nullptr, &codes_t, &delta_t, &vl_t),
    CUVS_SUCCESS);
  ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);

  {
    auto h_codes = to_host(handle, codes.data(), codes.size());
    size_t n_out_of_range = 0;
    bool all_zero         = true;
    for (auto c : h_codes) {
      if (static_cast<uint32_t>(c) > max_code) { ++n_out_of_range; }
      if (c != 0) { all_zero = false; }
    }
    EXPECT_EQ(n_out_of_range, 0u) << n_out_of_range << " of " << h_codes.size()
                                  << " codes are outside the " << (ex_bits + 1)
                                  << "-bit range [0, " << max_code
                                  << "] (an unwritten element keeps the 0xEE sentinel)";
    EXPECT_FALSE(all_zero) << "quantized codes are all zero";

    auto h_delta = to_host(handle, delta.data(), delta.size());
    auto h_vl    = to_host(handle, vl.data(), vl.size());
    // vl is documented as `delta * -(2^ex_bits - 0.5)`.
    const float cb = -(static_cast<float>(1u << ex_bits) - 0.5f);
    for (int64_t i = 0; i < n_rows; ++i) {
      EXPECT_TRUE(std::isfinite(h_delta[i])) << " row " << i;
      EXPECT_GT(h_delta[i], 0.0f) << " row " << i;
      EXPECT_NEAR(h_vl[i], h_delta[i] * cb, 1e-5f * std::fabs(h_delta[i] * cb) + 1e-20f)
        << " row " << i;
    }
  }

  // A non-NULL centroid takes the residual path and must produce different codes.
  auto h_codes_uncentered = to_host(handle, codes.data(), codes.size());
  RAFT_CUDA_TRY(cudaMemsetAsync(codes.data(), unwritten_sentinel, codes.size(), stream.get()));
  handle.sync_stream();
  ASSERT_EQ(
    cuvsRabitqTransform(res, encoder, rotator, &dataset_t, &centroid_t, &codes_t, &delta_t, &vl_t),
    CUVS_SUCCESS);
  ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
  {
    auto h_codes          = to_host(handle, codes.data(), codes.size());
    size_t n_out_of_range = 0;
    size_t n_diff         = 0;
    for (size_t i = 0; i < h_codes.size(); ++i) {
      if (static_cast<uint32_t>(h_codes[i]) > max_code) { ++n_out_of_range; }
      if (h_codes[i] != h_codes_uncentered[i]) { ++n_diff; }
    }
    EXPECT_EQ(n_out_of_range, 0u) << "centered codes outside the " << (ex_bits + 1) << "-bit range";
    EXPECT_GT(n_diff, 0u) << "passing a centroid did not change the codes";
  }

  // --- host input ---
  check_host_input(handle, res, encoder, rotator, &dataset_t, &centroid_t, padded_dim);

  // --- rotator state readback ---
  DLManagedTensor state{};
  ASSERT_EQ(cuvsRabitqRotatorGetState(rotator, &state), CUVS_SUCCESS);
  EXPECT_NE(state.dl_tensor.data, nullptr);
  EXPECT_TRUE(cuvs::core::is_dlpack_device_compatible(state.dl_tensor));
  if (kind == CUVS_RABITQ_ROTATOR_KIND_MATMUL) {
    // padded_dim x padded_dim row-major float32 rotation matrix
    ASSERT_EQ(state.dl_tensor.ndim, 2);
    EXPECT_EQ(state.dl_tensor.dtype.code, kDLFloat);
    EXPECT_EQ(state.dl_tensor.dtype.bits, 32);
    EXPECT_EQ(state.dl_tensor.shape[0], padded_dim);
    EXPECT_EQ(state.dl_tensor.shape[1], padded_dim);
    // Non-empty in substance, not just in shape: a rotation matrix cannot be all zeros.
    auto h_state = to_host(
      handle, static_cast<float const*>(state.dl_tensor.data), padded_dim * padded_dim);
    bool all_zero = true;
    for (auto v : h_state) {
      if (v != 0.0f) { all_zero = false; }
    }
    EXPECT_FALSE(all_zero) << "rotation matrix read back as all zeros";
  } else {
    // 4 * padded_dim / 8 packed uint8 sign bits
    ASSERT_EQ(state.dl_tensor.ndim, 1);
    EXPECT_EQ(state.dl_tensor.dtype.code, kDLUInt);
    EXPECT_EQ(state.dl_tensor.dtype.bits, 8);
    ASSERT_EQ(state.dl_tensor.shape[0], expected_flip_bytes(padded_dim));
    auto h_state = to_host(handle,
                           static_cast<uint8_t const*>(state.dl_tensor.data),
                           static_cast<size_t>(expected_flip_bytes(padded_dim)));
    size_t n_set_bits = 0;
    for (auto b : h_state) {
      for (int i = 0; i < 8; ++i) {
        n_set_bits += (b >> i) & 1u;
      }
    }
    // Neither all-zero nor all-one: the flip bits are genuinely random.
    EXPECT_GT(n_set_bits, 0u);
    EXPECT_LT(n_set_bits, h_state.size() * 8);
  }

  // --- restore from the saved state ---
  check_restore(handle, res, rotator, kind, &state, padded_dim);
  free_tensor(state);

  // --- teardown ---
  free_tensor(dataset_t);
  free_tensor(centroid_t);
  free_tensor(codes_t);
  free_tensor(delta_t);
  free_tensor(vl_t);

  EXPECT_EQ(cuvsRabitqRotatorDestroy(rotator), CUVS_SUCCESS);
  EXPECT_EQ(cuvsRabitqEncoderDestroy(encoder), CUVS_SUCCESS);
  EXPECT_EQ(cuvsRabitqQuantizerParamsDestroy(params), CUVS_SUCCESS);
  EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
}

}  // namespace

TEST(RabitqC, QuantizerTransformFhtKac) { run_rabitq_c_smoke(CUVS_RABITQ_ROTATOR_KIND_FHT_KAC); }

TEST(RabitqC, QuantizerTransformMatmul) { run_rabitq_c_smoke(CUVS_RABITQ_ROTATOR_KIND_MATMUL); }

namespace {
template <typename CodeT>
void check_execution(uint32_t bits)
{
  raft::device_resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  auto c_res  = reinterpret_cast<cuvsResources_t>(&res);
  constexpr int64_t rows = 5, dim = 33, padded = 64;
  auto input    = raft::make_device_matrix<float, int64_t>(res, rows, dim);
  auto centroid = raft::make_device_vector<float, int64_t>(res, dim);
  raft::random::RngState rng(42);
  raft::random::uniform(res, rng, input.data_handle(), input.size(), -1.0f, 1.0f);
  raft::random::uniform(res, rng, centroid.data_handle(), dim, -0.5f, 0.5f);
  for (auto kind : {rq::rotator_kind::matmul, rq::rotator_kind::fht_kac}) {
    for (auto rule : {rq::delta_kind::reconstruction, rq::delta_kind::unbiased, rq::delta_kind::plain}) {
      rq::params p;
      p.ex_bits = bits;
      p.rotator = kind;
      p.delta_mode = rule;
      p.use_fast = false;
      auto expected = rq::quantize<CodeT>(res, p, raft::make_const_mdspan(input.view()),
        rq::factor_mode::distance_and_reconstruction,
        std::make_optional(raft::make_const_mdspan(centroid.view())));
      auto data = expected.data_const_view();
      auto state = expected.const_manifest_view();
      cuvsRabitqQuantizerParams params{bits, static_cast<cuvsRabitqRotatorKind>(kind),
        p.seed, static_cast<cuvsRabitqDeltaKind>(rule), false, p.coarse_samples, p.fine_samples};
      cuvsRabitqRotator_t rotator = nullptr;
      cuvsRabitqEncoder_t encoder = nullptr;
      ASSERT_EQ(cuvsRabitqRotatorCreate(&rotator), CUVS_SUCCESS);
      ASSERT_EQ(cuvsRabitqEncoderCreate(&encoder), CUVS_SUCCESS);
      // Exercise the separate factories before replacing the rotation with exact saved state.
      ASSERT_EQ(cuvsRabitqRotatorMake(c_res, &params, dim, rotator), CUVS_SUCCESS);
      ASSERT_EQ(cuvsRabitqEncoderMake(c_res, &params, dim, encoder), CUVS_SUCCESS);
      DLManagedTensor saved{};
      if (kind == rq::rotator_kind::matmul)
        cuvs::core::to_dlpack(state.rotator.rotation_matrix, &saved);
      else
        cuvs::core::to_dlpack(state.rotator.flip_bits, &saved);
      ASSERT_EQ(cuvsRabitqRotatorMakeFromState(c_res, params.rotator, &saved, rotator), CUVS_SUCCESS);
      auto codes = raft::make_device_matrix<CodeT, int64_t>(res, rows, padded);
      auto factors = raft::make_device_matrix<float, int64_t>(res, rows, 3);
      auto delta = raft::make_device_vector<float, int64_t>(res, rows);
      auto vl = raft::make_device_vector<float, int64_t>(res, rows);
      auto residuals = raft::make_device_matrix<float, int64_t>(res, rows, padded);
      auto rotated_c = raft::make_device_vector<float, int64_t>(res, padded);
      auto in_t = make_row_major_tensor(input.data_handle(), rows, dim);
      auto c_t = make_vector_tensor(centroid.data_handle(), dim);
      auto codes_t = make_row_major_tensor(codes.data_handle(), rows, padded);
      auto factors_t = make_row_major_tensor(factors.data_handle(), rows, 3);
      auto delta_t = make_vector_tensor(delta.data_handle(), rows);
      auto vl_t = make_vector_tensor(vl.data_handle(), rows);
      auto residuals_t = make_row_major_tensor(residuals.data_handle(), rows, padded);
      auto rotated_c_t = make_vector_tensor(rotated_c.data_handle(), padded);
      auto c_matrix_t = make_row_major_tensor(centroid.data_handle(), 1, dim);
      auto rotated_c_matrix_t = make_row_major_tensor(rotated_c.data_handle(), 1, padded);
      auto poison = [&]() {
        RAFT_CUDA_TRY(cudaMemsetAsync(codes.data_handle(), 0xff, codes.size() * sizeof(CodeT), stream.get()));
        RAFT_CUDA_TRY(cudaMemsetAsync(factors.data_handle(), 0xff, factors.size() * sizeof(float), stream.get()));
        RAFT_CUDA_TRY(cudaMemsetAsync(delta.data_handle(), 0xff, rows * sizeof(float), stream.get()));
        RAFT_CUDA_TRY(cudaMemsetAsync(vl.data_handle(), 0xff, rows * sizeof(float), stream.get()));
      };
      auto check = [&](bool distance) {
        res.sync_stream();
        EXPECT_EQ(to_host(res, codes.data_handle(), codes.size()),
                  to_host(res, data.codes.data_handle(), data.codes.size()));
        if (distance) {
          EXPECT_EQ(to_host(res, factors.data_handle(), factors.size()),
                    to_host(res, data.factors->data_handle(), data.factors->size()));
        } else {
          EXPECT_EQ(to_host(res, delta.data_handle(), rows), to_host(res, data.delta->data_handle(), rows));
          EXPECT_EQ(to_host(res, vl.data_handle(), rows), to_host(res, data.vl->data_handle(), rows));
        }
      };
      poison();
      ASSERT_EQ(cuvsRabitqTransform(c_res, encoder, rotator, &in_t, &c_t, &codes_t, &delta_t, &vl_t), CUVS_SUCCESS);
      check(false);
      poison();
      ASSERT_EQ(cuvsRabitqTransformFull(c_res, encoder, rotator, &in_t, &c_t, &codes_t, &factors_t), CUVS_SUCCESS);
      check(true);
      ASSERT_EQ(cuvsRabitqRotate(c_res, rotator, &in_t, &residuals_t), CUVS_SUCCESS);
      ASSERT_EQ(cuvsRabitqRotate(c_res, rotator, &c_matrix_t, &rotated_c_matrix_t), CUVS_SUCCESS);
      raft::matrix::linewise_op<raft::Apply::ALONG_ROWS>(res,
        raft::make_const_mdspan(residuals.view()), residuals.view(), raft::sub_op{},
        raft::make_const_mdspan(rotated_c.view()));
      poison();
      ASSERT_EQ(cuvsRabitqTransformResiduals(c_res, encoder, &residuals_t, &codes_t, &delta_t, &vl_t), CUVS_SUCCESS);
      check(false);
      poison();
      ASSERT_EQ(cuvsRabitqTransformResidualsFull(c_res, encoder, &residuals_t, &rotated_c_t, &codes_t, &factors_t), CUVS_SUCCESS);
      check(true);
      // The encoder validates caller-owned output extents before launching kernels.
      auto width = codes_t.dl_tensor.shape[1];
      codes_t.dl_tensor.shape[1] = padded - 1;
      EXPECT_NE(cuvsRabitqTransformResiduals(c_res, encoder, &residuals_t, &codes_t, &delta_t, &vl_t), CUVS_SUCCESS);
      codes_t.dl_tensor.shape[1] = width;
      for (auto tensor : {&saved, &in_t, &c_t, &codes_t, &factors_t, &delta_t, &vl_t,
                           &residuals_t, &rotated_c_t, &c_matrix_t, &rotated_c_matrix_t}) free_tensor(*tensor);
      EXPECT_EQ(cuvsRabitqRotatorDestroy(rotator), CUVS_SUCCESS);
      EXPECT_EQ(cuvsRabitqEncoderDestroy(encoder), CUVS_SUCCESS);
    }
  }
}
}  // namespace

TEST(RabitqC, Uint8Execution) { check_execution<uint8_t>(3); }
TEST(RabitqC, Uint16Execution) { check_execution<uint16_t>(8); }
