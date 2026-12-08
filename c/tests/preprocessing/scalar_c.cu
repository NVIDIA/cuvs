/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../src/core/interop.hpp"
#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/preprocessing/quantize/scalar.h>

#include <gtest/gtest.h>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <limits>
#include <type_traits>
#include <vector>

namespace {

template <typename T>
class ScalarQuantizerC : public ::testing::Test {
 protected:
  cuvsResources_t res{};
  cudaStream_t stream{};
  cuvsScalarQuantizerParams_t params{};
  cuvsScalarQuantizer_t quantizer{};
  std::vector<T> values{0.f, 10.f, 9.f, 255.f, 137.5f, 9.f};
  std::vector<int8_t> host_codes = std::vector<int8_t>(values.size());
  rmm::device_uvector<T> input{0, stream};
  rmm::device_uvector<int8_t> codes{0, stream};
  DLManagedTensor host{}, device{}, encoded{}, host_encoded{};

  void SetUp() override
  {
    ASSERT_EQ(cuvsResourcesCreate(&res), CUVS_SUCCESS);
    ASSERT_EQ(cuvsStreamGet(res, &stream), CUVS_SUCCESS);
    ASSERT_EQ(cuvsScalarQuantizerParamsCreate(&params), CUVS_SUCCESS);
    EXPECT_EQ(params->mode, CUVS_SCALAR_GLOBAL);
    params->quantile = 1.f;
    ASSERT_EQ(cuvsScalarQuantizerCreate(&quantizer), CUVS_SUCCESS);
    input.resize(values.size(), stream);
    codes.resize(values.size(), stream);
    raft::update_device(input.data(), values.data(), values.size(), stream);
    cuvs::core::to_dlpack(raft::make_host_matrix_view<T, int64_t>(values.data(), 2, 3), &host);
    cuvs::core::to_dlpack(raft::make_device_matrix_view<T, int64_t>(input.data(), 2, 3), &device);
    cuvs::core::to_dlpack(raft::make_device_matrix_view<int8_t, int64_t>(codes.data(), 2, 3), &encoded);
    cuvs::core::to_dlpack(raft::make_host_matrix_view<int8_t, int64_t>(host_codes.data(), 2, 3), &host_encoded);
    ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
  }

  void TearDown() override
  {
    EXPECT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
    EXPECT_EQ(cuvsScalarQuantizerDestroy(quantizer), CUVS_SUCCESS);
    EXPECT_EQ(cuvsScalarQuantizerParamsDestroy(params), CUVS_SUCCESS);
    for (auto tensor : {&host, &device, &encoded, &host_encoded}) {
      if (tensor->deleter) { tensor->deleter(tensor); }
    }
    EXPECT_EQ(cuvsResourcesDestroy(res), CUVS_SUCCESS);
  }

  cuvsError_t train(cuvsScalarQuantizationMode mode, DLManagedTensor& data)
  {
    params->mode = mode;
    return cuvsScalarQuantizerTrain(res, params, &data, quantizer);
  }

  void expect_global_bounds(double expected_min, double expected_max)
  {
    double min = 0, max = 0;
    ASSERT_EQ(cuvsScalarQuantizerGetBounds(quantizer, &min, &max), CUVS_SUCCESS);
    EXPECT_EQ(min, expected_min);
    EXPECT_EQ(max, expected_max);
  }

  void check_per_dimension_round_trip()
  {
    ASSERT_EQ(cuvsScalarQuantizerTransform(res, quantizer, &device, &encoded), CUVS_SUCCESS);
    ASSERT_EQ(cuvsScalarQuantizerInverseTransform(res, quantizer, &encoded, &device), CUVS_SUCCESS);
    std::vector<T> decoded(values.size());
    raft::update_host(host_codes.data(), codes.data(), host_codes.size(), stream);
    raft::update_host(decoded.data(), input.data(), decoded.size(), stream);
    ASSERT_EQ(cuvsStreamSync(res), CUVS_SUCCESS);
    EXPECT_EQ(host_codes, (std::vector<int8_t>{-128, -128, -128, 127, 127, -128}));
    EXPECT_EQ(decoded, values);
  }
};

}  // namespace

using ScalarTypes = ::testing::Types<half, float, double>;
TYPED_TEST_SUITE(ScalarQuantizerC, ScalarTypes);

TYPED_TEST(ScalarQuantizerC, PerDimensionRoundTrip)
{
  ASSERT_EQ(this->train(CUVS_SCALAR_PER_DIMENSION, this->device), CUVS_SUCCESS);
  // Per-dimension bounds are not global bounds.
  double min = 0, max = 0;
  EXPECT_EQ(cuvsScalarQuantizerGetBounds(this->quantizer, &min, &max), CUVS_ERROR);
  this->check_per_dimension_round_trip();
}

TYPED_TEST(ScalarQuantizerC, PerDimensionOffsetRoundTrip)
{
  ASSERT_EQ(this->train(CUVS_SCALAR_PER_DIM_SHARED_SCALE, this->device), CUVS_SUCCESS);
  double min = 0, max = 0;
  EXPECT_EQ(cuvsScalarQuantizerGetBounds(this->quantizer, &min, &max), CUVS_ERROR);
  ASSERT_EQ(cuvsScalarQuantizerTransform(this->res, this->quantizer, &this->device, &this->encoded), CUVS_SUCCESS);
  ASSERT_EQ(cuvsScalarQuantizerInverseTransform(this->res, this->quantizer, &this->encoded, &this->device), CUVS_SUCCESS);
  std::vector<TypeParam> decoded(this->values.size());
  raft::update_host(this->host_codes.data(), this->codes.data(), this->host_codes.size(), this->stream);
  raft::update_host(decoded.data(), this->input.data(), decoded.size(), this->stream);
  ASSERT_EQ(cuvsStreamSync(this->res), CUVS_SUCCESS);
  // Every dimension is centered in the widest range, 255, so one code step is one unit in each.
  EXPECT_EQ(this->host_codes, (std::vector<int8_t>{-128, -64, -1, 127, 63, -1}));
  EXPECT_EQ(decoded, (std::vector<TypeParam>{0.f, 10.25f, 8.5f, 255.f, 137.25f, 8.5f}));
}

TYPED_TEST(ScalarQuantizerC, GlobalBoundsAndRoundTrip)
{
  std::fill_n(this->values.begin(), 3, TypeParam{-3});
  std::fill_n(this->values.begin() + 3, 3, TypeParam{7});
  auto original = this->values;
  ASSERT_EQ(this->train(CUVS_SCALAR_GLOBAL, this->host), CUVS_SUCCESS);
  this->expect_global_bounds(-3, 7);
  ASSERT_EQ(cuvsScalarQuantizerTransform(this->res, this->quantizer, &this->host, &this->host_encoded), CUVS_SUCCESS);
  EXPECT_EQ(this->host_codes, (std::vector<int8_t>{-128, -128, -128, 127, 127, 127}));
  // Float data decodes with the scale rounded to float, so the upper bound may move by an ulp.
  auto expect_decoded = [&](std::vector<TypeParam> const& expected, double range) {
    double const tolerance =
      std::is_same_v<TypeParam, float> ? std::numeric_limits<float>::epsilon() * range : 0.0;
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_NEAR(double(this->values[i]), double(expected[i]), tolerance) << i;
    }
  };
  ASSERT_EQ(cuvsScalarQuantizerInverseTransform(this->res, this->quantizer, &this->host_encoded, &this->host), CUVS_SUCCESS);
  expect_decoded(original, 10);
  EXPECT_EQ(cuvsScalarQuantizerSetBounds(this->quantizer, 5, 1), CUVS_ERROR);
  ASSERT_EQ(cuvsScalarQuantizerSetBounds(this->quantizer, 1, 5), CUVS_SUCCESS);
  this->expect_global_bounds(1, 5);
  ASSERT_EQ(cuvsScalarQuantizerInverseTransform(this->res, this->quantizer, &this->host_encoded, &this->host), CUVS_SUCCESS);
  expect_decoded({1.f, 1.f, 1.f, 5.f, 5.f, 5.f}, 6);
}

using ScalarQuantizerCFloat = ScalarQuantizerC<float>;
TEST_F(ScalarQuantizerCFloat, HostRetraining)
{
  ASSERT_EQ(train(CUVS_SCALAR_PER_DIMENSION, device), CUVS_SUCCESS);
  ASSERT_EQ(train(CUVS_SCALAR_PER_DIMENSION, host), CUVS_SUCCESS);
  check_per_dimension_round_trip();
}

TEST_F(ScalarQuantizerCFloat, RetrainingChangesMode)
{
  ASSERT_EQ(train(CUVS_SCALAR_GLOBAL, host), CUVS_SUCCESS);
  ASSERT_EQ(train(CUVS_SCALAR_PER_DIMENSION, host), CUVS_SUCCESS);
  check_per_dimension_round_trip();
  ASSERT_EQ(train(CUVS_SCALAR_GLOBAL, host), CUVS_SUCCESS);
  expect_global_bounds(0, 255);
  EXPECT_EQ(cuvsScalarQuantizerTransform(res, quantizer, &host, &host_encoded), CUVS_SUCCESS);
}

TEST_F(ScalarQuantizerCFloat, InvalidTrainingPreservesQuantizer)
{
  ASSERT_EQ(train(CUVS_SCALAR_PER_DIMENSION, host), CUVS_SUCCESS);
  params->quantile = 0;
  EXPECT_EQ(train(CUVS_SCALAR_PER_DIMENSION, host), CUVS_ERROR);
  params->quantile = 1;
  EXPECT_EQ(train(static_cast<cuvsScalarQuantizationMode>(3), host), CUVS_ERROR);
  check_per_dimension_round_trip();
}

TEST_F(ScalarQuantizerCFloat, RejectsUnsupportedOutputType)
{
  ASSERT_EQ(train(CUVS_SCALAR_PER_DIMENSION, host), CUVS_SUCCESS);
  encoded.dl_tensor.dtype.code = kDLUInt;
  EXPECT_EQ(cuvsScalarQuantizerTransform(res, quantizer, &device, &encoded), CUVS_ERROR);
}

TEST_F(ScalarQuantizerCFloat, RejectsMismatchedWidth)
{
  ASSERT_EQ(train(CUVS_SCALAR_PER_DIMENSION, host), CUVS_SUCCESS);
  device.dl_tensor.shape[1]  = 2;
  encoded.dl_tensor.shape[1] = 2;
  EXPECT_EQ(cuvsScalarQuantizerTransform(res, quantizer, &device, &encoded), CUVS_ERROR);
}

TEST_F(ScalarQuantizerCFloat, RejectsHostPerDimensionTransforms)
{
  ASSERT_EQ(train(CUVS_SCALAR_PER_DIMENSION, host), CUVS_SUCCESS);
  EXPECT_EQ(cuvsScalarQuantizerTransform(res, quantizer, &host, &host_encoded), CUVS_ERROR);
  EXPECT_EQ(cuvsScalarQuantizerInverseTransform(res, quantizer, &host_encoded, &host), CUVS_ERROR);
}
