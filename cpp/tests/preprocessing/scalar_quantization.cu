/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../src/preprocessing/quantize/detail/scalar.cuh"
#include "../test_utils.cuh"
#include <cuvs/core/dataset/sq.hpp>
#include <cuvs/preprocessing/quantize/scalar.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/linalg/transpose.cuh>
#include <raft/matrix/init.cuh>
#include <raft/stats/stddev.cuh>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

namespace cuvs::preprocessing::quantize::scalar {

// Compute row norms in extended precision without squaring extreme residuals.
template <typename T>
long double expectReconstructionErrorBound(
  const T* original, const T* reconstructed, int64_t rows, int64_t dim, long double bound)
{
  long double maximum = 0;
  for (int64_t row = 0; row < rows; ++row) {
    SCOPED_TRACE(row);
    long double error = 0;
    for (int64_t col = 0; col < dim; ++col) {
      auto i     = row * dim + col;
      auto delta = static_cast<long double>(static_cast<double>(original[i])) -
                   static_cast<long double>(static_cast<double>(reconstructed[i]));
      error = std::hypot(error, delta);
    }
    EXPECT_GE(bound, error);
    maximum = std::max(maximum, error);
  }
  return maximum;
}

template <typename T>
auto makeDeviceInput(raft::resources const& res, std::vector<T> const& values, int64_t dim)
{
  auto input = raft::make_device_matrix<T, int64_t>(res, values.size() / dim, dim);
  raft::update_device(
    input.data_handle(), values.data(), values.size(), raft::resource::get_cuda_stream(res));
  // The caller may pass a temporary host vector.
  raft::resource::sync_stream(res);
  return input;
}

template <typename T>
std::vector<T> copyToHost(raft::resources const& res, const T* data, size_t size)
{
  std::vector<T> values(size);
  raft::update_host(values.data(), data, size, raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  return values;
}

template <typename T>
void expectDeviceValues(raft::resources const& res,
                        const T* device_values,
                        std::vector<T> const& expected)
{
  EXPECT_EQ(copyToHost(res, device_values, expected.size()), expected);
}

template <typename T>
auto affineRowErrors(raft::resources const& res,
                     quantizer_view<const double> quantizer,
                     T const* values,
                     int8_t const* codes,
                     int64_t rows,
                     int64_t dim)
{
  using op_type = detail::quantize_op<T, int8_t>;
  using view    = quantizer_view<const double>;
  std::vector<op_type> ops;
  if (auto const* global = std::get_if<view::global_type>(&quantizer.value)) {
    ops.assign(dim, op_type{global->min, global->max});
  } else if (auto const* shared = std::get_if<view::per_dim_shared_scale_type>(&quantizer.value)) {
    for (auto lo : copyToHost(res, shared->mins.data_handle(), dim)) {
      ops.emplace_back(lo, lo, shared->width);
    }
  } else {
    auto const& bounds = std::get<view::per_dim_type>(quantizer.value);
    auto const mins    = copyToHost(res, bounds.mins.data_handle(), dim);
    auto const maxs    = copyToHost(res, bounds.maxs.data_handle(), dim);
    for (int64_t j = 0; j < dim; ++j) {
      ops.emplace_back(mins[j], maxs[j]);
    }
  }
  std::vector<double> errors(rows);
  for (int64_t r = 0; r < rows; ++r) {
    long double norm = 0;
    for (int64_t j = 0; j < dim; ++j) {
      auto const i     = r * dim + j;
      auto const x     = static_cast<long double>(static_cast<double>(values[i]));
      auto const step  = codes[i] - std::numeric_limits<int8_t>::min();
      auto const error = (x - ops[j].lower) - static_cast<long double>(ops[j].scale) * step;
      norm             = std::hypot(norm, error);
    }
    auto const rounded = static_cast<double>(norm);
    errors[r]          = rounded > norm ? std::nextafter(rounded, 0.0) : rounded;
  }
  return errors;
}

template <typename T>
std::vector<T> makeShiftedDataset(int64_t rows, int64_t dim)
{
  std::vector<T> values(rows * dim);
  for (int64_t i = 0; i < rows * dim; ++i) {
    values[i] = static_cast<T>((i / dim - rows / 2) * .17 + (i % dim % 5) * 20.0);
  }
  return values;
}

template <typename T>
struct QuantizationInputs {
  cuvs::preprocessing::quantize::scalar::params quantization_params;
  int rows;
  int cols;
  T min            = T(-1.0);
  T max            = T(1.0);
  double threshold = 2e-2;
};

template <typename T>
std::ostream& operator<<(std::ostream& os, const QuantizationInputs<T>& inputs)
{
  return os << "quantization_quantile:<" << inputs.quantization_params.quantile
            << "> rows:" << inputs.rows << " cols:" << inputs.cols << " min:" << (double)inputs.min
            << " max:" << (double)inputs.max;
}

template <typename T, typename QuantI>
class QuantizationTest : public ::testing::TestWithParam<QuantizationInputs<T>> {
 public:
  QuantizationTest()
    : params_(::testing::TestWithParam<QuantizationInputs<T>>::GetParam()),
      stream(raft::resource::get_cuda_stream(handle).get()),
      input_(0, stream)
  {
  }

  double getRelativeErrorStddev(const T* array_a, const T* array_b, size_t size, float quantile)
  {
    // relative error elementwise
    rmm::device_uvector<double> relative_error(size, stream);
    raft::linalg::binaryOp(
      relative_error.data(),
      array_a,
      array_b,
      size,
      [] __device__(double a, double b) {
        return a != b ? (raft::abs(a - b) / raft::max(raft::abs(a), raft::abs(b))) : 0;
      },
      stream);

    // sort by size --> remove largest errors to account for quantile chosen
    thrust::sort(raft::resource::get_thrust_policy(handle),
                 relative_error.data(),
                 relative_error.data() + size);
    int elements_to_consider =
      std::ceil(double(params_.quantization_params.quantile) * double(size));

    rmm::device_uvector<double> mu(1, stream);
    RAFT_CUDA_TRY(cudaMemsetAsync(mu.data(), 0, sizeof(double), stream));

    rmm::device_uvector<double> error_stddev(1, stream);
    raft::stats::stddev<true>(error_stddev.data(),
                              relative_error.data(),
                              mu.data(),
                              1,
                              elements_to_consider,
                              false,
                              stream);

    double error_stddev_h;
    raft::update_host(&error_stddev_h, error_stddev.data(), 1, stream);
    raft::resource::sync_stream(handle, stream);
    return error_stddev_h;
  }

 protected:
  void testScalarQuantization()
  {
    // dataset identical on host / device
    auto dataset = raft::make_device_matrix_view<const T, int64_t, raft::row_major>(
      (const T*)(input_.data()), rows_, cols_);
    auto dataset_h = raft::make_host_matrix_view<const T, int64_t, raft::row_major>(
      (const T*)(host_input_.data()), rows_, cols_);

    size_t print_size = std::min(input_.size(), 20ul);

    // `train` samples this many rows into a device buffer that stays alive for the whole call, so
    // whatever else it allocates, the peak cannot be below the subsample. Mirrors the sizing in
    // quantile_min_max, integer division included.
    constexpr size_t max_num_samples = 1000000;
    size_t n_sample_rows =
      std::min<size_t>(max_num_samples / static_cast<size_t>(cols_), static_cast<size_t>(rows_));
    size_t min_train_alloc = n_sample_rows * static_cast<size_t>(cols_) * sizeof(T);

    // train quantizer_1 on device
    // `train` sizes its allocations from the dataset extents and the queried sort workspace, so
    // the prediction is exact once the sort workspace dominates the peak. On very small inputs it
    // is not: the peak then falls inside raft::matrix::sample_rows, where skipping the gather
    // keeps the index buffer alive across the peak, and the dry run reports 8 bytes per sampled
    // row more than the real run. Hence the upper-bound check rather than an exact match.
    cuvs::preprocessing::quantize::scalar::quantizer quantizer_1;
    cuvs::execute_with_dry_run_check(
      handle,
      [&](raft::resources const& h) {
        quantizer_1 =
          cuvs::preprocessing::quantize::scalar::train(h, params_.quantization_params, dataset);
      },
      cuvs::alloc_behavior::DATA_DRIVEN,
      min_train_alloc);
    auto bounds_1 = std::get<quantizer::global_type>(quantizer_1.value);
    std::cerr << "Q1: min = " << (double)bounds_1.min << ", max = " << (double)bounds_1.max
              << std::endl;

    {
      auto quantized_input_h = raft::make_host_matrix<QuantI, int64_t>(rows_, cols_);
      auto quantized_input_d = raft::make_device_matrix<QuantI, int64_t>(handle, rows_, cols_);
      cuvs::execute_with_dry_run_check(
        handle,
        [&](raft::resources const& h) {
          cuvs::preprocessing::quantize::scalar::transform(
            h, quantizer_1.view(), dataset, quantized_input_d.view());
        },
        cuvs::alloc_behavior::NO_ALLOCATIONS);
      cuvs::execute_with_dry_run_check(
        handle,
        [&](raft::resources const& h) {
          cuvs::preprocessing::quantize::scalar::transform(
            h, quantizer_1.view(), dataset_h, quantized_input_h.view());
        },
        cuvs::alloc_behavior::NO_ALLOCATIONS);

      {
        raft::print_device_vector("Input array: ", input_.data(), print_size, std::cerr);

        rmm::device_uvector<int> quantization_for_print(print_size, stream);
        raft::linalg::unaryOp(quantization_for_print.data(),
                              quantized_input_d.data_handle(),
                              print_size,
                              raft::cast_op<int>{},
                              stream);
        raft::resource::sync_stream(handle, stream);
        raft::print_device_vector(
          "Quantized array 1: ", quantization_for_print.data(), print_size, std::cerr);
      }

      // test (inverse) transform host/device equal
      ASSERT_TRUE(devArrMatchHost(quantized_input_h.data_handle(),
                                  quantized_input_d.data_handle(),
                                  input_.size(),
                                  cuvs::Compare<QuantI>(),
                                  stream));

      auto quantized_input_h_const_view = raft::make_host_matrix_view<const QuantI, int64_t>(
        quantized_input_h.data_handle(), rows_, cols_);
      auto re_transformed_input_h = raft::make_host_matrix<T, int64_t>(rows_, cols_);
      cuvs::execute_with_dry_run_check(
        handle,
        [&](raft::resources const& h) {
          cuvs::preprocessing::quantize::scalar::inverse_transform(
            h, quantizer_1.view(), quantized_input_h_const_view, re_transformed_input_h.view());
        },
        cuvs::alloc_behavior::NO_ALLOCATIONS);
      // Also covers the rows outside the range-fitting sample on the large input.
      auto const errors = affineRowErrors(handle,
                                          quantizer_1.view(),
                                          host_input_.data(),
                                          quantized_input_h.data_handle(),
                                          rows_,
                                          cols_);
      EXPECT_GE(compute_max_error(handle, quantizer_1.view(), dataset),
                *std::max_element(errors.begin(), errors.end()));

      auto quantized_input_d_const_view = raft::make_device_matrix_view<const QuantI, int64_t>(
        quantized_input_d.data_handle(), rows_, cols_);
      auto re_transformed_input_d = raft::make_device_matrix<T, int64_t>(handle, rows_, cols_);
      cuvs::execute_with_dry_run_check(
        handle,
        [&](raft::resources const& h) {
          cuvs::preprocessing::quantize::scalar::inverse_transform(
            h, quantizer_1.view(), quantized_input_d_const_view, re_transformed_input_d.view());
        },
        cuvs::alloc_behavior::NO_ALLOCATIONS);
      raft::print_device_vector(
        "re-transformed array: ", re_transformed_input_d.data_handle(), print_size, std::cerr);

      {
        double l2_error = getRelativeErrorStddev(dataset.data_handle(),
                                                 re_transformed_input_d.data_handle(),
                                                 input_.size(),
                                                 params_.quantization_params.quantile);
        std::cerr << "error stddev = " << l2_error << ", threshold = " << params_.threshold
                  << std::endl;
        // test (inverse) transform close to original dataset
        ASSERT_TRUE(l2_error < params_.threshold);
      }
    }

    // train quantizer_2 on host
    cuvs::preprocessing::quantize::scalar::quantizer quantizer_2;
    cuvs::execute_with_dry_run_check(
      handle,
      [&](raft::resources const& h) {
        quantizer_2 =
          cuvs::preprocessing::quantize::scalar::train(h, params_.quantization_params, dataset_h);
      },
      cuvs::alloc_behavior::DATA_DRIVEN,
      min_train_alloc);
    auto bounds_2 = std::get<quantizer::global_type>(quantizer_2.value);
    std::cerr << "Q2: min = " << (double)bounds_2.min << ", max = " << (double)bounds_2.max
              << std::endl;

    // check both quantizers are the same (valid if sampling is identical)
    if (input_.size() <= 1000000) {
      ASSERT_TRUE((double)bounds_1.min == (double)bounds_2.min);
      ASSERT_TRUE((double)bounds_1.max == (double)bounds_2.max);
    }

    {
      // test transform host/device equal
      auto quantized_input_h = raft::make_host_matrix<QuantI, int64_t>(rows_, cols_);
      auto quantized_input_d = raft::make_device_matrix<QuantI, int64_t>(handle, rows_, cols_);
      cuvs::preprocessing::quantize::scalar::transform(
        handle, quantizer_2.view(), dataset, quantized_input_d.view());
      cuvs::preprocessing::quantize::scalar::transform(
        handle, quantizer_2.view(), dataset_h, quantized_input_h.view());

      {
        rmm::device_uvector<int> quantization_for_print(print_size, stream);
        raft::linalg::unaryOp(quantization_for_print.data(),
                              quantized_input_d.data_handle(),
                              print_size,
                              raft::cast_op<int>{},
                              stream);
        raft::resource::sync_stream(handle, stream);
        raft::print_device_vector(
          "Quantized array 2: ", quantization_for_print.data(), print_size, std::cerr);
      }

      ASSERT_TRUE(devArrMatchHost(quantized_input_h.data_handle(),
                                  quantized_input_d.data_handle(),
                                  input_.size(),
                                  cuvs::Compare<QuantI>(),
                                  stream));
    }

    // sort_by_key (input, quantization) -- check <= on result
    {
      auto quantized_input = raft::make_device_matrix<QuantI, int64_t>(handle, rows_, cols_);
      cuvs::preprocessing::quantize::scalar::transform(
        handle, quantizer_1.view(), dataset, quantized_input.view());
      thrust::sort_by_key(raft::resource::get_thrust_policy(handle),
                          input_.data(),
                          input_.data() + input_.size(),
                          quantized_input.data_handle());
      std::vector<QuantI> quantized_input_sorted_host(input_.size());
      raft::update_host(
        quantized_input_sorted_host.data(), quantized_input.data_handle(), input_.size(), stream);
      raft::resource::sync_stream(handle, stream);

      for (size_t i = 0; i < input_.size() - 1; ++i) {
        ASSERT_TRUE(quantized_input_sorted_host[i] <= quantized_input_sorted_host[i + 1]);
      }
    }
  }

  void SetUp() override
  {
    rows_ = params_.rows;
    cols_ = params_.cols;

    int n_elements = rows_ * cols_;
    input_.resize(n_elements, stream);
    host_input_.resize(n_elements);

    // random input
    unsigned long long int seed = 1234ULL;
    raft::random::RngState r(seed);
    uniform(handle, r, input_.data(), input_.size(), params_.min, params_.max);

    raft::update_host(host_input_.data(), input_.data(), input_.size(), stream);

    raft::resource::sync_stream(handle, stream);
  }

 private:
  raft::resources handle;
  cudaStream_t stream;

  QuantizationInputs<T> params_;
  int rows_;
  int cols_;
  rmm::device_uvector<T> input_;
  std::vector<T> host_input_;
};

using bounds_view = quantizer_view<const double>::per_dim_type;

void expectPerDimensionBounds(raft::resources const& res,
                              quantizer const& owner,
                              std::vector<double> const& mins,
                              std::vector<double> const& maxs)
{
  auto bounds = std::get<quantizer_view<const double>::per_dim_type>(owner.view().value);
  expectDeviceValues(res, bounds.mins.data_handle(), mins);
  expectDeviceValues(res, bounds.maxs.data_handle(), maxs);
}

void testPerDimensionRange(std::vector<float> const& values,
                           int64_t dim,
                           std::vector<int8_t> const& expected,
                           float tolerance = 0.f)
{
  raft::resources res;
  auto input = makeDeviceInput(res, values, dim);
  auto owner =
    train(res, params{1.f, quantization_mode::PER_DIM}, raft::make_const_mdspan(input.view()));
  auto max_error = compute_max_error(res, owner.view(), raft::make_const_mdspan(input.view()));
  auto codes     = raft::make_device_matrix<int8_t, int64_t>(res, input.extent(0), dim);
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  expectDeviceValues(res, codes.data_handle(), expected);
  inverse_transform(res, owner.view(), raft::make_const_mdspan(codes.view()), input.view());
  auto decoded = copyToHost(res, input.data_handle(), values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    EXPECT_TRUE(std::isfinite(decoded[i]));
    EXPECT_NEAR(decoded[i], values[i], tolerance) << i;
  }
  auto const errors =
    affineRowErrors(res, owner.view(), values.data(), expected.data(), input.extent(0), dim);
  EXPECT_TRUE(std::isfinite(max_error));
  EXPECT_GE(max_error, *std::max_element(errors.begin(), errors.end()));
  if (tolerance == 0.f) {
    auto bounds = std::get<bounds_view>(std::as_const(owner).view().value);
    EXPECT_EQ(copyToHost(res, bounds.mins.data_handle(), dim),
              copyToHost(res, bounds.maxs.data_handle(), dim));
    EXPECT_EQ(max_error, 0.f);
  }
}

TEST(PerDimensionRangeTest, IndependentRanges)
{
  testPerDimensionRange({-128.f, -1.f, 9.f, 1.f, 1.f / 128.f, 9.f, 127.f, 127.f / 128.f, 9.f},
                        3,
                        {-128, -128, -128, 1, 1, -128, 127, 127, -128},
                        1e-6f);
}

TEST(PerDimensionRangeTest, ConstantDimensions)
{
  testPerDimensionRange({10.f, -7.f, 10.f, -7.f}, 2, {-128, -128, -128, -128});
}

TEST(PerDimensionRangeTest, ConstantSubnormalDimensions)
{
  auto tiny = std::numeric_limits<float>::denorm_min();
  testPerDimensionRange({tiny, -tiny}, 2, {-128, -128});
}

TEST(PerDimensionRangeTest, SymmetricExtremeBounds)
{
  auto limit = std::numeric_limits<float>::max();
  testPerDimensionRange({-limit, limit}, 1, {-128, 127}, limit / 254.f);
}

TEST(PerDimensionRangeTest, AsymmetricExtremeBounds)
{
  auto limit = std::numeric_limits<float>::max();
  testPerDimensionRange({-std::ldexp(124.f, 104), limit},
                        1,
                        {-128, 127},
                        (std::ldexp(124.f, 103) + limit * 0.5f) / 254.f);
}

template <typename T>
class PerDimensionQuantizationTest : public ::testing::Test {};
using PerDimensionTypes = ::testing::Types<half, float, double>;
TYPED_TEST_SUITE(PerDimensionQuantizationTest, PerDimensionTypes);

template <typename T>
void testTrainingReconstructionError(params p)
{
  raft::resources res;
  // A partial warp plus a second column per lane, with clipped outliers in different rows.
  constexpr int64_t rows = 9, dim = 35;
  auto values    = makeShiftedDataset<T>(rows, dim);
  values.front() = T{-300.f};
  values.back()  = T{500.f};
  auto input     = makeDeviceInput(res, values, dim);
  auto codes     = raft::make_device_matrix<int8_t, int64_t>(res, rows, dim);
  auto owner     = train(res, p, raft::make_const_mdspan(input.view()));
  auto max_error = compute_max_error(res, owner.view(), raft::make_const_mdspan(input.view()));
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  auto const encoded = copyToHost(res, codes.data_handle(), values.size());
  auto const errors  = affineRowErrors(res, owner.view(), values.data(), encoded.data(), rows, dim);
  auto const maximum = *std::max_element(errors.begin(), errors.end());
  EXPECT_GE(max_error, maximum);
  EXPECT_GT(maximum, 0);
  EXPECT_NEAR(static_cast<double>(max_error),
              static_cast<double>(maximum),
              static_cast<double>(maximum) * 2e-6);
  if (p.quantile < 1.f) { EXPECT_GT(max_error, 100); }
  if (p.range == quantization_mode::GLOBAL) {
    auto host_input = raft::make_host_matrix_view<const T, int64_t>(values.data(), rows, dim);
    auto host       = train(res, params{p.quantile}, host_input);
    auto host_error = compute_max_error(res, host.view(), host_input);
    auto const host_bounds = std::get<quantizer::global_type>(host.value);
    auto const bounds      = std::get<quantizer::global_type>(owner.value);
    EXPECT_EQ(host_bounds.min, bounds.min);
    EXPECT_EQ(host_bounds.max, bounds.max);
    if (p.quantile == 1.f) {
      EXPECT_EQ(bounds.min, static_cast<double>(values.front()));
      EXPECT_EQ(bounds.max, static_cast<double>(values.back()));
    }
    EXPECT_GE(static_cast<long double>(host_error), maximum);
    EXPECT_NEAR(static_cast<double>(host_error),
                static_cast<double>(max_error),
                static_cast<double>(maximum) * 1e-6);
  }
}
TYPED_TEST(PerDimensionQuantizationTest, GlobalTrainingReconstructionError)
{
  testTrainingReconstructionError<TypeParam>(params{1.f, quantization_mode::GLOBAL});
}

TYPED_TEST(PerDimensionQuantizationTest, GlobalClippedReconstructionError)
{
  testTrainingReconstructionError<TypeParam>(params{.5f, quantization_mode::GLOBAL});
}

TYPED_TEST(PerDimensionQuantizationTest, PerDimensionTrainingReconstructionError)
{
  testTrainingReconstructionError<TypeParam>(params{1.f, quantization_mode::PER_DIM});
}

TYPED_TEST(PerDimensionQuantizationTest, PerDimensionClippedReconstructionError)
{
  testTrainingReconstructionError<TypeParam>(params{.5f, quantization_mode::PER_DIM});
}

TYPED_TEST(PerDimensionQuantizationTest, SharedScaleTrainingReconstructionError)
{
  testTrainingReconstructionError<TypeParam>(params{1.f, quantization_mode::PER_DIM_SHARED_SCALE});
}

TYPED_TEST(PerDimensionQuantizationTest, SharedScaleClippedReconstructionError)
{
  testTrainingReconstructionError<TypeParam>(params{.5f, quantization_mode::PER_DIM_SHARED_SCALE});
}

template <typename T>
void testTransformRowErrors(params p)
{
  using error_t       = std::conditional_t<std::is_same_v<T, double>, double, float>;
  using manifest_type = typename device_sq_dataset<T, int64_t, T>::manifest_type;
  static_assert(std::is_same_v<decltype(manifest_type::max_error), error_t>);
  raft::resources res;
  constexpr int64_t rows = 9, dim = 35;
  auto values    = makeShiftedDataset<T>(rows, dim);
  values.front() = T{-300.f};
  values.back()  = T{500.f};
  auto input     = makeDeviceInput(res, values, dim);
  auto dataset   = raft::make_const_mdspan(input.view());
  auto owner     = train(res, p, dataset);
  auto codes     = raft::make_device_matrix<int8_t, int64_t>(res, rows, dim);
  auto plain     = raft::make_device_matrix<int8_t, int64_t>(res, rows, dim);
  auto errors    = raft::make_device_vector<error_t, int64_t>(res, rows);
  transform(res, owner.view(), dataset, codes.view(), errors.view());
  transform(res, owner.view(), dataset, plain.view());
  expectDeviceValues(res, codes.data_handle(), copyToHost(res, plain.data_handle(), rows * dim));
  auto const encoded = copyToHost(res, codes.data_handle(), values.size());
  auto const expected =
    affineRowErrors(res, owner.view(), values.data(), encoded.data(), rows, dim);
  auto bounds = copyToHost(res, errors.data_handle(), rows);
  for (int64_t r = 0; r < rows; ++r) {
    SCOPED_TRACE(r);
    EXPECT_GE(bounds[r], expected[r]);
    EXPECT_NEAR(bounds[r], expected[r], expected[r] * 2e-6);
  }
  // The largest row bound is the dataset bound.
  auto const maximum = compute_max_error(res, owner.view(), dataset);
  static_assert(std::is_same_v<decltype(maximum), const error_t>);
  EXPECT_EQ(*std::max_element(bounds.begin(), bounds.end()), maximum);
  auto short_errors = raft::make_device_vector<error_t, int64_t>(res, rows - 1);
  EXPECT_THROW(transform(res, owner.view(), dataset, codes.view(), short_errors.view()),
               raft::logic_error);
}

TYPED_TEST(PerDimensionQuantizationTest, GlobalTransformRowErrors)
{
  testTransformRowErrors<TypeParam>(params{.5f, quantization_mode::GLOBAL});
}

TYPED_TEST(PerDimensionQuantizationTest, PerDimensionTransformRowErrors)
{
  testTransformRowErrors<TypeParam>(params{1.f, quantization_mode::PER_DIM});
}

TYPED_TEST(PerDimensionQuantizationTest, SharedScaleTransformRowErrors)
{
  testTransformRowErrors<TypeParam>(params{.5f, quantization_mode::PER_DIM_SHARED_SCALE});
}

TEST(PerDimensionRangeTest, SharedScalePruningErrorIncludesDecodeRounding)
{
  raft::resources res;
  constexpr float lower = 0x1p24f;
  auto mins             = makeDeviceInput<double>(res, {lower}, 1);
  auto owner            = quantizer{
    res, raft::make_device_vector_view<const double, int64_t>(mins.data_handle(), 1), 255 * 0.75};
  auto input  = makeDeviceInput<float>(res, {lower, lower + 2}, 1);
  auto data   = raft::make_const_mdspan(input.view());
  auto codes  = raft::make_device_matrix<int8_t, int64_t>(res, 2, 1);
  auto errors = raft::make_device_vector<float, int64_t>(res, 2);
  transform(res, owner.view(), data, codes.view(), errors.view());
  expectDeviceValues(res, codes.data_handle(), {-128, -125});
  auto const bounds = copyToHost(res, errors.data_handle(), 2);
  EXPECT_EQ(bounds[0], 0);
  EXPECT_GE(bounds[1], 0.25f);
  EXPECT_NEAR(bounds[1], 0.25f, 1e-6f);
  EXPECT_EQ(compute_max_error(res, owner.view(), data), bounds[1]);
  EXPECT_LE(2.25f - bounds[1], 2.1f);

  inverse_transform(res, owner.view(), raft::make_const_mdspan(codes.view()), input.view());
  expectDeviceValues(res, input.data_handle(), {lower, lower + 2});
}

// Rows are read 16 bytes at a time when the width and alignment allow. The same rows one element
// past an aligned start are read one element at a time, and must code alike.
template <typename T>
void testVectorizedRows(params p)
{
  using error_t = reconstruction_error_t<T>;
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  // A width every type's vector length divides.
  constexpr int64_t rows = 9, dim = 48;
  auto values    = makeShiftedDataset<T>(rows, dim);
  values.front() = T{-300.f};
  values.back()  = T{500.f};
  auto aligned   = makeDeviceInput(res, values, dim);
  auto storage   = raft::make_device_vector<T, int64_t>(res, rows * dim + 1);
  raft::copy(storage.data_handle() + 1, aligned.data_handle(), rows * dim, stream);
  auto vectorized = raft::make_const_mdspan(aligned.view());
  auto scalar =
    raft::make_device_matrix_view<const T, int64_t>(storage.data_handle() + 1, rows, dim);
  auto owner      = train(res, p, vectorized);
  auto codes      = raft::make_device_matrix<int8_t, int64_t>(res, rows, dim);
  auto ref        = raft::make_device_matrix<int8_t, int64_t>(res, rows, dim);
  auto errors     = raft::make_device_vector<error_t, int64_t>(res, rows);
  auto ref_errors = raft::make_device_vector<error_t, int64_t>(res, rows);
  transform(res, owner.view(), vectorized, codes.view());
  transform(res, owner.view(), scalar, ref.view());
  expectDeviceValues(res, codes.data_handle(), copyToHost(res, ref.data_handle(), rows * dim));
  transform(res, owner.view(), vectorized, codes.view(), errors.view());
  transform(res, owner.view(), scalar, ref.view(), ref_errors.view());
  expectDeviceValues(res, codes.data_handle(), copyToHost(res, ref.data_handle(), rows * dim));
  // The lanes add the squares in another order, so the bounds agree up to rounding.
  auto const bounds     = copyToHost(res, errors.data_handle(), rows);
  auto const ref_bounds = copyToHost(res, ref_errors.data_handle(), rows);
  for (int64_t r = 0; r < rows; ++r) {
    EXPECT_NEAR(bounds[r], ref_bounds[r], ref_bounds[r] * 1e-6) << r;
  }
}

TYPED_TEST(PerDimensionQuantizationTest, VectorizedRowsMatchScalarRows)
{
  for (auto mode : {quantization_mode::GLOBAL,
                    quantization_mode::PER_DIM,
                    quantization_mode::PER_DIM_SHARED_SCALE}) {
    SCOPED_TRACE(static_cast<int>(mode));
    testVectorizedRows<TypeParam>(params{.5f, mode});
  }
}

using shared_scale_view = quantizer_view<const double>::per_dim_shared_scale_type;

TYPED_TEST(PerDimensionQuantizationTest, SharedScaleCentersEachDimension)
{
  using T = TypeParam;
  raft::resources res;
  std::vector<T> corpus{0.f, 10.f, 9.f, 255.f, 137.5f, 9.f};
  auto input = makeDeviceInput(res, corpus, 3);
  auto owner = train(res,
                     params{1.f, quantization_mode::PER_DIM_SHARED_SCALE},
                     raft::make_const_mdspan(input.view()));
  // The widest dimension sets the width; each dimension keeps its own midpoint.
  auto shared = std::get<shared_scale_view>(std::as_const(owner).view().value);
  EXPECT_EQ(shared.width, 255.0);
  expectDeviceValues(res, shared.mins.data_handle(), std::vector<double>{0., -53.75, -118.5});
  auto max_error = compute_max_error(res, owner.view(), raft::make_const_mdspan(input.view()));
  auto codes     = raft::make_device_matrix<int8_t, int64_t>(res, 2, 3);
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  expectDeviceValues(res, codes.data_handle(), {-128, -64, -1, 127, 63, -1});
  // One scale for every dimension: equal code steps decode to equal value steps.
  inverse_transform(res, owner.view(), raft::make_const_mdspan(codes.view()), input.view());
  std::vector<T> expected{0.f, 10.25f, 8.5f, 255.f, 137.25f, 8.5f};
  expectDeviceValues(res, input.data_handle(), expected);
  auto maximum = expectReconstructionErrorBound(corpus.data(), expected.data(), 2, 3, max_error);
  EXPECT_NEAR(max_error, static_cast<double>(maximum), static_cast<double>(maximum) * 2e-6);
}

TYPED_TEST(PerDimensionQuantizationTest, DirectSharedScaleBounds)
{
  using T = TypeParam;
  raft::resources res;
  auto mins = raft::make_device_vector<double, int64_t>(res, 2);
  // The bounds of the first dimension differ by 4 after rounding, not by the width.
  std::vector<double> lower{1e16, -128};
  raft::update_device(
    mins.data_handle(), lower.data(), lower.size(), raft::resource::get_cuda_stream(res));
  quantizer owner{res, raft::make_const_mdspan(mins.view()), 3.0};
  auto shared = std::get<shared_scale_view>(std::as_const(owner).view().value);
  EXPECT_EQ(shared.width, 3.0);
  expectDeviceValues(res, shared.mins.data_handle(), lower);
  EXPECT_NE(shared.mins.data_handle(), mins.data_handle());
  // Every dimension takes the width's scale, which the first one's rounded bounds would not give.
  using compute_type = typename detail::quantize_op<T, int8_t>::compute_type;
  auto const op      = detail::quantize_op<T, int8_t>{0.0, shared.width, shared.width};
  std::vector<compute_type> const lowers(lower.begin(), lower.end());
  auto const ops =
    detail::shared_scale_ops<T, int8_t, compute_type>{lowers.data(), op.scale, op.inverse};
  EXPECT_EQ(ops(0).scale, ops(1).scale);
  EXPECT_NE((detail::quantize_op<T, int8_t>{lower[0], lower[0] + 3.0}.scale), op.scale);
  auto input = makeDeviceInput<T>(res, {T{0}, T{2}}, 1);
  auto codes = raft::make_device_matrix<int8_t, int64_t>(res, 2, 1);
  EXPECT_THROW(transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view()),
               raft::logic_error);
  EXPECT_THROW(compute_max_error(res, owner.view(), raft::make_const_mdspan(input.view())),
               raft::logic_error);
  auto make = [&](std::vector<double> values, double width) {
    raft::update_device(
      mins.data_handle(), values.data(), values.size(), raft::resource::get_cuda_stream(res));
    return quantizer{res, raft::make_const_mdspan(mins.view()), width};
  };
  auto const limit = std::numeric_limits<double>::max();
  EXPECT_THROW(make({0, 0}, -1), raft::logic_error);
  EXPECT_THROW(make({0, 0}, std::numeric_limits<double>::infinity()), raft::logic_error);
  EXPECT_THROW(make({limit, 0}, limit), raft::logic_error);
  EXPECT_THROW(make({std::numeric_limits<double>::quiet_NaN(), 0}, 1), raft::logic_error);
  EXPECT_THROW(
    (quantizer{res, raft::make_device_vector_view<const double, int64_t>(nullptr, 0), 1}),
    raft::logic_error);
  // A zero width is a constant range in every dimension.
  auto constant = make({-2, 5}, 0);
  auto values   = makeDeviceInput<T>(res, {T{1}, T{7}}, 2);
  auto pair     = raft::make_device_matrix<int8_t, int64_t>(res, 1, 2);
  transform(res, constant.view(), raft::make_const_mdspan(values.view()), pair.view());
  inverse_transform(res, constant.view(), raft::make_const_mdspan(pair.view()), values.view());
  expectDeviceValues(res, values.data_handle(), std::vector<T>{T{-2}, T{5}});
}

void testDoubleReconstructionError(double scale)
{
  raft::resources res;
  std::vector<double> values{-scale, -scale, scale * 0.3, scale * 0.3, scale, scale};
  auto input = makeDeviceInput(res, values, 2);
  auto owner =
    train(res, params{1.f, quantization_mode::PER_DIM}, raft::make_const_mdspan(input.view()));
  auto max_error = compute_max_error(res, owner.view(), raft::make_const_mdspan(input.view()));
  auto codes     = raft::make_device_matrix<int8_t, int64_t>(res, 3, 2);
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  auto const encoded = copyToHost(res, codes.data_handle(), values.size());
  auto const errors  = affineRowErrors(res, owner.view(), values.data(), encoded.data(), 3, 2);
  auto const maximum = *std::max_element(errors.begin(), errors.end());
  EXPECT_GE(max_error, maximum);
  EXPECT_GT(maximum, 0);
  EXPECT_TRUE(std::isfinite(max_error));
  EXPECT_NEAR(max_error, maximum, maximum * 2e-6);
}

// Squaring these residuals would underflow or overflow, although their L2 norm is finite.
TEST(PerDimensionRangeTest, ReconstructionErrorUnderflow) { testDoubleReconstructionError(1e-300); }

// A range narrower than 255 normal minimums keeps a subnormal scale and the full code range.
TEST(PerDimensionRangeTest, SubnormalScale)
{
  raft::resources res;
  double const max = 1e-307;
  auto owner       = quantizer{0.0, max};
  auto input       = makeDeviceInput<double>(res, {0.0, max}, 2);
  auto codes       = raft::make_device_matrix<int8_t, int64_t>(res, 1, 2);
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  expectDeviceValues(res, codes.data_handle(), {-128, 127});
  inverse_transform(res, owner.view(), raft::make_const_mdspan(codes.view()), input.view());
  auto decoded = copyToHost(res, input.data_handle(), 2);
  EXPECT_NEAR(decoded[0], 0.0, max / 254);
  EXPECT_NEAR(decoded[1], max, max / 254);
}

// Training keeps the widest dimension's bounds exactly, even when their midpoint is not
// representable, and centers narrower dimensions in the shared width.
TEST(PerDimensionRangeTest, SharedScaleKeepsWidestBounds)
{
  raft::resources res;
  auto input  = makeDeviceInput<double>(res, {1e16 + 2, 0, 1e16 + 4, 1}, 2);
  auto owner  = train(res,
                     params{1.f, quantization_mode::PER_DIM_SHARED_SCALE},
                     raft::make_const_mdspan(input.view()));
  auto shared = std::get<quantizer_view<const double>::per_dim_shared_scale_type>(
    std::as_const(owner).view().value);
  EXPECT_EQ(shared.width, 2.0);
  expectDeviceValues(res, shared.mins.data_handle(), std::vector<double>{1e16 + 2, -0.5});
  auto codes = raft::make_device_matrix<int8_t, int64_t>(res, 2, 2);
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  expectDeviceValues(res, codes.data_handle(), {-128, -64, 127, 63});
}

// Float data maps through bounds float cannot hold as double data does, in every mode.
TEST(PerDimensionRangeTest, BoundsWiderThanFloat)
{
  raft::resources res;
  auto const limit = std::numeric_limits<float>::max();
  std::vector<float> const values{0.f, 1e38f, -1e38f, limit};
  auto floats  = makeDeviceInput<float>(res, values, 2);
  auto doubles = makeDeviceInput<double>(res, std::vector<double>(values.begin(), values.end()), 2);
  auto mins    = makeDeviceInput<double>(res, {-1e40, -1e40}, 2);
  auto maxs    = makeDeviceInput<double>(res, {1e40, 1e40}, 2);
  std::vector<quantizer> owners;
  owners.emplace_back(-1e40, 1e40);
  owners.emplace_back(res,
                      raft::make_device_vector_view<const double, int64_t>(mins.data_handle(), 2),
                      raft::make_device_vector_view<const double, int64_t>(maxs.data_handle(), 2));
  owners.emplace_back(
    res, raft::make_device_vector_view<const double, int64_t>(mins.data_handle(), 2), 2e40);
  for (auto const& owner : owners) {
    SCOPED_TRACE(owner.value.index());
    auto codes    = raft::make_device_matrix<int8_t, int64_t>(res, 2, 2);
    auto expected = raft::make_device_matrix<int8_t, int64_t>(res, 2, 2);
    auto errors   = raft::make_device_vector<float, int64_t>(res, 2);
    transform(res, owner.view(), raft::make_const_mdspan(doubles.view()), expected.view());
    auto const reference = copyToHost(res, expected.data_handle(), 4);
    // Zero lies in the middle of the range, on a rounding tie up to the rounding of the scale.
    EXPECT_TRUE(reference[0] == -1 || reference[0] == 0) << int(reference[0]);
    transform(res, owner.view(), raft::make_const_mdspan(floats.view()), codes.view());
    expectDeviceValues(res, codes.data_handle(), reference);
    transform(
      res, owner.view(), raft::make_const_mdspan(floats.view()), codes.view(), errors.view());
    expectDeviceValues(res, codes.data_handle(), reference);
    for (double error : copyToHost(res, errors.data_handle(), 2)) {
      EXPECT_TRUE(std::isfinite(error));
    }
  }
}

TEST(PerDimensionRangeTest, FloatErrorOverflowAndUnderflow)
{
  raft::resources res;
  auto owner  = quantizer{0.0, 0.0};
  auto input  = makeDeviceInput<float>(res, {1e-30f, 1e-30f, 1e30f, 1e30f, 3e38f, 3e38f}, 2);
  auto data   = raft::make_const_mdspan(input.view());
  auto codes  = raft::make_device_matrix<int8_t, int64_t>(res, 3, 2);
  auto errors = raft::make_device_vector<float, int64_t>(res, 3);
  transform(res, owner.view(), data, codes.view(), errors.view());

  auto const bounds = copyToHost(res, errors.data_handle(), 3);
  for (int64_t row = 0; row < 2; ++row) {
    auto const expected = std::sqrt(2.0) * static_cast<double>(row == 0 ? 1e-30f : 1e30f);
    EXPECT_GE(static_cast<double>(bounds[row]), expected);
    EXPECT_NEAR(static_cast<double>(bounds[row]), expected, expected * 2e-6);
  }
  EXPECT_EQ(bounds[2], std::numeric_limits<float>::infinity());
  EXPECT_EQ(compute_max_error(res, owner.view(), data), bounds[2]);
}

// Values in a range wider than the largest double encode without overflowing.
TEST(PerDimensionRangeTest, ExtremeDoubleRange)
{
  raft::resources res;
  auto const limit = std::numeric_limits<double>::max();
  auto owner       = quantizer{-limit, limit};
  auto input       = makeDeviceInput<double>(res, {-limit, limit / 2, limit}, 3);
  auto codes       = raft::make_device_matrix<int8_t, int64_t>(res, 1, 3);
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  expectDeviceValues(res, codes.data_handle(), {-128, 63, 127});
}

// Bounds encode to the ends of the code range and decode back exactly, even when their midpoint
// is not representable.
TEST(PerDimensionRangeTest, AdjacentDoubleBounds)
{
  raft::resources res;
  for (auto [lo, hi] : {std::pair{1e16, 1e16 + 2}, std::pair{0.0, 255.0}}) {
    SCOPED_TRACE(lo);
    auto owner = quantizer{lo, hi};
    auto input = makeDeviceInput<double>(res, {lo, hi}, 2);
    auto codes = raft::make_device_matrix<int8_t, int64_t>(res, 1, 2);
    transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
    expectDeviceValues(res, codes.data_handle(), {-128, 127});
    inverse_transform(res, owner.view(), raft::make_const_mdspan(codes.view()), input.view());
    expectDeviceValues(res, input.data_handle(), std::vector<double>{lo, hi});
  }
}
TEST(PerDimensionRangeTest, ReconstructionErrorOverflow) { testDoubleReconstructionError(1e200); }

TYPED_TEST(PerDimensionQuantizationTest, CorpusAndQueriesShareQuantizer)
{
  using T = TypeParam;
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  std::vector<T> corpus{0.f, 10.f, 9.f, 255.f, 137.5f, 9.f};
  auto input = makeDeviceInput(res, corpus, 3);
  auto owner =
    train(res, params{.range = quantization_mode::PER_DIM}, raft::make_const_mdspan(input.view()));
  EXPECT_EQ(compute_max_error(res, owner.view(), raft::make_const_mdspan(input.view())), 0);
  expectPerDimensionBounds(res, owner, {0.f, 10.f, 9.f}, {255.f, 137.5f, 9.f});
  // The corpus manifest, rather than query extrema, controls ties and saturation.
  std::vector<T> queries{127.5f, 73.75f, 1000.f, 128.5f, 72.75f, -1000.f};
  raft::update_device(input.data_handle(), queries.data(), queries.size(), stream);
  auto codes = raft::make_device_matrix<int8_t, int64_t>(res, 2, 3);
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  expectDeviceValues(res, codes.data_handle(), {-1, -1, 127, 1, -3, -128});
  inverse_transform(res, owner.view(), raft::make_const_mdspan(codes.view()), input.view());
  expectDeviceValues(res, input.data_handle(), {127.f, 73.5f, 9.f, 129.f, 72.5f, 9.f});
}

TEST(PerDimensionRangeTest, AdjacentHalfBounds)
{
  raft::resources res;
  std::vector<half> values{half{1.f}, half{1.f + 1.f / 1024.f}};
  auto input = makeDeviceInput(res, values, 1);
  auto quantizer =
    train(res, params{1.f, quantization_mode::PER_DIM}, raft::make_const_mdspan(input.view()));
  auto codes = raft::make_device_matrix<int8_t, int64_t>(res, 2, 1);
  transform(res, quantizer.view(), raft::make_const_mdspan(input.view()), codes.view());
  inverse_transform(res, quantizer.view(), raft::make_const_mdspan(codes.view()), input.view());
  expectDeviceValues(res, input.data_handle(), values);
}

TEST(PerDimensionRangeTest, PerDimensionQuantiles)
{
  raft::resources res;
  constexpr int64_t rows = 1000, dim = 3;
  std::vector<float> corpus(rows * dim);
  for (int64_t i = 0; i < rows; ++i) {
    corpus[i * dim]     = static_cast<float>(i);
    corpus[i * dim + 1] = 10000.f + 2.f * static_cast<float>(rows - i - 1);
    corpus[i * dim + 2] = 9.f;
  }
  auto input        = makeDeviceInput(res, corpus, dim);
  auto check_bounds = [&](params p, std::vector<double> mins, std::vector<double> maxs) {
    auto owner = train(res, p, raft::make_const_mdspan(input.view()));
    expectPerDimensionBounds(res, owner, mins, maxs);
  };
  check_bounds(
    params{.range = quantization_mode::PER_DIM}, {4.f, 10008.f, 9.f}, {995.f, 11990.f, 9.f});
  check_bounds(params{1.f, quantization_mode::PER_DIM}, {0.f, 10000.f, 9.f}, {999.f, 11998.f, 9.f});
  check_bounds(
    params{.5f, quantization_mode::PER_DIM}, {250.f, 10500.f, 9.f}, {749.f, 11498.f, 9.f});
  for (float q : {0.f, -1.f, 1.1f, std::numeric_limits<float>::quiet_NaN()}) {
    EXPECT_THROW(
      train(res, params{q, quantization_mode::PER_DIM}, raft::make_const_mdspan(input.view())),
      raft::logic_error);
  }
  // The smallest positive quantile selects the median, on device and on host.
  std::vector<float> pair{0.f, 1.f};
  auto two_rows      = makeDeviceInput(res, pair, 1);
  auto const tiniest = params{std::numeric_limits<float>::denorm_min(), quantization_mode::PER_DIM};
  expectPerDimensionBounds(
    res, train(res, tiniest, raft::make_const_mdspan(two_rows.view())), {0.0}, {1.0});
  expectPerDimensionBounds(
    res,
    train(res, tiniest, raft::make_host_matrix_view<const float, int64_t>(pair.data(), 2, 1)),
    {0.0},
    {1.0});
}

TYPED_TEST(PerDimensionQuantizationTest, GroupedQuantiles)
{
  using T = TypeParam;
  rmm::cuda_stream stream;
  raft::resources res;
  raft::resource::set_cuda_stream(res, stream.value());
  constexpr int64_t rows = 67, dim = 65;
  std::vector<T> values(rows * dim);
  std::vector<double> mins(dim), maxs(dim);
  for (int64_t col = 0; col < dim; ++col) {
    auto const step = col % 3 + 1;
    for (int64_t row = 0; row < rows; ++row) {
      values[row * dim + col] =
        static_cast<T>(static_cast<float>(step * ((row * 7 + col) % rows - 33)));
    }
    // The sorted indices at quantile .5 are 16 and 50, independently of column order.
    mins[col] = -17 * step;
    maxs[col] = 17 * step;
  }
  auto input  = makeDeviceInput(res, values, dim);
  auto action = [&](raft::resources const& h) {
    auto owner =
      train(h, params{.5f, quantization_mode::PER_DIM}, raft::make_const_mdspan(input.view()));
    if (!raft::resource::get_dry_run_flag(h)) { expectPerDimensionBounds(h, owner, mins, maxs); }
  };
  auto const predicted = raft::util::dry_run_execute(res, action);
  EXPECT_GE(predicted.device_workspace, 2 * 32 * rows * sizeof(T));
  execute_with_dry_run_check(res, action, alloc_behavior::ARGUMENT_DRIVEN);

  raft::resource::set_workspace_resource(res, rmm::mr::get_current_device_resource_ref(), 1024);
  EXPECT_EQ(raft::util::dry_run_execute(res, action).device_workspace, 0);
  action(res);
}

TYPED_TEST(PerDimensionQuantizationTest, CustomParametersAndValidation)
{
  using T = TypeParam;
  raft::resources res;
  auto mins = raft::make_device_vector<double, int64_t>(res, 2);
  auto maxs = raft::make_device_vector<double, int64_t>(res, 2);
  std::vector<double> lower{-154, -104}, upper{354, -96};
  auto stream = raft::resource::get_cuda_stream(res);
  raft::update_device(mins.data_handle(), lower.data(), lower.size(), stream);
  raft::update_device(maxs.data_handle(), upper.data(), upper.size(), stream);
  scalar::quantizer owner{
    res, raft::make_const_mdspan(mins.view()), raft::make_const_mdspan(maxs.view())};
  expectPerDimensionBounds(res, owner, lower, upper);
  auto input = makeDeviceInput<T>(res, {104.f, -106.f}, 2);
  auto codes = raft::make_device_matrix<int8_t, int64_t>(res, 1, 2);
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  expectDeviceValues(res, codes.data_handle(), {2, -128});
  scalar::quantizer wrong_bounds;
  wrong_bounds.value =
    scalar::quantizer::per_dim_type{raft::make_device_vector<double, int64_t>(res, 2),
                                    raft::make_device_vector<double, int64_t>(res, 1)};
  EXPECT_THROW(
    transform(res, wrong_bounds.view(), raft::make_const_mdspan(input.view()), codes.view()),
    raft::logic_error);
  EXPECT_THROW(compute_max_error(res, wrong_bounds.view(), raft::make_const_mdspan(input.view())),
               raft::logic_error);
  auto wrong_shape = raft::make_device_matrix<int8_t, int64_t>(res, 2, 1);
  EXPECT_THROW(
    transform(res, owner.view(), raft::make_const_mdspan(input.view()), wrong_shape.view()),
    raft::logic_error);
  EXPECT_THROW((scalar::quantizer{
                 res,
                 raft::make_const_mdspan(mins.view()),
                 raft::make_device_vector_view<const double, int64_t>(maxs.data_handle(), 1)}),
               raft::logic_error);
  EXPECT_THROW((scalar::quantizer{
                 res, raft::make_const_mdspan(maxs.view()), raft::make_const_mdspan(mins.view())}),
               raft::logic_error);
  EXPECT_THROW(train(res,
                     params{.range = quantization_mode::PER_DIM},
                     raft::make_device_matrix_view<const T, int64_t>(nullptr, 0, 2)),
               raft::logic_error);
}

TYPED_TEST(PerDimensionQuantizationTest, DirectPerDimensionBounds)
{
  using T = TypeParam;
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  auto mins   = raft::make_device_vector<double, int64_t>(res, 2);
  auto maxs   = raft::make_device_vector<double, int64_t>(res, 2);
  std::vector<double> lower{-128, -256}, upper{127, 254};
  std::vector<T> values{1.f, 2.f};
  raft::update_device(mins.data_handle(), lower.data(), lower.size(), stream);
  raft::update_device(maxs.data_handle(), upper.data(), upper.size(), stream);
  quantizer owner;
  owner.value = quantizer::per_dim_type{std::move(mins), std::move(maxs)};
  auto input  = raft::make_device_matrix<T, int64_t>(res, 1, 2);
  auto codes  = raft::make_device_matrix<int8_t, int64_t>(res, 1, 2);
  raft::update_device(input.data_handle(), values.data(), values.size(), stream);
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  expectDeviceValues(res, codes.data_handle(), {1, 1});
  inverse_transform(res, owner.view(), raft::make_const_mdspan(codes.view()), input.view());
  expectDeviceValues(res, input.data_handle(), values);

  // Transforms use the owner's current bounds.
  lower                                  = {-512, -1024};
  upper                                  = {508, 1016};
  auto mutable_view                      = owner.view();
  quantizer_view<const double> read_only = mutable_view;
  auto bounds       = std::get<quantizer_view<double>::per_dim_type>(mutable_view.value);
  auto const_bounds = std::get<quantizer_view<const double>::per_dim_type>(read_only.value);
  static_assert(std::is_same_v<std::remove_cvref_t<decltype(bounds.mins.data_handle())>, double*>);
  static_assert(
    std::is_same_v<std::remove_cvref_t<decltype(const_bounds.mins.data_handle())>, const double*>);
  static_assert(!std::is_convertible_v<quantizer_view<const double>, quantizer_view<double>>);
  EXPECT_EQ(bounds.mins.data_handle(), const_bounds.mins.data_handle());
  EXPECT_EQ(bounds.maxs.data_handle(), const_bounds.maxs.data_handle());
  raft::update_device(bounds.mins.data_handle(), lower.data(), lower.size(), stream);
  raft::update_device(bounds.maxs.data_handle(), upper.data(), upper.size(), stream);
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  expectDeviceValues(res, codes.data_handle(), {0, 0});
}

TYPED_TEST(PerDimensionQuantizationTest, DirectGlobalBounds)
{
  using T = TypeParam;
  raft::resources res;
  auto input  = raft::make_host_matrix<T, int64_t>(1, 2);
  input(0, 0) = T{1};
  input(0, 1) = T{2};
  auto codes  = raft::make_host_matrix<int8_t, int64_t>(1, 2);
  quantizer owner;
  owner.value                            = quantizer::global_type{-128, 127};
  quantizer_view<const double> read_only = owner.view();
  auto copied_bounds = std::get<quantizer_view<const double>::global_type>(read_only.value);
  EXPECT_EQ(double(copied_bounds.min), -128.0);
  EXPECT_EQ(double(copied_bounds.max), 127.0);
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  EXPECT_EQ(codes(0, 0), 1);
  EXPECT_EQ(codes(0, 1), 2);
  auto& bounds = std::get<quantizer::global_type>(owner.value);
  bounds.min   = -256;
  bounds.max   = 254;
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  EXPECT_EQ(codes(0, 0), 1);
  EXPECT_EQ(codes(0, 1), 1);
  inverse_transform(res, owner.view(), raft::make_const_mdspan(codes.view()), input.view());
  EXPECT_EQ(static_cast<double>(input(0, 0)), 2);
  EXPECT_EQ(static_cast<double>(input(0, 1)), 2);
}

TYPED_TEST(PerDimensionQuantizationTest, HostTransformsRejectPerDimensionQuantizer)
{
  using T = TypeParam;
  raft::resources res;
  auto values  = raft::make_host_matrix<T, int64_t>(1, 1);
  values(0, 0) = T{1};
  for (auto mode : {quantization_mode::PER_DIM, quantization_mode::PER_DIM_SHARED_SCALE}) {
    auto quantizer = train(res, params{1.f, mode}, raft::make_const_mdspan(values.view()));
    auto codes     = raft::make_host_matrix<int8_t, int64_t>(1, 1);
    EXPECT_THROW(
      transform(res, quantizer.view(), raft::make_const_mdspan(values.view()), codes.view()),
      raft::logic_error);
    EXPECT_THROW(inverse_transform(
                   res, quantizer.view(), raft::make_const_mdspan(codes.view()), values.view()),
                 raft::logic_error);
  }
}

TEST(PerDimensionRangeTest, QuantizedTypeLimits)
{
  using QuantI = int16_t;
  raft::resources res;
  std::vector<float> values{-100000.f, -32768.f, 0.f, 32767.f, 100000.f};
  auto input = makeDeviceInput(res, values, 1);
  auto codes = raft::make_device_matrix<QuantI, int64_t>(res, values.size(), 1);
  auto owner = detail::train<float>(
    res, params{.5f, quantization_mode::PER_DIM}, raft::make_const_mdspan(input.view()));
  auto max_error = detail::max_error<float, QuantI>(
    res, std::as_const(owner).view(), raft::make_const_mdspan(input.view()), 0, true, codes.view());
  expectDeviceValues(
    res, std::get<bounds_view>(std::as_const(owner).view().value).maxs.data_handle(), {32767.f});
  std::vector<QuantI> expected{-32768, -32768, 0, 32767, 32767};
  expectDeviceValues(res, codes.data_handle(), expected);
  detail::apply_quantizer<float, QuantI>(
    res, std::as_const(owner).view(), raft::make_const_mdspan(codes.view()), input.view());
  auto decoded = copyToHost(res, input.data_handle(), values.size());
  EXPECT_EQ(decoded, (std::vector<float>(expected.begin(), expected.end())));
  auto maximum =
    expectReconstructionErrorBound(values.data(), decoded.data(), values.size(), 1, max_error);
  EXPECT_NEAR(max_error, maximum, maximum * 2e-6);
}

template <typename T>
void testGlobalBounds(T min, T max)
{
  raft::resources res;
  auto owner  = quantizer{static_cast<double>(min), static_cast<double>(max)};
  auto bounds = std::get<quantizer::global_type>(owner.value);
  EXPECT_EQ(bounds.min, static_cast<double>(min));
  EXPECT_EQ(bounds.max, static_cast<double>(max));
  auto input = makeDeviceInput<T>(res, {T{-100}, min, max, T{100}}, 4);
  auto codes = raft::make_device_matrix<int8_t, int64_t>(res, 1, 4);
  transform(res, owner.view(), raft::make_const_mdspan(input.view()), codes.view());
  inverse_transform(res, owner.view(), raft::make_const_mdspan(codes.view()), input.view());
  // Float data decodes with the scale rounded to float, so the far bound may move by an ulp.
  double const tolerance =
    std::is_same_v<T, float>
      ? std::numeric_limits<float>::epsilon() * (std::abs(double(min)) + std::abs(double(max)))
      : 0.0;
  auto const decoded = copyToHost(res, input.data_handle(), 4);
  std::vector<T> const expected{min, min, max, max};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_NEAR(double(decoded[i]), double(expected[i]), tolerance) << i;
  }
}

TYPED_TEST(PerDimensionQuantizationTest, GlobalBounds) { testGlobalBounds<TypeParam>(-3, 7); }
TYPED_TEST(PerDimensionQuantizationTest, ConstantGlobalBounds)
{
  testGlobalBounds<TypeParam>(5, 5);
}

TEST(QuantizationDatasetTest, GlobalRangeDataset)
{
  raft::resources res;
  auto input   = makeDeviceInput<float>(res, {-1.f, 1.f}, 2);
  auto encoded = make_sq_dataset(res, params{1.f}, raft::make_const_mdspan(input.view()), true);
  typename decltype(encoded)::const_view_type read_only = encoded.view();
  // Float decoding rounds the scale, so the upper bound decodes within an ulp of 1.
  EXPECT_LE(read_only.const_manifest_view().max_error, 2 * std::numeric_limits<float>::epsilon());
  EXPECT_EQ(encoded.n_rows(), 1);
  EXPECT_EQ(encoded.dim(), 2u);
  expectDeviceValues(res, encoded.data_const_view().data_handle(), {-128, 127});
  auto range =
    std::get<quantizer_view<const double>::global_type>(encoded.const_manifest_view().value);
  EXPECT_EQ(range.min, -1.f);
  EXPECT_EQ(range.max, 1.f);
}

TEST(QuantizationDatasetTest, PerDimensionDataset)
{
  raft::resources res;
  auto input   = makeDeviceInput<float>(res, {0.f, 10.f, 255.f, 137.5f}, 2);
  auto encoded = make_sq_dataset(
    res, params{.range = quantization_mode::PER_DIM}, raft::make_const_mdspan(input.view()), true);
  typename decltype(encoded)::const_view_type read_only = encoded.view();
  EXPECT_EQ(read_only.const_manifest_view().max_error, 0.f);
  EXPECT_EQ(encoded.n_rows(), 2);
  EXPECT_EQ(encoded.dim(), 2u);
  expectDeviceValues(res, encoded.data_const_view().data_handle(), {-128, -128, 127, 127});
  auto codes = raft::make_device_matrix<int8_t, int64_t>(res, 2, 2);
  auto quantizer =
    train(res, params{.range = quantization_mode::PER_DIM}, raft::make_const_mdspan(input.view()));
  transform(res, quantizer.view(), raft::make_const_mdspan(input.view()), codes.view());
  expectDeviceValues(
    res, codes.data_handle(), copyToHost(res, encoded.data_const_view().data_handle(), 4));
}

// The dataset's own view supplies the quantizer for every public operation.
TEST(QuantizationDatasetTest, ManifestViewDrivesOperations)
{
  raft::resources res;
  constexpr int64_t rows = 3, dim = 2;
  // Columns span [0, 10] and [0, 1000], so per-dimension bounds differ.
  std::vector<float> values{0.f, 0.f, 4.f, 250.f, 10.f, 1000.f};
  auto input   = makeDeviceInput(res, values, dim);
  auto dataset = raft::make_const_mdspan(input.view());
  for (auto mode : {quantization_mode::GLOBAL,
                    quantization_mode::PER_DIM,
                    quantization_mode::PER_DIM_SHARED_SCALE}) {
    SCOPED_TRACE(static_cast<int>(mode));
    auto encoded    = make_sq_dataset(res, params{.range = mode}, dataset, true);
    auto manifest   = encoded.const_manifest_view();
    auto reference  = copyToHost(res, encoded.data_const_view().data_handle(), values.size());
    auto unmeasured = make_sq_dataset<float>(res, params{.range = mode}, dataset);
    EXPECT_TRUE(std::isinf(unmeasured.const_manifest_view().max_error));
    expectDeviceValues(res, unmeasured.data_const_view().data_handle(), reference);

    auto codes  = raft::make_device_matrix<int8_t, int64_t>(res, rows, dim);
    auto errors = raft::make_device_vector<float, int64_t>(res, rows);
    transform(res, manifest, dataset, codes.view());
    expectDeviceValues(res, codes.data_handle(), reference);
    transform(res, manifest, dataset, codes.view(), errors.view());
    expectDeviceValues(res, codes.data_handle(), reference);
    auto const expected =
      affineRowErrors(res, manifest, values.data(), reference.data(), rows, dim);
    auto bounds = copyToHost(res, errors.data_handle(), rows);
    for (int64_t r = 0; r < rows; ++r) {
      SCOPED_TRACE(r);
      EXPECT_GE(bounds[r], expected[r]);
    }
    auto max_error = compute_max_error(res, manifest, dataset);
    EXPECT_EQ(max_error, manifest.max_error);
    EXPECT_EQ(*std::max_element(bounds.begin(), bounds.end()), max_error);
  }
}

template <typename T>
void testHostDataset(params p, bool prefetch = false, bool use_pinned = false)
{
  constexpr int64_t rows = 37, dim = 35;
  auto values = makeShiftedDataset<T>(rows, dim);
  // The largest clipping error precedes the final batch to check the running maximum.
  values.front() = T{-1200.f};
  values.back()  = T{500.f};
  raft::resources res;
  if (prefetch) {
    raft::resource::set_cuda_stream_pool(res, std::make_shared<rmm::cuda_stream_pool>(1));
  }
  auto input  = makeDeviceInput(res, values, dim);
  auto pinned = raft::make_pinned_matrix<T, int64_t>(res, rows, dim);
  if (use_pinned) { std::copy(values.begin(), values.end(), pinned.data_handle()); }
  // A negative staging limit is ignored for device input.
  auto expected = make_sq_dataset(
    res, params{p.quantile, p.range, -1}, raft::make_const_mdspan(input.view()), true);
  auto host_input = raft::make_host_matrix_view<const T, int64_t>(
    use_pinned ? pinned.data_handle() : values.data(), rows, dim);
  auto actual = make_sq_dataset(res, p, host_input, true);
  EXPECT_EQ(actual.n_rows(), rows);
  EXPECT_EQ(actual.dim(), dim);
  expectDeviceValues(res,
                     actual.data_const_view().data_handle(),
                     copyToHost(res, expected.data_const_view().data_handle(), values.size()));
  auto a = actual.const_manifest_view();
  auto e = expected.const_manifest_view();
  EXPECT_NEAR(double(a.max_error), double(e.max_error), double(e.max_error) * 1e-6);
  if (p.range == quantization_mode::PER_DIM) {
    auto actual_bounds   = std::get<quantizer_view<const double>::per_dim_type>(a.value);
    auto expected_bounds = std::get<quantizer_view<const double>::per_dim_type>(e.value);
    expectDeviceValues(res,
                       actual_bounds.maxs.data_handle(),
                       copyToHost(res, expected_bounds.maxs.data_handle(), dim));
    expectDeviceValues(res,
                       actual_bounds.mins.data_handle(),
                       copyToHost(res, expected_bounds.mins.data_handle(), dim));
  } else if (p.range == quantization_mode::PER_DIM_SHARED_SCALE) {
    auto actual_bounds = std::get<quantizer_view<const double>::per_dim_shared_scale_type>(a.value);
    auto expected_bounds =
      std::get<quantizer_view<const double>::per_dim_shared_scale_type>(e.value);
    EXPECT_EQ(actual_bounds.width, expected_bounds.width);
    expectDeviceValues(res,
                       actual_bounds.mins.data_handle(),
                       copyToHost(res, expected_bounds.mins.data_handle(), dim));
  }
  // Measuring after standalone training must agree without allocating corpus codes.
  auto trained = train(res, p, host_input);
  auto error   = compute_max_error(res, trained.view(), host_input, p.device_buffer_samples);
  EXPECT_NEAR(double(error), double(a.max_error), double(a.max_error) * 1e-6);
  // By default, the encoding pass leaves the error bound unmeasured.
  auto unmeasured = make_sq_dataset(res, p, host_input);
  EXPECT_TRUE(std::isinf(unmeasured.const_manifest_view().max_error));
  expectDeviceValues(res,
                     unmeasured.data_const_view().data_handle(),
                     copyToHost(res, expected.data_const_view().data_handle(), values.size()));
}

TYPED_TEST(PerDimensionQuantizationTest, HostDatasetPartialBatch)
{
  testHostDataset<TypeParam>(params{1.f, quantization_mode::PER_DIM, 7});
}

struct HostDatasetInputs {
  const char* name;
  params quantization;
  bool prefetch = false;
  bool pinned   = false;
};
class HostDatasetTest : public ::testing::TestWithParam<HostDatasetInputs> {};
TEST_P(HostDatasetTest, MatchesDeviceDataset)
{
  auto const& p = GetParam();
  testHostDataset<float>(p.quantization, p.prefetch, p.pinned);
}

INSTANTIATE_TEST_SUITE_P(
  HostDatasetCases,
  HostDatasetTest,
  ::testing::Values(
    HostDatasetInputs{"SingleRowBatch", {1.f, quantization_mode::PER_DIM, 1}},
    HostDatasetInputs{"FullBatch", {1.f, quantization_mode::PER_DIM, 37}},
    HostDatasetInputs{"UnlimitedBatch", {1.f, quantization_mode::PER_DIM, 0}},
    HostDatasetInputs{"Pinned", {1.f, quantization_mode::PER_DIM, 7}, false, true},
    HostDatasetInputs{"Prefetch", {1.f, quantization_mode::PER_DIM, 7}, true},
    HostDatasetInputs{"PinnedPrefetch", {1.f, quantization_mode::PER_DIM, 7}, true, true},
    HostDatasetInputs{"ClippedQuantile", {.5f, quantization_mode::PER_DIM, 7}},
    HostDatasetInputs{"DefaultQuantile", {.99f, quantization_mode::PER_DIM, 7}},
    HostDatasetInputs{"SharedScale", {1.f, quantization_mode::PER_DIM_SHARED_SCALE, 7}},
    HostDatasetInputs{"SharedScaleClippedQuantile",
                      {.5f, quantization_mode::PER_DIM_SHARED_SCALE, 7}},
    HostDatasetInputs{"GlobalRange", {1.f, quantization_mode::GLOBAL, 7}},
    HostDatasetInputs{"GlobalClippedQuantile", {.5f, quantization_mode::GLOBAL, 7}}),
  [](auto const& info) { return info.param.name; });

void testHostBuildWorkspace(float quantile, bool prefetch = false)
{
  constexpr int64_t rows = 4097, dim = 35, batch_rows = 128;
  std::vector<float> values(rows * dim, 1.f);
  auto input = raft::make_host_matrix_view<const float, int64_t>(values.data(), rows, dim);
  raft::resources res;
  if (prefetch) {
    raft::resource::set_cuda_stream_pool(res, std::make_shared<rmm::cuda_stream_pool>(1));
  }
  auto action = [&](raft::resources const& h) {
    auto encoded =
      make_sq_dataset(h, params{quantile, quantization_mode::PER_DIM, batch_rows}, input, true);
    if (!raft::resource::get_dry_run_flag(h)) {
      EXPECT_EQ(encoded.const_manifest_view().max_error, 0.f);
    }
  };
  execute_with_dry_run_check(res, action, alloc_behavior::ARGUMENT_DRIVEN);
  raft::memory_stats_resources stats(res);
  action(stats);
  auto peak = stats.get_bytes_peak();
  // Includes all int8 codes; excludes even one full FP32 corpus copy.
  EXPECT_LT(
    peak.device_workspace + peak.device_large_workspace + peak.device_global + peak.device_managed,
    values.size() * sizeof(float));
}

TEST(QuantizationDatasetTest, HostBuildBatchWorkspace) { testHostBuildWorkspace(1.f); }
TEST(QuantizationDatasetTest, HostBuildClippedWorkspace) { testHostBuildWorkspace(.5f); }
TEST(QuantizationDatasetTest, HostBuildPrefetchWorkspace) { testHostBuildWorkspace(1.f, true); }

TEST(QuantizationDatasetTest, HostBuildRejectsNegativeBatchSize)
{
  std::vector<float> values{1.f};
  EXPECT_THROW(
    make_sq_dataset(raft::resources{},
                    params{1.f, quantization_mode::PER_DIM, -1},
                    raft::make_host_matrix_view<const float, int64_t>(values.data(), 1, 1)),
    raft::logic_error);
}

template <typename T>
const std::vector<QuantizationInputs<T>> inputs = {
  {{1.0}, 5, 5, T(0.0), T(1.0)},
  {{0.98}, 10, 20, T(0.0), T(1.0)},
  {{0.90}, 1000, 1500, T(-500.0), T(100.0)},
  {{0.59}, 100, 200},
  {{0.1}, 1, 1, T(0.0), T(1.0)},
  {{0.01}, 50, 50, T(0.0), T(1.0)},
  {{0.94}, 10, 20, T(-1.0), T(0.0)},
  {{0.95}, 10, 2, T(50.0), T(100.0)},
  {{0.95}, 10, 20, T(-500.0), T(-100.0)},
  {{0.95}, 10, 20, T(5.0), T(5.0)},
};

typedef QuantizationTest<float, int8_t> QuantizationTest_float_int8t;
TEST_P(QuantizationTest_float_int8t, ScalarQuantizationTest) { this->testScalarQuantization(); }

typedef QuantizationTest<double, int8_t> QuantizationTest_double_int8t;
TEST_P(QuantizationTest_double_int8t, ScalarQuantizationTest) { this->testScalarQuantization(); }

typedef QuantizationTest<half, int8_t> QuantizationTest_half_int8t;
TEST_P(QuantizationTest_half_int8t, ScalarQuantizationTest) { this->testScalarQuantization(); }

INSTANTIATE_TEST_CASE_P(QuantizationTest,
                        QuantizationTest_float_int8t,
                        ::testing::ValuesIn(inputs<float>));
INSTANTIATE_TEST_CASE_P(QuantizationTest,
                        QuantizationTest_double_int8t,
                        ::testing::ValuesIn(inputs<double>));
INSTANTIATE_TEST_CASE_P(QuantizationTest,
                        QuantizationTest_half_int8t,
                        ::testing::ValuesIn(inputs<half>));

}  // namespace cuvs::preprocessing::quantize::scalar
