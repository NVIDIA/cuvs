/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/handle.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>

#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/core/export.hpp>

#include <type_traits>
#include <variant>

namespace CUVS_EXPORT cuvs {
namespace preprocessing {
namespace quantize {
namespace scalar {

/**
 * Reconstruction-error precision: FP32 for half and float data, FP64 for double data.
 * A nonfinite error or one outside the error type's range is reported as positive infinity.
 */
template <typename T>
using reconstruction_error_t =
  std::conditional_t<std::is_same_v<std::remove_cv_t<T>, double>, double, float>;

/**
 * @defgroup scalar Scalar quantizer utilities
 * @{
 */

/**
 * Select global or per-dimension quantization bounds.
 *
 * - GLOBAL: one lower and one upper bound shared by all dimensions.
 * - PER_DIM: a lower and an upper bound for each dimension, so each dimension has its own
 *   offset and scale.
 * - PER_DIM_SHARED_SCALE: one offset per dimension and one scale for all dimensions.
 *   For two rows encoded with the same scale and offsets, multiply the L2 distance between
 *   their codes by `quantizer::shared_scale<T>()`, where `T` is the input type. The result
 *   differs from the original L2 distance by at most the sum of the two row error bounds.
 *   These bounds use `lower + scale * (code + 128)`, not the output of inverse_transform.
 *   If the ranges vary widely, consider rotating the data first, e.g. with the RaBitQ rotator.
 */
enum class quantization_mode { GLOBAL, PER_DIM, PER_DIM_SHARED_SCALE };

/**
 * @brief quantizer parameters.
 */
struct params {
  /**
   * Fraction used to select bounds in GLOBAL mode. Must be in (0, 1] in that mode.
   * Ignored in per-dimension modes, which warn if this is not 1.
   */
  float quantile = 0.99;
  /**
   * Per-dimension training uses the minimum and maximum of each dimension across all rows
   * of a nonempty, finite dataset.
   * Transforms map each dimension's bounds to the quantized range exactly as global bounds are
   * mapped. PER_DIM_SHARED_SCALE then widens every dimension's bounds, around their midpoint, to
   * the width of the widest dimension.
   */
  quantization_mode range = quantization_mode::GLOBAL;
  /**
   * Maximum rows staged on device per batch for per-dimension host training and host dataset
   * build. Global training stages its own sample of rows instead.
   * Default: 65536. Zero processes the entire host input in one batch. Ignored for device input.
   * Multiple batches use two input buffers when res has an auxiliary stream pool, and one
   * otherwise. Each input buffer uses at most device_buffer_samples * dim * sizeof(T) bytes, in
   * addition to reduction and encoding workspace.
   */
  int64_t device_buffer_samples = 1 << 16;
};

/**
 * Owns the bounds used to quantize half, float or double data.
 * Bounds are fixed at construction. Keep the quantizer alive until GPU work using it finishes.
 */
 template <typename T>
struct quantizer {
  /** One range shared by all dimensions. */
  struct global_type {
    /** Lower bound shared by all dimensions. */
    T min = 0;
    /** Upper bound shared by all dimensions. */
    T max = 0;
  };
  /** A separate range for each dimension. */
  struct per_dim_type {
    /** One finite lower bound per dimension, with mins[j] <= maxs[j]. */
    raft::device_vector<T, int64_t> mins;
    /** One finite upper bound per dimension; must have the same extent as mins. */
    raft::device_vector<T, int64_t> maxs;
  };
  /** Dimension `j` has bounds `[mins[j], mins[j] + width]`. */
  struct per_dim_shared_scale_type {
    /** One finite lower bound per dimension, with mins[j] + width finite. */
    raft::device_vector<T, int64_t> mins;
    /** Finite, nonnegative width shared by all dimensions. */
    T width;
  };
  using bounds_type = std::variant<global_type, per_dim_type, per_dim_shared_scale_type>;

  /** Construct default global bounds. */
  quantizer() = default;
  /** Construct from finite global bounds with min <= max. */
  quantizer(T min, T max);
  /** Train from a row-major host or device matrix. */
  template <typename T, typename Accessor>
  quantizer(raft::resources const& res,
            params params,
            raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> dataset);
  /** Copy nonempty device bounds of equal length, with finite min <= max. */
  quantizer(raft::resources const& res,
            raft::device_vector_view<const T, int64_t> mins,
            raft::device_vector_view<const T, int64_t> maxs);
  /** Copy the lower bounds and use one finite, nonnegative width for all dimensions.
   * `mins` must be nonempty and each `mins[j] + width` must be finite. */
  quantizer(raft::resources const& res,
            raft::device_vector_view<const T, int64_t> mins,
            T width);

  /** Inspect the quantization bounds. */
  [[nodiscard]] auto bounds() const noexcept -> bounds_type const& { return bounds_; }

  /** Return the int8 scale used in PER_DIM_SHARED_SCALE mode for input type T.
   * Use the same T as in transform (half, float or double), even for distances computed in double.
   */
  template <typename T>
  [[nodiscard]] double shared_scale() const;

  /** Invoke f with a float or double matching the arithmetic used for input type T. */
  template <typename T, typename F>
  auto with_compute(F&& f) const
  {
    if constexpr (!std::is_same_v<T, double>) {
      if (fits_float_) { return f(float{}); }
    }
    return f(double{});
  }

 private:
  void validate_bounds(raft::resources const& res);

  bounds_type bounds_{global_type{}};
  bool fits_float_ = true;
};

template <typename T>
struct quantizer_view {
  struct global_type {
    T min;
    T max;
  };
  struct per_dim_type {
    raft::device_vector_view<T, int64_t> mins;
    raft::device_vector_view<T, int64_t> maxs;
  };
  struct per_dim_shared_scale_type {
    raft::device_vector_view<T, int64_t> mins;
    T width;
  };
  using bounds_type = std::variant<global_type, per_dim_type, per_dim_shared_scale_type>;


  private:
  void validate_bounds(raft::resources const& res);

  bounds_type bounds_{global_type{}};
  bool fits_float_ = true;
};

/**
 * @brief Initializes a scalar quantizer to be used later for quantizing the dataset.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] params configure scalar quantizer, e.g. quantile
 * @param[in] dataset a row-major matrix view on device
 *
 * @return quantizer
 */
quantizer train(raft::resources const& res,
                const params params,
                raft::device_matrix_view<const double, int64_t> dataset);

/**
 * @brief Initializes a scalar quantizer to be used later for quantizing the dataset.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] params configure scalar quantizer, e.g. quantile
 * @param[in] dataset a row-major matrix view on host
 *
 * @return quantizer
 */
quantizer train(raft::resources const& res,
                const params params,
                raft::host_matrix_view<const double, int64_t> dataset);

/**
 * @brief Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.
 *
 * Measures every row, including clipped outliers, and rounds the maximum up with a relative
 * 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is
 * nonfinite or exceeds the return type's range. make_sq_dataset can measure it while encoding.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * auto max_error =
 *   cuvs::preprocessing::quantize::scalar::compute_max_error(handle, quantizer, dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 *
 * @return upper bound on the maximum row L2 error to the affine reconstruction
 */
double compute_max_error(raft::resources const& res,
                         quantizer const& quantizer,
                         raft::device_matrix_view<const double, int64_t> dataset);

/**
 * @brief Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.
 *
 * Measures every row in GPU batches, including clipped outliers, and rounds the maximum up
 * with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when
 * the error is not finite. make_sq_dataset can measure it while encoding the same dataset.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * auto max_error =
 *   cuvs::preprocessing::quantize::scalar::compute_max_error(handle, quantizer, dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on host
 * @param[in] device_buffer_samples maximum rows staged on device per batch; zero stages the
 * entire input in one batch. See params::device_buffer_samples.
 *
 * @return upper bound on the maximum row L2 error to the affine reconstruction
 */
double compute_max_error(raft::resources const& res,
                         quantizer const& quantizer,
                         raft::host_matrix_view<const double, int64_t> dataset,
                         int64_t device_buffer_samples = 1 << 16);

/**
 * @brief Applies quantization transform to given dataset
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * auto quantized_dataset = raft::make_device_matrix<int8_t, int64_t>(handle, samples, features);
 * cuvs::preprocessing::quantize::scalar::transform(
 *   handle, quantizer, dataset, quantized_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 *
 */
void transform(raft::resources const& res,
               quantizer const& quantizer,
               raft::device_matrix_view<const double, int64_t> dataset,
               raft::device_matrix_view<int8_t, int64_t> out);

/**
 * @brief Applies quantization transform to given dataset and bounds each row's reconstruction
 * error.
 *
 * row_errors[i] bounds the L2 distance from row i to its affine reconstruction, rounded up as
 * compute_max_error is, and is infinity when that distance is not finite. For rows encoded with
 * the same effective shared scale and offsets, use the scaled code distance and both row error
 * bounds to bound the L2 distance between the original rows.
 *
 * Usage example:
 * @code{.cpp}
 * auto codes      = raft::make_device_matrix<int8_t, int64_t>(handle, n_queries, dim);
 * auto row_errors = raft::make_device_vector<double, int64_t>(handle, n_queries);
 * cuvs::preprocessing::quantize::scalar::transform(
 *   handle, quantizer, queries, codes.view(), row_errors.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 * @param[out] row_errors one error bound per row, on device
 *
 */
void transform(raft::resources const& res,
               quantizer const& quantizer,
               raft::device_matrix_view<const double, int64_t> dataset,
               raft::device_matrix_view<int8_t, int64_t> out,
               raft::device_vector_view<double, int64_t> row_errors);

/**
 * @brief Applies global quantization to a host dataset
 *
 * Throws raft::logic_error for per-dimension parameters. Use device transforms or host build
 * for per-dimension quantization.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params,
 * dataset); auto quantized_dataset = raft::make_host_matrix<int8_t, int64_t>(samples, features);
 * cuvs::preprocessing::quantize::scalar::transform(handle, quantizer, dataset,
 * quantized_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer with global parameters
 * @param[in] dataset a row-major matrix view on host
 * @param[out] out a row-major matrix view on host
 *
 */
void transform(raft::resources const& res,
               quantizer const& quantizer,
               raft::host_matrix_view<const double, int64_t> dataset,
               raft::host_matrix_view<int8_t, int64_t> out);

/**
 * @brief Perform inverse quantization step on previously quantized dataset
 *
 * Note that depending on the chosen data types train dataset the conversion is
 * not lossless.
 *
 * Usage example:
 * @code{.cpp}
 * auto quantized_dataset = raft::make_device_matrix<int8_t, int64_t>(handle, samples, features);
 * cuvs::preprocessing::quantize::scalar::transform(
 *   handle, quantizer, dataset, quantized_dataset.view());
 * auto dataset_revert = raft::make_device_matrix<double, int64_t>(handle, samples, features);
 * cuvs::preprocessing::quantize::scalar::inverse_transform(
 *   handle, quantizer, raft::make_const_mdspan(quantized_dataset.view()),
 *   dataset_revert.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 *
 */
void inverse_transform(raft::resources const& res,
                       quantizer const& quantizer,
                       raft::device_matrix_view<const int8_t, int64_t> dataset,
                       raft::device_matrix_view<double, int64_t> out);

/**
 * @brief Applies inverse global quantization to a host dataset
 *
 * Throws raft::logic_error for per-dimension parameters. Use device inverse_transform
 * for per-dimension quantization.
 *
 * Note that depending on the chosen data types train dataset the conversion is
 * not lossless.
 *
 * Usage example:
 * @code{.cpp}
 * auto quantized_dataset = raft::make_host_matrix<int8_t, int64_t>(samples, features);
 * cuvs::preprocessing::quantize::scalar::transform(handle, quantizer, dataset,
 * quantized_dataset.view()); auto dataset_revert = raft::make_host_matrix<double, int64_t>(samples,
 * features); cuvs::preprocessing::quantize::scalar::inverse_transform(handle, quantizer,
 * raft::make_const_mdspan(quantized_dataset.view()), dataset_revert.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer with global parameters
 * @param[in] dataset a row-major matrix view on host
 * @param[out] out a row-major matrix view on host
 *
 */
void inverse_transform(raft::resources const& res,
                       quantizer const& quantizer,
                       raft::host_matrix_view<const int8_t, int64_t> dataset,
                       raft::host_matrix_view<double, int64_t> out);

/**
 * @brief Initializes a scalar quantizer to be used later for quantizing the dataset.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] params configure scalar quantizer, e.g. quantile
 * @param[in] dataset a row-major matrix view on device
 *
 * @return quantizer
 */
quantizer train(raft::resources const& res,
                const params params,
                raft::device_matrix_view<const float, int64_t> dataset);

/**
 * @brief Initializes a scalar quantizer to be used later for quantizing the dataset.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] params configure scalar quantizer, e.g. quantile
 * @param[in] dataset a row-major matrix view on host
 *
 * @return quantizer
 */
quantizer train(raft::resources const& res,
                const params params,
                raft::host_matrix_view<const float, int64_t> dataset);

/**
 * @brief Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.
 *
 * Measures every row, including clipped outliers, and rounds the maximum up with a relative
 * 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is
 * nonfinite or exceeds the return type's range. make_sq_dataset can measure it while encoding.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * auto max_error =
 *   cuvs::preprocessing::quantize::scalar::compute_max_error(handle, quantizer, dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 *
 * @return upper bound on the maximum row L2 error to the affine reconstruction
 */
float compute_max_error(raft::resources const& res,
                        quantizer const& quantizer,
                        raft::device_matrix_view<const float, int64_t> dataset);

/**
 * @brief Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.
 *
 * Measures every row in GPU batches, including clipped outliers, and rounds the maximum up
 * with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when
 * the error is nonfinite or outside FP32's range. make_sq_dataset can measure it while encoding
 * the same dataset.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * auto max_error =
 *   cuvs::preprocessing::quantize::scalar::compute_max_error(handle, quantizer, dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on host
 * @param[in] device_buffer_samples maximum rows staged on device per batch; zero stages the
 * entire input in one batch. See params::device_buffer_samples.
 *
 * @return upper bound on the maximum row L2 error to the affine reconstruction
 */
float compute_max_error(raft::resources const& res,
                        quantizer const& quantizer,
                        raft::host_matrix_view<const float, int64_t> dataset,
                        int64_t device_buffer_samples = 1 << 16);

/**
 * @brief Applies quantization transform to given dataset
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * auto quantized_dataset = raft::make_device_matrix<int8_t, int64_t>(handle, samples, features);
 * cuvs::preprocessing::quantize::scalar::transform(
 *   handle, quantizer, dataset, quantized_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 *
 */
void transform(raft::resources const& res,
               quantizer const& quantizer,
               raft::device_matrix_view<const float, int64_t> dataset,
               raft::device_matrix_view<int8_t, int64_t> out);

/**
 * @brief Applies quantization transform to given dataset and bounds each row's reconstruction
 * error.
 *
 * row_errors[i] bounds the L2 distance from row i to its affine reconstruction, rounded up as
 * compute_max_error is, and is infinity when that distance is nonfinite or outside FP32's range.
 * For rows encoded with the same effective shared scale and offsets, use the scaled code
 * distance and both row error bounds to bound the L2 distance between the original rows.
 *
 * Usage example:
 * @code{.cpp}
 * auto codes      = raft::make_device_matrix<int8_t, int64_t>(handle, n_queries, dim);
 * auto row_errors = raft::make_device_vector<float, int64_t>(handle, n_queries);
 * cuvs::preprocessing::quantize::scalar::transform(
 *   handle, quantizer, queries, codes.view(), row_errors.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 * @param[out] row_errors one error bound per row, on device
 *
 */
void transform(raft::resources const& res,
               quantizer const& quantizer,
               raft::device_matrix_view<const float, int64_t> dataset,
               raft::device_matrix_view<int8_t, int64_t> out,
               raft::device_vector_view<float, int64_t> row_errors);

/**
 * @brief Applies global quantization to a host dataset
 *
 * Throws raft::logic_error for per-dimension parameters. Use device transforms or host build
 * for per-dimension quantization.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params,
 * dataset); auto quantized_dataset = raft::make_host_matrix<int8_t, int64_t>(samples, features);
 * cuvs::preprocessing::quantize::scalar::transform(handle, quantizer, dataset,
 * quantized_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer with global parameters
 * @param[in] dataset a row-major matrix view on host
 * @param[out] out a row-major matrix view on host
 *
 */
void transform(raft::resources const& res,
               quantizer const& quantizer,
               raft::host_matrix_view<const float, int64_t> dataset,
               raft::host_matrix_view<int8_t, int64_t> out);

/**
 * @brief Perform inverse quantization step on previously quantized dataset
 *
 * Note that depending on the chosen data types train dataset the conversion is
 * not lossless.
 *
 * Usage example:
 * @code{.cpp}
 * auto quantized_dataset = raft::make_device_matrix<int8_t, int64_t>(handle, samples, features);
 * cuvs::preprocessing::quantize::scalar::transform(
 *   handle, quantizer, dataset, quantized_dataset.view());
 * auto dataset_revert = raft::make_device_matrix<float, int64_t>(handle, samples, features);
 * cuvs::preprocessing::quantize::scalar::inverse_transform(
 *   handle, quantizer, raft::make_const_mdspan(quantized_dataset.view()),
 *   dataset_revert.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 *
 */
void inverse_transform(raft::resources const& res,
                       quantizer const& quantizer,
                       raft::device_matrix_view<const int8_t, int64_t> dataset,
                       raft::device_matrix_view<float, int64_t> out);

/**
 * @brief Applies inverse global quantization to a host dataset
 *
 * Throws raft::logic_error for per-dimension parameters. Use device inverse_transform
 * for per-dimension quantization.
 *
 * Note that depending on the chosen data types train dataset the conversion is
 * not lossless.
 *
 * Usage example:
 * @code{.cpp}
 * auto quantized_dataset = raft::make_host_matrix<int8_t, int64_t>(samples, features);
 * cuvs::preprocessing::quantize::scalar::transform(handle, quantizer, dataset,
 * quantized_dataset.view()); auto dataset_revert = raft::make_host_matrix<float, int64_t>(samples,
 * features); cuvs::preprocessing::quantize::scalar::inverse_transform(handle, quantizer,
 * raft::make_const_mdspan(quantized_dataset.view()), dataset_revert.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer with global parameters
 * @param[in] dataset a row-major matrix view on host
 * @param[out] out a row-major matrix view on host
 *
 */
void inverse_transform(raft::resources const& res,
                       quantizer const& quantizer,
                       raft::host_matrix_view<const int8_t, int64_t> dataset,
                       raft::host_matrix_view<float, int64_t> out);

/**
 * @brief Initializes a scalar quantizer to be used later for quantizing the dataset.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] params configure scalar quantizer, e.g. quantile
 * @param[in] dataset a row-major matrix view on device
 *
 * @return quantizer
 */
quantizer train(raft::resources const& res,
                const params params,
                raft::device_matrix_view<const half, int64_t> dataset);

/**
 * @brief Initializes a scalar quantizer to be used later for quantizing the dataset.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] params configure scalar quantizer, e.g. quantile
 * @param[in] dataset a row-major matrix view on host
 *
 * @return quantizer
 */
quantizer train(raft::resources const& res,
                const params params,
                raft::host_matrix_view<const half, int64_t> dataset);

/**
 * @brief Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.
 *
 * Measures every row, including clipped outliers, and rounds the maximum up with a relative
 * 1e-6 margin. The result bounds only the measured rows, and is infinity when the error is
 * nonfinite or exceeds the return type's range. make_sq_dataset can measure it while encoding.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * auto max_error =
 *   cuvs::preprocessing::quantize::scalar::compute_max_error(handle, quantizer, dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 *
 * @return upper bound on the maximum row L2 error to the affine reconstruction
 */
float compute_max_error(raft::resources const& res,
                        quantizer const& quantizer,
                        raft::device_matrix_view<const half, int64_t> dataset);

/**
 * @brief Measures the maximum L2 reconstruction error of a trained quantizer over a dataset.
 *
 * Measures every row in GPU batches, including clipped outliers, and rounds the maximum up
 * with a relative 1e-6 margin. The result bounds only the measured rows, and is infinity when
 * the error is nonfinite or outside FP32's range. make_sq_dataset can measure it while encoding
 * the same dataset.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * auto max_error =
 *   cuvs::preprocessing::quantize::scalar::compute_max_error(handle, quantizer, dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on host
 * @param[in] device_buffer_samples maximum rows staged on device per batch; zero stages the
 * entire input in one batch. See params::device_buffer_samples.
 *
 * @return upper bound on the maximum row L2 error to the affine reconstruction
 */
float compute_max_error(raft::resources const& res,
                        quantizer const& quantizer,
                        raft::host_matrix_view<const half, int64_t> dataset,
                        int64_t device_buffer_samples = 1 << 16);

/**
 * @brief Applies quantization transform to given dataset
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params, dataset);
 * auto quantized_dataset = raft::make_device_matrix<int8_t, int64_t>(handle, samples, features);
 * cuvs::preprocessing::quantize::scalar::transform(
 *   handle, quantizer, dataset, quantized_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 *
 */
void transform(raft::resources const& res,
               quantizer const& quantizer,
               raft::device_matrix_view<const half, int64_t> dataset,
               raft::device_matrix_view<int8_t, int64_t> out);

/**
 * @brief Applies quantization transform to given dataset and bounds each row's reconstruction
 * error.
 *
 * row_errors[i] bounds the L2 distance from row i to its affine reconstruction, rounded up as
 * compute_max_error is, and is infinity when that distance is nonfinite or outside FP32's range.
 * For rows encoded with the same effective shared scale and offsets, use the scaled code
 * distance and both row error bounds to bound the L2 distance between the original rows.
 *
 * Usage example:
 * @code{.cpp}
 * auto codes      = raft::make_device_matrix<int8_t, int64_t>(handle, n_queries, dim);
 * auto row_errors = raft::make_device_vector<float, int64_t>(handle, n_queries);
 * cuvs::preprocessing::quantize::scalar::transform(
 *   handle, quantizer, queries, codes.view(), row_errors.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 * @param[out] row_errors one error bound per row, on device
 *
 */
void transform(raft::resources const& res,
               quantizer const& quantizer,
               raft::device_matrix_view<const half, int64_t> dataset,
               raft::device_matrix_view<int8_t, int64_t> out,
               raft::device_vector_view<float, int64_t> row_errors);

/**
 * @brief Applies global quantization to a host dataset
 *
 * Throws raft::logic_error for per-dimension parameters. Use device transforms or host build
 * for per-dimension quantization.
 *
 * Usage example:
 * @code{.cpp}
 * raft::handle_t handle;
 * cuvs::preprocessing::quantize::scalar::params params;
 * auto quantizer = cuvs::preprocessing::quantize::scalar::train(handle, params,
 * dataset); auto quantized_dataset = raft::make_host_matrix<int8_t, int64_t>(samples, features);
 * cuvs::preprocessing::quantize::scalar::transform(handle, quantizer, dataset,
 * quantized_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer with global parameters
 * @param[in] dataset a row-major matrix view on host
 * @param[out] out a row-major matrix view on host
 *
 */
void transform(raft::resources const& res,
               quantizer const& quantizer,
               raft::host_matrix_view<const half, int64_t> dataset,
               raft::host_matrix_view<int8_t, int64_t> out);

/**
 * @brief Perform inverse quantization step on previously quantized dataset
 *
 * Note that depending on the chosen data types train dataset the conversion is
 * not lossless.
 *
 * Usage example:
 * @code{.cpp}
 * auto quantized_dataset = raft::make_device_matrix<int8_t, int64_t>(handle, samples, features);
 * cuvs::preprocessing::quantize::scalar::transform(
 *   handle, quantizer, dataset, quantized_dataset.view());
 * auto dataset_revert = raft::make_device_matrix<half, int64_t>(handle, samples, features);
 * cuvs::preprocessing::quantize::scalar::inverse_transform(
 *   handle, quantizer, raft::make_const_mdspan(quantized_dataset.view()),
 *   dataset_revert.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 *
 */
void inverse_transform(raft::resources const& res,
                       quantizer const& quantizer,
                       raft::device_matrix_view<const int8_t, int64_t> dataset,
                       raft::device_matrix_view<half, int64_t> out);

/**
 * @brief Applies inverse global quantization to a host dataset
 *
 * Throws raft::logic_error for per-dimension parameters. Use device inverse_transform
 * for per-dimension quantization.
 *
 * Note that depending on the chosen data types train dataset the conversion is
 * not lossless.
 *
 * Usage example:
 * @code{.cpp}
 * auto quantized_dataset = raft::make_host_matrix<int8_t, int64_t>(samples, features);
 * cuvs::preprocessing::quantize::scalar::transform(handle, quantizer, dataset,
 * quantized_dataset.view()); auto dataset_revert = raft::make_host_matrix<half, int64_t>(samples,
 * features); cuvs::preprocessing::quantize::scalar::inverse_transform(handle, quantizer,
 * raft::make_const_mdspan(quantized_dataset.view()), dataset_revert.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer scalar quantizer with global parameters
 * @param[in] dataset a row-major matrix view on host
 * @param[out] out a row-major matrix view on host
 *
 */
void inverse_transform(raft::resources const& res,
                       quantizer const& quantizer,
                       raft::host_matrix_view<const int8_t, int64_t> dataset,
                       raft::host_matrix_view<half, int64_t> out);

/** @} */  // end of group scalar

}  // namespace scalar
}  // namespace quantize
}  // namespace preprocessing
}  // namespace CUVS_EXPORT cuvs
