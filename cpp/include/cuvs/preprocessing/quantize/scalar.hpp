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
#include <utility>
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
 * - PER_DIM_SHARED_SCALE: a lower bound for each dimension and one width shared by all, so each
 *   dimension has its own offset but all share one scale. The L2 distance between two decoded rows
 *   is then the shared scale times the L2 distance between their codes, up to rounding of the
 *   decoded values. Distances between the original rows differ from that by at most the two rows'
 *   reconstruction errors (see compute_max_error and the transform that returns row errors), so
 *   integer distances of codes bound them only together with those errors. Dimensions with very
 *   different ranges waste code resolution under one scale; rotate such data first, for example
 *   with a random orthogonal rotation such as the RaBitQ rotator.
 */
enum class quantization_mode { GLOBAL, PER_DIM, PER_DIM_SHARED_SCALE };

/**
 * @brief quantizer parameters.
 */
struct params {
  /**
   * Specifies how many outliers at top & bottom will be ignored.
   * Needs to be within range of (0, 1].
   */
  float quantile = 0.99;
  /**
   * Per-dimension training uses every row of a nonempty, finite dataset.
   * It applies the quantile independently to each dimension to select lower and upper bounds.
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
   * addition to reduction and encoding workspace. Substitute n_rows when it is zero.
   *
   * Per-dimension host training with quantile < 1 selects exact quantiles using one column of
   * host scratch (n_rows * sizeof(T) bytes).
   */
  int64_t device_buffer_samples = 1 << 16;
};

/**
 * Non-owning scalar quantizer bounds, with the constness semantics of an mdspan:
 * quantizer_view<double> can modify per-dimension bounds; quantizer_view<const double> cannot.
 * Bounds are stored in double precision independently of the data type they quantize.
 * Global bounds are copied. The owner must outlive stream work using the vectors.
 */
template <typename T>
struct quantizer_view {
  static_assert(std::is_same_v<std::remove_const_t<T>, double>,
                "Quantizer bounds are stored in double precision.");
  using vector_view_type = raft::device_vector_view<T, int64_t>;
  /** Global bounds. Transforms derive an affine mapping with
   * scale = (max - min) / (q_max - q_min) for the code range [q_min, q_max], computed in double
   * precision, and apply it in the data's precision: double for double data, float for half and
   * float data. Encode (x - min) / scale + q_min, rounding to nearest with ties away from zero
   * and clamping to the full quantized range. Decode min + scale * (code - q_min), saturating to
   * finite output limits. Equal bounds represent a constant range; every code decodes to that
   * value, saturated to the output type's finite limits. */
  struct global_type {
    /** Lower bound shared by all dimensions. */
    double min = 0;
    /** Upper bound shared by all dimensions. */
    double max = 0;
  };
  /** Per-dimension bounds. Transforms map each dimension as global_type does, with that
   * dimension's bounds. */
  struct per_dim_type {
    /** One finite lower bound per dimension, with mins[j] <= maxs[j]. */
    vector_view_type mins;
    /** One finite upper bound per dimension; must have the same extent as mins. */
    vector_view_type maxs;
  };
  /** Per-dimension lower bounds with one shared width: dimension j's bounds are
   * [mins[j], mins[j] + width]. Transforms map each dimension as global_type does, with that
   * dimension's bounds, and derive every dimension's scale from the one width, so all dimensions
   * share one scale: width / 255 for int8 codes. The width is copied, like global bounds. */
  struct per_dim_shared_scale_type {
    /** One finite lower bound per dimension, with mins[j] + width finite. */
    vector_view_type mins;
    /** Finite, nonnegative width shared by all dimensions. */
    double width = 0;
  };
  /** Global bounds or borrowed per-dimension bounds. */
  std::variant<global_type, per_dim_type, per_dim_shared_scale_type> value;

  /** A mutable view converts to the read-only quantizer_view<const T>, as an mdspan does.
   * The result borrows the same vectors. */
  template <typename U>
  operator quantizer_view<U>() const noexcept  // NOLINT(google-explicit-constructor)
    requires(!std::is_const_v<T> && std::is_same_v<U, const T>)
  {
    using const_view_type = quantizer_view<U>;
    if (auto const* range = std::get_if<global_type>(&value)) {
      return {typename const_view_type::global_type{range->min, range->max}};
    }
    if (auto const* shared = std::get_if<per_dim_shared_scale_type>(&value)) {
      return {typename const_view_type::per_dim_shared_scale_type{
        raft::make_const_mdspan(shared->mins), shared->width}};
    }
    auto const& bounds = std::get<per_dim_type>(value);
    return {typename const_view_type::per_dim_type{raft::make_const_mdspan(bounds.mins),
                                                   raft::make_const_mdspan(bounds.maxs)}};
  }
};

/**
 * Owns global bounds or device bounds for each dimension, in double precision.
 * One quantizer applies to half, float and double data.
 * Move-only; copy view() to borrow the parameters.
 */
struct quantizer {
  using view_type       = quantizer_view<double>;
  using const_view_type = quantizer_view<const double>;
  using global_type     = view_type::global_type;
  /** Owning per-dimension bounds. */
  struct per_dim_type {
    raft::device_vector<double, int64_t> mins;
    raft::device_vector<double, int64_t> maxs;
  };
  /** Owning per-dimension lower bounds with one shared width; see
   * view_type::per_dim_shared_scale_type.
   */
  struct per_dim_shared_scale_type {
    raft::device_vector<double, int64_t> mins;
    double width = 0;
  };
  /** Global bounds or owning per-dimension bounds. */
  std::variant<global_type, per_dim_type, per_dim_shared_scale_type> value;
  /** Construct default global bounds. */
  quantizer() : value{global_type{}} {}
  /** Construct from finite global bounds with min <= max. */
  quantizer(double min, double max);
  /** Copy nonempty device bounds of equal length, with finite min <= max. */
  quantizer(raft::resources const& res,
            raft::device_vector_view<const double, int64_t> mins,
            raft::device_vector_view<const double, int64_t> maxs);
  /** Copy nonempty device lower bounds sharing a finite, nonnegative width, with every
   * mins[j] + width finite. */
  quantizer(raft::resources const& res,
            raft::device_vector_view<const double, int64_t> mins,
            double width);

  /** Borrow mutable per-dimension bounds; the owner must outlive stream work using them. */
  [[nodiscard]] auto view() noexcept -> view_type
  {
    if (auto const* range = std::get_if<global_type>(&value)) { return {*range}; }
    if (auto* shared = std::get_if<per_dim_shared_scale_type>(&value)) {
      return {view_type::per_dim_shared_scale_type{shared->mins.view(), shared->width}};
    }
    auto& bounds = std::get<per_dim_type>(value);
    return {view_type::per_dim_type{bounds.mins.view(), bounds.maxs.view()}};
  }
  /** Borrow read-only bounds; the owner must outlive stream work using per-dimension bounds. */
  [[nodiscard]] auto view() const noexcept -> const_view_type
  {
    if (auto const* range = std::get_if<global_type>(&value)) {
      return {const_view_type::global_type{range->min, range->max}};
    }
    if (auto const* shared = std::get_if<per_dim_shared_scale_type>(&value)) {
      return {const_view_type::per_dim_shared_scale_type{shared->mins.view(), shared->width}};
    }
    auto const& bounds = std::get<per_dim_type>(value);
    return {const_view_type::per_dim_type{bounds.mins.view(), bounds.maxs.view()}};
  }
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
 *   cuvs::preprocessing::quantize::scalar::compute_max_error(handle, quantizer.view(), dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 *
 * @return upper bound on the L2 error between a row and its int8 encode/decode result
 */
double compute_max_error(raft::resources const& res,
                         quantizer_view<const double> quantizer,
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
 *   cuvs::preprocessing::quantize::scalar::compute_max_error(handle, quantizer.view(), dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on host
 * @param[in] device_buffer_samples maximum rows staged on device per batch; zero stages the
 * entire input in one batch. See params::device_buffer_samples.
 *
 * @return upper bound on the L2 error between a row and its int8 encode/decode result
 */
double compute_max_error(raft::resources const& res,
                         quantizer_view<const double> quantizer,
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
 *   handle, quantizer.view(), dataset, quantized_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 *
 */
void transform(raft::resources const& res,
               quantizer_view<const double> quantizer,
               raft::device_matrix_view<const double, int64_t> dataset,
               raft::device_matrix_view<int8_t, int64_t> out);

/**
 * @brief Applies quantization transform to given dataset and bounds each row's reconstruction
 * error.
 *
 * row_errors[i] bounds the L2 distance between row i and the decoding of its codes, rounded up as
 * compute_max_error is, and is infinity when that distance is not finite. Use it to bound
 * distances between codes of rows encoded separately, such as queries and a corpus.
 *
 * Usage example:
 * @code{.cpp}
 * auto codes      = raft::make_device_matrix<int8_t, int64_t>(handle, n_queries, dim);
 * auto row_errors = raft::make_device_vector<double, int64_t>(handle, n_queries);
 * cuvs::preprocessing::quantize::scalar::transform(
 *   handle, quantizer.view(), queries, codes.view(), row_errors.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 * @param[out] row_errors one error bound per row, on device
 *
 */
void transform(raft::resources const& res,
               quantizer_view<const double> quantizer,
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
 * cuvs::preprocessing::quantize::scalar::transform(handle, quantizer.view(), dataset,
 * quantized_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer with global parameters
 * @param[in] dataset a row-major matrix view on host
 * @param[out] out a row-major matrix view on host
 *
 */
void transform(raft::resources const& res,
               quantizer_view<const double> quantizer,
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
 *   handle, quantizer.view(), dataset, quantized_dataset.view());
 * auto dataset_revert = raft::make_device_matrix<double, int64_t>(handle, samples, features);
 * cuvs::preprocessing::quantize::scalar::inverse_transform(
 *   handle, quantizer.view(), raft::make_const_mdspan(quantized_dataset.view()),
 *   dataset_revert.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 *
 */
void inverse_transform(raft::resources const& res,
                       quantizer_view<const double> quantizer,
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
 * cuvs::preprocessing::quantize::scalar::transform(handle, quantizer.view(), dataset,
 * quantized_dataset.view()); auto dataset_revert = raft::make_host_matrix<double, int64_t>(samples,
 * features); cuvs::preprocessing::quantize::scalar::inverse_transform(handle, quantizer.view(),
 * raft::make_const_mdspan(quantized_dataset.view()), dataset_revert.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer with global parameters
 * @param[in] dataset a row-major matrix view on host
 * @param[out] out a row-major matrix view on host
 *
 */
void inverse_transform(raft::resources const& res,
                       quantizer_view<const double> quantizer,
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
 *   cuvs::preprocessing::quantize::scalar::compute_max_error(handle, quantizer.view(), dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 *
 * @return upper bound on the L2 error between a row and its int8 encode/decode result
 */
float compute_max_error(raft::resources const& res,
                        quantizer_view<const double> quantizer,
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
 *   cuvs::preprocessing::quantize::scalar::compute_max_error(handle, quantizer.view(), dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on host
 * @param[in] device_buffer_samples maximum rows staged on device per batch; zero stages the
 * entire input in one batch. See params::device_buffer_samples.
 *
 * @return upper bound on the L2 error between a row and its int8 encode/decode result
 */
float compute_max_error(raft::resources const& res,
                        quantizer_view<const double> quantizer,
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
 *   handle, quantizer.view(), dataset, quantized_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 *
 */
void transform(raft::resources const& res,
               quantizer_view<const double> quantizer,
               raft::device_matrix_view<const float, int64_t> dataset,
               raft::device_matrix_view<int8_t, int64_t> out);

/**
 * @brief Applies quantization transform to given dataset and bounds each row's reconstruction
 * error.
 *
 * row_errors[i] bounds the L2 distance between row i and the decoding of its codes, rounded up as
 * compute_max_error is, and is infinity when that distance is nonfinite or outside FP32's range.
 * Use it to bound distances between codes of rows encoded separately, such as queries and a corpus.
 *
 * Usage example:
 * @code{.cpp}
 * auto codes      = raft::make_device_matrix<int8_t, int64_t>(handle, n_queries, dim);
 * auto row_errors = raft::make_device_vector<float, int64_t>(handle, n_queries);
 * cuvs::preprocessing::quantize::scalar::transform(
 *   handle, quantizer.view(), queries, codes.view(), row_errors.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 * @param[out] row_errors one error bound per row, on device
 *
 */
void transform(raft::resources const& res,
               quantizer_view<const double> quantizer,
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
 * cuvs::preprocessing::quantize::scalar::transform(handle, quantizer.view(), dataset,
 * quantized_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer with global parameters
 * @param[in] dataset a row-major matrix view on host
 * @param[out] out a row-major matrix view on host
 *
 */
void transform(raft::resources const& res,
               quantizer_view<const double> quantizer,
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
 *   handle, quantizer.view(), dataset, quantized_dataset.view());
 * auto dataset_revert = raft::make_device_matrix<float, int64_t>(handle, samples, features);
 * cuvs::preprocessing::quantize::scalar::inverse_transform(
 *   handle, quantizer.view(), raft::make_const_mdspan(quantized_dataset.view()),
 *   dataset_revert.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 *
 */
void inverse_transform(raft::resources const& res,
                       quantizer_view<const double> quantizer,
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
 * cuvs::preprocessing::quantize::scalar::transform(handle, quantizer.view(), dataset,
 * quantized_dataset.view()); auto dataset_revert = raft::make_host_matrix<float, int64_t>(samples,
 * features); cuvs::preprocessing::quantize::scalar::inverse_transform(handle, quantizer.view(),
 * raft::make_const_mdspan(quantized_dataset.view()), dataset_revert.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer with global parameters
 * @param[in] dataset a row-major matrix view on host
 * @param[out] out a row-major matrix view on host
 *
 */
void inverse_transform(raft::resources const& res,
                       quantizer_view<const double> quantizer,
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
 *   cuvs::preprocessing::quantize::scalar::compute_max_error(handle, quantizer.view(), dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 *
 * @return upper bound on the L2 error between a row and its int8 encode/decode result
 */
float compute_max_error(raft::resources const& res,
                        quantizer_view<const double> quantizer,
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
 *   cuvs::preprocessing::quantize::scalar::compute_max_error(handle, quantizer.view(), dataset);
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on host
 * @param[in] device_buffer_samples maximum rows staged on device per batch; zero stages the
 * entire input in one batch. See params::device_buffer_samples.
 *
 * @return upper bound on the L2 error between a row and its int8 encode/decode result
 */
float compute_max_error(raft::resources const& res,
                        quantizer_view<const double> quantizer,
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
 *   handle, quantizer.view(), dataset, quantized_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 *
 */
void transform(raft::resources const& res,
               quantizer_view<const double> quantizer,
               raft::device_matrix_view<const half, int64_t> dataset,
               raft::device_matrix_view<int8_t, int64_t> out);

/**
 * @brief Applies quantization transform to given dataset and bounds each row's reconstruction
 * error.
 *
 * row_errors[i] bounds the L2 distance between row i and the decoding of its codes, rounded up as
 * compute_max_error is, and is infinity when that distance is nonfinite or outside FP32's range.
 * Use it to bound distances between codes of rows encoded separately, such as queries and a corpus.
 *
 * Usage example:
 * @code{.cpp}
 * auto codes      = raft::make_device_matrix<int8_t, int64_t>(handle, n_queries, dim);
 * auto row_errors = raft::make_device_vector<float, int64_t>(handle, n_queries);
 * cuvs::preprocessing::quantize::scalar::transform(
 *   handle, quantizer.view(), queries, codes.view(), row_errors.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 * @param[out] row_errors one error bound per row, on device
 *
 */
void transform(raft::resources const& res,
               quantizer_view<const double> quantizer,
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
 * cuvs::preprocessing::quantize::scalar::transform(handle, quantizer.view(), dataset,
 * quantized_dataset.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer with global parameters
 * @param[in] dataset a row-major matrix view on host
 * @param[out] out a row-major matrix view on host
 *
 */
void transform(raft::resources const& res,
               quantizer_view<const double> quantizer,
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
 *   handle, quantizer.view(), dataset, quantized_dataset.view());
 * auto dataset_revert = raft::make_device_matrix<half, int64_t>(handle, samples, features);
 * cuvs::preprocessing::quantize::scalar::inverse_transform(
 *   handle, quantizer.view(), raft::make_const_mdspan(quantized_dataset.view()),
 *   dataset_revert.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer
 * @param[in] dataset a row-major matrix view on device
 * @param[out] out a row-major matrix view on device
 *
 */
void inverse_transform(raft::resources const& res,
                       quantizer_view<const double> quantizer,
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
 * cuvs::preprocessing::quantize::scalar::transform(handle, quantizer.view(), dataset,
 * quantized_dataset.view()); auto dataset_revert = raft::make_host_matrix<half, int64_t>(samples,
 * features); cuvs::preprocessing::quantize::scalar::inverse_transform(handle, quantizer.view(),
 * raft::make_const_mdspan(quantized_dataset.view()), dataset_revert.view());
 * @endcode
 *
 * @param[in] res raft resource
 * @param[in] quantizer read-only view of a scalar quantizer with global parameters
 * @param[in] dataset a row-major matrix view on host
 * @param[out] out a row-major matrix view on host
 *
 */
void inverse_transform(raft::resources const& res,
                       quantizer_view<const double> quantizer,
                       raft::host_matrix_view<const int8_t, int64_t> dataset,
                       raft::host_matrix_view<half, int64_t> out);

/** @} */  // end of group scalar

}  // namespace scalar
}  // namespace quantize
}  // namespace preprocessing
}  // namespace CUVS_EXPORT cuvs
