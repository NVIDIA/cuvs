/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../neighbors/detail/ann_utils.cuh"

#include <cuvs/preprocessing/quantize/scalar.hpp>
#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/reduce.cuh>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <raft/matrix/sample_rows.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>
#include <type_traits>
#include <vector>

#include <cub/device/device_merge_sort.cuh>
#include <cuda/std/limits>

namespace cuvs::preprocessing::quantize::scalar::detail {

template <class T>
_RAFT_HOST_DEVICE bool fp_lt(const T& a, const T& b)
{
  return a < b;
}

template <>
_RAFT_HOST_DEVICE bool fp_lt(const half& a, const half& b)
{
  return static_cast<float>(a) < static_cast<float>(b);
}

template <class T>
struct fp_lt_op {
  _RAFT_HOST_DEVICE bool operator()(const T& a, const T& b) const { return fp_lt(a, b); }
};

// Bounds are validated before they are stored in a quantizer or used by a transform.
inline quantizer::global_type checked_bounds(double min, double max)
{
  RAFT_EXPECTS(std::isfinite(min) && std::isfinite(max) && min <= max,
               "Bounds must be finite with min <= max");
  return {min, max};
}

template <typename T, typename QuantI>
struct quantize_op {
  // Codes are relative to the exact lower bound; a midpoint in double could round onto a bound.
  double lower;
  double scale;

  // Per-dimension transforms build this for each element on device, from validated bounds.
  RAFT_INLINE_FUNCTION quantize_op(double lo, double hi) : quantize_op(lo, hi, hi - lo) {}

  // A shared width gives every dimension the same scale, which the difference of each
  // dimension's rounded bounds might not.
  RAFT_INLINE_FUNCTION quantize_op(double lo, double hi, double width) : lower{lo}, scale{0}
  {
    if (width == 0) { return; }
    constexpr double q_min = std::numeric_limits<QuantI>::min();
    constexpr double q_max = std::numeric_limits<QuantI>::max();
    // Divide the endpoints separately if subtracting them would overflow.
    scale =
      fmax(isfinite(width) ? width / (q_max - q_min) : hi / (q_max - q_min) - lo / (q_max - q_min),
           std::numeric_limits<double>::denorm_min());
  }

  explicit quantize_op(quantizer_view<const double>::global_type bounds)
    : quantize_op(bounds.min, bounds.max)
  {
    checked_bounds(bounds.min, bounds.max);
  }

  constexpr RAFT_INLINE_FUNCTION QuantI operator()(const T& x) const
  {
    constexpr double q_min = std::numeric_limits<QuantI>::min();
    constexpr double q_max = std::numeric_limits<QuantI>::max();
    if (scale == 0) { return static_cast<QuantI>(static_cast<double>(x) <= lower ? q_min : q_max); }
    // Divide the terms separately if subtracting them would overflow.
    double const value = static_cast<double>(x);
    double const diff  = value - lower;
    double const code  = (isfinite(diff) ? diff / scale : value / scale - lower / scale) + q_min;
    return static_cast<QuantI>(lround(fmin(fmax(code, q_min), q_max)));
  }

  constexpr RAFT_INLINE_FUNCTION T operator()(const QuantI& x) const
  {
    constexpr double q_min = std::numeric_limits<QuantI>::min();
    double const value     = fma(scale, static_cast<double>(x) - q_min, lower);
    double const limit     = static_cast<double>(cuda::std::numeric_limits<T>::max());
    return static_cast<T>(fmin(fmax(value, -limit), limit));
  }
};

// The mapping of dimension j: global bounds map every dimension alike.
template <typename T, typename QuantI>
RAFT_INLINE_FUNCTION auto dim_op(quantize_op<T, QuantI> const& op, int64_t)
  -> quantize_op<T, QuantI>
{
  return op;
}

template <typename T, typename QuantI>
RAFT_INLINE_FUNCTION auto dim_op(quantizer_view<const double>::per_dim_type const& bounds,
                                 int64_t j) -> quantize_op<T, QuantI>
{
  return {bounds.mins.data_handle()[j], bounds.maxs.data_handle()[j]};
}

template <typename T, typename QuantI>
RAFT_INLINE_FUNCTION auto dim_op(
  quantizer_view<const double>::per_dim_shared_scale_type const& bounds, int64_t j)
  -> quantize_op<T, QuantI>
{
  double const lo = bounds.mins.data_handle()[j];
  return {lo, lo + bounds.width, bounds.width};
}

// The number of dimensions per-dimension bounds describe, or -1 if their vectors disagree.
inline int64_t bounds_dim(quantizer_view<const double>::per_dim_type const& bounds)
{
  return bounds.mins.extent(0) == bounds.maxs.extent(0) ? bounds.mins.extent(0) : -1;
}

inline int64_t bounds_dim(quantizer_view<const double>::per_dim_shared_scale_type const& bounds)
{
  return bounds.mins.extent(0);
}

template <typename T, typename QuantI, typename Op>
RAFT_INLINE_FUNCTION double reconstruction_error(T x, int64_t j, Op op)
{
  double const value   = static_cast<double>(x);
  auto const quantize  = dim_op<T, QuantI>(op, j);
  double const decoded = static_cast<double>(quantize(quantize(x)));
  return isfinite(value) && isfinite(decoded) ? fabs(value - decoded)
                                              : cuda::std::numeric_limits<double>::infinity();
}

RAFT_INLINE_FUNCTION double round_error_up(double error)
{
  // Apply a conservative margin, then round upwards.
  auto const bound = error * (1.0 + 1e-6);
  return error > 0 ? nextafter(bound, cuda::std::numeric_limits<double>::infinity()) : bound;
}

struct round_error_up_op {
  RAFT_INLINE_FUNCTION double operator()(double error) const { return round_error_up(error); }
};

// errors[i] = final_op(L2 reconstruction error of row i), accumulated without overflow.
template <typename T, typename QuantI, typename Op, typename FinalOp = raft::identity_op>
void reconstruction_errors(raft::resources const& res,
                           raft::device_matrix_view<const T, int64_t> dataset,
                           Op op,
                           raft::device_vector_view<double, int64_t> errors,
                           FinalOp final_op = {})
{
  raft::linalg::reduce<raft::Apply::ALONG_ROWS>(
    res,
    dataset,
    errors,
    0.0,
    false,
    [op] __device__(T x, int64_t j) { return reconstruction_error<T, QuantI>(x, j, op); },
    [] __device__(double a, double b) { return hypot(a, b); },
    final_op);
}

template <typename T, typename IdxT = int64_t, typename accessor>
std::tuple<T, T> quantile_min_max(
  raft::resources const& res,
  raft::mdspan<const T, raft::matrix_extent<IdxT>, raft::row_major, accessor> dataset,
  double quantile)
{
  // settings for quantile approximation
  constexpr size_t max_num_samples = 1000000;
  constexpr int seed               = 137;

  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();

  // select subsample
  raft::random::RngState rng(seed);
  size_t n_rows        = dataset.extent(0);
  size_t dim           = dataset.extent(1);
  size_t n_sample_rows = std::min<size_t>(std::ceil(max_num_samples / dim), n_rows);

  // select subsample rows (this returns device data for both device and host input)
  auto subset = raft::matrix::sample_rows(res, rng, dataset, (IdxT)n_sample_rows);

  // quantile / sort element-wise and pick for now
  auto subset_size = static_cast<int64_t>(n_sample_rows * dim);

  // Sort through CUB rather than thrust so that the sort workspace is queried and allocated
  // explicitly: thrust::sort takes its temporary storage from the thrust policy, which the
  // dry-run tracker would not see once the sort itself is skipped.
  size_t sort_ws_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceMergeSort::SortKeys(
    nullptr, sort_ws_bytes, subset.data_handle(), subset_size, fp_lt_op<T>{}, stream));
  auto sort_ws = raft::make_device_vector<char, int64_t>(res, sort_ws_bytes);
  if (!raft::resource::get_dry_run_flag(res)) {
    RAFT_CUDA_TRY(cub::DeviceMergeSort::SortKeys(sort_ws.data_handle(),
                                                 sort_ws_bytes,
                                                 subset.data_handle(),
                                                 subset_size,
                                                 fp_lt_op<T>{},
                                                 stream));
  }

  double half_quantile_pos = (0.5 + 0.5 * quantile) * subset_size;
  int pos_max              = std::ceil(half_quantile_pos) - 1;
  int pos_min              = subset_size - pos_max - 1;

  // The copies below do not run in dry-run mode, so these placeholders are what the caller
  // receives; they keep quantize_op's scale and offset finite.
  T minmax_h[2] = {T(0), T(1)};
  raft::copy(res,
             raft::make_host_scalar_view(&minmax_h[0]),
             raft::make_device_scalar_view(subset.data_handle() + pos_min));
  raft::copy(res,
             raft::make_host_scalar_view(&minmax_h[1]),
             raft::make_device_scalar_view(subset.data_handle() + pos_max));
  raft::resource::sync_stream(res);
  return {minmax_h[0], minmax_h[1]};
}

inline quantizer::per_dim_type checked_bounds(raft::resources const& res,
                                              raft::device_vector<double, int64_t>&& minima,
                                              raft::device_vector<double, int64_t>&& maxima)
{
  auto const dim      = minima.extent(0);
  auto invalid        = raft::make_device_vector<int, int64_t>(res, 1);
  auto const* max_ptr = maxima.data_handle();
  raft::linalg::reduce<raft::Apply::ALONG_ROWS>(
    res,
    raft::make_device_matrix_view<const double, int64_t>(minima.data_handle(), 1, dim),
    invalid.view(),
    0,
    false,
    [max_ptr] __device__(double lo, int64_t j) {
      double const hi = max_ptr[j];
      return static_cast<int>(!isfinite(lo) || !isfinite(hi) || lo > hi);
    },
    raft::max_op{});
  int invalid_bounds = 0;
  raft::copy(res,
             raft::make_host_scalar_view(&invalid_bounds),
             raft::make_device_scalar_view(invalid.data_handle()));
  raft::resource::sync_stream(res);
  RAFT_EXPECTS(invalid_bounds == 0, "Bounds must be finite with min <= max");
  return {std::move(minima), std::move(maxima)};
}

inline quantizer::per_dim_shared_scale_type checked_bounds(
  raft::resources const& res, raft::device_vector<double, int64_t>&& minima, double width)
{
  RAFT_EXPECTS(std::isfinite(width) && width >= 0, "The shared width must be finite and >= 0");
  // Validate each dimension's bounds as per-dimension bounds.
  auto maxima = raft::make_device_vector<double, int64_t>(res, minima.extent(0));
  raft::linalg::map(
    res,
    maxima.view(),
    [width] __device__(double lo) { return lo + width; },
    raft::make_const_mdspan(minima.view()));
  return {checked_bounds(res, std::move(minima), std::move(maxima)).mins, width};
}

// Widen every dimension's bounds around their midpoint to the widest dimension's width.
inline quantizer::per_dim_shared_scale_type shared_width(raft::resources const& res,
                                                         quantizer::per_dim_type&& bounds)
{
  auto const dim      = bounds.mins.extent(0);
  auto widest         = raft::make_device_vector<double, int64_t>(res, 1);
  auto const* max_ptr = bounds.maxs.data_handle();
  raft::linalg::reduce<raft::Apply::ALONG_ROWS>(
    res,
    raft::make_device_matrix_view<const double, int64_t>(bounds.mins.data_handle(), 1, dim),
    widest.view(),
    0.0,
    false,
    [max_ptr] __device__(double lo, int64_t j) { return max_ptr[j] - lo; },
    raft::max_op{});
  double width = 0;
  raft::copy(
    res, raft::make_host_scalar_view(&width), raft::make_device_scalar_view(widest.data_handle()));
  raft::resource::sync_stream(res);
  RAFT_EXPECTS(std::isfinite(width), "The widest dimension's range must be finite");
  raft::linalg::map(
    res,
    bounds.mins.view(),
    // Widen from the lower bound, which the widest dimension keeps exactly.
    [width] __device__(double lo, double hi) { return lo - (width - (hi - lo)) * 0.5; },
    raft::make_const_mdspan(bounds.mins.view()),
    raft::make_const_mdspan(bounds.maxs.view()));
  return checked_bounds(res, std::move(bounds.mins), width);
}

// Call f with what the device transforms apply: a quantize_op for global bounds, or per-dimension
// bounds after checking that they describe dim dimensions.
template <typename T, typename QuantI, typename F>
void with_bounds(quantizer_view<const double> quantizer, int64_t dim, F&& f)
{
  std::visit(
    [&](auto const& bounds) {
      using bounds_type = std::decay_t<decltype(bounds)>;
      if constexpr (std::is_same_v<bounds_type, quantizer_view<const double>::global_type>) {
        f(quantize_op<T, QuantI>{bounds});
      } else {
        RAFT_EXPECTS(dim > 0 && dim == bounds_dim(bounds),
                     "Input width must match the nonempty bound vectors");
        f(bounds);
      }
    },
    quantizer.value);
}

// Encoding and decoding share the traversal; the input type selects the operator overload.
template <typename T, typename QuantI, typename Op, typename InT, typename OutT>
void apply_op(raft::resources const& res,
              Op op,
              raft::device_matrix_view<const InT, int64_t> dataset,
              raft::device_matrix_view<OutT, int64_t> out)
{
  auto const dim = dataset.extent(1);
  RAFT_EXPECTS(dataset.extent(0) == out.extent(0) && dim == out.extent(1),
               "Input and output shapes must match");
  if constexpr (std::is_same_v<Op, quantize_op<T, QuantI>>) {
    raft::linalg::map(res, out, op, dataset);
  } else {
    auto const* input = dataset.data_handle();
    raft::linalg::map_offset(res, out, [input, op, dim] __device__(int64_t i) {
      return dim_op<T, QuantI>(op, i % dim)(input[i]);
    });
  }
}

template <typename T, typename QuantI, typename InT, typename OutT>
void apply_quantizer(raft::resources const& res,
                     quantizer_view<const double> quantizer,
                     raft::device_matrix_view<const InT, int64_t> dataset,
                     raft::device_matrix_view<OutT, int64_t> out)
{
  with_bounds<T, QuantI>(
    quantizer, dataset.extent(1), [&](auto op) { apply_op<T, QuantI>(res, op, dataset, out); });
}

// Encode a device dataset and bound each row's reconstruction error, rounded up as max_error is.
template <typename T, typename QuantI>
void transform_with_errors(raft::resources const& res,
                           quantizer_view<const double> quantizer,
                           raft::device_matrix_view<const T, int64_t> dataset,
                           raft::device_matrix_view<QuantI, int64_t> out,
                           raft::device_vector_view<double, int64_t> row_errors)
{
  RAFT_EXPECTS(row_errors.extent(0) == dataset.extent(0), "row_errors must have one entry per row");
  with_bounds<T, QuantI>(quantizer, dataset.extent(1), [&](auto op) {
    apply_op<T, QuantI>(res, op, dataset, out);
    reconstruction_errors<T, QuantI>(res, dataset, op, row_errors, round_error_up_op{});
  });
}

template <typename T, typename QuantI, typename InT, typename OutT>
void apply_quantizer(raft::resources const& res,
                     quantizer_view<const double> quantizer,
                     raft::host_matrix_view<const InT, int64_t> dataset,
                     raft::host_matrix_view<OutT, int64_t> out)
{
  RAFT_EXPECTS(std::holds_alternative<quantizer_view<const double>::global_type>(quantizer.value),
               "Host quantization requires global parameters");
  auto const& range = std::get<quantizer_view<const double>::global_type>(quantizer.value);
  auto main_op      = quantize_op<T, QuantI>{range};
  size_t n_elements = dataset.extent(0) * dataset.extent(1);

  // In dry-run mode the views may be unbacked or alias the shared probe buffer.
  if (raft::resource::get_dry_run_flag(res)) { return; }

#pragma omp parallel for
  for (size_t i = 0; i < n_elements; ++i) {
    out.data_handle()[i] = main_op(dataset.data_handle()[i]);
  }
}

// Host input is staged in batches of at most device_buffer_samples rows; device input is one batch.
template <typename T, typename Accessor>
int64_t staged_rows(
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> dataset,
  int64_t device_buffer_samples)
{
  auto const rows = dataset.extent(0);
  if constexpr (raft::is_device_mdspan_v<decltype(dataset)>) {
    return rows;
  } else {
    RAFT_EXPECTS(device_buffer_samples >= 0, "device_buffer_samples must be nonnegative");
    return device_buffer_samples == 0 ? rows : std::min(rows, device_buffer_samples);
  }
}

// One pass over the dataset: consume(batch, row_offset) receives each device batch in order.
template <typename T, typename Accessor, typename Consume>
void for_each_batch(
  raft::resources const& res,
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> dataset,
  int64_t batch_rows,
  Consume&& consume)
{
  namespace utils              = cuvs::spatial::knn::detail::utils;
  auto const dim               = dataset.extent(1);
  auto [copy_stream, prefetch] = utils::get_prefetch_stream(res);
  utils::batch_load_iterator batches(res,
                                     dataset,
                                     batch_rows,
                                     copy_stream,
                                     raft::resource::get_large_workspace_resource_ref(res),
                                     prefetch);
  if (raft::resource::get_dry_run_flag(res)) {
    // Account for the largest batch's workspace without submitting copies.
    consume(raft::make_device_matrix_view<const T, int64_t>(nullptr, batch_rows, dim), int64_t{0});
    return;
  }
  batches.prefetch_next_batch();
  for (auto const& batch : batches) {
    consume(raft::make_device_matrix_view<const T, int64_t>(batch.data(), batch.size(), dim),
            static_cast<int64_t>(batch.offset()));
    batches.prefetch_next_batch();
  }
  // The last batch's kernels must finish before its staging buffer is released.
  if (batches.does_copy()) { raft::resource::sync_stream(res); }
}

// Measure the maximum reconstruction error over every row of a host or device dataset.
// Dataset construction also encodes into the optional output during the same pass, and may skip
// the measurement.
template <typename T, typename QuantI = int8_t, typename Accessor>
auto max_error(
  raft::resources const& res,
  quantizer_view<const double> view,
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> dataset,
  int64_t device_buffer_samples,
  bool measure                                                 = true,
  std::optional<raft::device_matrix_view<QuantI, int64_t>> out = std::nullopt) -> double
{
  auto const dim = dataset.extent(1);
  RAFT_EXPECTS(dataset.extent(0) > 0 && dim > 0 && dataset.data_handle() != nullptr,
               "Dataset must have nonempty rows and dimensions");
  auto const batch_rows = staged_rows(dataset, device_buffer_samples);
  auto errors           = raft::make_device_vector<double, int64_t>(res, measure ? batch_rows : 0);
  auto maximum          = raft::make_device_vector<double, int64_t>(res, 1);
  with_bounds<T, QuantI>(view, dim, [&](auto op) {
    for_each_batch(res, dataset, batch_rows, [&](auto input, int64_t offset) {
      if (measure) {
        auto batch_errors =
          raft::make_device_vector_view<double, int64_t>(errors.data_handle(), input.extent(0));
        reconstruction_errors<T, QuantI>(res, input, op, batch_errors);
        raft::linalg::reduce<raft::Apply::ALONG_ROWS>(
          res,
          raft::make_device_matrix_view<const double, int64_t>(
            batch_errors.data_handle(), 1, batch_errors.size()),
          maximum.view(),
          0.0,
          offset != 0,
          raft::identity_op{},
          raft::max_op{});
      }
      if (out) {
        auto batch_codes = raft::make_device_matrix_view<QuantI, int64_t>(
          out->data_handle() + offset * dim, input.extent(0), dim);
        apply_op<T, QuantI>(res, op, input, batch_codes);
      }
    });
  });
  double error = std::numeric_limits<double>::infinity();
  if (measure) {
    raft::copy(res,
               raft::make_host_scalar_view(&error),
               raft::make_device_scalar_view(maximum.data_handle()));
    raft::resource::sync_stream(res);
  }
  return round_error_up(error);
}

// Host and device inputs share the same batch processing.
template <typename T, typename Accessor>
quantizer train(
  raft::resources const& res,
  params params,
  raft::mdspan<const T, raft::matrix_extent<int64_t>, raft::row_major, Accessor> dataset)
{
  auto const rows = dataset.extent(0);
  auto const dim  = dataset.extent(1);
  RAFT_EXPECTS(rows > 0 && dim > 0 && dataset.data_handle() != nullptr,
               "Training requires nonempty rows and dimensions");
  RAFT_EXPECTS(params.quantile > 0.f && params.quantile <= 1.f, "Quantile must be within (0, 1]");
  constexpr bool data_on_device = raft::is_device_mdspan_v<decltype(dataset)>;
  auto const batch_rows         = staged_rows(dataset, params.device_buffer_samples);

  quantizer result;
  if (params.range == quantization_mode::GLOBAL) {
    auto [min, max] = quantile_min_max(res, dataset, params.quantile);
    result.value    = checked_bounds(static_cast<double>(min), static_cast<double>(max));
  } else {
    auto minima = raft::make_device_vector<T, int64_t>(res, dim);
    auto maxima = raft::make_device_vector<T, int64_t>(res, dim);
    if (params.quantile == 1.f) {
      for_each_batch(res, dataset, batch_rows, [&](auto input, int64_t offset) {
        raft::linalg::reduce<raft::Apply::ALONG_COLUMNS>(
          res,
          input,
          minima.view(),
          static_cast<T>(std::numeric_limits<float>::infinity()),
          offset != 0,
          raft::identity_op{},
          raft::min_op{});
        raft::linalg::reduce<raft::Apply::ALONG_COLUMNS>(
          res,
          input,
          maxima.view(),
          static_cast<T>(-std::numeric_limits<float>::infinity()),
          offset != 0,
          raft::identity_op{},
          raft::max_op{});
      });
    } else if constexpr (data_on_device) {
      auto column            = raft::make_device_vector<T, int64_t>(res, rows);
      auto stream            = raft::resource::get_cuda_stream(res).get();
      size_t workspace_bytes = 0;
      RAFT_CUDA_TRY(cub::DeviceMergeSort::SortKeys(
        nullptr, workspace_bytes, column.data_handle(), rows, fp_lt_op<T>{}, stream));
      auto workspace    = raft::make_device_vector<char, int64_t>(res, workspace_bytes);
      auto const upper  = static_cast<int64_t>(std::ceil((0.5 + 0.5 * params.quantile) * rows)) - 1;
      auto const lower  = rows - upper - 1;
      auto const* input = dataset.data_handle();
      for (int64_t j = 0; j < dim; ++j) {
        raft::linalg::map_offset(
          res, column.view(), [input, dim, j] __device__(int64_t i) { return input[i * dim + j]; });
        if (!raft::resource::get_dry_run_flag(res)) {
          RAFT_CUDA_TRY(cub::DeviceMergeSort::SortKeys(workspace.data_handle(),
                                                       workspace_bytes,
                                                       column.data_handle(),
                                                       rows,
                                                       fp_lt_op<T>{},
                                                       stream));
        }
        raft::copy(res,
                   raft::make_device_scalar_view(minima.data_handle() + j),
                   raft::make_device_scalar_view(column.data_handle() + lower));
        raft::copy(res,
                   raft::make_device_scalar_view(maxima.data_handle() + j),
                   raft::make_device_scalar_view(column.data_handle() + upper));
      }
    } else {
      // Select over the complete column, not independently fitted batch quantiles.
      std::vector<T> mins(dim, T{0}), maxs(dim, T{0});
      if (!raft::resource::get_dry_run_flag(res)) {
        std::vector<T> column(rows);
        auto const upper =
          static_cast<int64_t>(std::ceil((0.5 + 0.5 * params.quantile) * rows)) - 1;
        auto const lower = rows - upper - 1;
        for (int64_t j = 0; j < dim; ++j) {
          for (int64_t i = 0; i < rows; ++i) {
            column[i] = dataset(i, j);
          }
          std::nth_element(column.begin(), column.begin() + upper, column.end(), fp_lt_op<T>{});
          maxs[j] = column[upper];
          std::nth_element(
            column.begin(), column.begin() + lower, column.begin() + upper + 1, fp_lt_op<T>{});
          mins[j] = column[lower];
        }
      }
      raft::copy(
        res, minima.view(), raft::make_host_vector_view<const T, int64_t>(mins.data(), dim));
      raft::copy(
        res, maxima.view(), raft::make_host_vector_view<const T, int64_t>(maxs.data(), dim));
      raft::resource::sync_stream(res);
    }
    // Bounds are selected in the data type, which converts exactly to double.
    auto to_double = [&](raft::device_vector<T, int64_t> const& bounds) {
      auto converted = raft::make_device_vector<double, int64_t>(res, dim);
      raft::linalg::map(
        res, converted.view(), raft::cast_op<double>{}, raft::make_const_mdspan(bounds.view()));
      return converted;
    };
    auto bounds = checked_bounds(res, to_double(minima), to_double(maxima));
    if (params.range == quantization_mode::PER_DIM_SHARED_SCALE) {
      result.value = shared_width(res, std::move(bounds));
    } else {
      result.value = std::move(bounds);
    }
  }
  return result;
}

}  // namespace cuvs::preprocessing::quantize::scalar::detail
