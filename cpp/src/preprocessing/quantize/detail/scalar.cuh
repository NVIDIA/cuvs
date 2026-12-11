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
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/reduce.cuh>
#include <raft/matrix/sample_rows.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cuda_dev_essentials.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <raft/util/reduction.cuh>
#include <raft/util/vectorized.cuh>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_segmented_radix_sort.cuh>
#include <cuda/std/cmath>
#include <cuda/std/limits>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

namespace cuvs::preprocessing::quantize::scalar::detail {

template <class T>
struct fp_lt_op {
  RAFT_INLINE_FUNCTION bool operator()(const T& a, const T& b) const
  {
    if constexpr (std::is_same_v<T, half>) {
      return static_cast<float>(a) < static_cast<float>(b);
    } else {
      return a < b;
    }
  }
};

inline void validate_global_bounds(double min, double max)
{
  RAFT_EXPECTS(std::isfinite(min) && std::isfinite(max) && min <= max,
               "Bounds must be finite with min <= max");
}

// ComputeT is FP32 for half and float inputs, unless the bounds require FP64.
template <typename T,
          typename QuantI,
          typename ComputeT = std::conditional_t<std::is_same_v<T, double>, double, float>>
struct quantize_op {
  using compute_type = ComputeT;
  // Codes are relative to the exact lower bound; a midpoint could round onto a bound.
  compute_type lower;
  compute_type scale;
  compute_type inverse;

  RAFT_INLINE_FUNCTION quantize_op(double lo, double hi) : quantize_op(lo, hi, hi - lo) {}

  // A shared width gives every dimension the same scale, which the difference of each
  // dimension's rounded bounds might not.
  RAFT_INLINE_FUNCTION quantize_op(double lo, double hi, double width)
    : lower{static_cast<compute_type>(lo)}, scale{0}, inverse{0}
  {
    if (width == 0) { return; }
    constexpr double q_min = std::numeric_limits<QuantI>::min();
    constexpr double q_max = std::numeric_limits<QuantI>::max();
    // Divide the endpoints separately if subtracting them would overflow.
    double const derived_scale =
      isfinite(width) ? width / (q_max - q_min) : hi / (q_max - q_min) - lo / (q_max - q_min);
    // A positive scale stays positive and finite in the compute type.
    scale   = cuda::std::fmin(cuda::std::fmax(static_cast<compute_type>(derived_scale),
                                            cuda::std::numeric_limits<compute_type>::denorm_min()),
                            cuda::std::numeric_limits<compute_type>::max());
    inverse = compute_type{1} / scale;
  }

  explicit quantize_op(quantizer_view<const double>::global_type bounds)
    : quantize_op(bounds.min, bounds.max)
  {
    validate_global_bounds(bounds.min, bounds.max);
  }

  struct derived {};
  RAFT_INLINE_FUNCTION quantize_op(derived,
                                   compute_type lower_bound,
                                   compute_type derived_scale,
                                   compute_type derived_inverse)
    : lower{lower_bound}, scale{derived_scale}, inverse{derived_inverse}
  {
  }

  // If the subtraction overflows, the quotient must already be outside the code range.
  RAFT_INLINE_FUNCTION bool fast_for_all() const
  {
    return has_fast_inverse() && scale <= cuda::std::numeric_limits<compute_type>::max() / 256;
  }

  // The launcher can skip the checks when fast_for_all() holds.
  template <bool kChecked = true>
  constexpr RAFT_INLINE_FUNCTION QuantI encode(const T& x) const
  {
    auto const value = static_cast<compute_type>(x);
    if constexpr (kChecked) {
      if (scale == 0) {
        return value <= lower ? std::numeric_limits<QuantI>::min()
                              : std::numeric_limits<QuantI>::max();
      }
    }

    auto const diff = value - lower;
    if constexpr (kChecked) {
      bool const finite_diff = cuda::std::isfinite(diff);
      if (!has_fast_inverse() || (!finite_diff && cuda::std::isfinite(value))) {
        // Divide the endpoints separately when subtraction overflows.
        return clamp_code(finite_diff ? diff / scale : value / scale - lower / scale);
      }
    }

    auto const estimate = diff * inverse;
    // Correct the reciprocal-multiply estimate before rounding to a code.
    return clamp_code(cuda::std::isfinite(estimate)
                        ? cuda::std::fma(cuda::std::fma(-estimate, scale, diff), inverse, estimate)
                        : estimate);
  }

  constexpr RAFT_INLINE_FUNCTION QuantI operator()(const T& x) const { return encode(x); }

  constexpr RAFT_INLINE_FUNCTION T operator()(const QuantI& x) const
  {
    constexpr auto q_min = static_cast<compute_type>(std::numeric_limits<QuantI>::min());
    auto const value     = cuda::std::fma(scale, static_cast<compute_type>(x) - q_min, lower);
    auto const limit     = static_cast<compute_type>(cuda::std::numeric_limits<T>::max());
    return static_cast<T>(cuda::std::fmin(cuda::std::fmax(value, -limit), limit));
  }

 private:
  RAFT_INLINE_FUNCTION bool has_fast_inverse() const
  {
    return scale > 0 && cuda::std::isnormal(inverse);
  }

  // The code of a quotient (x - lower) / scale.
  static RAFT_INLINE_FUNCTION QuantI clamp_code(compute_type quotient)
  {
    constexpr auto q_min = static_cast<compute_type>(std::numeric_limits<QuantI>::min());
    constexpr auto q_max = static_cast<compute_type>(std::numeric_limits<QuantI>::max());
    return static_cast<QuantI>(
      cuda::std::round(cuda::std::fmin(cuda::std::fmax(quotient + q_min, q_min), q_max)));
  }
};

template <typename Op>
struct fast_encode_op {
  Op op;
  template <typename T>
  RAFT_INLINE_FUNCTION auto operator()(const T& x) const
  {
    return op.template encode<false>(x);
  }
};

template <typename T, typename QuantI, typename ComputeT>
struct global_ops {
  using op_type = quantize_op<T, QuantI, ComputeT>;
  op_type op;
  RAFT_INLINE_FUNCTION auto operator()(int64_t) const -> op_type { return op; }
  [[nodiscard]] bool fast_for_all() const { return op.fast_for_all(); }
};

template <typename T, typename QuantI, typename ComputeT>
struct shared_scale_ops {
  using op_type = quantize_op<T, QuantI, ComputeT>;
  ComputeT const* lower;
  ComputeT scale;
  ComputeT inverse;
  RAFT_INLINE_FUNCTION auto operator()(int64_t j) const -> op_type
  {
    return {typename op_type::derived{}, lower[j], scale, inverse};
  }
  [[nodiscard]] bool fast_for_all() const
  {
    return op_type{typename op_type::derived{}, 0, scale, inverse}.fast_for_all();
  }
};

// Per-dimension bounds map dimension j with params[j], params[dim + j] and params[2 dim + j]: its
// lower bound, scale and inverse in the compute type.
template <typename T, typename QuantI, typename ComputeT>
struct per_dim_ops {
  using op_type = quantize_op<T, QuantI, ComputeT>;
  ComputeT const* params;
  int64_t dim;
  RAFT_INLINE_FUNCTION auto operator()(int64_t j) const -> op_type
  {
    return {typename op_type::derived{}, params[j], params[dim + j], params[2 * dim + j]};
  }
  [[nodiscard]] bool fast_for_all() const { return false; }
};

template <typename T, typename QuantI, typename ComputeT>
auto per_dim_params(raft::resources const& res,
                    quantizer_view<const double>::per_dim_type const& bounds)
  -> raft::device_vector<ComputeT, int64_t>
{
  auto const dim = bounds.mins.extent(0);
  auto params    = raft::make_device_vector<ComputeT, int64_t>(res, 3 * dim);
  auto const* lo = bounds.mins.data_handle();
  auto const* hi = bounds.maxs.data_handle();
  raft::linalg::map_offset(res, params.view(), [lo, hi, dim] __device__(int64_t i) {
    auto const op = quantize_op<T, QuantI, ComputeT>{lo[i % dim], hi[i % dim]};
    return i < dim ? op.lower : i < 2 * dim ? op.scale : op.inverse;
  });
  return params;
}

template <typename ComputeT>
auto shared_scale_lowers(raft::resources const& res,
                         quantizer_view<const double>::per_dim_shared_scale_type const& bounds)
  -> raft::device_vector<ComputeT, int64_t>
{
  auto lowers = raft::make_device_vector<ComputeT, int64_t>(res, bounds.mins.extent(0));
  raft::linalg::map(res, lowers.view(), raft::cast_op<ComputeT>{}, bounds.mins);
  return lowers;
}

template <typename ResultT, typename MapOp>
ResultT max_over_dimensions(raft::resources const& res,
                            raft::device_vector_view<const double, int64_t> lower,
                            ResultT init,
                            MapOp map)
{
  auto maximum = raft::make_device_vector<ResultT, int64_t>(res, 1);
  raft::linalg::reduce<raft::Apply::ALONG_ROWS>(
    res,
    raft::make_device_matrix_view<const double, int64_t>(lower.data_handle(), 1, lower.extent(0)),
    maximum.view(),
    init,
    false,
    map,
    raft::max_op{});
  auto result = init;
  raft::copy(res,
             raft::make_host_scalar_view(&result),
             raft::make_device_scalar_view(maximum.data_handle()));
  raft::resource::sync_stream(res);
  return result;
}

// Upper is either a view of the upper bounds or the shared width.
template <typename Upper>
bool bounds_fit_float(raft::resources const& res,
                      raft::device_vector_view<const double, int64_t> lows,
                      Upper upper)
{
  if (raft::resource::get_dry_run_flag(res)) { return true; }
  auto const too_wide = max_over_dimensions(res, lows, 0, [upper] __device__(double lo, int64_t j) {
    double hi;
    if constexpr (std::is_same_v<Upper, double>) {
      hi = lo + upper;
    } else {
      hi = upper(j);
    }
    constexpr auto limit = cuda::std::numeric_limits<float>::max();
    return static_cast<int>(cuda::std::fabs(lo) > limit || cuda::std::fabs(hi) > limit);
  });
  return too_wide == 0;
}

template <typename T>
__device__ T fma_up(T a, T b, T c)
{
  if constexpr (std::is_same_v<T, float>) {
    return __fmaf_ru(a, b, c);
  } else {
    return __fma_ru(a, b, c);
  }
}

struct add_up {
  template <typename T>
  __device__ T operator()(T a, T b) const
  {
    return fma_up(T{1}, a, b);
  }
};

template <typename T, typename QuantI, typename C>
__device__ reconstruction_error_t<T> element_error(T x, QuantI code, quantize_op<T, QuantI, C> op)
{
  using error_t = reconstruction_error_t<T>;
  auto value    = static_cast<C>(x);
  if (!cuda::std::isfinite(value)) { return cuda::std::numeric_limits<error_t>::infinity(); }
  auto lower       = op.lower;
  auto step        = static_cast<C>(code) - static_cast<C>(std::numeric_limits<QuantI>::min());
  auto diff        = value - lower;
  bool const halve = !cuda::std::isfinite(diff);
  if (halve) {
    // A subtraction that overflows has two large operands; halving them is exact.
    value *= C{0.5};
    lower *= C{0.5};
    step *= C{0.5};
    diff = value - lower;
  }
  // Recover the part of value - lower that rounded away (FastTwoSum).
  auto const tail = cuda::std::fabs(value) >= cuda::std::fabs(lower) ? (value - diff) - lower
                                                                     : value - (diff + lower);
  // Bound both signs of the residual so the absolute error cannot be underestimated.
  auto const pos = add_up{}(fma_up(-op.scale, step, diff), tail);
  auto const neg = add_up{}(fma_up(op.scale, step, -diff), -tail);
  auto error     = cuda::std::fmax(pos, neg);
  if (halve) { error = add_up{}(error, error); }
  if constexpr (std::is_same_v<error_t, float> && std::is_same_v<C, double>) {
    return __double2float_ru(error);
  } else {
    return error;
  }
}

template <typename ErrorT>
RAFT_INLINE_FUNCTION ErrorT round_error_up(ErrorT error)
{
  auto const bound = error * static_cast<ErrorT>(1.0 + 1e-6);
  return error > 0 ? cuda::std::nextafter(bound, cuda::std::numeric_limits<ErrorT>::infinity())
                   : bound;
}

struct round_error_up_op {
  template <typename ErrorT>
  RAFT_INLINE_FUNCTION ErrorT operator()(ErrorT error) const
  {
    return round_error_up(error);
  }
};

// Recompute rows marked NaN using hypot to avoid squaring extreme residuals.
template <typename T, typename Ops, typename FinalOp>
RAFT_KERNEL recompute_row_errors_kernel(raft::device_matrix_view<const T, int64_t> dataset,
                                        Ops ops,
                                        reconstruction_error_t<T>* errors,
                                        FinalOp final_op)
{
  using error_t      = reconstruction_error_t<T>;
  constexpr auto inf = cuda::std::numeric_limits<error_t>::infinity();
  auto const dim     = dataset.extent(1);
  for (auto row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       row < dataset.extent(0);
       row += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    if (!cuda::std::isnan(errors[row])) { continue; }
    T const* x    = dataset.data_handle() + row * dim;
    error_t error = 0;
    for (int64_t j = 0; j < dim; ++j) {
      auto const op = ops(j);
      auto const e  = element_error(x[j], op(x[j]), op);
      if (error == 0) {
        error = e;
      } else if (e > 0) {
        // Allow two ulps for CUDA hypot and avoid accumulating downward rounding.
        auto const norm = cuda::std::hypot(error, e);
        error           = cuda::std::nextafter(cuda::std::nextafter(norm, inf), inf);
      }
    }
    errors[row] = final_op(error);
  }
}

// One warp per row, optionally computing the L2 reconstruction error alongside the codes.
// NaN marks rows whose sum of squares overflowed or is subnormal.
template <bool kErrors,
          bool kChecked,
          int kVecLen,
          typename T,
          typename QuantI,
          typename Ops,
          typename FinalOp>
RAFT_KERNEL encode_rows_kernel(raft::device_matrix_view<const T, int64_t> dataset,
                               Ops ops,
                               QuantI* out,
                               reconstruction_error_t<T>* errors,
                               FinalOp final_op)
{
  using error_t              = reconstruction_error_t<T>;
  using limits               = cuda::std::numeric_limits<error_t>;
  auto const warps_per_block = static_cast<int64_t>(blockDim.x / raft::WarpSize);
  auto const lane            = static_cast<int64_t>(threadIdx.x % raft::WarpSize);
  auto const rows            = dataset.extent(0);
  auto const dim             = dataset.extent(1);
  for (auto row = static_cast<int64_t>(blockIdx.x) * warps_per_block + threadIdx.x / raft::WarpSize;
       row < rows;
       row += static_cast<int64_t>(gridDim.x) * warps_per_block) {
    T const* x  = dataset.data_handle() + row * dim;
    error_t sum = 0;
    for (int64_t j = lane * kVecLen; j < dim; j += raft::WarpSize * kVecLen) {
      raft::TxN_t<T, kVecLen> values;
      raft::TxN_t<QuantI, kVecLen> codes;
      values.load(x, j);
#pragma unroll
      for (int k = 0; k < kVecLen; ++k) {
        auto const op     = ops(j + k);
        auto const value  = values.val.data[k];
        auto const code   = op.template encode<kChecked>(value);
        codes.val.data[k] = code;
        if constexpr (kErrors) {
          auto const e = element_error(value, code, op);
          sum          = fma_up(e, e, sum);
        }
      }
      if (out != nullptr) { codes.store(out + row * dim, j); }
    }
    if constexpr (kErrors) {
      sum = raft::warpReduce(sum, add_up{});
      if (lane == 0) {
        if (sum != 0 && !cuda::std::isnormal(sum)) {
          errors[row] = limits::quiet_NaN();
        } else if constexpr (std::is_same_v<error_t, float>) {
          errors[row] = final_op(__fsqrt_ru(sum));
        } else {
          errors[row] = final_op(__dsqrt_ru(sum));
        }
      }
    }
  }
}

template <bool kErrors, typename T, typename QuantI, typename Ops, typename FinalOp>
void launch_encode_rows(raft::resources const& res,
                        raft::device_matrix_view<const T, int64_t> dataset,
                        Ops ops,
                        QuantI* out,
                        reconstruction_error_t<T>* errors,
                        FinalOp final_op)
{
  if (dataset.extent(0) == 0 || raft::resource::get_dry_run_flag(res)) { return; }
  constexpr int64_t block_size    = 256;
  constexpr int64_t rows_per_cta  = block_size / raft::WarpSize;
  constexpr int64_t max_grid_size = 65535;
  auto const grid_size =
    std::min(raft::div_rounding_up_safe(dataset.extent(0), rows_per_cta), max_grid_size);
  auto const stream = raft::resource::get_cuda_stream(res).get();
  // 16-byte loads when every row starts aligned for them and the codes can be stored alike.
  constexpr int vec_len = 16 / sizeof(T);
  auto const aligned    = [](void const* p, size_t bytes) {
    return reinterpret_cast<uintptr_t>(p) % bytes == 0;
  };
  bool const vectorized = dataset.extent(1) % vec_len == 0 &&
                          aligned(dataset.data_handle(), vec_len * sizeof(T)) &&
                          (out == nullptr || aligned(out, vec_len * sizeof(QuantI)));
  auto launch = [&](auto checked, auto vec) {
    encode_rows_kernel<kErrors, decltype(checked)::value, decltype(vec)::value, T, QuantI>
      <<<grid_size, block_size, 0, stream>>>(dataset, ops, out, errors, final_op);
  };
  using vector_width = std::integral_constant<int, vec_len>;
  using scalar_width = std::integral_constant<int, 1>;
  if (ops.fast_for_all()) {
    vectorized ? launch(std::false_type{}, vector_width{})
               : launch(std::false_type{}, scalar_width{});
  } else {
    vectorized ? launch(std::true_type{}, vector_width{})
               : launch(std::true_type{}, scalar_width{});
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  if constexpr (kErrors) {
    auto const scan_grid_size =
      std::min(raft::div_rounding_up_safe(dataset.extent(0), block_size), max_grid_size);
    recompute_row_errors_kernel<<<scan_grid_size, block_size, 0, stream>>>(
      dataset, ops, errors, final_op);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

template <typename T, typename IdxT = int64_t, typename accessor>
std::tuple<T, T> quantile_min_max(
  raft::resources const& res,
  raft::mdspan<const T, raft::matrix_extent<IdxT>, raft::row_major, accessor> dataset,
  float quantile)
{
  constexpr size_t max_num_samples = 1000000;
  constexpr int seed               = 137;

  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();

  raft::random::RngState rng(seed);
  size_t n_rows        = dataset.extent(0);
  size_t dim           = dataset.extent(1);
  size_t n_sample_rows = std::min<size_t>(std::ceil(max_num_samples / dim), n_rows);

  auto subset      = raft::matrix::sample_rows(res, rng, dataset, static_cast<IdxT>(n_sample_rows));
  auto subset_size = static_cast<int64_t>(n_sample_rows * dim);

  // Allocate CUB workspace even in dry-run mode.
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

template <typename UpperBound>
void validate_dim_bounds(raft::resources const& res,
                         raft::device_vector_view<const double, int64_t> lower,
                         UpperBound upper)
{
  auto const invalid = max_over_dimensions(res, lower, 0, [upper] __device__(double lo, int64_t j) {
    auto const hi = upper(lo, j);
    return static_cast<int>(!cuda::std::isfinite(lo) || !cuda::std::isfinite(hi) || lo > hi);
  });
  RAFT_EXPECTS(invalid == 0, "Bounds must be finite with min <= max");
}

inline quantizer::per_dim_type checked_bounds(raft::resources const& res,
                                              raft::device_vector<double, int64_t>&& minima,
                                              raft::device_vector<double, int64_t>&& maxima)
{
  validate_dim_bounds(res,
                      minima.view(),
                      [hi = maxima.data_handle()] __device__(double, int64_t j) { return hi[j]; });
  return {std::move(minima), std::move(maxima)};
}

inline quantizer::per_dim_shared_scale_type checked_bounds(
  raft::resources const& res, raft::device_vector<double, int64_t>&& minima, double width)
{
  RAFT_EXPECTS(std::isfinite(width) && width >= 0, "The shared width must be finite and >= 0");
  validate_dim_bounds(
    res, minima.view(), [width] __device__(double lo, int64_t) { return lo + width; });
  return {std::move(minima), width};
}

// Widen every dimension's bounds around their midpoint to the widest dimension's width.
inline quantizer::per_dim_shared_scale_type shared_width(raft::resources const& res,
                                                         quantizer::per_dim_type&& bounds)
{
  auto const width = max_over_dimensions(
    res,
    bounds.mins.view(),
    0.0,
    [hi = bounds.maxs.data_handle()] __device__(double lo, int64_t j) { return hi[j] - lo; });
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

template <typename T, typename QuantI, typename F>
void with_global_op(quantizer_view<const double>::global_type range, F&& f)
{
  if constexpr (!std::is_same_v<T, double>) {
    constexpr double limit = std::numeric_limits<float>::max();
    if (std::abs(range.min) <= limit && std::abs(range.max) <= limit) {
      f(quantize_op<T, QuantI, float>{range});
      return;
    }
  }
  f(quantize_op<T, QuantI, double>{range});
}

// Derive transform parameters once and keep them alive while f submits its work.
template <typename T, typename QuantI, typename F>
void with_ops(raft::resources const& res,
              quantizer_view<const double> quantizer,
              int64_t dim,
              F&& f)
{
  using view_type         = quantizer_view<const double>;
  auto const with_compute = [&](auto lower, auto upper, auto&& g) {
    if constexpr (!std::is_same_v<T, double>) {
      if (bounds_fit_float(res, lower, upper)) {
        g(float{});
        return;
      }
    }
    g(double{});
  };
  if (auto const* range = std::get_if<view_type::global_type>(&quantizer.value)) {
    with_global_op<T, QuantI>(
      *range, [&](auto op) { f(global_ops<T, QuantI, typename decltype(op)::compute_type>{op}); });
  } else if (auto const* shared =
               std::get_if<view_type::per_dim_shared_scale_type>(&quantizer.value)) {
    RAFT_EXPECTS(dim > 0 && dim == shared->mins.extent(0),
                 "Input width must match the nonempty bound vectors");
    with_compute(shared->mins, shared->width, [&](auto c) {
      using compute_t   = decltype(c);
      auto const op     = quantize_op<T, QuantI, compute_t>{0.0, shared->width, shared->width};
      auto const lowers = shared_scale_lowers<compute_t>(res, *shared);
      f(shared_scale_ops<T, QuantI, compute_t>{lowers.data_handle(), op.scale, op.inverse});
    });
  } else {
    auto const& bounds = std::get<view_type::per_dim_type>(quantizer.value);
    RAFT_EXPECTS(dim > 0 && dim == bounds.mins.extent(0) && dim == bounds.maxs.extent(0),
                 "Input width must match the nonempty bound vectors");
    with_compute(bounds.mins, bounds.maxs, [&](auto c) {
      using compute_t   = decltype(c);
      auto const params = per_dim_params<T, QuantI, compute_t>(res, bounds);
      f(per_dim_ops<T, QuantI, compute_t>{params.data_handle(), dim});
    });
  }
}

template <typename Ops>
inline constexpr bool is_global_ops_v = false;
template <typename T, typename QuantI, typename ComputeT>
inline constexpr bool is_global_ops_v<global_ops<T, QuantI, ComputeT>> = true;

// Encoding and decoding share the traversal; the input type selects the operator overload.
template <typename T, typename QuantI, typename Ops, typename InT, typename OutT>
void apply_op(raft::resources const& res,
              Ops ops,
              raft::device_matrix_view<const InT, int64_t> dataset,
              raft::device_matrix_view<OutT, int64_t> out)
{
  auto const dim = dataset.extent(1);
  RAFT_EXPECTS(dataset.extent(0) == out.extent(0) && dim == out.extent(1),
               "Input and output shapes must match");
  constexpr bool encoding = std::is_same_v<InT, T> && std::is_same_v<OutT, QuantI>;
  if constexpr (is_global_ops_v<Ops>) {
    if constexpr (encoding) {
      if (ops.fast_for_all()) {
        raft::linalg::map(res, out, fast_encode_op{ops.op}, dataset);
        return;
      }
    }
    raft::linalg::map(res, out, ops.op, dataset);
  } else if constexpr (encoding) {
    // Rows keep each dimension's mapping in the same lanes, which an elementwise map does not.
    launch_encode_rows<false>(res, dataset, ops, out.data_handle(), nullptr, raft::identity_op{});
  } else {
    auto const* input = dataset.data_handle();
    raft::linalg::map_offset(
      res, out, [input, ops, dim] __device__(int64_t i) { return ops(i % dim)(input[i]); });
  }
}

template <typename T, typename QuantI, typename InT, typename OutT>
void apply_quantizer(raft::resources const& res,
                     quantizer_view<const double> quantizer,
                     raft::device_matrix_view<const InT, int64_t> dataset,
                     raft::device_matrix_view<OutT, int64_t> out)
{
  with_ops<T, QuantI>(res, quantizer, dataset.extent(1), [&](auto ops) {
    apply_op<T, QuantI>(res, ops, dataset, out);
  });
}

// Encode a device dataset and bound each row's reconstruction error, rounded up as max_error is,
// in one pass.
template <typename T, typename QuantI>
void transform_with_errors(raft::resources const& res,
                           quantizer_view<const double> quantizer,
                           raft::device_matrix_view<const T, int64_t> dataset,
                           raft::device_matrix_view<QuantI, int64_t> out,
                           raft::device_vector_view<reconstruction_error_t<T>, int64_t> row_errors)
{
  RAFT_EXPECTS(dataset.extent(0) == out.extent(0) && dataset.extent(1) == out.extent(1),
               "Input and output shapes must match");
  RAFT_EXPECTS(row_errors.extent(0) == dataset.extent(0), "row_errors must have one entry per row");
  with_ops<T, QuantI>(res, quantizer, dataset.extent(1), [&](auto ops) {
    launch_encode_rows<true>(
      res, dataset, ops, out.data_handle(), row_errors.data_handle(), round_error_up_op{});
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
  size_t n_elements = dataset.extent(0) * dataset.extent(1);

  // In dry-run mode the views may be unbacked or alias the shared probe buffer.
  if (raft::resource::get_dry_run_flag(res)) { return; }

  with_global_op<T, QuantI>(range, [&](auto main_op) {
#pragma omp parallel for
    for (size_t i = 0; i < n_elements; ++i) {
      out.data_handle()[i] = main_op(dataset.data_handle()[i]);
    }
  });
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
  std::optional<raft::device_matrix_view<QuantI, int64_t>> out = std::nullopt)
  -> reconstruction_error_t<T>
{
  using error_t  = reconstruction_error_t<T>;
  auto const dim = dataset.extent(1);
  RAFT_EXPECTS(dataset.extent(0) > 0 && dim > 0 && dataset.data_handle() != nullptr,
               "Dataset must have nonempty rows and dimensions");
  auto const batch_rows = staged_rows(dataset, device_buffer_samples);
  auto errors           = raft::make_device_vector<error_t, int64_t>(res, measure ? batch_rows : 0);
  auto maximum          = raft::make_device_vector<error_t, int64_t>(res, measure ? 1 : 0);
  with_ops<T, QuantI>(res, view, dim, [&](auto ops) {
    for_each_batch(res, dataset, batch_rows, [&](auto input, int64_t offset) {
      auto* const codes = out ? out->data_handle() + offset * dim : nullptr;
      if (measure) {
        launch_encode_rows<true>(res, input, ops, codes, errors.data_handle(), raft::identity_op{});
        raft::linalg::reduce<raft::Apply::ALONG_ROWS>(
          res,
          raft::make_device_matrix_view<const error_t, int64_t>(
            errors.data_handle(), 1, input.extent(0)),
          maximum.view(),
          error_t{0},
          offset != 0,
          raft::identity_op{},
          raft::max_op{});
      } else if (out) {
        apply_op<T, QuantI>(
          res,
          ops,
          input,
          raft::make_device_matrix_view<QuantI, int64_t>(codes, input.extent(0), dim));
      }
    });
  });
  auto error = std::numeric_limits<error_t>::infinity();
  if (measure) {
    raft::copy(res,
               raft::make_host_scalar_view(&error),
               raft::make_device_scalar_view(maximum.data_handle()));
    raft::resource::sync_stream(res);
  }
  return round_error_up(error);
}

// The index of a per-dimension quantile's upper bound in a sorted column of `rows` values. It
// stays at or above the median, so the lower bound's index, rows - upper - 1, never exceeds it.
inline int64_t quantile_upper(float quantile, int64_t rows)
{
  return std::max(static_cast<int64_t>(std::ceil((0.5 + 0.5 * quantile) * rows)) - 1, rows / 2);
}

constexpr int kQuantileGroup = 32;

template <typename T>
__global__ void gather_quantile_columns(
  T const* input, int64_t rows, int64_t dim, int64_t first, int count, T* columns)
{
  // Transpose a tile so that both the row-major reads and the column-major writes coalesce.
  __shared__ T tile[kQuantileGroup][kQuantileGroup + 1];
  auto const row_base = int64_t{blockIdx.x} * kQuantileGroup;
  auto const x        = static_cast<int>(threadIdx.x);
  auto const y        = static_cast<int>(threadIdx.y);
  for (int i = y; i < kQuantileGroup; i += blockDim.y) {
    if (row_base + i < rows && x < count) { tile[i][x] = input[(row_base + i) * dim + first + x]; }
  }
  __syncthreads();
  for (int i = y; i < kQuantileGroup; i += blockDim.y) {
    if (row_base + x < rows && i < count) { columns[i * rows + row_base + x] = tile[x][i]; }
  }
}

template <typename T>
__global__ void store_quantile_bounds(
  T const* sorted, int64_t rows, int count, int64_t upper, T* mins, T* maxs)
{
  auto const col = static_cast<int>(threadIdx.x);
  if (col < count) {
    mins[col] = sorted[col * rows + (rows - upper - 1)];
    maxs[col] = sorted[col * rows + upper];
  }
}

template <typename T>
bool try_segmented_quantiles(raft::resources const& res,
                             raft::device_matrix_view<const T, int64_t> dataset,
                             int64_t upper,
                             T* mins,
                             T* maxs)
{
  auto const rows = dataset.extent(0);
  auto const dim  = dataset.extent(1);
  // CUB uses 32-bit segment sizes. Small groups underfill the GPU on long columns.
  if (dim < kQuantileGroup || rows < 2 || rows > std::numeric_limits<int>::max()) { return false; }

  auto const stream = raft::resource::get_cuda_stream(res);
  auto const starts =
    thrust::make_transform_iterator(thrust::make_counting_iterator(int64_t{0}),
                                    [rows] __host__ __device__(int64_t col) { return col * rows; });
  auto sort = [&](void* scratch, size_t& bytes, cub::DoubleBuffer<T>& keys, int count) {
    RAFT_CUDA_TRY(cub::DeviceSegmentedRadixSort::SortKeys(scratch,
                                                          bytes,
                                                          keys,
                                                          rows * count,
                                                          count,
                                                          starts,
                                                          starts + 1,
                                                          0,
                                                          sizeof(T) * 8,
                                                          stream.get()));
  };

  auto const group_items = rows * kQuantileGroup;
  auto const key_bytes   = 2 * group_items * sizeof(T);
  size_t scratch_bytes   = 0;
  cub::DoubleBuffer<T> query_keys(nullptr, nullptr);
  sort(nullptr, scratch_bytes, query_keys, kQuantileGroup);
  scratch_bytes     = std::max(size_t{1}, scratch_bytes);
  auto const budget = raft::resource::get_workspace_free_bytes(res);
  if (key_bytes > budget || scratch_bytes > budget - key_bytes) { return false; }

  auto mr = raft::resource::get_workspace_resource_ref(res);
  rmm::device_buffer keys, scratch;
  try {
    keys    = rmm::device_buffer(key_bytes, stream, mr);
    scratch = rmm::device_buffer(scratch_bytes, stream, mr);
  } catch (rmm::bad_alloc const&) {
    // The upstream allocator can run out of memory even within the workspace limit.
    return false;
  }
  if (raft::resource::get_dry_run_flag(res)) { return true; }

  auto* columns    = static_cast<T*>(keys.data());
  auto const tiles = raft::div_rounding_up_safe(rows, int64_t{kQuantileGroup});
  for (int64_t first = 0; first < dim; first += kQuantileGroup) {
    auto const count = static_cast<int>(std::min<int64_t>(kQuantileGroup, dim - first));
    gather_quantile_columns<<<tiles, dim3(kQuantileGroup, 8), 0, stream.get()>>>(
      dataset.data_handle(), rows, dim, first, count, columns);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    cub::DoubleBuffer<T> group(columns, columns + group_items);
    auto bytes = scratch.size();
    sort(scratch.data(), bytes, group, count);
    store_quantile_bounds<<<1, kQuantileGroup, 0, stream.get()>>>(
      group.Current(), rows, count, upper, mins + first, maxs + first);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  return true;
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
    result          = quantizer{static_cast<double>(min), static_cast<double>(max)};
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
      auto const upper = quantile_upper(params.quantile, rows);
      if (!try_segmented_quantiles<T>(
            res, dataset, upper, minima.data_handle(), maxima.data_handle())) {
        auto column            = raft::make_device_vector<T, int64_t>(res, rows);
        auto stream            = raft::resource::get_cuda_stream(res).get();
        size_t workspace_bytes = 0;
        RAFT_CUDA_TRY(cub::DeviceMergeSort::SortKeys(
          nullptr, workspace_bytes, column.data_handle(), rows, fp_lt_op<T>{}, stream));
        auto workspace    = raft::make_device_vector<char, int64_t>(res, workspace_bytes);
        auto const lower  = rows - upper - 1;
        auto const* input = dataset.data_handle();
        for (int64_t j = 0; j < dim; ++j) {
          raft::linalg::map_offset(res, column.view(), [input, dim, j] __device__(int64_t i) {
            return input[i * dim + j];
          });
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
      }
    } else {
      // Select over the complete column, not independently fitted batch quantiles.
      std::vector<T> mins(dim, T{0}), maxs(dim, T{0});
      if (!raft::resource::get_dry_run_flag(res)) {
        std::vector<T> column(rows);
        auto const upper = quantile_upper(params.quantile, rows);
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
