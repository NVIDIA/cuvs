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
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/reduce.cuh>
#include <raft/util/cuda_dev_essentials.cuh>
#include <raft/util/integer_utils.hpp>
#include <raft/util/reduction.cuh>
#include <raft/util/vectorized.cuh>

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
#include <cuda/std/cmath>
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

// Elements are mapped in the data's precision: double for double data, float otherwise.
template <typename T>
using data_compute_t = std::conditional_t<std::is_same_v<T, double>, double, float>;

// The affine mapping between data of type T and codes of type QuantI, applied in ComputeT. Data
// whose bounds the data's own precision cannot hold maps in double instead (see with_ops).
template <typename T, typename QuantI, typename ComputeT = data_compute_t<T>>
struct quantize_op {
  // The scale is derived in double, so ranges wider than the compute type still map.
  using compute_type = ComputeT;
  // Codes are relative to the exact lower bound; a midpoint could round onto a bound.
  compute_type lower;
  compute_type scale;
  // 1 / scale, which replaces the division per element (infinite for the smallest scales).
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
    checked_bounds(bounds.min, bounds.max);
  }

  // A mapping whose parameters were derived once, rather than for every element.
  struct derived {};
  RAFT_INLINE_FUNCTION quantize_op(derived,
                                   compute_type lower_bound,
                                   compute_type derived_scale,
                                   compute_type derived_inverse)
    : lower{lower_bound}, scale{derived_scale}, inverse{derived_inverse}
  {
  }

  // Whether encode_fast(x) is the code of every x: the scale is positive with a normal inverse,
  // and a difference from the lower bound that overflows lies past a code bound either way.
  RAFT_INLINE_FUNCTION bool fast_for_all() const
  {
    return scale > 0 && cuda::std::isnormal(inverse) &&
           scale <= cuda::std::numeric_limits<compute_type>::max() / 256;
  }

  // Whether encode_fast(x) is x's code.
  RAFT_INLINE_FUNCTION bool is_fast(const T& x) const
  {
    auto const value = static_cast<compute_type>(x);
    return scale > 0 && cuda::std::isnormal(inverse) &&
           (cuda::std::isfinite(value - lower) || !cuda::std::isfinite(value));
  }

  // x's code, when is_fast(x), by multiplying with the inverse scale. Kernels keep the division
  // other values need out of their loops, whose speed it would otherwise halve.
  RAFT_INLINE_FUNCTION QuantI encode_fast(const T& x) const
  {
    auto const diff     = static_cast<compute_type>(x) - lower;
    auto const estimate = diff * inverse;
    // One correction step makes a finite product the rounded quotient diff / scale.
    return clamp_code(cuda::std::isfinite(estimate)
                        ? cuda::std::fma(cuda::std::fma(-estimate, scale, diff), inverse, estimate)
                        : estimate);
  }

  constexpr RAFT_INLINE_FUNCTION QuantI operator()(const T& x) const
  {
    constexpr auto q_min = static_cast<compute_type>(std::numeric_limits<QuantI>::min());
    constexpr auto q_max = static_cast<compute_type>(std::numeric_limits<QuantI>::max());
    auto const value     = static_cast<compute_type>(x);
    if (scale == 0) { return static_cast<QuantI>(value <= lower ? q_min : q_max); }
    if (is_fast(x)) { return encode_fast(x); }
    // Divide the terms separately if subtracting them would overflow.
    auto const diff = value - lower;
    return clamp_code(cuda::std::isfinite(diff) ? diff / scale : value / scale - lower / scale);
  }

  constexpr RAFT_INLINE_FUNCTION T operator()(const QuantI& x) const
  {
    constexpr auto q_min = static_cast<compute_type>(std::numeric_limits<QuantI>::min());
    auto const value     = cuda::std::fma(scale, static_cast<compute_type>(x) - q_min, lower);
    auto const limit     = static_cast<compute_type>(cuda::std::numeric_limits<T>::max());
    return static_cast<T>(cuda::std::fmin(cuda::std::fmax(value, -limit), limit));
  }

 private:
  // The code of a quotient (x - lower) / scale.
  static RAFT_INLINE_FUNCTION QuantI clamp_code(compute_type quotient)
  {
    constexpr auto q_min = static_cast<compute_type>(std::numeric_limits<QuantI>::min());
    constexpr auto q_max = static_cast<compute_type>(std::numeric_limits<QuantI>::max());
    return static_cast<QuantI>(
      cuda::std::round(cuda::std::fmin(cuda::std::fmax(quotient + q_min, q_min), q_max)));
  }
};

// Encoding with encode_fast, for bounds whose fast_for_all() holds.
template <typename T, typename QuantI, typename ComputeT>
struct fast_encode_op {
  quantize_op<T, QuantI, ComputeT> op;
  RAFT_INLINE_FUNCTION QuantI operator()(const T& x) const { return op.encode_fast(x); }
};

// The mapping of dimension j. Global bounds map every dimension alike.
template <typename T, typename QuantI, typename ComputeT>
struct same_op {
  using op_type = quantize_op<T, QuantI, ComputeT>;
  op_type op;
  RAFT_INLINE_FUNCTION auto operator()(int64_t) const -> op_type { return op; }
  // Whether encode_fast codes every value of every dimension.
  [[nodiscard]] bool fast_for_all() const { return op.fast_for_all(); }
};

// Shared-scale bounds map each dimension from its lower bound, in the compute type, with the one
// scale and inverse.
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
  // Whether encode_fast codes every value of every dimension, which only the scale decides.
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
  // Dimensions may differ, so each element is coded exactly.
  [[nodiscard]] bool fast_for_all() const { return false; }
};

// The parameters per_dim_ops reads, derived once per call.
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

// The lower bounds shared_scale_ops reads, in the compute type.
template <typename ComputeT>
auto shared_scale_lowers(raft::resources const& res,
                         quantizer_view<const double>::per_dim_shared_scale_type const& bounds)
  -> raft::device_vector<ComputeT, int64_t>
{
  auto lowers = raft::make_device_vector<ComputeT, int64_t>(res, bounds.mins.extent(0));
  raft::linalg::map(res, lowers.view(), raft::cast_op<ComputeT>{}, bounds.mins);
  return lowers;
}

// Whether float holds every bound: dimension j's are lows[j] and lows[j] + width, or highs[j].
inline bool bounds_fit_float(raft::resources const& res,
                             raft::device_vector_view<const double, int64_t> lows,
                             double const* highs,
                             double width)
{
  if (raft::resource::get_dry_run_flag(res)) { return true; }
  auto misfit = raft::make_device_vector<int, int64_t>(res, 1);
  raft::linalg::reduce<raft::Apply::ALONG_ROWS>(
    res,
    raft::make_device_matrix_view<const double, int64_t>(lows.data_handle(), 1, lows.extent(0)),
    misfit.view(),
    0,
    false,
    [highs, width] __device__(double lo, int64_t j) {
      double const hi    = highs != nullptr ? highs[j] : lo + width;
      double const limit = cuda::std::numeric_limits<float>::max();
      return static_cast<int>(fabs(lo) > limit || fabs(hi) > limit);
    },
    raft::max_op{});
  int misfit_host = 0;
  raft::copy(res,
             raft::make_host_scalar_view(&misfit_host),
             raft::make_device_scalar_view(misfit.data_handle()));
  raft::resource::sync_stream(res);
  return misfit_host == 0;
}

template <typename T>
RAFT_INLINE_FUNCTION reconstruction_error_t<T> element_error(T x, T decoded)
{
  using error_t    = reconstruction_error_t<T>;
  auto const value = static_cast<error_t>(x);
  auto const back  = static_cast<error_t>(decoded);
  return isfinite(value) && isfinite(back) ? cuda::std::fabs(value - back)
                                           : cuda::std::numeric_limits<error_t>::infinity();
}

template <typename ErrorT>
RAFT_INLINE_FUNCTION ErrorT round_error_up(ErrorT error)
{
  // Apply a conservative margin, then round upwards.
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

// The rows encode_rows_kernel marked NaN: their L2 reconstruction errors, accumulated
// with hypot, through final_op. One thread checks each row, so the scan reads the errors once; the
// rare marked rows are summed by that thread. A separate kernel keeps this path from costing the
// encoding loop registers.
template <typename T, typename QuantI, typename Ops, typename FinalOp>
RAFT_KERNEL exact_row_errors_kernel(raft::device_matrix_view<const T, int64_t> dataset,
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
    if (!isnan(errors[row])) { continue; }
    T const* x    = dataset.data_handle() + row * dim;
    error_t error = 0;
    for (int64_t j = 0; j < dim; ++j) {
      auto const op = ops(j);
      auto const e  = element_error(x[j], op(op(x[j])));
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

// One warp per row, in one pass: the row's codes to `out` when it is given and, with kErrors, its
// L2 reconstruction error through final_op to errors[row]. Each lane takes kVecLen consecutive
// elements at a time, which the host chose to divide the width and suit the alignment. Without
// kChecked every code comes from encode_fast, which the host found exact for every value
// (fast_for_all); with it, each element is coded exactly. Errors are summed as squares in the
// error type with a margin for its rounding. A row whose sum overflowed, or is too small to hold
// tiny errors faithfully while not all of them are zero, is marked NaN for exact_row_errors_kernel.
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
  using error_t                = reconstruction_error_t<T>;
  using limits                 = cuda::std::numeric_limits<error_t>;
  constexpr auto unit_roundoff = limits::epsilon() / error_t{2};
  auto const warps_per_block   = static_cast<int64_t>(blockDim.x / raft::WarpSize);
  auto const lane              = static_cast<int64_t>(threadIdx.x % raft::WarpSize);
  auto const rows              = dataset.extent(0);
  auto const dim               = dataset.extent(1);
  // Errors whose squares underflow add at most dim * min to a sum at least this large: within a
  // relative epsilon of it.
  auto const faithful_sum = static_cast<error_t>(dim) * (limits::min() / limits::epsilon());
  // Each element's error, every addition on its path to the root of the sum, the root, and the
  // underflowed squares each round once.
  auto const margin =
    error_t{1} +
    static_cast<error_t>(raft::div_rounding_up_safe<int64_t>(dim, raft::WarpSize) + 12) *
      unit_roundoff;
  for (auto row = static_cast<int64_t>(blockIdx.x) * warps_per_block + threadIdx.x / raft::WarpSize;
       row < rows;
       row += static_cast<int64_t>(gridDim.x) * warps_per_block) {
    T const* x    = dataset.data_handle() + row * dim;
    error_t sum   = 0;
    error_t total = 0;
    for (int64_t j = lane * kVecLen; j < dim; j += raft::WarpSize * kVecLen) {
      raft::TxN_t<T, kVecLen> values;
      raft::TxN_t<QuantI, kVecLen> codes;
      values.load(x, j);
#pragma unroll
      for (int k = 0; k < kVecLen; ++k) {
        auto const op     = ops(j + k);
        auto const value  = values.val.data[k];
        auto const code   = kChecked ? op(value) : op.encode_fast(value);
        codes.val.data[k] = code;
        if constexpr (kErrors) {
          auto const e =
            cuda::std::fabs(static_cast<error_t>(value) - static_cast<error_t>(op(code)));
          sum = cuda::std::fma(e, e, sum);
          total += e;
        }
      }
      if (out != nullptr) { codes.store(out + row * dim, j); }
    }
    if constexpr (kErrors) {
      sum   = raft::warpReduce(sum);
      total = raft::warpReduce(total);
      if (lane == 0) {
        errors[row] = !cuda::std::isfinite(sum) || (sum < faithful_sum && total > 0)
                        ? limits::quiet_NaN()
                        : final_op(cuda::std::sqrt(sum) * margin);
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
  constexpr int64_t block_size   = 256;
  constexpr int64_t rows_per_cta = block_size / raft::WarpSize;
  // Warps stride over the rows, which beats one row per warp for narrow rows.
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
    exact_row_errors_kernel<T, QuantI>
      <<<scan_grid_size, block_size, 0, stream>>>(dataset, ops, errors, final_op);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

// Encode a device dataset into `out` (when given) and bound each row's reconstruction error.
template <typename T, typename QuantI, typename Ops, typename FinalOp = raft::identity_op>
void encode_rows(raft::resources const& res,
                 raft::device_matrix_view<const T, int64_t> dataset,
                 Ops ops,
                 QuantI* out,
                 raft::device_vector_view<reconstruction_error_t<T>, int64_t> errors,
                 FinalOp final_op = {})
{
  RAFT_EXPECTS(errors.extent(0) == dataset.extent(0), "Errors must have one entry per row");
  launch_encode_rows<true>(res, dataset, ops, out, errors.data_handle(), final_op);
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

// Call f with the quantize_op of global bounds: in the data's precision, or in double for half
// and float data whose bounds float cannot hold.
template <typename T, typename QuantI, typename F>
void with_global_op(quantizer_view<const double>::global_type range, F&& f)
{
  auto const limit = static_cast<double>(std::numeric_limits<float>::max());
  if constexpr (std::is_same_v<data_compute_t<T>, double>) {
    f(quantize_op<T, QuantI, double>{range});
  } else if (std::abs(range.min) <= limit && std::abs(range.max) <= limit) {
    f(quantize_op<T, QuantI, float>{range});
  } else {
    f(quantize_op<T, QuantI, double>{range});
  }
}

// Call f with the mapping of every dimension of dim-wide data: same_op for global bounds, or
// shared_scale_ops or per_dim_ops with their parameters derived once, after checking that the
// bounds describe dim dimensions. The mapping is in the data's precision, or in double for half
// and float data whose bounds float cannot hold. The derived parameters live until f returns.
template <typename T, typename QuantI, typename F>
void with_ops(raft::resources const& res,
              quantizer_view<const double> quantizer,
              int64_t dim,
              F&& f)
{
  using view_type = quantizer_view<const double>;
  // Calls g with the compute type: the data's, unless float is too narrow for the bounds.
  auto with_compute = [&](bool bounds_fit_float, auto&& g) {
    if constexpr (std::is_same_v<data_compute_t<T>, double>) {
      g(double{});
    } else if (bounds_fit_float) {
      g(float{});
    } else {
      g(double{});
    }
  };
  if (auto const* range = std::get_if<view_type::global_type>(&quantizer.value)) {
    with_global_op<T, QuantI>(
      *range, [&](auto op) { f(same_op<T, QuantI, typename decltype(op)::compute_type>{op}); });
  } else if (auto const* shared =
               std::get_if<view_type::per_dim_shared_scale_type>(&quantizer.value)) {
    RAFT_EXPECTS(dim > 0 && dim == shared->mins.extent(0),
                 "Input width must match the nonempty bound vectors");
    bool const fit = std::is_same_v<data_compute_t<T>, double> ||
                     bounds_fit_float(res, shared->mins, nullptr, shared->width);
    with_compute(fit, [&](auto c) {
      using compute_t   = decltype(c);
      auto const op     = quantize_op<T, QuantI, compute_t>{0.0, shared->width, shared->width};
      auto const lowers = shared_scale_lowers<compute_t>(res, *shared);
      f(shared_scale_ops<T, QuantI, compute_t>{lowers.data_handle(), op.scale, op.inverse});
    });
  } else {
    auto const& bounds = std::get<view_type::per_dim_type>(quantizer.value);
    RAFT_EXPECTS(dim > 0 && dim == bounds.mins.extent(0) && dim == bounds.maxs.extent(0),
                 "Input width must match the nonempty bound vectors");
    bool const fit = std::is_same_v<data_compute_t<T>, double> ||
                     bounds_fit_float(res, bounds.mins, bounds.maxs.data_handle(), 0.0);
    with_compute(fit, [&](auto c) {
      using compute_t   = decltype(c);
      auto const params = per_dim_params<T, QuantI, compute_t>(res, bounds);
      f(per_dim_ops<T, QuantI, compute_t>{params.data_handle(), dim});
    });
  }
}

template <typename Ops>
inline constexpr bool is_same_op_v = false;
template <typename T, typename QuantI, typename ComputeT>
inline constexpr bool is_same_op_v<same_op<T, QuantI, ComputeT>> = true;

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
  if constexpr (is_same_op_v<Ops> && encoding) {
    if (ops.fast_for_all()) {
      using compute_t = typename Ops::op_type::compute_type;
      raft::linalg::map(res, out, fast_encode_op<T, QuantI, compute_t>{ops.op}, dataset);
    } else {
      raft::linalg::map(res, out, ops.op, dataset);
    }
  } else if constexpr (is_same_op_v<Ops>) {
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
    encode_rows<T, QuantI>(res, dataset, ops, out.data_handle(), row_errors, round_error_up_op{});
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
  auto maximum          = raft::make_device_vector<error_t, int64_t>(res, 1);
  with_ops<T, QuantI>(res, view, dim, [&](auto ops) {
    for_each_batch(res, dataset, batch_rows, [&](auto input, int64_t offset) {
      auto* const codes = out ? out->data_handle() + offset * dim : nullptr;
      if (measure) {
        // The codes and the errors come from one pass over the batch.
        auto batch_errors =
          raft::make_device_vector_view<error_t, int64_t>(errors.data_handle(), input.extent(0));
        encode_rows<T, QuantI>(res, input, ops, codes, batch_errors);
        raft::linalg::reduce<raft::Apply::ALONG_ROWS>(
          res,
          raft::make_device_matrix_view<const error_t, int64_t>(
            batch_errors.data_handle(), 1, batch_errors.size()),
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
      auto const upper  = quantile_upper(params.quantile, rows);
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
