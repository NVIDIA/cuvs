/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/distance/distance.hpp>

#include <raft/core/error.hpp>
#include <raft/util/integer_utils.hpp>
#include <raft/util/kernel_launch.hpp>
#include <raft/util/reduction.cuh>

#include <cub/warp/warp_reduce.cuh>
#include <math_constants.h>

#include <algorithm>
#include <limits>
#include <type_traits>

namespace cuvs::distance {
namespace {

using index_type  = std::int64_t;
using mask_word   = std::uint32_t;
using matrix_view = raft::device_matrix_view<const float, index_type, raft::layout_c_contiguous>;
using score_view  = raft::device_vector_view<float, index_type>;
using mask_view   = raft::device_vector_view<mask_word, index_type>;

constexpr int warp_size       = 32;
constexpr int block_size      = 256;
constexpr int warps_per_block = block_size / warp_size;
constexpr mask_word full_warp = 0xffffffffu;

struct device_mask {
  const mask_word* words = nullptr;
  index_type offset      = 0;

  __device__ bool valid(index_type i) const
  {
    auto const bit = offset + i;
    return words == nullptr || ((words[bit / warp_size] >> (bit % warp_size)) & 1u);
  }
};

struct device_input {
  const float* values;
  index_type rows;
  device_mask row_mask;
  device_mask element_mask;
};

template <typename T>
struct cosine_sums {
  T dot = 0;
  T xx  = 0;
  T yy  = 0;

  __device__ void accumulate(T a, T b)
  {
    dot += a * b;
    xx += a * a;
    yy += b * b;
  }
};

struct sum_cosine {
  __device__ cosine_sums<float> operator()(cosine_sums<float> a, cosine_sums<float> b) const
  {
    return {a.dot + b.dot, a.xx + b.xx, a.yy + b.yy};
  }
};

template <DistanceType Metric>
using accumulator =
  std::conditional_t<Metric == DistanceType::CosineExpanded, cosine_sums<float>, float>;

// Recompute exceptional rows in double so squaring any finite FP32 value
// has enough exponent range, including the smallest subnormal.
__device__ float wide_cosine_distance(const float* x, const float* y, index_type width, int lane)
{
  cosine_sums<double> partial{};
  for (index_type feature = lane; feature < width; feature += warp_size) {
    partial.accumulate(x[feature], y[feature]);
  }
  auto const dot = raft::warpReduce(partial.dot);
  auto const xx  = raft::warpReduce(partial.xx);
  auto const yy  = raft::warpReduce(partial.yy);
  return xx == 0 || yy == 0 ? CUDART_NAN_F : static_cast<float>(1.0 - dot / (sqrt(xx) * sqrt(yy)));
}

template <DistanceType Metric, bool Nullable>
__device__ bool score_row(device_input x,
                          device_input y,
                          index_type row,
                          index_type width,
                          float* scores,
                          int lane,
                          typename cub::WarpReduce<accumulator<Metric>>::TempStorage& scratch)
{
  auto const x_row = x.rows == 1 ? 0 : row;
  auto const y_row = y.rows == 1 ? 0 : row;
  if constexpr (Nullable) {
    if (!x.row_mask.valid(x_row) || !y.row_mask.valid(y_row)) { return false; }
  }

  if (width == 0) {
    if (lane == 0) { scores[row] = CUDART_NAN_F; }
    return true;
  }

  auto const x_start = x_row * width;
  auto const y_start = y_row * width;
  accumulator<Metric> partial{};
  bool valid = true;
  for (index_type feature = lane; feature < width; feature += warp_size) {
    if constexpr (Nullable) {
      if (!x.element_mask.valid(x_start + feature) || !y.element_mask.valid(y_start + feature)) {
        valid = false;
        continue;
      }
    }
    auto const a = x.values[x_start + feature];
    auto const b = y.values[y_start + feature];
    if constexpr (Metric == DistanceType::CosineExpanded) {
      partial.accumulate(a, b);
    } else if constexpr (Metric == DistanceType::L2Unexpanded) {
      auto const difference = a - b;
      partial += difference * difference;
    } else {
      partial += a * b;
    }
  }

  if constexpr (Nullable) {
    if (!__all_sync(full_warp, valid)) { return false; }
  }

  cub::WarpReduce<accumulator<Metric>> reduce(scratch);
  if constexpr (Metric == DistanceType::CosineExpanded) {
    auto const sums = reduce.Reduce(partial, sum_cosine{});
    // Keep the common path in FP32. Leave room at both ends of the exponent
    // range for the products and the normalization.
    constexpr float min_sum = 0x1p-96f;
    constexpr float max_sum = 0x1p96f;
    bool const use_wide     = lane == 0 && !(sums.xx >= min_sum && sums.xx <= max_sum &&
                                         sums.yy >= min_sum && sums.yy <= max_sum);
    if (__shfl_sync(full_warp, static_cast<int>(use_wide), 0)) {
      auto const distance =
        wide_cosine_distance(x.values + x_start, y.values + y_start, width, lane);
      if (lane == 0) { scores[row] = distance; }
    } else if (lane == 0) {
      scores[row] = 1.0f - sums.dot / (sqrtf(sums.xx) * sqrtf(sums.yy));
    }
  } else {
    auto const result = reduce.Sum(partial);
    if (lane == 0) { scores[row] = result; }
  }
  return true;
}

template <bool Nullable>
constexpr int rows_per_block = Nullable ? warp_size : warps_per_block;

template <DistanceType Metric, bool Nullable>
__global__ void rowwise_kernel(device_input x,
                               device_input y,
                               index_type rows,
                               index_type width,
                               index_type tiles,
                               float* scores,
                               mask_word* out_validity)
{
  __shared__ typename cub::WarpReduce<accumulator<Metric>>::TempStorage scratch[warps_per_block];
  __shared__ bool valid_rows[rows_per_block<Nullable>];
  int const lane = threadIdx.x % warp_size;
  int const warp = threadIdx.x / warp_size;

  // Assign all 32 bits of an output word to one block. It writes the word once,
  // including zero padding in the tail, without atomics or a mask-packing pass.
  for (index_type tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
    auto const base = tile * rows_per_block<Nullable>;
    for (int i = warp; i < rows_per_block<Nullable>; i += warps_per_block) {
      auto const row = base + i;
      bool const valid =
        row < rows && score_row<Metric, Nullable>(x, y, row, width, scores, lane, scratch[warp]);
      if constexpr (Nullable) {
        if (lane == 0) { valid_rows[i] = valid; }
      }
      // The next row may reuse this warp's CUB scratch space.
      __syncwarp(full_warp);
    }

    if constexpr (Nullable) {
      __syncthreads();
      if (warp == 0) {
        auto const bits = __ballot_sync(full_warp, valid_rows[lane]);
        if (lane == 0) { out_validity[tile] = bits; }
      }
      __syncthreads();
    }
  }
}

index_type output_rows(matrix_view x, matrix_view y, score_view out)
{
  RAFT_EXPECTS(x.extent(1) == y.extent(1), "Input feature counts must match");
  auto const x_rows = x.extent(0);
  auto const y_rows = y.extent(0);
  RAFT_EXPECTS(x_rows == y_rows || x_rows == 1 || y_rows == 1,
               "Input row counts must match or one input must have one row");
  auto const rows = x_rows == 1 ? y_rows : x_rows;
  RAFT_EXPECTS(out.extent(0) == rows, "Output must have one score per row after broadcasting");
  return rows;
}

device_mask read_mask(std::optional<BitmaskView> const& mask, index_type bits)
{
  if (!mask) { return {}; }
  RAFT_EXPECTS(
    mask->bit_offset >= 0 && mask->bit_offset <= std::numeric_limits<index_type>::max() - bits,
    "Invalid input validity mask offset");
  RAFT_EXPECTS(
    bits == 0 || (mask->words.data_handle() != nullptr &&
                  mask->words.extent(0) >=
                    raft::div_rounding_up_safe(mask->bit_offset + bits, index_type{warp_size})),
    "Input validity mask is too small");
  return {mask->words.data_handle(), mask->bit_offset};
}

device_input make_input(matrix_view input, InputValidity const& validity)
{
  return {input.data_handle(),
          input.extent(0),
          read_mask(validity.rows, input.extent(0)),
          read_mask(validity.elements, input.size())};
}

template <bool Nullable>
void launch(raft::resources const& handle,
            device_input x,
            device_input y,
            index_type rows,
            index_type width,
            score_view out,
            DistanceType metric,
            mask_word* out_validity = nullptr)
{
  auto run = [&]<DistanceType Metric>() {
    if (rows == 0) { return; }
    auto const tiles  = raft::div_rounding_up_safe(rows, index_type{rows_per_block<Nullable>});
    auto const blocks = static_cast<unsigned>(std::min(tiles, index_type{65536}));
    raft::launch_kernel(handle,
                        blocks,
                        block_size,
                        rowwise_kernel<Metric, Nullable>,
                        x,
                        y,
                        rows,
                        width,
                        tiles,
                        out.data_handle(),
                        out_validity);
  };
  switch (metric) {
    case DistanceType::InnerProduct: run.template operator()<DistanceType::InnerProduct>(); break;
    case DistanceType::L2Unexpanded: run.template operator()<DistanceType::L2Unexpanded>(); break;
    case DistanceType::CosineExpanded:
      run.template operator()<DistanceType::CosineExpanded>();
      break;
    default: RAFT_FAIL("Unsupported row-wise distance metric");
  }
}

}  // namespace

void rowwise_distance(
  raft::resources const& handle, matrix_view x, matrix_view y, score_view out, DistanceType metric)
{
  auto const rows = output_rows(x, y, out);
  launch<false>(handle, make_input(x, {}), make_input(y, {}), rows, x.extent(1), out, metric);
}

void rowwise_distance(raft::resources const& handle,
                      matrix_view x,
                      matrix_view y,
                      score_view out,
                      DistanceType metric,
                      InputValidity x_validity,
                      InputValidity y_validity,
                      mask_view out_validity)
{
  auto const rows  = output_rows(x, y, out);
  auto const words = raft::div_rounding_up_safe(rows, index_type{warp_size});
  RAFT_EXPECTS(
    words == 0 || (out_validity.data_handle() != nullptr && out_validity.extent(0) >= words),
    "Output validity mask is too small");
  launch<true>(handle,
               make_input(x, x_validity),
               make_input(y, y_validity),
               rows,
               x.extent(1),
               out,
               metric,
               out_validity.data_handle());
}

}  // namespace cuvs::distance
