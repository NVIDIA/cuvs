/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "bbq_kernels.hpp"

#include <cuda/iterator>
#include <rmm/exec_policy.hpp>
#include <thrust/for_each.h>

namespace cuvs::preprocessing::quantize::bbq::detail {

namespace {
template <typename T>
__device__ __forceinline__ T warp_add(T x)
{
#pragma unroll
  for (int delta = 16; delta; delta /= 2) {
    x += __shfl_xor_sync(0xffffffffu, x, delta);
  }
  return x;
}
// The initial interval is set to the minimum MSE grid for each number of bits.
// These starting points are derintervaled from the optimal MSE grid for a uniform distribution.
__device__ constexpr float2 minimum_mse_grid(uint32_t bits)
{
  constexpr float MINIMUM_MSE_GRID[8][2] = {{-0.798f, 0.798f},
                                            {-1.493f, 1.493f},
                                            {-2.051f, 2.051f},
                                            {-2.514f, 2.514f},
                                            {-2.916f, 2.916f},
                                            {-3.278f, 3.278f},
                                            {-3.611f, 3.611f},
                                            {-3.922f, 3.922f}};
  return float2{MINIMUM_MSE_GRID[bits - 1][0], MINIMUM_MSE_GRID[bits - 1][1]};
}

template <typename DataT>
__device__ DataT clamp(DataT value, DataT min, DataT max)
{
  return ::min(::max(value, min), max);
}

/** Java Math.round, which rounds half up rather than half to even. */
template <typename MathT>
__device__ __forceinline__ int lucene_round(MathT x)
{
  return static_cast<int>(::floor(x + MathT(0.5)));
}

/** Everything the interval search needs from a row. Warp-uniform on return. */
struct row_stats {
  /** Bounds of the centered row, which the starting interval is clamped to. */
  float min;
  float max;
  /** ||x - c||^2, the norm the anisotropic term of the loss is relatintervale to. */
  float norm2;
  /** ||x||^2 in the original, un-centered space. */
  float row_norm;
  /** x.c, the additional correction of the non-euclidean metrics. */
  float centroid_dot;
  float mean;
  float std;
};

template <typename MathT>
__device__ inline row_stats compute_row_stats(const float* row_ptr,
                                              const float* centroid,
                                              uint32_t dim,
                                              bool euclidean)
{
  constexpr float kInf = std::numeric_limits<float>::infinity();
  float min_value      = kInf;
  float max_value      = -kInf;
  MathT sum            = MathT(0.0);
  MathT sum_sq         = MathT(0.0);
  MathT row_norm       = MathT(0.0);
  MathT centroid_dot   = MathT(0.0);
  for (uint32_t d = (threadIdx.x % 32); d < dim; d += 32) {
    const float x = row_ptr[d];
    const float v = x - centroid[d];
    min_value     = ::min(min_value, v);
    max_value     = ::max(max_value, v);
    sum += v;
    sum_sq += static_cast<MathT>(v) * v;
    row_norm += static_cast<MathT>(x) * x;
    if (!euclidean) { centroid_dot += static_cast<MathT>(x) * centroid[d]; }
  }
#pragma unroll
  for (int delta = 16; delta; delta /= 2) {
    min_value = ::min(min_value, __shfl_xor_sync(0xffffffffu, min_value, delta));
    max_value = ::max(max_value, __shfl_xor_sync(0xffffffffu, max_value, delta));
  }
  sum          = warp_add(sum);
  sum_sq       = warp_add(sum_sq);
  row_norm     = warp_add(row_norm);
  centroid_dot = warp_add(centroid_dot);

  const MathT mean     = static_cast<MathT>(sum / dim);
  const MathT variance = ::max(static_cast<MathT>(sum_sq / dim - mean * mean), MathT(0.0));
  return row_stats{min_value,
                   max_value,
                   static_cast<float>(sum_sq),
                   static_cast<float>(row_norm),
                   static_cast<float>(centroid_dot),
                   static_cast<float>(mean),
                   static_cast<float>(::sqrt(variance))};
}

/**
 * Loss of quantizing the row onto @p points levels spread over @p interval: the squared error, plus
 * the error along the row itself weighted by `1 - lambda`, which is what keeps the reconstruction's
 * inner product with the original unbiased.
 */
template <typename MathT>
__device__ inline float interval_loss(const float* row_ptr,
                                      const float* centroid,
                                      uint32_t dim,
                                      float2 interval,
                                      int points,
                                      float norm2,
                                      float lambda)
{
  const float lower    = interval.x;
  const float upper    = interval.y;
  const MathT step     = static_cast<MathT>((upper - lower) / (points - MathT(1.0f)));
  const MathT step_inv = upper == lower ? MathT(0.0f) : MathT(1.0f) / step;
  MathT xe             = 0.0f;
  MathT e              = 0.0f;

  if (dim % 2 == 0) {
    for (uint32_t d = (threadIdx.x % 32) * 2; d < dim; d += 32 * 2) {
      auto xi = *reinterpret_cast<const float2*>(row_ptr + d);
      xi.x -= centroid[d];
      xi.y -= centroid[d + 1];
      const MathT xiq1 =
        lower +
        step * lucene_round(static_cast<MathT>((clamp(xi.x, lower, upper) - lower)) * step_inv);
      const MathT xiq2 =
        lower +
        step * lucene_round(static_cast<MathT>((clamp(xi.y, lower, upper) - lower)) * step_inv);
      xe += xi.x * (xi.x - xiq1) + xi.y * (xi.y - xiq2);
      e += (xi.x - xiq1) * (xi.x - xiq1) + (xi.y - xiq2) * (xi.y - xiq2);
    }
  } else {
    for (uint32_t d = (threadIdx.x % 32); d < dim; d += 32) {
      const float xi = row_ptr[d] - centroid[d];
      const MathT xiq =
        lower +
        step * lucene_round(static_cast<MathT>((clamp(xi, lower, upper) - lower)) * step_inv);
      xe += xi * (xi - xiq);
      e += (xi - xiq) * (xi - xiq);
    }
  }
  xe = warp_add(xe);
  e  = warp_add(e);
  return (MathT(1.0f) - lambda) * xe * xe / norm2 + lambda * e;
}

/**
 * Coordinate descent on the interval: each step solves the 2x2 normal equations for the endpoints
 * with the code assignments held fixed, and stops as soon as a step stops paying for itself.
 */
template <typename MathT>
__device__ inline float2 optimize_intervals(float2 interval,
                                            const float* row_ptr,
                                            const float* centroid,
                                            uint32_t dim,
                                            float norm2,
                                            int points,
                                            float lambda,
                                            int iters)
{
  const float scale = (1.0f - lambda) / norm2;
  if (!::isfinite(scale)) { return interval; }
  float initial_loss =
    interval_loss<MathT>(row_ptr, centroid, dim, interval, points, norm2, lambda);
  for (int i = 0; i < iters; ++i) {
    const float lower = interval.x;
    const float upper = interval.y;
    if (upper == lower) { return interval; }
    const float step_inv = (points - 1.0f) / (upper - lower);
    MathT daa = 0.0f, dab = 0.0f, dbb = 0.0f, dax = 0.0f, dbx = 0.0f;
    auto accumulate = [&](float xi) {
      const MathT clamped = (clamp(xi, lower, upper) - lower) * step_inv;
      const MathT k       = lucene_round<MathT>(clamped);
      const MathT s       = k / (points - 1);
      daa += (MathT(1.0f) - s) * (MathT(1.0f) - s);
      dab += (MathT(1.0f) - s) * s;
      dbb += s * s;
      dax += xi * (MathT(1.0f) - s);
      dbx += xi * s;
    };
    if (dim % 4 == 0) {
      for (uint32_t d = (threadIdx.x % 32) * 4; d < dim; d += 32 * 4) {
        auto xi = *reinterpret_cast<const float4*>(row_ptr + d);
        accumulate(xi.x - centroid[d]);
        accumulate(xi.y - centroid[d + 1]);
        accumulate(xi.z - centroid[d + 2]);
        accumulate(xi.w - centroid[d + 3]);
      }
    } else {
      for (uint32_t d = (threadIdx.x % 32); d < dim; d += 32) {
        accumulate(row_ptr[d] - centroid[d]);
      }
    }
    daa = warp_add(daa);
    dab = warp_add(dab);
    dbb = warp_add(dbb);
    dax = warp_add(dax);
    dbx = warp_add(dbx);

    const MathT m0  = scale * dax * dax + lambda * daa;
    const MathT m1  = scale * dax * dbx + lambda * dab;
    const MathT m2  = scale * dbx * dbx + lambda * dbb;
    const MathT det = m0 * m2 - m1 * m1;
    if (det == 0) { return interval; }
    const float2 candidate = {static_cast<float>((m2 * dax - m1 * dbx) / det),
                              static_cast<float>((m0 * dbx - m1 * dax) / det)};
    if (fabsf(interval.x - candidate.x) < 1e-8f && fabsf(interval.y - candidate.y) < 1e-8f) {
      return interval;
    }
    const float new_loss =
      interval_loss<MathT>(row_ptr, centroid, dim, candidate, points, norm2, lambda);
    if (new_loss > initial_loss) { return interval; }
    interval     = candidate;
    initial_loss = new_loss;
  }
  return interval;
}

/**
 * Writes the codes of dimensions [@p base, base + WarpSize) of one row, one code per lane, with the
 * selected packing. Lanes past the end of the row must pass a zero code
 *
 * Mirrors Lucene packAsBinary (packed_1b), transposeDibit (transposed_2b) and transposeHalfByte
 * (transposed_4b). packed_4b is a special case and doesn't follow Lucene's packNibbles: it packs
 * dimensions contiguously.
 */
template <uint32_t bits, bool packed>
__device__ inline void write_code_group(uint8_t* code_row,
                                        uint32_t dim,
                                        uint32_t base,
                                        uint32_t code)
{
  const uint32_t lane = (threadIdx.x % 32);
  const uint32_t d    = base + lane;

  if constexpr (bits >= 7) {
    if (d < dim) { code_row[d] = static_cast<uint8_t>(code); }
  } else if constexpr (bits == 4 && packed) {
    // Contiguous pairing: dims 2k and 2k+1 share byte k, high nibble first.
    // An odd dim leaves the low nibble of its last byte zero: the lane past the end passes code 0.
    const uint32_t low = __shfl_down_sync(0xffffffffu, code, 1);
    if (lane % 2 == 0 && d < dim) {
      code_row[d / 2] = static_cast<uint8_t>((code << 4) | (low & 0x0fu));
    }
  } else {
    // One bit plane per code bit, least significant plane first, each plane holding dimension d in
    // bit 7 - d % 8 of its (d / 8)-th byte. packed_1b is the single-plane case of this.
    const uint32_t stripe = (dim + 7) / 8;
    for (uint32_t bit = 0; bit < bits; ++bit) {
      // The ballot puts lane 0 in bit 0, so reversing it lands dimension `base` in the most
      // significant bit of the group's first byte, where Lucene's bit order wants it.
      const uint32_t plane = __brev(__ballot_sync(0xffffffffu, ((code >> bit) & 1u) != 0u));
      // The group covers 4 bytes, but a short tail can leave some of them past the plane.
      if (lane < sizeof(uint32_t) && base / 8 + lane < stripe) {
        code_row[bit * stripe + base / 8 + lane] = static_cast<uint8_t>(plane >> (24 - 8 * lane));
      }
    }
  }
}

/** One warp per row: find the row's interval, then quantize and pack the row against it. */
template <uint32_t bits, bool packed, typename MathT>
__global__ void quantize_kernel(const float* dataset,
                                int64_t rows,
                                uint32_t dim,
                                const float* centroid,
                                bool stage_centroid,
                                bool euclidean,
                                float lambda,
                                int iters,
                                quantizer_output out)
{
  constexpr int points    = 1 << bits;
  constexpr float n_steps = static_cast<float>(points - 1);

  // `stage_centroid` is false when the centroid does not fit in shared memory.
  extern __shared__ float staged_centroid[];
  if (stage_centroid) {
    for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
      staged_centroid[d] = centroid[d];
    }
    __syncthreads();
    centroid = staged_centroid;
  }

  const int64_t row_id = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (row_id >= rows) { return; }

  const auto* row_ptr = dataset + row_id * dim;
  const auto stats    = compute_row_stats<MathT>(row_ptr, centroid, dim, euclidean);
  const auto grid     = minimum_mse_grid(bits);
  float2 interval     = {
    clamp(static_cast<float>(grid.x * stats.std + stats.mean), stats.min, stats.max),
    clamp(static_cast<float>(grid.y * stats.std + stats.mean), stats.min, stats.max)};
  interval =
    optimize_intervals<MathT>(interval, row_ptr, centroid, dim, stats.norm2, points, lambda, iters);

  const float lower = interval.x;
  const float upper = interval.y;
  const float step  = (upper - lower) / n_steps;
  // Quantizes every component to code 0 if the interval is equal.
  const bool equal_interval = upper == lower;
  uint8_t* code_row =
    out.codes + static_cast<size_t>(row_id) * static_cast<size_t>(out.code_row_length);
  int component_sum = 0;
  // Uniform over the warp so that the whole warp reaches the packing of every group.
  for (uint32_t base = 0; base < dim; base += 32) {
    const uint32_t d = base + (threadIdx.x % 32);
    uint32_t code    = 0;
    if (d < dim) {
      const float xi = clamp(row_ptr[d] - centroid[d], lower, upper);
      code = equal_interval ? 0u : static_cast<uint32_t>(lucene_round((xi - lower) / step));
      component_sum += static_cast<int>(code);
    }
    write_code_group<bits, packed>(code_row, dim, base, code);
  }
  component_sum = warp_add(component_sum);

  if ((threadIdx.x % 32) == 0) {
    out.lower_intervals[row_id]          = interval.x;
    out.upper_intervals[row_id]          = interval.y;
    out.additional_corrections[row_id]   = euclidean ? stats.norm2 : stats.centroid_dot;
    out.quantized_component_sums[row_id] = component_sum;
    out.row_norm[row_id]                 = stats.row_norm;
  }
}

}  // namespace

void launch_dequant_factors(float* deltas,
                            float* sum_delta,
                            const float* lower,
                            const float* upper,
                            const int32_t* sums,
                            int64_t rows,
                            float scale,
                            cudaStream_t stream)
{
  if (rows > 0) {
    thrust::for_each(rmm::exec_policy_nosync(stream),
                     cuda::counting_iterator<int64_t>(0),
                     cuda::counting_iterator<int64_t>(rows),
                     [deltas, sum_delta, lower, upper, sums, scale] __device__(int64_t i) {
                       const float delta = (upper[i] - lower[i]) * scale;
                       deltas[i]         = delta;
                       sum_delta[i]      = delta * static_cast<float>(sums[i]);
                     });
  }
}

template <uint32_t bits, bool packed>
void launch_quantize_kernel(const float* dataset,
                            int64_t rows,
                            uint32_t dim,
                            const float* centroid,
                            bool stage_centroid,
                            bool euclidean,
                            float lambda,
                            int iters,
                            quantizer_output out,
                            cudaStream_t stream)
{
  auto blocks = (rows + kQuantizeRowsPerBlock - 1) / kQuantizeRowsPerBlock;
  quantize_kernel<bits, packed, float>
    <<<blocks, kQuantizeBlockSize, stage_centroid ? dim * sizeof(float) : 0, stream>>>(
      dataset, rows, dim, centroid, stage_centroid, euclidean, lambda, iters, out);
}

template void launch_quantize_kernel<1, false>(const float*,
                                               int64_t,
                                               uint32_t,
                                               const float*,
                                               bool,
                                               bool,
                                               float,
                                               int,
                                               quantizer_output,
                                               cudaStream_t);
template void launch_quantize_kernel<2, false>(const float*,
                                               int64_t,
                                               uint32_t,
                                               const float*,
                                               bool,
                                               bool,
                                               float,
                                               int,
                                               quantizer_output,
                                               cudaStream_t);
template void launch_quantize_kernel<4, false>(const float*,
                                               int64_t,
                                               uint32_t,
                                               const float*,
                                               bool,
                                               bool,
                                               float,
                                               int,
                                               quantizer_output,
                                               cudaStream_t);
template void launch_quantize_kernel<4, true>(const float*,
                                              int64_t,
                                              uint32_t,
                                              const float*,
                                              bool,
                                              bool,
                                              float,
                                              int,
                                              quantizer_output,
                                              cudaStream_t);
template void launch_quantize_kernel<7, false>(const float*,
                                               int64_t,
                                               uint32_t,
                                               const float*,
                                               bool,
                                               bool,
                                               float,
                                               int,
                                               quantizer_output,
                                               cudaStream_t);
template void launch_quantize_kernel<8, false>(const float*,
                                               int64_t,
                                               uint32_t,
                                               const float*,
                                               bool,
                                               bool,
                                               float,
                                               int,
                                               quantizer_output,
                                               cudaStream_t);

}  // namespace cuvs::preprocessing::quantize::bbq::detail
