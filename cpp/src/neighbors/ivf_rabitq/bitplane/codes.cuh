/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"

#include <raft/core/detail/macros.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuda/std/limits>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

/*
 * Level layout. Level k of a row holds, for every padded dimension d, the b_k bits
 * [B - P_k, B - P_k + b_k) of the dimension's B-bit code (P_k = b_0 + ... + b_k: the levels are
 * most significant first), at bits [d b_k, d b_k + b_k) of the row's little-endian bit stream. A
 * row of level k is padded_dim * b_k / 8 bytes; 32 dimensions take b_k 32-bit words.
 */

/**
 * One array per code level (levels may live in different memories): row `pos` of level `k` is at
 * `p[k] + row_offset(pos, stride[k], per_block[k])`, its code bits first (see common.cuh).
 */
template <typename P>
struct level_ptrs {
  P p[kMaxLevels];
  uint32_t stride[kMaxLevels];
  uint32_t per_block[kMaxLevels];

  /** Start of the row at position `pos` of level `k`. */
  __host__ __device__ auto row(int k, int64_t pos) const -> P
  {
    return p[k] + row_offset(pos, stride[k], per_block[k]);
  }
};

/** Level `k` of `levels` as plain rows of its code bits (`padded_dim * b_k / 8` bytes). */
template <typename P>
inline void set_plain_level(level_ptrs<P>& levels, int k, P base, uint32_t padded_dim, uint32_t b)
{
  levels.p[k]         = base;
  levels.stride[k]    = padded_dim * b / 8;
  levels.per_block[k] = 0;
}

/** Level `k` of `levels` as records of `stride` bytes (see common.cuh). */
template <typename P>
inline void set_record_level(level_ptrs<P>& levels, int k, P base, uint32_t stride)
{
  levels.p[k]         = base;
  levels.stride[k]    = stride;
  levels.per_block[k] = records_per_block(stride);
}

/** The levels of an index: level 0 plain, later levels records (`P`: `uint8_t*` or const). */
template <typename P, typename Index>
inline auto index_levels(Index& index) -> level_ptrs<P>
{
  level_ptrs<P> out{};
  for (uint32_t k = 0; k < index.n_levels(); k++) {
    if (k == 0) {
      set_plain_level<P>(out, 0, index.level_data(0), index.padded_dim(), index.level_bits()[0]);
    } else {
      set_record_level<P>(out, k, index.level_data(k), index.level_record_bytes(k));
    }
  }
  return out;
}

/**
 * Where the build writes every level's fp32 factors: level 0's factor array (none with fp16
 * level-0 factors), and the records of the later levels (after their codes).
 */
template <typename Index>
inline auto index_factor_rows(Index& index) -> level_ptrs<uint8_t*>
{
  auto out = index_levels<uint8_t*>(index);
  for (uint32_t k = 1; k < index.n_levels(); k++) {
    out.p[k] += record_factor_offset(index.padded_dim() * index.level_bits()[k] / 8);
  }
  out.p[0]      = reinterpret_cast<uint8_t*>(index.level0_factor_data());
  out.stride[0] = kRecordFactorBytes;
  return out;
}

/**
 * Pack codes into levels: one thread per (row, 32-dimension group). Row `i` of `codes` goes to
 * position `positions[i]` (or `i` when null) of every level.
 */
RAFT_KERNEL pack_levels_kernel(const uint8_t* __restrict__ codes,
                               int64_t n_rows,
                               uint32_t padded_dim,
                               level_layout layout,
                               const int64_t* __restrict__ positions,
                               level_ptrs<uint8_t*> levels)
{
  const uint32_t groups = padded_dim / 32;
  const int64_t total   = n_rows * groups;
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < total;
       i += int64_t{gridDim.x} * blockDim.x) {
    const int64_t row  = i / groups;
    const uint32_t grp = static_cast<uint32_t>(i % groups);
    const int64_t pos  = positions != nullptr ? positions[row] : row;
    const uint8_t* c   = codes + row * padded_dim + grp * 32;
    for (int k = 0; k < layout.n_levels; k++) {
      const uint32_t b     = layout.bits[k];
      const uint32_t shift = layout.total_bits - layout.prefix[k];
      const uint32_t mask  = (1u << b) - 1u;
      auto* out            = reinterpret_cast<uint32_t*>(levels.row(k, pos) + int64_t{grp} * 4 * b);
      uint64_t acc         = 0;
      uint32_t nacc        = 0;
      uint32_t wout        = 0;
      for (uint32_t d = 0; d < 32; d++) {
        acc |= static_cast<uint64_t>((c[d] >> shift) & mask) << nacc;
        nacc += b;
        if (nacc >= 32) {
          out[wout++] = static_cast<uint32_t>(acc);
          acc >>= 32;
          nacc -= 32;
        }
      }
    }
  }
}

/**
 * Inverse of pack_levels_kernel for the first `n_levels` levels: the code prefix of those levels
 * (the top P bits as an integer). One thread per (row, 32-dimension group).
 */
RAFT_KERNEL unpack_levels_kernel(level_ptrs<const uint8_t*> levels,
                                 int64_t n_rows,
                                 uint32_t padded_dim,
                                 level_layout layout,
                                 int n_levels,
                                 uint8_t* __restrict__ codes)
{
  const uint32_t groups = padded_dim / 32;
  const int64_t total   = n_rows * groups;
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < total;
       i += int64_t{gridDim.x} * blockDim.x) {
    const int64_t row  = i / groups;
    const uint32_t grp = static_cast<uint32_t>(i % groups);
    uint8_t out[32]    = {};
    for (int k = 0; k < n_levels; k++) {
      const uint32_t b = layout.bits[k];
      const auto* in = reinterpret_cast<const uint32_t*>(levels.row(k, row) + int64_t{grp} * 4 * b);
      const uint32_t mask = (1u << b) - 1u;
      for (uint32_t d = 0; d < 32; d++) {
        const uint32_t bit = d * b;
        uint64_t w         = in[bit / 32];
        if (bit % 32 + b > 32) { w |= static_cast<uint64_t>(in[bit / 32 + 1]) << 32; }
        out[d] = static_cast<uint8_t>((out[d] << b) | ((w >> (bit % 32)) & mask));
      }
    }
    for (uint32_t d = 0; d < 32; d++) {
      codes[row * padded_dim + grp * 32 + d] = out[d];
    }
  }
}

inline auto pack_grid(int64_t work) -> int
{
  return static_cast<int>(std::max<int64_t>(1, std::min<int64_t>((work + 255) / 256, 65536)));
}

/** Pack rows of codes into levels at their positions (each level at its own pointer). */
inline void pack_levels(raft::resources const& res,
                        const uint8_t* codes,
                        int64_t n_rows,
                        uint32_t padded_dim,
                        const level_layout& layout,
                        const int64_t* positions,
                        level_ptrs<uint8_t*> levels)
{
  if (n_rows == 0) { return; }
  auto stream = raft::resource::get_cuda_stream(res);
  pack_levels_kernel<<<pack_grid(n_rows * (padded_dim / 32)), 256, 0, stream.get()>>>(
    codes, n_rows, padded_dim, layout, positions, levels);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** Plain levels concatenated in level order ([sum_k n_rows * padded_dim * b_k / 8]). */
template <typename P>
inline auto concatenated_levels(P base, int64_t n_rows, uint32_t padded_dim, const level_layout& l)
  -> level_ptrs<P>
{
  level_ptrs<P> out{};
  int64_t offset = 0;
  for (int k = 0; k < l.n_levels; k++) {
    set_plain_level(out, k, base + offset, padded_dim, l.bits[k]);
    offset += n_rows * padded_dim * l.bits[k] / 8;
  }
  return out;
}

inline void unpack_levels(raft::resources const& res,
                          level_ptrs<const uint8_t*> levels,
                          int64_t n_rows,
                          uint32_t padded_dim,
                          const level_layout& layout,
                          int n_levels,
                          uint8_t* codes)
{
  if (n_rows == 0) { return; }
  auto stream = raft::resource::get_cuda_stream(res);
  unpack_levels_kernel<<<pack_grid(n_rows * (padded_dim / 32)), 256, 0, stream.get()>>>(
    levels, n_rows, padded_dim, layout, n_levels, codes);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/** Atomic max of non-negative floats through their (monotone) bit patterns. */
__device__ inline void atomic_max_nonneg(float* addr, float v)
{
  atomicMax(reinterpret_cast<int*>(addr), __float_as_int(v));
}

/**
 * Per-level factors (see common.cuh), one warp per row, in double precision. Row `i` goes to
 * position `positions[i]` of every level's factors.
 *
 * @param residuals rotated residuals r [n_rows, padded_dim]
 * @param codes per-dimension B-bit codes [n_rows, padded_dim]
 * @param labels list of every row [n_rows]
 * @param rotated_centers rotated centroids [n_lists, padded_dim]
 * @param factors output: row `pos` of level `l` takes the float4 at `factors.row(l, pos)` (none
 *   where `factors.p[l]` is null)
 * @param max_residual_norms per-list max |r| (atomic max)
 * @param max_level0 per-list max |factor| of level 0 [n_lists, 4] (atomic max), or null
 */
RAFT_KERNEL level_factors_kernel(const float* __restrict__ residuals,
                                 const uint8_t* __restrict__ codes,
                                 const uint32_t* __restrict__ labels,
                                 const float* __restrict__ rotated_centers,
                                 int64_t n_rows,
                                 uint32_t padded_dim,
                                 level_layout layout,
                                 bool l2,
                                 const int64_t* __restrict__ positions,
                                 level_ptrs<uint8_t*> factors,
                                 float* __restrict__ max_residual_norms,
                                 float* __restrict__ max_level0)
{
  const int lane        = threadIdx.x & 31;
  const int64_t warp0   = (blockIdx.x * int64_t{blockDim.x} + threadIdx.x) >> 5;
  const int64_t n_warps = (int64_t{gridDim.x} * blockDim.x) >> 5;
  const int n_levels    = layout.n_levels;
  for (int64_t row = warp0; row < n_rows; row += n_warps) {
    const uint32_t list = labels[row];
    const int64_t pos   = positions != nullptr ? positions[row] : row;
    const float* r      = residuals + row * padded_dim;
    const uint8_t* u    = codes + row * padded_dim;
    const float* pc     = rotated_centers + int64_t{list} * padded_dim;
    double nr2 = 0, rc = 0, xs2 = 0;
    double yo[kMaxLevels] = {}, yy[kMaxLevels] = {}, yc[kMaxLevels] = {};
    for (uint32_t d = lane; d < padded_dim; d += 32) {
      const double x = r[d];
      const double c = pc[d];
      nr2 += x * x;
      rc += x * c;
      xs2 += (x + c) * (x + c);
      const uint32_t code = u[d];
#pragma unroll
      for (int l = 0; l < kMaxLevels; l++) {
        if (l < n_levels) {
          const uint32_t p = layout.prefix[l];
          const double lp  = 0.5 * static_cast<double>((1u << p) - 1u);
          const double y   = static_cast<double>(code >> (layout.total_bits - p)) - lp;
          yo[l] += y * x;
          yy[l] += y * y;
          yc[l] += y * c;
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      nr2 += __shfl_xor_sync(0xffffffffu, nr2, o);
      xs2 += __shfl_xor_sync(0xffffffffu, xs2, o);
      rc += __shfl_xor_sync(0xffffffffu, rc, o);
#pragma unroll
      for (int l = 0; l < kMaxLevels; l++) {
        yo[l] += __shfl_xor_sync(0xffffffffu, yo[l], o);
        yy[l] += __shfl_xor_sync(0xffffffffu, yy[l], o);
        yc[l] += __shfl_xor_sync(0xffffffffu, yc[l], o);
      }
    }
    if (lane == 0) {
      const double nr      = sqrt(nr2);
      const double inv_dm1 = 1.0 / sqrt(static_cast<double>(padded_dim - 1));
      for (int l = 0; l < n_levels; l++) {
        const double ny = sqrt(yy[l]);
        double fr = 0, fa = 0, fe = 0, fw = 0;
        if (!(xs2 > 0)) {
          // a zero row (r + c == 0 exactly) gets no estimate: the exact level decides its pairs
          // (under the cosine metric it is never in range)
          fe = cuda::std::numeric_limits<double>::infinity();
        } else if (nr > 0) {
          const double ip = (ny > 0) ? yo[l] / (nr * ny) : 0;
          if (ip > 1e-6) {
            fr = nr2 / yo[l];
            fe = nr * sqrt(fmax(1.0 - ip * ip, 0.0)) / ip * inv_dm1 * (1.0 + 1e-6);
            fw = fr * ny * (1.0 + 1e-6);
          } else {
            // degenerate code: no usable estimate, every pair of this row goes to the next level
            fe = cuda::std::numeric_limits<double>::infinity();
          }
        }
        if (l2) {
          fa = -nr2 - 2.0 * fr * yc[l];
          fr *= 2.0;
          fe *= 2.0;
          fw *= 2.0;
        } else {
          fa = rc - fr * yc[l];
        }
        const float4 f = make_float4(static_cast<float>(fr),
                                     static_cast<float>(fa),
                                     __double2float_ru(fe),
                                     __double2float_ru(fw));
        if (factors.p[l] != nullptr) { *reinterpret_cast<float4*>(factors.row(l, pos)) = f; }
        if (l == 0 && max_level0 != nullptr) {
          float* m = max_level0 + int64_t{list} * 4;
          atomic_max_nonneg(m + 0, fabsf(f.x));
          atomic_max_nonneg(m + 1, fabsf(f.y));
          if (isfinite(f.z)) { atomic_max_nonneg(m + 2, f.z); }
          atomic_max_nonneg(m + 3, f.w);
        }
      }
      atomic_max_nonneg(max_residual_norms + list, __double2float_ru(nr));
    }
  }
}

/*
 * fp16 level-0 factors: every component is stored as fp16(value / s), s the list's largest
 * |component| (1 when the list has none). f_error and f_w are rounded up (they only widen the
 * bound); f_rescale and f_add are rounded to nearest, and the decision adds their rounding error
 * (decode_factor_error) to its half-width. A degenerate row (infinite f_error) stays infinite.
 */

/** Per-list scales from the per-list maxima (in place). */
RAFT_KERNEL factor_scales_kernel(float* __restrict__ scales, int64_t n)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n;
       i += int64_t{gridDim.x} * blockDim.x) {
    const float m = scales[i];
    scales[i]     = m > 0.f && isfinite(m) ? m : 1.0f;
  }
}

/** fp32 level-0 factors of a batch (by batch row) to fp16 at their positions, per-list scales. */
RAFT_KERNEL factors_to_half_kernel(const float4* __restrict__ in,
                                   const uint32_t* __restrict__ labels,
                                   const int64_t* __restrict__ positions,
                                   const float* __restrict__ scales,
                                   int64_t n,
                                   half* __restrict__ out)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n;
       i += int64_t{gridDim.x} * blockDim.x) {
    const float* s = scales + int64_t{labels[i]} * 4;
    const float4 f = in[i];
    half* o        = out + positions[i] * 4;
    o[0]           = __float2half_rn(__fdiv_rn(f.x, s[0]));
    o[1]           = __float2half_rn(__fdiv_rn(f.y, s[1]));
    o[2] = isfinite(f.z) ? __float2half_ru(__fdiv_ru(f.z, s[2])) : __float2half_ru(INFINITY);
    o[3] = __float2half_ru(__fdiv_ru(f.w, s[3]));
  }
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
