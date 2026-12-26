/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Fast Hadamard Transform + Kac's-walk rotation kernels used by rotator.cu.
 * Identical arithmetic to fht.cuh, replacing the 56 per-(kLogT, kP32) non-power-of-2
 * warp kernels for kLogT in [7, 10] with 4 float4-vectorized warp-per-vector SMEM kernels.
 */

#pragma once

#include <raft/core/error.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <type_traits>
#include <utility>

namespace cuvs::preprocessing::quantize::rabitq::detail::fht {

constexpr __host__ __device__ int clog2(int val) { return val > 1 ? 1 + clog2(val >> 1) : 0; }

constexpr int coop_log_threads(int log_len)
{
  int t = log_len - 2;
  if (t < 5) t = 5;
  if (t > 8) t = 8;
  if (log_len >= 15) t = 9;
  return t;
}

template <int kCur = 5, int kMax = 15, typename Func>
inline void dispatch_log_n(int log_n, Func&& func)
{
  if (log_n == kCur) {
    func(std::integral_constant<int, kCur>{});
  } else if constexpr (kCur < kMax) {
    dispatch_log_n<kCur + 1, kMax>(log_n, std::forward<Func>(func));
  } else {
    RAFT_FAIL("fht::dispatch_log_n: unsupported log_N=%d", log_n);
  }
}

__device__ __forceinline__ float flip_sign_bit(float v, uint32_t bit)
{
  return __uint_as_float(__float_as_uint(v) ^ (bit << 31));
}

__device__ __forceinline__ float4 flip_sign_bits_f4(float4 v, uint32_t w4)
{
  v.x = flip_sign_bit(v.x, w4 & 1u);
  v.y = flip_sign_bit(v.y, (w4 >> 1) & 1u);
  v.z = flip_sign_bit(v.z, (w4 >> 2) & 1u);
  v.w = flip_sign_bit(v.w, (w4 >> 3) & 1u);
  return v;
}

template <int kLogN>
__global__ void fht_kac_rotate_warp_kernel(
  const float* input, float* output, const uint8_t* __restrict__ flip, int N, float total_scale)
{
  constexpr int kDim           = 1 << kLogN;
  constexpr int kC             = kDim / 128;
  constexpr int kLogC          = clog2(kC);
  constexpr int kWordsPerRound = kDim / 32;
  static_assert(kLogN >= 7, "warp kernel needs at least one float4 per lane");

  const int lane   = threadIdx.x & 31;
  const int vec_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (vec_id >= N) return;

  const uint32_t* flip32 = reinterpret_cast<const uint32_t*>(flip);

  const float4* vin = reinterpret_cast<const float4*>(input + (size_t)vec_id * kDim);
  float4 x[kC];
#pragma unroll
  for (int c = 0; c < kC; ++c)
    x[c] = vin[c * 32 + lane];

  const int bit_shift = 4 * (lane & 7);
  const int word_off  = lane >> 3;

#pragma unroll 1
  for (int round = 0; round < 4; ++round) {
#pragma unroll
    for (int c = 0; c < kC; ++c) {
      uint32_t w = __ldg(&flip32[round * kWordsPerRound + 4 * c + word_off]) >> bit_shift;
      x[c]       = flip_sign_bits_f4(x[c], w);
    }

#pragma unroll
    for (int c = 0; c < kC; ++c) {
      float a, b;
      a      = x[c].x;
      b      = x[c].y;
      x[c].x = a + b;
      x[c].y = a - b;
      a      = x[c].z;
      b      = x[c].w;
      x[c].z = a + b;
      x[c].w = a - b;
      a      = x[c].x;
      b      = x[c].z;
      x[c].x = a + b;
      x[c].z = a - b;
      a      = x[c].y;
      b      = x[c].w;
      x[c].y = a + b;
      x[c].w = a - b;
    }

#pragma unroll
    for (int lv = 0; lv < 5; ++lv) {
      const int mask  = 1 << lv;
      const float sgn = (lane & mask) ? -1.f : 1.f;
#pragma unroll
      for (int c = 0; c < kC; ++c) {
        float o;
        o      = __shfl_xor_sync(0xffffffff, x[c].x, mask);
        x[c].x = sgn * x[c].x + o;
        o      = __shfl_xor_sync(0xffffffff, x[c].y, mask);
        x[c].y = sgn * x[c].y + o;
        o      = __shfl_xor_sync(0xffffffff, x[c].z, mask);
        x[c].z = sgn * x[c].z + o;
        o      = __shfl_xor_sync(0xffffffff, x[c].w, mask);
        x[c].w = sgn * x[c].w + o;
      }
    }

#pragma unroll
    for (int lv = 0; lv < kLogC; ++lv) {
      const int stride = 1 << lv;
#pragma unroll
      for (int p = 0; p < kC / 2; ++p) {
        const int lo = (p / stride) * (2 * stride) + (p % stride);
        const int hi = lo + stride;
        float4 a = x[lo], b = x[hi];
        x[lo].x = a.x + b.x;
        x[lo].y = a.y + b.y;
        x[lo].z = a.z + b.z;
        x[lo].w = a.w + b.w;
        x[hi].x = a.x - b.x;
        x[hi].y = a.y - b.y;
        x[hi].z = a.z - b.z;
        x[hi].w = a.w - b.w;
      }
    }
  }

  float4* vout = reinterpret_cast<float4*>(output + (size_t)vec_id * kDim);
#pragma unroll
  for (int c = 0; c < kC; ++c) {
    float4 v;
    v.x                 = __fmul_rn(x[c].x, total_scale);
    v.y                 = __fmul_rn(x[c].y, total_scale);
    v.z                 = __fmul_rn(x[c].z, total_scale);
    v.w                 = __fmul_rn(x[c].w, total_scale);
    vout[c * 32 + lane] = v;
  }
}

// Register-resident non-power-of-2 kernel for D = 96 (kLogT = 6, T = 64 < 128).
__global__ void fht_kac_rotate_warp_nonpow2_96_kernel(const float* input,
                                                      float* output,
                                                      const uint8_t* __restrict__ flip,
                                                      int N,
                                                      float fac,
                                                      float final_scale)
{
  constexpr int kP32 = 3;
  constexpr int kP   = 96;
  constexpr int kT32 = 2;
  constexpr int kB   = 1;
  constexpr int kHF  = 1;

  const int lane   = threadIdx.x & 31;
  const int vec_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (vec_id >= N) return;

  const uint32_t* flip32 = reinterpret_cast<const uint32_t*>(flip);
  const float* vin       = input + (size_t)vec_id * kP;
  float x[kP32];
#pragma unroll
  for (int j = 0; j < kP32; ++j)
    x[j] = vin[lane + 32 * j];

#pragma unroll 1
  for (int pair = 0; pair < 2; ++pair) {
#pragma unroll
    for (int parity = 0; parity < 2; ++parity) {
      const int round = 2 * pair + parity;
#pragma unroll
      for (int j = 0; j < kP32; ++j) {
        uint32_t w = __ldg(&flip32[round * kP32 + j]);
        x[j]       = flip_sign_bit(x[j], (w >> lane) & 1u);
      }

      const int base = parity ? kB : 0;

#pragma unroll
      for (int lv = 0; lv < 5; ++lv) {
        const int mask  = 1 << lv;
        const float sgn = (lane & mask) ? -1.f : 1.f;
#pragma unroll
        for (int j = 0; j < kT32; ++j) {
          float o     = __shfl_xor_sync(0xffffffff, x[base + j], mask);
          x[base + j] = sgn * x[base + j] + o;
        }
      }

      {
        float a     = x[base];
        float b     = x[base + 1];
        x[base]     = __fmul_rn(a + b, fac);
        x[base + 1] = __fmul_rn(a - b, fac);
      }

#pragma unroll
      for (int j = 0; j < kP32; ++j) {
        const int m = (j < kHF) ? (j + kHF) : (j == kHF) ? (kP32 - 1) : (j - kHF - 1);
        float send  = (lane < 16) ? x[j] : x[m];
        float o     = __shfl_xor_sync(0xffffffff, send, 16);
        if (lane < 16)
          x[j] = (j <= kHF) ? (x[j] + o) : (o - x[j]);
        else
          x[m] = (m < kHF) ? (x[m] + o) : (o - x[m]);
      }
    }
  }

  float* vout = output + (size_t)vec_id * kP;
#pragma unroll
  for (int j = 0; j < kP32; ++j)
    vout[lane + 32 * j] = __fmul_rn(x[j], final_scale);
}

// Single float4-vectorized warp-per-vector kernel per kLogT (7..10) handling every non-power-of-2
// padded_dim in (2^kLogT, 2^(kLogT+1)), replacing 56 per-(kLogT, kP32) instantiations with
// bit-identical arithmetic. Every offset (0, padded_dim - T, padded_dim / 2) is a multiple of 4
// floats because padded_dim is a multiple of 32 and T >= 128.
template <int kLogT, int kWarpsPerBlock>
__global__ void __launch_bounds__(kWarpsPerBlock * 32)
  fht_kac_rotate_warp_smem_nonpow2_kernel(const float* input,
                                          float* output,
                                          const uint8_t* __restrict__ flip,
                                          int N,
                                          int padded_dim,
                                          float fac,
                                          float final_scale)
{
  constexpr int kT    = 1 << kLogT;
  constexpr int kC    = kT / 128;
  constexpr int kLogC = clog2(kC);
  static_assert(kLogT >= 7, "float4 warp nonpow2 kernel requires T >= 128");

  const int lane   = threadIdx.x & 31;
  const int warp   = threadIdx.x >> 5;
  const int vec_id = blockIdx.x * kWarpsPerBlock + warp;
  if (vec_id >= N) { return; }

  extern __shared__ float4 s_all4[];
  const int P4     = padded_dim >> 2;
  const int half4  = padded_dim >> 3;
  const int start4 = (padded_dim - kT) >> 2;
  const int words  = padded_dim >> 5;
  float4* s_vec4   = s_all4 + warp * P4;

  const uint32_t* flip32 = reinterpret_cast<const uint32_t*>(flip);
  const float4* vin4     = reinterpret_cast<const float4*>(input + (size_t)vec_id * padded_dim);

  const int bit_shift = 4 * (lane & 7);
  const int word_off  = lane >> 3;

  float4 x[kC];

#pragma unroll
  for (int c = 0; c < kC; ++c) {
    uint32_t w = __ldg(&flip32[4 * c + word_off]) >> bit_shift;
    x[c]       = flip_sign_bits_f4(vin4[c * 32 + lane], w);
  }
  for (int idx4 = kC * 32 + lane; idx4 < P4; idx4 += 32) {
    uint32_t w   = __ldg(&flip32[idx4 >> 3]) >> (4 * (idx4 & 7));
    s_vec4[idx4] = flip_sign_bits_f4(vin4[idx4], w);
  }

#pragma unroll 1
  for (int round = 0; round < 4; ++round) {
    const int off4 = (round & 1) ? start4 : 0;

    if (round > 0) {
#pragma unroll
      for (int c = 0; c < kC; ++c) {
        x[c] = s_vec4[off4 + c * 32 + lane];
      }
    }

#pragma unroll
    for (int c = 0; c < kC; ++c) {
      float a, b;
      a      = x[c].x;
      b      = x[c].y;
      x[c].x = a + b;
      x[c].y = a - b;
      a      = x[c].z;
      b      = x[c].w;
      x[c].z = a + b;
      x[c].w = a - b;
      a      = x[c].x;
      b      = x[c].z;
      x[c].x = a + b;
      x[c].z = a - b;
      a      = x[c].y;
      b      = x[c].w;
      x[c].y = a + b;
      x[c].w = a - b;
    }

#pragma unroll
    for (int lv = 0; lv < 5; ++lv) {
      const int mask  = 1 << lv;
      const float sgn = (lane & mask) ? -1.f : 1.f;
#pragma unroll
      for (int c = 0; c < kC; ++c) {
        float o;
        o      = __shfl_xor_sync(0xffffffff, x[c].x, mask);
        x[c].x = sgn * x[c].x + o;
        o      = __shfl_xor_sync(0xffffffff, x[c].y, mask);
        x[c].y = sgn * x[c].y + o;
        o      = __shfl_xor_sync(0xffffffff, x[c].z, mask);
        x[c].z = sgn * x[c].z + o;
        o      = __shfl_xor_sync(0xffffffff, x[c].w, mask);
        x[c].w = sgn * x[c].w + o;
      }
    }

#pragma unroll
    for (int lv = 0; lv < kLogC; ++lv) {
      const int stride = 1 << lv;
#pragma unroll
      for (int p = 0; p < kC / 2; ++p) {
        const int lo = (p / stride) * (2 * stride) + (p % stride);
        const int hi = lo + stride;
        float4 a = x[lo], b = x[hi];
        x[lo].x = a.x + b.x;
        x[lo].y = a.y + b.y;
        x[lo].z = a.z + b.z;
        x[lo].w = a.w + b.w;
        x[hi].x = a.x - b.x;
        x[hi].y = a.y - b.y;
        x[hi].z = a.z - b.z;
        x[hi].w = a.w - b.w;
      }
    }

#pragma unroll
    for (int c = 0; c < kC; ++c) {
      float4 v;
      v.x                          = __fmul_rn(x[c].x, fac);
      v.y                          = __fmul_rn(x[c].y, fac);
      v.z                          = __fmul_rn(x[c].z, fac);
      v.w                          = __fmul_rn(x[c].w, fac);
      s_vec4[off4 + c * 32 + lane] = v;
    }
    __syncwarp();

    if (round < 3) {
      const uint32_t* f_next = flip32 + (round + 1) * words;
      for (int i4 = lane; i4 < half4; i4 += 32) {
        const int j4 = i4 + half4;
        float4 a     = s_vec4[i4];
        float4 b     = s_vec4[j4];
        float4 sum   = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        float4 diff  = make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
        uint32_t w1  = __ldg(&f_next[i4 >> 3]) >> (4 * (i4 & 7));
        uint32_t w2  = __ldg(&f_next[j4 >> 3]) >> (4 * (j4 & 7));
        s_vec4[i4]   = flip_sign_bits_f4(sum, w1);
        s_vec4[j4]   = flip_sign_bits_f4(diff, w2);
      }
      __syncwarp();
    } else {
      float4* vout4 = reinterpret_cast<float4*>(output + (size_t)vec_id * padded_dim);
      for (int i4 = lane; i4 < half4; i4 += 32) {
        const int j4 = i4 + half4;
        float4 a     = s_vec4[i4];
        float4 b     = s_vec4[j4];
        vout4[i4]    = make_float4(__fmul_rn(a.x + b.x, final_scale),
                                __fmul_rn(a.y + b.y, final_scale),
                                __fmul_rn(a.z + b.z, final_scale),
                                __fmul_rn(a.w + b.w, final_scale));
        vout4[j4]    = make_float4(__fmul_rn(a.x - b.x, final_scale),
                                __fmul_rn(a.y - b.y, final_scale),
                                __fmul_rn(a.z - b.z, final_scale),
                                __fmul_rn(a.w - b.w, final_scale));
      }
    }
  }
}

template <int kLogN>
__global__ void __launch_bounds__(1 << coop_log_threads(kLogN)) fht_kac_rotate_coop_kernel(
  const float* input, float* output, const uint8_t* __restrict__ flip, int N, float total_scale)
{
  constexpr int kDim   = 1 << kLogN;
  constexpr int kLogT  = coop_log_threads(kLogN);
  constexpr int kLogW  = kLogT - 5;
  constexpr int kLogS  = kLogN - kLogW;
  constexpr int kS     = 1 << kLogS;
  constexpr int kE     = (kS >= 32) ? (kS / 32) : 1;
  constexpr int kShfl  = (kLogS < 5) ? kLogS : 5;
  constexpr int kRegLv = (kLogS > 5) ? (kLogS - 5) : 0;
  static_assert(kLogS >= 3, "slice must hold at least 8 elements");

  const int lane   = threadIdx.x & 31;
  const int w      = threadIdx.x >> 5;
  const int vec_id = blockIdx.x;
  if (vec_id >= N) return;

  extern __shared__ float s_vec[];

  const uint32_t* flip32 = reinterpret_cast<const uint32_t*>(flip);
  const float* vin       = input + (size_t)vec_id * kDim;
  float* vout            = output + (size_t)vec_id * kDim;
  const int sbase        = w * kS;

  float x[kE];
#pragma unroll
  for (int j = 0; j < kE; ++j)
    x[j] = (kS >= 32 || lane < kS) ? vin[sbase + lane + 32 * j] : 0.f;

  for (int round = 0; round < 4; ++round) {
#pragma unroll
    for (int j = 0; j < kE; ++j) {
      if (kS >= 32 || lane < kS) {
        const int b         = round * kDim + sbase + 32 * j + lane;
        const uint32_t word = __ldg(&flip32[b >> 5]);
        x[j]                = flip_sign_bit(x[j], (word >> (b & 31)) & 1u);
      }
    }

#pragma unroll
    for (int lv = 0; lv < kShfl; ++lv) {
      const int mask  = 1 << lv;
      const float sgn = (lane & mask) ? -1.f : 1.f;
#pragma unroll
      for (int j = 0; j < kE; ++j) {
        float o = __shfl_xor_sync(0xffffffff, x[j], mask);
        x[j]    = sgn * x[j] + o;
      }
    }

#pragma unroll
    for (int lv = 0; lv < kRegLv; ++lv) {
      const int stride = 1 << lv;
#pragma unroll
      for (int g = 0; g < kE; g += 2 * stride) {
#pragma unroll
        for (int m = 0; m < stride; ++m) {
          const int lo = g + m, hi = lo + stride;
          float a = x[lo], b = x[hi];
          x[lo] = a + b;
          x[hi] = a - b;
        }
      }
    }

    if constexpr (kLogW > 0) {
      for (int m = 0; m < kLogW; ++m) {
#pragma unroll
        for (int j = 0; j < kE; ++j)
          s_vec[sbase + lane + 32 * j] = x[j];
        __syncthreads();
        const float sgn = (w & (1 << m)) ? -1.f : 1.f;
        const int pbase = (w ^ (1 << m)) * kS;
#pragma unroll
        for (int j = 0; j < kE; ++j) {
          float o = s_vec[pbase + lane + 32 * j];
          x[j]    = sgn * x[j] + o;
        }
        __syncthreads();
      }
    }
  }

#pragma unroll
  for (int j = 0; j < kE; ++j) {
    if (kS >= 32 || lane < kS) vout[sbase + lane + 32 * j] = __fmul_rn(x[j], total_scale);
  }
}

template <int kLogTrunc>
__global__ void __launch_bounds__(1 << coop_log_threads(kLogTrunc))
  fht_kac_rotate_coop_nonpow2_kernel(const float* input,
                                     float* output,
                                     const uint8_t* __restrict__ flip,
                                     int N,
                                     int padded_dim,
                                     float fac,
                                     float final_scale)
{
  constexpr int kTrunc    = 1 << kLogTrunc;
  constexpr int kLogT     = coop_log_threads(kLogTrunc);
  constexpr int kNThreads = 1 << kLogT;
  constexpr int kLogW     = kLogT - 5;
  constexpr int kLogS     = kLogTrunc - kLogW;
  constexpr int kS        = 1 << kLogS;
  constexpr int kE        = (kS >= 32) ? (kS / 32) : 1;
  constexpr int kShfl     = (kLogS < 5) ? kLogS : 5;
  constexpr int kRegLv    = (kLogS > 5) ? (kLogS - 5) : 0;
  static_assert(kLogS >= 3, "slice must hold at least 8 elements");

  const int lane   = threadIdx.x & 31;
  const int w      = threadIdx.x >> 5;
  const int tid    = threadIdx.x;
  const int vec_id = blockIdx.x;
  if (vec_id >= N) return;

  extern __shared__ float s_vec[];

  const uint32_t* flip32 = reinterpret_cast<const uint32_t*>(flip);
  const int P            = padded_dim;
  const int words        = P / 32;
  const int half         = P / 2;
  const int start        = P - kTrunc;

  uint32_t* s_flip = reinterpret_cast<uint32_t*>(s_vec + P + kTrunc);
  for (int i = tid; i < 4 * words; i += kNThreads)
    s_flip[i] = flip32[i];

  const float* vin = input + (size_t)vec_id * P;
  for (int i = tid; i < P; i += kNThreads)
    s_vec[i] = vin[i];
  __syncthreads();

  for (int round = 0; round < 4; ++round) {
    for (int i = tid; i < P; i += kNThreads) {
      const uint32_t word = s_flip[round * words + (i >> 5)];
      s_vec[i]            = flip_sign_bit(s_vec[i], (word >> (i & 31)) & 1u);
    }
    __syncthreads();

    const int off   = (round & 1) ? start : 0;
    const int sbase = off + w * kS;
    float x[kE];
#pragma unroll
    for (int j = 0; j < kE; ++j)
      x[j] = (kS >= 32 || lane < kS) ? s_vec[sbase + lane + 32 * j] : 0.f;

#pragma unroll
    for (int lv = 0; lv < kShfl; ++lv) {
      const int mask  = 1 << lv;
      const float sgn = (lane & mask) ? -1.f : 1.f;
#pragma unroll
      for (int j = 0; j < kE; ++j) {
        float o = __shfl_xor_sync(0xffffffff, x[j], mask);
        x[j]    = sgn * x[j] + o;
      }
    }

#pragma unroll
    for (int lv = 0; lv < kRegLv; ++lv) {
      const int stride = 1 << lv;
#pragma unroll
      for (int g = 0; g < kE; g += 2 * stride) {
#pragma unroll
        for (int m = 0; m < stride; ++m) {
          const int lo = g + m, hi = lo + stride;
          float a = x[lo], b = x[hi];
          x[lo] = a + b;
          x[hi] = a - b;
        }
      }
    }

    if constexpr (kLogW > 0) {
      for (int m = 0; m < kLogW; ++m) {
        const bool to_scratch = ((kLogW - 1 - m) & 1) == 0;
        const int pub         = to_scratch ? (P + w * kS) : sbase;
#pragma unroll
        for (int j = 0; j < kE; ++j)
          s_vec[pub + lane + 32 * j] = x[j];
        __syncthreads();
        const float sgn = (w & (1 << m)) ? -1.f : 1.f;
        const int pbase = (to_scratch ? P : off) + (w ^ (1 << m)) * kS;
#pragma unroll
        for (int j = 0; j < kE; ++j) {
          float o = s_vec[pbase + lane + 32 * j];
          x[j]    = sgn * x[j] + o;
        }
      }
    }

#pragma unroll
    for (int j = 0; j < kE; ++j) {
      if (kS >= 32 || lane < kS) s_vec[sbase + lane + 32 * j] = __fmul_rn(x[j], fac);
    }
    __syncthreads();

    for (int i = tid; i < half; i += kNThreads) {
      float a = s_vec[i], b = s_vec[i + half];
      s_vec[i]        = a + b;
      s_vec[i + half] = a - b;
    }
    __syncthreads();
  }

  float* vout = output + (size_t)vec_id * P;
  for (int i = tid; i < P; i += kNThreads)
    vout[i] = __fmul_rn(s_vec[i], final_scale);
}

constexpr int kWarpPathMinN    = 1000;
constexpr int kWarpKernelBlock = 256;

inline int warp_path_min_n()
{
  const char* e = std::getenv("RABITQ_FHT_WARP_MIN_N");
  return e ? std::atoi(e) : kWarpPathMinN;
}

template <int kLogN>
inline void launch_warp_rotate(const float* input,
                               float* output,
                               const uint8_t* flip,
                               int N,
                               float total_scale,
                               cudaStream_t stream)
{
  const int vecs_per_block = kWarpKernelBlock / 32;
  const int grid           = (N + vecs_per_block - 1) / vecs_per_block;
  fht_kac_rotate_warp_kernel<kLogN>
    <<<grid, kWarpKernelBlock, 0, stream>>>(input, output, flip, N, total_scale);
  RAFT_CUDA_TRY(cudaGetLastError());
}

template <int kLogN>
inline void launch_coop_rotate(const float* input,
                               float* output,
                               const uint8_t* flip,
                               int N,
                               float total_scale,
                               cudaStream_t stream)
{
  constexpr int kThreads = 1 << coop_log_threads(kLogN);
  constexpr int kLogW    = coop_log_threads(kLogN) - 5;
  const int smem         = (kLogW > 0) ? (1 << kLogN) * (int)sizeof(float) : 0;
  auto kernel            = &fht_kac_rotate_coop_kernel<kLogN>;
  if (smem >= 48 * 1024)
    RAFT_CUDA_TRY(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  kernel<<<N, kThreads, smem, stream>>>(input, output, flip, N, total_scale);
  RAFT_CUDA_TRY(cudaGetLastError());
}

template <int kLogTrunc>
inline void launch_coop_rotate_nonpow2(const float* input,
                                       float* output,
                                       const uint8_t* flip,
                                       int N,
                                       int padded_dim,
                                       float fac,
                                       float final_scale,
                                       cudaStream_t stream)
{
  constexpr int kThreads = 1 << coop_log_threads(kLogTrunc);
  const int smem = (padded_dim + (1 << kLogTrunc)) * (int)sizeof(float) + 4 * (padded_dim / 8);
  auto kernel    = &fht_kac_rotate_coop_nonpow2_kernel<kLogTrunc>;
  if (smem >= 48 * 1024)
    RAFT_CUDA_TRY(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  kernel<<<N, kThreads, smem, stream>>>(input, output, flip, N, padded_dim, fac, final_scale);
  RAFT_CUDA_TRY(cudaGetLastError());
}

inline bool warp_nonpow2_eligible(int log_trunc, int padded_dim)
{
  if (log_trunc < 6 || log_trunc > 10) return false;
  const int T = 1 << log_trunc;
  return padded_dim > T && padded_dim < 2 * T && padded_dim % 32 == 0 && padded_dim <= 2048;
}

inline void dispatch_fused_rotate(const float* input,
                                  float* output,
                                  const uint8_t* flip,
                                  int N,
                                  int log_N,
                                  float total_scale,
                                  cudaStream_t stream)
{
  if (N <= 0) return;
  if (log_N >= 7 && log_N <= 11 && N >= warp_path_min_n()) {
    dispatch_log_n<7, 11>(log_N, [&](auto K) {
      launch_warp_rotate<K.value>(input, output, flip, N, total_scale, stream);
    });
    return;
  }
  dispatch_log_n(log_N, [&](auto K) {
    launch_coop_rotate<K.value>(input, output, flip, N, total_scale, stream);
  });
}

inline void dispatch_fused_rotate_nonpow2(const float* input,
                                          float* output,
                                          const uint8_t* flip,
                                          int N,
                                          int log_trunc,
                                          int padded_dim,
                                          float fac,
                                          float final_scale,
                                          cudaStream_t stream)
{
  if (N <= 0) return;
  if (warp_nonpow2_eligible(log_trunc, padded_dim) && N >= warp_path_min_n()) {
    if (log_trunc == 6) {
      const int vecs_per_block = kWarpKernelBlock / 32;
      const int grid           = (N + vecs_per_block - 1) / vecs_per_block;
      fht_kac_rotate_warp_nonpow2_96_kernel<<<grid, kWarpKernelBlock, 0, stream>>>(
        input, output, flip, N, fac, final_scale);
      RAFT_CUDA_TRY(cudaGetLastError());
      return;
    }
    const bool aligned_16 =
      ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(output)) & 15u) == 0;
    if (aligned_16) {
      constexpr int kWarpsPerBlock = 4;
      const int grid               = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
      const int smem               = kWarpsPerBlock * padded_dim * static_cast<int>(sizeof(float));
      dispatch_log_n<7, 10>(log_trunc, [&](auto KT) {
        fht_kac_rotate_warp_smem_nonpow2_kernel<KT.value, kWarpsPerBlock>
          <<<grid, kWarpsPerBlock * 32, smem, stream>>>(
            input, output, flip, N, padded_dim, fac, final_scale);
        RAFT_CUDA_TRY(cudaGetLastError());
      });
      return;
    }
  }
  dispatch_log_n(log_trunc, [&](auto K) {
    launch_coop_rotate_nonpow2<K.value>(
      input, output, flip, N, padded_dim, fac, final_scale, stream);
  });
}

}  // namespace cuvs::preprocessing::quantize::rabitq::detail::fht
