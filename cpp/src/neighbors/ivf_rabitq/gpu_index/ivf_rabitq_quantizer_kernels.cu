/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../defines.hpp"
#include "../utils/reductions.cuh"

#include <cub/block/block_reduce.cuh>
#include <cuda/functional>
#include <cuda_runtime_api.h>
#include <curand_philox4x32_x.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::ivf_rabitq::detail {

namespace {

static __constant__ float d_kTightStart_opt[9] = {
  0.0f,
  0.15f,
  0.20f,
  0.52f,
  0.59f,
  0.71f,
  0.75f,
  0.77f,
  0.81f,
};

struct RescaleCandidate {
  float ip;
  float t;
};

struct RescaleArgmaxOp {
  __device__ __forceinline__ RescaleCandidate operator()(const RescaleCandidate& a,
                                                         const RescaleCandidate& b) const
  {
    return (b.ip > a.ip) ? b : a;
  }
};

template <unsigned int BlockSize>
__device__ __forceinline__ float block_reduce_sum_f32(float v)
{
  using BlockReduce = cub::BlockReduce<float, static_cast<int>(BlockSize)>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  float out = BlockReduce(temp_storage).Sum(v);
  __syncthreads();
  return out;
}

template <unsigned int BlockSize>
__device__ __forceinline__ FloatSumN<4> block_reduce_sum4_f32(float v0,
                                                              float v1,
                                                              float v2,
                                                              float v3)
{
  using BlockReduce = cub::BlockReduce<FloatSumN<4>, static_cast<int>(BlockSize)>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  FloatSumN<4> out = BlockReduce(temp_storage).Sum(FloatSumN<4>{{v0, v1, v2, v3}});
  __syncthreads();
  return out;
}

template <unsigned int BlockSize>
__device__ __forceinline__ float block_reduce_max_f32(float v)
{
  using BlockReduce = cub::BlockReduce<float, static_cast<int>(BlockSize)>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  float out = BlockReduce(temp_storage).Reduce(v, cuda::maximum<>{});
  __syncthreads();
  return out;
}

template <unsigned int BlockSize>
__device__ __forceinline__ RescaleCandidate block_reduce_argmax(RescaleCandidate v)
{
  using BlockReduce = cub::BlockReduce<RescaleCandidate, static_cast<int>(BlockSize)>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  RescaleCandidate out = BlockReduce(temp_storage).Reduce(v, RescaleArgmaxOp{});
  __syncthreads();
  return out;
}

template <unsigned int BlockSize>
__global__ void subtract_normalize_binarize_kernel(const float* __restrict__ d_XP,
                                                   const float* __restrict__ d_CP,
                                                   float* d_XP_residuals,
                                                   float* d_XP_norm,
                                                   int* d_bin_XP,
                                                   size_t num_points,
                                                   size_t D)
{
  const size_t row = blockIdx.x;
  if (row >= num_points) { return; }

  extern __shared__ float s_mem[];
  float* s_partials = s_mem;

  const int tid_in_block = threadIdx.x;
  float thread_sum_sq    = 0.0f;

  for (size_t j = tid_in_block; j < D; j += BlockSize) {
    const float residual = d_XP[row * D + j] - d_CP[j];
    thread_sum_sq += residual * residual;
    d_XP_residuals[row * D + j] = residual;
  }

  s_partials[tid_in_block] = thread_sum_sq;
  __syncthreads();

  for (unsigned int s = BlockSize / 2; s > 0; s >>= 1) {
    if (tid_in_block < s) { s_partials[tid_in_block] += s_partials[tid_in_block + s]; }
    __syncthreads();
  }

  if (tid_in_block == 0) { s_partials[0] = sqrtf(s_partials[0]); }
  __syncthreads();

  const float norm = s_partials[0];
  if (norm > 0.0f) {
    for (size_t j = tid_in_block; j < D; j += BlockSize) {
      const float residual   = d_XP_residuals[row * D + j];
      const float norm_val   = residual / norm;
      d_XP_norm[row * D + j] = norm_val;
      d_bin_XP[row * D + j]  = (norm_val > 0.0f) ? 1 : 0;
    }
  } else {
    for (size_t j = tid_in_block; j < D; j += BlockSize) {
      d_XP_norm[row * D + j] = 0.0f;
      d_bin_XP[row * D + j]  = 0;
    }
  }
}

__global__ void gather_and_pad_kernel(const float* __restrict__ d_data,
                                      const PID* __restrict__ d_IDs,
                                      const float* __restrict__ d_centroid,
                                      float* d_X_and_C_pad,
                                      size_t num_points,
                                      size_t DIM,
                                      size_t D)
{
  const size_t global_idx     = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total_elements = (num_points + 1) * D;
  if (global_idx < total_elements) {
    const size_t row_idx = global_idx / D;
    const size_t col_idx = global_idx % D;
    if (row_idx < num_points) {
      if (col_idx < DIM) {
        const size_t src_row = (d_IDs != nullptr) ? static_cast<size_t>(d_IDs[row_idx]) : row_idx;
        d_X_and_C_pad[global_idx] = d_data[src_row * DIM + col_idx];
      } else {
        d_X_and_C_pad[global_idx] = 0.0f;
      }
    } else {
      d_X_and_C_pad[global_idx] = (col_idx < DIM) ? d_centroid[col_idx] : 0.0f;
    }
  }
}

template <unsigned int BlockSize>
__global__ void pack_and_compute_factors_kernel(const float* __restrict__ d_centroid,
                                                const int* __restrict__ d_bin_XP,
                                                const float* __restrict__ d_XP,
                                                float kConstEpsilon,
                                                size_t N,
                                                size_t D,
                                                float* __restrict__ d_factors,
                                                uint32_t* __restrict__ d_packed_code)
{
  const size_t row = blockIdx.x;
  if (row >= N) { return; }

  float l2_sqr = 0.f, ip_resi_xucb = 0.f, ip_cent_xucb = 0.f, xu_sq = 0.f;
  for (size_t d = threadIdx.x; d < D; d += blockDim.x) {
    const float res = d_XP[row * D + d];
    const float xu  = static_cast<float>(d_bin_XP[row * D + d]) - 0.5f;
    const float c   = d_centroid[d];
    l2_sqr += res * res;
    ip_resi_xucb += res * xu;
    ip_cent_xucb += c * xu;
    xu_sq += xu * xu;
  }

  const FloatSumN<4> sums =
    block_reduce_sum4_f32<BlockSize>(l2_sqr, ip_resi_xucb, ip_cent_xucb, xu_sq);
  l2_sqr       = sums.v[0];
  ip_resi_xucb = sums.v[1];
  ip_cent_xucb = sums.v[2];
  xu_sq        = sums.v[3];

  if (threadIdx.x == 0) {
    if (ip_resi_xucb == 0.0f) { ip_resi_xucb = INFINITY; }
    const float l2_norm   = sqrtf(fmaxf(l2_sqr, 0.f));
    const float denom     = ip_resi_xucb;
    const float fadd      = l2_sqr + 2.f * l2_sqr * (ip_cent_xucb / denom);
    const float frescale  = -2.f * l2_sqr / denom;
    const float ratio     = (l2_sqr * xu_sq) / (denom * denom);
    const float inner     = fmaxf((ratio - 1.f) / fmaxf(static_cast<float>(D - 1), 1.f), 0.f);
    const float tmp_error = l2_norm * kConstEpsilon * sqrtf(inner);
    const size_t base     = 3 * row;
    d_factors[base + 0]   = fadd;
    d_factors[base + 1]   = frescale;
    d_factors[base + 2]   = 2.f * tmp_error;
  }

  __syncthreads();

  const size_t blocks_per_point = D / 32;
  for (size_t block_id = threadIdx.x; block_id < blocks_per_point; block_id += blockDim.x) {
    uint32_t cur = 0;
    for (int i = 0; i < 32; i++) {
      const int bit = d_bin_XP[row * D + block_id * 32 + i];
      cur |= (static_cast<uint32_t>(bit) << (31 - i));
    }
    d_packed_code[block_id * N + row] = cur;
  }
}

template <unsigned int BlockSize>
__device__ void pack_exrabitq_codes_shared(
  const uint8_t* s_tmp_code, uint8_t* out_ptr, int D, int EX_BITS, int tid)
{
  const int long_code_length = (D * EX_BITS + 7) / 8;
  if (EX_BITS == 8) {
    for (int j = tid; j < D; j += BlockSize) {
      out_ptr[j] = s_tmp_code[j];
    }
    return;
  }
  const int num_codes_to_read = (8 + EX_BITS - 2) / EX_BITS + 1;
  for (int out_byte_idx = tid; out_byte_idx < long_code_length; out_byte_idx += BlockSize) {
    const int start_bit      = out_byte_idx * 8;
    const int start_code_idx = start_bit / EX_BITS;
    const int bit_offset     = start_bit % EX_BITS;
    uint64_t bit_buffer      = 0;
    for (int k = 0; k < num_codes_to_read; ++k) {
      bit_buffer <<= EX_BITS;
      if (start_code_idx + k < D) {
        bit_buffer |= static_cast<uint64_t>(s_tmp_code[start_code_idx + k]);
      }
    }
    const int total_bits_in_buffer = num_codes_to_read * EX_BITS;
    const int shift                = total_bits_in_buffer - bit_offset - 8;
    out_ptr[out_byte_idx]          = (shift >= 0) ? static_cast<uint8_t>(bit_buffer >> shift) : 0;
  }
}

template <unsigned int BlockSize>
__device__ float compute_best_rescale_parallel(float* s_xp_norm, int D, int EX_BITS)
{
  __shared__ float s_max_o, s_coarse_t, s_fine_t;

  const int tid        = threadIdx.x;
  constexpr float kEps = 1e-5f;
  constexpr int kNEnum = 10;

  float local_max = 0.0f;
  for (int i = tid; i < D; i += BlockSize) {
    local_max = fmaxf(local_max, fabsf(s_xp_norm[i]));
  }
  const float block_max = block_reduce_max_f32<BlockSize>(local_max);
  if (tid == 0) { s_max_o = block_max; }
  __syncthreads();
  const float max_o = s_max_o;
  if (max_o < kEps) { return 1.0f; }

  const float t_end   = static_cast<float>((1 << EX_BITS) - 1 + kNEnum) / max_o;
  const float t_start = t_end * d_kTightStart_opt[EX_BITS];

  constexpr int COARSE_SAMPLES = 64;
  float best_coarse_ip         = 0.0f;
  float best_coarse_t          = t_start;

  for (int i = tid; i < COARSE_SAMPLES; i += BlockSize) {
    const float t         = t_start + (t_end - t_start) * i / (COARSE_SAMPLES - 1);
    float numerator       = 0.0f;
    float sqr_denominator = static_cast<float>(D) * 0.25f;
    for (int j = 0; j < D; j++) {
      const float val     = fabsf(s_xp_norm[j]);
      const int quantized = min(static_cast<int>((t * val) + kEps), (1 << EX_BITS) - 1);
      numerator += (quantized + 0.5f) * val;
      sqr_denominator += quantized * quantized + quantized;
    }
    const float ip = numerator / sqrtf(sqr_denominator);
    if (ip > best_coarse_ip) {
      best_coarse_ip = ip;
      best_coarse_t  = t;
    }
  }

  const RescaleCandidate coarse_best =
    block_reduce_argmax<BlockSize>(RescaleCandidate{best_coarse_ip, best_coarse_t});
  if (tid == 0) { s_coarse_t = coarse_best.t; }
  __syncthreads();

  const float center_t   = s_coarse_t;
  const float range      = (t_end - t_start) / COARSE_SAMPLES;
  const float fine_start = fmaxf(t_start, center_t - range);
  const float fine_end   = fminf(t_end, center_t + range);

  constexpr int FINE_SAMPLES = 32;
  float best_fine_ip         = 0.0f;
  float best_fine_t          = center_t;

  for (int i = tid; i < FINE_SAMPLES; i += BlockSize) {
    const float t         = fine_start + (fine_end - fine_start) * i / (FINE_SAMPLES - 1);
    float numerator       = 0.0f;
    float sqr_denominator = static_cast<float>(D) * 0.25f;
    for (int j = 0; j < D; j++) {
      const float val     = fabsf(s_xp_norm[j]);
      const int quantized = min(static_cast<int>((t * val) + kEps), (1 << EX_BITS) - 1);
      numerator += (quantized + 0.5f) * val;
      sqr_denominator += quantized * quantized + quantized;
    }
    const float ip = numerator / sqrtf(sqr_denominator);
    if (ip > best_fine_ip) {
      best_fine_ip = ip;
      best_fine_t  = t;
    }
  }

  const RescaleCandidate fine_best =
    block_reduce_argmax<BlockSize>(RescaleCandidate{best_fine_ip, best_fine_t});
  if (tid == 0) { s_fine_t = fine_best.t; }
  __syncthreads();
  return s_fine_t;
}

template <unsigned int BlockSize, bool UseFast>
__global__ void exrabitq_fused_batch_kernel(const int* __restrict__ d_bin_XP,
                                            const float* __restrict__ d_XP_norm,
                                            const float* __restrict__ d_XP,
                                            const float* __restrict__ d_centroid,
                                            size_t num_points,
                                            size_t D,
                                            size_t EX_BITS,
                                            float const_scaling_factor,
                                            uint8_t* d_long_code,
                                            float* d_ex_factor)
{
  const size_t row = blockIdx.x;
  if (row >= num_points) { return; }

  extern __shared__ float s_mem[];
  float* s_xp_norm    = s_mem;
  uint8_t* s_tmp_code = reinterpret_cast<uint8_t*>(s_xp_norm + D);
  const int tid       = threadIdx.x;

  for (size_t j = tid; j < D; j += BlockSize) {
    s_xp_norm[j] = d_XP_norm[row * D + j];
  }
  if constexpr (!UseFast) {
    __syncthreads();
    const_scaling_factor = compute_best_rescale_parallel<BlockSize>(
      s_xp_norm, static_cast<int>(D), static_cast<int>(EX_BITS));
  }

  const int mask          = (1 << EX_BITS) - 1;
  float thread_ipnorm_sum = 0.0f;

  for (size_t j = tid; j < D; j += BlockSize) {
    const float val = fabsf(s_xp_norm[j]);
    int code_val    = static_cast<int>((const_scaling_factor * val) + 1e-5f);
    if (code_val >= (1 << EX_BITS)) { code_val = (1 << EX_BITS) - 1; }
    s_tmp_code[j] = static_cast<uint8_t>(code_val);
    thread_ipnorm_sum += (code_val + 0.5f) * val;
  }

  for (size_t j = tid; j < D; j += BlockSize) {
    if (d_bin_XP[row * D + j] == 0) {
      s_tmp_code[j] = static_cast<uint8_t>((~s_tmp_code[j]) & mask);
    }
  }

  const float total_ipnorm = block_reduce_sum_f32<BlockSize>(thread_ipnorm_sum);
  float ip_norm_inv        = 1.0f;
  if (tid == 0) {
    const float inv = 1.0f / total_ipnorm;
    ip_norm_inv     = isfinite(inv) ? inv : 1.0f;
  }
  ip_norm_inv = __shfl_sync(0xffffffffu, ip_norm_inv, 0);

  float l2_sqr = 0.f, ip_resi_xucb = 0.f, ip_cent_xucb = 0.f, xu_sq = 0.f;
  for (size_t j = tid; j < D; j += BlockSize) {
    const float res = d_XP[row * D + j];
    int xu_pre      = s_tmp_code[j];
    xu_pre += static_cast<int>(res >= 0) << EX_BITS;
    const float xu = static_cast<float>(xu_pre) - (static_cast<float>(1 << EX_BITS) - 0.5f);
    const float c  = d_centroid[j];
    l2_sqr += res * res;
    ip_resi_xucb += res * xu;
    ip_cent_xucb += c * xu;
    xu_sq += xu * xu;
  }

  const FloatSumN<4> sums =
    block_reduce_sum4_f32<BlockSize>(l2_sqr, ip_resi_xucb, ip_cent_xucb, xu_sq);
  l2_sqr       = sums.v[0];
  ip_resi_xucb = sums.v[1];
  ip_cent_xucb = sums.v[2];

  if (tid == 0) {
    float denom = ip_resi_xucb;
    if (denom == 0.0f) { denom = INFINITY; }
    const float l2_norm   = sqrtf(fmaxf(l2_sqr, 0.f));
    const float fadd      = l2_sqr + 2.f * l2_sqr * ip_cent_xucb / denom;
    const float frescale  = -2.f * l2_norm * ip_norm_inv;
    const size_t base     = 2 * row;
    d_ex_factor[base + 0] = fadd;
    d_ex_factor[base + 1] = frescale;
  }

  __syncthreads();
  const int long_code_length = static_cast<int>((D * EX_BITS + 7) / 8);
  pack_exrabitq_codes_shared<BlockSize>(s_tmp_code,
                                        d_long_code + row * long_code_length,
                                        static_cast<int>(D),
                                        static_cast<int>(EX_BITS),
                                        tid);
}

template <unsigned int BlockSize>
__global__ void fully_fused_rescale_kernel(
  float* __restrict__ output_factors, int rows, int cols, int ex_bits, unsigned long long seed)
{
  const int row_id = blockIdx.x;
  if (row_id >= rows) { return; }

  const int tid        = threadIdx.x;
  const int block_size = blockDim.x;

  extern __shared__ float shared_mem[];
  float* row_data = shared_mem;

  const uint64_t thread_seq =
    static_cast<uint64_t>(row_id) * static_cast<uint64_t>(block_size) + tid;
  uint2 key;
  key.x                  = static_cast<uint32_t>(seed & 0xFFFFFFFFu);
  key.y                  = static_cast<uint32_t>(seed >> 32);
  constexpr float kScale = 2.3283064365386963e-10f;
  constexpr float kTwoPi = 6.2831853071795864769f;

  uint32_t ctr_idx = 0;
  float local_sum  = 0.0f;
  for (int i = tid; i < cols; i += 2 * block_size) {
    uint4 ctr;
    ctr.x           = static_cast<uint32_t>(thread_seq & 0xFFFFFFFFu);
    ctr.y           = static_cast<uint32_t>(thread_seq >> 32);
    ctr.z           = ctr_idx++;
    ctr.w           = 0u;
    const uint4 r   = curand_Philox4x32_10(ctr, key);
    const float u1  = (static_cast<float>(r.x) + 0.5f) * kScale;
    const float u2  = (static_cast<float>(r.y) + 0.5f) * kScale;
    const float rad = sqrtf(-2.0f * logf(u1));
    float s, c;
    sincosf(kTwoPi * u2, &s, &c);
    const float z0 = rad * c;
    const float z1 = rad * s;

    row_data[i] = z0;
    local_sum += z0 * z0;
    if (i + block_size < cols) {
      row_data[i + block_size] = z1;
      local_sum += z1 * z1;
    }
  }

  const float norm_squared = block_reduce_sum_f32<BlockSize>(local_sum);
  __shared__ float inv_norm;
  if (tid == 0) { inv_norm = rsqrtf(norm_squared); }
  __syncthreads();

  for (int i = tid; i < cols; i += block_size) {
    row_data[i] = fabsf(row_data[i] * inv_norm);
  }
  __syncthreads();

  const float rescale_factor = compute_best_rescale_parallel<BlockSize>(row_data, cols, ex_bits);
  if (tid == 0) { output_factors[row_id] = rescale_factor; }
}

}  // namespace

cudaError_t launch_gather_and_pad_raw(cudaStream_t stream,
                                      const float* d_data,
                                      const PID* d_IDs,
                                      const float* d_centroid,
                                      float* d_X_and_C_pad,
                                      size_t num_points,
                                      size_t DIM,
                                      size_t D)
{
  const size_t total = (num_points + 1) * D;
  if (total == 0) { return cudaSuccess; }
  constexpr int kBlock = 256;
  const uint32_t grid  = static_cast<uint32_t>((total + kBlock - 1) / kBlock);
  gather_and_pad_kernel<<<grid, kBlock, 0, stream>>>(
    d_data, d_IDs, d_centroid, d_X_and_C_pad, num_points, DIM, D);
  return cudaPeekAtLastError();
}

cudaError_t launch_subtract_normalize_binarize_raw(cudaStream_t stream,
                                                   const float* d_XP,
                                                   const float* d_CP,
                                                   float* d_XP_residuals,
                                                   float* d_XP_norm,
                                                   int* d_bin_XP,
                                                   size_t num_points,
                                                   size_t D)
{
  if (num_points == 0) { return cudaSuccess; }
  constexpr unsigned int kBlock = 256;
  const size_t smem             = kBlock * sizeof(float);
  subtract_normalize_binarize_kernel<kBlock>
    <<<static_cast<uint32_t>(num_points), kBlock, smem, stream>>>(
      d_XP, d_CP, d_XP_residuals, d_XP_norm, d_bin_XP, num_points, D);
  return cudaPeekAtLastError();
}

cudaError_t launch_pack_and_compute_factors_raw(cudaStream_t stream,
                                                const float* d_centroid,
                                                const int* d_bin_XP,
                                                const float* d_XP,
                                                float kConstEpsilon,
                                                size_t N,
                                                size_t D,
                                                float* d_factors,
                                                uint32_t* d_packed_code)
{
  if (N == 0) { return cudaSuccess; }
  constexpr unsigned int kBlock = 256;
  pack_and_compute_factors_kernel<kBlock><<<static_cast<uint32_t>(N), kBlock, 0, stream>>>(
    d_centroid, d_bin_XP, d_XP, kConstEpsilon, N, D, d_factors, d_packed_code);
  return cudaPeekAtLastError();
}

cudaError_t launch_exrabitq_fused_batch_raw(cudaStream_t stream,
                                            bool use_fast,
                                            const int* d_bin_XP,
                                            const float* d_XP_norm,
                                            const float* d_XP,
                                            const float* d_centroid,
                                            size_t num_points,
                                            size_t D,
                                            size_t EX_BITS,
                                            float const_scaling_factor,
                                            uint8_t* d_long_code,
                                            float* d_ex_factor)
{
  if (num_points == 0) { return cudaSuccess; }
  constexpr unsigned int kBlock = 256;
  const size_t smem             = D * sizeof(float) + D * sizeof(uint8_t) + kBlock * sizeof(float);
  if (use_fast) {
    if (smem > 48000) {
      cudaError_t err = cudaFuncSetAttribute(exrabitq_fused_batch_kernel<kBlock, true>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             smem);
      if (err != cudaSuccess) { return err; }
    }
    exrabitq_fused_batch_kernel<kBlock, true>
      <<<static_cast<uint32_t>(num_points), kBlock, smem, stream>>>(d_bin_XP,
                                                                    d_XP_norm,
                                                                    d_XP,
                                                                    d_centroid,
                                                                    num_points,
                                                                    D,
                                                                    EX_BITS,
                                                                    const_scaling_factor,
                                                                    d_long_code,
                                                                    d_ex_factor);
  } else {
    if (smem > 48000) {
      cudaError_t err = cudaFuncSetAttribute(exrabitq_fused_batch_kernel<kBlock, false>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             smem);
      if (err != cudaSuccess) { return err; }
    }
    exrabitq_fused_batch_kernel<kBlock, false>
      <<<static_cast<uint32_t>(num_points), kBlock, smem, stream>>>(d_bin_XP,
                                                                    d_XP_norm,
                                                                    d_XP,
                                                                    d_centroid,
                                                                    num_points,
                                                                    D,
                                                                    EX_BITS,
                                                                    const_scaling_factor,
                                                                    d_long_code,
                                                                    d_ex_factor);
  }
  return cudaPeekAtLastError();
}

cudaError_t launch_fully_fused_rescale_raw(cudaStream_t stream,
                                           int block_size,
                                           size_t smem,
                                           float* d_factors,
                                           int rows,
                                           int cols,
                                           int ex_bits,
                                           unsigned long long seed)
{
  auto launch = [&](auto fn) -> cudaError_t {
    if (smem > 48000) {
      cudaError_t err = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      if (err != cudaSuccess) { return err; }
    }
    fn<<<rows, block_size, smem, stream>>>(d_factors, rows, cols, ex_bits, seed);
    return cudaPeekAtLastError();
  };
  if (block_size == 128) { return launch(fully_fused_rescale_kernel<128>); }
  if (block_size == 512) { return launch(fully_fused_rescale_kernel<512>); }
  return launch(fully_fused_rescale_kernel<256>);
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail
