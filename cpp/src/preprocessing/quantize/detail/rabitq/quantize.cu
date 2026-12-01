/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 */

// Scalar quantization on rotated, padded residuals.

#include "../../../../neighbors/detail/smem_utils.cuh"
#include "quantize.cuh"
#include "reductions.cuh"
#include "rescale_search.cuh"
#include "tight_start_constants.cuh"

#include <cstdint>
#include <cuda_runtime.h>
#include <raft/core/error.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/reduction.cuh>

namespace cuvs::preprocessing::quantize::rabitq::detail {

static __device__ __forceinline__ float evaluate_rescale_sample(
  const float* __restrict__ s_abs_norm, int D, int ex_bits, float t, int lane_id)
{
  constexpr float kEps = 1e-5f;
  int max_code         = (1 << ex_bits) - 1;
  float numerator      = 0.0f;
  float sqr_denom      = (lane_id == 0) ? static_cast<float>(D) * 0.25f : 0.0f;

  for (int j = lane_id; j < D; j += 32) {
    float val     = s_abs_norm[j];
    int quantized = min(__float2int_rd(t * val + kEps), max_code);
    numerator += (quantized + 0.5f) * val;
    sqr_denom += quantized * quantized + quantized;
  }

  numerator = raft::warpReduce(numerator);
  sqr_denom = raft::warpReduce(sqr_denom);

  return numerator / sqrtf(sqr_denom);
}

// ---------------------------------------------------------------------------
// Fused rescale search + quantize + factor kernel (fast and non-fast paths).
// The per-vector factors are accumulated during the final quantize loop while
// the codes are still in registers, so no second pass over the residual and
// codes is needed. kDistanceFactors controls centroid reads and distance outputs;
// reconstruction factors are written only when requested.
// ---------------------------------------------------------------------------
template <typename CodeT, int kBlockSize, bool kDistanceFactors>
__global__ void quantize_kernel(const float* __restrict__ d_residual,
                                CodeT* __restrict__ d_total_code,
                                int N,
                                int padded_dim,
                                int ex_bits,
                                float const_scaling_factor,
                                bool use_fast,
                                int n_coarse_samples,
                                int n_fine_samples,
                                float* __restrict__ d_delta,
                                float* __restrict__ d_vl,
                                int delta_mode,
                                const float* __restrict__ d_centroid,
                                float* __restrict__ d_factors)
{
  constexpr int kNWarps = kBlockSize / 32;
  constexpr float kEps  = 1e-5f;
  constexpr int kNEnum  = 10;
  int coarse_samples    = n_coarse_samples > 1 ? n_coarse_samples : 1;
  int fine_samples      = n_fine_samples > 1 ? n_fine_samples : 1;
  int coarse_denom      = coarse_samples > 1 ? coarse_samples - 1 : 1;
  int fine_denom        = fine_samples > 1 ? fine_samples - 1 : 1;

  extern __shared__ char smem[];
  float* s_abs_norm = reinterpret_cast<float*>(smem);
  float* s_warp_ip  = s_abs_norm + padded_dim;
  float* s_warp_t   = s_warp_ip + kNWarps;

  int vec_id = blockIdx.x;
  if (vec_id >= N) return;

  int warp_id = threadIdx.x / 32;
  int lane_id = threadIdx.x % 32;

  const float* res = d_residual + (size_t)vec_id * padded_dim;
  CodeT* code      = d_total_code + (size_t)vec_id * padded_dim;

  // norm (fused block reduction; result in every thread)
  float norm_sum[1] = {0.0f};
  for (int i = threadIdx.x; i < padded_dim; i += kBlockSize)
    norm_sum[0] += res[i] * res[i];
  norm_sum[0]    = blockred::blockAllReduceSum<kBlockSize>(norm_sum[0]);
  float inv_norm = rsqrtf(norm_sum[0] + 1e-30f);

  float t;

  if (use_fast || ex_bits == 0) {
    t = use_fast ? const_scaling_factor : 1.0f;
  } else {
    // cache abs(res)*inv_norm in smem + find block max. The barrier
    // inside block_max_all also publishes the s_abs_norm writes to the
    // whole block before the sampling loops below read them.
    float local_max = 0.0f;
    for (int i = threadIdx.x; i < padded_dim; i += kBlockSize) {
      float val     = fabsf(res[i]) * inv_norm;
      s_abs_norm[i] = val;
      local_max     = fmaxf(local_max, val);
    }
    float max_o = blockred::blockAllReduceMax<kBlockSize>(local_max);

    if (max_o < kEps) {
      t = 1.0f;
    } else {
      float t_end   = static_cast<float>((1 << ex_bits) - 1 + kNEnum) / max_o;
      float t_start = t_end * d_kTightStart_opt[ex_bits];

      // coarse grid
      float best_coarse_ip = 0.0f, best_coarse_t = t_start;
      for (int base = 0; base < coarse_samples; base += kNWarps) {
        int si = base + warp_id;
        float tc =
          (si < coarse_samples) ? t_start + (t_end - t_start) * si / coarse_denom : t_start;
        float ip = (si < coarse_samples)
                     ? evaluate_rescale_sample(s_abs_norm, padded_dim, ex_bits, tc, lane_id)
                     : 0.0f;
        if (lane_id == 0 && ip > best_coarse_ip) {
          best_coarse_ip = ip;
          best_coarse_t  = tc;
        }
      }

      // Tournament winners are broadcast through a dedicated shared
      // slot (never reused by the fine phase), so the pre-existing
      // post-tournament barrier is the only synchronization needed —
      // no publish/overwrite race by construction.
      __shared__ float s_best_t;

      if (lane_id == 0) {
        s_warp_ip[warp_id] = best_coarse_ip;
        s_warp_t[warp_id]  = best_coarse_t;
      }
      __syncthreads();
      if (warp_id == 0) {
        float ip = (lane_id < kNWarps) ? s_warp_ip[lane_id] : -1.0f;
        float tc = (lane_id < kNWarps) ? s_warp_t[lane_id] : 0.0f;
        for (int s = kNWarps / 2; s > 0; s >>= 1) {
          float oi = __shfl_down_sync(0xffffffff, ip, s);
          float ot = __shfl_down_sync(0xffffffff, tc, s);
          if (oi > ip) {
            ip = oi;
            tc = ot;
          }
        }
        if (lane_id == 0) s_best_t = tc;
      }
      __syncthreads();

      float center_t   = s_best_t;
      float range      = (t_end - t_start) / coarse_samples;
      float fine_start = fmaxf(t_start, center_t - range);
      float fine_end   = fminf(t_end, center_t + range);

      // fine grid
      float best_fine_ip = 0.0f, best_fine_t = center_t;
      for (int base = 0; base < fine_samples; base += kNWarps) {
        int si = base + warp_id;
        float tf =
          (si < fine_samples) ? fine_start + (fine_end - fine_start) * si / fine_denom : center_t;
        float ip = (si < fine_samples)
                     ? evaluate_rescale_sample(s_abs_norm, padded_dim, ex_bits, tf, lane_id)
                     : 0.0f;
        if (lane_id == 0 && ip > best_fine_ip) {
          best_fine_ip = ip;
          best_fine_t  = tf;
        }
      }

      if (lane_id == 0) {
        s_warp_ip[warp_id] = best_fine_ip;
        s_warp_t[warp_id]  = best_fine_t;
      }
      __syncthreads();
      if (warp_id == 0) {
        float ip = (lane_id < kNWarps) ? s_warp_ip[lane_id] : -1.0f;
        float tf = (lane_id < kNWarps) ? s_warp_t[lane_id] : 0.0f;
        for (int s = kNWarps / 2; s > 0; s >>= 1) {
          float oi = __shfl_down_sync(0xffffffff, ip, s);
          float ot = __shfl_down_sync(0xffffffff, tf, s);
          if (oi > ip) {
            ip = oi;
            tf = ot;
          }
        }
        // Safe overwrite of s_best_t: the fine-publish barrier above
        // ordered every thread's read of the coarse center before it.
        if (lane_id == 0) s_best_t = tf;
      }
      __syncthreads();
      t = s_best_t;
    }
  }

  // quantize (abs + branch) + accumulate the factor sums in the same pass
  int mask   = (1 << ex_bits) - 1;
  int offset = 1 << ex_bits;
  float cb   = -((float)(1 << ex_bits) - 0.5f);

  // Reconstruction needs two sums; distance estimation additionally reads the centroid.
  float sums[kDistanceFactors ? 3 : 2] = {};
  for (int i = threadIdx.x; i < padded_dim; i += kBlockSize) {
    float r       = res[i];
    float abs_val = fabsf(r) * inv_norm;
    int k         = __float2int_rd(t * abs_val + kEps);
    if (k > mask) k = mask;
    int total   = (r >= 0.0f) ? (k + offset) : (mask - k);
    code[i]     = static_cast<CodeT>(total);
    float level = float(total) + cb;
    sums[0] += level * level;
    sums[1] += r * level;
    if constexpr (kDistanceFactors) { sums[2] += d_centroid[i] * level; }
  }
  blockred::blockReduceSum<kBlockSize>(sums);
  if (threadIdx.x == 0) {
    float norm_res = sqrtf(norm_sum[0]);
    if constexpr (kDistanceFactors) {
      float denom    = sums[1] + 1e-30f;
      float ratio    = norm_sum[0] * sums[0] / (denom * denom);
      float inner    = fmaxf(0.0f, (ratio - 1.0f) / (float(padded_dim) - 1.0f));
      float* factors = d_factors + size_t(vec_id) * 3;
      factors[0]     = norm_sum[0] + 2.0f * norm_sum[0] * (sums[2] / denom);
      factors[1]     = -2.0f * norm_sum[0] / denom;
      factors[2]     = 2.0f * norm_res * 1.9f * sqrtf(inner);
    }
    if (d_delta != nullptr) {
      float norm_code = sqrtf(sums[0]);
      float cos_sim   = sums[1] / (norm_res * norm_code + 1e-30f);
      float ratio     = norm_res / (norm_code + 1e-30f);
      float delta =
        delta_mode == 1 ? ratio / (cos_sim + 1e-30f) : (delta_mode == 2 ? ratio : ratio * cos_sim);
      d_delta[vec_id] = delta;
      d_vl[vec_id]    = delta * cb;
    }
  }
}

// ---------------------------------------------------------------------------
// Launcher + free-function entry points.
// ---------------------------------------------------------------------------
// Keys the shared-memory state per kernel. Both output modes have the same signature but not the
// same static shared memory, so one must not be raised to the other's limit.
template <typename CodeT, bool kDistanceFactors>
struct quantize_smem_key {};

template <typename CodeT, bool kDistanceFactors>
static void launch_quantize(cudaStream_t stream,
                            const float* d_residual,
                            size_t N,
                            uint32_t padded_dim,
                            size_t ex_bits,
                            float const_scaling_factor,
                            bool use_fast,
                            int delta_mode,
                            int coarse_samples,
                            int fine_samples,
                            CodeT* d_total_code,
                            float* d_delta,
                            float* d_vl,
                            const float* d_centroid,
                            float* d_factors)
{
  constexpr int block  = 256;
  int iN               = static_cast<int>(N);
  int iD               = static_cast<int>(padded_dim);
  int iB               = static_cast<int>(ex_bits);
  constexpr int nwarps = block / 32;

  // The kernel only reads its shared memory while searching for a per-vector scale.
  const size_t q_smem = (use_fast || ex_bits == 0) ? 0 : (padded_dim + 2 * nwarps) * sizeof(float);
  auto kernel         = &quantize_kernel<CodeT, block, kDistanceFactors>;
  cudaKernel_t cuda_kernel;
  RAFT_CUDA_TRY(cudaGetKernel(&cuda_kernel, reinterpret_cast<const void*>(kernel)));
  cuvs::neighbors::detail::safely_launch_kernel_with_smem_size<
    quantize_smem_key<CodeT, kDistanceFactors>>(
    static_cast<std::uint32_t>(q_smem),
    [&]() {
      kernel<<<iN, block, q_smem, stream>>>(d_residual,
                                            d_total_code,
                                            iN,
                                            iD,
                                            iB,
                                            const_scaling_factor,
                                            use_fast,
                                            coarse_samples,
                                            fine_samples,
                                            d_delta,
                                            d_vl,
                                            delta_mode,
                                            d_centroid,
                                            d_factors);
    },
    cuda_kernel);
  RAFT_CUDA_TRY(cudaGetLastError());
}

template <typename CodeT>
void quantize_on_residuals(cudaStream_t stream,
                           raft::device_matrix_view<const float, int64_t> residuals,
                           raft::device_vector_view<const float, int64_t> centroid,
                           encoder const& q,
                           raft::device_matrix_view<CodeT, int64_t> codes,
                           std::optional<raft::device_matrix_view<float, int64_t>> factors,
                           float* delta,
                           float* vl)
{
  if (residuals.extent(0) == 0) { return; }
  auto launch = [&]<bool distance>() {
    launch_quantize<CodeT, distance>(stream,
                                     residuals.data_handle(),
                                     residuals.extent(0),
                                     residuals.extent(1),
                                     q.params_quantizer.ex_bits,
                                     q.const_scaling_factor,
                                     q.params_quantizer.use_fast,
                                     static_cast<int>(q.params_quantizer.delta_mode),
                                     q.params_quantizer.coarse_samples,
                                     q.params_quantizer.fine_samples,
                                     codes.data_handle(),
                                     delta,
                                     vl,
                                     centroid.data_handle(),
                                     factors ? factors->data_handle() : nullptr);
  };
  if (factors) {
    launch.template operator()<true>();
  } else {
    launch.template operator()<false>();
  }
}

template void quantize_on_residuals<uint8_t>(
  cudaStream_t,
  raft::device_matrix_view<const float, int64_t>,
  raft::device_vector_view<const float, int64_t>,
  encoder const&,
  raft::device_matrix_view<uint8_t, int64_t>,
  std::optional<raft::device_matrix_view<float, int64_t>>,
  float*,
  float*);

template void quantize_on_residuals<uint16_t>(
  cudaStream_t,
  raft::device_matrix_view<const float, int64_t>,
  raft::device_vector_view<const float, int64_t>,
  encoder const&,
  raft::device_matrix_view<uint16_t, int64_t>,
  std::optional<raft::device_matrix_view<float, int64_t>>,
  float*,
  float*);

}  // namespace cuvs::preprocessing::quantize::rabitq::detail
