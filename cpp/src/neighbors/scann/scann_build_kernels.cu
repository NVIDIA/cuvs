/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "scann_build_kernels.hpp"

#include <cuda/stream>
#include <rmm/exec_policy.hpp>

#include <cub/block/block_reduce.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/util_type.cuh>
#include <cuda/iterator>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <thrust/for_each.h>

#include <algorithm>

namespace cuvs::neighbors::experimental::scann::detail {

namespace {
template <typename LabelT, typename IdxT>
__global__ void build_clusters(
  LabelT const* node_to_cluster, LabelT* clusters, IdxT* cluster_start, int nodes, int n_clusters)
{
  size_t node = blockDim.x * blockIdx.x + threadIdx.x;

  if (node < nodes) {
    LabelT cluster        = node_to_cluster[node];
    LabelT cluster_ptr    = atomicAdd(&cluster_start[cluster], 1);
    clusters[cluster_ptr] = node;
  }
}
/**
 * @brief compute eta for AVQ according to Theorem 3.4 in https://arxiv.org/abs/1908.10396
 *
 * @tparam IdxT
 * @param dim the dataset dimension
 * @param sq_norm the squared norm of the vector
 * @param noise_shaping_threshold the threshold T in the Theorem
 * @return eta
 */
template <typename IdxT>
__device__ inline float compute_avq_eta(IdxT dim, const float sq_norm, const float threshold)
{
  return (dim - 1) * (threshold * threshold / sq_norm) / (1 - threshold * threshold / sq_norm);
}

/**
 * @brief helper to convert a float to bfloat16 (represented as int16_t)
 *
 * @param f the float value
 * @return the bflaot16 value (as int16_t)
 */
__device__ inline int16_t float_to_bfloat16(const float& f)
{
  nv_bfloat16 val = __float2bfloat16(f);
  return reinterpret_cast<int16_t&>(val);
}

/**
 * @brief helper to convert a bfloat16 (represented as int16_t) to float
 *
 * @param bf16 the bf16 value (represented as int16_t)
 * @return the float value
 */
__device__ inline float bfloat16_to_float(int16_t& bf16)
{
  nv_bfloat16 nv_bf16 = reinterpret_cast<nv_bfloat16&>(bf16);
  return __bfloat162float(nv_bf16);
}

/**
 * @brief Select the next bfloat16 value to try during coordinate descent
 *
 * Based on the signs of the current residual and quantized value,
 * increment or decrement the quantized value to push residual closer to 0
 *
 * Note that the bfloat16 value is encoded as an int16_t, and the
 * increment/decrement is applied to encoded value. In terms of the float
 * representation, it is the mantissa that is being incremented/decremented,
 * which could carryover to the exponent
 *
 * @param res the float residual
 * @param current the current quantized dimension
 * @return the other possible quantized value
 */
__device__ inline int16_t bfloat16_next_delta(float& res, int16_t& current)
{
  uint32_t res_sign  = ((int32_t)res & (1u << 31) >> 31);
  uint32_t curr_sign = (current & (1 << 15)) >> 15;

  if (res_sign == curr_sign) { return current - 1; }

  return current + 1;
}

template <uint32_t BlockSize, typename IdxT>
__global__ void __launch_bounds__(BlockSize)
  quantize_bfloat16_noise_shaped_kernel(const float* dataset,
                                        int16_t* bf16_dataset,
                                        const float* sq_norms,
                                        IdxT rows,
                                        IdxT dim,
                                        float noise_shaping_threshold)
{
  IdxT row_idx = (IdxT{threadIdx.x} + IdxT{BlockSize} * IdxT{blockIdx.x}) / 32;
  if (row_idx >= rows) { return; }
  uint32_t lane_id = threadIdx.x % 32;

  // 1 / ||x||
  float inv_norm = 1 / sqrtf(sq_norms[row_idx]);
  float eta      = compute_avq_eta(dim, sq_norms[row_idx], noise_shaping_threshold);

  // < r, x >
  float residual_dot = 0.0;

  for (int i = lane_id; i < dim; i += 32) {
    bf16_dataset[row_idx * dim + i] = float_to_bfloat16(dataset[row_idx * dim + i]);

    float residual =
      dataset[row_idx * dim + i] - bfloat16_to_float(bf16_dataset[row_idx * dim + i]);
    residual_dot += dataset[row_idx * dim + i] * residual * inv_norm;
  }

  // reduce  and broadcast residual_dot across warp
  for (uint32_t offset = 16; offset > 0; offset >>= 1) {
    residual_dot += __shfl_xor_sync(0xffffffffu, residual_dot, offset, 32);
  }

  constexpr uint32_t kMaxRounds = 10;

  bool round_changes = true;
  for (int round = 0; round < kMaxRounds && round_changes; round++) {
    round_changes = false;

    for (int i = lane_id; i < dim; i += 32) {
      // coaleseced reads of required data
      float original    = dataset[row_idx * dim + i];
      int16_t quantized = bf16_dataset[row_idx * dim + i];

      float old_residual    = original - bfloat16_to_float(quantized);
      int16_t quantized_new = bfloat16_next_delta(old_residual, quantized);

      float new_residual = original - bfloat16_to_float(quantized_new);
      float residual_dot_delta =
        (new_residual - old_residual) * dataset[row_idx * dim + i] * inv_norm;

      float residual_norm_delta = new_residual * new_residual - old_residual * old_residual;

      // we want to compute the change in cost = eta || r_parallel || ^2 + || r_perpendicular|| ^2
      // The change in || r_parallel ||^2 can be written (residual_dot + residual_dot_delta) ^ 2
      // the change in || r_perpendicular || ^2 can be written residual_norm_delta -
      // parallel_norm_delta Thus cost_delta = eta * (residual_dot + residual_dot_delta) ^2 +
      // (residual_norm_delta - (residual_dot + residual_dot_delta)^2 Expanding and simplifying,
      // cost_delta = a + b * resdiaul_dot, where a and b are as below. Since only residual_dot is
      // unknown (because updates must be made synchronously) we can compute a and b in parallel
      // across threads in the warp and minimize computation in the update step of the coordinate
      // descent
      float a = residual_norm_delta + (eta - 1) * residual_dot_delta * residual_dot_delta;
      float b = 2 * (eta - 1) * residual_dot_delta;

      // Dim may not be divisible by 32
      // Only synchronize/shuffle for active threads
      int active_threads = std::min<int>(32, dim - i + lane_id);
      unsigned mask      = 0xffffffffu >> (32 - active_threads);

      // Update step for coordinate descent. Compute the cost_delta for
      // each thread, update the quantized value and residual_dot if applicable,
      // then broadcast the new residual dot to the warp
      // AVQ loss the not separable, so we must optimize each dimension separately
      for (int j = 0; j < active_threads; j++) {
        if (lane_id == j) {
          // change in AVQ loss
          float cost_delta = b * residual_dot + a;

          if (cost_delta < 0.0) {
            quantized = quantized_new;
            residual_dot += residual_dot_delta;
            round_changes = true;
          }
        }

        // broadcast new dot product to all lanes
        residual_dot = __shfl_sync(mask, residual_dot, j);
      }

      // coalesced write of possibly updated quantized values
      bf16_dataset[row_idx * dim + i] = quantized;
    }

    // reduce round_changes across warp
    for (uint32_t offset = 16; offset > 0; offset >>= 1) {
      round_changes |= __shfl_xor_sync(0xffffffffu, round_changes, offset, 32);
    }
  }
}

template <typename Op>
void transform(cudaStream_t stream, int64_t count, Op op)
{
  if (count > 0) {
    thrust::for_each_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                       cuda::counting_iterator<int64_t>{0},
                       count,
                       op);
  }
}

__global__ void weighted_column_sums(float* x,
                                     const float* weights,
                                     const float* factors,
                                     float* sums,
                                     float* scaled_sums,
                                     int64_t rows,
                                     int64_t dim)
{
  __shared__ float totals[2][8][32];
  auto col  = blockIdx.x * 32 + threadIdx.x;
  float sum = 0, scaled = 0;
  if (col < dim) {
    for (int64_t row = threadIdx.y; row < rows; row += 8) {
      float v = x[row * dim + col];
      sum += v * weights[row];
      float factor = factors[row];
      if (factor != 0.f) { v *= factor; }
      x[row * dim + col] = v;
      scaled += v;
    }
  }
  totals[0][threadIdx.y][threadIdx.x] = sum;
  totals[1][threadIdx.y][threadIdx.x] = scaled;
  __syncthreads();
  if (threadIdx.y == 0 && col < dim) {
    for (int i = 1; i < 8; ++i) {
      sum += totals[0][i][threadIdx.x];
      scaled += totals[1][i][threadIdx.x];
    }
    sums[col]        = sum;
    scaled_sums[col] = scaled;
  }
}

struct scann_argmin_op {
  __device__ __forceinline__ cub::KeyValuePair<int, float> operator()(
    const cub::KeyValuePair<int, float>& a, const cub::KeyValuePair<int, float>& b) const
  {
    if (b.value < a.value || (b.value == a.value && b.key < a.key)) { return b; }
    return a;
  }
};

__global__ void normalize_rows(const float* x, float* out, int64_t dim)
{
  using BlockReduce = cub::BlockReduce<float, 256>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  __shared__ float norm;
  auto offset = static_cast<int64_t>(blockIdx.x) * dim;
  float sum   = 0;
  for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = x[offset + i];
    sum += v * v;
  }
  sum = BlockReduce(temp_storage).Sum(sum);
  if (threadIdx.x == 0) { norm = sqrtf(sum); }
  __syncthreads();
  for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    out[offset + i] = norm == 0.f ? 0.f : x[offset + i] / norm;
  }
}

__global__ void best_labels(const float* scores, const float* norms, uint32_t* labels, int64_t dim)
{
  using BlockReduce = cub::BlockReduce<cub::KeyValuePair<int, float>, 256>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  cub::KeyValuePair<int, float> best{0, CUDART_INF_F};
  for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    float v = scores[blockIdx.x * dim + i] + norms[i];
    if (v < best.value) {
      best.key   = static_cast<int>(i);
      best.value = v;
    }
  }
  best = BlockReduce(temp_storage).Reduce(best, scann_argmin_op{});
  if (threadIdx.x == 0) { labels[blockIdx.x] = static_cast<uint32_t>(best.key); }
}

}  // namespace
void launch_gather(
  cudaStream_t stream, const float* x, const uint32_t* ids, float* out, int64_t rows, int64_t dim)
{
  transform(
    stream, rows * dim, [=] __device__(int64_t i) { out[i] = x[ids[i / dim] * dim + i % dim]; });
}

void launch_codebook(cudaStream_t stream,
                     float* out,
                     const float* in,
                     int64_t n,
                     int64_t spaces,
                     int64_t dim,
                     int64_t clusters)
{
  transform(stream, n, [=] __device__(int64_t i) {
    auto row = i / (spaces * dim);
    auto s   = i / dim % spaces;
    out[i]   = in[(row + s * clusters) * dim + i % dim];
  });
}

void launch_residuals(cudaStream_t stream,
                      float* out,
                      const float* x,
                      const float* centers,
                      const uint32_t* labels,
                      int64_t n,
                      int64_t dim)
{
  transform(stream, n, [=] __device__(int64_t i) {
    out[i] = x[i] - centers[labels[i / dim] * dim + i % dim];
  });
}

void launch_unpack(
  cudaStream_t stream, uint8_t* out, const uint8_t* in, int64_t n, int64_t spaces, int64_t stride)
{
  transform(stream, n, [=] __device__(int64_t i) {
    auto s    = i % spaces;
    auto code = in[i / spaces * stride + s / 2];
    out[i]    = (s % 2) ? code >> 4 : code & 15;
  });
}

void launch_quantize(cudaStream_t stream,
                     int16_t* out,
                     const float* x,
                     const float* norms,
                     int64_t rows,
                     int64_t dim,
                     float threshold)
{
  if (!norms) {
    transform(stream, rows * dim, [=] __device__(int64_t i) { out[i] = float_to_bfloat16(x[i]); });
  } else if (rows) {
    quantize_bfloat16_noise_shaped_kernel<256, int64_t>
      <<<(rows + 7) / 8, 256, 0, stream>>>(x, out, norms, rows, dim, threshold);
  }
}

void launch_clusters(cudaStream_t stream,
                     const uint32_t* labels,
                     uint32_t* clusters,
                     uint32_t* offsets,
                     int rows,
                     int count)
{
  build_clusters<<<(rows + 31) / 32, 32, 0, stream>>>(labels, clusters, offsets, rows, count);
}

cudaError_t reduce_sum(
  void* temp, size_t& bytes, const float* in, float* out, int count, cudaStream_t stream)
{
  if (count <= 0) {
    if (temp == nullptr) {
      bytes = 0;
      return cudaSuccess;
    }
    return cudaMemsetAsync(out, 0, sizeof(float), stream);
  }
  return cub::DeviceReduce::Sum(temp, bytes, in, out, count, stream);
}

void launch_avq(cudaStream_t stream,
                float* x,
                const float* norms,
                float* weights,
                float* factors,
                float* sums,
                float* scaled_sums,
                float* eye,
                int64_t rows,
                int64_t dim,
                float eta)
{
  transform(stream, rows, [=] __device__(int64_t i) {
    float v    = norms[i];
    weights[i] = powf(v, eta - 1);
    factors[i] = powf(v, (eta - 3) / 2);
  });
  weighted_column_sums<<<(dim + 31) / 32, dim3(32, 8), 0, stream>>>(
    x, weights, factors, sums, scaled_sums, rows, dim);
  transform(
    stream, dim * dim, [=] __device__(int64_t i) { eye[i] = (i % (dim + 1) == 0) ? 1.f : 0.f; });
}

void launch_weight_clusters(
  cudaStream_t stream, float* out, const uint32_t* sizes, uint32_t rows, int64_t count)
{
  transform(stream, count, [=] __device__(int64_t i) {
    out[i] *= (i + 1 < count ? sizes[i + 1] : rows) - sizes[i];
  });
}

void launch_rescale(
  cudaStream_t stream, float* out, const float* num, const float* denom, int64_t n)
{
  transform(stream, n, [=] __device__(int64_t i) { out[i] *= *num / *denom; });
}

void launch_normalize(cudaStream_t stream, const float* x, float* out, int64_t rows, int64_t dim)
{
  normalize_rows<<<rows, 256, 0, stream>>>(x, out, dim);
}

void launch_soar(
  cudaStream_t stream, float* scores, const float* dots, int64_t n, int64_t cols, float lambda)
{
  transform(stream, n, [=] __device__(int64_t i) {
    float v   = scores[i] - dots[i / cols];
    scores[i] = lambda * (v * v);
  });
}

void launch_labels(cudaStream_t stream,
                   const float* scores,
                   const float* norms,
                   uint32_t* labels,
                   int64_t rows,
                   int64_t cols)
{
  best_labels<<<rows, 256, 0, stream>>>(scores, norms, labels, cols);
}

}  // namespace cuvs::neighbors::experimental::scann::detail
