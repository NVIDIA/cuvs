/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "./detail/pq_codepacking.cuh"
#include "./detail/pq_kernels.hpp"

#include <raft/core/operators.hpp>
#include <raft/linalg/reduce.cuh>

#include <cuda/iterator>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <rmm/exec_policy.hpp>
#include <thrust/for_each.h>
#include <thrust/transform.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::preprocessing::quantize::pq::detail {
namespace {

__device__ __noinline__ void write_pq_code(uint8_t* out_codes_ptr,
                                           uint32_t pq_bits,
                                           uint32_t j,
                                           uint32_t code)
{
  bitfield_view_t code_view{out_codes_ptr, pq_bits};
  if (pq_bits <= 8u) {
    code_view[j] = static_cast<uint8_t>(code);
  } else {
    code_view[j] = static_cast<uint16_t>(code);
  }
}

// Match cuvs::spatial::knn::detail::utils::mapping<float>: integral types are scaled by 1/256 or
// 1/128.
template <typename DataT>
__device__ __forceinline__ float map_to_float(DataT x)
{
  if constexpr (std::is_same_v<DataT, float>) {
    return x;
  } else if constexpr (std::is_same_v<DataT, half>) {
    return __half2float(x);
  } else if constexpr (std::is_same_v<DataT, uint8_t>) {
    return static_cast<float>(x) * (1.0f / 256.0f);
  } else {
    return static_cast<float>(x) * (1.0f / 128.0f);
  }
}

template <uint32_t BlockSize, typename DataT>
__launch_bounds__(BlockSize) __global__
  void process_and_fill_codes_kernel(uint8_t* __restrict__ out_codes,
                                     int64_t n_rows,
                                     int64_t codes_rowlen,
                                     const DataT* __restrict__ dataset,
                                     int64_t dim,
                                     const float* __restrict__ pq_centers,
                                     uint32_t pq_book_size,
                                     uint32_t pq_len,
                                     const float* __restrict__ vq_centers,
                                     const uint32_t* __restrict__ vq_labels,
                                     uint32_t rows_in_smem,
                                     uint32_t pq_bits,
                                     bool inline_vq_labels)
{
  extern __shared__ __align__(256) float pq_centers_smem[];
  const uint32_t subwarp_shift = (pq_bits == 4u) ? 4u : 5u;
  const uint32_t subwarp_size  = 1u << subwarp_shift;
  const int64_t row_ix =
    (static_cast<uint64_t>(threadIdx.x) + static_cast<uint64_t>(BlockSize) * blockIdx.x) >>
    subwarp_shift;

  // Cooperatively load pq_centers into shared memory before any early exit so all threads reach
  // __syncthreads() cleanly.
  const uint32_t smem_elems = rows_in_smem * pq_len;
  for (uint32_t i = threadIdx.x; i < smem_elems; i += BlockSize) {
    pq_centers_smem[i] = pq_centers[i];
  }
  __syncthreads();

  if (row_ix >= n_rows) { return; }

  const uint32_t pq_dim  = (static_cast<uint32_t>(dim) + pq_len - 1u) / pq_len;
  const uint32_t lane_id = threadIdx.x & (subwarp_size - 1u);
  const uint32_t subwarp_mask =
    (subwarp_size == 32u) ? 0xffffffffu : (0xffffu << (threadIdx.x & 16u));
  const uint32_t vq_label = (vq_labels != nullptr) ? vq_labels[row_ix] : 0u;
  uint8_t* out_codes_ptr  = out_codes + row_ix * codes_rowlen;

  if (vq_centers != nullptr && inline_vq_labels) {
    if (lane_id == 0) { *reinterpret_cast<uint32_t*>(out_codes_ptr) = vq_label; }
    out_codes_ptr += sizeof(uint32_t);
  }

  const DataT* dataset_row = dataset + row_ix * dim;
  const float* vq_center_row =
    (vq_centers != nullptr) ? (vq_centers + static_cast<int64_t>(vq_label) * dim) : nullptr;

  for (uint32_t j = 0; j < pq_dim; ++j) {
    float min_dist       = std::numeric_limits<float>::infinity();
    uint32_t code        = 0u;
    const uint32_t j_off = j * pq_len;

    uint32_t l = lane_id;
    if (rows_in_smem > 0u) {
      for (; l < rows_in_smem; l += subwarp_size) {
        float d = 0.0f;
        for (uint32_t k = 0; k < pq_len; ++k) {
          const uint32_t jk = j_off + k;
          float x           = map_to_float(dataset_row[jk]);
          if (vq_center_row != nullptr) { x -= vq_center_row[jk]; }
          const float t = x - pq_centers_smem[l * pq_len + k];
          d += t * t;
        }
        if (d < min_dist) {
          min_dist = d;
          code     = l;
        }
      }
    }
    for (; l < pq_book_size; l += subwarp_size) {
      float d = 0.0f;
      for (uint32_t k = 0; k < pq_len; ++k) {
        const uint32_t jk = j_off + k;
        float x           = map_to_float(dataset_row[jk]);
        if (vq_center_row != nullptr) { x -= vq_center_row[jk]; }
        const float t = x - pq_centers[l * pq_len + k];
        d += t * t;
      }
      if (d < min_dist) {
        min_dist = d;
        code     = l;
      }
    }
    for (uint32_t stride = subwarp_size >> 1; stride > 0; stride >>= 1) {
      const float other_dist    = __shfl_xor_sync(subwarp_mask, min_dist, stride);
      const uint32_t other_code = __shfl_xor_sync(subwarp_mask, code, stride);
      if (other_dist < min_dist) {
        min_dist = other_dist;
        code     = other_code;
      }
    }
    if (lane_id == 0) { write_pq_code(out_codes_ptr, pq_bits, j, code); }
  }
}

__device__ __forceinline__ void update_4centers(float& min_dist,
                                                uint32_t& code,
                                                float d0,
                                                float d1,
                                                float d2,
                                                float d3,
                                                uint32_t l,
                                                uint32_t subwarp_size)
{
  const float best_01     = fminf(d0, d1);
  const float best_23     = fminf(d2, d3);
  const float best_dist   = fminf(best_01, best_23);
  const uint32_t idx_01   = (d1 < d0) ? (l + subwarp_size) : l;
  const uint32_t idx_23   = (d3 < d2) ? (l + 3u * subwarp_size) : (l + 2u * subwarp_size);
  const uint32_t best_idx = (best_23 < best_01) ? idx_23 : idx_01;
  if (best_dist < min_dist) {
    min_dist = best_dist;
    code     = best_idx;
  }
}

template <typename GetXFunc>
__device__ __forceinline__ void process_all_centers_vec(float& min_dist,
                                                        uint32_t& code,
                                                        const float* __restrict__ centers_ptr,
                                                        uint32_t pq_len,
                                                        GetXFunc get_x,
                                                        uint32_t pq_book_size,
                                                        uint32_t subwarp_size)
{
  const uint32_t lane_id = threadIdx.x & (subwarp_size - 1u);
  const bool div4        = (pq_len & 3u) == 0u;
  const bool div2        = (pq_len & 1u) == 0u;
  uint32_t l             = lane_id;

  for (; l + 3u * subwarp_size < pq_book_size; l += 4u * subwarp_size) {
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    if (div4) {
      for (uint32_t k = 0; k < pq_len; k += 4) {
        const float x0  = get_x(k);
        const float x1  = get_x(k + 1);
        const float x2  = get_x(k + 2);
        const float x3  = get_x(k + 3);
        const float4 c0 = *reinterpret_cast<const float4*>(centers_ptr + l * pq_len + k);
        const float4 c1 =
          *reinterpret_cast<const float4*>(centers_ptr + (l + subwarp_size) * pq_len + k);
        const float4 c2 =
          *reinterpret_cast<const float4*>(centers_ptr + (l + 2u * subwarp_size) * pq_len + k);
        const float4 c3 =
          *reinterpret_cast<const float4*>(centers_ptr + (l + 3u * subwarp_size) * pq_len + k);
        float t;
        t = x0 - c0.x;
        d0 += t * t;
        t = x1 - c0.y;
        d0 += t * t;
        t = x2 - c0.z;
        d0 += t * t;
        t = x3 - c0.w;
        d0 += t * t;
        t = x0 - c1.x;
        d1 += t * t;
        t = x1 - c1.y;
        d1 += t * t;
        t = x2 - c1.z;
        d1 += t * t;
        t = x3 - c1.w;
        d1 += t * t;
        t = x0 - c2.x;
        d2 += t * t;
        t = x1 - c2.y;
        d2 += t * t;
        t = x2 - c2.z;
        d2 += t * t;
        t = x3 - c2.w;
        d2 += t * t;
        t = x0 - c3.x;
        d3 += t * t;
        t = x1 - c3.y;
        d3 += t * t;
        t = x2 - c3.z;
        d3 += t * t;
        t = x3 - c3.w;
        d3 += t * t;
      }
    } else if (div2) {
      for (uint32_t k = 0; k < pq_len; k += 2) {
        const float x0  = get_x(k);
        const float x1  = get_x(k + 1);
        const float2 c0 = *reinterpret_cast<const float2*>(centers_ptr + l * pq_len + k);
        const float2 c1 =
          *reinterpret_cast<const float2*>(centers_ptr + (l + subwarp_size) * pq_len + k);
        const float2 c2 =
          *reinterpret_cast<const float2*>(centers_ptr + (l + 2u * subwarp_size) * pq_len + k);
        const float2 c3 =
          *reinterpret_cast<const float2*>(centers_ptr + (l + 3u * subwarp_size) * pq_len + k);
        float t;
        t = x0 - c0.x;
        d0 += t * t;
        t = x1 - c0.y;
        d0 += t * t;
        t = x0 - c1.x;
        d1 += t * t;
        t = x1 - c1.y;
        d1 += t * t;
        t = x0 - c2.x;
        d2 += t * t;
        t = x1 - c2.y;
        d2 += t * t;
        t = x0 - c3.x;
        d3 += t * t;
        t = x1 - c3.y;
        d3 += t * t;
      }
    } else {
      for (uint32_t k = 0; k < pq_len; ++k) {
        const float x  = get_x(k);
        const float t0 = x - centers_ptr[l * pq_len + k];
        const float t1 = x - centers_ptr[(l + subwarp_size) * pq_len + k];
        const float t2 = x - centers_ptr[(l + 2u * subwarp_size) * pq_len + k];
        const float t3 = x - centers_ptr[(l + 3u * subwarp_size) * pq_len + k];
        d0 += t0 * t0;
        d1 += t1 * t1;
        d2 += t2 * t2;
        d3 += t3 * t3;
      }
    }
    update_4centers(min_dist, code, d0, d1, d2, d3, l, subwarp_size);
  }

  for (; l < pq_book_size; l += subwarp_size) {
    float d0 = 0.0f;
    for (uint32_t k = 0; k < pq_len; ++k) {
      const float diff = get_x(k) - centers_ptr[l * pq_len + k];
      d0 += diff * diff;
    }
    if (d0 < min_dist) {
      min_dist = d0;
      code     = l;
    }
  }
}

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void process_and_fill_codes_subspaces_kernel(uint8_t* __restrict__ out_codes,
                                               int64_t n_rows,
                                               int64_t codes_rowlen,
                                               const float* __restrict__ dataset,
                                               int64_t dim,
                                               const float* __restrict__ pq_centers,
                                               uint32_t pq_len,
                                               const float* __restrict__ vq_centers,
                                               const uint32_t* __restrict__ vq_labels,
                                               uint32_t pq_bits,
                                               bool use_shared_memory)
{
  extern __shared__ __align__(256) float smem_buffer[];
  const uint32_t subwarp_shift = (pq_bits == 4u) ? 4u : 5u;
  const uint32_t subwarp_size  = 1u << subwarp_shift;
  const int64_t row_ix =
    (static_cast<uint64_t>(threadIdx.x) + static_cast<uint64_t>(BlockSize) * blockIdx.x) >>
    subwarp_shift;
  if (row_ix >= n_rows) { return; }

  const uint32_t subwarp_id = threadIdx.x >> subwarp_shift;
  const uint32_t lane_id    = threadIdx.x & (subwarp_size - 1u);
  const uint32_t lane_base  = (threadIdx.x & 31u) & ~(subwarp_size - 1u);
  const uint32_t shfl_mask = (subwarp_size == 32u) ? 0xffffffffu : (0xffffu << (threadIdx.x & 16u));
  float* smem_dataset      = smem_buffer + subwarp_id * pq_len;
  const uint32_t pq_dim    = (static_cast<uint32_t>(dim) + pq_len - 1u) / pq_len;
  const uint32_t pq_book_sz = 1u << pq_bits;
  const uint32_t sub_stride = pq_len * pq_book_sz;
  const uint32_t vq_label   = (vq_labels != nullptr) ? vq_labels[row_ix] : 0u;
  const float* dataset_sub  = dataset + row_ix * dim;
  const float* vq_sub =
    (vq_centers != nullptr) ? (vq_centers + static_cast<int64_t>(vq_label) * dim) : nullptr;
  uint8_t* out_codes_row   = out_codes + row_ix * codes_rowlen;
  const float* centers_ptr = pq_centers;

  for (uint32_t j = 0; j < pq_dim; ++j, dataset_sub += pq_len, centers_ptr += sub_stride) {
    float min_dist = std::numeric_limits<float>::infinity();
    uint32_t code  = 0u;

    if (pq_len <= subwarp_size) {
      float my_val = 0.0f;
      if (lane_id < pq_len) {
        my_val = dataset_sub[lane_id];
        if (vq_sub != nullptr) { my_val -= vq_sub[lane_id]; }
      }
      auto get_x_shfl = [my_val, shfl_mask, lane_base](uint32_t k) {
        return __shfl_sync(shfl_mask, my_val, lane_base + k);
      };
      process_all_centers_vec(
        min_dist, code, centers_ptr, pq_len, get_x_shfl, pq_book_sz, subwarp_size);
    } else if (use_shared_memory) {
      for (uint32_t t = lane_id; t < pq_len; t += subwarp_size) {
        float x = dataset_sub[t];
        if (vq_sub != nullptr) { x -= vq_sub[t]; }
        smem_dataset[t] = x;
      }
      __syncwarp(shfl_mask);
      auto get_x_smem = [smem_dataset](uint32_t k) { return smem_dataset[k]; };
      process_all_centers_vec(
        min_dist, code, centers_ptr, pq_len, get_x_smem, pq_book_sz, subwarp_size);
    } else {
      // Cold fallback when pq_len does not fit in shared memory (>128 floats/subwarp).
      for (uint32_t l = lane_id; l < pq_book_sz; l += subwarp_size) {
        float d0        = 0.0f;
        const float* p0 = centers_ptr + l * pq_len;
        for (uint32_t k = 0; k < pq_len; ++k) {
          float x = dataset_sub[k];
          if (vq_sub != nullptr) { x -= vq_sub[k]; }
          const float diff = x - p0[k];
          d0 += diff * diff;
        }
        if (d0 < min_dist) {
          min_dist = d0;
          code     = l;
        }
      }
    }

    for (uint32_t stride = subwarp_size >> 1; stride > 0; stride >>= 1) {
      const float other_dist    = __shfl_xor_sync(shfl_mask, min_dist, stride);
      const uint32_t other_code = __shfl_xor_sync(shfl_mask, code, stride);
      if (other_dist < min_dist) {
        min_dist = other_dist;
        code     = other_code;
      }
    }

    if (lane_id == 0) { write_pq_code(out_codes_row, pq_bits, j, code); }
    if (vq_sub != nullptr) { vq_sub += pq_len; }
  }
}

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void reconstruct_vectors_kernel(const uint8_t* __restrict__ codes,
                                  int64_t n_rows,
                                  int64_t codes_rowlen,
                                  float* __restrict__ out_vectors,
                                  int64_t dim,
                                  const float* __restrict__ pq_centers,
                                  uint32_t pq_len,
                                  const float* __restrict__ vq_centers,
                                  const uint32_t* __restrict__ vq_labels,
                                  uint32_t pq_bits,
                                  bool use_subspaces)
{
  const uint32_t subwarp_shift = (pq_bits == 4u) ? 4u : 5u;
  const uint32_t subwarp_size  = 1u << subwarp_shift;
  const int64_t row_ix =
    (static_cast<uint64_t>(threadIdx.x) + static_cast<uint64_t>(BlockSize) * blockIdx.x) >>
    subwarp_shift;
  if (row_ix >= n_rows) { return; }

  const uint32_t n_centers = 1u << pq_bits;
  const uint32_t lane_id   = threadIdx.x & (subwarp_size - 1u);
  const uint32_t pq_dim    = (static_cast<uint32_t>(dim) + pq_len - 1u) / pq_len;
  const uint32_t vq_label  = (vq_labels != nullptr) ? vq_labels[row_ix] : 0u;
  const float* vq_center_row =
    (vq_centers != nullptr) ? (vq_centers + static_cast<int64_t>(vq_label) * dim) : nullptr;
  float* out_row = out_vectors + row_ix * dim;

  bitfield_view_t code_view{codes + row_ix * codes_rowlen, pq_bits};
  for (uint32_t j = lane_id; j < pq_dim; j += subwarp_size) {
    const uint32_t code               = (pq_bits <= 8)
                                          ? static_cast<uint32_t>(static_cast<uint8_t>(code_view[j]))
                                          : static_cast<uint32_t>(static_cast<uint16_t>(code_view[j]));
    const uint32_t pq_subspace_offset = use_subspaces ? (n_centers * j) : 0u;
    const float* center     = pq_centers + static_cast<size_t>(pq_subspace_offset + code) * pq_len;
    const uint32_t col_base = j * pq_len;
    for (uint32_t k = 0; k < pq_len; ++k) {
      const uint32_t col = col_base + k;
      float val          = center[k];
      if (vq_center_row != nullptr) { val += vq_center_row[col]; }
      out_row[col] = val;
    }
  }
}

}  // namespace

template <typename DataT>
cudaError_t launch_col_mean_to_float(
  const DataT* input, int64_t n_rows, int64_t dim, float* out, cudaStream_t stream)
{
  if (n_rows <= 0 || dim <= 0) { return cudaSuccess; }
  const float inv_n = 1.0f / static_cast<float>(n_rows);
  raft::linalg::reduce<true, false, DataT, float, int64_t>(
    out,
    input,
    dim,
    n_rows,
    0.0f,
    stream,
    false,
    [] __device__(DataT x, int64_t) -> float {
      if constexpr (std::is_same_v<DataT, half>) {
        return __half2float(x);
      } else {
        return static_cast<float>(x);
      }
    },
    raft::add_op{},
    [inv_n] __device__(float sum) -> float { return sum * inv_n; });
  return cudaPeekAtLastError();
}

template <typename DataT>
cudaError_t launch_map_to_float(const DataT* in, int64_t n, float* out, cudaStream_t stream)
{
  if (n <= 0) { return cudaSuccess; }
  if constexpr (std::is_same_v<DataT, float>) {
    return cudaMemcpyAsync(
      out, in, static_cast<size_t>(n) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
  } else {
    thrust::transform(
      rmm::exec_policy_nosync(stream), in, in + n, out, [] __device__(DataT x) -> float {
        return map_to_float(x);
      });
    return cudaPeekAtLastError();
  }
}

cudaError_t launch_float_to_half(const float* in, int64_t n, half* out, cudaStream_t stream)
{
  if (n <= 0) { return cudaSuccess; }
  thrust::transform(
    rmm::exec_policy_nosync(stream), in, in + n, out, [] __device__(float x) -> half {
      return __float2half(x);
    });
  return cudaPeekAtLastError();
}

cudaError_t launch_subtract_vq_centers(float* trainset,
                                       const uint32_t* vq_labels,
                                       const float* vq_centers,
                                       int64_t n_rows,
                                       int64_t dim,
                                       cudaStream_t stream)
{
  const int64_t total = n_rows * dim;
  if (total <= 0) { return cudaSuccess; }
  thrust::for_each(rmm::exec_policy_nosync(stream),
                   cuda::counting_iterator<int64_t>(0),
                   cuda::counting_iterator<int64_t>(total),
                   [trainset, vq_labels, vq_centers, dim] __device__(int64_t off) {
                     const int64_t i = off / dim;
                     const int64_t j = off - i * dim;
                     trainset[off] -= vq_centers[static_cast<int64_t>(vq_labels[i]) * dim + j];
                   });
  return cudaPeekAtLastError();
}

template <typename DataT>
cudaError_t launch_process_and_fill_codes(uint8_t* out_codes,
                                          int64_t n_rows,
                                          int64_t codes_rowlen,
                                          const DataT* dataset,
                                          int64_t dim,
                                          const float* pq_centers,
                                          uint32_t pq_book_size,
                                          uint32_t pq_len,
                                          const float* vq_centers,
                                          const uint32_t* vq_labels,
                                          uint32_t rows_in_smem,
                                          uint32_t pq_bits,
                                          bool inline_vq_labels,
                                          cudaStream_t stream)
{
  if (n_rows <= 0) { return cudaSuccess; }
  constexpr uint32_t kBlockSize = 256u;
  const uint32_t subwarp        = (pq_bits == 4u) ? 16u : 32u;
  const uint32_t vecs_per_block = kBlockSize / subwarp;
  const dim3 blocks(static_cast<unsigned int>((n_rows + vecs_per_block - 1) / vecs_per_block));
  const size_t smem_bytes = static_cast<size_t>(rows_in_smem) * pq_len * sizeof(float);
  process_and_fill_codes_kernel<kBlockSize, DataT>
    <<<blocks, kBlockSize, smem_bytes, stream>>>(out_codes,
                                                 n_rows,
                                                 codes_rowlen,
                                                 dataset,
                                                 dim,
                                                 pq_centers,
                                                 pq_book_size,
                                                 pq_len,
                                                 vq_centers,
                                                 vq_labels,
                                                 rows_in_smem,
                                                 pq_bits,
                                                 inline_vq_labels);
  return cudaPeekAtLastError();
}

cudaError_t launch_process_and_fill_codes_subspaces(uint8_t* out_codes,
                                                    int64_t n_rows,
                                                    int64_t codes_rowlen,
                                                    const float* dataset,
                                                    int64_t dim,
                                                    const float* pq_centers,
                                                    uint32_t pq_len,
                                                    const float* vq_centers,
                                                    const uint32_t* vq_labels,
                                                    uint32_t pq_bits,
                                                    uint32_t shared_memory_bytes,
                                                    cudaStream_t stream)
{
  if (n_rows <= 0) { return cudaSuccess; }
  constexpr uint32_t kBlockSize = 512u;
  const uint32_t subwarp        = (pq_bits == 4u) ? 16u : 32u;
  const uint32_t vecs_per_block = kBlockSize / subwarp;
  const dim3 blocks(static_cast<unsigned int>((n_rows + vecs_per_block - 1) / vecs_per_block));
  const bool use_smem = shared_memory_bytes > 0u;
  process_and_fill_codes_subspaces_kernel<kBlockSize>
    <<<blocks, kBlockSize, shared_memory_bytes, stream>>>(out_codes,
                                                          n_rows,
                                                          codes_rowlen,
                                                          dataset,
                                                          dim,
                                                          pq_centers,
                                                          pq_len,
                                                          vq_centers,
                                                          vq_labels,
                                                          pq_bits,
                                                          use_smem);
  return cudaPeekAtLastError();
}

cudaError_t launch_reconstruct_vectors(const uint8_t* codes,
                                       int64_t n_rows,
                                       int64_t codes_rowlen,
                                       float* out_vectors,
                                       int64_t dim,
                                       const float* pq_centers,
                                       uint32_t pq_len,
                                       const float* vq_centers,
                                       const uint32_t* vq_labels,
                                       uint32_t pq_bits,
                                       bool use_subspaces,
                                       cudaStream_t stream)
{
  if (n_rows <= 0) { return cudaSuccess; }
  constexpr uint32_t kBlockSize = 256u;
  const uint32_t subwarp        = (pq_bits == 4u) ? 16u : 32u;
  const uint32_t vecs_per_block = kBlockSize / subwarp;
  const dim3 blocks(static_cast<unsigned int>((n_rows + vecs_per_block - 1) / vecs_per_block));
  reconstruct_vectors_kernel<kBlockSize><<<blocks, kBlockSize, 0, stream>>>(codes,
                                                                            n_rows,
                                                                            codes_rowlen,
                                                                            out_vectors,
                                                                            dim,
                                                                            pq_centers,
                                                                            pq_len,
                                                                            vq_centers,
                                                                            vq_labels,
                                                                            pq_bits,
                                                                            use_subspaces);
  return cudaPeekAtLastError();
}

#define CUVS_INST_PQ_KERNELS(T)                                                         \
  template cudaError_t launch_col_mean_to_float<T>(                                     \
    const T*, int64_t, int64_t, float*, cudaStream_t);                                  \
  template cudaError_t launch_map_to_float<T>(const T*, int64_t, float*, cudaStream_t); \
  template cudaError_t launch_process_and_fill_codes<T>(uint8_t*,                       \
                                                        int64_t,                        \
                                                        int64_t,                        \
                                                        const T*,                       \
                                                        int64_t,                        \
                                                        const float*,                   \
                                                        uint32_t,                       \
                                                        uint32_t,                       \
                                                        const float*,                   \
                                                        const uint32_t*,                \
                                                        uint32_t,                       \
                                                        uint32_t,                       \
                                                        bool,                           \
                                                        cudaStream_t);

CUVS_INST_PQ_KERNELS(float)
CUVS_INST_PQ_KERNELS(half)
CUVS_INST_PQ_KERNELS(int8_t)
CUVS_INST_PQ_KERNELS(uint8_t)

#undef CUVS_INST_PQ_KERNELS

}  // namespace cuvs::preprocessing::quantize::pq::detail
