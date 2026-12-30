/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../detail/ann_mapping.cuh"
#include "../ivf_common_device.cuh"

#include <cuda/stream>
#include <rmm/exec_policy.hpp>

#include <cub/block/block_reduce.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::neighbors::ivf_sq::detail {

namespace {

namespace utils = cuvs::spatial::knn::detail::utils;

constexpr uint32_t kSqIndexGroupSize = 32;
constexpr uint32_t kSqVecLen         = 16;  // list_spec<uint32_t, uint8_t, int64_t>::kVecLen

struct ColMinMaxPair {
  float min_val;
  float max_val;
};

struct ColMinMaxReduceOp {
  __device__ __forceinline__ ColMinMaxPair operator()(const ColMinMaxPair& a,
                                                      const ColMinMaxPair& b) const
  {
    return {fminf(a.min_val, b.min_val), fmaxf(a.max_val, b.max_val)};
  }
};

template <int BlockSize>
__device__ __forceinline__ ColMinMaxPair block_reduce_minmax(ColMinMaxPair v)
{
  using BlockReduce = cub::BlockReduce<ColMinMaxPair, BlockSize>;
  __shared__ typename BlockReduce::TempStorage temp_storage;
  ColMinMaxPair out = BlockReduce(temp_storage).Reduce(v, ColMinMaxReduceOp{});
  __syncthreads();
  return out;
}

template <typename T, int VecCols>
__device__ __forceinline__ void load_cols_as_float(const T* p, float (&out)[VecCols])
{
  if constexpr (std::is_same_v<T, float>) {
    if constexpr (VecCols == 4) {
      float4 v = __ldg(reinterpret_cast<const float4*>(p));
      out[0]   = v.x;
      out[1]   = v.y;
      out[2]   = v.z;
      out[3]   = v.w;
    } else if constexpr (VecCols == 2) {
      float2 v = __ldg(reinterpret_cast<const float2*>(p));
      out[0]   = v.x;
      out[1]   = v.y;
    } else {
      out[0] = __ldg(p);
    }
  } else {
    if constexpr (VecCols == 4) {
      uint2 v = __ldg(reinterpret_cast<const uint2*>(p));
      half2 h0, h1;
      memcpy(&h0, &v.x, sizeof(half2));
      memcpy(&h1, &v.y, sizeof(half2));
      float2 f0 = __half22float2(h0);
      float2 f1 = __half22float2(h1);
      out[0]    = f0.x;
      out[1]    = f0.y;
      out[2]    = f1.x;
      out[3]    = f1.y;
    } else if constexpr (VecCols == 2) {
      uint32_t v = __ldg(reinterpret_cast<const uint32_t*>(p));
      half2 h0;
      memcpy(&h0, &v, sizeof(half2));
      float2 f0 = __half22float2(h0);
      out[0]    = f0.x;
      out[1]    = f0.y;
    } else {
      out[0] = __half2float(__ldg(reinterpret_cast<const __half*>(p)));
    }
  }
}

template <int BlockSize, int VecCols, typename T>
__launch_bounds__(BlockSize) __global__ void fused_column_minmax_kernel(const T* __restrict__ data,
                                                                        float* __restrict__ col_min,
                                                                        float* __restrict__ col_max,
                                                                        int64_t n_rows,
                                                                        uint32_t dim)
{
  const uint32_t col_base = blockIdx.x * VecCols;

  ColMinMaxPair agg[VecCols];
#pragma unroll
  for (int k = 0; k < VecCols; ++k) {
    agg[k] = {std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest()};
  }

  const int64_t stride = static_cast<int64_t>(BlockSize);
  int64_t row          = static_cast<int64_t>(threadIdx.x);

  for (; row + 3 * stride < n_rows; row += 4 * stride) {
    float r0[VecCols], r1[VecCols], r2[VecCols], r3[VecCols];
    load_cols_as_float<T, VecCols>(data + row * dim + col_base, r0);
    load_cols_as_float<T, VecCols>(data + (row + stride) * dim + col_base, r1);
    load_cols_as_float<T, VecCols>(data + (row + 2 * stride) * dim + col_base, r2);
    load_cols_as_float<T, VecCols>(data + (row + 3 * stride) * dim + col_base, r3);
#pragma unroll
    for (int k = 0; k < VecCols; ++k) {
      float mn       = fminf(fminf(r0[k], r1[k]), fminf(r2[k], r3[k]));
      float mx       = fmaxf(fmaxf(r0[k], r1[k]), fmaxf(r2[k], r3[k]));
      agg[k].min_val = fminf(agg[k].min_val, mn);
      agg[k].max_val = fmaxf(agg[k].max_val, mx);
    }
  }
  for (; row < n_rows; row += stride) {
    float r[VecCols];
    load_cols_as_float<T, VecCols>(data + row * dim + col_base, r);
#pragma unroll
    for (int k = 0; k < VecCols; ++k) {
      agg[k].min_val = fminf(agg[k].min_val, r[k]);
      agg[k].max_val = fmaxf(agg[k].max_val, r[k]);
    }
  }

  for (int k = 0; k < VecCols; ++k) {
    auto r = block_reduce_minmax<BlockSize>(agg[k]);
    if (threadIdx.x == 0) {
      col_min[col_base + k] = r.min_val;
      col_max[col_base + k] = r.max_val;
    }
  }
}

template <int BlockSize, typename T>
__launch_bounds__(BlockSize) __global__ void encode_and_fill_kernel(const uint32_t* labels,
                                                                    const T* new_vectors,
                                                                    const float* centers,
                                                                    const int64_t* source_ixs,
                                                                    uint8_t** list_data_ptrs,
                                                                    int64_t** list_index_ptrs,
                                                                    uint32_t* list_sizes_ptr,
                                                                    const float* vmin,
                                                                    const float* delta,
                                                                    int64_t n_rows,
                                                                    uint32_t dim,
                                                                    int64_t batch_offset)
{
  constexpr uint32_t kWarpSize      = kSqIndexGroupSize;
  constexpr uint32_t kWarpsPerBlock = BlockSize / kWarpSize;

  const uint32_t lane_id = threadIdx.x % kWarpSize;
  const int64_t row_id =
    int64_t(threadIdx.x / kWarpSize) + int64_t(blockIdx.x) * int64_t(kWarpsPerBlock);
  if (row_id >= n_rows) return;

  uint32_t list_id   = 0;
  uint32_t inlist_id = 0;
  if (lane_id == 0) {
    auto source_ix = source_ixs == nullptr ? row_id + batch_offset : source_ixs[row_id];
    list_id        = labels[row_id];
    inlist_id      = atomicAdd(list_sizes_ptr + list_id, 1);
    list_index_ptrs[list_id][inlist_id] = source_ix;
  }
  list_id   = __shfl_sync(0xFFFFFFFFu, list_id, 0);
  inlist_id = __shfl_sync(0xFFFFFFFFu, inlist_id, 0);

  const uint32_t group_offset = inlist_id & ~(kSqIndexGroupSize - 1u);
  const uint32_t ingroup_id   = inlist_id & (kSqIndexGroupSize - 1u);

  const uint32_t padded_dim = ((dim + kSqVecLen - 1u) / kSqVecLen) * kSqVecLen;
  auto* list_dat   = list_data_ptrs[list_id] + static_cast<size_t>(group_offset) * padded_dim;
  const T* src     = new_vectors + row_id * dim;
  const float* ctr = centers + static_cast<size_t>(list_id) * dim;

  for (uint32_t d = lane_id; d < padded_dim; d += kWarpSize) {
    uint8_t out;
    if (d < dim) {
      float val  = utils::mapping<float>{}(src[d]) - ctr[d];
      float dv   = delta[d];
      float v    = vmin[d];
      float code = (dv > 0.0f) ? roundf((val - v) / dv) : 0.0f;
      out        = static_cast<uint8_t>(fminf(fmaxf(code, 0.0f), 255.0f));
    } else {
      out = 0;
    }
    const uint32_t l                                             = (d / kSqVecLen) * kSqVecLen;
    const uint32_t j                                             = d % kSqVecLen;
    list_dat[l * kSqIndexGroupSize + ingroup_id * kSqVecLen + j] = out;
  }
}

template <typename T>
__global__ void compute_residuals_inplace_kernel(
  T* dataset, const float* centers, const uint32_t* labels, int64_t n_rows, uint32_t dim)
{
  const int64_t i = blockIdx.x;
  if (i >= n_rows) return;
  const uint32_t c = labels[i];
  for (uint32_t j = threadIdx.x; j < dim; j += blockDim.x) {
    float val            = utils::mapping<float>{}(dataset[i * dim + j]);
    dataset[i * dim + j] = utils::mapping<T>{}(val - centers[static_cast<size_t>(c) * dim + j]);
  }
}

__global__ void finalize_sq_range_kernel(
  float* vmin_ptr, const float* vmax_ptr, float* delta_ptr, uint32_t dim, float margin_frac)
{
  const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < dim) {
    const float vmin   = vmin_ptr[j];
    const float range  = vmax_ptr[j] - vmin;
    const float margin = range * margin_frac;
    delta_ptr[j]       = (range > 0.0f) ? (range + 2.0f * margin) / 255.0f : 1.0f;
    vmin_ptr[j]        = vmin - margin;
  }
}

struct sq_half_to_float_op {
  __device__ __forceinline__ float operator()(half h) const { return utils::mapping<float>{}(h); }
};

struct sq_outer_add_f32_op {
  const float* a;
  const float* b;
  int64_t len_b;
  __device__ __forceinline__ float operator()(int64_t gid) const
  {
    const int64_t i = gid / len_b;
    const int64_t j = gid % len_b;
    return (a == nullptr ? 0.0f : a[i]) + (b == nullptr ? 0.0f : b[j]);
  }
};

struct sq_cosine_normalize_op {
  float* dists;
  const float* q_norm_ptr;
  const float* center_norm_ptr;
  uint32_t n_lists;
  __device__ __forceinline__ float operator()(int64_t idx) const
  {
    const int64_t query   = idx / n_lists;
    const int64_t cluster = idx % n_lists;
    const float denom     = q_norm_ptr[query] * center_norm_ptr[cluster];
    return (denom > 0.0f) ? (dists[idx] / denom) : 0.0f;
  }
};

struct sq_postprocess_distances_f32_op {
  float scale;
  bool do_sqrt;
  __device__ __forceinline__ float operator()(float v) const
  {
    if (do_sqrt) { v = sqrtf(v); }
    return v * scale;
  }
};

template <int BlockDim>
__launch_bounds__(BlockDim) __global__
  void postprocess_neighbors_i64_kernel(int64_t* neighbors_out,
                                        const uint32_t* neighbors_in,
                                        const int64_t* const* db_indices,
                                        const uint32_t* clusters_to_probe,
                                        const uint32_t* chunk_indices,
                                        uint32_t n_queries,
                                        uint32_t n_probes,
                                        uint32_t topk)
{
  const uint64_t i        = threadIdx.x + BlockDim * uint64_t(blockIdx.x);
  const uint32_t query_ix = static_cast<uint32_t>(i / topk);
  if (query_ix >= n_queries) { return; }
  const uint32_t k = static_cast<uint32_t>(i % topk);
  neighbors_in += static_cast<size_t>(query_ix) * topk;
  neighbors_out += static_cast<size_t>(query_ix) * topk;
  chunk_indices += static_cast<size_t>(query_ix) * n_probes;
  clusters_to_probe += static_cast<size_t>(query_ix) * n_probes;
  uint32_t data_ix        = neighbors_in[k];
  const uint32_t chunk_ix = ivf::detail::find_chunk_ix(data_ix, n_probes, chunk_indices);
  const bool valid        = chunk_ix < n_probes;
  neighbors_out[k]        = valid ? db_indices[clusters_to_probe[chunk_ix]][data_ix]
                                  : ivf::detail::kOutOfBoundsRecord<int64_t>;
}

}  // namespace

template <typename T>
cudaError_t launch_fused_column_minmax_raw(
  const T* data, float* col_min, float* col_max, int64_t n_rows, uint32_t dim, cudaStream_t stream)
{
  constexpr int kBlockSize = 256;
  if (dim == 0 || n_rows <= 0) { return cudaSuccess; }
  if (dim % 4 == 0) {
    fused_column_minmax_kernel<kBlockSize, 4, T>
      <<<dim / 4, kBlockSize, 0, stream>>>(data, col_min, col_max, n_rows, dim);
  } else if (dim % 2 == 0) {
    fused_column_minmax_kernel<kBlockSize, 2, T>
      <<<dim / 2, kBlockSize, 0, stream>>>(data, col_min, col_max, n_rows, dim);
  } else {
    fused_column_minmax_kernel<kBlockSize, 1, T>
      <<<dim, kBlockSize, 0, stream>>>(data, col_min, col_max, n_rows, dim);
  }
  return cudaPeekAtLastError();
}

template <typename T>
cudaError_t launch_encode_and_fill_raw(const uint32_t* labels,
                                       const T* new_vectors,
                                       const float* centers,
                                       const int64_t* source_ixs,
                                       uint8_t** list_data_ptrs,
                                       int64_t** list_index_ptrs,
                                       uint32_t* list_sizes_ptr,
                                       const float* vmin,
                                       const float* delta,
                                       int64_t n_rows,
                                       uint32_t dim,
                                       int64_t batch_offset,
                                       cudaStream_t stream)
{
  if (n_rows <= 0) { return cudaSuccess; }
  constexpr int kBlockSize   = 256;
  constexpr int kWarpsPerBlk = kBlockSize / kSqIndexGroupSize;
  const uint32_t grid        = static_cast<uint32_t>((n_rows + kWarpsPerBlk - 1) / kWarpsPerBlk);
  encode_and_fill_kernel<kBlockSize, T><<<grid, kBlockSize, 0, stream>>>(labels,
                                                                         new_vectors,
                                                                         centers,
                                                                         source_ixs,
                                                                         list_data_ptrs,
                                                                         list_index_ptrs,
                                                                         list_sizes_ptr,
                                                                         vmin,
                                                                         delta,
                                                                         n_rows,
                                                                         dim,
                                                                         batch_offset);
  return cudaPeekAtLastError();
}

template <typename T>
cudaError_t launch_compute_residuals_inplace_raw(T* dataset,
                                                 const float* centers,
                                                 const uint32_t* labels,
                                                 int64_t n_rows,
                                                 uint32_t dim,
                                                 cudaStream_t stream)
{
  if (n_rows <= 0 || dim == 0) { return cudaSuccess; }
  constexpr int kBlock = 256;
  compute_residuals_inplace_kernel<T>
    <<<static_cast<uint32_t>(n_rows), kBlock, 0, stream>>>(dataset, centers, labels, n_rows, dim);
  return cudaPeekAtLastError();
}

cudaError_t launch_add_u32_inplace_raw(uint32_t* dst,
                                       const uint32_t* addend,
                                       uint32_t n,
                                       cudaStream_t stream)
{
  if (n == 0) { return cudaSuccess; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    dst,
                    dst + n,
                    addend,
                    dst,
                    thrust::plus<uint32_t>{});
  return cudaPeekAtLastError();
}

cudaError_t launch_finalize_sq_range_raw(float* vmin_ptr,
                                         const float* vmax_ptr,
                                         float* delta_ptr,
                                         uint32_t dim,
                                         float margin_frac,
                                         cudaStream_t stream)
{
  if (dim == 0) { return cudaSuccess; }
  constexpr uint32_t kBlock = 256;
  const uint32_t grid       = (dim + kBlock - 1u) / kBlock;
  finalize_sq_range_kernel<<<grid, kBlock, 0, stream>>>(
    vmin_ptr, vmax_ptr, delta_ptr, dim, margin_frac);
  return cudaPeekAtLastError();
}

cudaError_t launch_convert_half_to_float_raw(const half* src,
                                             float* dst,
                                             size_t n,
                                             cudaStream_t stream)
{
  if (n == 0) { return cudaSuccess; }
  thrust::transform(
    rmm::exec_policy_nosync(cuda::stream_ref{stream}), src, src + n, dst, sq_half_to_float_op{});
  return cudaPeekAtLastError();
}

cudaError_t launch_outer_add_f32_raw(
  const float* a, int64_t len_a, const float* b, int64_t len_b, float* c, cudaStream_t stream)
{
  const int64_t total = len_a * len_b;
  if (total <= 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   c,
                   c + total,
                   sq_outer_add_f32_op{a, b, len_b});
  return cudaPeekAtLastError();
}

cudaError_t launch_cosine_normalize_dists_raw(float* dists,
                                              const float* q_norm_ptr,
                                              const float* center_norm_ptr,
                                              int64_t total,
                                              uint32_t n_lists,
                                              cudaStream_t stream)
{
  if (total <= 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   dists,
                   dists + total,
                   sq_cosine_normalize_op{dists, q_norm_ptr, center_norm_ptr, n_lists});
  return cudaPeekAtLastError();
}

cudaError_t launch_fill_f32_raw(float* dst, size_t n, float val, cudaStream_t stream)
{
  if (n == 0) { return cudaSuccess; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, n, val);
  return cudaPeekAtLastError();
}

cudaError_t launch_fill_u32_raw(uint32_t* dst, size_t n, uint32_t val, cudaStream_t stream)
{
  if (n == 0) { return cudaSuccess; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, n, val);
  return cudaPeekAtLastError();
}

cudaError_t launch_postprocess_distances_f32_raw(
  float* out, const float* in, size_t n, float scale, bool do_sqrt, cudaStream_t stream)
{
  if (n == 0) { return cudaSuccess; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    in,
                    in + n,
                    out,
                    sq_postprocess_distances_f32_op{scale, do_sqrt});
  return cudaPeekAtLastError();
}

cudaError_t launch_postprocess_neighbors_i64_raw(int64_t* neighbors_out,
                                                 const uint32_t* neighbors_in,
                                                 const int64_t* const* db_indices,
                                                 const uint32_t* clusters_to_probe,
                                                 const uint32_t* chunk_indices,
                                                 uint32_t n_queries,
                                                 uint32_t n_probes,
                                                 uint32_t topk,
                                                 cudaStream_t stream)
{
  constexpr int kPNThreads = 256;
  const size_t total       = static_cast<size_t>(n_queries) * topk;
  const uint32_t blocks    = static_cast<uint32_t>((total + kPNThreads - 1) / kPNThreads);
  if (blocks == 0) { return cudaSuccess; }
  postprocess_neighbors_i64_kernel<kPNThreads><<<blocks, kPNThreads, 0, stream>>>(neighbors_out,
                                                                                  neighbors_in,
                                                                                  db_indices,
                                                                                  clusters_to_probe,
                                                                                  chunk_indices,
                                                                                  n_queries,
                                                                                  n_probes,
                                                                                  topk);
  return cudaPeekAtLastError();
}

template cudaError_t launch_fused_column_minmax_raw<float>(
  const float*, float*, float*, int64_t, uint32_t, cudaStream_t);
template cudaError_t launch_fused_column_minmax_raw<half>(
  const half*, float*, float*, int64_t, uint32_t, cudaStream_t);
template cudaError_t launch_encode_and_fill_raw<float>(const uint32_t*,
                                                       const float*,
                                                       const float*,
                                                       const int64_t*,
                                                       uint8_t**,
                                                       int64_t**,
                                                       uint32_t*,
                                                       const float*,
                                                       const float*,
                                                       int64_t,
                                                       uint32_t,
                                                       int64_t,
                                                       cudaStream_t);
template cudaError_t launch_encode_and_fill_raw<half>(const uint32_t*,
                                                      const half*,
                                                      const float*,
                                                      const int64_t*,
                                                      uint8_t**,
                                                      int64_t**,
                                                      uint32_t*,
                                                      const float*,
                                                      const float*,
                                                      int64_t,
                                                      uint32_t,
                                                      int64_t,
                                                      cudaStream_t);
template cudaError_t launch_compute_residuals_inplace_raw<float>(
  float*, const float*, const uint32_t*, int64_t, uint32_t, cudaStream_t);
template cudaError_t launch_compute_residuals_inplace_raw<half>(
  half*, const float*, const uint32_t*, int64_t, uint32_t, cudaStream_t);

}  // namespace cuvs::neighbors::ivf_sq::detail
