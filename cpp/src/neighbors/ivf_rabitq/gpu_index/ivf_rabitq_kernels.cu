/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../defines.hpp"
#include "../jit_lto_kernels/kernel_params.cuh"
#include "../utils/reductions.cuh"
#include "ivf_gpu_types.hpp"
#include "searcher_gpu_quantize_query.cuh"

#include <raft/random/rng.cuh>

#include <cuda/stream>
#include <rmm/device_buffer.hpp>
#include <rmm/exec_policy.hpp>

#include <cub/device/device_reduce.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <thrust/copy.h>
#include <thrust/fill.h>
#include <thrust/tabulate.h>
#include <thrust/transform.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::agglomerative::detail {
cudaError_t cub_exclusive_sum_i64(void* temp_storage,
                                  size_t& temp_bytes,
                                  const int64_t* d_in,
                                  int64_t* d_out,
                                  size_t n,
                                  cudaStream_t s);
}  // namespace cuvs::cluster::agglomerative::detail

namespace cuvs::neighbors::ivf_rabitq::detail {

namespace {

__global__ void build_cluster_meta_kernel(GPUClusterMetaData* d_cluster_meta,
                                          const unsigned long long* d_counts,
                                          const size_t* d_offsets,
                                          size_t num_centroids)
{
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_centroids) {
    d_cluster_meta[idx] = GPUClusterMetaData(d_counts[idx], d_offsets[idx]);
  }
}

__global__ void scatter_pids_kernel(PID* d_flat_pids,
                                    const PID* d_cluster_ids,
                                    size_t* d_atomic_counters,
                                    size_t num_vectors)
{
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < num_vectors) {
    const PID cid = d_cluster_ids[idx];
    const size_t pos =
      atomicAdd(reinterpret_cast<unsigned long long*>(&d_atomic_counters[cid]), 1ULL);
    d_flat_pids[pos] = static_cast<PID>(idx);
  }
}

__global__ void prepare_keys_values_kernel(const int* d_raft_idx,
                                           uint32_t* d_cluster_keys,
                                           uint32_t* d_query_values,
                                           int total_pairs,
                                           int nprobe)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < total_pairs) {
    d_cluster_keys[tid] = static_cast<uint32_t>(d_raft_idx[tid]);
    d_query_values[tid] = static_cast<uint32_t>(tid / nprobe);
  }
}

__global__ void combine_to_pairs_kernel(const uint32_t* d_sorted_clusters,
                                        const uint32_t* d_sorted_queries,
                                        ClusterQueryPair* d_sorted_pairs,
                                        int total_pairs)
{
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < total_pairs) {
    d_sorted_pairs[tid].cluster_idx = static_cast<int>(d_sorted_clusters[tid]);
    d_sorted_pairs[tid].query_idx   = static_cast<int>(d_sorted_queries[tid]);
  }
}

__global__ void compute_query_factors_warp_kernel(const float* d_query,
                                                  float* d_G_k1xSumq,
                                                  float* d_G_kbxSumq,
                                                  size_t num_queries,
                                                  size_t D,
                                                  size_t ex_bits)
{
  const int warp_id         = threadIdx.x / 32;
  const int lane_id         = threadIdx.x % 32;
  const int warps_per_block = blockDim.x / 32;
  const size_t query_idx    = static_cast<size_t>(blockIdx.x) * warps_per_block + warp_id;
  if (query_idx >= num_queries) { return; }

  const float c_1    = -0.5f;
  const float c_b    = -static_cast<float>((1 << (ex_bits + 1)) - 1) / 2.0f;
  const float* query = d_query + query_idx * D;

  float sum = 0.0f;
  for (size_t i = lane_id; i < D; i += 32) {
    sum += query[i];
  }
  sum = warpReduceSum(sum);

  if (lane_id == 0) {
    d_G_k1xSumq[query_idx] = sum * c_1;
    d_G_kbxSumq[query_idx] = sum * c_b;
  }
}

struct rabitq_outer_add_f32_op {
  const float* a;
  const float* b;
  size_t len_b;
  __device__ __forceinline__ float operator()(size_t gid) const
  {
    const size_t i = gid / len_b;
    const size_t j = gid % len_b;
    return (a == nullptr ? 0.0f : a[i]) + (b == nullptr ? 0.0f : b[j]);
  }
};

struct rabitq_clamp_min_zero_op {
  __device__ __forceinline__ float operator()(float v) const { return fmaxf(v, 0.0f); }
};

__global__ void precompute_all_luts_f32_kernel(const float* d_query,
                                               float* d_lut_for_queries,
                                               size_t num_queries,
                                               size_t D)
{
  const size_t query_idx = blockIdx.x;
  if (query_idx >= num_queries) { return; }

  const size_t num_chunks         = D / BITS_PER_CHUNK;
  const size_t lut_per_query_size = num_chunks * LUT_SIZE;
  float* query_lut                = d_lut_for_queries + query_idx * lut_per_query_size;
  const float* query_vec          = d_query + query_idx * D;

  for (size_t chunk_idx = threadIdx.x; chunk_idx < num_chunks; chunk_idx += blockDim.x) {
    const size_t dim_start = chunk_idx * BITS_PER_CHUNK;
    for (int lut_entry = 0; lut_entry < LUT_SIZE; lut_entry++) {
      float sum = 0.0f;
      for (int bit_idx = 0; bit_idx < BITS_PER_CHUNK; bit_idx++) {
        const size_t dim = dim_start + bit_idx;
        if (dim < D && (lut_entry & (1 << (BITS_PER_CHUNK - 1 - bit_idx)))) {
          sum += query_vec[dim];
        }
      }
      query_lut[chunk_idx * LUT_SIZE + lut_entry] = sum;
    }
  }
}

__global__ void precompute_all_luts_fp16_kernel(const float* d_query,
                                                lut_dtype* d_lut_for_queries,
                                                size_t num_queries,
                                                size_t D)
{
  const size_t query_idx = blockIdx.x;
  if (query_idx >= num_queries) { return; }

  const size_t num_chunks         = D / BITS_PER_CHUNK;
  const size_t lut_per_query_size = num_chunks * LUT_SIZE;
  lut_dtype* query_lut            = d_lut_for_queries + query_idx * lut_per_query_size;
  const float* query_vec          = d_query + query_idx * D;

  for (size_t chunk_idx = threadIdx.x; chunk_idx < num_chunks; chunk_idx += blockDim.x) {
    const size_t dim_start = chunk_idx * BITS_PER_CHUNK;
    for (int lut_entry = 0; lut_entry < LUT_SIZE; lut_entry++) {
      float sum = 0.0f;
      for (int bit_idx = 0; bit_idx < BITS_PER_CHUNK; bit_idx++) {
        const size_t dim = dim_start + bit_idx;
        if (dim < D && (lut_entry & (1 << (BITS_PER_CHUNK - 1 - bit_idx)))) {
          sum += query_vec[dim];
        }
      }
      query_lut[chunk_idx * LUT_SIZE + lut_entry] = __float2half(sum);
    }
  }
}

__global__ void probed_cluster_stats_kernel(const ClusterQueryPair* d_pairs,
                                            size_t num_pairs,
                                            const GPUClusterMetaData* d_meta,
                                            uint32_t* d_max_cluster_size,
                                            unsigned long long* d_probed_counts,
                                            bool compute_counts)
{
  const size_t tid    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  for (size_t i = tid; i < num_pairs; i += stride) {
    const ClusterQueryPair p    = d_pairs[i];
    const uint32_t cluster_size = static_cast<uint32_t>(d_meta[p.cluster_idx].num);
    atomicMax(d_max_cluster_size, cluster_size);
    if (compute_counts) {
      atomicAdd(&d_probed_counts[p.query_idx], static_cast<unsigned long long>(cluster_size));
    }
  }
}

}  // namespace

cudaError_t launch_build_cluster_meta_raw(cudaStream_t stream,
                                          GPUClusterMetaData* d_cluster_meta,
                                          const unsigned long long* d_counts,
                                          const size_t* d_offsets,
                                          size_t num_centroids)
{
  if (num_centroids == 0) { return cudaSuccess; }
  constexpr int kBlock = 256;
  const uint32_t grid  = static_cast<uint32_t>((num_centroids + kBlock - 1) / kBlock);
  build_cluster_meta_kernel<<<grid, kBlock, 0, stream>>>(
    d_cluster_meta, d_counts, d_offsets, num_centroids);
  return cudaPeekAtLastError();
}

cudaError_t launch_scatter_pids_raw(cudaStream_t stream,
                                    PID* d_flat_pids,
                                    const PID* d_cluster_ids,
                                    size_t* d_atomic_counters,
                                    size_t num_vectors)
{
  if (num_vectors == 0) { return cudaSuccess; }
  constexpr int kBlock = 256;
  const uint32_t grid  = static_cast<uint32_t>((num_vectors + kBlock - 1) / kBlock);
  scatter_pids_kernel<<<grid, kBlock, 0, stream>>>(
    d_flat_pids, d_cluster_ids, d_atomic_counters, num_vectors);
  return cudaPeekAtLastError();
}

cudaError_t cub_exclusive_sum_ull_to_size_t_raw(void* temp_storage,
                                                size_t& temp_storage_bytes,
                                                const unsigned long long* d_in,
                                                size_t* d_out,
                                                size_t num_items,
                                                cudaStream_t stream)
{
  static_assert(sizeof(unsigned long long) == sizeof(int64_t) && sizeof(size_t) == sizeof(int64_t));
  return cuvs::cluster::agglomerative::detail::cub_exclusive_sum_i64(
    temp_storage,
    temp_storage_bytes,
    reinterpret_cast<const int64_t*>(d_in),
    reinterpret_cast<int64_t*>(d_out),
    num_items,
    stream);
}

cudaError_t launch_prepare_keys_values_raw(cudaStream_t stream,
                                           const int* d_raft_idx,
                                           uint32_t* d_cluster_keys,
                                           uint32_t* d_query_values,
                                           int batch_size,
                                           int nprobe)
{
  const int total_pairs = batch_size * nprobe;
  if (total_pairs <= 0) { return cudaSuccess; }
  constexpr int kBlock = 256;
  const int grid       = (total_pairs + kBlock - 1) / kBlock;
  prepare_keys_values_kernel<<<grid, kBlock, 0, stream>>>(
    d_raft_idx, d_cluster_keys, d_query_values, total_pairs, nprobe);
  return cudaPeekAtLastError();
}

cudaError_t launch_combine_to_pairs_raw(cudaStream_t stream,
                                        const uint32_t* d_sorted_clusters,
                                        const uint32_t* d_sorted_queries,
                                        ClusterQueryPair* d_sorted_pairs,
                                        int total_pairs)
{
  if (total_pairs <= 0) { return cudaSuccess; }
  constexpr int kBlock = 256;
  const int grid       = (total_pairs + kBlock - 1) / kBlock;
  combine_to_pairs_kernel<<<grid, kBlock, 0, stream>>>(
    d_sorted_clusters, d_sorted_queries, d_sorted_pairs, total_pairs);
  return cudaPeekAtLastError();
}

cudaError_t launch_compute_query_factors_f32_raw(cudaStream_t stream,
                                                 const float* d_query,
                                                 float* d_G_k1xSumq,
                                                 float* d_G_kbxSumq,
                                                 size_t num_queries,
                                                 size_t D,
                                                 size_t ex_bits)
{
  if (num_queries == 0) { return cudaSuccess; }
  constexpr int kBlock = 256;
  constexpr int kWarps = kBlock / 32;
  const uint32_t grid  = static_cast<uint32_t>((num_queries + kWarps - 1) / kWarps);
  compute_query_factors_warp_kernel<<<grid, kBlock, 0, stream>>>(
    d_query, d_G_k1xSumq, d_G_kbxSumq, num_queries, D, ex_bits);
  return cudaPeekAtLastError();
}

cudaError_t launch_ivf_rabitq_outer_add_f32_raw(
  cudaStream_t stream, const float* a, size_t len_a, const float* b, size_t len_b, float* c)
{
  const size_t total = len_a * len_b;
  if (total == 0) { return cudaSuccess; }
  thrust::tabulate(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                   c,
                   c + total,
                   rabitq_outer_add_f32_op{a, b, len_b});
  return cudaPeekAtLastError();
}

cudaError_t launch_clamp_min_zero_f32_raw(cudaStream_t stream, float* data, size_t n)
{
  if (n == 0) { return cudaSuccess; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream}),
                    data,
                    data + n,
                    data,
                    rabitq_clamp_min_zero_op{});
  return cudaPeekAtLastError();
}

cudaError_t launch_cast_u32_to_i64_raw(cudaStream_t stream,
                                       const uint32_t* src,
                                       int64_t* dst,
                                       size_t n)
{
  if (n == 0) { return cudaSuccess; }
  thrust::copy(rmm::exec_policy_nosync(cuda::stream_ref{stream}), src, src + n, dst);
  return cudaPeekAtLastError();
}

cudaError_t launch_precompute_luts_f32_raw(
  cudaStream_t stream, const float* d_query, float* d_lut, size_t num_queries, size_t D)
{
  if (num_queries == 0) { return cudaSuccess; }
  precompute_all_luts_f32_kernel<<<static_cast<uint32_t>(num_queries), 256, 0, stream>>>(
    d_query, d_lut, num_queries, D);
  return cudaPeekAtLastError();
}

cudaError_t launch_precompute_luts_fp16_raw(
  cudaStream_t stream, const float* d_query, lut_dtype* d_lut, size_t num_queries, size_t D)
{
  if (num_queries == 0) { return cudaSuccess; }
  precompute_all_luts_fp16_kernel<<<static_cast<uint32_t>(num_queries), 256, 0, stream>>>(
    d_query, d_lut, num_queries, D);
  return cudaPeekAtLastError();
}

cudaError_t launch_fill_f32_raw(cudaStream_t stream, float* dst, size_t n, float val)
{
  if (n == 0) { return cudaSuccess; }
  thrust::fill_n(rmm::exec_policy_nosync(cuda::stream_ref{stream}), dst, n, val);
  return cudaPeekAtLastError();
}

cudaError_t launch_probed_cluster_stats_raw(cudaStream_t stream,
                                            const ClusterQueryPair* d_cluster_query_pairs,
                                            size_t num_pairs,
                                            const GPUClusterMetaData* d_cluster_meta,
                                            uint32_t* d_max_probed_cluster_size,
                                            unsigned long long* d_probed_vectors_count,
                                            bool compute_vectors_count)
{
  if (num_pairs == 0) { return cudaSuccess; }
  constexpr uint32_t kBlock = 256;
  const uint32_t grid =
    static_cast<uint32_t>(std::min<size_t>((num_pairs + kBlock - 1) / kBlock, 65535));
  probed_cluster_stats_kernel<<<grid, kBlock, 0, stream>>>(d_cluster_query_pairs,
                                                           num_pairs,
                                                           d_cluster_meta,
                                                           d_max_probed_cluster_size,
                                                           d_probed_vectors_count,
                                                           compute_vectors_count);
  return cudaPeekAtLastError();
}

cudaError_t launch_reduce_max_ull_raw(cudaStream_t stream,
                                      const unsigned long long* d_in,
                                      size_t n,
                                      unsigned long long* d_out)
{
  if (n == 0) { return cudaSuccess; }
  size_t bytes = 0;
  auto err     = cub::DeviceReduce::Max(nullptr, bytes, d_in, d_out, n, stream);
  if (err != cudaSuccess) { return err; }
  rmm::device_buffer temp(bytes, cuda::stream_ref{stream});
  return cub::DeviceReduce::Max(temp.data(), bytes, d_in, d_out, n, stream);
}

cudaError_t launch_quantize_queries_raw(cudaStream_t stream,
                                        bool rabitq_quantize,
                                        bool use_4bit,
                                        const float* queries,
                                        float* query_ranges,
                                        int8_t* quantized_queries,
                                        float* widths,
                                        uint32_t* packed_queries,
                                        size_t num_queries,
                                        size_t D,
                                        size_t num_bits,
                                        size_t num_words,
                                        float best_rescaling_factor)
{
  if (num_queries == 0) { return cudaSuccess; }
  constexpr int kBlock = 256;
  const int q_grid     = static_cast<int>(num_queries);
  if (rabitq_quantize) {
    const size_t smem = D * sizeof(float) + kBlock * sizeof(float);
    exrabitq_quantize_query<kBlock><<<q_grid, kBlock, smem, stream>>>(
      queries, num_queries, D, num_bits, best_rescaling_factor, 1.9f, quantized_queries, widths);
  } else {
    findQueryRanges<<<q_grid, kBlock, 0, stream>>>(
      queries, query_ranges, static_cast<int>(num_queries), static_cast<int>(D));
    if (use_4bit) {
      quantizeQueriesToInt4<<<q_grid, kBlock, 0, stream>>>(queries,
                                                           query_ranges,
                                                           quantized_queries,
                                                           widths,
                                                           static_cast<int>(num_queries),
                                                           static_cast<int>(D));
    } else {
      quantizeQueriesToInt8<<<q_grid, kBlock, 0, stream>>>(queries,
                                                           query_ranges,
                                                           quantized_queries,
                                                           widths,
                                                           static_cast<int>(num_queries),
                                                           static_cast<int>(D));
    }
  }
  cudaError_t err = cudaPeekAtLastError();
  if (err != cudaSuccess) { return err; }

  const int pack_grid =
    static_cast<int>((num_queries * num_bits * num_words + kBlock - 1) / kBlock);
  if (use_4bit) {
    packInt4QueryBitPlanes<<<pack_grid, kBlock, 0, stream>>>(
      quantized_queries, packed_queries, static_cast<int>(num_queries), static_cast<int>(D));
  } else {
    packInt8QueryBitPlanes<<<pack_grid, kBlock, 0, stream>>>(
      quantized_queries, packed_queries, static_cast<int>(num_queries), static_cast<int>(D));
  }
  return cudaPeekAtLastError();
}

cudaError_t launch_rabitq_fill_normal_f32_raw(cudaStream_t stream,
                                              float* dst,
                                              size_t n,
                                              uint64_t seed)
{
  if (n == 0) { return cudaSuccess; }
  raft::random::RngState rng(seed);
  raft::random::detail::normal(rng, dst, n, 0.0f, 1.0f, stream);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail
