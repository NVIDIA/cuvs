/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/**
 * Device helpers of the range mode's top-k path (see `topk_cut_args` in ann_types.hpp): convert
 * the queries to the dataset type, score the top-k candidates (the algorithm's distances, or an
 * exact fp32 re-score against the dataset rows), keep the candidates within each query's radius
 * and write them as a CSR matrix.
 */

#include "../common/ann_types.hpp"

#include <raft/core/error.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <memory>

namespace cuvs::bench::topk_range {

constexpr int kBlock = 256;

template <typename T>
__global__ void convert_kernel(const float* in, T* out, size_t n)
{
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n;
       i += size_t(gridDim.x) * blockDim.x) {
    out[i] = static_cast<T>(in[i]);
  }
}

__device__ inline auto in_range(float s, float r, bool larger_is_better) -> bool
{
  return larger_is_better ? s >= r : s <= r;
}

/** Score the candidates of query `blockIdx.y`, flag those in range and count them. */
template <typename T>
__global__ void score_kernel(topk_cut_args<T> a)
{
  using block_reduce = cub::BlockReduce<int, kBlock>;
  __shared__ typename block_reduce::TempStorage reduce_tmp;
  const int64_t q    = blockIdx.y;
  const int64_t base = q * a.k;
  const float r      = a.radii[q];
  int count          = 0;
  if (!a.refine) {
    for (int64_t j = blockIdx.x * int64_t(kBlock) + threadIdx.x; j < a.k;
         j += int64_t(gridDim.x) * kBlock) {
      const int64_t id   = a.neighbors[base + j];
      const float s      = a.distance_sign * a.distances[base + j];
      const bool f       = id >= 0 && id < a.n_rows && in_range(s, r, a.larger_is_better);
      a.scores[base + j] = s;
      a.flags[base + j]  = f;
      count += f;
    }
  } else {
    // One warp per candidate: fp32 accumulation over the row.
    constexpr int kWarps = kBlock / 32;
    const int warp       = threadIdx.x / 32;
    const int lane       = threadIdx.x % 32;
    const float* qv      = a.queries + q * a.dim;
    for (int64_t j = blockIdx.x * int64_t(kWarps) + warp; j < a.k;
         j += int64_t(gridDim.x) * kWarps) {
      const int64_t id = a.neighbors[base + j];
      const bool valid = id >= 0 && id < a.n_rows;
      float acc        = 0.0f;
      if (valid) {
        const T* row = a.dataset + id * a.dim;
        for (int64_t c = lane; c < a.dim; c += 32) {
          const float x = static_cast<float>(row[c]);
          const float y = qv[c];
          acc += a.inner_product ? x * y : (x - y) * (x - y);
        }
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor_sync(0xffffffffu, acc, o);
      }
      if (lane == 0) {
        const bool f       = valid && in_range(acc, r, a.larger_is_better);
        a.scores[base + j] = acc;
        a.flags[base + j]  = f;
        count += f;
      }
    }
  }
  const int total = block_reduce(reduce_tmp).Sum(count);
  if (threadIdx.x == 0 && total > 0) {
    atomicAdd(reinterpret_cast<unsigned long long*>(a.counts + q),
              static_cast<unsigned long long>(total));
  }
}

/** Exclusive scan of the counts into the row offsets (one block). */
__global__ void scan_kernel(const int64_t* counts, int64_t* row_offsets, int64_t n)
{
  using block_scan = cub::BlockScan<int64_t, kBlock>;
  __shared__ typename block_scan::TempStorage scan_tmp;
  __shared__ int64_t carry;
  if (threadIdx.x == 0) { carry = 0; }
  __syncthreads();
  for (int64_t b = 0; b < n; b += kBlock) {
    const int64_t i = b + threadIdx.x;
    const int64_t c = i < n ? counts[i] : 0;
    int64_t pos, sum;
    block_scan(scan_tmp).ExclusiveSum(c, pos, sum);
    if (i < n) { row_offsets[i] = carry + pos; }
    __syncthreads();
    if (threadIdx.x == 0) { carry += sum; }
    __syncthreads();
  }
  if (threadIdx.x == 0) { row_offsets[n] = carry; }
}

/** Write the flagged candidates of query `blockIdx.x` in candidate order. */
template <typename T>
__global__ void compact_kernel(topk_cut_args<T> a)
{
  using block_scan = cub::BlockScan<int, kBlock>;
  __shared__ typename block_scan::TempStorage scan_tmp;
  __shared__ int64_t written;
  const int64_t q    = blockIdx.x;
  const int64_t base = q * a.k;
  const int64_t out  = a.row_offsets[q];
  if (threadIdx.x == 0) { written = 0; }
  __syncthreads();
  for (int64_t b = 0; b < a.k; b += kBlock) {
    const int64_t j = b + threadIdx.x;
    const int f     = j < a.k ? a.flags[base + j] : 0;
    int pos, sum;
    block_scan(scan_tmp).ExclusiveSum(f, pos, sum);
    if (f) {
      a.indices[out + written + pos]       = a.neighbors[base + j];
      a.out_distances[out + written + pos] = a.scores[base + j];
    }
    __syncthreads();
    if (threadIdx.x == 0) { written += sum; }
    __syncthreads();
  }
}

template <typename T>
void convert_queries(const float* in, T* out, size_t n, cudaStream_t stream)
{
  const auto blocks = static_cast<unsigned>(std::min<size_t>((n + kBlock - 1) / kBlock, 65535));
  convert_kernel<T><<<std::max(blocks, 1u), kBlock, 0, stream>>>(in, out, n);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename T>
auto count(const topk_cut_args<T>& a) -> int64_t
{
  RAFT_EXPECTS(a.n_queries <= 65535, "the top-k path supports up to 65535 queries per batch");
  RAFT_CUDA_TRY(cudaMemsetAsync(a.counts, 0, a.n_queries * sizeof(int64_t), a.stream));
  const int64_t per_block = a.refine ? kBlock / 32 : kBlock;
  const auto x =
    static_cast<unsigned>(std::clamp<int64_t>((a.k + per_block - 1) / per_block, 1, 64));
  score_kernel<T><<<dim3(x, static_cast<unsigned>(a.n_queries)), kBlock, 0, a.stream>>>(a);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  scan_kernel<<<1, kBlock, 0, a.stream>>>(a.counts, a.row_offsets, a.n_queries);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  // A pinned slot per thread for the count, freed when the thread exits (open-loop servers are
  // threads of one benchmark).
  thread_local std::unique_ptr<int64_t, void (*)(int64_t*)> h_total{
    [] {
      int64_t* p = nullptr;
      RAFT_CUDA_TRY(cudaMallocHost(&p, sizeof(int64_t)));
      return p;
    }(),
    [](int64_t* p) { cudaFreeHost(p); }};
  RAFT_CUDA_TRY(cudaMemcpyAsync(
    h_total.get(), a.row_offsets + a.n_queries, sizeof(int64_t), cudaMemcpyDeviceToHost, a.stream));
  RAFT_CUDA_TRY(cudaStreamSynchronize(a.stream));
  return *h_total.get();
}

template <typename T>
void compact(const topk_cut_args<T>& a)
{
  compact_kernel<T><<<static_cast<unsigned>(a.n_queries), kBlock, 0, a.stream>>>(a);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  // The answer is complete on return, as with the algorithms' own range searches.
  RAFT_CUDA_TRY(cudaStreamSynchronize(a.stream));
}

/** Install the helpers for dataset type `T` (once per executable). */
template <typename T>
auto install() -> bool
{
  auto& ops           = topk_range_ops_instance<T>;
  ops.convert_queries = &convert_queries<T>;
  ops.count           = &count<T>;
  ops.compact         = &compact<T>;
  return true;
}

}  // namespace cuvs::bench::topk_range
