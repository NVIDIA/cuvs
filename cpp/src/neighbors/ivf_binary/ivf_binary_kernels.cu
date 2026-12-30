/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ivf_binary_kernels.hpp"

#include <raft/util/cuda_rt_essentials.hpp>

#include <cuda/stream>
#include <rmm/exec_policy.hpp>

#include <cub/util_type.cuh>
#include <cub/warp/warp_reduce.cuh>
#include <thrust/functional.h>
#include <thrust/transform.h>

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <limits>

namespace cuvs::neighbors::ivf_binary::detail {

namespace {

constexpr int kWarpSize      = 32;
constexpr int kArgminThreads = 256;
constexpr int kWarpsPerBlock = kArgminThreads / kWarpSize;

struct u32_to_f32_op {
  __device__ __forceinline__ float operator()(uint32_t v) const { return static_cast<float>(v); }
};

struct argmin_u32_op {
  __device__ __forceinline__ cub::KeyValuePair<uint32_t, uint32_t> operator()(
    const cub::KeyValuePair<uint32_t, uint32_t>& a,
    const cub::KeyValuePair<uint32_t, uint32_t>& b) const
  {
    if (b.value < a.value || (b.value == a.value && b.key < a.key)) { return b; }
    return a;
  }
};

// Warp-per-row argmin over BitwiseHamming distances with smallest-index tie-breaking.
__global__ void argmin_u32_rows_kernel(const uint32_t* dists,
                                       int64_t n_rows,
                                       int64_t n_cols,
                                       uint32_t* labels)
{
  using WarpReduce = cub::WarpReduce<cub::KeyValuePair<uint32_t, uint32_t>>;
  __shared__ typename WarpReduce::TempStorage temp_storage[kWarpsPerBlock];

  const int warp_in_block = threadIdx.x / kWarpSize;
  const int warp_id       = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
  const int lane          = threadIdx.x & (kWarpSize - 1);
  if (warp_id >= n_rows) { return; }

  const uint32_t* row = dists + static_cast<size_t>(warp_id) * n_cols;
  cub::KeyValuePair<uint32_t, uint32_t> best{0u, std::numeric_limits<uint32_t>::max()};
  for (int64_t c = lane; c < n_cols; c += kWarpSize) {
    uint32_t d = row[c];
    if (d < best.value) {
      best.value = d;
      best.key   = static_cast<uint32_t>(c);
    }
  }
  best = WarpReduce(temp_storage[warp_in_block]).Reduce(best, argmin_u32_op{});
  if (lane == 0) { labels[warp_id] = best.key; }
}

// One thread per input byte; list sizes bound every per-bit count by uint32_t.
__global__ void accumulate_center_counts(
  const uint8_t* data, const uint32_t* labels, uint32_t* counts, uint64_t n_elements, uint32_t dim)
{
  const uint64_t offset = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (offset >= n_elements) { return; }
  const auto row      = offset / dim;
  const auto col      = offset % dim;
  auto* output        = counts + (uint64_t(labels[row]) * dim + col) * 8;
  const uint8_t value = data[offset];
  for (int bit = 0; bit < 8; ++bit) {
    if ((value >> bit) & 1) { atomicAdd(output + bit, 1u); }
  }
}

// One thread per packed center byte avoids map_offset's Veclen={1..16} unroll over uint8_t.
__global__ void pack_adaptive_centers(const uint32_t* counts,
                                      const uint32_t* list_sizes,
                                      uint8_t* centers,
                                      uint64_t n_elements,
                                      uint32_t dim)
{
  const uint64_t offset = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (offset >= n_elements) { return; }
  const auto list_size = list_sizes[offset / dim];
  if (list_size == 0) { return; }
  uint8_t packed = 0;
  for (int bit = 0; bit < 8; ++bit) {
    if (uint64_t(counts[offset * 8 + bit]) * 2 > list_size) { packed |= uint8_t(1u << bit); }
  }
  centers[offset] = packed;
}

}  // namespace

void argmin_u32_rows(
  const uint32_t* dists, int64_t n_rows, int64_t n_lists, uint32_t* labels, cuda::stream_ref stream)
{
  if (n_rows <= 0) { return; }
  const int64_t n_blocks = (n_rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
  argmin_u32_rows_kernel<<<static_cast<unsigned int>(n_blocks), kArgminThreads, 0, stream.get()>>>(
    dists, n_rows, n_lists, labels);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void add_u32_inplace(uint32_t* dst, const uint32_t* rhs, int64_t n, cuda::stream_ref stream)
{
  if (n <= 0) { return; }
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream.get()}),
                    dst,
                    dst + n,
                    rhs,
                    dst,
                    thrust::plus<uint32_t>{});
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void update_adaptive_centers(const uint8_t* new_vectors,
                             const uint32_t* labels,
                             uint32_t* counts,
                             const uint32_t* list_sizes_ptr,
                             uint8_t* centers,
                             int64_t n_rows,
                             uint32_t n_lists,
                             uint32_t dim,
                             cuda::stream_ref stream)
{
  const auto n_elements = uint64_t(n_rows) * dim;
  if (n_elements > 0) {
    accumulate_center_counts<<<static_cast<unsigned int>((n_elements + 255) / 256),
                               256,
                               0,
                               stream.get()>>>(new_vectors, labels, counts, n_elements, dim);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  const auto n_center_bytes = uint64_t(n_lists) * dim;
  if (n_center_bytes > 0) {
    pack_adaptive_centers<<<static_cast<unsigned int>((n_center_bytes + 255) / 256),
                            256,
                            0,
                            stream.get()>>>(counts, list_sizes_ptr, centers, n_center_bytes, dim);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

void cast_u32_to_f32(const uint32_t* src, float* dst, size_t n, cuda::stream_ref stream)
{
  if (n == 0) { return; }
  thrust::transform(
    rmm::exec_policy_nosync(cuda::stream_ref{stream.get()}), src, src + n, dst, u32_to_f32_op{});
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::neighbors::ivf_binary::detail
