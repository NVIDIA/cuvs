/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/single_linkage_ops.hpp"

#include <cuda_runtime.h>
#include <mma.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::agglomerative::detail {
namespace {

constexpr size_t kBlock = 256;

inline uint32_t grid_1d(size_t n) { return static_cast<uint32_t>((n + kBlock - 1) / kBlock); }

// Genuine cuVS dendrogram label-inheritance kernel (from agglomerative.cuh).
__global__ void inherit_labels_i32_kernel(const int* children,
                                          const int* levels,
                                          size_t n_leaves,
                                          int* labels,
                                          int cut_level,
                                          int n_vertices)
{
  const int tid = blockDim.x * blockIdx.x + threadIdx.x;
  if (tid < n_vertices) {
    int node      = children[tid];
    int cur_level = tid / 2;
    if (cur_level > cut_level) return;

    int cur_parent = node;
    int label      = labels[cur_parent];
    while (label == -1) {
      cur_parent = cur_level + static_cast<int>(n_leaves);
      cur_level  = levels[cur_parent];
      label      = labels[cur_parent];
    }
    labels[node] = label;
  }
}

}  // namespace

void inherit_labels_i32(const int* children,
                        const int* levels,
                        size_t n_leaves,
                        int* labels,
                        int cut_level,
                        int n_vertices,
                        cudaStream_t stream)
{
  if (n_vertices <= 0) return;
  inherit_labels_i32_kernel<<<grid_1d(static_cast<size_t>(n_vertices)), kBlock, 0, stream>>>(
    children, levels, n_leaves, labels, cut_level, n_vertices);
}

}  // namespace cuvs::cluster::agglomerative::detail

namespace cuvs::cluster::kmeans::detail {
namespace {

constexpr int kBlock    = 256;
constexpr int kWarpSize = 32;

// Genuine cuVS TF32/FP32 fused row-norm kernel (from minClusterDistanceCompute.cu).
template <bool Fp32>
__global__ void fp32_tf32_norms_kernel(const float* input,
                                       float* fp32_norms,
                                       float* tf32_norms,
                                       int64_t rows,
                                       int64_t cols,
                                       bool take_sqrt,
                                       int lanes_per_row,
                                       int log2_lanes)
{
  constexpr int kRows       = 2;
  const int groups_per_warp = kWarpSize >> log2_lanes;
  const int lane            = threadIdx.x & (kWarpSize - 1);
  const int sub             = lane & (lanes_per_row - 1);
  const auto warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) / kWarpSize;
  const auto stride =
    static_cast<int64_t>(gridDim.x) * (blockDim.x / kWarpSize) * groups_per_warp * kRows;

  for (int64_t base = warp * groups_per_warp * kRows; base < rows; base += stride) {
    float fp32_sum[kRows]{};
    float tf32_sum[kRows]{};
    const int64_t first_row = base + (lane >> log2_lanes);
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      const int64_t row = first_row + r * groups_per_warp;
      if (row >= rows) { continue; }
      const float* row_ptr = input + row * cols;
      for (int64_t col = sub; col < cols; col += lanes_per_row) {
        float value = row_ptr[col];
        if constexpr (Fp32) { fp32_sum[r] += value * value; }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        value = nvcuda::wmma::__float_to_tf32(value);
#endif
        tf32_sum[r] += value * value;
      }
    }
#pragma unroll
    for (int r = 0; r < kRows; r++) {
      for (int offset = lanes_per_row >> 1; offset > 0; offset >>= 1) {
        if constexpr (Fp32) { fp32_sum[r] += __shfl_xor_sync(0xffffffffu, fp32_sum[r], offset); }
        tf32_sum[r] += __shfl_xor_sync(0xffffffffu, tf32_sum[r], offset);
      }
      const int64_t row = first_row + r * groups_per_warp;
      if (sub == 0 && row < rows) {
        if constexpr (Fp32) { fp32_norms[row] = take_sqrt ? sqrtf(fp32_sum[r]) : fp32_sum[r]; }
        tf32_norms[row] = take_sqrt ? sqrtf(tf32_sum[r]) : tf32_sum[r];
      }
    }
  }
}

}  // namespace

void launch_fp32_tf32_norms(const float* x,
                            float* fp32_norms,
                            float* tf32_norms,
                            int64_t rows,
                            int64_t cols,
                            bool take_sqrt,
                            bool compute_fp32,
                            cudaStream_t stream)
{
  if (rows <= 0) return;
  int lanes      = 1;
  int log2_lanes = 0;
  while (lanes < kWarpSize && lanes * 2 * 8 <= cols) {
    lanes *= 2;
    log2_lanes++;
  }
  const size_t rows_per_block = static_cast<size_t>((kBlock / lanes) * 2);
  const size_t raw_blocks     = (static_cast<size_t>(rows) + rows_per_block - 1) / rows_per_block;
  const uint32_t blocks       = static_cast<uint32_t>(raw_blocks < 65535 ? raw_blocks : 65535);
  if (compute_fp32) {
    fp32_tf32_norms_kernel<true><<<blocks, kBlock, 0, stream>>>(
      x, fp32_norms, tf32_norms, rows, cols, take_sqrt, lanes, log2_lanes);
  } else {
    fp32_tf32_norms_kernel<false><<<blocks, kBlock, 0, stream>>>(
      x, fp32_norms, tf32_norms, rows, cols, take_sqrt, lanes, log2_lanes);
  }
}

}  // namespace cuvs::cluster::kmeans::detail
