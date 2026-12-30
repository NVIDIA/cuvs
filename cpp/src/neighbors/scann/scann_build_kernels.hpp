/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace cuvs::neighbors::experimental::scann::detail {

void launch_gather(
  cudaStream_t stream, const float* x, const uint32_t* ids, float* out, int64_t rows, int64_t dim);

void launch_codebook(cudaStream_t stream,
                     float* out,
                     const float* in,
                     int64_t n,
                     int64_t spaces,
                     int64_t dim,
                     int64_t clusters);

void launch_residuals(cudaStream_t stream,
                      float* out,
                      const float* x,
                      const float* centers,
                      const uint32_t* labels,
                      int64_t n,
                      int64_t dim);

void launch_unpack(
  cudaStream_t stream, uint8_t* out, const uint8_t* in, int64_t n, int64_t spaces, int64_t stride);

void launch_quantize(cudaStream_t stream,
                     int16_t* out,
                     const float* x,
                     const float* norms,
                     int64_t rows,
                     int64_t dim,
                     float threshold);

void launch_clusters(cudaStream_t stream,
                     const uint32_t* labels,
                     uint32_t* clusters,
                     uint32_t* offsets,
                     int rows,
                     int count);

cudaError_t reduce_sum(
  void* temp, size_t& bytes, const float* in, float* out, int count, cudaStream_t stream);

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
                float eta);

void launch_weight_clusters(
  cudaStream_t stream, float* out, const uint32_t* sizes, uint32_t rows, int64_t count);

void launch_rescale(
  cudaStream_t stream, float* out, const float* num, const float* denom, int64_t n);

void launch_normalize(cudaStream_t stream, const float* x, float* out, int64_t rows, int64_t dim);

void launch_soar(
  cudaStream_t stream, float* scores, const float* dots, int64_t n, int64_t cols, float lambda);

void launch_labels(cudaStream_t stream,
                   const float* scores,
                   const float* norms,
                   uint32_t* labels,
                   int64_t rows,
                   int64_t cols);

}  // namespace cuvs::neighbors::experimental::scann::detail
