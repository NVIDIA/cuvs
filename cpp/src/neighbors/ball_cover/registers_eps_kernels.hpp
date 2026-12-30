/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace cuvs::neighbors::ball_cover::detail {

struct eps_inputs {
  const float* reordered;
  const float* query;
  int64_t rows;
  int64_t cols;
  const float* landmarks;
  int64_t m;
  float eps;
  int64_t n_landmarks;
  const int64_t* indptr;
  const int64_t* indices;
  const float* distances;
  const float* radii;
};
void launch_dense(eps_inputs x, bool* adj, int64_t* vd, cudaStream_t stream);

void launch_csr(eps_inputs x, int64_t* offsets, int64_t* indices, cudaStream_t stream);

void launch_max_k(eps_inputs x, int64_t* vd, int64_t max_k, int64_t* temp, cudaStream_t stream);

void launch_max_k_copy(int64_t rows,
                       int64_t max_k,
                       int64_t* offsets,
                       int64_t* temp,
                       int64_t* indices,
                       cudaStream_t stream);

void launch_clamp(int64_t* vd, int64_t rows, int64_t max_k, cudaStream_t stream);

cudaError_t reduce_degrees(void* workspace,
                           size_t& bytes,
                           const int64_t* in,
                           int64_t* out,
                           int items,
                           bool maximum,
                           cudaStream_t stream);

cudaError_t scan_degrees(
  void* workspace, size_t& bytes, const int64_t* in, int64_t* out, int items, cudaStream_t stream);

}  // namespace cuvs::neighbors::ball_cover::detail
