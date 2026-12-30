/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace cuvs::neighbors::ball_cover::detail {

template <typename T>
void launch_fill(T* dst, int64_t n, T val, cudaStream_t stream);

void pack_landmark_keys(const int64_t* inds,
                        const float* dists,
                        int64_t m,
                        int64_t k,
                        uint64_t* keys,
                        int64_t* cols,
                        cudaStream_t stream);

cudaError_t sort_landmark_keys(void* temp,
                               size_t& bytes,
                               uint64_t* keys,
                               uint64_t* keys_out,
                               int64_t* cols,
                               int64_t* cols_out,
                               int m,
                               int end_bit,
                               uint64_t*& sorted_keys,
                               cudaStream_t stream);

void unpack_landmarks(const uint64_t* keys,
                      int64_t m,
                      float* dists,
                      int64_t landmarks,
                      int64_t* indptr,
                      cudaStream_t stream);

void landmark_radii(
  const int64_t* indptr, const float* dists, int64_t landmarks, float* radii, cudaStream_t stream);

}  // namespace cuvs::neighbors::ball_cover::detail
