/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

#include <cuvs/distance/distance_type.hpp>

namespace cuvs::neighbors::ball_cover::detail {

void launch_registers(const float* reordered,
                      const float* query,
                      int64_t n_query_rows,
                      int64_t n,
                      int64_t k,
                      const int64_t* R_knn_inds,
                      const float* R_knn_dists,
                      const float* radius,
                      uint32_t* bitset,
                      uint32_t bitset_size,
                      const float* closest,
                      const int64_t* indptr,
                      const int64_t* cols,
                      const float* landmark_dists,
                      int64_t* inds,
                      float* dists,
                      int64_t landmarks,
                      cuvs::distance::DistanceType metric,
                      float weight,
                      cudaStream_t stream);

void launch_post_filter(int64_t rows,
                        const float* query,
                        int64_t n,
                        const int64_t* knn_inds,
                        const float* knn_dists,
                        const float* radius,
                        const float* R,
                        int64_t landmarks,
                        uint32_t bitset_size,
                        int64_t k,
                        cuvs::distance::DistanceType metric,
                        uint32_t* bits,
                        float weight,
                        cudaStream_t stream);

}  // namespace cuvs::neighbors::ball_cover::detail
