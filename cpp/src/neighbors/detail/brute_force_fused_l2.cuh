/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::detail {

// Internal raw kernel launchers implemented in brute_force_select.cu (zero RMM/CUB headers).
void fused_l2_unexp_knn_f32_raw(int64_t m,
                                int64_t n,
                                int64_t k,
                                int64_t lda,
                                int64_t ldb,
                                int64_t ldd,
                                const float* x,
                                const float* y,
                                bool sqrt,
                                float* out_dists,
                                int64_t* out_inds,
                                int64_t numOfNN,
                                cudaStream_t stream,
                                void* workspace,
                                size_t& worksize);

void fused_l2_exp_knn_f32_raw(int64_t m,
                              int64_t n,
                              int64_t k,
                              int64_t lda,
                              int64_t ldb,
                              int64_t ldd,
                              const float* x,
                              const float* y,
                              const float* xn,
                              const float* yn,
                              bool sqrt,
                              float* out_dists,
                              int64_t* out_inds,
                              int64_t numOfNN,
                              cudaStream_t stream,
                              void* workspace,
                              size_t& worksize);

void fused_l2_unexp_knn_f16_raw(int64_t m,
                                int64_t n,
                                int64_t k,
                                int64_t lda,
                                int64_t ldb,
                                int64_t ldd,
                                const half* x,
                                const half* y,
                                bool sqrt,
                                float* out_dists,
                                int64_t* out_inds,
                                int64_t numOfNN,
                                cudaStream_t stream,
                                void* workspace,
                                size_t& worksize);

// Precompiled fused L2 brute-force kNN launchers.
// Defined in brute_force.cpp, launching kernels from brute_force_select.cu.
CUVS_EXPORT void launch_fused_l2_knn(size_t D,
                                     int64_t* out_inds,
                                     float* out_dists,
                                     const float* index,
                                     const float* query,
                                     size_t n_index_rows,
                                     size_t n_query_rows,
                                     int k,
                                     bool rowMajorIndex,
                                     bool rowMajorQuery,
                                     cudaStream_t stream,
                                     cuvs::distance::DistanceType metric,
                                     const float* index_norms,
                                     const float* query_norms);

CUVS_EXPORT void launch_fused_l2_knn(size_t D,
                                     int64_t* out_inds,
                                     float* out_dists,
                                     const half* index,
                                     const half* query,
                                     size_t n_index_rows,
                                     size_t n_query_rows,
                                     int k,
                                     bool rowMajorIndex,
                                     bool rowMajorQuery,
                                     cudaStream_t stream,
                                     cuvs::distance::DistanceType metric,
                                     const float* index_norms,
                                     const float* query_norms);

}  // namespace cuvs::neighbors::detail
