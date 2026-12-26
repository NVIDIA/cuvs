/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::detail {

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
                                     const float* index_norms = nullptr,
                                     const float* query_norms = nullptr);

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
                                     const float* index_norms = nullptr,
                                     const float* query_norms = nullptr);

}  // namespace cuvs::neighbors::detail
