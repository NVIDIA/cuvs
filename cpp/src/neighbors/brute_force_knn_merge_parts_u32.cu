/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "./detail/knn_merge_parts.cuh"

namespace cuvs::neighbors::detail {

template void knn_merge_parts(const float* inK,
                              const uint32_t* inV,
                              float* outK,
                              uint32_t* outV,
                              size_t n_samples,
                              int n_parts,
                              int k,
                              cudaStream_t stream,
                              uint32_t* translations);

}  // namespace cuvs::neighbors::detail
