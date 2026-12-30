/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::detail {
template <typename value_idx, typename value_t>
void knn_merge_parts(const value_t* inK,
                     const value_idx* inV,
                     value_t* outK,
                     value_idx* outV,
                     size_t n_samples,
                     int n_parts,
                     int k,
                     cudaStream_t stream,
                     value_idx* translations);
}  // namespace cuvs::neighbors::detail
