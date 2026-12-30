/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::core::detail {

size_t radix_sort_pairs_i64_workspace_bytes(int64_t n, int end_bit, cudaStream_t stream);

void launch_radix_sort_pairs_i64(void* workspace,
                                 size_t workspace_bytes,
                                 int64_t* keys_a,
                                 int64_t* keys_b,
                                 int64_t* vals_a,
                                 int64_t* vals_b,
                                 int64_t n,
                                 int end_bit,
                                 int64_t** out_keys,
                                 int64_t** out_vals,
                                 cudaStream_t stream);

size_t radix_sort_keys_u32_workspace_bytes(int64_t n, cudaStream_t stream);

void launch_radix_sort_keys_u32(void* workspace,
                                size_t workspace_bytes,
                                uint32_t* keys_a,
                                uint32_t* keys_b,
                                int64_t n,
                                uint32_t** out_sorted,
                                uint32_t** out_alt,
                                cudaStream_t stream);

}  // namespace cuvs::core::detail
