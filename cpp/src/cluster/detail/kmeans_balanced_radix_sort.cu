/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/export.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::cluster::kmeans::detail {

// Existing CUVS_EXPORT symbol (exact ABI parity with previous kmeans_balanced_kernels.cu)
CUVS_EXPORT void radix_sort_pairs_u32(void* d_temp_storage,
                                      size_t& temp_storage_bytes,
                                      cub::DoubleBuffer<uint32_t>& d_keys,
                                      cub::DoubleBuffer<uint32_t>& d_values,
                                      int num_items,
                                      int end_bit,
                                      cudaStream_t stream)
{
  cub::DeviceRadixSort::SortPairs(
    d_temp_storage, temp_storage_bytes, d_keys, d_values, num_items, 0, end_bit, stream);
}

void radix_sort_pairs_u32_raw(void* d_temp_storage,
                              size_t& temp_storage_bytes,
                              uint32_t* keys_a,
                              uint32_t* keys_b,
                              uint32_t* vals_a,
                              uint32_t* vals_b,
                              int num_items,
                              int end_bit,
                              uint32_t** out_keys,
                              uint32_t** out_vals,
                              cudaStream_t stream)
{
  cub::DoubleBuffer<uint32_t> d_keys(keys_a, keys_b);
  cub::DoubleBuffer<uint32_t> d_vals(vals_a, vals_b);
  radix_sort_pairs_u32(
    d_temp_storage, temp_storage_bytes, d_keys, d_vals, num_items, end_bit, stream);
  if (out_keys != nullptr) { *out_keys = d_keys.Current(); }
  if (out_vals != nullptr) { *out_vals = d_vals.Current(); }
}

}  // namespace cuvs::cluster::kmeans::detail
