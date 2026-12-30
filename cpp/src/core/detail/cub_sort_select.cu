/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "shared_primitives_subsample_kernels.hpp"

#include <cub/block/block_merge_sort.cuh>
#include <cub/device/device_merge_sort.cuh>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>
#include <cuda/iterator>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

namespace cuvs::core::detail {

size_t radix_sort_pairs_i64_workspace_bytes(int64_t n, int end_bit, cudaStream_t stream)
{
  size_t ws_bytes = 0;
  cub::DoubleBuffer<uint64_t> d_keys(nullptr, nullptr);
  cub::DoubleBuffer<int64_t> d_vals(nullptr, nullptr);
  cub::DeviceRadixSort::SortPairs(nullptr, ws_bytes, d_keys, d_vals, n, 0, end_bit, stream);
  return ws_bytes;
}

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
                                 cudaStream_t stream)
{
  cub::DoubleBuffer<uint64_t> d_keys(reinterpret_cast<uint64_t*>(keys_a),
                                     reinterpret_cast<uint64_t*>(keys_b));
  cub::DoubleBuffer<int64_t> d_vals(vals_a, vals_b);
  cub::DeviceRadixSort::SortPairs(
    workspace, workspace_bytes, d_keys, d_vals, n, 0, end_bit, stream);
  *out_keys = reinterpret_cast<int64_t*>(d_keys.Current());
  *out_vals = d_vals.Current();
}

size_t radix_sort_keys_u32_workspace_bytes(int64_t n, cudaStream_t stream)
{
  size_t ws_bytes = 0;
  cub::DoubleBuffer<uint32_t> d_keys(nullptr, nullptr);
  cub::DeviceRadixSort::SortKeys(nullptr, ws_bytes, d_keys, n, 0, 32, stream);
  return ws_bytes;
}

void launch_radix_sort_keys_u32(void* workspace,
                                size_t workspace_bytes,
                                uint32_t* keys_a,
                                uint32_t* keys_b,
                                int64_t n,
                                uint32_t** out_sorted,
                                uint32_t** out_alt,
                                cudaStream_t stream)
{
  cub::DoubleBuffer<uint32_t> d_keys(keys_a, keys_b);
  cub::DeviceRadixSort::SortKeys(workspace, workspace_bytes, d_keys, n, 0, 32, stream);
  *out_sorted = d_keys.Current();
  *out_alt    = d_keys.Alternate();
}

}  // namespace cuvs::core::detail
