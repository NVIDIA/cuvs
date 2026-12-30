/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "kmeans_balanced_kernels.hpp"

#include <cuvs/core/export.hpp>

#include <cub/util_type.cuh>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuvs::cluster::kmeans::detail {

CUVS_EXPORT void radix_sort_pairs_u32(void* d_temp_storage,
                                      size_t& temp_storage_bytes,
                                      cub::DoubleBuffer<uint32_t>& d_keys,
                                      cub::DoubleBuffer<uint32_t>& d_values,
                                      int num_items,
                                      int end_bit,
                                      cudaStream_t stream);

// Host-callable forwarding dispatcher into real raft::linalg::reduce_rows_by_key.
// DataKind: 0=f32, 1=f64, 2=f16->f32, 3=i8->f32, 4=u8->f32, 5=packed_binary_u8->f32
template <int DataKind, typename SumsT>
inline void reduce_rows_by_key_pure_cuda(const void* d_A,
                                         int64_t lda,
                                         const void* keys_base,
                                         std::ptrdiff_t key_stride_bytes,
                                         bool key_is_64bit,
                                         const SumsT* d_weights,
                                         int64_t nrows,
                                         int64_t ncols,
                                         int64_t nkeys,
                                         SumsT* d_sums,
                                         cudaStream_t st,
                                         bool reset_sums = true,
                                         bool dry_run    = false)
{
  launch_reduce_rows_by_key_raft(DataKind,
                                 d_A,
                                 lda,
                                 keys_base,
                                 key_stride_bytes,
                                 key_is_64bit,
                                 d_weights,
                                 nrows,
                                 ncols,
                                 nkeys,
                                 d_sums,
                                 st,
                                 reset_sums,
                                 dry_run);
}

}  // namespace cuvs::cluster::kmeans::detail
