/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda/stream>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::ivf_binary::detail {

void argmin_u32_rows(const uint32_t* dists,
                     int64_t n_rows,
                     int64_t n_lists,
                     uint32_t* labels,
                     cuda::stream_ref stream);

void add_u32_inplace(uint32_t* dst, const uint32_t* rhs, int64_t n, cuda::stream_ref stream);

void update_adaptive_centers(const uint8_t* new_vectors,
                             const uint32_t* labels,
                             uint32_t* counts,
                             const uint32_t* list_sizes_ptr,
                             uint8_t* centers,
                             int64_t n_rows,
                             uint32_t n_lists,
                             uint32_t dim,
                             cuda::stream_ref stream);

void cast_u32_to_f32(const uint32_t* src, float* dst, size_t n, cuda::stream_ref stream);

}  // namespace cuvs::neighbors::ivf_binary::detail
