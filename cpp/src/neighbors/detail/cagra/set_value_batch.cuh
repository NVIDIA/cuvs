/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuvs/core/export.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace cuvs::neighbors::cagra::detail {

template <class T>
void set_value_batch(T* const dev_ptr,
                     const std::size_t ld,
                     const T val,
                     const std::size_t count,
                     const std::size_t batch_size,
                     cudaStream_t cuda_stream);

extern template CUVS_EXPORT void set_value_batch<uint32_t>(uint32_t* const,
                                                           const std::size_t,
                                                           const uint32_t,
                                                           const std::size_t,
                                                           const std::size_t,
                                                           cudaStream_t);

}  // namespace cuvs::neighbors::cagra::detail
