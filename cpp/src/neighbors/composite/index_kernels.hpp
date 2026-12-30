/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::composite::detail {

cudaError_t add_scalar_inplace(uint32_t* data, uint32_t offset, size_t n, cudaStream_t stream);
cudaError_t add_scalar_inplace(int64_t* data, int64_t offset, size_t n, cudaStream_t stream);

}  // namespace cuvs::neighbors::composite::detail
