/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda/stream>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::ivf_pq::detail {

void convert_int32_to_ordered_float_inplace(int32_t* data, size_t n, cuda::stream_ref stream);

}  // namespace cuvs::neighbors::ivf_pq::detail
