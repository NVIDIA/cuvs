/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>

namespace cuvs::neighbors::snmg::detail {

CUVS_EXPORT void negate_floats(raft::resources const& handle, float* data, int64_t n);

CUVS_EXPORT void add_scalar(raft::resources const& handle,
                            int64_t* data,
                            int64_t scalar,
                            int64_t n);

CUVS_EXPORT void add_scalar(raft::resources const& handle,
                            uint32_t* data,
                            uint32_t scalar,
                            int64_t n);

}  // namespace cuvs::neighbors::snmg::detail
