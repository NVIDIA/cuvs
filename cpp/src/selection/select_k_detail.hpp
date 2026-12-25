/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/resources.hpp>

#include <cstddef>
#include <cstdint>

namespace cuvs::selection::detail {

template <typename T, typename IdxT>
void xor_sign_bit_u32(raft::resources const& handle, const uint32_t* in, uint32_t* out, size_t n);

}  // namespace cuvs::selection::detail
