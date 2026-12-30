/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>
#include <raft/core/math.hpp>

namespace cuvs::distance::detail::ops::math {

using raft::abs;
using raft::exp;
using raft::log;
using raft::pow;
using raft::sqrt;

template <typename T, typename U>
RAFT_INLINE_FUNCTION T max(T a, U b) noexcept
{
  return raft::max(a, static_cast<T>(b));
}

}  // namespace cuvs::distance::detail::ops::math
