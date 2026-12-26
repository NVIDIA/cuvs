/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <cuvs/core/bitset.hpp>
#include <raft/core/bitset.cuh>

template struct raft::core::bitset<uint8_t, uint32_t>;
template struct raft::core::bitset<uint16_t, uint32_t>;
template struct raft::core::bitset<uint32_t, uint32_t>;
template struct raft::core::bitset<uint32_t, int64_t>;
template struct raft::core::bitset<uint64_t, int64_t>;

#include "detail/shared_primitives.hpp"

namespace cuvs::core::detail {

int64_t bitset_count(raft::resources const& handle, cuvs::core::bitset_view<uint32_t, int64_t> view)
{
  return view.count(handle);
}

}  // namespace cuvs::core::detail
