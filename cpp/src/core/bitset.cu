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

#include <raft/core/resource/thrust_policy.hpp>

#include <thrust/copy.h>
#include <thrust/iterator/counting_iterator.h>

namespace cuvs::core::detail {

int64_t bitset_count(raft::resources const& handle, cuvs::core::bitset_view<uint32_t, int64_t> view)
{
  return view.count(handle);
}

void bitset_extract_indices(raft::resources const& handle,
                            cuvs::core::bitset_view<uint32_t, int64_t> view,
                            int64_t n_elements,
                            int64_t* out_indices)
{
  thrust::copy_if(raft::resource::get_thrust_policy(handle),
                  thrust::make_counting_iterator<int64_t>(0),
                  thrust::make_counting_iterator<int64_t>(n_elements),
                  out_indices,
                  [view] __device__(int64_t i) { return view.test(i); });
}

}  // namespace cuvs::core::detail
