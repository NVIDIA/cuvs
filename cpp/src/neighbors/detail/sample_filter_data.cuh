/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "bitset_filter_data.cuh"

#ifdef __CUDACC__
#include <cuco/bloom_filter.cuh>
#endif
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::core {
class bloom_filter;
}

namespace cuvs::neighbors::detail {

#ifdef __CUDACC__
/// Global cuco bloom filter ref for linked @c sample_filter in CAGRA JIT LTO.
template <typename Key = std::uint32_t>
struct bloom_filter_data_t {
  using ref_type = typename cuco::bloom_filter<Key>::ref_type<>;

  explicit bloom_filter_data_t(ref_type filter) : filter(filter) {}

  ref_type filter;
};
#endif

struct bloom_filter_factory {
#ifdef __CUDACC__
  static bloom_filter_data_t<std::uint32_t> make(cuvs::core::bloom_filter const& filter);
#endif
  static void* get_cagra_device_payload(cuvs::core::bloom_filter const& filter,
                                        cudaStream_t stream);
  static std::uint64_t get_cagra_payload_hash(cuvs::core::bloom_filter const& filter);
};

}  // namespace cuvs::neighbors::detail
