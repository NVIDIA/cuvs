/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../sample_filter_data.cuh"

#include <cstdint>

namespace cuvs::neighbors::cagra::detail {

/// Bitset or bloom filter payload of @ref cagra_sample_filter; the active member matches the filter
/// type.
template <typename SourceIndexT>
union cagra_inline_filter_data {
  /// Starts with @ref bitset active; @ref bloom has no default constructor.
  __host__ __device__ constexpr cagra_inline_filter_data() : bitset{} {}

  ::cuvs::neighbors::detail::bitset_filter_data_t<SourceIndexT> bitset;
  ::cuvs::neighbors::detail::bloom_filter_data_t<std::uint32_t> bloom;
};

/// Device payload for linked CAGRA sample filters plus query offset for wrapped filters.
template <typename SourceIndexT>
struct cagra_sample_filter {
  /// Caller-owned device data of a UDF or roaring bitmap filter; unused when @ref has_inline_data.
  void* filter_data{nullptr};
  std::uint32_t query_id_offset{0};
  /// Whether @ref inline_data holds the payload.
  bool has_inline_data{false};
  /// Payload of a bitset or bloom filter, copied in on the host and passed to the kernels by value
  /// so that search allocates no device memory and holds no stream past the call.
  cagra_inline_filter_data<SourceIndexT> inline_data;

  /// Payload pointer for the linked sample_filter; points into this object when inline.
  ///
  /// Kernels take this struct as a `const __grid_constant__` parameter and pass it on by const
  /// reference: taking the address of `inline_data` in a by-value copy makes every thread copy the
  /// struct to local memory.
  __device__ __forceinline__ void* sample_filter_data() const
  {
    return has_inline_data ? const_cast<void*>(static_cast<void const*>(&inline_data))
                           : filter_data;
  }
};

}  // namespace cuvs::neighbors::cagra::detail
