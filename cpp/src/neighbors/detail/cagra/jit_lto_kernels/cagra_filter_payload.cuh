/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>

namespace cuvs::neighbors::cagra::detail {

/// Device payload for linked CAGRA sample filters plus query offset for wrapped filters.
template <typename SourceIndexT>
struct cagra_sample_filter {
  /// Largest payload @ref inline_data can hold.
  static constexpr std::uint32_t inline_capacity = 64;
  /// Largest payload alignment @ref inline_data supports.
  static constexpr std::uint32_t inline_alignment = 16;

  /// Caller-owned device data of a UDF or roaring bitmap filter; unused when @ref has_inline_data.
  void* filter_data{nullptr};
  std::uint32_t query_id_offset{0};
  /// Whether @ref inline_data holds the payload.
  bool has_inline_data{false};
  /// Payload of a bitset or bloom filter, copied in on the host and passed to the kernels by value
  /// so that search allocates no device memory and holds no stream past the call.
  alignas(inline_alignment) unsigned char inline_data[inline_capacity]{};

  /// Payload pointer for the linked sample_filter; points into this object when inline.
  __device__ __forceinline__ void* sample_filter_data()
  {
    return has_inline_data ? static_cast<void*>(inline_data) : filter_data;
  }
};

}  // namespace cuvs::neighbors::cagra::detail
