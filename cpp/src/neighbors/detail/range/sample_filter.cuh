/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/neighbors/common.hpp>

#include <raft/core/bitset.cuh>
#include <raft/core/error.hpp>

#include <cstdint>

/** The sample filters of the IVF range searches (none, or a bitset of the dataset indices). */
namespace cuvs::neighbors::detail::range {

/** The bitset of a sample filter: its words, its size in bits and its `original_nbits`. */
struct filter_bitset {
  const uint32_t* bits = nullptr;  ///< null: no filter
  int64_t size         = 0;
  int64_t nbits        = 0;

  /**
   * Whether dataset index `id` passes the filter; indices outside [0, size) are filtered out. The
   * bit of `id` is bit id % 32 of word id / 32: the test of the top-k search filter
   * (`bitset_view::test`) when `nbits` is 0 or a power of two (8-, 16-, 32- and 64-bit words hold
   * sample i at the same bit; see `native_bit_order`), which callers check on the host. A word
   * test keeps the scan kernels' register use down (the general mapping divides by `nbits`).
   */
  __device__ __forceinline__ auto keep(int64_t id) const -> bool
  {
    return bits == nullptr || (static_cast<uint64_t>(id) < static_cast<uint64_t>(size) &&
                               ((bits[static_cast<uint64_t>(id) >> 5] >> (id & 31)) & 1u) != 0);
  }

  /** Whether `keep` is the test of the top-k search filter (`nbits` 0 or a power of two). */
  [[nodiscard]] auto native_bit_order() const -> bool
  {
    return nbits == 0 || (nbits > 0 && (nbits & (nbits - 1)) == 0);
  }
};

/** The bitset of a supported sample filter (none or a bitset), or throws naming `index`. */
inline auto filter_bits(const cuvs::neighbors::filtering::base_filter& f, const char* index)
  -> filter_bitset
{
  if (dynamic_cast<const cuvs::neighbors::filtering::none_sample_filter*>(&f) != nullptr) {
    return {};
  }
  if (const auto* b =
        dynamic_cast<const cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>*>(&f)) {
    auto v = b->view();
    return {v.data(), static_cast<int64_t>(v.size()), static_cast<int64_t>(v.get_original_nbits())};
  }
  RAFT_FAIL("Unsupported sample filter type for %s range search", index);
}

}  // namespace cuvs::neighbors::detail::range
