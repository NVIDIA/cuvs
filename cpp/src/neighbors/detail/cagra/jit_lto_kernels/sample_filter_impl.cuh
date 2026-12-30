/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstdint>

#if defined(CUVS_CAGRA_SAMPLE_FILTER_bitset)
#include "../../bitset_filter_data.cuh"
#elif defined(CUVS_CAGRA_SAMPLE_FILTER_bloom_filter)
#include <cuco/bloom_filter_policy.cuh>
#include <cuco/bloom_filter_ref.cuh>
#include <cuco/extent.cuh>
#elif defined(CUVS_CAGRA_SAMPLE_FILTER_roaring)
#include "../../roaring_bitmap_filter_data.cuh"
#elif !defined(CUVS_CAGRA_SAMPLE_FILTER_none)
#include "../../bitset_filter_data.cuh"
#include "../../roaring_bitmap_filter_data.cuh"
#include "../../sample_filter_data.cuh"
#include <cuco/bloom_filter_ref.cuh>
#endif

namespace cuvs::neighbors::detail {

template <typename SourceIndexT>
extern __device__ bool sample_filter(uint32_t query_id, SourceIndexT node_id, void* filter_data);

#if defined(CUVS_CAGRA_SAMPLE_FILTER_none) ||                                                      \
  (!defined(CUVS_CAGRA_SAMPLE_FILTER_bitset) && !defined(CUVS_CAGRA_SAMPLE_FILTER_bloom_filter) && \
   !defined(CUVS_CAGRA_SAMPLE_FILTER_roaring))
template <typename SourceIndexT>
__device__ bool sample_filter_none_impl(uint32_t /*query_id*/,
                                        SourceIndexT /*node_id*/,
                                        void* /*filter_data*/)
{
  return true;
}
#endif

#if defined(CUVS_CAGRA_SAMPLE_FILTER_bitset) ||                                                  \
  (!defined(CUVS_CAGRA_SAMPLE_FILTER_none) && !defined(CUVS_CAGRA_SAMPLE_FILTER_bloom_filter) && \
   !defined(CUVS_CAGRA_SAMPLE_FILTER_roaring))
template <typename SourceIndexT>
__device__ bool sample_filter_bitset_impl(uint32_t /*query_id*/,
                                          SourceIndexT node_id,
                                          void* filter_data)
{
  if (filter_data == nullptr) { return true; }

  auto* data = static_cast<bitset_filter_data_t<SourceIndexT>*>(filter_data);
  if (data->bitset_ptr == nullptr) { return true; }

  constexpr SourceIndexT nbits = static_cast<SourceIndexT>(sizeof(uint32_t) * 8);
  const SourceIndexT orig      = data->original_nbits;
  SourceIndexT bit_index       = 0;
  SourceIndexT bit_offset      = 0;
  if (orig == 0 || nbits == orig) {
    bit_index  = node_id / nbits;
    bit_offset = node_id % nbits;
  } else {
    const SourceIndexT original_bit_index  = node_id / orig;
    const SourceIndexT original_bit_offset = node_id % orig;
    bit_index                              = original_bit_index * orig / nbits;
    if (orig > nbits) {
      bit_index += original_bit_offset / nbits;
      bit_offset = original_bit_offset % nbits;
    } else {
      const SourceIndexT ratio = nbits / orig;
      bit_offset += (original_bit_index % ratio) * orig;
      bit_offset += original_bit_offset % nbits;
    }
  }
  return (data->bitset_ptr[bit_index] & (uint32_t{1} << bit_offset)) != 0u;
}
#endif

#if defined(CUVS_CAGRA_SAMPLE_FILTER_bloom_filter) ||                                      \
  (!defined(CUVS_CAGRA_SAMPLE_FILTER_none) && !defined(CUVS_CAGRA_SAMPLE_FILTER_bitset) && \
   !defined(CUVS_CAGRA_SAMPLE_FILTER_roaring))
template <typename SourceIndexT, typename Key = std::uint32_t>
__device__ bool sample_filter_bloom_filter_impl(uint32_t /*query_id*/,
                                                SourceIndexT node_id,
                                                void* filter_data)
{
  if (filter_data == nullptr) { return true; }

#if defined(CUVS_CAGRA_SAMPLE_FILTER_bloom_filter)
  // Avoid including cuco/bloom_filter.cuh (Thrust/CUB); bloom_filter_data_t<Key> is a
  // standard-layout wrapper whose sole member is this ref_type at offset 0.
  using ref_type = cuco::bloom_filter_ref<Key,
                                          cuco::extent<std::size_t>,
                                          cuda::thread_scope_device,
                                          cuco::bloom_filter_policy<Key>>;
  auto* ref      = static_cast<ref_type*>(filter_data);
  return ref->contains(static_cast<Key>(node_id));
#else
  auto* data = static_cast<bloom_filter_data_t<Key>*>(filter_data);
  return data->filter.contains(static_cast<Key>(node_id));
#endif
}
#endif

#if defined(CUVS_CAGRA_SAMPLE_FILTER_roaring) ||                                           \
  (!defined(CUVS_CAGRA_SAMPLE_FILTER_none) && !defined(CUVS_CAGRA_SAMPLE_FILTER_bitset) && \
   !defined(CUVS_CAGRA_SAMPLE_FILTER_bloom_filter))
template <typename SourceIndexT, typename Key = std::uint32_t>
__device__ bool sample_filter_roaring_impl(uint32_t query_id,
                                           SourceIndexT node_id,
                                           void* filter_data)
{
  if (filter_data == nullptr) { return false; }

  auto const* data = static_cast<roaring_bitmap_filter_data_t<Key> const*>(filter_data);
  if (query_id >= data->num_queries || static_cast<std::uint64_t>(node_id) >= data->dataset_rows ||
      data->empty_rows[query_id] != 0) {
    return false;
  }
  return data->refs[query_id]->contains(static_cast<Key>(node_id));
}
#endif

}  // namespace cuvs::neighbors::detail
