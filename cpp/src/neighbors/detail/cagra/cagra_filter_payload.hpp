/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../sample_filter.cuh"  // public filter types
#include "../sample_filter_data.cuh"
#include "jit_lto_kernels/cagra_filter_payload.cuh"

#include <cuvs/core/bloom_filter.hpp>
#include <raft/core/error.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace cuvs::neighbors::cagra::detail {

template <typename PayloadT>
std::uint64_t cagra_payload_hash(PayloadT const& payload)
{
  static_assert(std::is_trivially_copyable_v<PayloadT>);
  constexpr std::uint64_t kOffset = 1469598103934665603ull;
  constexpr std::uint64_t kPrime  = 1099511628211ull;
  auto const* bytes               = reinterpret_cast<unsigned char const*>(&payload);
  std::uint64_t hash              = kOffset;
  for (std::size_t i = 0; i < sizeof(PayloadT); ++i) {
    hash ^= bytes[i];
    hash *= kPrime;
  }
  return hash;
}

template <typename T>
struct is_bitset_filter : std::false_type {};

template <typename bitset_t, typename index_t>
struct is_bitset_filter<::cuvs::neighbors::filtering::bitset_filter<bitset_t, index_t>>
  : std::true_type {};

template <typename T>
struct is_bloom_filter : std::false_type {};

template <>
struct is_bloom_filter<::cuvs::neighbors::filtering::bloom_filter> : std::true_type {};

template <typename T>
struct is_roaring_bitmap_filter : std::false_type {};

template <>
struct is_roaring_bitmap_filter<::cuvs::neighbors::filtering::roaring_bitmap_filter>
  : std::true_type {};

template <typename T>
struct is_udf_filter : std::false_type {};

template <>
struct is_udf_filter<::cuvs::neighbors::filtering::udf_filter> : std::true_type {};

template <typename SourceIndexT, typename FilterT>
::cuvs::neighbors::detail::bitset_filter_data_t<SourceIndexT> make_cagra_bitset_filter_storage(
  const FilterT& filter)
{
  const auto bitset_view = filter.view();
  return ::cuvs::neighbors::detail::bitset_filter_data_t<SourceIndexT>{
    const_cast<std::uint32_t*>(bitset_view.data()),
    static_cast<SourceIndexT>(bitset_view.size()),
    static_cast<SourceIndexT>(bitset_view.get_original_nbits())};
}

template <typename FilterT>
::cuvs::neighbors::detail::bloom_filter_data_t<std::uint32_t> make_cagra_bloom_filter_storage(
  const FilterT& filter)
{
  RAFT_EXPECTS(filter.filter_data != nullptr,
               "bloom_filter requires a cuvs::core::bloom_filter object.");
  auto const* bloom_filter_obj = static_cast<const ::cuvs::core::bloom_filter*>(filter.filter_data);
  return ::cuvs::neighbors::detail::bloom_filter_factory::make(*bloom_filter_obj);
}

/// Host: copy a bitset or bloom filter payload into @ref cagra_sample_filter::inline_data.
template <typename SourceIndexT, typename PayloadT>
void set_inline_cagra_filter_payload(cagra_sample_filter<SourceIndexT>& out,
                                     PayloadT const& payload)
{
  static_assert(std::is_trivially_copyable_v<PayloadT>);
  static_assert(sizeof(PayloadT) <= cagra_sample_filter<SourceIndexT>::inline_capacity,
                "Filter payload must fit in cagra_sample_filter::inline_data");
  static_assert(alignof(PayloadT) <= cagra_sample_filter<SourceIndexT>::inline_alignment,
                "Filter payload alignment must not exceed cagra_sample_filter::inline_alignment");
  std::memcpy(out.inline_data, &payload, sizeof(PayloadT));
  out.filter_data     = nullptr;
  out.has_inline_data = true;
}

template <typename SourceIndexT, typename FilterT>
void fill_cagra_sample_filter(cagra_sample_filter<SourceIndexT>& out, const FilterT& filter)
{
  using DecayedFilter = std::decay_t<FilterT>;
  if constexpr (is_bitset_filter<DecayedFilter>::value) {
    set_inline_cagra_filter_payload(out, make_cagra_bitset_filter_storage<SourceIndexT>(filter));
  } else if constexpr (is_bloom_filter<DecayedFilter>::value) {
    set_inline_cagra_filter_payload(out, make_cagra_bloom_filter_storage(filter));
  } else if constexpr (is_udf_filter<DecayedFilter>::value) {
    out.filter_data = filter.filter_data;
  } else if constexpr (is_roaring_bitmap_filter<DecayedFilter>::value) {
    out.filter_data = filter.device_payload();
  }
}

template <typename SourceIndexT, typename FilterT>
std::uint64_t cagra_filter_payload_hash(const FilterT& filter)
{
  using DecayedFilter = std::decay_t<FilterT>;
  if constexpr (is_bitset_filter<DecayedFilter>::value) {
    return cagra_payload_hash(make_cagra_bitset_filter_storage<SourceIndexT>(filter));
  } else if constexpr (is_bloom_filter<DecayedFilter>::value) {
    return cagra_payload_hash(make_cagra_bloom_filter_storage(filter));
  } else if constexpr (requires { filter.filter; }) {
    return cagra_filter_payload_hash<SourceIndexT>(filter.filter);
  } else if constexpr (is_roaring_bitmap_filter<DecayedFilter>::value) {
    return cagra_payload_hash(filter.device_payload());
  } else {
    return 0;
  }
}

template <typename FilterT>
void* cagra_filter_data_ptr(const FilterT& filter)
{
  using DecayedFilter = std::decay_t<FilterT>;
  if constexpr (is_bloom_filter<DecayedFilter>::value || is_udf_filter<DecayedFilter>::value) {
    return filter.filter_data;
  } else if constexpr (is_roaring_bitmap_filter<DecayedFilter>::value) {
    return filter.device_payload();
  } else if constexpr (requires { filter.filter; }) {
    return cagra_filter_data_ptr(filter.filter);
  } else {
    return nullptr;
  }
}

template <typename SampleFilterT>
std::uint32_t cagra_filter_query_id_offset(const SampleFilterT& sample_filter)
{
  if constexpr (requires {
                  sample_filter.filter;
                  sample_filter.offset;
                }) {
    return sample_filter.offset;
  } else {
    return 0;
  }
}

/// Host: fill @ref cagra_sample_filter from a CAGRA filter object.
template <typename SourceIndexT, typename SampleFilterT>
cagra_sample_filter<SourceIndexT> extract_cagra_sample_filter(const SampleFilterT& sample_filter)
{
  cagra_sample_filter<SourceIndexT> out;
  if constexpr (requires {
                  sample_filter.filter;
                  sample_filter.offset;
                }) {
    out.query_id_offset = sample_filter.offset;
    fill_cagra_sample_filter(out, sample_filter.filter);
  } else {
    fill_cagra_sample_filter(out, sample_filter);
  }
  return out;
}

/// Host: find UDF compile/link metadata only. Query offsets stay in the runtime payload produced
/// by @ref extract_cagra_sample_filter and are applied before calling the linked sample_filter.
template <typename SampleFilterT>
const ::cuvs::neighbors::filtering::udf_filter* get_cagra_udf_filter(
  const SampleFilterT& sample_filter)
{
  using DecayedFilter = std::decay_t<SampleFilterT>;
  if constexpr (is_udf_filter<DecayedFilter>::value) {
    return &sample_filter;
  } else if constexpr (requires { sample_filter.filter; }) {
    return get_cagra_udf_filter(sample_filter.filter);
  } else {
    return nullptr;
  }
}

}  // namespace cuvs::neighbors::cagra::detail
