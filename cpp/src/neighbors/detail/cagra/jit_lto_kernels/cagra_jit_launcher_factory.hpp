/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../compute_distance.hpp"
#include "../shared_launcher_jit.hpp"
#include "sample_filter_udf.cuh"

#include <cuvs/detail/jit_lto/cagra/cagra_fragments.hpp>
#include <cuvs/distance/distance.hpp>
#include <rtcx/algorithm_launcher.hpp>

#include <cstdint>
#include <memory>
#include <type_traits>
#include <utility>

namespace cuvs::neighbors::cagra::detail {

enum class cagra_jit_data_kind_t : uint8_t { f32, f16, i8, u8 };

enum class cagra_jit_filter_kind_t : uint8_t { absent, none, bitset, bloom, roaring, udf };

struct cagra_jit_desc_t {
  cagra_jit_data_kind_t data_kind;
  cuvs::distance::DistanceType metric;
  uint32_t team_size;
  uint32_t dataset_block_dim;
  bool is_vpq;
  uint32_t pq_bits;
  uint32_t pq_len;
  cuvs::neighbors::cagra::internal_dtype smem_dtype;
};

template <typename DataT>
constexpr auto to_cagra_jit_data_kind() -> cagra_jit_data_kind_t
{
  if constexpr (std::is_same_v<DataT, float>) {
    return cagra_jit_data_kind_t::f32;
  } else if constexpr (std::is_same_v<DataT, __half>) {
    return cagra_jit_data_kind_t::f16;
  } else if constexpr (std::is_same_v<DataT, int8_t>) {
    return cagra_jit_data_kind_t::i8;
  } else if constexpr (std::is_same_v<DataT, uint8_t>) {
    return cagra_jit_data_kind_t::u8;
  } else {
    static_assert(sizeof(DataT) == 0, "Unsupported DataT for CAGRA JIT launcher");
  }
}

template <typename SampleFilterJitTag>
constexpr auto to_cagra_jit_filter_kind() -> cagra_jit_filter_kind_t
{
  if constexpr (std::is_same_v<SampleFilterJitTag, tag_cagra_jit_sample_filter_link_absent>) {
    return cagra_jit_filter_kind_t::absent;
  } else if constexpr (std::is_same_v<SampleFilterJitTag,
                                      cuvs::neighbors::detail::tag_filter_none>) {
    return cagra_jit_filter_kind_t::none;
  } else if constexpr (std::is_same_v<SampleFilterJitTag,
                                      cuvs::neighbors::detail::tag_filter_bitset>) {
    return cagra_jit_filter_kind_t::bitset;
  } else if constexpr (std::is_same_v<SampleFilterJitTag,
                                      cuvs::neighbors::detail::tag_filter_bloom_filter>) {
    return cagra_jit_filter_kind_t::bloom;
  } else if constexpr (std::is_same_v<SampleFilterJitTag,
                                      cuvs::neighbors::detail::tag_filter_roaring>) {
    return cagra_jit_filter_kind_t::roaring;
  } else if constexpr (std::is_same_v<SampleFilterJitTag,
                                      cuvs::neighbors::detail::tag_filter_udf>) {
    return cagra_jit_filter_kind_t::udf;
  } else {
    static_assert(sizeof(SampleFilterJitTag) == 0,
                  "Unsupported SampleFilterJitTag for CAGRA JIT launcher");
  }
}

template <typename DataT, typename IndexT, typename DistanceT, typename SourceIndexT>
auto make_cagra_jit_desc(const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc)
  -> cagra_jit_desc_t
{
  static_assert(std::is_same_v<IndexT, uint32_t>, "CAGRA JIT requires IndexT = uint32_t");
  static_assert(std::is_same_v<DistanceT, float>, "CAGRA JIT requires DistanceT = float");
  (void)get_source_index_type_tag<SourceIndexT>();
  return cagra_jit_desc_t{to_cagra_jit_data_kind<DataT>(),
                          dataset_desc.metric,
                          dataset_desc.team_size,
                          dataset_desc.dataset_block_dim,
                          dataset_desc.is_vpq,
                          dataset_desc.pq_bits,
                          dataset_desc.pq_len,
                          dataset_desc.smem_dtype};
}

std::shared_ptr<rtcx::algorithm_launcher> make_cagra_single_cta_jit_launcher_impl(
  cagra_jit_desc_t desc,
  cagra_jit_filter_kind_t filter_kind,
  bool topk_by_bitonic_sort,
  bool bitonic_sort_and_merge_multi_warps,
  bool persistent,
  std::unique_ptr<rtcx::udf_fatbin_fragment> sample_filter_udf_fragment = nullptr);

std::shared_ptr<rtcx::algorithm_launcher> make_cagra_multi_cta_jit_launcher_impl(
  cagra_jit_desc_t desc,
  cagra_jit_filter_kind_t filter_kind,
  std::unique_ptr<rtcx::udf_fatbin_fragment> sample_filter_udf_fragment = nullptr);

std::shared_ptr<rtcx::algorithm_launcher> make_cagra_single_cta_mp_jit_launcher_impl(
  cagra_jit_desc_t desc,
  cagra_jit_filter_kind_t filter_kind,
  bool topk_by_bitonic_sort,
  bool bitonic_sort_and_merge_multi_warps);

std::shared_ptr<rtcx::algorithm_launcher> make_cagra_multi_cta_mp_jit_launcher_impl(
  cagra_jit_desc_t desc, cagra_jit_filter_kind_t filter_kind);

std::shared_ptr<rtcx::algorithm_launcher> make_cagra_multi_kernel_jit_launcher_impl(
  cagra_jit_desc_t desc,
  cagra_jit_filter_kind_t filter_kind,
  const char* linked_kernel_name,
  std::unique_ptr<rtcx::udf_fatbin_fragment> sample_filter_udf_fragment = nullptr);

std::shared_ptr<rtcx::algorithm_launcher> make_cagra_apply_filter_jit_launcher_impl(
  cagra_jit_filter_kind_t filter_kind,
  std::unique_ptr<rtcx::udf_fatbin_fragment> sample_filter_udf_fragment = nullptr);

/// Build a JIT rtcx::algorithm_launcher for single-CTA CAGRA search.
template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          typename SampleFilterJitTag>
std::shared_ptr<rtcx::algorithm_launcher> make_cagra_single_cta_jit_launcher(
  const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,
  bool topk_by_bitonic_sort,
  bool bitonic_sort_and_merge_multi_warps,
  bool persistent,
  std::unique_ptr<rtcx::udf_fatbin_fragment> sample_filter_udf_fragment = nullptr)
{
  return make_cagra_single_cta_jit_launcher_impl(
    make_cagra_jit_desc<DataT, IndexT, DistanceT, SourceIndexT>(dataset_desc),
    to_cagra_jit_filter_kind<SampleFilterJitTag>(),
    topk_by_bitonic_sort,
    bitonic_sort_and_merge_multi_warps,
    persistent,
    std::move(sample_filter_udf_fragment));
}

/// Build a JIT rtcx::algorithm_launcher for multi-CTA CAGRA search.
template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          typename SampleFilterJitTag>
std::shared_ptr<rtcx::algorithm_launcher> make_cagra_multi_cta_jit_launcher(
  const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,
  std::unique_ptr<rtcx::udf_fatbin_fragment> sample_filter_udf_fragment = nullptr)
{
  return make_cagra_multi_cta_jit_launcher_impl(
    make_cagra_jit_desc<DataT, IndexT, DistanceT, SourceIndexT>(dataset_desc),
    to_cagra_jit_filter_kind<SampleFilterJitTag>(),
    std::move(sample_filter_udf_fragment));
}

/// Build a JIT rtcx::algorithm_launcher for the multi-partition single-CTA CAGRA search.
template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          typename SampleFilterJitTag>
std::shared_ptr<rtcx::algorithm_launcher> make_cagra_single_cta_mp_jit_launcher(
  const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,
  bool topk_by_bitonic_sort,
  bool bitonic_sort_and_merge_multi_warps)
{
  return make_cagra_single_cta_mp_jit_launcher_impl(
    make_cagra_jit_desc<DataT, IndexT, DistanceT, SourceIndexT>(dataset_desc),
    to_cagra_jit_filter_kind<SampleFilterJitTag>(),
    topk_by_bitonic_sort,
    bitonic_sort_and_merge_multi_warps);
}

/// Build a JIT rtcx::algorithm_launcher for the multi-partition multi-CTA CAGRA search.
template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          typename SampleFilterJitTag>
std::shared_ptr<rtcx::algorithm_launcher> make_cagra_multi_cta_mp_jit_launcher(
  const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc)
{
  return make_cagra_multi_cta_mp_jit_launcher_impl(
    make_cagra_jit_desc<DataT, IndexT, DistanceT, SourceIndexT>(dataset_desc),
    to_cagra_jit_filter_kind<SampleFilterJitTag>());
}

/// Build a JIT rtcx::algorithm_launcher for multi-kernel CAGRA helpers that need `setup_workspace`
/// and `compute_distance` linked (e.g. `random_pickup`, `compute_distance_to_child_nodes`).
template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          typename SampleFilterJitTag = tag_cagra_jit_sample_filter_link_absent>
std::shared_ptr<rtcx::algorithm_launcher> make_cagra_multi_kernel_jit_launcher(
  const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,
  const char* linked_kernel_name,
  std::unique_ptr<rtcx::udf_fatbin_fragment> sample_filter_udf_fragment = nullptr)
{
  return make_cagra_multi_kernel_jit_launcher_impl(
    make_cagra_jit_desc<DataT, IndexT, DistanceT, SourceIndexT>(dataset_desc),
    to_cagra_jit_filter_kind<SampleFilterJitTag>(),
    linked_kernel_name,
    std::move(sample_filter_udf_fragment));
}

/// JIT launcher for the post-search `apply_filter_kernel` only (no workspace / distance fragments).
template <typename DataT,
          typename IndexT,
          typename DistanceT,
          typename SourceIndexT,
          typename SampleFilterJitTag>
std::shared_ptr<rtcx::algorithm_launcher> make_cagra_apply_filter_jit_launcher(
  const dataset_descriptor_host<DataT, IndexT, DistanceT>& dataset_desc,
  std::unique_ptr<rtcx::udf_fatbin_fragment> sample_filter_udf_fragment = nullptr)
{
  (void)make_cagra_jit_desc<DataT, IndexT, DistanceT, SourceIndexT>(dataset_desc);
  return make_cagra_apply_filter_jit_launcher_impl(to_cagra_jit_filter_kind<SampleFilterJitTag>(),
                                                   std::move(sample_filter_udf_fragment));
}

}  // namespace cuvs::neighbors::cagra::detail
