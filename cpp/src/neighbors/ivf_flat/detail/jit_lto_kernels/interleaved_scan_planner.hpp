/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/detail/jit_lto/common_fragments.hpp>
#include <cuvs/detail/jit_lto/ivf_flat/interleaved_scan_fragments.hpp>
#include <iostream>
#include <rtcx/algorithm_planner.hpp>
#include <rtcx/fragment_entry.hpp>
#include <string>
#include <type_traits>

namespace cuvs::neighbors::ivf_flat::detail {

namespace ivf_flat_jit_detail {

template <typename DataTag>
constexpr const char* data_tag_abbrev()
{
  if constexpr (std::is_same_v<DataTag, cuvs::neighbors::detail::tag_f>) {
    return "f";
  } else if constexpr (std::is_same_v<DataTag, cuvs::neighbors::detail::tag_h>) {
    return "h";
  } else if constexpr (std::is_same_v<DataTag, cuvs::neighbors::detail::tag_u8>) {
    return "u8";
  } else if constexpr (std::is_same_v<DataTag, cuvs::neighbors::detail::tag_i8>) {
    return "i8";
  }
}

template <typename AccTag>
constexpr const char* acc_tag_abbrev()
{
  if constexpr (std::is_same_v<AccTag, tag_acc_f>) {
    return "f";
  } else if constexpr (std::is_same_v<AccTag, tag_acc_h>) {
    return "h";
  } else if constexpr (std::is_same_v<AccTag, tag_acc_u32>) {
    return "u32";
  } else if constexpr (std::is_same_v<AccTag, tag_acc_i32>) {
    return "i32";
  }
}

template <typename IdxTag>
constexpr const char* index_tag_abbrev()
{
  if constexpr (std::is_same_v<IdxTag, cuvs::neighbors::detail::tag_index_i64>) {
    return "i64";
  } else if constexpr (std::is_same_v<IdxTag, cuvs::neighbors::detail::tag_index_i32>) {
    return "i32";
  } else if constexpr (std::is_same_v<IdxTag, cuvs::neighbors::detail::tag_index_u32>) {
    return "u32";
  }
}

}  // namespace ivf_flat_jit_detail

struct InterleavedScanPlanner : rtcx::algorithm_planner {
  inline static rtcx::launcher_jit_cache launcher_jit_cache{};

  InterleavedScanPlanner() : rtcx::algorithm_planner("interleaved_scan", launcher_jit_cache) {}

  template <typename DataTag, typename AccTag, typename IdxTag, int Capacity, bool Ascending>
  void add_entrypoint()
  {
    this->entrypoint = std::string("interleaved_scan_") +
                       ivf_flat_jit_detail::data_tag_abbrev<DataTag>() + "_" +
                       ivf_flat_jit_detail::acc_tag_abbrev<AccTag>() + "_" +
                       ivf_flat_jit_detail::index_tag_abbrev<IdxTag>() + "_cap" +
                       std::to_string(Capacity) + "_" + (Ascending ? "ascending" : "descending");
    this->linktime_extra_options.push_back("-kernels-used=" + this->entrypoint);
    this->add_static_fragment<
      fragment_tag_interleaved_scan<DataTag, AccTag, IdxTag, Capacity, Ascending>>();
  }

  template <typename DataTag, typename AccTag, bool ComputeNorm, int Veclen>
  void add_load_and_compute_dist_function()
  {
    this->add_static_fragment<
      fragment_tag_load_and_compute_dist<DataTag, AccTag, ComputeNorm, Veclen>>();
  }

  template <typename DataTag, typename AccTag, typename MetricTag, int Veclen>
  void add_metric_device_function()
  {
    this->add_static_fragment<fragment_tag_metric<DataTag, AccTag, MetricTag, Veclen>>();
  }

  void add_metric_udf_fragment(std::unique_ptr<rtcx::udf_fatbin_fragment> fragment)
  {
    this->add_fragment(std::move(fragment));
  }

  template <typename IndexTag, typename FilterTag>
  void add_filter_device_function()
  {
    this->add_static_fragment<fragment_tag_filter<IndexTag, FilterTag>>();
    this->add_static_fragment<
      cuvs::neighbors::detail::
        fragment_tag_sample_filter<cuvs::neighbors::detail::tag_bitset_u32, IndexTag, FilterTag>>();
  }

  template <typename PostLambdaTag>
  void add_post_lambda_device_function()
  {
    this->add_static_fragment<fragment_tag_post_lambda<PostLambdaTag>>();
  }
};

}  // namespace cuvs::neighbors::ivf_flat::detail
