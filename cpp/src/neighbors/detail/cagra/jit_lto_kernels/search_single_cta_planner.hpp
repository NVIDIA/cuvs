/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "cagra_planner_base.hpp"
#include "search_single_cta_features.cuh"
#include <cuvs/detail/jit_lto/cagra/cagra_fragments.hpp>
#include <cuvs/distance/distance.hpp>
#include <string>
#include <type_traits>
#include <utility>

namespace cuvs::neighbors::cagra::detail::single_cta_search {

template <typename DataTag,
          typename IndexTag,
          typename DistanceTag,
          typename SourceIndexTag,
          typename QueryTag,
          typename CodebookTag,
          typename SampleFilterJitTag>
struct CagraSingleCtaSearchPlanner
  : CagraPlannerBase<DataTag, IndexTag, DistanceTag, QueryTag, CodebookTag, SampleFilterJitTag> {
  static inline rtcx::launcher_jit_cache launcher_jit_cache{};

  CagraSingleCtaSearchPlanner(cuvs::distance::DistanceType /*metric*/,
                              bool /*topk_by_bitonic_sort*/,
                              bool /*bitonic_sort_and_merge_multi_warps*/,
                              uint32_t /*team_size*/,
                              uint32_t /*dataset_block_dim*/,
                              bool /*is_vpq*/,
                              uint32_t /*pq_bits*/,
                              uint32_t /*pq_len*/,
                              bool persistent = false)
    : CagraPlannerBase<DataTag, IndexTag, DistanceTag, QueryTag, CodebookTag, SampleFilterJitTag>(
        persistent ? "search_single_cta_p" : "search_single_cta", launcher_jit_cache)
  {
  }

  void add_search_kernel_fragment(bool topk_by_bitonic_sort,
                                  bool bitonic_sort_and_merge_multi_warps,
                                  bool persistent,
                                  single_cta_tune tune = single_cta_tune::sm70,
                                  bool early_exit      = false)
  {
    auto add = [&]<bool Bitonic, bool MultiWarps>() {
      if (persistent) {
        this->template add_static_fragment<fragment_tag_search_single_cta_p<DataTag,
                                                                            SourceIndexTag,
                                                                            IndexTag,
                                                                            DistanceTag,
                                                                            Bitonic,
                                                                            MultiWarps>>();
        return;
      }
      dispatch_search_tune(tune, early_exit, [&]<typename TuneTag, bool EarlyExit>() {
        this->template add_static_fragment<fragment_tag_search_single_cta<DataTag,
                                                                          SourceIndexTag,
                                                                          IndexTag,
                                                                          DistanceTag,
                                                                          Bitonic,
                                                                          MultiWarps,
                                                                          TuneTag,
                                                                          EarlyExit>>();
      });
    };
    if (topk_by_bitonic_sort && bitonic_sort_and_merge_multi_warps) {
      add.template operator()<true, true>();
    } else if (topk_by_bitonic_sort && !bitonic_sort_and_merge_multi_warps) {
      add.template operator()<true, false>();
    } else if (!topk_by_bitonic_sort && bitonic_sort_and_merge_multi_warps) {
      add.template operator()<false, true>();
    } else {
      add.template operator()<false, false>();
    }
  }

 private:
  /// Search fragments come in sm70 and sm100 tunings; early-exit variants for float only.
  template <typename Lambda>
  static void dispatch_search_tune(single_cta_tune tune, bool early_exit, Lambda&& l)
  {
    auto with_tune = [&]<bool EarlyExit>() {
      if (tune == single_cta_tune::sm100) {
        std::forward<Lambda>(l).template operator()<tag_tune_sm100, EarlyExit>();
      } else {
        std::forward<Lambda>(l).template operator()<tag_tune_sm70, EarlyExit>();
      }
    };
    if constexpr (std::is_same_v<DataTag, cuvs::neighbors::detail::tag_f>) {
      if (early_exit) {
        with_tune.template operator()<true>();
        return;
      }
    }
    with_tune.template operator()<false>();
  }
};

template <typename DataTag,
          typename IndexTag,
          typename DistanceTag,
          typename SourceIndexTag,
          typename QueryTag,
          typename CodebookTag,
          typename SampleFilterJitTag>
struct CagraSingleCtaMpSearchPlanner
  : CagraPlannerBase<DataTag, IndexTag, DistanceTag, QueryTag, CodebookTag, SampleFilterJitTag> {
  static inline rtcx::launcher_jit_cache launcher_jit_cache{};

  CagraSingleCtaMpSearchPlanner(cuvs::distance::DistanceType /*metric*/,
                                bool /*topk_by_bitonic_sort*/,
                                bool /*bitonic_sort_and_merge_multi_warps*/,
                                uint32_t /*team_size*/,
                                uint32_t /*dataset_block_dim*/,
                                bool /*is_vpq*/,
                                uint32_t /*pq_bits*/,
                                uint32_t /*pq_len*/)
    : CagraPlannerBase<DataTag, IndexTag, DistanceTag, QueryTag, CodebookTag, SampleFilterJitTag>(
        "search_single_cta_mp", launcher_jit_cache)
  {
  }

  void add_search_kernel_fragment(bool topk_by_bitonic_sort,
                                  bool bitonic_sort_and_merge_multi_warps)
  {
    if (topk_by_bitonic_sort && bitonic_sort_and_merge_multi_warps) {
      this->template add_static_fragment<fragment_tag_search_single_cta_mp<DataTag,
                                                                           SourceIndexTag,
                                                                           IndexTag,
                                                                           DistanceTag,
                                                                           true,
                                                                           true>>();
    } else if (topk_by_bitonic_sort && !bitonic_sort_and_merge_multi_warps) {
      this->template add_static_fragment<fragment_tag_search_single_cta_mp<DataTag,
                                                                           SourceIndexTag,
                                                                           IndexTag,
                                                                           DistanceTag,
                                                                           true,
                                                                           false>>();
    } else if (!topk_by_bitonic_sort && bitonic_sort_and_merge_multi_warps) {
      this->template add_static_fragment<fragment_tag_search_single_cta_mp<DataTag,
                                                                           SourceIndexTag,
                                                                           IndexTag,
                                                                           DistanceTag,
                                                                           false,
                                                                           true>>();
    } else {
      this->template add_static_fragment<fragment_tag_search_single_cta_mp<DataTag,
                                                                           SourceIndexTag,
                                                                           IndexTag,
                                                                           DistanceTag,
                                                                           false,
                                                                           false>>();
    }
  }
};

}  // namespace cuvs::neighbors::cagra::detail::single_cta_search
