/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/detail/jit_lto/cagra/cagra_fragments.hpp>

#include <cuda_runtime_api.h>

#include <type_traits>

namespace cuvs::neighbors::cagra::detail {

enum class single_cta_tune { sm70, sm90, sm100 };

constexpr single_cta_tune single_cta_tune_for_compute_capability(int major)
{
  return major >= 10 ? single_cta_tune::sm100
                     : (major == 9 ? single_cta_tune::sm90 : single_cta_tune::sm70);
}

/// The lto_90 setup_workspace / compute_distance fragments are built with CUDA 13.4+ only.
inline constexpr bool kSingleCtaTunedDistance = CUDART_VERSION >= 13040;

/// Fragments to link for one single-CTA search; the planner falls back to sm70 where none exist.
struct single_cta_tuning {
  single_cta_tune search   = single_cta_tune::sm70;
  single_cta_tune distance = single_cta_tune::sm70;  ///< setup_workspace + compute_distance
  bool early_exit          = false;
};

/// Search steps enabled by a fragment's tuning.
template <typename TuneTag, typename DataT>
struct single_cta_features {
  static constexpr bool kTuned = !std::is_same_v<TuneTag, tag_tune_sm70>;
  static constexpr bool kSm100 = std::is_same_v<TuneTag, tag_tune_sm100>;
  static constexpr bool kFloat = std::is_same_v<DataT, float>;

  /// One cp.async.bulk query copy, kept unswizzled for 16 B shared loads.
  static constexpr bool kQueryTma = kTuned && kFloat;
  /// L2 bulk prefetch of each team's next child row.
  static constexpr bool kPrefetch = kSm100 && kFloat;
  /// Plain C++ loads in the distance loop, which the compiler may schedule (unlike asm volatile).
  static constexpr bool kPlainLoads = kSm100 && kFloat;
  /// Pack the unvisited children before the distance loop so teams share real rows evenly.
  static constexpr bool kCompact = kSm100;
  /// compute_distance_early_exit stops after a block pass once over the threshold.
  static constexpr bool kEarlyExit = kTuned && kFloat;
};

}  // namespace cuvs::neighbors::cagra::detail
