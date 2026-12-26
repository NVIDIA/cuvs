/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/distance/distance_type.hpp>

#include <cstddef>
#include <cstdint>

namespace cuvs::distance::detail {

/** Index of the approximate `Top1nnBackend::Cagra` backend (see top_1_nn_cagra.cuh). */
class top_1_nn_cagra_index;

/** Implementation or automatic selection policy for the top-1 nearest-neighbor primitive. */
enum class Top1nnBackend : std::uint8_t {
  Auto,
  Cutile,
  /** Legacy fused dispatcher: CUTLASS on SM80+, with its existing SIMT path before SM80. */
  Cutlass,
  Unfused,
  /**
   * Approximate top-1 using a CAGRA graph search over a prebuilt index of `y`, passed through
   * `Top1nnTuning::cagra.index`. Never selected by Auto/Stable. float data with L2Expanded or
   * L2SqrtExpanded only; norms are not used. The choice of neighbor is approximate; the returned
   * distance is exact for the chosen neighbor.
   */
  Cagra,
};

/** Tuning used only by the bounded-workspace unfused backend. */
struct UnfusedTop1nnTuning {
  std::size_t row_tile       = 8192;
  std::size_t candidate_tile = 8192;
};

/** Input of the CAGRA backend: the prebuilt index over `y` (not owned). */
struct CagraTop1nnTuning {
  const top_1_nn_cagra_index* index = nullptr;
};

struct Top1nnTuning {
  UnfusedTop1nnTuning unfused{};
  CagraTop1nnTuning cagra{};
};

/** Native result representation required by the resolved top-1 NN backend. */
enum class Top1nnOutputLayout : std::uint8_t { KeyValuePair, Separate };

/** Row norms the resolved top-1 NN backend reads */
enum class Top1nnNormPolicy : std::uint8_t {
  Native,  // norms in the data type's precision (legacy backends)
  Tf32,    // norms of TF32-rounded values, matching a TF32 GEMM (float cuTile)
  None,    // no norms are read (CAGRA)
};

/** Reusable result of probing one exact top-1 NN invocation. */
template <typename IdxT>
struct Top1nnPlan {
  bool available{};
  Top1nnBackend requested_backend{Top1nnBackend::Auto};
  Top1nnBackend backend{Top1nnBackend::Unfused};
  Top1nnOutputLayout output_layout{Top1nnOutputLayout::KeyValuePair};
  Top1nnNormPolicy norm_policy{Top1nnNormPolicy::Native};
  std::size_t norm_alignment{1};
  /** Bytes and alignment required for the backend-native output storage. */
  std::size_t output_bytes{};
  std::size_t output_alignment{};
  /** Byte offset of distances in Separate output storage; zero for KeyValuePair output. */
  std::size_t distance_offset{};
  std::size_t workspace_bytes{};
  std::size_t workspace_alignment{};
  /** Whether this invocation stores nearest-neighbor indices. */
  bool store_indices{true};
  /** Recompute distances from each vector to its centroid in accurate precision. */
  bool refine{};
  /** Whether 1-NN assignment can use TF32 precision*/
  bool tf32_assignment{true};
  const void* x{};
  const void* y{};
  /** GEMM-equivalent dimensions: query rows, candidate rows, and feature columns. */
  IdxT m{};
  IdxT n{};
  IdxT k{};
  DistanceType metric{};
  Top1nnTuning tuning{};
};

template <typename IdxT>
constexpr Top1nnBackend legacy_top_1_nn_backend(int cc_major, IdxT m, IdxT n, DistanceType metric)
{
  const bool supported = metric == DistanceType::L2Expanded ||
                         metric == DistanceType::L2SqrtExpanded ||
                         metric == DistanceType::CosineExpanded;
  if (!supported) { return Top1nnBackend::Unfused; }
  return cc_major == 8 || (cc_major == 9 && (m >= IdxT{4096} || n >= IdxT{4096}))
           ? Top1nnBackend::Cutlass
           : Top1nnBackend::Unfused;
}

inline constexpr bool is_top_1_nn_metric_supported(Top1nnBackend backend, DistanceType metric)
{
  switch (backend) {
    case Top1nnBackend::Auto:
    case Top1nnBackend::Cutile:
      return metric == DistanceType::InnerProduct || metric == DistanceType::L2Expanded ||
             metric == DistanceType::L2SqrtExpanded || metric == DistanceType::CosineExpanded;
    case Top1nnBackend::Cutlass:
    case Top1nnBackend::Unfused:
      return metric == DistanceType::L2Expanded || metric == DistanceType::L2SqrtExpanded ||
             metric == DistanceType::CosineExpanded;
    case Top1nnBackend::Cagra:
      return metric == DistanceType::L2Expanded || metric == DistanceType::L2SqrtExpanded;
  }
  return false;
}

}  // namespace cuvs::distance::detail
