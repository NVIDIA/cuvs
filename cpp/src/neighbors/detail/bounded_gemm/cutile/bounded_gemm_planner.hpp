/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/detail/jit_lto/TileAlgorithmPlanner.hpp>
#include <cuvs/detail/jit_lto/bounded_gemm/bounded_gemm_fragments.hpp>
#include <cuvs/detail/jit_lto/common_fragments.hpp>
#include <cuvs/detail/jit_lto/cutile_arch_tags.hpp>

#include <cstdint>
#include <type_traits>

namespace cuvs::neighbors::detail {

/** Must match kernel_symbol() in bounded_gemm_kernel.py (export uses with_symbol). */
template <typename DataT>
inline const char* bounded_gemm_kernel_entrypoint()
{
  return std::is_same_v<DataT, int8_t> ? "bounded_gemm_i8" : "bounded_gemm_h";
}

template <typename DataT>
struct BoundedGemmTilePlanner : cuvs::detail::jit_lto::TileAlgorithmPlanner {
  using DataTag = std::conditional_t<std::is_same_v<DataT, int8_t>, tag_i8, tag_h>;

  inline static cuvs::detail::jit_lto::TileLauncherCache launcher_cache{};

  BoundedGemmTilePlanner()
    : TileAlgorithmPlanner(bounded_gemm_kernel_entrypoint<DataT>(), launcher_cache)
  {
  }

  /** Registers embedded cubin modules (one per SM); see register_cutile_fragment.cpp object files.
   */
  void add_entrypoint()
  {
    using namespace cuvs::detail::jit_lto;
    this->add_static_fragment<fragment_tag_bounded_gemm_cubin<DataTag, cutile_arch_8_0>>();
    this->add_static_fragment<fragment_tag_bounded_gemm_cubin<DataTag, cutile_arch_8_6>>();
    this->add_static_fragment<fragment_tag_bounded_gemm_cubin<DataTag, cutile_arch_9_0>>();
    this->add_static_fragment<fragment_tag_bounded_gemm_cubin<DataTag, cutile_arch_10_0>>();
#if CUVS_CUTILE_SM103_ENABLED
    this->add_static_fragment<fragment_tag_bounded_gemm_cubin<DataTag, cutile_arch_10_3>>();
#endif
#if CUVS_CUTILE_SM107_ENABLED
    this->add_static_fragment<fragment_tag_bounded_gemm_cubin<DataTag, cutile_arch_10_7>>();
#endif
    this->add_static_fragment<fragment_tag_bounded_gemm_cubin<DataTag, cutile_arch_12_0>>();
  }
};

}  // namespace cuvs::neighbors::detail
