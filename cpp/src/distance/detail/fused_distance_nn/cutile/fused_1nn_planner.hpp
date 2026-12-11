/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>
#include <type_traits>

#include <cuvs/detail/jit_lto/TileAlgorithmPlanner.hpp>
#include <cuvs/detail/jit_lto/common_fragments.hpp>
#include <cuvs/detail/jit_lto/cutile_arch_tags.hpp>
#include <cuvs/detail/jit_lto/fused_distance_nn/fused_1nn_fragments.hpp>

#include "fused_1nn_cutile_tiles.hpp"

namespace cuvs::distance::detail {

/** Must match kernel_symbol() in fused_1nn_kernel.py (export uses with_symbol). */
template <typename DataTag, typename AbiTag>
inline const char* fused_1nn_kernel_entrypoint()
{
  constexpr bool is_relaxed  = std::is_same_v<AbiTag, cutile_abi_relaxed>;
  constexpr bool is_high_dim = std::is_same_v<AbiTag, cutile_abi_high_dim>;
  static_assert(is_relaxed || is_high_dim || std::is_same_v<AbiTag, cutile_abi_strict>,
                "unsupported fused 1-NN cuTile ABI");

  if constexpr (std::is_same_v<DataTag, cuvs::neighbors::detail::tag_f>) {
    if constexpr (is_high_dim) return "fused_1nn_f_i32_hd";
    return is_relaxed ? "fused_1nn_f_i32_relaxed" : "fused_1nn_f_i32";
  } else if constexpr (std::is_same_v<DataTag, cuvs::neighbors::detail::tag_h>) {
    if constexpr (is_high_dim) return "fused_1nn_h_i32_hd";
    return is_relaxed ? "fused_1nn_h_i32_relaxed" : "fused_1nn_h_i32";
  } else {
    static_assert(sizeof(DataTag) == 0, "unsupported fused 1-NN cuTile data type");
    return "";
  }
}

template <typename DataT, typename AbiTag>
struct Fused1nnTilePlanner : cuvs::detail::jit_lto::TileAlgorithmPlanner {
  using DataTag  = std::conditional_t<std::is_same_v<DataT, float>,
                                      cuvs::neighbors::detail::tag_f,
                                      cuvs::neighbors::detail::tag_h>;
  using IndexTag = cuvs::neighbors::detail::tag_index_i32;

  inline static cuvs::detail::jit_lto::TileLauncherCache launcher_cache{};

  Fused1nnTilePlanner()
    : TileAlgorithmPlanner(fused_1nn_kernel_entrypoint<DataTag, AbiTag>(), launcher_cache)
  {
  }

  /** Registers embedded cubin modules (one per SM); see register_cutile_fragment.cpp object files.
   */
  void add_entrypoint()
  {
    using cuvs::detail::jit_lto::cutile_arch_10_0;
#if CUVS_CUTILE_SM103_ENABLED
    using cuvs::detail::jit_lto::cutile_arch_10_3;
#endif
#if CUVS_CUTILE_SM107_ENABLED
    using cuvs::detail::jit_lto::cutile_arch_10_7;
#endif
    using cuvs::detail::jit_lto::cutile_arch_12_0;
    using cuvs::detail::jit_lto::cutile_arch_8_0;
    using cuvs::detail::jit_lto::cutile_arch_8_6;
    using cuvs::detail::jit_lto::cutile_arch_9_0;

    constexpr bool is_relaxed = std::is_same_v<AbiTag, cutile_abi_relaxed>;
    constexpr bool is_float   = std::is_same_v<DataTag, cuvs::neighbors::detail::tag_f>;
    using Tile80 =
      std::conditional_t<is_float,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_8_0_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_8_0_strict>,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_8_0_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_8_0_strict>>;
    using Tile86 =
      std::conditional_t<is_float,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_8_6_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_8_6_strict>,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_8_6_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_8_6_strict>>;
    using Tile90 =
      std::conditional_t<is_float,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_9_0_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_9_0_strict>,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_9_0_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_9_0_strict>>;
    using Tile100 =
      std::conditional_t<is_float,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_10_0_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_10_0_strict>,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_10_0_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_10_0_strict>>;
#if CUVS_CUTILE_SM103_ENABLED
    using Tile103 =
      std::conditional_t<is_float,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_10_3_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_10_3_strict>,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_10_3_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_10_3_strict>>;
#endif
    using Tile120 =
      std::conditional_t<is_float,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_12_0_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_12_0_strict>,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_12_0_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_12_0_strict>>;

    this->add_static_fragment<
      fragment_tag_fused_1nn_cubin<DataTag, IndexTag, Tile80, AbiTag, cutile_arch_8_0>>();
    this->add_static_fragment<
      fragment_tag_fused_1nn_cubin<DataTag, IndexTag, Tile86, AbiTag, cutile_arch_8_6>>();
    this->add_static_fragment<
      fragment_tag_fused_1nn_cubin<DataTag, IndexTag, Tile90, AbiTag, cutile_arch_9_0>>();
    this->add_static_fragment<
      fragment_tag_fused_1nn_cubin<DataTag, IndexTag, Tile100, AbiTag, cutile_arch_10_0>>();
#if CUVS_CUTILE_SM103_ENABLED
    this->add_static_fragment<
      fragment_tag_fused_1nn_cubin<DataTag, IndexTag, Tile103, AbiTag, cutile_arch_10_3>>();
#endif
#if CUVS_CUTILE_SM107_ENABLED
    using Tile107 =
      std::conditional_t<is_float,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_10_7_relaxed,
                                            fused_1nn_matrix_tile_f_cutile_arch_10_7_strict>,
                         std::conditional_t<is_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_10_7_relaxed,
                                            fused_1nn_matrix_tile_h_cutile_arch_10_7_strict>>;
    this->add_static_fragment<
      fragment_tag_fused_1nn_cubin<DataTag, IndexTag, Tile107, AbiTag, cutile_arch_10_7>>();
#endif
    this->add_static_fragment<
      fragment_tag_fused_1nn_cubin<DataTag, IndexTag, Tile120, AbiTag, cutile_arch_12_0>>();
  }
};

/**
 * Planner for high-dimensional tiles. Only sm_90, sm_100, sm_107, and sm_120 (FP32 only) have
 * high-dim tiles; other architectures yield try_get_launcher() == nullptr (no matching cubin).
 *
 * The tile aliases below are generated from the JSON entries with abi_abbrev="hd". sm_80 and sm_86
 * do not have high-dim tiles, so no fragment is registered for them.
 */
template <typename DataT>
struct Fused1nnTilePlanner<DataT, cutile_abi_high_dim>
  : cuvs::detail::jit_lto::TileAlgorithmPlanner {
  using DataTag  = std::conditional_t<std::is_same_v<DataT, float>,
                                      cuvs::neighbors::detail::tag_f,
                                      cuvs::neighbors::detail::tag_h>;
  using IndexTag = cuvs::neighbors::detail::tag_index_i32;

  inline static cuvs::detail::jit_lto::TileLauncherCache launcher_cache{};

  Fused1nnTilePlanner()
    : TileAlgorithmPlanner(fused_1nn_kernel_entrypoint<DataTag, cutile_abi_high_dim>(),
                           launcher_cache)
  {
  }

  void add_entrypoint()
  {
    using cuvs::detail::jit_lto::cutile_arch_10_0;
#if CUVS_CUTILE_SM107_ENABLED
    using cuvs::detail::jit_lto::cutile_arch_10_7;
#endif
    using cuvs::detail::jit_lto::cutile_arch_12_0;
    using cuvs::detail::jit_lto::cutile_arch_9_0;

    constexpr bool is_float = std::is_same_v<DataTag, cuvs::neighbors::detail::tag_f>;

    if constexpr (is_float) {
      this->add_static_fragment<
        fragment_tag_fused_1nn_cubin<DataTag,
                                     IndexTag,
                                     fused_1nn_matrix_tile_f_cutile_arch_9_0_hd,
                                     cutile_abi_high_dim,
                                     cutile_arch_9_0>>();
    } else {
      this->add_static_fragment<
        fragment_tag_fused_1nn_cubin<DataTag,
                                     IndexTag,
                                     fused_1nn_matrix_tile_h_cutile_arch_9_0_hd,
                                     cutile_abi_high_dim,
                                     cutile_arch_9_0>>();
    }

    if constexpr (is_float) {
      this->add_static_fragment<
        fragment_tag_fused_1nn_cubin<DataTag,
                                     IndexTag,
                                     fused_1nn_matrix_tile_f_cutile_arch_10_0_hd,
                                     cutile_abi_high_dim,
                                     cutile_arch_10_0>>();
    } else {
      this->add_static_fragment<
        fragment_tag_fused_1nn_cubin<DataTag,
                                     IndexTag,
                                     fused_1nn_matrix_tile_h_cutile_arch_10_0_hd,
                                     cutile_abi_high_dim,
                                     cutile_arch_10_0>>();
    }

#if CUVS_CUTILE_SM107_ENABLED
    if constexpr (is_float) {
      this->add_static_fragment<
        fragment_tag_fused_1nn_cubin<DataTag,
                                     IndexTag,
                                     fused_1nn_matrix_tile_f_cutile_arch_10_7_hd,
                                     cutile_abi_high_dim,
                                     cutile_arch_10_7>>();
    } else {
      this->add_static_fragment<
        fragment_tag_fused_1nn_cubin<DataTag,
                                     IndexTag,
                                     fused_1nn_matrix_tile_h_cutile_arch_10_7_hd,
                                     cutile_abi_high_dim,
                                     cutile_arch_10_7>>();
    }
#endif

    // sm_120: FP32 only because FP16 perf gain from high-dim tiles is negligible.
    if constexpr (is_float) {
      this->add_static_fragment<
        fragment_tag_fused_1nn_cubin<DataTag,
                                     IndexTag,
                                     fused_1nn_matrix_tile_f_cutile_arch_12_0_hd,
                                     cutile_abi_high_dim,
                                     cutile_arch_12_0>>();
    }
  }
};

/** The full-dim tile for K <= TileK (32, 64 or 128) among the fd32 / fd64 / fd128 exports. */
template <int TileK, typename Fd32, typename Fd64, typename Fd128>
using fused_1nn_full_dim_tile_t =
  std::conditional_t<TileK == 32, Fd32, std::conditional_t<TileK == 64, Fd64, Fd128>>;

template <typename DataT, int TileK>
struct Fused1nnTilePlanner<DataT, cutile_abi_full_dim<TileK>>
  : cuvs::detail::jit_lto::TileAlgorithmPlanner {
  static_assert(TileK == 32 || TileK == 64 || TileK == 128,
                "full-dim tiles are exported for K padded to 32, 64 or 128");
  using DataTag  = std::conditional_t<std::is_same_v<DataT, float>,
                                      cuvs::neighbors::detail::tag_f,
                                      cuvs::neighbors::detail::tag_h>;
  using IndexTag = cuvs::neighbors::detail::tag_index_i32;

  inline static cuvs::detail::jit_lto::TileLauncherCache launcher_cache{};

  /** Must match kernel_symbol(..., "full_dim", TileK) in fused_1nn_kernel.py. */
  Fused1nnTilePlanner()
    : TileAlgorithmPlanner(
        std::string(std::is_same_v<DataT, float> ? "fused_1nn_f_i32_fd" : "fused_1nn_h_i32_fd") +
          std::to_string(TileK),
        launcher_cache)
  {
  }

  void add_entrypoint()
  {
// Tile aliases fused_1nn_matrix_tile_<f|h>_<arch>_fd<TileK> are generated from the JSON matrix.
#define CUVS_FUSED_1NN_ADD_FULL_DIM(D, ARCH)                                          \
  add_full_dim<fused_1nn_full_dim_tile_t<TileK,                                       \
                                         fused_1nn_matrix_tile_##D##_##ARCH##_fd32,   \
                                         fused_1nn_matrix_tile_##D##_##ARCH##_fd64,   \
                                         fused_1nn_matrix_tile_##D##_##ARCH##_fd128>, \
               cuvs::detail::jit_lto::ARCH>()
    if constexpr (std::is_same_v<DataT, float>) {
      CUVS_FUSED_1NN_ADD_FULL_DIM(f, cutile_arch_8_0);
      CUVS_FUSED_1NN_ADD_FULL_DIM(f, cutile_arch_8_6);
      CUVS_FUSED_1NN_ADD_FULL_DIM(f, cutile_arch_9_0);
      CUVS_FUSED_1NN_ADD_FULL_DIM(f, cutile_arch_10_0);
#if CUVS_CUTILE_SM103_ENABLED
      CUVS_FUSED_1NN_ADD_FULL_DIM(f, cutile_arch_10_3);
#endif
#if CUVS_CUTILE_SM107_ENABLED
      CUVS_FUSED_1NN_ADD_FULL_DIM(f, cutile_arch_10_7);
#endif
      CUVS_FUSED_1NN_ADD_FULL_DIM(f, cutile_arch_12_0);
    } else {
      CUVS_FUSED_1NN_ADD_FULL_DIM(h, cutile_arch_8_0);
      CUVS_FUSED_1NN_ADD_FULL_DIM(h, cutile_arch_8_6);
      CUVS_FUSED_1NN_ADD_FULL_DIM(h, cutile_arch_9_0);
      CUVS_FUSED_1NN_ADD_FULL_DIM(h, cutile_arch_10_0);
#if CUVS_CUTILE_SM103_ENABLED
      CUVS_FUSED_1NN_ADD_FULL_DIM(h, cutile_arch_10_3);
#endif
#if CUVS_CUTILE_SM107_ENABLED
      CUVS_FUSED_1NN_ADD_FULL_DIM(h, cutile_arch_10_7);
#endif
      CUVS_FUSED_1NN_ADD_FULL_DIM(h, cutile_arch_12_0);
    }
#undef CUVS_FUSED_1NN_ADD_FULL_DIM
  }

 private:
  template <typename Tile, typename Arch>
  void add_full_dim()
  {
    this->add_static_fragment<
      fragment_tag_fused_1nn_cubin<DataTag, IndexTag, Tile, cutile_abi_full_dim<TileK>, Arch>>();
  }
};

}  // namespace cuvs::distance::detail
