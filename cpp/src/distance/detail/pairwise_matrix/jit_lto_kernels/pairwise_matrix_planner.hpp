/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/detail/jit_lto/common_fragments.hpp>
#include <cuvs/detail/jit_lto/pairwise_matrix/pairwise_matrix_fragments.hpp>
#include <rtcx/algorithm_planner.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>

namespace cuvs::distance::detail {

namespace pairwise_matrix_jit_detail {

struct fatbin_ref {
  uint8_t const* data;
  std::size_t length;
  char const* key;
};

struct borrowed_fatbin_fragment final : rtcx::fatbin_fragment_entry {
  borrowed_fatbin_fragment(uint8_t const* data, std::size_t length, char const* key)
    : data_(data), length_(length), key_(key)
  {
  }

  uint8_t const* get_data() const override { return data_; }

  std::size_t get_length() const override { return length_; }

  char const* get_key() const override { return key_; }

 private:
  uint8_t const* data_;
  std::size_t length_;
  char const* key_;
};

template <typename DistanceTag>
constexpr const char* distance_tag_abbrev()
{
  if constexpr (std::is_same_v<DistanceTag, tag_distance_bitwise_hamming>) {
    return "bitwise_hamming";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_canberra>) {
    return "canberra";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_correlation>) {
    return "correlation";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_cosine>) {
    return "cosine";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_hamming_unexpanded>) {
    return "hamming_unexpanded";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_hellinger_expanded>) {
    return "hellinger_expanded";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_jensen_shannon>) {
    return "jensen_shannon";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_kl_divergence>) {
    return "kl_divergence";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_l1>) {
    return "l1";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_l2_expanded>) {
    return "l2_expanded";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_l2_unexpanded>) {
    return "l2_unexpanded";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_l_inf>) {
    return "l_inf";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_lp_unexpanded>) {
    return "lp_unexpanded";
  } else if constexpr (std::is_same_v<DistanceTag, tag_distance_russel_rao>) {
    return "russel_rao";
  }
}

template <typename TypeTag>
constexpr const char* type_tag_abbrev()
{
  if constexpr (std::is_same_v<TypeTag, cuvs::neighbors::detail::tag_f>) {
    return "f";
  } else if constexpr (std::is_same_v<TypeTag, cuvs::neighbors::detail::tag_d>) {
    return "d";
  } else if constexpr (std::is_same_v<TypeTag, cuvs::neighbors::detail::tag_h>) {
    return "h";
  } else if constexpr (std::is_same_v<TypeTag, cuvs::neighbors::detail::tag_u8>) {
    return "u8";
  } else if constexpr (std::is_same_v<TypeTag, cuvs::neighbors::detail::tag_u32>) {
    return "u32";
  } else if constexpr (std::is_same_v<TypeTag, cuvs::neighbors::detail::tag_i8>) {
    return "i8";
  }
}

template <typename IndexTag>
constexpr const char* index_tag_abbrev()
{
  if constexpr (std::is_same_v<IndexTag, cuvs::neighbors::detail::tag_index_i32>) {
    return "i32";
  } else if constexpr (std::is_same_v<IndexTag, cuvs::neighbors::detail::tag_index_i64>) {
    return "i64";
  } else if constexpr (std::is_same_v<IndexTag, cuvs::neighbors::detail::tag_index_u32>) {
    return "u32";
  }
}

template <typename LayoutTag>
constexpr const char* layout_tag_abbrev()
{
  if constexpr (std::is_same_v<LayoutTag, tag_layout_row>) {
    return "row";
  } else if constexpr (std::is_same_v<LayoutTag, tag_layout_col>) {
    return "col";
  }
}

inline std::string make_pairwise_matrix_entrypoint_name(const char* dist_abbrev,
                                                        const char* data_abbrev,
                                                        const char* acc_abbrev,
                                                        const char* out_abbrev,
                                                        const char* index_abbrev,
                                                        bool is_row_major,
                                                        int veclen)
{
  return std::string("pairwise_matrix_kernel_") + dist_abbrev + "_" + data_abbrev + "_" +
         acc_abbrev + "_" + out_abbrev + "_" + index_abbrev + "_" + (is_row_major ? "row" : "col") +
         "_" + std::to_string(veclen);
}

}  // namespace pairwise_matrix_jit_detail

struct PairwiseMatrixRuntimePlanner : rtcx::algorithm_planner {
  static rtcx::launcher_jit_cache& jit_cache()
  {
    static rtcx::launcher_jit_cache cache{};
    return cache;
  }

  PairwiseMatrixRuntimePlanner(std::string entrypoint_name,
                               pairwise_matrix_jit_detail::fatbin_ref entry_frag,
                               pairwise_matrix_jit_detail::fatbin_ref dist_frag,
                               pairwise_matrix_jit_detail::fatbin_ref epilog_frag)
    : rtcx::algorithm_planner(std::move(entrypoint_name), jit_cache())
  {
    this->linktime_extra_options.push_back("-kernels-used=" + this->entrypoint);
    this->add_fragment(std::make_unique<pairwise_matrix_jit_detail::borrowed_fatbin_fragment>(
      entry_frag.data, entry_frag.length, entry_frag.key));
    this->add_fragment(std::make_unique<pairwise_matrix_jit_detail::borrowed_fatbin_fragment>(
      dist_frag.data, dist_frag.length, dist_frag.key));
    this->add_fragment(std::make_unique<pairwise_matrix_jit_detail::borrowed_fatbin_fragment>(
      epilog_frag.data, epilog_frag.length, epilog_frag.key));
  }
};

template <typename DistanceTag_,
          typename DataTag_,
          typename AccTag_,
          typename OutTag_,
          typename IndexTag_,
          typename FinOpTag_,
          typename LayoutTag_,
          int Veclen_>
struct PairwiseMatrixPlanner : rtcx::algorithm_planner {
  using DistanceTag = DistanceTag_;
  using DataTag     = DataTag_;
  using AccTag      = AccTag_;
  using OutTag      = OutTag_;
  using IndexTag    = IndexTag_;
  using FinOpTag    = FinOpTag_;
  using LayoutTag   = LayoutTag_;

  static constexpr int Veclen = Veclen_;

  static std::string entrypoint_name()
  {
    return pairwise_matrix_jit_detail::make_pairwise_matrix_entrypoint_name(
      pairwise_matrix_jit_detail::distance_tag_abbrev<DistanceTag>(),
      pairwise_matrix_jit_detail::type_tag_abbrev<DataTag>(),
      pairwise_matrix_jit_detail::type_tag_abbrev<AccTag>(),
      pairwise_matrix_jit_detail::type_tag_abbrev<OutTag>(),
      pairwise_matrix_jit_detail::index_tag_abbrev<IndexTag>(),
      std::is_same_v<LayoutTag, tag_layout_row>,
      Veclen);
  }

  PairwiseMatrixPlanner()
    : rtcx::algorithm_planner(entrypoint_name(), PairwiseMatrixRuntimePlanner::jit_cache())
  {
    this->linktime_extra_options.push_back("-kernels-used=" + this->entrypoint);
  }

  void add_entrypoint()
  {
    this->add_static_fragment<fragment_tag_pairwise_matrix<DistanceTag,
                                                           DataTag,
                                                           AccTag,
                                                           OutTag,
                                                           IndexTag,
                                                           FinOpTag,
                                                           LayoutTag,
                                                           Veclen>>();
  }

  void add_compute_distance_function()
  {
    this->add_static_fragment<
      fragment_tag_compute_distance<DistanceTag, DataTag, AccTag, IndexTag>>();
  }

  void add_compute_distance_epilog_function()
  {
    this->add_static_fragment<fragment_tag_compute_distance_epilog<DistanceTag,
                                                                   DataTag,
                                                                   AccTag,
                                                                   IndexTag,
                                                                   LayoutTag,
                                                                   Veclen>>();
  }
};

}  // namespace cuvs::distance::detail
