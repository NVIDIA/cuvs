/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <neighbors/detail/cagra/sample_filter_utils.cuh>
#include <neighbors/detail/cagra/search_multi_cta_kernel_launcher_jit.cuh>
#include <neighbors/detail/cagra/search_single_cta_kernel_explicit_inst.cuh>

#include "jit_lto_kernels/cagra_jit_launcher_factory.hpp"

#include <cuvs/detail/jit_lto/cagra/cagra_fragments.hpp>
#include <cuvs/detail/jit_lto/common_fragments.hpp>
#include <raft/core/error.hpp>
#include <rtcx/algorithm_planner.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace cuvs::neighbors::cagra::detail {

namespace {

using index_tag_t = cuvs::neighbors::detail::tag_index_u32;

struct cagra_algorithm_planner : rtcx::algorithm_planner {
  using rtcx::algorithm_planner::algorithm_planner;
  using rtcx::algorithm_planner::linktime_extra_options;
};

struct cagra_static_fatbin_view final : rtcx::fatbin_fragment_entry {
  const uint8_t* data_;
  size_t length_;
  const char* key_;

  cagra_static_fatbin_view(const uint8_t* data, size_t length, const char* key)
    : data_(data), length_(length), key_(key)
  {
  }

  uint8_t const* get_data() const override { return data_; }
  size_t get_length() const override { return length_; }
  char const* get_key() const override { return key_; }
};

inline void add_cagra_fragment_raw(rtcx::algorithm_planner& planner,
                                   const uint8_t* data,
                                   size_t length,
                                   const char* key)
{
  planner.add_fragment(std::make_unique<cagra_static_fatbin_view>(data, length, key));
}

template <typename FragmentTag>
inline void add_cagra_static_fragment(rtcx::algorithm_planner& planner)
{
  using entry_t = rtcx::static_fatbin_fragment_entry<FragmentTag>;
  add_cagra_fragment_raw(planner, entry_t::data, entry_t::length, __PRETTY_FUNCTION__);
}

using dist_tag_t   = tag_dist_f;
using source_tag_t = cuvs::neighbors::detail::tag_index_u32;
using bitset_tag_t = cuvs::neighbors::detail::tag_bitset_u32;

inline const char* data_kind_abbrev(cagra_jit_data_kind_t data_kind)
{
  switch (data_kind) {
    case cagra_jit_data_kind_t::f32: return "f";
    case cagra_jit_data_kind_t::f16: return "h";
    case cagra_jit_data_kind_t::i8: return "i8";
    case cagra_jit_data_kind_t::u8: return "u8";
  }
  RAFT_FAIL("Unsupported CAGRA JIT data_kind: %u", static_cast<unsigned>(data_kind));
}

template <typename Fn>
void dispatch_data_tag(cagra_jit_data_kind_t data_kind, Fn&& fn)
{
  switch (data_kind) {
    case cagra_jit_data_kind_t::f32: fn(cuvs::neighbors::detail::tag_f{}); return;
    case cagra_jit_data_kind_t::f16: fn(cuvs::neighbors::detail::tag_h{}); return;
    case cagra_jit_data_kind_t::i8: fn(cuvs::neighbors::detail::tag_i8{}); return;
    case cagra_jit_data_kind_t::u8: fn(cuvs::neighbors::detail::tag_u8{}); return;
  }
  RAFT_FAIL("Unsupported CAGRA JIT data_kind: %u", static_cast<unsigned>(data_kind));
}

template <typename Fn>
void dispatch_standard_team_dim(uint32_t team_size, uint32_t dataset_block_dim, Fn&& fn)
{
  if (team_size == 8 && dataset_block_dim == 128) {
    fn.template operator()<8u, 128u>();
    return;
  }
  if (team_size == 16 && dataset_block_dim == 256) {
    fn.template operator()<16u, 256u>();
    return;
  }
  if (team_size == 32 && dataset_block_dim == 512) {
    fn.template operator()<32u, 512u>();
    return;
  }
  RAFT_FAIL("Unsupported standard team_size / dataset_block_dim for CAGRA JIT: team=%u dim=%u",
            static_cast<unsigned>(team_size),
            static_cast<unsigned>(dataset_block_dim));
}

template <typename Fn>
void dispatch_vpq_team_dim(uint32_t team_size, uint32_t dataset_block_dim, uint32_t pq_len, Fn&& fn)
{
  if (pq_len == 2) {
    if (team_size == 8 && dataset_block_dim == 128) {
      fn.template operator()<8u, 128u, 8u, 2u>();
      return;
    }
    if (team_size == 16 && dataset_block_dim == 256) {
      fn.template operator()<16u, 256u, 8u, 2u>();
      return;
    }
    if (team_size == 32 && dataset_block_dim == 512) {
      fn.template operator()<32u, 512u, 8u, 2u>();
      return;
    }
  } else if (pq_len == 4) {
    if (team_size == 8 && dataset_block_dim == 128) {
      fn.template operator()<8u, 128u, 8u, 4u>();
      return;
    }
    if (team_size == 16 && dataset_block_dim == 256) {
      fn.template operator()<16u, 256u, 8u, 4u>();
      return;
    }
    if (team_size == 32 && dataset_block_dim == 512) {
      fn.template operator()<32u, 512u, 8u, 4u>();
      return;
    }
  } else if (pq_len == 8) {
    if (team_size == 4 && dataset_block_dim == 128) {
      fn.template operator()<4u, 128u, 8u, 8u>();
      return;
    }
    if (team_size == 8 && dataset_block_dim == 256) {
      fn.template operator()<8u, 256u, 8u, 8u>();
      return;
    }
    if (team_size == 16 && dataset_block_dim == 512) {
      fn.template operator()<16u, 512u, 8u, 8u>();
      return;
    }
    if (team_size == 32 && dataset_block_dim == 1024) {
      fn.template operator()<32u, 1024u, 8u, 8u>();
      return;
    }
  } else {
    RAFT_FAIL("CAGRA JIT VPQ expects pq_len in {2,4,8}; got %u", static_cast<unsigned>(pq_len));
  }
  RAFT_FAIL("Unsupported VPQ pq_len=%u team_size / dataset_block_dim for CAGRA JIT: team=%u dim=%u",
            static_cast<unsigned>(pq_len),
            static_cast<unsigned>(team_size),
            static_cast<unsigned>(dataset_block_dim));
}

template <typename Fn>
void dispatch_smem_dtype(cuvs::neighbors::cagra::internal_dtype smem_dtype, Fn&& fn)
{
  switch (smem_dtype) {
    case cuvs::neighbors::cagra::internal_dtype::F16:
      fn.template operator()<tag_smem_f16>();
      return;
    case cuvs::neighbors::cagra::internal_dtype::E5M2:
      fn.template operator()<tag_smem_e5m2>();
      return;
    default: break;
  }
  RAFT_FAIL("Unsupported CAGRA JIT smem_dtype: %u", static_cast<unsigned>(smem_dtype));
}

inline bool uses_u8_query_layout(cagra_jit_desc_t const& desc)
{
  return !desc.is_vpq && desc.data_kind == cagra_jit_data_kind_t::u8 &&
         (desc.metric == cuvs::distance::DistanceType::BitwiseHamming ||
          desc.metric == cuvs::distance::DistanceType::BitwiseJaccard);
}

// setup_workspace is co-compiled into the matching compute_distance fragment.
void validate_setup_workspace_desc(cagra_jit_desc_t const& desc)
{
  if (desc.is_vpq) {
    if (desc.pq_len != 2 && desc.pq_len != 4 && desc.pq_len != 8) {
      RAFT_FAIL("CAGRA JIT VPQ setup_workspace expects pq_len in {2,4,8} (matrix uses pq_bits=8)");
    }
    dispatch_smem_dtype(desc.smem_dtype, [&]<typename>() {
      dispatch_vpq_team_dim(desc.team_size,
                            desc.dataset_block_dim,
                            desc.pq_len,
                            []<uint32_t, uint32_t, uint32_t, uint32_t>() {});
    });
    return;
  }
  dispatch_standard_team_dim(desc.team_size, desc.dataset_block_dim, []<uint32_t, uint32_t>() {});
}

void add_dist_op_fragment(rtcx::algorithm_planner& planner,
                          bool u8_query,
                          cuvs::distance::DistanceType metric)
{
  if (u8_query) {
    if (metric != cuvs::distance::DistanceType::BitwiseHamming) {
      RAFT_FAIL(
        "CAGRA JIT uint8 query layout (tag_u8) only supports BitwiseHamming for dist_op "
        "fragments");
    }
    add_cagra_static_fragment<
      fragment_tag_dist_op<cuvs::neighbors::detail::tag_u8, dist_tag_t, tag_metric_hamming>>(
      planner);
    return;
  }
  switch (metric) {
    case cuvs::distance::DistanceType::L2Expanded:
    case cuvs::distance::DistanceType::L2Unexpanded:
      add_cagra_static_fragment<
        fragment_tag_dist_op<cuvs::neighbors::detail::tag_f, dist_tag_t, tag_metric_l2>>(planner);
      return;
    case cuvs::distance::DistanceType::InnerProduct:
    case cuvs::distance::DistanceType::CosineExpanded:
      add_cagra_static_fragment<
        fragment_tag_dist_op<cuvs::neighbors::detail::tag_f, dist_tag_t, tag_metric_inner_product>>(
        planner);
      return;
    case cuvs::distance::DistanceType::BitwiseHamming:
      RAFT_FAIL(
        "CAGRA JIT BitwiseHamming dist_op is only registered for uint8_t data / tag_u8 query "
        "layout");
    case cuvs::distance::DistanceType::L1:
      add_cagra_static_fragment<
        fragment_tag_dist_op<cuvs::neighbors::detail::tag_f, dist_tag_t, tag_metric_l1>>(planner);
      return;
    default: RAFT_FAIL("Unsupported metric for CAGRA JIT dist_op");
  }
}

void add_normalization_fragment(rtcx::algorithm_planner& planner,
                                cuvs::distance::DistanceType metric)
{
  if (metric == cuvs::distance::DistanceType::CosineExpanded) {
    add_cagra_static_fragment<
      fragment_tag_apply_normalization_standard<index_tag_t, dist_tag_t, tag_norm_cosine>>(planner);
  } else {
    add_cagra_static_fragment<
      fragment_tag_apply_normalization_standard<index_tag_t, dist_tag_t, tag_norm_noop>>(planner);
  }
}

void add_compute_distance_fragment(rtcx::algorithm_planner& planner, cagra_jit_desc_t const& desc)
{
  if (desc.is_vpq) {
    if (desc.pq_len != 2 && desc.pq_len != 4 && desc.pq_len != 8) {
      RAFT_FAIL("CAGRA JIT VPQ compute_distance expects pq_len in {2,4,8} (matrix uses pq_bits=8)");
    }
    dispatch_data_tag(desc.data_kind, [&](auto data_tag) {
      using DataTag = decltype(data_tag);
      dispatch_smem_dtype(desc.smem_dtype, [&]<typename SmemTag>() {
        dispatch_vpq_team_dim(
          desc.team_size,
          desc.dataset_block_dim,
          desc.pq_len,
          [&]<uint32_t TeamSz, uint32_t Dim, uint32_t PqBitsV, uint32_t PqLenV>() {
            add_cagra_static_fragment<fragment_tag_compute_distance<DataTag,
                                                                    index_tag_t,
                                                                    dist_tag_t,
                                                                    cuvs::neighbors::detail::tag_h,
                                                                    tag_codebook_half,
                                                                    TeamSz,
                                                                    Dim,
                                                                    PqBitsV,
                                                                    PqLenV,
                                                                    SmemTag>>(planner);
          });
      });
    });
    return;
  }

  if (desc.metric == cuvs::distance::DistanceType::BitwiseJaccard) {
    if (desc.data_kind != cagra_jit_data_kind_t::u8) {
      RAFT_FAIL("BitwiseJaccard JIT requires uint8_t data and queries");
    }
    dispatch_standard_team_dim(
      desc.team_size, desc.dataset_block_dim, [&]<uint32_t TeamSz, uint32_t Dim>() {
        add_cagra_static_fragment<fragment_tag_compute_distance<cuvs::neighbors::detail::tag_u8,
                                                                index_tag_t,
                                                                dist_tag_t,
                                                                cuvs::neighbors::detail::tag_u8,
                                                                tag_codebook_none,
                                                                TeamSz,
                                                                Dim,
                                                                0u,
                                                                0u,
                                                                tag_smem_f16,
                                                                true>>(planner);
      });
    return;
  }

  const bool u8_query = uses_u8_query_layout(desc);
  add_dist_op_fragment(planner, u8_query, desc.metric);
  add_normalization_fragment(planner, desc.metric);

  if (u8_query) {
    dispatch_standard_team_dim(
      desc.team_size, desc.dataset_block_dim, [&]<uint32_t TeamSz, uint32_t Dim>() {
        add_cagra_static_fragment<fragment_tag_compute_distance<cuvs::neighbors::detail::tag_u8,
                                                                index_tag_t,
                                                                dist_tag_t,
                                                                cuvs::neighbors::detail::tag_u8,
                                                                tag_codebook_none,
                                                                TeamSz,
                                                                Dim,
                                                                0u,
                                                                0u,
                                                                tag_smem_f16>>(planner);
      });
    return;
  }

  dispatch_data_tag(desc.data_kind, [&](auto data_tag) {
    using DataTag = decltype(data_tag);
    dispatch_standard_team_dim(
      desc.team_size, desc.dataset_block_dim, [&]<uint32_t TeamSz, uint32_t Dim>() {
        add_cagra_static_fragment<fragment_tag_compute_distance<DataTag,
                                                                index_tag_t,
                                                                dist_tag_t,
                                                                cuvs::neighbors::detail::tag_f,
                                                                tag_codebook_none,
                                                                TeamSz,
                                                                Dim,
                                                                0u,
                                                                0u,
                                                                tag_smem_f16>>(planner);
      });
  });
}

void add_sample_filter_fragment(rtcx::algorithm_planner& planner,
                                cagra_jit_filter_kind_t filter_kind,
                                std::unique_ptr<rtcx::udf_fatbin_fragment> udf_fragment)
{
  switch (filter_kind) {
    case cagra_jit_filter_kind_t::absent:
      RAFT_EXPECTS(udf_fragment == nullptr, "Unexpected CAGRA sample-filter UDF fragment");
      return;
    case cagra_jit_filter_kind_t::udf:
      RAFT_EXPECTS(udf_fragment != nullptr, "CAGRA UDF filter requires a JIT-LTO fragment");
      planner.add_fragment(std::move(udf_fragment));
      return;
    case cagra_jit_filter_kind_t::none:
      RAFT_EXPECTS(udf_fragment == nullptr, "Built-in CAGRA sample filters use static fragments");
      add_cagra_static_fragment<
        fragment_tag_sample_filter<bitset_tag_t,
                                   source_tag_t,
                                   cuvs::neighbors::detail::tag_filter_none>>(planner);
      return;
    case cagra_jit_filter_kind_t::bitset:
      RAFT_EXPECTS(udf_fragment == nullptr, "Built-in CAGRA sample filters use static fragments");
      add_cagra_static_fragment<
        fragment_tag_sample_filter<bitset_tag_t,
                                   source_tag_t,
                                   cuvs::neighbors::detail::tag_filter_bitset>>(planner);
      return;
    case cagra_jit_filter_kind_t::bloom:
      RAFT_EXPECTS(udf_fragment == nullptr, "Built-in CAGRA sample filters use static fragments");
      add_cagra_static_fragment<
        fragment_tag_sample_filter<bitset_tag_t,
                                   source_tag_t,
                                   cuvs::neighbors::detail::tag_filter_bloom_filter>>(planner);
      return;
    case cagra_jit_filter_kind_t::roaring:
      RAFT_EXPECTS(udf_fragment == nullptr, "Built-in CAGRA sample filters use static fragments");
      add_cagra_static_fragment<
        fragment_tag_sample_filter<bitset_tag_t,
                                   source_tag_t,
                                   cuvs::neighbors::detail::tag_filter_roaring>>(planner);
      return;
  }
  RAFT_FAIL("Unsupported CAGRA JIT filter_kind: %u", static_cast<unsigned>(filter_kind));
}

template <template <typename, typename, typename, typename, bool, bool> class KernelTagT>
void add_single_cta_sort_fragment(rtcx::algorithm_planner& planner,
                                  cagra_jit_data_kind_t data_kind,
                                  bool topk_by_bitonic_sort,
                                  bool bitonic_sort_and_merge_multi_warps)
{
  RAFT_EXPECTS(topk_by_bitonic_sort || !bitonic_sort_and_merge_multi_warps,
               "bitonic_sort_and_merge_multi_warps requires topk_by_bitonic_sort");
  dispatch_data_tag(data_kind, [&](auto data_tag) {
    using DataTag = decltype(data_tag);
    if (topk_by_bitonic_sort && bitonic_sort_and_merge_multi_warps) {
      add_cagra_static_fragment<
        KernelTagT<DataTag, source_tag_t, index_tag_t, dist_tag_t, true, true>>(planner);
    } else if (topk_by_bitonic_sort) {
      add_cagra_static_fragment<
        KernelTagT<DataTag, source_tag_t, index_tag_t, dist_tag_t, true, false>>(planner);
    } else {
      add_cagra_static_fragment<
        KernelTagT<DataTag, source_tag_t, index_tag_t, dist_tag_t, false, false>>(planner);
    }
  });
}

}  // namespace

std::shared_ptr<rtcx::algorithm_launcher> make_cagra_single_cta_jit_launcher_impl(
  cagra_jit_desc_t desc,
  cagra_jit_filter_kind_t filter_kind,
  bool topk_by_bitonic_sort,
  bool bitonic_sort_and_merge_multi_warps,
  bool persistent,
  std::unique_ptr<rtcx::udf_fatbin_fragment> sample_filter_udf_fragment)
{
  static rtcx::launcher_jit_cache cache{};
  cagra_algorithm_planner planner(
    std::string(persistent ? "search_single_cta_p_" : "search_single_cta_") +
      data_kind_abbrev(desc.data_kind),
    cache);
  planner.linktime_extra_options.push_back("-kernels-used=" + planner.entrypoint);
  validate_setup_workspace_desc(desc);
  add_compute_distance_fragment(planner, desc);
  if (persistent) {
    add_single_cta_sort_fragment<fragment_tag_search_single_cta_p>(
      planner, desc.data_kind, topk_by_bitonic_sort, bitonic_sort_and_merge_multi_warps);
  } else {
    add_single_cta_sort_fragment<fragment_tag_search_single_cta>(
      planner, desc.data_kind, topk_by_bitonic_sort, bitonic_sort_and_merge_multi_warps);
  }
  add_sample_filter_fragment(planner, filter_kind, std::move(sample_filter_udf_fragment));
  return planner.get_launcher();
}

std::shared_ptr<rtcx::algorithm_launcher> make_cagra_multi_cta_jit_launcher_impl(
  cagra_jit_desc_t desc,
  cagra_jit_filter_kind_t filter_kind,
  std::unique_ptr<rtcx::udf_fatbin_fragment> sample_filter_udf_fragment)
{
  static rtcx::launcher_jit_cache cache{};
  cagra_algorithm_planner planner(
    std::string("search_multi_cta_") + data_kind_abbrev(desc.data_kind), cache);
  planner.linktime_extra_options.push_back("-kernels-used=" + planner.entrypoint);
  validate_setup_workspace_desc(desc);
  add_compute_distance_fragment(planner, desc);
  dispatch_data_tag(desc.data_kind, [&](auto data_tag) {
    using DataTag = decltype(data_tag);
    add_cagra_static_fragment<
      fragment_tag_search_multi_cta<DataTag, source_tag_t, index_tag_t, dist_tag_t>>(planner);
  });
  add_sample_filter_fragment(planner, filter_kind, std::move(sample_filter_udf_fragment));
  return planner.get_launcher();
}

std::shared_ptr<rtcx::algorithm_launcher> make_cagra_single_cta_mp_jit_launcher_impl(
  cagra_jit_desc_t desc,
  cagra_jit_filter_kind_t filter_kind,
  bool topk_by_bitonic_sort,
  bool bitonic_sort_and_merge_multi_warps)
{
  static rtcx::launcher_jit_cache cache{};
  cagra_algorithm_planner planner(
    std::string("search_single_cta_mp_") + data_kind_abbrev(desc.data_kind), cache);
  planner.linktime_extra_options.push_back("-kernels-used=" + planner.entrypoint);
  validate_setup_workspace_desc(desc);
  add_compute_distance_fragment(planner, desc);
  add_single_cta_sort_fragment<fragment_tag_search_single_cta_mp>(
    planner, desc.data_kind, topk_by_bitonic_sort, bitonic_sort_and_merge_multi_warps);
  add_sample_filter_fragment(planner, filter_kind, nullptr);
  return planner.get_launcher();
}

std::shared_ptr<rtcx::algorithm_launcher> make_cagra_multi_cta_mp_jit_launcher_impl(
  cagra_jit_desc_t desc, cagra_jit_filter_kind_t filter_kind)
{
  static rtcx::launcher_jit_cache cache{};
  cagra_algorithm_planner planner(
    std::string("search_multi_cta_mp_") + data_kind_abbrev(desc.data_kind), cache);
  planner.linktime_extra_options.push_back("-kernels-used=" + planner.entrypoint);
  validate_setup_workspace_desc(desc);
  add_compute_distance_fragment(planner, desc);
  dispatch_data_tag(desc.data_kind, [&](auto data_tag) {
    using DataTag = decltype(data_tag);
    add_cagra_static_fragment<
      fragment_tag_search_multi_cta_mp<DataTag, source_tag_t, index_tag_t, dist_tag_t>>(planner);
  });
  add_sample_filter_fragment(planner, filter_kind, nullptr);
  return planner.get_launcher();
}

std::shared_ptr<rtcx::algorithm_launcher> make_cagra_multi_kernel_jit_launcher_impl(
  cagra_jit_desc_t desc,
  cagra_jit_filter_kind_t filter_kind,
  const char* linked_kernel_name,
  std::unique_ptr<rtcx::udf_fatbin_fragment> sample_filter_udf_fragment)
{
  static rtcx::launcher_jit_cache cache{};
  std::string kernel_name(linked_kernel_name);
  cagra_algorithm_planner planner(kernel_name, cache);
  validate_setup_workspace_desc(desc);
  add_compute_distance_fragment(planner, desc);
  add_sample_filter_fragment(planner, filter_kind, std::move(sample_filter_udf_fragment));
  if (kernel_name == "random_pickup") {
    planner.entrypoint = std::string("random_pickup_") + data_kind_abbrev(desc.data_kind);
    planner.linktime_extra_options.push_back("-kernels-used=" + planner.entrypoint);
    dispatch_data_tag(desc.data_kind, [&](auto data_tag) {
      using DataTag = decltype(data_tag);
      add_cagra_static_fragment<fragment_tag_random_pickup<DataTag, index_tag_t, dist_tag_t>>(
        planner);
    });
  } else if (kernel_name == "compute_distance_to_child_nodes") {
    planner.entrypoint =
      std::string("compute_distance_to_child_nodes_") + data_kind_abbrev(desc.data_kind);
    planner.linktime_extra_options.push_back("-kernels-used=" + planner.entrypoint);
    dispatch_data_tag(desc.data_kind, [&](auto data_tag) {
      using DataTag = decltype(data_tag);
      add_cagra_static_fragment<fragment_tag_compute_distance_to_child_nodes<DataTag,
                                                                             index_tag_t,
                                                                             dist_tag_t,
                                                                             source_tag_t>>(
        planner);
    });
  } else if (kernel_name == "apply_filter_kernel") {
    add_cagra_static_fragment<
      fragment_tag_apply_filter_kernel<index_tag_t, dist_tag_t, source_tag_t>>(planner);
  } else {
    RAFT_FAIL("Unknown CAGRA multi-kernel JIT kernel: %s", kernel_name.c_str());
  }
  return planner.get_launcher();
}

std::shared_ptr<rtcx::algorithm_launcher> make_cagra_apply_filter_jit_launcher_impl(
  cagra_jit_filter_kind_t filter_kind,
  std::unique_ptr<rtcx::udf_fatbin_fragment> sample_filter_udf_fragment)
{
  static rtcx::launcher_jit_cache cache{};
  cagra_algorithm_planner planner("apply_filter_kernel", cache);
  add_sample_filter_fragment(planner, filter_kind, std::move(sample_filter_udf_fragment));
  add_cagra_static_fragment<
    fragment_tag_apply_filter_kernel<index_tag_t, dist_tag_t, source_tag_t>>(planner);
  return planner.get_launcher();
}

}  // namespace cuvs::neighbors::cagra::detail

namespace {

using bitset_filter_t = cuvs::neighbors::cagra::detail::CagraSampleFilterWithQueryIdOffset<
  cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>>;
using bloom_filter_t = cuvs::neighbors::cagra::detail::CagraSampleFilterWithQueryIdOffset<
  cuvs::neighbors::filtering::bloom_filter>;
using roaring_bitmap_filter_t = cuvs::neighbors::cagra::detail::CagraSampleFilterWithQueryIdOffset<
  cuvs::neighbors::filtering::roaring_bitmap_filter>;
using udf_filter_t = cuvs::neighbors::cagra::detail::CagraSampleFilterWithQueryIdOffset<
  cuvs::neighbors::filtering::udf_filter>;

}  // namespace

#include <neighbors/detail/cagra/search_single_cta_inst.cuh>

namespace cuvs::neighbors::cagra::detail::single_cta_search {

#define CUVS_INST_SINGLE_CTA_DTYPE(DataT)                                        \
  instantiate_kernel_selection(                                                  \
    DataT, uint32_t, float, cuvs::neighbors::filtering::none_sample_filter);     \
  instantiate_kernel_selection(DataT, uint32_t, float, bitset_filter_t);         \
  instantiate_kernel_selection(DataT, uint32_t, float, bloom_filter_t);          \
  instantiate_kernel_selection(DataT, uint32_t, float, roaring_bitmap_filter_t); \
  instantiate_kernel_selection(DataT, uint32_t, float, udf_filter_t);            \
  instantiate_kernel_selection_mp(                                               \
    DataT, uint32_t, float, cuvs::neighbors::filtering::none_sample_filter);     \
  instantiate_kernel_selection_mp(DataT, uint32_t, float, bitset_filter_t)

CUVS_INST_SINGLE_CTA_DTYPE(float);
CUVS_INST_SINGLE_CTA_DTYPE(half);
CUVS_INST_SINGLE_CTA_DTYPE(int8_t);
CUVS_INST_SINGLE_CTA_DTYPE(uint8_t);

#undef CUVS_INST_SINGLE_CTA_DTYPE

}  // namespace cuvs::neighbors::cagra::detail::single_cta_search

#undef instantiate_kernel_selection
#undef instantiate_kernel_selection_mp

#include <neighbors/detail/cagra/search_multi_cta_inst.cuh>

namespace cuvs::neighbors::cagra::detail::multi_cta_search {

#define CUVS_INST_MULTI_CTA_DTYPE(DataT)                                         \
  instantiate_kernel_selection(                                                  \
    DataT, uint32_t, float, cuvs::neighbors::filtering::none_sample_filter);     \
  instantiate_kernel_selection(DataT, uint32_t, float, bitset_filter_t);         \
  instantiate_kernel_selection(DataT, uint32_t, float, bloom_filter_t);          \
  instantiate_kernel_selection(DataT, uint32_t, float, roaring_bitmap_filter_t); \
  instantiate_kernel_selection(DataT, uint32_t, float, udf_filter_t);            \
  instantiate_kernel_selection_mp(                                               \
    DataT, uint32_t, float, cuvs::neighbors::filtering::none_sample_filter);     \
  instantiate_kernel_selection_mp(DataT, uint32_t, float, bitset_filter_t)

CUVS_INST_MULTI_CTA_DTYPE(float);
CUVS_INST_MULTI_CTA_DTYPE(half);
CUVS_INST_MULTI_CTA_DTYPE(int8_t);
CUVS_INST_MULTI_CTA_DTYPE(uint8_t);

#undef CUVS_INST_MULTI_CTA_DTYPE

}  // namespace cuvs::neighbors::cagra::detail::multi_cta_search

#undef instantiate_kernel_selection
#undef instantiate_kernel_selection_mp
