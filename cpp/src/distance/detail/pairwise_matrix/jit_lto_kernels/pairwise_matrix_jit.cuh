/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "pairwise_matrix_planner.hpp"

#include <cuvs/detail/jit_lto/common_fragments.hpp>
#include <distance/detail/distance_ops/all_ops.cuh>
#include <distance/detail/kernels/rbf_fin_op.cuh>
#include <distance/detail/pairwise_distance_base.cuh>
#include <distance/detail/pairwise_matrix/dispatch_layout.cuh>
#include <distance/detail/pairwise_matrix/params.cuh>
#include <raft/core/operators.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace cuvs::distance::detail {

template <typename>
inline constexpr bool pairwise_matrix_jit_always_false_v = false;

template <typename T>
constexpr auto get_pairwise_scalar_type_tag()
{
  if constexpr (std::is_same_v<T, float>) {
    return cuvs::neighbors::detail::tag_f{};
  } else if constexpr (std::is_same_v<T, double>) {
    return cuvs::neighbors::detail::tag_d{};
  } else if constexpr (std::is_same_v<T, uint8_t>) {
    return cuvs::neighbors::detail::tag_u8{};
  } else if constexpr (std::is_same_v<T, uint32_t>) {
    return cuvs::neighbors::detail::tag_u32{};
  } else if constexpr (std::is_same_v<T, half> || std::is_same_v<T, __half>) {
    return cuvs::neighbors::detail::tag_h{};
  } else {
    static_assert(pairwise_matrix_jit_always_false_v<T>,
                  "Pairwise matrix JIT LTO does not have a scalar tag for this type");
  }
}

template <typename IdxT>
constexpr auto get_pairwise_index_type_tag()
{
  if constexpr (std::is_same_v<IdxT, int>) {
    return cuvs::neighbors::detail::tag_index_i32{};
  } else if constexpr (std::is_same_v<IdxT, int64_t>) {
    return cuvs::neighbors::detail::tag_index_i64{};
  } else {
    static_assert(pairwise_matrix_jit_always_false_v<IdxT>,
                  "Pairwise matrix JIT LTO does not have an index tag for this type");
  }
}

template <bool RowMajor>
using pairwise_layout_tag_t = std::conditional_t<RowMajor, tag_layout_row, tag_layout_col>;

template <typename FinOpT>
struct pairwise_fin_op_tag {
  static_assert(pairwise_matrix_jit_always_false_v<FinOpT>,
                "Pairwise matrix JIT LTO does not have a final-op tag for this type");
};

template <>
struct pairwise_fin_op_tag<raft::identity_op> {
  using type = tag_fin_op_identity;
};

template <typename OutT>
struct pairwise_fin_op_tag<cuvs::distance::kernels::rbf_fin_op<OutT>> {
  using type = tag_fin_op_rbf;
};

template <typename FinOpT>
using pairwise_fin_op_tag_t = typename pairwise_fin_op_tag<FinOpT>::type;

template <typename OpT>
struct pairwise_distance_op_tag {
  static_assert(pairwise_matrix_jit_always_false_v<OpT>,
                "Pairwise matrix JIT LTO does not have a distance-op tag for this type");
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::bitwise_hamming_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_bitwise_hamming;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::canberra_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_canberra;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::correlation_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_correlation;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::cosine_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_cosine;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::hamming_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_hamming_unexpanded;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::hellinger_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_hellinger_expanded;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::jensen_shannon_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_jensen_shannon;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::kl_divergence_op<DataT, AccT, IdxT>> {
  using type = tag_distance_kl_divergence;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::l1_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_l1;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::l2_exp_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_l2_expanded;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::l2_unexp_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_l2_unexpanded;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::l_inf_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_l_inf;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::lp_unexp_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_lp_unexpanded;
};

template <typename DataT, typename AccT, typename IdxT>
struct pairwise_distance_op_tag<ops::russel_rao_distance_op<DataT, AccT, IdxT>> {
  using type = tag_distance_russel_rao;
};

template <typename OpT>
using pairwise_distance_op_tag_t = typename pairwise_distance_op_tag<OpT>::type;

template <typename OpT, typename IdxT, typename DataT, typename OutT, typename FinOpT>
using pairwise_matrix_jit_kernel_t = void(OpT, pairwise_matrix_params<IdxT, DataT, OutT, FinOpT>);

namespace pairwise_matrix_jit_detail {

struct PairwiseMatrixGridPolicy {
  enum {
    Nthreads = 256,
    Mblk     = 64,
    Nblk     = 64,
  };
};

template <typename DataT, bool RowMajor, int Veclen>
struct PairwiseMatrixSmemPolicy {
  static constexpr int kBlk = std::is_same_v<DataT, float>    ? 32
                              : std::is_same_v<DataT, double> ? 16
                                                              : 64;
  enum {
    Nthreads = 256,
    Mblk     = 64,
    Nblk     = 64,
    SmemSize = RowMajor ? 2 * ((kBlk + Veclen) * Mblk + (kBlk + Veclen) * Nblk) * sizeof(DataT)
                        : 2 * ((Mblk + Veclen) * kBlk + (Nblk + Veclen) * kBlk) * sizeof(DataT),
  };
};

struct PairwiseMatrixLaunchConfig {
  fatbin_ref entry_frag;
  fatbin_ref epilog_frag;
  int smem_size;
};

template <typename DistanceTag,
          typename DataTag,
          typename AccTag,
          typename OutTag,
          typename IndexTag,
          typename FinOpTag,
          typename LayoutTag,
          typename OpT,
          typename DataT,
          int Veclen>
inline PairwiseMatrixLaunchConfig make_layout_config()
{
  using EntryT = rtcx::static_fatbin_fragment_entry<fragment_tag_pairwise_matrix<DistanceTag,
                                                                                 DataTag,
                                                                                 AccTag,
                                                                                 OutTag,
                                                                                 IndexTag,
                                                                                 FinOpTag,
                                                                                 LayoutTag,
                                                                                 Veclen>>;
  using EpilogT =
    rtcx::static_fatbin_fragment_entry<fragment_tag_compute_distance_epilog<DistanceTag,
                                                                            DataTag,
                                                                            AccTag,
                                                                            IndexTag,
                                                                            LayoutTag,
                                                                            Veclen>>;
  using Policy = PairwiseMatrixSmemPolicy<DataT, std::is_same_v<LayoutTag, tag_layout_row>, Veclen>;
  return PairwiseMatrixLaunchConfig{
    fatbin_ref{EntryT::data, EntryT::length, typeid(EntryT).name()},
    fatbin_ref{EpilogT::data, EpilogT::length, typeid(EpilogT).name()},
    static_cast<int>(OpT::template shared_mem_size<Policy>())};
}

template <typename DistanceTag,
          typename DataTag,
          typename AccTag,
          typename OutTag,
          typename IndexTag,
          typename FinOpTag,
          typename OpT,
          typename DataT,
          int MaxVeclen>
inline PairwiseMatrixLaunchConfig select_layout_config(bool is_row_major, int veclen)
{
  if (is_row_major) {
    if constexpr (MaxVeclen >= 4) {
      if (veclen == 4) {
        return make_layout_config<DistanceTag,
                                  DataTag,
                                  AccTag,
                                  OutTag,
                                  IndexTag,
                                  FinOpTag,
                                  tag_layout_row,
                                  OpT,
                                  DataT,
                                  4>();
      }
    }
    if constexpr (MaxVeclen >= 2) {
      if (veclen == 2) {
        return make_layout_config<DistanceTag,
                                  DataTag,
                                  AccTag,
                                  OutTag,
                                  IndexTag,
                                  FinOpTag,
                                  tag_layout_row,
                                  OpT,
                                  DataT,
                                  2>();
      }
    }
    return make_layout_config<DistanceTag,
                              DataTag,
                              AccTag,
                              OutTag,
                              IndexTag,
                              FinOpTag,
                              tag_layout_row,
                              OpT,
                              DataT,
                              1>();
  } else {
    if constexpr (MaxVeclen >= 4) {
      if (veclen == 4) {
        return make_layout_config<DistanceTag,
                                  DataTag,
                                  AccTag,
                                  OutTag,
                                  IndexTag,
                                  FinOpTag,
                                  tag_layout_col,
                                  OpT,
                                  DataT,
                                  4>();
      }
    }
    if constexpr (MaxVeclen >= 2) {
      if (veclen == 2) {
        return make_layout_config<DistanceTag,
                                  DataTag,
                                  AccTag,
                                  OutTag,
                                  IndexTag,
                                  FinOpTag,
                                  tag_layout_col,
                                  OpT,
                                  DataT,
                                  2>();
      }
    }
    return make_layout_config<DistanceTag,
                              DataTag,
                              AccTag,
                              OutTag,
                              IndexTag,
                              FinOpTag,
                              tag_layout_col,
                              OpT,
                              DataT,
                              1>();
  }
}

inline std::shared_ptr<rtcx::algorithm_launcher> get_pairwise_matrix_launcher_and_grid(
  const char* dist_abbrev,
  const char* data_abbrev,
  const char* acc_abbrev,
  const char* out_abbrev,
  const char* index_abbrev,
  bool is_row_major,
  int veclen,
  fatbin_ref entry_frag,
  fatbin_ref dist_frag,
  fatbin_ref epilog_frag,
  int64_t m,
  int64_t n,
  int smem_size,
  dim3& grid_out)
{
  auto ep = make_pairwise_matrix_entrypoint_name(
    dist_abbrev, data_abbrev, acc_abbrev, out_abbrev, index_abbrev, is_row_major, veclen);
  PairwiseMatrixRuntimePlanner planner(std::move(ep), entry_frag, dist_frag, epilog_frag);
  auto launcher = planner.get_launcher();
  grid_out      = launchConfigGenerator<PairwiseMatrixGridPolicy>(
    m, n, static_cast<std::size_t>(smem_size), launcher->get_kernel());
  return launcher;
}

}  // namespace pairwise_matrix_jit_detail

template <typename OpT, typename IdxT, typename DataT, typename OutT, typename FinOpT>
void pairwise_matrix_jit_dispatch(OpT distance_op,
                                  pairwise_matrix_params<IdxT, DataT, OutT, FinOpT> params,
                                  cudaStream_t stream)
{
  using AccT = typename OpT::AccT;

  int vec_len = determine_vec_len(params);
  constexpr int max_veclen =
    std::min(OpT::expensive_inner_loop ? 1 : 4, static_cast<int>(16 / sizeof(DataT)));
  int veclen = 1;
  if constexpr (max_veclen >= 4) {
    if (vec_len == 4) { veclen = 4; }
  }
  if constexpr (max_veclen >= 2) {
    if (veclen == 1 && vec_len >= 2) { veclen = 2; }
  }

  using DistanceTag = pairwise_distance_op_tag_t<OpT>;
  using DataTag     = decltype(get_pairwise_scalar_type_tag<DataT>());
  using AccTag      = decltype(get_pairwise_scalar_type_tag<AccT>());
  using OutTag      = decltype(get_pairwise_scalar_type_tag<OutT>());
  using IndexTag    = decltype(get_pairwise_index_type_tag<IdxT>());
  using FinOpTag    = pairwise_fin_op_tag_t<FinOpT>;

  auto cfg =
    pairwise_matrix_jit_detail::select_layout_config<DistanceTag,
                                                     DataTag,
                                                     AccTag,
                                                     OutTag,
                                                     IndexTag,
                                                     FinOpTag,
                                                     OpT,
                                                     DataT,
                                                     max_veclen>(params.is_row_major, veclen);

  using DistT = rtcx::static_fatbin_fragment_entry<
    fragment_tag_compute_distance<DistanceTag, DataTag, AccTag, IndexTag>>;
  pairwise_matrix_jit_detail::fatbin_ref dist_frag{
    DistT::data, DistT::length, typeid(DistT).name()};

  dim3 grid;
  auto launcher = pairwise_matrix_jit_detail::get_pairwise_matrix_launcher_and_grid(
    pairwise_matrix_jit_detail::distance_tag_abbrev<DistanceTag>(),
    pairwise_matrix_jit_detail::type_tag_abbrev<DataTag>(),
    pairwise_matrix_jit_detail::type_tag_abbrev<AccTag>(),
    pairwise_matrix_jit_detail::type_tag_abbrev<OutTag>(),
    pairwise_matrix_jit_detail::index_tag_abbrev<IndexTag>(),
    params.is_row_major,
    veclen,
    cfg.entry_frag,
    dist_frag,
    cfg.epilog_frag,
    static_cast<int64_t>(params.m),
    static_cast<int64_t>(params.n),
    cfg.smem_size,
    grid);

  dim3 block(pairwise_matrix_jit_detail::PairwiseMatrixGridPolicy::Nthreads);
  launcher->template dispatch<pairwise_matrix_jit_kernel_t<OpT, IdxT, DataT, OutT, FinOpT>>(
    stream, grid, block, cfg.smem_size, distance_op, params);
}

}  // namespace cuvs::distance::detail
