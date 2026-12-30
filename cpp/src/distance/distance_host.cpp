/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../core/detail/shared_primitives.hpp"
#include "detail/distance_ops/all_ops.cuh"
#include "detail/kernels/distance_misc_kernels.hpp"
#include "detail/kernels/rbf_fin_op.cuh"
#include "detail/pairwise_matrix/dispatch-ext.cuh"

#include <cuvs/distance/distance.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/gemm.cuh>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace cuvs::distance {
namespace detail {

template <DistanceType d>
using distance_tag = std::integral_constant<DistanceType, d>;

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::Canberra>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT*,
                   size_t,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  ops::canberra_distance_op<DataT, AccT, IdxT> distance_op{};
  const OutT* x_norm  = nullptr;
  const OutT* y_norm  = nullptr;
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  pairwise_matrix_dispatch<decltype(distance_op), DataT, AccT, OutT, FinOpT, IdxT>(
    distance_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::CorrelationExpanded>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT* workspace,
                   size_t worksize,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  ASSERT(!(worksize < 2 * (m + n) * sizeof(AccT)), "workspace size error");
  ASSERT(workspace != nullptr, "workspace is null");

  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();

  AccT* x_norm    = workspace;
  AccT* y_norm    = workspace;
  AccT* sq_x_norm = workspace;
  AccT* sq_y_norm = workspace;

  auto run_row_sum_rm = [&](const DataT* ptr, AccT* out_ptr, IdxT rows) {
    if constexpr (cuvs::core::detail::is_precompiled_row_sum_v<DataT, AccT>) {
      cuvs::core::detail::row_sum(
        handle, ptr, out_ptr, static_cast<int64_t>(rows), static_cast<int64_t>(k));
    } else if constexpr (std::is_same_v<DataT, half> && std::is_same_v<AccT, float>) {
      row_major_half_row_sum(
        ptr, out_ptr, static_cast<int64_t>(rows), static_cast<int64_t>(k), stream);
    } else {
      static_assert(std::is_same_v<DataT, float>, "Unsupported CorrelationExpanded row_sum type");
    }
  };
  auto run_row_l2_rm = [&](const DataT* ptr, AccT* out_ptr, IdxT rows) {
    cuvs::core::detail::row_l2_norm(
      handle, ptr, out_ptr, static_cast<int64_t>(rows), static_cast<int64_t>(k), false);
  };

  if (x == y && is_row_major) {
    run_row_sum_rm(x, x_norm, std::max(m, n));
    sq_x_norm += std::max(m, n);
    sq_y_norm = sq_x_norm;
    run_row_l2_rm(x, sq_x_norm, std::max(m, n));
  } else {
    y_norm += m;
    if (is_row_major) {
      run_row_sum_rm(x, x_norm, m);
      run_row_sum_rm(y, y_norm, n);
    } else {
      col_major_row_reduce<DataT, AccT>(
        x, x_norm, static_cast<int64_t>(m), static_cast<int64_t>(k), false, false, stream);
      col_major_row_reduce<DataT, AccT>(
        y, y_norm, static_cast<int64_t>(n), static_cast<int64_t>(k), false, false, stream);
    }

    sq_x_norm += (m + n);
    sq_y_norm = sq_x_norm + m;
    if (is_row_major) {
      run_row_l2_rm(x, sq_x_norm, m);
      run_row_l2_rm(y, sq_y_norm, n);
    } else {
      col_major_row_reduce<DataT, AccT>(
        x, sq_x_norm, static_cast<int64_t>(m), static_cast<int64_t>(k), true, false, stream);
      col_major_row_reduce<DataT, AccT>(
        y, sq_y_norm, static_cast<int64_t>(n), static_cast<int64_t>(k), true, false, stream);
    }
  }

  using OpT = ops::correlation_distance_op<DataT, AccT, IdxT>;
  OpT corr_op(is_row_major, sq_x_norm, sq_y_norm, m, n, k);
  pairwise_matrix_dispatch<decltype(corr_op), DataT, AccT, OutT, FinOpT, IdxT>(
    corr_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::CosineExpanded>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT* workspace,
                   size_t worksize,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  static_assert(!((sizeof(OutT) > 1) && (sizeof(AccT) != sizeof(OutT))),
                "OutT can be uint8_t, float, double,"
                "if sizeof(OutT) > 1 then sizeof(AccT) == sizeof(OutT).");

  ASSERT(!(worksize < (m + n) * sizeof(AccT)), "workspace size error");
  ASSERT(workspace != nullptr, "workspace is null");

  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  OutT* x_norm        = reinterpret_cast<OutT*>(workspace);
  OutT* y_norm        = reinterpret_cast<OutT*>(workspace);

  auto run_cosine_norm_rm = [&](const DataT* ptr, OutT* out_ptr, IdxT rows) {
    cuvs::core::detail::row_l2_norm(
      handle, ptr, out_ptr, static_cast<int64_t>(rows), static_cast<int64_t>(k), true);
  };
  if (x == y && is_row_major) {
    run_cosine_norm_rm(x, x_norm, std::max(m, n));
  } else {
    y_norm += m;
    if (is_row_major) {
      run_cosine_norm_rm(x, x_norm, m);
      run_cosine_norm_rm(y, y_norm, n);
    } else {
      col_major_row_reduce<DataT, OutT>(
        x, x_norm, static_cast<int64_t>(m), static_cast<int64_t>(k), true, true, stream);
      col_major_row_reduce<DataT, OutT>(
        y, y_norm, static_cast<int64_t>(n), static_cast<int64_t>(k), true, true, stream);
    }
  }

  ops::cosine_distance_op<DataT, AccT, IdxT> distance_op{};
  pairwise_matrix_dispatch<decltype(distance_op), DataT, AccT, OutT, FinOpT, IdxT>(
    distance_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::HammingUnexpanded>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT*,
                   size_t,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  ops::hamming_distance_op<DataT, AccT, IdxT> distance_op{k};
  const OutT* x_norm  = nullptr;
  const OutT* y_norm  = nullptr;
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  pairwise_matrix_dispatch<decltype(distance_op), DataT, AccT, OutT, FinOpT, IdxT>(
    distance_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::InnerProduct>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT*,
                   size_t,
                   FinOpT,
                   bool is_row_major,
                   DataT)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  raft::linalg::gemm(handle,
                     out,
                     const_cast<DataT*>(x),
                     const_cast<DataT*>(y),
                     m,
                     n,
                     k,
                     !is_row_major,
                     !is_row_major,
                     is_row_major,
                     stream);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::HellingerExpanded>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT*,
                   size_t,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  const DataT* x_end  = x + static_cast<int64_t>(m) * k;
  const DataT* y_end  = y + static_cast<int64_t>(n) * k;
  bool arrays_overlap = (x < y_end) && (y < x_end);

  if (!arrays_overlap) {
    elementwise_sqrt_inplace<DataT>(const_cast<DataT*>(x), static_cast<int64_t>(m) * k, stream);
    elementwise_sqrt_inplace<DataT>(const_cast<DataT*>(y), static_cast<int64_t>(n) * k, stream);
  } else {
    const DataT* start = (x < y) ? x : y;
    const DataT* end   = (x_end > y_end) ? x_end : y_end;
    elementwise_sqrt_inplace<DataT>(const_cast<DataT*>(start), end - start, stream);
  }

  ops::hellinger_distance_op<DataT, AccT, IdxT> distance_op{};
  const OutT* x_norm = nullptr;
  const OutT* y_norm = nullptr;
  pairwise_matrix_dispatch<decltype(distance_op), DataT, AccT, OutT, FinOpT, IdxT>(
    distance_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);

  if (!arrays_overlap) {
    elementwise_sq_inplace<DataT>(const_cast<DataT*>(x), static_cast<int64_t>(m) * k, stream);
    elementwise_sq_inplace<DataT>(const_cast<DataT*>(y), static_cast<int64_t>(n) * k, stream);
  } else {
    const DataT* start = (x < y) ? x : y;
    const DataT* end   = (x_end > y_end) ? x_end : y_end;
    elementwise_sq_inplace<DataT>(const_cast<DataT*>(start), end - start, stream);
  }

  RAFT_CUDA_TRY(cudaGetLastError());
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::JensenShannon>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT*,
                   size_t,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  ops::jensen_shannon_distance_op<DataT, AccT, IdxT> distance_op{};
  const OutT* x_norm  = nullptr;
  const OutT* y_norm  = nullptr;
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  pairwise_matrix_dispatch<decltype(distance_op), DataT, AccT, OutT, FinOpT, IdxT>(
    distance_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::KLDivergence>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT*,
                   size_t,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  if (x != y) {
    elementwise_kl_log_inplace<DataT>(const_cast<DataT*>(y), static_cast<int64_t>(n) * k, stream);
  }

  const OutT* x_norm = nullptr;
  const OutT* y_norm = nullptr;
  ops::kl_divergence_op<DataT, AccT, IdxT> distance_op{is_row_major, x == y};
  pairwise_matrix_dispatch<decltype(distance_op), DataT, AccT, OutT, FinOpT, IdxT>(
    distance_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);

  if (x != y) {
    elementwise_kl_exp_inplace<DataT>(const_cast<DataT*>(y), static_cast<int64_t>(n) * k, stream);
  }
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::L1>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT*,
                   size_t,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  ops::l1_distance_op<DataT, AccT, IdxT> distance_op{};
  const OutT* x_norm  = nullptr;
  const OutT* y_norm  = nullptr;
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  pairwise_matrix_dispatch<decltype(distance_op), DataT, AccT, OutT, FinOpT, IdxT>(
    distance_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl_l2_expanded(bool perform_sqrt,
                               const DataT* x,
                               const DataT* y,
                               OutT* out,
                               IdxT m,
                               IdxT n,
                               IdxT k,
                               AccT* workspace,
                               size_t worksize,
                               FinOpT fin_op,
                               cudaStream_t stream,
                               bool is_row_major)
{
  static_assert(!((sizeof(OutT) > 1) && (sizeof(AccT) != sizeof(OutT))),
                "OutT can be uint8_t, float, double,"
                "if sizeof(OutT) > 1 then sizeof(AccT) == sizeof(OutT).");

  ASSERT(!(worksize < (m + n) * sizeof(AccT)), "workspace size error");
  ASSERT(workspace != nullptr, "workspace is null");

  uintptr_t offset = alignof(OutT) - (reinterpret_cast<uintptr_t>(workspace) % alignof(OutT));
  if (offset == alignof(OutT)) { offset = 0; }
  OutT* x_norm = reinterpret_cast<OutT*>(reinterpret_cast<char*>(workspace) + offset);
  OutT* y_norm = x_norm;

  auto run_l2_norm_rm = [&](const DataT* ptr, OutT* out_ptr, IdxT rows) {
    cuvs::core::detail::row_l2_norm(
      stream, ptr, out_ptr, static_cast<int64_t>(rows), static_cast<int64_t>(k), false);
  };
  if ((x == y) && is_row_major) {
    run_l2_norm_rm(x, x_norm, std::max(m, n));
  } else {
    y_norm += m;
    if (is_row_major) {
      run_l2_norm_rm(x, x_norm, m);
      run_l2_norm_rm(y, y_norm, n);
    } else {
      col_major_row_reduce<DataT, OutT>(
        x, x_norm, static_cast<int64_t>(m), static_cast<int64_t>(k), true, false, stream);
      col_major_row_reduce<DataT, OutT>(
        y, y_norm, static_cast<int64_t>(n), static_cast<int64_t>(k), true, false, stream);
    }
  }

  ops::l2_exp_distance_op<DataT, AccT, IdxT> distance_op{perform_sqrt};
  pairwise_matrix_dispatch<decltype(distance_op), DataT, AccT, OutT, FinOpT, IdxT>(
    distance_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);

  if (x == y && m > 0 && n > 0 && (is_row_major || m == n)) {
    static_assert(std::is_same_v<FinOpT, raft::identity_op>,
                  "L2Expanded explicit instantiations use raft::identity_op");
    const int64_t diagonal_size     = static_cast<int64_t>(std::min(m, n));
    const int64_t leading_dimension = static_cast<int64_t>(is_row_major ? n : m);
    set_self_distances_zero<OutT>(out, diagonal_size, leading_dimension, stream);
  }
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::L2Expanded>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT* workspace,
                   size_t worksize,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  distance_impl_l2_expanded(
    false, x, y, out, m, n, k, workspace, worksize, fin_op, stream, is_row_major);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::L2SqrtExpanded>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT* workspace,
                   size_t worksize,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  distance_impl_l2_expanded(
    true, x, y, out, m, n, k, workspace, worksize, fin_op, stream, is_row_major);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::L2Unexpanded>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT*,
                   size_t,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  ops::l2_unexp_distance_op<DataT, AccT, IdxT> l2_op(false);
  const OutT* x_norm  = nullptr;
  const OutT* y_norm  = nullptr;
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  pairwise_matrix_dispatch<decltype(l2_op), DataT, AccT, OutT, FinOpT, IdxT>(
    l2_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::L2SqrtUnexpanded>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT*,
                   size_t,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  ops::l2_unexp_distance_op<DataT, AccT, IdxT> l2_op(true);
  const OutT* x_norm  = nullptr;
  const OutT* y_norm  = nullptr;
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  pairwise_matrix_dispatch<decltype(l2_op), DataT, AccT, OutT, FinOpT, IdxT>(
    l2_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::Linf>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT*,
                   size_t,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  ops::l_inf_distance_op<DataT, AccT, IdxT> distance_op{};
  const OutT* x_norm  = nullptr;
  const OutT* y_norm  = nullptr;
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  pairwise_matrix_dispatch<decltype(distance_op), DataT, AccT, OutT, FinOpT, IdxT>(
    distance_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::LpUnexpanded>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT*,
                   size_t,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT metric_arg)
{
  ops::lp_unexp_distance_op<DataT, AccT, IdxT> distance_op{metric_arg};
  const OutT* x_norm  = nullptr;
  const OutT* y_norm  = nullptr;
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  pairwise_matrix_dispatch<decltype(distance_op), DataT, AccT, OutT, FinOpT, IdxT>(
    distance_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);
}

template <typename DataT, typename AccT, typename OutT, typename FinOpT, typename IdxT = int>
void distance_impl(raft::resources const& handle,
                   distance_tag<DistanceType::RusselRaoExpanded>,
                   const DataT* x,
                   const DataT* y,
                   OutT* out,
                   IdxT m,
                   IdxT n,
                   IdxT k,
                   AccT*,
                   size_t,
                   FinOpT fin_op,
                   bool is_row_major,
                   DataT)
{
  ops::russel_rao_distance_op<DataT, AccT, IdxT> distance_op{k};
  const OutT* x_norm  = nullptr;
  const OutT* y_norm  = nullptr;
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  pairwise_matrix_dispatch<decltype(distance_op), DataT, AccT, OutT, FinOpT, IdxT>(
    distance_op, m, n, k, x, y, x_norm, y_norm, out, fin_op, stream, is_row_major);
}

template <cuvs::distance::DistanceType distanceType,
          typename InType,
          typename AccType,
          typename OutType,
          typename FinalLambda,
          typename Index_ = int>
void distance(raft::resources const& handle,
              const InType* x,
              const InType* y,
              OutType* out,
              Index_ m,
              Index_ n,
              Index_ k,
              void* workspace,
              size_t worksize,
              FinalLambda fin_op,
              bool isRowMajor    = true,
              OutType metric_arg = 2.0f)
{
  static_assert(!((sizeof(OutType) > 1) && (sizeof(AccType) != sizeof(OutType))),
                "OutType can be uint8_t, float, double,"
                "if sizeof(OutType) > 1 then sizeof(AccType) == sizeof(OutType).");

  distance_impl<InType, AccType, OutType, FinalLambda, Index_>(
    handle,
    distance_tag<distanceType>{},
    x,
    y,
    out,
    m,
    n,
    k,
    reinterpret_cast<AccType*>(workspace),
    worksize,
    fin_op,
    isRowMajor,
    metric_arg);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <cuvs::distance::DistanceType distanceType,
          typename InType,
          typename AccType,
          typename OutType,
          typename Index_ = int>
void distance(raft::resources const& handle,
              const InType* x,
              const InType* y,
              OutType* out,
              Index_ m,
              Index_ n,
              Index_ k,
              void* workspace,
              size_t worksize,
              bool isRowMajor    = true,
              OutType metric_arg = 2.0f)
{
  auto fin_op = raft::identity_op();
  distance<distanceType, InType, AccType, OutType, decltype(fin_op), Index_>(
    handle, x, y, out, m, n, k, workspace, worksize, fin_op, isRowMajor, metric_arg);
}

template <cuvs::distance::DistanceType distanceType,
          typename InType,
          typename AccType,
          typename OutType,
          typename Index_ = int>
size_t getWorkspaceSize(const InType*, const InType*, Index_ m, Index_ n, Index_)
{
  size_t worksize             = 0;
  constexpr bool is_allocated = (distanceType <= cuvs::distance::DistanceType::CosineExpanded) ||
                                (distanceType == cuvs::distance::DistanceType::CorrelationExpanded);
  constexpr int numOfBuffers =
    (distanceType == cuvs::distance::DistanceType::CorrelationExpanded) ? 2 : 1;

  if (is_allocated) {
    worksize += numOfBuffers * m * sizeof(AccType);
    worksize += numOfBuffers * n * sizeof(AccType);
  }
  return worksize;
}

}  // namespace detail

template <cuvs::distance::DistanceType DistT,
          typename DataT,
          typename AccT,
          typename OutT,
          typename FinalLambda,
          typename IdxT = int>
void distance(raft::resources const& handle,
              const DataT* x,
              const DataT* y,
              OutT* dist,
              IdxT m,
              IdxT n,
              IdxT k,
              void* workspace,
              size_t worksize,
              FinalLambda fin_op,
              bool isRowMajor = true,
              OutT metric_arg = 2.0f)
{
  detail::distance<DistT, DataT, AccT, OutT, FinalLambda, IdxT>(
    handle, x, y, dist, m, n, k, workspace, worksize, fin_op, isRowMajor, metric_arg);
}

template <cuvs::distance::DistanceType DistT,
          typename DataT,
          typename AccT,
          typename OutT,
          typename IdxT = int>
void distance(raft::resources const& handle,
              const DataT* x,
              const DataT* y,
              OutT* dist,
              IdxT m,
              IdxT n,
              IdxT k,
              void* workspace,
              size_t worksize,
              bool isRowMajor = true,
              OutT metric_arg = 2.0f)
{
  detail::distance<DistT, DataT, AccT, OutT, IdxT>(
    handle, x, y, dist, m, n, k, workspace, worksize, isRowMajor, metric_arg);
}

template <cuvs::distance::DistanceType DistT,
          typename DataT,
          typename AccT,
          typename OutT,
          typename IdxT = int>
size_t getWorkspaceSize(const DataT* x, const DataT* y, IdxT m, IdxT n, IdxT k)
{
  return detail::getWorkspaceSize<DistT, DataT, AccT, OutT, IdxT>(x, y, m, n, k);
}

template <cuvs::distance::DistanceType DistT,
          typename DataT,
          typename AccT,
          typename OutT,
          typename IdxT = int,
          typename layout>
size_t getWorkspaceSize(raft::device_matrix_view<DataT, IdxT, layout> const& x,
                        raft::device_matrix_view<DataT, IdxT, layout> const& y)
{
  RAFT_EXPECTS(x.extent(1) == y.extent(1), "Number of columns must be equal.");
  return getWorkspaceSize<DistT, DataT, AccT, OutT, IdxT>(
    x.data_handle(), y.data_handle(), x.extent(0), y.extent(0), x.extent(1));
}

template <cuvs::distance::DistanceType DistT,
          typename DataT,
          typename AccT,
          typename OutT,
          typename IdxT = int>
void distance(raft::resources const& handle,
              const DataT* x,
              const DataT* y,
              OutT* dist,
              IdxT m,
              IdxT n,
              IdxT k,
              bool isRowMajor = true,
              OutT metric_arg = 2.0f)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<char> workspace(0, stream);
  auto worksize = getWorkspaceSize<DistT, DataT, AccT, OutT, IdxT>(x, y, m, n, k);
  workspace.resize(worksize, stream);
  detail::distance<DistT, DataT, AccT, OutT, IdxT>(
    handle, x, y, dist, m, n, k, workspace.data(), worksize, isRowMajor, metric_arg);
}

template <typename Type, typename IdxT = int, typename DistT = Type>
void pairwise_distance(raft::resources const& handle,
                       const Type* x,
                       const Type* y,
                       DistT* dist,
                       IdxT m,
                       IdxT n,
                       IdxT k,
                       rmm::device_uvector<char>& workspace,
                       cuvs::distance::DistanceType metric,
                       bool isRowMajor  = true,
                       DistT metric_arg = 2.0f)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();

  auto dispatch = [&](auto distance_type) {
    auto worksize = getWorkspaceSize<distance_type(), Type, DistT, DistT, IdxT>(x, y, m, n, k);
    workspace.resize(worksize, stream);
    detail::distance<distance_type(), Type, DistT, DistT, IdxT>(
      handle, x, y, dist, m, n, k, workspace.data(), worksize, isRowMajor, metric_arg);
  };

  switch (metric) {
    case DistanceType::Canberra:
      dispatch(std::integral_constant<DistanceType, DistanceType::Canberra>{});
      break;
    case DistanceType::CorrelationExpanded:
      dispatch(std::integral_constant<DistanceType, DistanceType::CorrelationExpanded>{});
      break;
    case DistanceType::CosineExpanded:
      dispatch(std::integral_constant<DistanceType, DistanceType::CosineExpanded>{});
      break;
    case DistanceType::HammingUnexpanded:
      dispatch(std::integral_constant<DistanceType, DistanceType::HammingUnexpanded>{});
      break;
    case DistanceType::HellingerExpanded:
      dispatch(std::integral_constant<DistanceType, DistanceType::HellingerExpanded>{});
      break;
    case cuvs::distance::DistanceType::InnerProduct:
      dispatch(std::integral_constant<DistanceType, DistanceType::InnerProduct>{});
      break;
    case DistanceType::JensenShannon:
      dispatch(std::integral_constant<DistanceType, DistanceType::JensenShannon>{});
      break;
    case DistanceType::KLDivergence:
      dispatch(std::integral_constant<DistanceType, DistanceType::KLDivergence>{});
      break;
    case DistanceType::L1:
      dispatch(std::integral_constant<DistanceType, DistanceType::L1>{});
      break;
    case DistanceType::L2Expanded:
      dispatch(std::integral_constant<DistanceType, DistanceType::L2Expanded>{});
      break;
    case DistanceType::L2SqrtExpanded:
      dispatch(std::integral_constant<DistanceType, DistanceType::L2SqrtExpanded>{});
      break;
    case DistanceType::L2SqrtUnexpanded:
      dispatch(std::integral_constant<DistanceType, DistanceType::L2SqrtUnexpanded>{});
      break;
    case DistanceType::L2Unexpanded:
      dispatch(std::integral_constant<DistanceType, DistanceType::L2Unexpanded>{});
      break;
    case DistanceType::Linf:
      dispatch(std::integral_constant<DistanceType, DistanceType::Linf>{});
      break;
    case DistanceType::LpUnexpanded:
      dispatch(std::integral_constant<DistanceType, DistanceType::LpUnexpanded>{});
      break;
    case DistanceType::RusselRaoExpanded:
      dispatch(std::integral_constant<DistanceType, DistanceType::RusselRaoExpanded>{});
      break;
    default: THROW("Unknown or unsupported distance metric '%d'!", (int)metric);
  };
}

template <typename Type, typename IdxT = int, typename DistT = Type>
void pairwise_distance(raft::resources const& handle,
                       const Type* x,
                       const Type* y,
                       DistT* dist,
                       IdxT m,
                       IdxT n,
                       IdxT k,
                       cuvs::distance::DistanceType metric,
                       bool isRowMajor  = true,
                       DistT metric_arg = 2.0f)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<char> workspace(0, stream);
  pairwise_distance<Type, IdxT, DistT>(
    handle, x, y, dist, m, n, k, workspace, metric, isRowMajor, metric_arg);
}

template <cuvs::distance::DistanceType DistT,
          typename DataT,
          typename AccT,
          typename OutT,
          typename layout = raft::layout_c_contiguous,
          typename IdxT   = int>
void distance(raft::resources const& handle,
              raft::device_matrix_view<const DataT, IdxT, layout> const x,
              raft::device_matrix_view<const DataT, IdxT, layout> const y,
              raft::device_matrix_view<OutT, IdxT, layout> dist,
              OutT metric_arg = 2.0f)
{
  RAFT_EXPECTS(x.extent(1) == y.extent(1), "Number of columns must be equal.");
  RAFT_EXPECTS(dist.extent(0) == x.extent(0),
               "Number of rows in output must be equal to "
               "number of rows in X");
  RAFT_EXPECTS(dist.extent(1) == y.extent(0),
               "Number of columns in output must be equal to "
               "number of rows in Y");

  RAFT_EXPECTS(x.is_exhaustive(), "Input x must be contiguous.");
  RAFT_EXPECTS(y.is_exhaustive(), "Input y must be contiguous.");

  constexpr auto is_rowmajor = std::is_same_v<layout, raft::layout_c_contiguous>;

  distance<DistT, DataT, AccT, OutT, IdxT>(handle,
                                           x.data_handle(),
                                           y.data_handle(),
                                           dist.data_handle(),
                                           x.extent(0),
                                           y.extent(0),
                                           x.extent(1),
                                           is_rowmajor,
                                           metric_arg);
}

template <typename Type,
          typename layout = raft::layout_c_contiguous,
          typename IdxT   = int,
          typename DistT  = Type>
void pairwise_distance(raft::resources const& handle,
                       raft::device_matrix_view<const Type, IdxT, layout> const x,
                       raft::device_matrix_view<const Type, IdxT, layout> const y,
                       raft::device_matrix_view<DistT, IdxT, layout> dist,
                       cuvs::distance::DistanceType metric,
                       DistT metric_arg = DistT(2.0f))
{
  RAFT_EXPECTS(x.extent(1) == y.extent(1), "Number of columns must be equal.");
  RAFT_EXPECTS(dist.extent(0) == x.extent(0),
               "Number of rows in output must be equal to "
               "number of rows in X");
  RAFT_EXPECTS(dist.extent(1) == y.extent(0),
               "Number of columns in output must be equal to "
               "number of rows in Y");

  RAFT_EXPECTS(x.is_exhaustive(), "Input x must be contiguous.");
  RAFT_EXPECTS(y.is_exhaustive(), "Input y must be contiguous.");
  RAFT_EXPECTS(dist.is_exhaustive(), "Output must be contiguous.");

  constexpr auto rowmajor = std::is_same_v<layout, raft::layout_c_contiguous>;

  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<char> workspace(0, stream);

  pairwise_distance(handle,
                    x.data_handle(),
                    y.data_handle(),
                    dist.data_handle(),
                    x.extent(0),
                    y.extent(0),
                    x.extent(1),
                    metric,
                    rowmajor,
                    metric_arg);
}

}  // namespace cuvs::distance

#define instantiate_cuvs_distance_distance(DistT, DataT, AccT, OutT, IdxT)                   \
  template void cuvs::distance::distance<DistT, DataT, AccT, OutT, raft::identity_op, IdxT>( \
    raft::resources const& handle,                                                           \
    const DataT* x,                                                                          \
    const DataT* y,                                                                          \
    OutT* dist,                                                                              \
    IdxT m,                                                                                  \
    IdxT n,                                                                                  \
    IdxT k,                                                                                  \
    void* workspace,                                                                         \
    size_t worksize,                                                                         \
    raft::identity_op fin_op,                                                                \
    bool isRowMajor,                                                                         \
    OutT metric_arg);                                                                        \
  template void cuvs::distance::distance<DistT, DataT, AccT, OutT, IdxT>(                    \
    raft::resources const& handle,                                                           \
    const DataT* x,                                                                          \
    const DataT* y,                                                                          \
    OutT* dist,                                                                              \
    IdxT m,                                                                                  \
    IdxT n,                                                                                  \
    IdxT k,                                                                                  \
    void* workspace,                                                                         \
    size_t worksize,                                                                         \
    bool isRowMajor,                                                                         \
    OutT metric_arg);                                                                        \
  template void cuvs::distance::distance<DistT, DataT, AccT, OutT, IdxT>(                    \
    raft::resources const& handle,                                                           \
    const DataT* x,                                                                          \
    const DataT* y,                                                                          \
    OutT* dist,                                                                              \
    IdxT m,                                                                                  \
    IdxT n,                                                                                  \
    IdxT k,                                                                                  \
    bool isRowMajor,                                                                         \
    OutT metric_arg);                                                                        \
  template void                                                                              \
  cuvs::distance::distance<DistT, DataT, AccT, OutT, raft::layout_f_contiguous, IdxT>(       \
    raft::resources const& handle,                                                           \
    raft::device_matrix_view<const DataT, IdxT, raft::layout_f_contiguous> const x,          \
    raft::device_matrix_view<const DataT, IdxT, raft::layout_f_contiguous> const y,          \
    raft::device_matrix_view<OutT, IdxT, raft::layout_f_contiguous> dist,                    \
    OutT metric_arg);                                                                        \
  template void                                                                              \
  cuvs::distance::distance<DistT, DataT, AccT, OutT, raft::layout_c_contiguous, IdxT>(       \
    raft::resources const& handle,                                                           \
    raft::device_matrix_view<const DataT, IdxT, raft::layout_c_contiguous> const x,          \
    raft::device_matrix_view<const DataT, IdxT, raft::layout_c_contiguous> const y,          \
    raft::device_matrix_view<OutT, IdxT, raft::layout_c_contiguous> dist,                    \
    OutT metric_arg)

#define instantiate_cuvs_distance_distance_by_algo(DistT)                 \
  instantiate_cuvs_distance_distance(DistT, float, float, float, int);    \
  instantiate_cuvs_distance_distance(DistT, double, double, double, int); \
  instantiate_cuvs_distance_distance(DistT, half, float, float, int)

instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::Canberra);
instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::CorrelationExpanded);
instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::CosineExpanded);
instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::HammingUnexpanded);

instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::HellingerExpanded);
instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::InnerProduct);
instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::JensenShannon);
instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::KLDivergence);

instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::L1);
instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::L2Expanded);
instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::L2SqrtExpanded);
instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::L2SqrtUnexpanded);

instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::L2Unexpanded);
instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::Linf);
instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::LpUnexpanded);
instantiate_cuvs_distance_distance_by_algo(cuvs::distance::DistanceType::RusselRaoExpanded);

instantiate_cuvs_distance_distance(
  cuvs::distance::DistanceType::L2Expanded, float, float, float, int64_t);
instantiate_cuvs_distance_distance(
  cuvs::distance::DistanceType::L2Expanded, double, double, double, int64_t);

instantiate_cuvs_distance_distance(
  cuvs::distance::DistanceType::L2SqrtExpanded, float, float, float, int64_t);
instantiate_cuvs_distance_distance(
  cuvs::distance::DistanceType::L2SqrtExpanded, double, double, double, int64_t);

#undef instantiate_cuvs_distance_distance_by_algo
#undef instantiate_cuvs_distance_distance

#define instantiate_cuvs_distance_distance_extra(DistT, DataT, AccT, OutT, FinalLambda, IdxT) \
  template void cuvs::distance::distance<DistT, DataT, AccT, OutT, FinalLambda, IdxT>(        \
    raft::resources const& handle,                                                            \
    const DataT* x,                                                                           \
    const DataT* y,                                                                           \
    OutT* dist,                                                                               \
    IdxT m,                                                                                   \
    IdxT n,                                                                                   \
    IdxT k,                                                                                   \
    void* workspace,                                                                          \
    size_t worksize,                                                                          \
    FinalLambda fin_op,                                                                       \
    bool isRowMajor,                                                                          \
    DataT metric_arg)

instantiate_cuvs_distance_distance_extra(cuvs::distance::DistanceType::L2Unexpanded,
                                         float,
                                         float,
                                         float,
                                         cuvs::distance::kernels::rbf_fin_op<float>,
                                         int64_t);
instantiate_cuvs_distance_distance_extra(cuvs::distance::DistanceType::L2Unexpanded,
                                         double,
                                         double,
                                         double,
                                         cuvs::distance::kernels::rbf_fin_op<double>,
                                         int64_t);

#undef instantiate_cuvs_distance_distance_extra

#define instantiate_cuvs_distance_getWorkspaceSize(DistT, DataT, AccT, OutT, IdxT)             \
  template size_t cuvs::distance::getWorkspaceSize<DistT, DataT, AccT, OutT, IdxT>(            \
    const DataT* x, const DataT* y, IdxT m, IdxT n, IdxT k);                                   \
  template size_t                                                                              \
  cuvs::distance::getWorkspaceSize<DistT, DataT, AccT, OutT, IdxT, raft::layout_f_contiguous>( \
    raft::device_matrix_view<DataT, IdxT, raft::layout_f_contiguous> const& x,                 \
    raft::device_matrix_view<DataT, IdxT, raft::layout_f_contiguous> const& y);                \
  template size_t                                                                              \
  cuvs::distance::getWorkspaceSize<DistT, DataT, AccT, OutT, IdxT, raft::layout_c_contiguous>( \
    raft::device_matrix_view<DataT, IdxT, raft::layout_c_contiguous> const& x,                 \
    raft::device_matrix_view<DataT, IdxT, raft::layout_c_contiguous> const& y)

#define instantiate_cuvs_distance_getWorkspaceSize_by_algo(DistT)                     \
  instantiate_cuvs_distance_getWorkspaceSize(DistT, float, float, float, int);        \
  instantiate_cuvs_distance_getWorkspaceSize(DistT, double, double, double, int);     \
  instantiate_cuvs_distance_getWorkspaceSize(DistT, half, float, float, int);         \
  instantiate_cuvs_distance_getWorkspaceSize(DistT, float, float, float, int64_t);    \
  instantiate_cuvs_distance_getWorkspaceSize(DistT, double, double, double, int64_t); \
  instantiate_cuvs_distance_getWorkspaceSize(DistT, half, float, float, int64_t)

instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::Canberra);
instantiate_cuvs_distance_getWorkspaceSize_by_algo(
  cuvs::distance::DistanceType::CorrelationExpanded);
instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::CosineExpanded);
instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::HammingUnexpanded);

instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::HellingerExpanded);
instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::InnerProduct);
instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::JensenShannon);
instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::KLDivergence);

instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::L1);
instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::L2Expanded);
instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::L2SqrtExpanded);
instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::L2SqrtUnexpanded);

instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::L2Unexpanded);
instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::Linf);
instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::LpUnexpanded);
instantiate_cuvs_distance_getWorkspaceSize_by_algo(cuvs::distance::DistanceType::RusselRaoExpanded);

#undef instantiate_cuvs_distance_getWorkspaceSize_by_algo
#undef instantiate_cuvs_distance_getWorkspaceSize

#define instantiate_cuvs_distance_pairwise_distance(DataT, IdxT, DistT)                 \
  template void cuvs::distance::pairwise_distance(raft::resources const& handle,        \
                                                  const DataT* x,                       \
                                                  const DataT* y,                       \
                                                  DistT* dist,                          \
                                                  IdxT m,                               \
                                                  IdxT n,                               \
                                                  IdxT k,                               \
                                                  rmm::device_uvector<char>& workspace, \
                                                  cuvs::distance::DistanceType metric,  \
                                                  bool isRowMajor,                      \
                                                  DistT metric_arg)

instantiate_cuvs_distance_pairwise_distance(float, int, float);
instantiate_cuvs_distance_pairwise_distance(double, int, double);
instantiate_cuvs_distance_pairwise_distance(half, int, float);

#undef instantiate_cuvs_distance_pairwise_distance

#define instantiate_cuvs_distance_pairwise_distance(DataT, IdxT, DistT)                \
  template void cuvs::distance::pairwise_distance(raft::resources const& handle,       \
                                                  const DataT* x,                      \
                                                  const DataT* y,                      \
                                                  DistT* dist,                         \
                                                  IdxT m,                              \
                                                  IdxT n,                              \
                                                  IdxT k,                              \
                                                  cuvs::distance::DistanceType metric, \
                                                  bool isRowMajor,                     \
                                                  DistT metric_arg)

instantiate_cuvs_distance_pairwise_distance(float, int, float);
instantiate_cuvs_distance_pairwise_distance(double, int, double);
instantiate_cuvs_distance_pairwise_distance(half, int, float);

#undef instantiate_cuvs_distance_pairwise_distance

#define instantiate_cuvs_distance_pairwise_distance(DataT, layout, IdxT, DistT) \
  template void cuvs::distance::pairwise_distance(                              \
    raft::resources const& handle,                                              \
    raft::device_matrix_view<const DataT, IdxT, layout> const x,                \
    raft::device_matrix_view<const DataT, IdxT, layout> const y,                \
    raft::device_matrix_view<DistT, IdxT, layout> dist,                         \
    cuvs::distance::DistanceType metric,                                        \
    DistT metric_arg)

instantiate_cuvs_distance_pairwise_distance(float, raft::layout_c_contiguous, int, float);
instantiate_cuvs_distance_pairwise_distance(float, raft::layout_f_contiguous, int, float);
instantiate_cuvs_distance_pairwise_distance(double, raft::layout_c_contiguous, int, double);
instantiate_cuvs_distance_pairwise_distance(double, raft::layout_f_contiguous, int, double);
instantiate_cuvs_distance_pairwise_distance(half, raft::layout_c_contiguous, int, float);
instantiate_cuvs_distance_pairwise_distance(half, raft::layout_f_contiguous, int, float);

#undef instantiate_cuvs_distance_pairwise_distance

#include "../core/detail/shared_primitives.hpp"
#include "detail/kernels/distance_misc_kernels.hpp"
#include "detail/kernels/rbf_fin_op.cuh"
#include <cstddef>
#include <cstdint>
#include <cuvs/distance/distance.hpp>
#include <cuvs/distance/grammian.hpp>
#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/detail/cublas_wrappers.hpp>
#include <raft/linalg/gemm.cuh>
#include <rmm/device_uvector.hpp>
#include <type_traits>

namespace cuvs::distance::kernels {

template <typename math_t>
void GramMatrixBase<math_t>::operator()(raft::resources const& handle,
                                        dense_input_matrix_view_t<math_t> x1,
                                        dense_input_matrix_view_t<math_t> x2,
                                        dense_output_matrix_view_t<math_t> out,
                                        math_t* norm_x1,
                                        math_t* norm_x2)
{
  evaluate(handle, x1, x2, out, norm_x1, norm_x2);
}

template <typename math_t>
void GramMatrixBase<math_t>::operator()(raft::resources const& handle,
                                        csr_input_matrix_view_t<math_t> x1,
                                        dense_input_matrix_view_t<math_t> x2,
                                        dense_output_matrix_view_t<math_t> out,
                                        math_t* norm_x1,
                                        math_t* norm_x2)
{
  evaluate(handle, x1, x2, out, norm_x1, norm_x2);
}

template <typename math_t>
void GramMatrixBase<math_t>::operator()(raft::resources const& handle,
                                        csr_input_matrix_view_t<math_t> x1,
                                        csr_input_matrix_view_t<math_t> x2,
                                        dense_output_matrix_view_t<math_t> out,
                                        math_t* norm_x1,
                                        math_t* norm_x2)
{
  evaluate(handle, x1, x2, out, norm_x1, norm_x2);
}

template <typename math_t>
void GramMatrixBase<math_t>::evaluate(raft::resources const& handle,
                                      dense_input_matrix_view_t<math_t> x1,
                                      dense_input_matrix_view_t<math_t> x2,
                                      dense_output_matrix_view_t<math_t> out,
                                      math_t* norm_x1,
                                      math_t* norm_x2)
{
  linear(handle, x1, x2, out);
}

template <typename math_t>
void GramMatrixBase<math_t>::evaluate(raft::resources const& handle,
                                      csr_input_matrix_view_t<math_t> x1,
                                      dense_input_matrix_view_t<math_t> x2,
                                      dense_output_matrix_view_t<math_t> out,
                                      math_t* norm_x1,
                                      math_t* norm_x2)
{
  linear(handle, x1, x2, out);
}

template <typename math_t>
void GramMatrixBase<math_t>::evaluate(raft::resources const& handle,
                                      csr_input_matrix_view_t<math_t> x1,
                                      csr_input_matrix_view_t<math_t> x2,
                                      dense_output_matrix_view_t<math_t> out,
                                      math_t* norm_x1,
                                      math_t* norm_x2)
{
  linear(handle, x1, x2, out);
}

template <typename math_t>
[[deprecated]] void GramMatrixBase<math_t>::evaluate(const math_t* x1,
                                                     int n1,
                                                     int n_cols,
                                                     const math_t* x2,
                                                     int n2,
                                                     math_t* out,
                                                     bool is_row_major,
                                                     cudaStream_t stream,
                                                     int ld1,
                                                     int ld2,
                                                     int ld_out)
{
  linear(x1, n1, n_cols, x2, n2, out, is_row_major, stream, ld1, ld2, ld_out);
}

template <typename math_t>
[[deprecated]] void GramMatrixBase<math_t>::operator()(const math_t* x1,
                                                       int n1,
                                                       int n_cols,
                                                       const math_t* x2,
                                                       int n2,
                                                       math_t* out,
                                                       bool is_row_major,
                                                       cudaStream_t stream,
                                                       int ld1,
                                                       int ld2,
                                                       int ld_out)
{
  ASSERT(legacy_interface, "Legacy interface can only be used with legacy ctor.");
  if (ld1 <= 0) { ld1 = is_row_major ? n_cols : n1; }
  if (ld2 <= 0) { ld2 = is_row_major ? n_cols : n2; }
  if (ld_out <= 0) { ld_out = is_row_major ? n2 : n1; }
  evaluate(x1, n1, n_cols, x2, n2, out, is_row_major, stream, ld1, ld2, ld_out);
}

template <typename math_t>
[[deprecated]] void GramMatrixBase<math_t>::linear(const math_t* x1,
                                                   int n1,
                                                   int n_cols,
                                                   const math_t* x2,
                                                   int n2,
                                                   math_t* out,
                                                   bool is_row_major,
                                                   cudaStream_t stream,
                                                   int ld1,
                                                   int ld2,
                                                   int ld_out)
{
  math_t alpha = 1.0;
  math_t beta  = 0.0;
  if (is_row_major) {
    RAFT_CUBLAS_TRY(raft::linalg::detail::cublasgemm(cublas_handle,
                                                     CUBLAS_OP_T,
                                                     CUBLAS_OP_N,
                                                     n2,
                                                     n1,
                                                     n_cols,
                                                     &alpha,
                                                     x2,
                                                     ld2,
                                                     x1,
                                                     ld1,
                                                     &beta,
                                                     out,
                                                     ld_out,
                                                     stream));
  } else {
    RAFT_CUBLAS_TRY(raft::linalg::detail::cublasgemm(cublas_handle,
                                                     CUBLAS_OP_N,
                                                     CUBLAS_OP_T,
                                                     n1,
                                                     n2,
                                                     n_cols,
                                                     &alpha,
                                                     x1,
                                                     ld1,
                                                     x2,
                                                     ld2,
                                                     &beta,
                                                     out,
                                                     ld_out,
                                                     stream));
  }
}

template <typename math_t>
bool GramMatrixBase<math_t>::get_is_row_major(dense_output_matrix_view_t<math_t> matrix)
{
  return (matrix.stride(1) == 1);
}

template <typename math_t>
bool GramMatrixBase<math_t>::get_is_row_major(dense_input_matrix_view_t<math_t> matrix)
{
  return (matrix.stride(1) == 1);
}

template <typename math_t>
bool GramMatrixBase<math_t>::get_is_col_major(dense_output_matrix_view_t<math_t> matrix)
{
  return (matrix.stride(0) == 1);
}

template <typename math_t>
bool GramMatrixBase<math_t>::get_is_col_major(dense_input_matrix_view_t<math_t> matrix)
{
  return (matrix.stride(0) == 1);
}

template <typename math_t>
void GramMatrixBase<math_t>::linear(raft::resources const& handle,
                                    dense_input_matrix_view_t<math_t> x1,
                                    dense_input_matrix_view_t<math_t> x2,
                                    dense_output_matrix_view_t<math_t> out)
{
  bool is_row_major = get_is_row_major(x1) && get_is_row_major(x2) && get_is_row_major(out);
  bool is_col_major = get_is_col_major(x1) && get_is_col_major(x2) && get_is_col_major(out);
  ASSERT(is_row_major || is_col_major,
         "GramMatrix leading dimensions for x1, x2 and out do not match");

  int n1     = out.extent(0);
  int n2     = out.extent(1);
  int n_cols = x1.extent(1);
  ASSERT(x1.extent(0) == n1, "GramMatrix input matrix dimensions for x1 and out do not match");
  ASSERT(x2.extent(0) == n2, "GramMatrix input matrix dimensions for x2 and out do not match");
  ASSERT(x2.extent(1) == n_cols, "GramMatrix input matrix dimensions for x1 and x2 do not match");

  int ld1    = is_row_major ? x1.stride(0) : x1.stride(1);
  int ld2    = is_row_major ? x2.stride(0) : x2.stride(1);
  int ld_out = is_row_major ? out.stride(0) : out.stride(1);

  math_t alpha = 1.0;
  math_t beta  = 0.0;
  if (is_row_major) {
    raft::linalg::gemm(handle,
                       true,
                       false,
                       n2,
                       n1,
                       n_cols,
                       &alpha,
                       x2.data_handle(),
                       ld2,
                       x1.data_handle(),
                       ld1,
                       &beta,
                       out.data_handle(),
                       ld_out,
                       raft::resource::get_cuda_stream(handle).get());
  } else {
    raft::linalg::gemm(handle,
                       false,
                       true,
                       n1,
                       n2,
                       n_cols,
                       &alpha,
                       x1.data_handle(),
                       ld1,
                       x2.data_handle(),
                       ld2,
                       &beta,
                       out.data_handle(),
                       ld_out,
                       raft::resource::get_cuda_stream(handle).get());
  }
}

template <typename math_t>
void GramMatrixBase<math_t>::linear(raft::resources const& handle,
                                    csr_input_matrix_view_t<math_t> x1,
                                    dense_input_matrix_view_t<math_t> x2,
                                    dense_output_matrix_view_t<math_t> out)
{
  bool is_row_major = get_is_row_major(x2) && get_is_row_major(out);
  bool is_col_major = get_is_col_major(x2) && get_is_col_major(out);
  ASSERT(is_row_major || is_col_major, "GramMatrix leading dimensions for x2 and out do not match");

  auto x1_structure = x1.structure_view();
  ASSERT(x1_structure.get_n_rows() == out.extent(0),
         "GramMatrix input matrix dimensions for x1 and out do not match");
  ASSERT(x2.extent(0) == out.extent(1),
         "GramMatrix input matrix dimensions for x2 and out do not match");
  ASSERT(x2.extent(1) == x1_structure.get_n_cols(),
         "GramMatrix input matrix dimensions for x1 and x2 do not match");

  detail::csr_dense_spmm<math_t>(handle, x1, x2, out);
}

template <typename math_t>
void GramMatrixBase<math_t>::linear(raft::resources const& handle,
                                    csr_input_matrix_view_t<math_t> x1,
                                    csr_input_matrix_view_t<math_t> x2,
                                    dense_output_matrix_view_t<math_t> out)
{
  bool is_row_major_nopad = get_is_row_major(out) && out.stride(0) == out.extent(1);
  bool is_col_major_nopad = get_is_col_major(out) && out.stride(1) == out.extent(0);

  ASSERT(is_row_major_nopad || is_col_major_nopad,
         "Sparse linear Kernel distance does not support ld_out parameter");

  if (is_col_major_nopad) {
    auto out_row_major = raft::make_device_matrix_view<math_t, int, raft::row_major>(
      out.data_handle(), out.extent(1), out.extent(0));

    cuvs::distance::pairwise_distance(
      handle, x2, x1, out_row_major, cuvs::distance::DistanceType::InnerProduct, 0.0);
  } else {
    auto out_row_major = raft::make_device_matrix_view<math_t, int, raft::row_major>(
      out.data_handle(), out.extent(0), out.extent(1));
    cuvs::distance::pairwise_distance(
      handle, x1, x2, out_row_major, cuvs::distance::DistanceType::InnerProduct, 0.0);
  }
}

template class GramMatrixBase<float>;
template class GramMatrixBase<double>;

};  // namespace cuvs::distance::kernels

namespace cuvs::distance::kernels {

template <typename math_t>
GramMatrixBase<math_t>* KernelFactory<math_t>::create(KernelParams params)
{
  GramMatrixBase<math_t>* res;
  // KernelParams is not templated, we convert the parameters to math_t here:
  math_t coef0 = params.coef0;
  math_t gamma = params.gamma;
  switch (params.kernel) {
    case LINEAR: res = new GramMatrixBase<math_t>(); break;
    case POLYNOMIAL: res = new PolynomialKernel<math_t, int>(params.degree, gamma, coef0); break;
    case TANH: res = new TanhKernel<math_t>(gamma, coef0); break;
    case RBF: res = new RBFKernel<math_t>(gamma); break;
    default: throw raft::exception("Kernel not implemented");
  }
  return res;
}

template <typename math_t>
[[deprecated]] GramMatrixBase<math_t>* KernelFactory<math_t>::create(KernelParams params,
                                                                     cublasHandle_t handle)
{
  GramMatrixBase<math_t>* res;
  // KernelParams is not templated, we convert the parameters to math_t here:
  math_t coef0 = params.coef0;
  math_t gamma = params.gamma;
  switch (params.kernel) {
    case LINEAR: res = new GramMatrixBase<math_t>(handle); break;
    case POLYNOMIAL:
      res = new PolynomialKernel<math_t, int>(params.degree, gamma, coef0, handle);
      break;
    case TANH: res = new TanhKernel<math_t>(gamma, coef0, handle); break;
    case RBF: res = new RBFKernel<math_t>(gamma, handle); break;
    default: throw raft::exception("Kernel not implemented");
  }
  return res;
}

template class KernelFactory<float>;
template class KernelFactory<double>;

};  // end namespace cuvs::distance::kernels

namespace cuvs::distance::kernels {

template <typename math_t, typename exp_t>
void PolynomialKernel<math_t, exp_t>::applyKernel(
  math_t* inout, int ld, int rows, int cols, bool is_row_major, cudaStream_t stream)
{
  detail::apply_polynomial_kernel<math_t>(
    inout, ld, rows, cols, static_cast<int>(exponent), gain, offset, is_row_major, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename math_t, typename exp_t>
void PolynomialKernel<math_t, exp_t>::evaluate(raft::resources const& handle,
                                               dense_input_matrix_view_t<math_t> x1,
                                               dense_input_matrix_view_t<math_t> x2,
                                               dense_output_matrix_view_t<math_t> out,
                                               math_t* norm_x1,
                                               math_t* norm_x2)
{
  bool is_row_major = GramMatrixBase<math_t>::get_is_row_major(out);
  int ld_out        = is_row_major ? out.stride(0) : out.stride(1);
  GramMatrixBase<math_t>::linear(handle, x1, x2, out);
  applyKernel(out.data_handle(),
              ld_out,
              out.extent(0),
              out.extent(1),
              is_row_major,
              raft::resource::get_cuda_stream(handle).get());
}

template <typename math_t, typename exp_t>
void PolynomialKernel<math_t, exp_t>::evaluate(raft::resources const& handle,
                                               csr_input_matrix_view_t<math_t> x1,
                                               dense_input_matrix_view_t<math_t> x2,
                                               dense_output_matrix_view_t<math_t> out,
                                               math_t* norm_x1,
                                               math_t* norm_x2)
{
  bool is_row_major = GramMatrixBase<math_t>::get_is_row_major(out);
  int ld_out        = is_row_major ? out.stride(0) : out.stride(1);
  GramMatrixBase<math_t>::linear(handle, x1, x2, out);
  applyKernel(out.data_handle(),
              ld_out,
              out.extent(0),
              out.extent(1),
              is_row_major,
              raft::resource::get_cuda_stream(handle).get());
}

template <typename math_t, typename exp_t>
void PolynomialKernel<math_t, exp_t>::evaluate(raft::resources const& handle,
                                               csr_input_matrix_view_t<math_t> x1,
                                               csr_input_matrix_view_t<math_t> x2,
                                               dense_output_matrix_view_t<math_t> out,
                                               math_t* norm_x1,
                                               math_t* norm_x2)
{
  bool is_row_major = GramMatrixBase<math_t>::get_is_row_major(out);
  int ld_out        = is_row_major ? out.stride(0) : out.stride(1);
  GramMatrixBase<math_t>::linear(handle, x1, x2, out);
  applyKernel(out.data_handle(),
              ld_out,
              out.extent(0),
              out.extent(1),
              is_row_major,
              raft::resource::get_cuda_stream(handle).get());
}

template <typename math_t, typename exp_t>
[[deprecated]] void PolynomialKernel<math_t, exp_t>::evaluate(const math_t* x1,
                                                              int n1,
                                                              int n_cols,
                                                              const math_t* x2,
                                                              int n2,
                                                              math_t* out,
                                                              bool is_row_major,
                                                              cudaStream_t stream,
                                                              int ld1,
                                                              int ld2,
                                                              int ld_out)
{
  ASSERT(GramMatrixBase<math_t>::legacy_interface,
         "Legacy interface can only be used with legacy ctor.");
  GramMatrixBase<math_t>::linear(
    x1, n1, n_cols, x2, n2, out, is_row_major, stream, ld1, ld2, ld_out);
  applyKernel(out, ld_out, n1, n2, is_row_major, stream);
}

template <typename math_t>
void TanhKernel<math_t>::applyKernel(
  math_t* inout, int ld, int rows, int cols, bool is_row_major, cudaStream_t stream)
{
  detail::apply_tanh_kernel<math_t>(inout, ld, rows, cols, gain, offset, is_row_major, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename math_t>
void TanhKernel<math_t>::evaluate(raft::resources const& handle,
                                  dense_input_matrix_view_t<math_t> x1,
                                  dense_input_matrix_view_t<math_t> x2,
                                  dense_output_matrix_view_t<math_t> out,
                                  math_t* norm_x1,
                                  math_t* norm_x2)
{
  bool is_row_major = GramMatrixBase<math_t>::get_is_row_major(out);
  int ld_out        = is_row_major ? out.stride(0) : out.stride(1);
  GramMatrixBase<math_t>::linear(handle, x1, x2, out);
  applyKernel(out.data_handle(),
              ld_out,
              out.extent(0),
              out.extent(1),
              is_row_major,
              raft::resource::get_cuda_stream(handle).get());
}

template <typename math_t>
void TanhKernel<math_t>::evaluate(raft::resources const& handle,
                                  csr_input_matrix_view_t<math_t> x1,
                                  dense_input_matrix_view_t<math_t> x2,
                                  dense_output_matrix_view_t<math_t> out,
                                  math_t* norm_x1,
                                  math_t* norm_x2)
{
  bool is_row_major = GramMatrixBase<math_t>::get_is_row_major(out);
  int ld_out        = is_row_major ? out.stride(0) : out.stride(1);
  GramMatrixBase<math_t>::linear(handle, x1, x2, out);
  applyKernel(out.data_handle(),
              ld_out,
              out.extent(0),
              out.extent(1),
              is_row_major,
              raft::resource::get_cuda_stream(handle).get());
}

template <typename math_t>
void TanhKernel<math_t>::evaluate(raft::resources const& handle,
                                  csr_input_matrix_view_t<math_t> x1,
                                  csr_input_matrix_view_t<math_t> x2,
                                  dense_output_matrix_view_t<math_t> out,
                                  math_t* norm_x1,
                                  math_t* norm_x2)
{
  bool is_row_major = GramMatrixBase<math_t>::get_is_row_major(out);
  int ld_out        = is_row_major ? out.stride(0) : out.stride(1);
  GramMatrixBase<math_t>::linear(handle, x1, x2, out);
  applyKernel(out.data_handle(),
              ld_out,
              out.extent(0),
              out.extent(1),
              is_row_major,
              raft::resource::get_cuda_stream(handle).get());
}

template <typename math_t>
[[deprecated]] void TanhKernel<math_t>::evaluate(const math_t* x1,
                                                 int n1,
                                                 int n_cols,
                                                 const math_t* x2,
                                                 int n2,
                                                 math_t* out,
                                                 bool is_row_major,
                                                 cudaStream_t stream,
                                                 int ld1,
                                                 int ld2,
                                                 int ld_out)
{
  ASSERT(GramMatrixBase<math_t>::legacy_interface,
         "Legacy interface can only be used with legacy ctor.");
  GramMatrixBase<math_t>::linear(
    x1, n1, n_cols, x2, n2, out, is_row_major, stream, ld1, ld2, ld_out);
  applyKernel(out, ld_out, n1, n2, is_row_major, stream);
}

template <typename math_t>
void RBFKernel<math_t>::applyKernel(math_t* inout,
                                    int ld,
                                    int rows,
                                    int cols,
                                    math_t* norm_x1,
                                    math_t* norm_x2,
                                    bool is_row_major,
                                    cudaStream_t stream)
{
  detail::apply_rbf_kernel_expanded<math_t>(
    inout, ld, rows, cols, norm_x1, norm_x2, gain, is_row_major, stream);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename math_t>
void RBFKernel<math_t>::matrixRowNormL2(raft::resources const& handle,
                                        dense_input_matrix_view_t<math_t> matrix,
                                        math_t* target)
{
  bool is_row_major = GramMatrixBase<math_t>::get_is_row_major(matrix);
  int minor         = is_row_major ? matrix.extent(1) : matrix.extent(0);
  int ld            = is_row_major ? matrix.stride(0) : matrix.stride(1);
  ASSERT(ld == minor, "RBF Kernel lazy rowNorm compute does not support ld parameter");
  auto n_rows = matrix.extent(0);
  auto n_cols = matrix.extent(1);
  if (is_row_major) {
    cuvs::core::detail::row_l2_norm(handle,
                                    matrix.data_handle(),
                                    target,
                                    static_cast<int64_t>(n_rows),
                                    static_cast<int64_t>(n_cols),
                                    false);
  } else {
    cuvs::distance::detail::col_major_row_reduce<math_t, math_t>(
      matrix.data_handle(),
      target,
      static_cast<int64_t>(n_rows),
      static_cast<int64_t>(n_cols),
      true,
      false,
      raft::resource::get_cuda_stream(handle).get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

template <typename math_t>
void RBFKernel<math_t>::matrixRowNormL2(raft::resources const& handle,
                                        csr_input_matrix_view_t<math_t> matrix,
                                        math_t* target)
{
  auto matrix_structure = matrix.structure_view();
  detail::csr_row_l2_norm<math_t>(handle,
                                  matrix_structure.get_indptr().data(),
                                  matrix.get_elements().data(),
                                  matrix_structure.get_nnz(),
                                  matrix_structure.get_n_rows(),
                                  target);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename math_t>
void RBFKernel<math_t>::evaluate(raft::resources const& handle,
                                 dense_input_matrix_view_t<math_t> x1,
                                 dense_input_matrix_view_t<math_t> x2,
                                 dense_output_matrix_view_t<math_t> out,
                                 math_t* norm_x1,
                                 math_t* norm_x2)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  rmm::device_uvector<math_t> tmp_norm_x1(0, stream);
  rmm::device_uvector<math_t> tmp_norm_x2(0, stream);
  if (norm_x1 == nullptr) {
    tmp_norm_x1.reserve(x1.extent(0), stream);
    norm_x1 = tmp_norm_x1.data();
    matrixRowNormL2(handle, x1, norm_x1);
  }
  if (norm_x2 == nullptr) {
    tmp_norm_x2.reserve(x2.extent(0), stream);
    norm_x2 = tmp_norm_x2.data();
    matrixRowNormL2(handle, x2, norm_x2);
  }

  bool is_row_major = GramMatrixBase<math_t>::get_is_row_major(out);
  int ld_out        = is_row_major ? out.stride(0) : out.stride(1);
  GramMatrixBase<math_t>::linear(handle, x1, x2, out);
  applyKernel(out.data_handle(),
              ld_out,
              out.extent(0),
              out.extent(1),
              norm_x1,
              norm_x2,
              is_row_major,
              stream);
}

template <typename math_t>
void RBFKernel<math_t>::evaluate(raft::resources const& handle,
                                 csr_input_matrix_view_t<math_t> x1,
                                 dense_input_matrix_view_t<math_t> x2,
                                 dense_output_matrix_view_t<math_t> out,
                                 math_t* norm_x1,
                                 math_t* norm_x2)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  rmm::device_uvector<math_t> tmp_norm_x1(0, stream);
  rmm::device_uvector<math_t> tmp_norm_x2(0, stream);
  if (norm_x1 == nullptr) {
    tmp_norm_x1.reserve(x1.structure_view().get_n_rows(), stream);
    norm_x1 = tmp_norm_x1.data();
    matrixRowNormL2(handle, x1, norm_x1);
  }
  if (norm_x2 == nullptr) {
    tmp_norm_x2.reserve(x2.extent(0), stream);
    norm_x2 = tmp_norm_x2.data();
    matrixRowNormL2(handle, x2, norm_x2);
  }

  bool is_row_major = GramMatrixBase<math_t>::get_is_row_major(out);
  int ld_out        = is_row_major ? out.stride(0) : out.stride(1);
  GramMatrixBase<math_t>::linear(handle, x1, x2, out);
  applyKernel(out.data_handle(),
              ld_out,
              out.extent(0),
              out.extent(1),
              norm_x1,
              norm_x2,
              is_row_major,
              stream);
}

template <typename math_t>
void RBFKernel<math_t>::evaluate(raft::resources const& handle,
                                 csr_input_matrix_view_t<math_t> x1,
                                 csr_input_matrix_view_t<math_t> x2,
                                 dense_output_matrix_view_t<math_t> out,
                                 math_t* norm_x1,
                                 math_t* norm_x2)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  rmm::device_uvector<math_t> tmp_norm_x1(0, stream);
  rmm::device_uvector<math_t> tmp_norm_x2(0, stream);
  if (norm_x1 == nullptr) {
    tmp_norm_x1.reserve(x1.structure_view().get_n_rows(), stream);
    norm_x1 = tmp_norm_x1.data();
    matrixRowNormL2(handle, x1, norm_x1);
  }
  if (norm_x2 == nullptr) {
    tmp_norm_x2.reserve(x2.structure_view().get_n_rows(), stream);
    norm_x2 = tmp_norm_x2.data();
    matrixRowNormL2(handle, x2, norm_x2);
  }

  bool is_row_major = GramMatrixBase<math_t>::get_is_row_major(out);
  int ld_out        = is_row_major ? out.stride(0) : out.stride(1);
  GramMatrixBase<math_t>::linear(handle, x1, x2, out);
  applyKernel(out.data_handle(),
              ld_out,
              out.extent(0),
              out.extent(1),
              norm_x1,
              norm_x2,
              is_row_major,
              stream);
}

template <typename math_t>
[[deprecated]] void RBFKernel<math_t>::evaluate(const math_t* x1,
                                                int n1,
                                                int n_cols,
                                                const math_t* x2,
                                                int n2,
                                                math_t* out,
                                                bool is_row_major,
                                                cudaStream_t stream,
                                                int ld1,
                                                int ld2,
                                                int ld_out)
{
  ASSERT(GramMatrixBase<math_t>::legacy_interface,
         "Legacy interface can only be used with legacy ctor.");
  int minor1    = is_row_major ? n_cols : n1;
  int minor2    = is_row_major ? n_cols : n2;
  int minor_out = is_row_major ? n2 : n1;
  ASSERT(ld1 == minor1, "RBF Kernel distance does not support ld1 parameter");
  ASSERT(ld2 == minor2, "RBF Kernel distance does not support ld2 parameter");
  ASSERT(ld_out == minor_out, "RBF Kernel distance does not support ld_out parameter");

  math_t gain   = this->gain;
  using index_t = int64_t;

  rbf_fin_op fin_op{gain};

  raft::resources handle;
  raft::resource::set_cuda_stream(handle, stream);

  cuvs::distance::distance<cuvs::distance::DistanceType::L2Unexpanded,
                           math_t,
                           math_t,
                           math_t,
                           decltype(fin_op),
                           index_t>(handle,
                                    const_cast<math_t*>(x1),
                                    const_cast<math_t*>(x2),
                                    out,
                                    n1,
                                    n2,
                                    n_cols,
                                    nullptr,
                                    0,
                                    fin_op,
                                    is_row_major);
}

template class PolynomialKernel<float, int>;
template class PolynomialKernel<double, int>;
template class TanhKernel<float>;
template class TanhKernel<double>;
template class RBFKernel<float>;
template class RBFKernel<double>;

};  // namespace cuvs::distance::kernels

#include "kde_kernels.hpp"
#include "sparse_distance_kernels.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuvs/distance/distance.hpp>
#include <cuvs/distance/kde.hpp>
#include <limits>
#include <optional>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rmm/device_uvector.hpp>
#include <stdexcept>

namespace cuvs::distance {

namespace {

static_assert(static_cast<int>(DensityKernelType::Gaussian) == 0);
static_assert(static_cast<int>(DensityKernelType::Tophat) == 1);
static_assert(static_cast<int>(DensityKernelType::Epanechnikov) == 2);
static_assert(static_cast<int>(DensityKernelType::Exponential) == 3);
static_assert(static_cast<int>(DensityKernelType::Linear) == 4);
static_assert(static_cast<int>(DensityKernelType::Cosine) == 5);

template <typename T>
T logVn(int n)
{
  return T(0.5) * n * std::log(T(M_PI)) - std::lgamma(T(0.5) * n + T(1));
}

template <typename T>
T logSn(int n)
{
  return std::log(T(2) * T(M_PI)) + logVn<T>(n - 1);
}

template <typename T>
T norm_factor(DensityKernelType kernel, T h, int d)
{
  T factor;
  switch (kernel) {
    case DensityKernelType::Gaussian: factor = T(0.5) * d * std::log(T(2) * T(M_PI)); break;
    case DensityKernelType::Tophat: factor = logVn<T>(d); break;
    case DensityKernelType::Epanechnikov: factor = logVn<T>(d) + std::log(T(2) / T(d + 2)); break;
    case DensityKernelType::Exponential: factor = logSn<T>(d - 1) + std::lgamma(T(d)); break;
    case DensityKernelType::Linear: factor = logVn<T>(d) - std::log(T(d + 1)); break;
    case DensityKernelType::Cosine: {
      const T two_over_pi    = T(2) / T(M_PI);
      const T two_over_pi_sq = two_over_pi * two_over_pi;
      T I_prev               = two_over_pi;
      T I_curr               = two_over_pi - two_over_pi_sq;
      const int n            = d - 1;
      if (n == 0) {
        factor = std::log(I_prev) + logSn<T>(d - 1);
      } else {
        for (int j = 2; j <= n; ++j) {
          T I_next = two_over_pi - T(j) * T(j - 1) * two_over_pi_sq * I_prev;
          I_prev   = I_curr;
          I_curr   = I_next;
        }
        factor = std::log(I_curr) + logSn<T>(d - 1);
      }
    } break;
    default: throw std::invalid_argument("Unsupported kernel type");
  }
  return factor + d * std::log(h);
}

template <typename T>
int cell_tile_for_metric(DistanceType metric)
{
  int n_acc = 1;
  switch (metric) {
    case DistanceType::L2SqrtUnexpanded:
    case DistanceType::L2Expanded:
    case DistanceType::L1:
    case DistanceType::Linf:
    case DistanceType::LpUnexpanded:
    case DistanceType::Canberra:
    case DistanceType::HellingerExpanded:
    case DistanceType::JensenShannon:
    case DistanceType::HammingUnexpanded:
    case DistanceType::KLDivergence:
    case DistanceType::RusselRaoExpanded: n_acc = 1; break;
    case DistanceType::CosineExpanded: n_acc = 3; break;
    case DistanceType::CorrelationExpanded: n_acc = 5; break;
    default: throw std::invalid_argument("Unsupported distance metric for KDE");
  }
  constexpr int acc_regs = sizeof(T) / 4;
  const int raw_tile     = 128 / (n_acc * acc_regs);
  const int max_tile     = (metric == DistanceType::LpUnexpanded) ? 32 : 64;
  return raw_tile >= max_tile ? max_tile
         : raw_tile >= 32     ? 32
         : raw_tile >= 16     ? 16
         : raw_tile >= 8      ? 8
                              : 4;
}

template <typename T>
void kde_host(raft::resources const& handle,
              raft::device_matrix_view<const T, std::int64_t, raft::layout_c_contiguous> query,
              raft::device_matrix_view<const T, std::int64_t, raft::layout_c_contiguous> train,
              std::optional<raft::device_vector_view<const T, std::int64_t>> weights,
              raft::device_vector_view<T, std::int64_t> output,
              T bandwidth,
              T sum_weights,
              DensityKernelType kernel,
              DistanceType metric,
              T metric_arg)
{
  RAFT_EXPECTS(query.extent(0) <= std::numeric_limits<int>::max() &&
                 train.extent(0) <= std::numeric_limits<int>::max() &&
                 query.extent(1) <= std::numeric_limits<int>::max(),
               "n_query, n_train, and n_features must fit in int32");
  const int n_query = static_cast<int>(query.extent(0));
  const int n_train = static_cast<int>(train.extent(0));
  const int d       = static_cast<int>(query.extent(1));

  RAFT_EXPECTS(n_query > 0, "n_query must be > 0");
  RAFT_EXPECTS(n_train > 0, "n_train must be > 0");
  RAFT_EXPECTS(d > 0, "n_features must be > 0");
  RAFT_EXPECTS(bandwidth > T(0), "bandwidth must be > 0");

  const T* query_ptr   = query.data_handle();
  const T* train_ptr   = train.data_handle();
  const T* weights_ptr = weights.has_value() ? weights->data_handle() : nullptr;
  T* output_ptr        = output.data_handle();

  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  const T log_norm    = std::log(sum_weights) + norm_factor<T>(kernel, bandwidth, d);

  const int feat_tile      = std::min(64, d);
  const int threads        = (sizeof(T) == 4) ? 512 : 256;
  const int n_query_blocks = (n_query + threads - 1) / threads;
  const int cell_tile      = cell_tile_for_metric<T>(metric);
  const std::size_t smem   = static_cast<std::size_t>(feat_tile) * cell_tile * sizeof(T);

  int dev = 0, sm_count = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev));
  const int target_blocks   = sm_count * 4;
  int n_train_blocks        = std::max(1, target_blocks / n_query_blocks);
  const int min_train_chunk = cell_tile * 4;
  n_train_blocks            = std::min(n_train_blocks, std::max(1, n_train / min_train_chunk));

  const int kernel_code = static_cast<int>(kernel);
  if (n_train_blocks <= 1) {
    RAFT_CUDA_TRY(detail::launch_kde_tiled<T>(metric,
                                              query_ptr,
                                              train_ptr,
                                              weights_ptr,
                                              output_ptr,
                                              static_cast<T*>(nullptr),
                                              n_query,
                                              n_train,
                                              d,
                                              bandwidth,
                                              kernel_code,
                                              metric_arg,
                                              log_norm,
                                              n_train,
                                              feat_tile,
                                              n_query_blocks,
                                              1,
                                              threads,
                                              smem,
                                              stream));
  } else {
    int train_chunk = (n_train + n_train_blocks - 1) / n_train_blocks;
    train_chunk     = ((train_chunk + cell_tile - 1) / cell_tile) * cell_tile;
    n_train_blocks  = (n_train + train_chunk - 1) / train_chunk;

    const std::size_t buf_elems = static_cast<std::size_t>(n_query) * n_train_blocks;
    rmm::device_uvector<T> partial_max(buf_elems, stream);
    rmm::device_uvector<T> partial_sum(buf_elems, stream);

    RAFT_CUDA_TRY(detail::launch_kde_tiled<T>(metric,
                                              query_ptr,
                                              train_ptr,
                                              weights_ptr,
                                              partial_max.data(),
                                              partial_sum.data(),
                                              n_query,
                                              n_train,
                                              d,
                                              bandwidth,
                                              kernel_code,
                                              metric_arg,
                                              log_norm,
                                              train_chunk,
                                              feat_tile,
                                              n_query_blocks,
                                              n_train_blocks,
                                              threads,
                                              smem,
                                              stream));
    RAFT_CUDA_TRY(detail::launch_kde_reduce<T>(partial_max.data(),
                                               partial_sum.data(),
                                               output_ptr,
                                               n_query,
                                               n_train_blocks,
                                               log_norm,
                                               n_query_blocks,
                                               threads,
                                               stream));
  }
}

}  // namespace

void kde(raft::resources const& handle,
         raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> query,
         raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> train,
         std::optional<raft::device_vector_view<const float, std::int64_t>> weights,
         raft::device_vector_view<float, std::int64_t> output,
         float bandwidth,
         float sum_weights,
         DensityKernelType kernel,
         DistanceType metric,
         float metric_arg)
{
  kde_host<float>(
    handle, query, train, weights, output, bandwidth, sum_weights, kernel, metric, metric_arg);
}

void kde(raft::resources const& handle,
         raft::device_matrix_view<const double, std::int64_t, raft::layout_c_contiguous> query,
         raft::device_matrix_view<const double, std::int64_t, raft::layout_c_contiguous> train,
         std::optional<raft::device_vector_view<const double, std::int64_t>> weights,
         raft::device_vector_view<double, std::int64_t> output,
         double bandwidth,
         double sum_weights,
         DensityKernelType kernel,
         DistanceType metric,
         double metric_arg)
{
  kde_host<double>(
    handle, query, train, weights, output, bandwidth, sum_weights, kernel, metric, metric_arg);
}

}  // namespace cuvs::distance

namespace cuvs {
namespace distance {

template <typename ElementType, typename IndexType>
void pairwise_distance(
  raft::resources const& handle,
  raft::device_csr_matrix_view<const ElementType, IndexType, IndexType, IndexType> x,
  raft::device_csr_matrix_view<const ElementType, IndexType, IndexType, IndexType> y,
  raft::device_matrix_view<ElementType, IndexType, raft::row_major> dist,
  cuvs::distance::DistanceType metric,
  float metric_arg = 2.0f)
{
  auto x_structure = x.structure_view();
  auto y_structure = y.structure_view();

  RAFT_EXPECTS(x_structure.get_n_cols() == y_structure.get_n_cols(),
               "Number of columns must be equal");

  RAFT_EXPECTS(dist.extent(0) == x_structure.get_n_rows(),
               "Number of rows in output must be equal to "
               "number of rows in X");
  RAFT_EXPECTS(dist.extent(1) == y_structure.get_n_rows(),
               "Number of columns in output must be equal to "
               "number of rows in Y");

  detail::sparse::distances_config_t<IndexType, ElementType> input_config(handle);
  input_config.a_nrows   = x_structure.get_n_rows();
  input_config.a_ncols   = x_structure.get_n_cols();
  input_config.a_nnz     = x_structure.get_nnz();
  input_config.a_indptr  = const_cast<IndexType*>(x_structure.get_indptr().data());
  input_config.a_indices = const_cast<IndexType*>(x_structure.get_indices().data());
  input_config.a_data    = const_cast<ElementType*>(x.get_elements().data());

  input_config.b_nrows   = y_structure.get_n_rows();
  input_config.b_ncols   = y_structure.get_n_cols();
  input_config.b_nnz     = y_structure.get_nnz();
  input_config.b_indptr  = const_cast<IndexType*>(y_structure.get_indptr().data());
  input_config.b_indices = const_cast<IndexType*>(y_structure.get_indices().data());
  input_config.b_data    = const_cast<ElementType*>(y.get_elements().data());

  detail::sparse_kernels::launch_distance(dist.data_handle(), input_config, metric, metric_arg);
}

void pairwise_distance(raft::resources const& handle,
                       raft::device_csr_matrix_view<const float, int, int, int> x,
                       raft::device_csr_matrix_view<const float, int, int, int> y,
                       raft::device_matrix_view<float, int, raft::row_major> dist,
                       cuvs::distance::DistanceType metric,
                       float metric_arg)
{
  pairwise_distance<float, int>(handle, x, y, dist, metric, metric_arg);
}

void pairwise_distance(raft::resources const& handle,
                       raft::device_csr_matrix_view<const double, int, int, int> x,
                       raft::device_csr_matrix_view<const double, int, int, int> y,
                       raft::device_matrix_view<double, int, raft::row_major> dist,
                       cuvs::distance::DistanceType metric,
                       float metric_arg)
{
  pairwise_distance<double, int>(handle, x, y, dist, metric, metric_arg);
}
}  // namespace distance
}  // namespace cuvs

namespace cuvs::distance {

/**
 * @defgroup pairwise_distance_runtime Pairwise Distances Runtime API
 * @{
 */
void pairwise_distance(
  raft::resources const& handle,
  raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> const x,
  raft::device_matrix_view<const float, std::int64_t, raft::layout_c_contiguous> const y,
  raft::device_matrix_view<float, std::int64_t, raft::layout_c_contiguous> dist,
  cuvs::distance::DistanceType metric,
  float metric_arg)
{
  auto x_v = raft::make_device_matrix_view<const float, int, raft::layout_c_contiguous>(
    x.data_handle(), x.extent(0), x.extent(1));
  auto y_v = raft::make_device_matrix_view<const float, int, raft::layout_c_contiguous>(
    y.data_handle(), y.extent(0), y.extent(1));
  auto d_v = raft::make_device_matrix_view<float, int, raft::layout_c_contiguous>(
    dist.data_handle(), dist.extent(0), dist.extent(1));
  pairwise_distance<float, raft::layout_c_contiguous, int>(
    handle, x_v, y_v, d_v, metric, metric_arg);
}

void pairwise_distance(
  raft::resources const& handle,
  raft::device_matrix_view<const double, std::int64_t, raft::layout_c_contiguous> const x,
  raft::device_matrix_view<const double, std::int64_t, raft::layout_c_contiguous> const y,
  raft::device_matrix_view<double, std::int64_t, raft::layout_c_contiguous> dist,
  cuvs::distance::DistanceType metric,
  double metric_arg)
{
  auto x_v = raft::make_device_matrix_view<const double, int, raft::layout_c_contiguous>(
    x.data_handle(), x.extent(0), x.extent(1));
  auto y_v = raft::make_device_matrix_view<const double, int, raft::layout_c_contiguous>(
    y.data_handle(), y.extent(0), y.extent(1));
  auto d_v = raft::make_device_matrix_view<double, int, raft::layout_c_contiguous>(
    dist.data_handle(), dist.extent(0), dist.extent(1));
  pairwise_distance<double, raft::layout_c_contiguous, int>(
    handle, x_v, y_v, d_v, metric, metric_arg);
}

void pairwise_distance(
  raft::resources const& handle,
  raft::device_matrix_view<const half, std::int64_t, raft::layout_c_contiguous> const x,
  raft::device_matrix_view<const half, std::int64_t, raft::layout_c_contiguous> const y,
  raft::device_matrix_view<float, std::int64_t, raft::layout_c_contiguous> dist,
  cuvs::distance::DistanceType metric,
  float metric_arg)
{
  auto x_v = raft::make_device_matrix_view<const half, int, raft::layout_c_contiguous>(
    x.data_handle(), x.extent(0), x.extent(1));
  auto y_v = raft::make_device_matrix_view<const half, int, raft::layout_c_contiguous>(
    y.data_handle(), y.extent(0), y.extent(1));
  auto d_v = raft::make_device_matrix_view<float, int, raft::layout_c_contiguous>(
    dist.data_handle(), dist.extent(0), dist.extent(1));
  pairwise_distance<half, raft::layout_c_contiguous, int, float>(
    handle, x_v, y_v, d_v, metric, metric_arg);
}

void pairwise_distance(
  raft::resources const& handle,
  raft::device_matrix_view<const float, std::int64_t, raft::layout_f_contiguous> const x,
  raft::device_matrix_view<const float, std::int64_t, raft::layout_f_contiguous> const y,
  raft::device_matrix_view<float, std::int64_t, raft::layout_f_contiguous> dist,
  cuvs::distance::DistanceType metric,
  float metric_arg)
{
  auto x_v = raft::make_device_matrix_view<const float, int, raft::layout_f_contiguous>(
    x.data_handle(), x.extent(0), x.extent(1));
  auto y_v = raft::make_device_matrix_view<const float, int, raft::layout_f_contiguous>(
    y.data_handle(), y.extent(0), y.extent(1));
  auto d_v = raft::make_device_matrix_view<float, int, raft::layout_f_contiguous>(
    dist.data_handle(), dist.extent(0), dist.extent(1));
  pairwise_distance<float, raft::layout_f_contiguous, int>(
    handle, x_v, y_v, d_v, metric, metric_arg);
}

void pairwise_distance(
  raft::resources const& handle,
  raft::device_matrix_view<const double, std::int64_t, raft::layout_f_contiguous> const x,
  raft::device_matrix_view<const double, std::int64_t, raft::layout_f_contiguous> const y,
  raft::device_matrix_view<double, std::int64_t, raft::layout_f_contiguous> dist,
  cuvs::distance::DistanceType metric,
  double metric_arg)
{
  auto x_v = raft::make_device_matrix_view<const double, int, raft::layout_f_contiguous>(
    x.data_handle(), x.extent(0), x.extent(1));
  auto y_v = raft::make_device_matrix_view<const double, int, raft::layout_f_contiguous>(
    y.data_handle(), y.extent(0), y.extent(1));
  auto d_v = raft::make_device_matrix_view<double, int, raft::layout_f_contiguous>(
    dist.data_handle(), dist.extent(0), dist.extent(1));
  pairwise_distance<double, raft::layout_f_contiguous, int>(
    handle, x_v, y_v, d_v, metric, metric_arg);
}

void pairwise_distance(
  raft::resources const& handle,
  raft::device_matrix_view<const half, std::int64_t, raft::layout_f_contiguous> const x,
  raft::device_matrix_view<const half, std::int64_t, raft::layout_f_contiguous> const y,
  raft::device_matrix_view<float, std::int64_t, raft::layout_f_contiguous> dist,
  cuvs::distance::DistanceType metric,
  float metric_arg)
{
  auto x_v = raft::make_device_matrix_view<const half, int, raft::layout_f_contiguous>(
    x.data_handle(), x.extent(0), x.extent(1));
  auto y_v = raft::make_device_matrix_view<const half, int, raft::layout_f_contiguous>(
    y.data_handle(), y.extent(0), y.extent(1));
  auto d_v = raft::make_device_matrix_view<float, int, raft::layout_f_contiguous>(
    dist.data_handle(), dist.extent(0), dist.extent(1));
  pairwise_distance<half, raft::layout_f_contiguous, int, float>(
    handle, x_v, y_v, d_v, metric, metric_arg);
}

/** @} */  // end group pairwise_distance_runtime

}  // namespace cuvs::distance

#include "rowwise_distance_kernels.hpp"

#include <cuvs/distance/distance.hpp>

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/integer_utils.hpp>

#include <cstdint>
#include <limits>
#include <optional>

namespace cuvs::distance {
namespace {

using index_type  = std::int64_t;
using mask_word   = std::uint32_t;
using matrix_view = raft::device_matrix_view<const float, index_type, raft::layout_c_contiguous>;
using score_view  = raft::device_vector_view<float, index_type>;
using mask_view   = raft::device_vector_view<mask_word, index_type>;

constexpr index_type mask_word_bits = std::numeric_limits<mask_word>::digits;
static_assert(mask_word_bits == 32);

index_type output_rows(matrix_view x, matrix_view y, score_view out)
{
  RAFT_EXPECTS(x.extent(1) == y.extent(1), "Input feature counts must match");
  auto const x_rows = x.extent(0);
  auto const y_rows = y.extent(0);
  RAFT_EXPECTS(x_rows == y_rows || x_rows == 1 || y_rows == 1,
               "Input row counts must match or one input must have one row");
  auto const rows = x_rows == 1 ? y_rows : x_rows;
  RAFT_EXPECTS(out.extent(0) == rows, "Output must have one score per row after broadcasting");
  return rows;
}

detail::rowwise_device_mask read_mask(std::optional<BitmaskView> const& mask, index_type bits)
{
  if (!mask) { return {}; }
  RAFT_EXPECTS(
    mask->bit_offset >= 0 && mask->bit_offset <= std::numeric_limits<index_type>::max() - bits,
    "Invalid input validity mask offset");
  auto const bit_count = mask->bit_offset + bits;
  RAFT_EXPECTS(
    bits == 0 || (mask->words.data_handle() != nullptr &&
                  mask->words.extent(0) >= raft::div_rounding_up_safe(bit_count, mask_word_bits)),
    "Input validity mask is too small");
  return {mask->words.data_handle(), mask->bit_offset};
}

detail::rowwise_device_input make_input(matrix_view input, InputValidity const& validity)
{
  return {input.data_handle(),
          input.extent(0),
          read_mask(validity.rows, input.extent(0)),
          read_mask(validity.elements, input.size())};
}

void validate_metric(DistanceType metric)
{
  if (metric != DistanceType::InnerProduct && metric != DistanceType::L2Unexpanded &&
      metric != DistanceType::CosineExpanded) {
    RAFT_FAIL("Unsupported row-wise distance metric");
  }
}

}  // namespace

void rowwise_distance(
  raft::resources const& handle, matrix_view x, matrix_view y, score_view out, DistanceType metric)
{
  auto const rows = output_rows(x, y, out);
  validate_metric(metric);
  if (rows == 0) { return; }
  RAFT_CUDA_TRY(detail::launch_rowwise_distance(make_input(x, {}),
                                                make_input(y, {}),
                                                rows,
                                                x.extent(1),
                                                out.data_handle(),
                                                nullptr,
                                                metric,
                                                false,
                                                raft::resource::get_cuda_stream(handle).get()));
}

void rowwise_distance(raft::resources const& handle,
                      matrix_view x,
                      matrix_view y,
                      score_view out,
                      DistanceType metric,
                      InputValidity x_validity,
                      InputValidity y_validity,
                      mask_view out_validity)
{
  auto const rows  = output_rows(x, y, out);
  auto const words = raft::div_rounding_up_safe(rows, mask_word_bits);
  RAFT_EXPECTS(
    words == 0 || (out_validity.data_handle() != nullptr && out_validity.extent(0) >= words),
    "Output validity mask is too small");
  validate_metric(metric);
  if (rows == 0) { return; }
  RAFT_CUDA_TRY(detail::launch_rowwise_distance(make_input(x, x_validity),
                                                make_input(y, y_validity),
                                                rows,
                                                x.extent(1),
                                                out.data_handle(),
                                                out_validity.data_handle(),
                                                metric,
                                                true,
                                                raft::resource::get_cuda_stream(handle).get()));
}

}  // namespace cuvs::distance
