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
