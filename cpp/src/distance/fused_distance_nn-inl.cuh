/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef __FUSED_DISTANCE_NN_H
#define __FUSED_DISTANCE_NN_H

#pragma once

#include "detail/fused_distance_nn.cuh"
#include "detail/top_1_nn_cagra.cuh"
#include "fused_distance_nn_helpers.cuh"
#include "top_1_nn.cuh"
#include "unfused_distance_nn.cuh"
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/contractions.cuh>
#include <raft/linalg/map.cuh>
#include <raft/util/cuda_dev_essentials.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/kernel_launch.hpp>
#include <raft/util/reduction.cuh>

#include <cub/util_type.cuh>

#include <stdint.h>

#include <algorithm>
#include <limits>
#include <type_traits>

namespace cuvs {
namespace distance {

/**
 * \ingroup fused_l2_nn
 * @{
 */
/**
 * @brief Fused L2 distance and 1-nearest-neighbor computation in a single call.
 *
 * The benefits of such a call are 2-fold: 1) eliminate the need for an
 * intermediate buffer to store the output of gemm 2) reduce the memory read
 * traffic on this intermediate buffer, otherwise needed during the reduction
 * phase for 1-NN.
 *
 * @tparam DataT      data type
 * @tparam OutT       output type to either store 1-NN indices and their minimum
 *                    distances or store only the min distances. Accordingly, one
 *                    has to pass an appropriate `ReduceOpT`
 * @tparam IdxT       indexing arithmetic type
 * @tparam ReduceOpT  A struct to perform the final needed reduction operation
 *                    and also to initialize the output array elements with the
 *                    appropriate initial value needed for reduction.
 * @tparam KVPReduceOpT A struct providing functions for key-value pair comparison.
 *
 * @param[out] min           will contain the reduced output (Length = `m`)
 *                           (on device)
 * @param[in]  x             first matrix. Row major. Dim = `m x k`.
 *                           (on device).
 * @param[in]  y             second matrix. Row major. Dim = `n x k`.
 *                           (on device).
 * @param[in]  xn            L2 squared norm of `x`. Length = `m`. (on device).
 * @param[in]  yn            L2 squared norm of `y`. Length = `n`. (on device)
 * @param[in]  m             gemm m
 * @param[in]  n             gemm n
 * @param[in]  k             gemm k
 * @param[in]  workspace     temp workspace. Size = sizeof(int)*m. (on device)
 * @param[in]  redOp         reduction operator in the epilogue
 * @param[in]  pairRedOp     reduction operation on key value pairs
 * @param[in]  sqrt          Whether the output `minDist` should contain L2-sqrt
 * @param[in]  initOutBuffer whether to initialize the output buffer before the
 *                           main kernel launch
 * @param[in]  isRowMajor    whether the input/output is row or column major.
 * @param[in]  metric        Distance metric to be used (supports L2, cosine, and packed uint8_t
 * Hamming)
 * @param[in]  metric_arg    power argument for distances like Minkowski (not supported for now)
 * @param[in]  handle        RAFT resources containing the caller-provided CUDA stream
 */
template <typename DataT, typename OutT, typename IdxT, typename ReduceOpT, typename KVPReduceOpT>
void fusedDistanceNN(raft::resources const& handle,
                     OutT* min,
                     const DataT* x,
                     const DataT* y,
                     const DataT* xn,
                     const DataT* yn,
                     IdxT m,
                     IdxT n,
                     IdxT k,
                     void* workspace,
                     ReduceOpT redOp,
                     KVPReduceOpT pairRedOp,
                     bool sqrt,
                     bool initOutBuffer,
                     bool isRowMajor,
                     cuvs::distance::DistanceType metric,
                     float metric_arg)
{
  RAFT_EXPECTS(isRowMajor, "fusedDistanceNN only supports row major inputs");
  RAFT_EXPECTS(m >= 0 && n >= 0 && k >= 0, "Distance dimensions must be non-negative");
  if constexpr (std::is_same_v<DataT, uint8_t>) {
    RAFT_EXPECTS(metric == cuvs::distance::DistanceType::BitwiseHamming,
                 "uint8_t fused distance only supports BitwiseHamming");
    RAFT_EXPECTS(static_cast<uint64_t>(k) <= std::numeric_limits<uint32_t>::max() / 8,
                 "BitwiseHamming distance exceeds the uint32_t accumulator range");
  } else {
    RAFT_EXPECTS(metric == cuvs::distance::DistanceType::CosineExpanded ||
                   metric == cuvs::distance::DistanceType::L2Expanded ||
                   metric == cuvs::distance::DistanceType::L2SqrtExpanded,
                 "Floating-point fused distance only supports cosine and L2 metrics");
  }
  if (m == 0) { return; }

  // When k is smaller than 32, the Policy4x4 results in redundant calculations
  // as it uses tiles that have k=32. Therefore, use a "skinny" policy instead
  // that uses tiles with a smaller value of k.
  bool is_skinny = k < 32;
  // Packed bytes use at most four elements per vectorized load.
  constexpr int veclen16 = std::is_same_v<DataT, uint8_t> ? 4 : 16 / sizeof(DataT);
  constexpr int veclen8  = std::is_same_v<DataT, uint8_t> ? 4 : 8 / sizeof(DataT);

  size_t bytes = sizeof(DataT) * k;
  auto px      = reinterpret_cast<uintptr_t>(x);
  auto py      = reinterpret_cast<uintptr_t>(y);
  if (16 % sizeof(DataT) == 0 && bytes % 16 == 0 && px % 16 == 0 && py % 16 == 0) {
    if (is_skinny) {
      detail::fusedDistanceNNImpl<DataT,
                                  OutT,
                                  IdxT,
                                  typename raft::linalg::Policy4x4Skinny<DataT, veclen16>::Policy,
                                  ReduceOpT>(handle,
                                             min,
                                             x,
                                             y,
                                             xn,
                                             yn,
                                             m,
                                             n,
                                             k,
                                             (int*)workspace,
                                             redOp,
                                             pairRedOp,
                                             sqrt,
                                             initOutBuffer,
                                             isRowMajor,
                                             metric,
                                             metric_arg);
    } else {
      detail::fusedDistanceNNImpl<DataT,
                                  OutT,
                                  IdxT,
                                  typename raft::linalg::Policy4x4<DataT, veclen16>::Policy,
                                  ReduceOpT>(handle,
                                             min,
                                             x,
                                             y,
                                             xn,
                                             yn,
                                             m,
                                             n,
                                             k,
                                             (int*)workspace,
                                             redOp,
                                             pairRedOp,
                                             sqrt,
                                             initOutBuffer,
                                             isRowMajor,
                                             metric,
                                             metric_arg);
    }
  } else if (8 % sizeof(DataT) == 0 && bytes % 8 == 0 && px % 8 == 0 && py % 8 == 0) {
    if (is_skinny) {
      detail::fusedDistanceNNImpl<DataT,
                                  OutT,
                                  IdxT,
                                  typename raft::linalg::Policy4x4Skinny<DataT, veclen8>::Policy,
                                  ReduceOpT>(handle,
                                             min,
                                             x,
                                             y,
                                             xn,
                                             yn,
                                             m,
                                             n,
                                             k,
                                             (int*)workspace,
                                             redOp,
                                             pairRedOp,
                                             sqrt,
                                             initOutBuffer,
                                             isRowMajor,
                                             metric,
                                             metric_arg);
    } else {
      detail::fusedDistanceNNImpl<DataT,
                                  OutT,
                                  IdxT,
                                  typename raft::linalg::Policy4x4<DataT, veclen8>::Policy,
                                  ReduceOpT>(handle,
                                             min,
                                             x,
                                             y,
                                             xn,
                                             yn,
                                             m,
                                             n,
                                             k,
                                             (int*)workspace,
                                             redOp,
                                             pairRedOp,
                                             sqrt,
                                             initOutBuffer,
                                             isRowMajor,
                                             metric,
                                             metric_arg);
    }
  } else {
    if (is_skinny) {
      detail::fusedDistanceNNImpl<DataT,
                                  OutT,
                                  IdxT,
                                  typename raft::linalg::Policy4x4Skinny<DataT, 1>::Policy,
                                  ReduceOpT>(handle,
                                             min,
                                             x,
                                             y,
                                             xn,
                                             yn,
                                             m,
                                             n,
                                             k,
                                             (int*)workspace,
                                             redOp,
                                             pairRedOp,
                                             sqrt,
                                             initOutBuffer,
                                             isRowMajor,
                                             metric,
                                             metric_arg);
    } else {
      detail::fusedDistanceNNImpl<DataT,
                                  OutT,
                                  IdxT,
                                  typename raft::linalg::Policy4x4<DataT, 1>::Policy,
                                  ReduceOpT>(handle,
                                             min,
                                             x,
                                             y,
                                             xn,
                                             yn,
                                             m,
                                             n,
                                             k,
                                             (int*)workspace,
                                             redOp,
                                             pairRedOp,
                                             sqrt,
                                             initOutBuffer,
                                             isRowMajor,
                                             metric,
                                             metric_arg);
    }
  }
}

/**
 * @brief Wrapper around fusedDistanceNN with minimum reduction operators.
 *
 * fusedDistanceNN cannot be compiled in the distance library due to the lambda
 * operators, so this wrapper covers the most common case (minimum).
 *
 * @tparam DataT     data type
 * @tparam OutT      output type to either store 1-NN indices and their minimum
 *                   distances (e.g. raft::KeyValuePair<int, float>) or store only the min
 * distances.
 * @tparam IdxT      indexing arithmetic type
 * @param[out] min           will contain the reduced output (Length = `m`)
 *                           (on device)
 * @param[in]  x             first matrix. Row major. Dim = `m x k`.
 *                           (on device).
 * @param[in]  y             second matrix. Row major. Dim = `n x k`.
 *                           (on device).
 * @param[in]  xn            L2 squared norm of `x`. Length = `m`. (on device).
 * @param[in]  yn            L2 squared norm of `y`. Length = `n`. (on device)
 * @param[in]  m             gemm m
 * @param[in]  n             gemm n
 * @param[in]  k             gemm k
 * @param[in]  workspace     temp workspace. Size = sizeof(int)*m. (on device)
 * @param[in]  sqrt          Whether the output `minDist` should contain L2-sqrt
 * @param[in]  initOutBuffer whether to initialize the output buffer before the
 *                           main kernel launch
 * @param[in]  isRowMajor    whether the input/output is row or column major.
 * @param[in]  metric        Distance metric to be used (supports L2, cosine, and packed uint8_t
 * Hamming)
 * @param[in]  metric_arg    power argument for distances like Minkowski (not supported for now)
 * @param[in]  handle        RAFT resources containing the caller-provided CUDA stream
 */
template <typename DataT, typename OutT, typename IdxT>
void fusedDistanceNNMinReduce(raft::resources const& handle,
                              OutT* min,
                              const DataT* x,
                              const DataT* y,
                              const DataT* xn,
                              const DataT* yn,
                              IdxT m,
                              IdxT n,
                              IdxT k,
                              void* workspace,
                              bool sqrt,
                              bool initOutBuffer,
                              bool isRowMajor,
                              cuvs::distance::DistanceType metric,
                              float metric_arg)
{
  if constexpr (std::is_same_v<DataT, uint8_t>) {
    using AccT = uint32_t;
    static_assert(
      std::is_same_v<OutT, raft::KeyValuePair<IdxT, AccT>> || std::is_same_v<OutT, AccT>,
      "BitwiseHamming supports uint32_t KVP or scalar distance output");
    MinAndDistanceReduceOp<IdxT, AccT> red_op;
    KVPMinReduce<IdxT, AccT> pair_red_op;
    fusedDistanceNN(handle,
                    min,
                    x,
                    y,
                    xn,
                    yn,
                    m,
                    n,
                    k,
                    workspace,
                    red_op,
                    pair_red_op,
                    sqrt,
                    initOutBuffer,
                    isRowMajor,
                    metric,
                    metric_arg);
  } else {
    static_assert(
      std::is_same_v<OutT, raft::KeyValuePair<IdxT, DataT>> || std::is_same_v<OutT, DataT>,
      "fusedDistanceNNMinReduce supports KVP or scalar distance output");
    detail::Top1nnTuning tuning{};
    const auto workspace_bytes =
      top_1_nn_workspace_size<DataT, IdxT>(m, n, k, tuning, detail::Top1nnBackend::Cutlass);
    top_1_nn<DataT, IdxT>(handle,
                          min,
                          x,
                          y,
                          xn,
                          yn,
                          m,
                          n,
                          k,
                          tuning,
                          workspace,
                          workspace_bytes,
                          sqrt,
                          initOutBuffer,
                          isRowMajor,
                          metric,
                          metric_arg,
                          detail::Top1nnBackend::Cutlass);
  }
}

namespace detail {

inline std::size_t checked_top_1_nn_workspace_multiply(std::size_t lhs, std::size_t rhs)
{
  RAFT_EXPECTS(rhs == 0 || lhs <= std::numeric_limits<std::size_t>::max() / rhs,
               "top_1_nn workspace size overflowed");
  return lhs * rhs;
}

inline std::size_t checked_top_1_nn_workspace_add(std::size_t lhs, std::size_t rhs)
{
  RAFT_EXPECTS(lhs <= std::numeric_limits<std::size_t>::max() - rhs,
               "top_1_nn workspace size overflowed");
  return lhs + rhs;
}

template <typename IdxT>
std::size_t checked_top_1_nn_extent(IdxT value)
{
  static_assert(std::is_integral_v<IdxT>);
  if constexpr (std::is_signed_v<IdxT>) {
    RAFT_EXPECTS(value >= 0, "top_1_nn dimensions must be non-negative");
  }
  using UnsignedIdxT = std::make_unsigned_t<IdxT>;
  RAFT_EXPECTS(static_cast<UnsignedIdxT>(value) <= std::numeric_limits<std::size_t>::max(),
               "top_1_nn dimension does not fit in size_t");
  return static_cast<std::size_t>(value);
}

template <typename DataT, typename IdxT>
struct UnfusedTop1nnWorkspaceLayout {
  IdxT row_tile;
  IdxT candidate_tile;
  std::size_t candidate_offset;
  std::size_t candidate_bytes;
  std::size_t total_bytes;
};

template <typename DataT, typename IdxT>
UnfusedTop1nnWorkspaceLayout<DataT, IdxT> make_unfused_top_1_nn_workspace_layout(
  IdxT m, IdxT n, const Top1nnTuning& tuning)
{
  RAFT_EXPECTS(tuning.unfused.row_tile > 0 && tuning.unfused.candidate_tile > 0,
               "Unfused top_1_nn tile dimensions must be positive");

  const auto rows           = checked_top_1_nn_extent(m);
  const auto candidates     = checked_top_1_nn_extent(n);
  const auto row_tile       = std::min(tuning.unfused.row_tile, rows);
  const auto candidate_tile = std::min(tuning.unfused.candidate_tile, candidates);
  const auto distance_bytes = checked_top_1_nn_workspace_multiply(
    checked_top_1_nn_workspace_multiply(row_tile, candidate_tile), sizeof(DataT));

  using KeyValueT            = raft::KeyValuePair<IdxT, DataT>;
  const auto candidate_bytes = candidate_tile < candidates
                                 ? checked_top_1_nn_workspace_multiply(row_tile, sizeof(KeyValueT))
                                 : 0;
  auto candidate_offset      = distance_bytes;
  if (candidate_bytes != 0) {
    constexpr auto alignment = alignof(KeyValueT);
    const auto padding       = alignment - distance_bytes % alignment;
    candidate_offset         = checked_top_1_nn_workspace_add(distance_bytes, padding);
  }
  const auto total_bytes = checked_top_1_nn_workspace_add(candidate_offset, candidate_bytes);

  return {static_cast<IdxT>(row_tile),
          static_cast<IdxT>(candidate_tile),
          candidate_offset,
          candidate_bytes,
          total_bytes};
}

#if CUVS_CUTILE_ENABLED
template <typename DataT, typename IdxT, typename OutputT, typename NormT>
void top_1_nn_cutile(raft::resources const& handle,
                     OutputT output,
                     const DataT* x,
                     const DataT* y,
                     const NormT* xn,
                     const NormT* yn,
                     IdxT m,
                     IdxT n,
                     IdxT k,
                     void* workspace,
                     bool sqrt,
                     bool init_out_buffer,
                     cuvs::distance::DistanceType metric)
{
  RAFT_EXPECTS(init_out_buffer,
               "cuTile top_1_nn does not support accumulating into an initialized output");
  using OutputTypes                 = Top1nnOutputTypes<DataT, IdxT>;
  constexpr bool is_separate_output = std::is_same_v<OutputT, typename OutputTypes::separate>;
  if constexpr (is_fused_1nn_cutile_data_v<DataT> &&
                std::is_same_v<NormT, fused_1nn_cutile_norm_t<DataT>> && is_separate_output) {
    launch_fused_1nn_tile<DataT, IdxT>(handle,
                                       output.nearest_idx,
                                       output.nearest_dist,
                                       x,
                                       y,
                                       xn,
                                       yn,
                                       m,
                                       n,
                                       k,
                                       metric,
                                       sqrt,
                                       workspace);
  } else {
    RAFT_FAIL(
      "Requested cuTile fused 1-NN backend does not support these data, norm, or output types");
  }
}

#endif

template <typename DataT, typename IdxT, typename OutputT, typename NormT>
void top_1_nn_legacy_fused(raft::resources const& handle,
                           OutputT output,
                           const DataT* x,
                           const DataT* y,
                           const NormT* xn,
                           const NormT* yn,
                           IdxT m,
                           IdxT n,
                           IdxT k,
                           void* workspace,
                           bool sqrt,
                           bool init_out_buffer,
                           bool is_row_major,
                           cuvs::distance::DistanceType metric,
                           float metric_arg)
{
  using OutputTypes               = Top1nnOutputTypes<DataT, IdxT>;
  using NativeOutputT             = std::remove_pointer_t<OutputT>;
  constexpr bool is_native_output = std::is_same_v<OutputT, typename OutputTypes::kvp> ||
                                    std::is_same_v<OutputT, typename OutputTypes::scalar>;
  constexpr bool matching_norm_type = std::is_same_v<NormT, DataT>;

  RAFT_EXPECTS(metric != cuvs::distance::DistanceType::InnerProduct,
               "Legacy fused top_1_nn does not support InnerProduct");
  RAFT_EXPECTS(is_top_1_nn_backend_available(Top1nnBackend::Cutlass, x, y, m, n, k, metric),
               "Requested legacy fused 1-NN backend is unavailable for this input");
  RAFT_EXPECTS(matching_norm_type, "Legacy fused top_1_nn requires matching norm types");

  MinAndDistanceReduceOp<IdxT, DataT> red_op;
  KVPMinReduce<IdxT, DataT> pair_red_op;
  if constexpr (matching_norm_type && is_native_output) {
    RAFT_EXPECTS(output != nullptr, "Legacy fused 1-NN requires a native output buffer");
    fusedDistanceNN<DataT, NativeOutputT, IdxT>(handle,
                                                output,
                                                x,
                                                y,
                                                xn,
                                                yn,
                                                m,
                                                n,
                                                k,
                                                workspace,
                                                red_op,
                                                pair_red_op,
                                                sqrt,
                                                init_out_buffer,
                                                is_row_major,
                                                metric,
                                                metric_arg);
  } else {
    RAFT_FAIL("Legacy fused top_1_nn requires matching norm types and native KVP or scalar output");
  }
}

template <typename DataT, typename IdxT, typename OutputT, typename NormT>
void top_1_nn_unfused(raft::resources const& handle,
                      OutputT output,
                      const DataT* x,
                      const DataT* y,
                      const NormT* xn,
                      const NormT* yn,
                      IdxT m,
                      IdxT n,
                      IdxT k,
                      const Top1nnTuning& tuning,
                      void* workspace,
                      std::size_t workspace_bytes,
                      bool sqrt,
                      bool init_out_buffer,
                      bool is_row_major,
                      cuvs::distance::DistanceType metric,
                      float metric_arg,
                      bool strict_fp32)
{
  using OutputTypes               = Top1nnOutputTypes<DataT, IdxT>;
  using NativeOutputT             = std::remove_pointer_t<OutputT>;
  using KeyValueT                 = raft::KeyValuePair<IdxT, DataT>;
  constexpr bool is_native_output = std::is_same_v<OutputT, typename OutputTypes::kvp> ||
                                    std::is_same_v<OutputT, typename OutputTypes::scalar>;
  constexpr bool matching_norm_type = std::is_same_v<NormT, DataT>;

  RAFT_EXPECTS(metric != cuvs::distance::DistanceType::InnerProduct,
               "Unfused top_1_nn does not support InnerProduct");
  RAFT_EXPECTS(matching_norm_type, "Unfused top_1_nn requires matching norm types");

  if constexpr (matching_norm_type && is_native_output) {
    RAFT_EXPECTS(output != nullptr, "Unfused top_1_nn requires a native output buffer");
    const auto layout = make_unfused_top_1_nn_workspace_layout<DataT>(m, n, tuning);
    RAFT_EXPECTS(layout.total_bytes == 0 || workspace != nullptr,
                 "Unfused top_1_nn requires a workspace buffer");
    RAFT_EXPECTS(workspace_bytes >= layout.total_bytes,
                 "Unfused top_1_nn workspace is smaller than its configured tile");

    const auto row_tile       = layout.row_tile;
    const auto candidate_tile = layout.candidate_tile;
    auto* candidate_min =
      layout.candidate_bytes == 0
        ? nullptr
        : reinterpret_cast<NativeOutputT*>(static_cast<char*>(workspace) + layout.candidate_offset);
    for (IdxT row_offset = 0; row_offset < m;) {
      const auto rows = std::min(row_tile, static_cast<IdxT>(m - row_offset));
      auto row_output =
        raft::make_device_vector_view<NativeOutputT, IdxT>(output + row_offset, rows);
      for (IdxT candidate_offset = 0; candidate_offset < n;) {
        const auto candidates = std::min(candidate_tile, static_cast<IdxT>(n - candidate_offset));
        auto* tile_output     = candidate_offset == 0 ? row_output.data_handle() : candidate_min;
        unfusedDistanceNNMinReduce<DataT, DataT, NativeOutputT, IdxT>(
          handle,
          tile_output,
          x + static_cast<std::size_t>(row_offset) * static_cast<std::size_t>(k),
          y + static_cast<std::size_t>(candidate_offset) * static_cast<std::size_t>(k),
          xn + row_offset,
          yn + candidate_offset,
          rows,
          candidates,
          k,
          workspace,
          sqrt,
          candidate_offset != 0 || init_out_buffer,
          is_row_major,
          metric,
          metric_arg,
          strict_fp32);
        if (candidate_offset != 0) {
          auto candidate_output =
            raft::make_device_vector_view<const NativeOutputT, IdxT>(candidate_min, rows);
          raft::linalg::map(
            handle,
            row_output,
            [candidate_offset] __device__(NativeOutputT current, NativeOutputT candidate) {
              if constexpr (std::is_same_v<NativeOutputT, KeyValueT>) {
                candidate.key += candidate_offset;
                return candidate.value < current.value ? candidate : current;
              } else {
                return candidate < current ? candidate : current;
              }
            },
            raft::make_const_mdspan(row_output),
            candidate_output);
        }
        candidate_offset += candidates;
      }
      row_offset += rows;
    }
  } else {
    RAFT_FAIL("Unfused top_1_nn requires matching norm types and native KVP or scalar output");
  }
}

template <typename IdxT>
__device__ inline IdxT nearest_index(IdxT v)
{
  return v;
}
template <typename IdxT, typename DistT>
__device__ inline IdxT nearest_index(const raft::KeyValuePair<IdxT, DistT>& v)
{
  return v.key;
}

template <typename DistT>
__device__ inline void store_distance(DistT& out, DistT d)
{
  out = d;
}
template <typename IdxT, typename DistT>
__device__ inline void store_distance(raft::KeyValuePair<IdxT, DistT>& out, DistT d)
{
  out.value = d;
}

/**
 * Compute L2-distance between each row of x and its nearest neighbor in y in fp32
 */
template <typename IdxT, typename NearestT, typename OutT>
RAFT_KERNEL refine_distance_kernel(const float* x,
                                   const float* y,
                                   const NearestT* nearest,
                                   OutT* distance,
                                   IdxT m,
                                   IdxT k,
                                   bool sqrt)
{
  const auto row =
    static_cast<int64_t>(blockIdx.x) * (blockDim.x / raft::WarpSize) + threadIdx.x / raft::WarpSize;
  if (row >= static_cast<int64_t>(m)) { return; }
  const int lane  = raft::laneId();
  const float* xr = x + row * k;
  const float* yr = y + static_cast<int64_t>(nearest_index(nearest[row])) * k;
  float acc       = 0;
  for (int64_t j = lane; j < k; j += raft::WarpSize) {
    const float diff = xr[j] - yr[j];
    acc              = fmaf(diff, diff, acc);
  }
  acc = raft::warpReduce(acc);
  if (lane == 0) { store_distance(distance[row], sqrt ? sqrtf(acc) : acc); }
}

template <typename IdxT, typename NearestT, typename OutT>
void refine_distance(raft::resources const& handle,
                     const float* x,
                     const float* y,
                     const NearestT* nearest,
                     OutT* distance,
                     IdxT m,
                     IdxT k,
                     bool sqrt)
{
  constexpr int kRowsPerBlock = 8;  // one warp per row
  const auto blocks           = static_cast<unsigned>(raft::ceildiv<int64_t>(m, kRowsPerBlock));
  raft::launch_kernel(handle,
                      blocks,
                      raft::WarpSize * kRowsPerBlock,
                      refine_distance_kernel<IdxT, NearestT, OutT>,
                      x,
                      y,
                      nearest,
                      distance,
                      m,
                      k,
                      sqrt);
}

/**
 * Workspace bytes in front of the backend workspace that hold the nearest candidates of a refined
 * plan whose caller does not store indices: indices for cuTile, key-value pairs otherwise. Padded
 * to 16 bytes, the largest alignment of the following backend workspace (and the vectorized
 * key-value pair access of the unfused multi-tile merge).
 */
template <typename DataT, typename IdxT>
std::size_t refine_label_bytes(const Top1nnPlan<IdxT>& plan)
{
  if (!plan.refine || plan.store_indices) { return 0; }
  constexpr std::size_t alignment = 16;
  const std::size_t label_size =
    plan.backend == Top1nnBackend::Cutile ? sizeof(IdxT) : sizeof(raft::KeyValuePair<IdxT, DataT>);
  const auto bytes =
    checked_top_1_nn_workspace_multiply(checked_top_1_nn_extent(plan.m), label_size);
  return checked_top_1_nn_workspace_add(bytes, alignment - 1) / alignment * alignment;
}

}  // namespace detail

template <typename DataT, typename IdxT>
std::size_t top_1_nn_workspace_size(IdxT m,
                                    IdxT n,
                                    IdxT k,
                                    const detail::Top1nnTuning& tuning,
                                    detail::Top1nnBackend backend,
                                    [[maybe_unused]] bool store_indices)
{
  const auto rows                        = detail::checked_top_1_nn_extent(m);
  [[maybe_unused]] const auto candidates = detail::checked_top_1_nn_extent(n);
  [[maybe_unused]] const auto features   = detail::checked_top_1_nn_extent(k);
  switch (backend) {
    case detail::Top1nnBackend::Auto:
      RAFT_FAIL("Automatic top_1_nn workspace selection requires probe_top_1_nn");
    case detail::Top1nnBackend::Cutile:
#if CUVS_CUTILE_ENABLED
      if constexpr (std::is_same_v<IdxT, int64_t>) {
        constexpr auto max_i32 = static_cast<std::size_t>(std::numeric_limits<int>::max());
        RAFT_EXPECTS(candidates <= max_i32 && features <= max_i32,
                     "cuTile top_1_nn can batch int64 rows, but n and k must fit in int32");
        if (store_indices) {
          return detail::checked_top_1_nn_workspace_multiply(
            detail::fused_1nn_cutile_index_workspace_rows<DataT>(m), sizeof(int));
        }
      }
#endif
      return 0;
    case detail::Top1nnBackend::Cutlass:
      return detail::checked_top_1_nn_workspace_multiply(rows, sizeof(int));
    case detail::Top1nnBackend::Unfused:
      return detail::make_unfused_top_1_nn_workspace_layout<DataT>(m, n, tuning).total_bytes;
    case detail::Top1nnBackend::Cagra:
      // Search-time scratch only: the uint32 neighbor ids the CAGRA search returns before they are
      // converted to IdxT. The index itself (graph and, for unaligned candidates, the padded copy)
      // is allocated by `top_1_nn_cagra_index::build`, outside this workspace.
      return detail::checked_top_1_nn_workspace_multiply(rows, sizeof(uint32_t));
  }
  RAFT_FAIL("Unknown top_1_nn backend");
}

template <typename DataT, typename IdxT>
detail::Top1nnPlan<IdxT> probe_top_1_nn(raft::resources const& handle,
                                        const DataT* x,
                                        const DataT* y,
                                        IdxT m,
                                        IdxT n,
                                        IdxT k,
                                        const detail::Top1nnTuning& tuning,
                                        DistanceType metric,
                                        detail::Top1nnBackend requested_backend,
                                        bool store_indices,
                                        bool accurate_distances)
{
  detail::checked_top_1_nn_extent(m);
  detail::checked_top_1_nn_extent(n);
  detail::checked_top_1_nn_extent(k);

  detail::Top1nnPlan<IdxT> plan{};
  plan.requested_backend = requested_backend;
  plan.x                 = x;
  plan.y                 = y;
  plan.m                 = m;
  plan.n                 = n;
  plan.k                 = k;
  plan.metric            = metric;
  plan.tuning            = tuning;
  plan.store_indices     = store_indices;

  if (accurate_distances) {
    plan.refine = std::is_same_v<DataT, float> &&
                  (metric == DistanceType::L2Expanded || metric == DistanceType::L2SqrtExpanded);
    // TF32 labels are reliable from k >= 16 features; below that, TF32 mislabels near-ties.
    constexpr IdxT kMinTf32Features = 16;
    plan.tf32_assignment            = plan.refine && k >= kMinTf32Features;
  }

  auto resolved = requested_backend;
  if (requested_backend == detail::Top1nnBackend::Auto) {
    bool use_cutile = false;
#if CUDART_VERSION >= 13000
    use_cutile = plan.tf32_assignment && detail::is_top_1_nn_backend_available(
                                           detail::Top1nnBackend::Cutile, x, y, m, n, k, metric);
#endif
    if (use_cutile) {
      resolved = detail::Top1nnBackend::Cutile;
    } else {
      const auto prop = raft::resource::get_device_properties(handle);
      resolved        = detail::legacy_top_1_nn_backend(prop.major, m, n, metric);
    }
    if (!detail::is_top_1_nn_backend_available(resolved, x, y, m, n, k, metric)) { return plan; }
  } else if (resolved == detail::Top1nnBackend::Cagra) {
    if constexpr (std::is_same_v<DataT, float>) {
      RAFT_EXPECTS(detail::is_top_1_nn_metric_supported(resolved, metric),
                   "The CAGRA top_1_nn backend supports L2Expanded and L2SqrtExpanded only");
      RAFT_EXPECTS(store_indices, "The CAGRA top_1_nn backend always stores indices");
      const auto* index = tuning.cagra.index;
      RAFT_EXPECTS(
        index != nullptr && index->built(),
        "The CAGRA top_1_nn backend requires a built index in Top1nnTuning::cagra.index");
      RAFT_EXPECTS(
        index->size() == static_cast<int64_t>(n) && index->dim() == static_cast<int64_t>(k),
        "The CAGRA index does not match the candidate set (n, k) of this invocation");
      RAFT_EXPECTS(x != nullptr && y != nullptr && m > IdxT{0} && n > IdxT{0} && k > IdxT{0},
                   "Requested top_1_nn backend is unavailable for this invocation");
    } else {
      RAFT_FAIL("The CAGRA top_1_nn backend requires float data");
    }
  } else {
    RAFT_EXPECTS(detail::is_top_1_nn_backend_available(resolved, x, y, m, n, k, metric),
                 "Requested top_1_nn backend is unavailable for this invocation");
  }

  plan.available = true;
  plan.backend   = resolved;
  plan.workspace_bytes =
    top_1_nn_workspace_size<DataT, IdxT>(m, n, k, tuning, resolved, store_indices || plan.refine);
  plan.workspace_alignment =
    resolved == detail::Top1nnBackend::Cutile
      ? std::size_t{16}
      : (resolved == detail::Top1nnBackend::Unfused
           ? std::max(alignof(DataT), alignof(raft::KeyValuePair<IdxT, DataT>))
           : alignof(int));
  if (const auto label_bytes = detail::refine_label_bytes<DataT>(plan); label_bytes > 0) {
    plan.workspace_bytes =
      detail::checked_top_1_nn_workspace_add(label_bytes, plan.workspace_bytes);
    plan.workspace_alignment = std::max<std::size_t>(16, plan.workspace_alignment);
  }
  if (resolved == detail::Top1nnBackend::Cutile || resolved == detail::Top1nnBackend::Cagra) {
    using DistanceT                 = detail::top_1_nn_distance_t<DataT>;
    constexpr std::size_t alignment = 16;
    if (store_indices) {
      const auto index_bytes = detail::checked_top_1_nn_workspace_multiply(
        detail::checked_top_1_nn_extent(m), sizeof(IdxT));
      const auto padding   = (alignment - index_bytes % alignment) % alignment;
      plan.distance_offset = detail::checked_top_1_nn_workspace_add(index_bytes, padding);
    } else {
      plan.distance_offset = 0;
    }
    plan.output_bytes = detail::checked_top_1_nn_workspace_add(
      plan.distance_offset,
      detail::checked_top_1_nn_workspace_multiply(detail::checked_top_1_nn_extent(m),
                                                  sizeof(DistanceT)));
    plan.output_alignment = alignment;
    plan.output_layout    = detail::Top1nnOutputLayout::Separate;
    plan.norm_alignment   = alignment;
    plan.norm_policy = resolved == detail::Top1nnBackend::Cagra ? detail::Top1nnNormPolicy::None
                       : std::is_same_v<DataT, float>           ? detail::Top1nnNormPolicy::Tf32
                                                                : detail::Top1nnNormPolicy::Native;
  } else {
    plan.output_bytes = detail::checked_top_1_nn_workspace_multiply(
      detail::checked_top_1_nn_extent(m), sizeof(raft::KeyValuePair<IdxT, DataT>));
    plan.output_alignment = alignof(raft::KeyValuePair<IdxT, DataT>);
    plan.norm_alignment   = alignof(DataT);
  }
  return plan;
}

template <typename DataT, typename IdxT, typename OutputT, typename NormT>
void top_1_nn(raft::resources const& handle,
              OutputT output,
              const DataT* x,
              const DataT* y,
              const NormT* xn,
              const NormT* yn,
              IdxT m,
              IdxT n,
              IdxT k,
              const detail::Top1nnTuning& tuning,
              void* workspace,
              std::size_t workspace_bytes,
              bool sqrt,
              bool init_out_buffer,
              bool is_row_major,
              cuvs::distance::DistanceType metric,
              float metric_arg,
              const detail::Top1nnPlan<IdxT>& plan)
{
  RAFT_EXPECTS(plan.available, "top_1_nn requires an available plan");
  RAFT_EXPECTS(plan.x == x && plan.y == y && plan.m == m && plan.n == n && plan.k == k &&
                 plan.metric == metric && plan.tuning.unfused.row_tile == tuning.unfused.row_tile &&
                 plan.tuning.unfused.candidate_tile == tuning.unfused.candidate_tile &&
                 plan.tuning.cagra.index == tuning.cagra.index,
               "top_1_nn plan does not match this invocation");
  RAFT_EXPECTS(is_row_major, "top_1_nn only supports row-major inputs");
  RAFT_EXPECTS(m > 0 && n > 0 && k > 0, "top_1_nn requires positive m, n, and k");
  RAFT_EXPECTS(detail::is_top_1_nn_metric_supported(plan.backend, metric),
               "Selected top_1_nn backend does not support the requested metric");
  RAFT_EXPECTS(x != nullptr && y != nullptr, "top_1_nn requires non-null input buffers");
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::InnerProduct ||
                 plan.norm_policy == detail::Top1nnNormPolicy::None ||
                 (xn != nullptr && yn != nullptr),
               "top_1_nn requires non-null norm buffers for the requested metric");
  using output_type = std::remove_cvref_t<OutputT>;
  constexpr bool is_separate_output =
    std::is_same_v<output_type, typename detail::Top1nnOutputTypes<DataT, IdxT>::separate>;
  constexpr bool is_kvp_output =
    std::is_same_v<output_type, typename detail::Top1nnOutputTypes<DataT, IdxT>::kvp>;
  bool output_stores_indices = is_kvp_output;
  if constexpr (is_separate_output) { output_stores_indices = output.nearest_idx != nullptr; }
  RAFT_EXPECTS(output_stores_indices == plan.store_indices,
               "top_1_nn output index requirement does not match the invocation plan");
  RAFT_EXPECTS(plan.workspace_bytes == 0 || workspace != nullptr,
               "top_1_nn requires a workspace buffer for the selected backend");
  RAFT_EXPECTS(workspace_bytes >= plan.workspace_bytes,
               "top_1_nn workspace is too small for the selected backend");
  RAFT_EXPECTS((!plan.refine || std::is_same_v<DataT, float>),
               "Accurate top_1_nn distances are currently refined only for float data");
  if constexpr (std::is_same_v<DataT, float>) {
    if (plan.refine) {
      // The refinement overwrites every distance, so it cannot merge with an existing output.
      RAFT_EXPECTS(init_out_buffer,
                   "Accurate top_1_nn distances cannot accumulate into an initialized output");
      using KeyValueT          = raft::KeyValuePair<IdxT, DataT>;
      const auto label_bytes   = detail::refine_label_bytes<DataT>(plan);
      auto label_plan          = plan;
      label_plan.refine        = false;
      label_plan.store_indices = true;
      label_plan.workspace_bytes -= label_bytes;
      auto* labels = workspace;
      auto* label_workspace =
        workspace == nullptr ? nullptr : static_cast<char*>(workspace) + label_bytes;
      // The label pass: the plain 1-NN with indices, into label_output.
      auto find_nearest = [&](auto label_output) {
        top_1_nn(handle,
                 label_output,
                 x,
                 y,
                 xn,
                 yn,
                 m,
                 n,
                 k,
                 tuning,
                 label_workspace,
                 workspace_bytes - label_bytes,
                 sqrt,
                 true,
                 is_row_major,
                 metric,
                 metric_arg,
                 label_plan);
      };
      if constexpr (is_separate_output) {
        // Separate (cuTile): indices in the caller's array or the workspace; the TF32 distances in
        // nearest_dist are overwritten by the refinement.
        auto* indices = plan.store_indices ? output.nearest_idx : static_cast<IdxT*>(labels);
        find_nearest(Top1nnOutput<IdxT, DataT>{indices, output.nearest_dist});
        detail::refine_distance(handle, x, y, indices, output.nearest_dist, m, k, sqrt);
      } else if constexpr (is_kvp_output) {
        // Key-value pairs: the refinement reads each key and overwrites its value in place.
        find_nearest(output);
        detail::refine_distance(handle, x, y, output, output, m, k, sqrt);
      } else {
        // Scalar distances: the backend finds the candidates as key-value pairs in the workspace.
        auto* pairs = static_cast<KeyValueT*>(labels);
        find_nearest(pairs);
        detail::refine_distance(handle, x, y, pairs, output, m, k, sqrt);
      }
      return;
    }
  }
  constexpr bool is_scalar_output =
    std::is_same_v<output_type, typename detail::Top1nnOutputTypes<DataT, IdxT>::scalar>;
  if constexpr (is_scalar_output && std::is_same_v<IdxT, int>) {
    // Scalar outputs store no indices; forward to int64_t to reuse its compiled kernels.
    detail::Top1nnPlan<int64_t> plan64{};
    plan64.available           = plan.available;
    plan64.requested_backend   = plan.requested_backend;
    plan64.backend             = plan.backend;
    plan64.output_layout       = plan.output_layout;
    plan64.norm_policy         = plan.norm_policy;
    plan64.norm_alignment      = plan.norm_alignment;
    plan64.output_bytes        = plan.output_bytes;
    plan64.output_alignment    = plan.output_alignment;
    plan64.distance_offset     = plan.distance_offset;
    plan64.workspace_bytes     = plan.workspace_bytes;
    plan64.workspace_alignment = plan.workspace_alignment;
    plan64.store_indices       = plan.store_indices;
    plan64.refine              = plan.refine;
    plan64.tf32_assignment     = plan.tf32_assignment;
    plan64.x                   = plan.x;
    plan64.y                   = plan.y;
    plan64.m                   = static_cast<int64_t>(plan.m);
    plan64.n                   = static_cast<int64_t>(plan.n);
    plan64.k                   = static_cast<int64_t>(plan.k);
    plan64.metric              = plan.metric;
    plan64.tuning              = plan.tuning;
    top_1_nn<DataT, int64_t, output_type, NormT>(handle,
                                                 output,
                                                 x,
                                                 y,
                                                 xn,
                                                 yn,
                                                 static_cast<int64_t>(m),
                                                 static_cast<int64_t>(n),
                                                 static_cast<int64_t>(k),
                                                 tuning,
                                                 workspace,
                                                 workspace_bytes,
                                                 sqrt,
                                                 init_out_buffer,
                                                 is_row_major,
                                                 metric,
                                                 metric_arg,
                                                 plan64);
    return;
  } else {
    switch (plan.backend) {
      case detail::Top1nnBackend::Auto:
        RAFT_FAIL("top_1_nn plan did not resolve its automatic backend policy");
      case detail::Top1nnBackend::Cutile:
#if CUVS_CUTILE_ENABLED
        detail::top_1_nn_cutile(
          handle, output, x, y, xn, yn, m, n, k, workspace, sqrt, init_out_buffer, metric);
#else
        RAFT_FAIL("Requested cuTile fused 1-NN backend was not built");
#endif
        return;
      case detail::Top1nnBackend::Cutlass:
        detail::top_1_nn_legacy_fused(handle,
                                      output,
                                      x,
                                      y,
                                      xn,
                                      yn,
                                      m,
                                      n,
                                      k,
                                      workspace,
                                      sqrt,
                                      init_out_buffer,
                                      is_row_major,
                                      metric,
                                      metric_arg);
        return;
      case detail::Top1nnBackend::Cagra:
        detail::top_1_nn_cagra<DataT, IdxT>(
          handle, output, x, m, workspace, sqrt, *plan.tuning.cagra.index);
        return;
      case detail::Top1nnBackend::Unfused:
        detail::top_1_nn_unfused(handle,
                                 output,
                                 x,
                                 y,
                                 xn,
                                 yn,
                                 m,
                                 n,
                                 k,
                                 tuning,
                                 workspace,
                                 workspace_bytes,
                                 sqrt,
                                 init_out_buffer,
                                 is_row_major,
                                 metric,
                                 metric_arg,
                                 !plan.tf32_assignment);
        return;
    }
    RAFT_FAIL("Unknown top_1_nn backend");
  }
}

/** @} */

}  // namespace distance
}  // namespace cuvs

#endif
