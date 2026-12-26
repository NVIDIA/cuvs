/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "top_1_nn.cuh"
#if CUVS_CUTILE_ENABLED
#include "detail/fused_distance_nn/cutile/fused_1nn_tile.hpp"
#endif

#include <raft/core/error.hpp>
#include <raft/core/resource/device_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::distance {

namespace {

inline std::size_t checked_multiply(std::size_t lhs, std::size_t rhs)
{
  RAFT_EXPECTS(rhs == 0 || lhs <= std::numeric_limits<std::size_t>::max() / rhs,
               "top_1_nn workspace size overflowed");
  return lhs * rhs;
}

inline std::size_t checked_add(std::size_t lhs, std::size_t rhs)
{
  RAFT_EXPECTS(lhs <= std::numeric_limits<std::size_t>::max() - rhs,
               "top_1_nn workspace size overflowed");
  return lhs + rhs;
}

template <typename IdxT>
std::size_t checked_extent(IdxT value)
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

template <typename IdxT>
bool is_half_backend_available(detail::Top1nnBackend backend,
                               const half* x,
                               const half* y,
                               IdxT m,
                               IdxT n,
                               IdxT k,
                               DistanceType metric)
{
  if (backend == detail::Top1nnBackend::Auto) { return false; }
  if (!detail::is_top_1_nn_metric_supported(backend, metric)) { return false; }
  if (x == nullptr || y == nullptr || m <= IdxT{0} || n <= IdxT{0} || k <= IdxT{0}) {
    return false;
  }
  if (backend == detail::Top1nnBackend::Cutile) {
#if CUVS_CUTILE_ENABLED
    return detail::is_fused_1nn_tile_available(x, y, m, n, k, metric);
#endif
  }
  return false;
}

template <typename IdxT>
std::size_t half_workspace_size_impl(IdxT m,
                                     IdxT n,
                                     IdxT k,
                                     const detail::Top1nnTuning& tuning,
                                     detail::Top1nnBackend backend,
                                     bool store_indices)
{
  const auto rows                        = checked_extent(m);
  [[maybe_unused]] const auto candidates = checked_extent(n);
  [[maybe_unused]] const auto features   = checked_extent(k);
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
          return checked_multiply(detail::fused_1nn_cutile_index_workspace_rows<half>(m),
                                  sizeof(int));
        }
      }
#endif
      return 0;
    case detail::Top1nnBackend::Cutlass: return checked_multiply(rows, sizeof(int));
    case detail::Top1nnBackend::Unfused: {
      RAFT_EXPECTS(tuning.unfused.row_tile > 0 && tuning.unfused.candidate_tile > 0,
                   "Unfused top_1_nn tile dimensions must be positive");
      const auto row_tile       = std::min(tuning.unfused.row_tile, rows);
      const auto candidate_tile = std::min(tuning.unfused.candidate_tile, candidates);
      const auto distance_bytes =
        checked_multiply(checked_multiply(row_tile, candidate_tile), sizeof(half));
      using KeyValueT = raft::KeyValuePair<IdxT, half>;
      const auto candidate_bytes =
        candidate_tile < candidates ? checked_multiply(row_tile, sizeof(KeyValueT)) : 0;
      auto candidate_offset = distance_bytes;
      if (candidate_bytes != 0) {
        constexpr auto alignment = alignof(KeyValueT);
        const auto padding       = alignment - distance_bytes % alignment;
        candidate_offset         = checked_add(distance_bytes, padding);
      }
      return checked_add(candidate_offset, candidate_bytes);
    }
    case detail::Top1nnBackend::Cagra: return checked_multiply(rows, sizeof(uint32_t));
  }
  RAFT_FAIL("Unknown top_1_nn backend");
}

template <typename IdxT>
detail::Top1nnPlan<IdxT> half_probe_impl(raft::resources const& handle,
                                         const half* x,
                                         const half* y,
                                         IdxT m,
                                         IdxT n,
                                         IdxT k,
                                         const detail::Top1nnTuning& tuning,
                                         DistanceType metric,
                                         detail::Top1nnBackend requested_backend,
                                         bool store_indices,
                                         bool accurate_distances)
{
  (void)accurate_distances;
  checked_extent(m);
  checked_extent(n);
  checked_extent(k);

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

  auto resolved = requested_backend;
  if (requested_backend == detail::Top1nnBackend::Auto) {
    const auto prop = raft::resource::get_device_properties(handle);
    resolved        = detail::legacy_top_1_nn_backend(prop.major, m, n, metric);
    if (!is_half_backend_available(resolved, x, y, m, n, k, metric)) { return plan; }
  } else if (resolved == detail::Top1nnBackend::Cagra) {
    RAFT_FAIL("The CAGRA top_1_nn backend requires float data");
  } else {
    RAFT_EXPECTS(is_half_backend_available(resolved, x, y, m, n, k, metric),
                 "Requested top_1_nn backend is unavailable for this invocation");
  }

  plan.available       = true;
  plan.backend         = resolved;
  plan.workspace_bytes = half_workspace_size_impl<IdxT>(m, n, k, tuning, resolved, store_indices);
  plan.workspace_alignment =
    resolved == detail::Top1nnBackend::Cutile
      ? std::size_t{16}
      : (resolved == detail::Top1nnBackend::Unfused
           ? std::max(alignof(half), alignof(raft::KeyValuePair<IdxT, half>))
           : alignof(int));
  if (resolved == detail::Top1nnBackend::Cutile || resolved == detail::Top1nnBackend::Cagra) {
    using DistanceT                 = detail::top_1_nn_distance_t<half>;
    constexpr std::size_t alignment = 16;
    if (store_indices) {
      const auto index_bytes = checked_multiply(checked_extent(m), sizeof(IdxT));
      const auto padding     = (alignment - index_bytes % alignment) % alignment;
      plan.distance_offset   = checked_add(index_bytes, padding);
    } else {
      plan.distance_offset = 0;
    }
    plan.output_bytes =
      checked_add(plan.distance_offset, checked_multiply(checked_extent(m), sizeof(DistanceT)));
    plan.output_alignment = alignment;
    plan.output_layout    = detail::Top1nnOutputLayout::Separate;
    plan.norm_alignment   = alignment;
    plan.norm_policy      = detail::Top1nnNormPolicy::Native;
  } else {
    plan.output_bytes = checked_multiply(checked_extent(m), sizeof(raft::KeyValuePair<IdxT, half>));
    plan.output_alignment = alignof(raft::KeyValuePair<IdxT, half>);
    plan.norm_alignment   = alignof(half);
  }
  return plan;
}

template <typename IdxT>
void half_top_1_nn_impl(raft::resources const& handle,
                        typename detail::Top1nnOutputTypes<half, IdxT>::separate output,
                        const half* x,
                        const half* y,
                        const float* xn,
                        const float* yn,
                        IdxT m,
                        IdxT n,
                        IdxT k,
                        const detail::Top1nnTuning& tuning,
                        void* workspace,
                        std::size_t workspace_bytes,
                        bool sqrt,
                        bool init_out_buffer,
                        bool is_row_major,
                        DistanceType metric,
                        float metric_arg,
                        const detail::Top1nnPlan<IdxT>& plan)
{
  (void)metric_arg;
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
  RAFT_EXPECTS(metric == DistanceType::InnerProduct ||
                 plan.norm_policy == detail::Top1nnNormPolicy::None ||
                 (xn != nullptr && yn != nullptr),
               "top_1_nn requires non-null norm buffers for the requested metric");
  const bool output_stores_indices = output.nearest_idx != nullptr;
  RAFT_EXPECTS(output_stores_indices == plan.store_indices,
               "top_1_nn output index requirement does not match the invocation plan");
  RAFT_EXPECTS(plan.workspace_bytes == 0 || workspace != nullptr,
               "top_1_nn requires a workspace buffer for the selected backend");
  RAFT_EXPECTS(workspace_bytes >= plan.workspace_bytes,
               "top_1_nn workspace is too small for the selected backend");
  RAFT_EXPECTS(!plan.refine,
               "Accurate top_1_nn distances are currently refined only for float data");

  switch (plan.backend) {
    case detail::Top1nnBackend::Auto:
      RAFT_FAIL("top_1_nn plan did not resolve its automatic backend policy");
    case detail::Top1nnBackend::Cutile:
#if CUVS_CUTILE_ENABLED
      RAFT_EXPECTS(init_out_buffer,
                   "cuTile top_1_nn does not support accumulating into an initialized output");
      detail::launch_fused_1nn_tile<half, IdxT>(handle,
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
#else
      RAFT_FAIL("Requested cuTile fused 1-NN backend was not built");
#endif
      return;
    case detail::Top1nnBackend::Cutlass:
      RAFT_FAIL(
        "Legacy fused top_1_nn requires matching norm types and native KVP or scalar output");
    case detail::Top1nnBackend::Cagra: RAFT_FAIL("The CAGRA top_1_nn backend requires float data");
    case detail::Top1nnBackend::Unfused:
      RAFT_FAIL("Unfused top_1_nn requires matching norm types and native KVP or scalar output");
  }
  RAFT_FAIL("Unknown top_1_nn backend");
}

}  // namespace

template <>
CUVS_EXPORT std::size_t top_1_nn_workspace_size<half, int>(int m,
                                                           int n,
                                                           int k,
                                                           const detail::Top1nnTuning& tuning,
                                                           detail::Top1nnBackend backend,
                                                           bool store_indices)
{
  return half_workspace_size_impl<int>(m, n, k, tuning, backend, store_indices);
}

template <>
CUVS_EXPORT std::size_t top_1_nn_workspace_size<half, int64_t>(int64_t m,
                                                               int64_t n,
                                                               int64_t k,
                                                               const detail::Top1nnTuning& tuning,
                                                               detail::Top1nnBackend backend,
                                                               bool store_indices)
{
  return half_workspace_size_impl<int64_t>(m, n, k, tuning, backend, store_indices);
}

template <>
CUVS_EXPORT detail::Top1nnPlan<int> probe_top_1_nn<half, int>(raft::resources const& handle,
                                                              const half* x,
                                                              const half* y,
                                                              int m,
                                                              int n,
                                                              int k,
                                                              const detail::Top1nnTuning& tuning,
                                                              DistanceType metric,
                                                              detail::Top1nnBackend backend,
                                                              bool store_indices,
                                                              bool accurate_distances)
{
  return half_probe_impl<int>(
    handle, x, y, m, n, k, tuning, metric, backend, store_indices, accurate_distances);
}

template <>
CUVS_EXPORT detail::Top1nnPlan<int64_t> probe_top_1_nn<half, int64_t>(
  raft::resources const& handle,
  const half* x,
  const half* y,
  int64_t m,
  int64_t n,
  int64_t k,
  const detail::Top1nnTuning& tuning,
  DistanceType metric,
  detail::Top1nnBackend backend,
  bool store_indices,
  bool accurate_distances)
{
  return half_probe_impl<int64_t>(
    handle, x, y, m, n, k, tuning, metric, backend, store_indices, accurate_distances);
}

template <>
CUVS_EXPORT void
top_1_nn<half, int, typename detail::Top1nnOutputTypes<half, int>::separate, float>(
  raft::resources const& handle,
  typename detail::Top1nnOutputTypes<half, int>::separate output,
  const half* x,
  const half* y,
  const float* xn,
  const float* yn,
  int m,
  int n,
  int k,
  const detail::Top1nnTuning& tuning,
  void* workspace,
  std::size_t workspace_bytes,
  bool sqrt,
  bool init_out_buffer,
  bool is_row_major,
  DistanceType metric,
  float metric_arg,
  const detail::Top1nnPlan<int>& plan)
{
  half_top_1_nn_impl<int>(handle,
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
                          plan);
}

template <>
CUVS_EXPORT void
top_1_nn<half, int64_t, typename detail::Top1nnOutputTypes<half, int64_t>::separate, float>(
  raft::resources const& handle,
  typename detail::Top1nnOutputTypes<half, int64_t>::separate output,
  const half* x,
  const half* y,
  const float* xn,
  const float* yn,
  int64_t m,
  int64_t n,
  int64_t k,
  const detail::Top1nnTuning& tuning,
  void* workspace,
  std::size_t workspace_bytes,
  bool sqrt,
  bool init_out_buffer,
  bool is_row_major,
  DistanceType metric,
  float metric_arg,
  const detail::Top1nnPlan<int64_t>& plan)
{
  half_top_1_nn_impl<int64_t>(handle,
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
                              plan);
}

}  // namespace cuvs::distance
