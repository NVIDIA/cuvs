/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/top_1_nn_cagra.cuh"
#include "detail/top_1_nn_float_kernels.hpp"
#include "top_1_nn.cuh"
#include "top_1_nn_double_kernels.hpp"

#if CUVS_CUTILE_ENABLED
#include "detail/fused_distance_nn/cutile/fused_1nn_tile.hpp"
#endif

#include <raft/core/error.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/core/resources.hpp>

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::distance {

namespace {

inline std::size_t checked_mul(std::size_t lhs, std::size_t rhs)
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
std::size_t checked_ext(IdxT value)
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
bool is_float_backend_available(detail::Top1nnBackend backend,
                                const float* x,
                                const float* y,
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
  switch (backend) {
    case detail::Top1nnBackend::Cutile:
#if CUVS_CUTILE_ENABLED
      return detail::is_fused_1nn_tile_available(x, y, m, n, k, metric);
#else
      return false;
#endif
    case detail::Top1nnBackend::Cutlass:
    case detail::Top1nnBackend::Unfused: return true;
    case detail::Top1nnBackend::Cagra:
    case detail::Top1nnBackend::Auto: return false;
  }
  return false;
}

template <typename IdxT>
std::size_t refine_label_bytes_float(const detail::Top1nnPlan<IdxT>& plan)
{
  if (!plan.refine || plan.store_indices) { return 0; }
  constexpr std::size_t alignment = 16;
  const std::size_t label_size    = plan.backend == detail::Top1nnBackend::Cutile
                                      ? sizeof(IdxT)
                                      : sizeof(raft::KeyValuePair<IdxT, float>);
  const auto bytes                = checked_mul(checked_ext(plan.m), label_size);
  return checked_add(bytes, alignment - 1) / alignment * alignment;
}

template <typename IdxT>
std::size_t unfused_total_bytes(IdxT m, IdxT n, const detail::Top1nnTuning& tuning)
{
  const auto rows       = checked_ext(m);
  const auto candidates = checked_ext(n);
  RAFT_EXPECTS(tuning.unfused.row_tile > 0 && tuning.unfused.candidate_tile > 0,
               "Unfused top_1_nn tile dimensions must be positive");
  const auto row_tile       = std::min(tuning.unfused.row_tile, rows);
  const auto candidate_tile = std::min(tuning.unfused.candidate_tile, candidates);
  const auto distance_bytes = checked_mul(checked_mul(row_tile, candidate_tile), sizeof(float));
  using KeyValueT           = raft::KeyValuePair<IdxT, float>;
  const auto candidate_bytes =
    candidate_tile < candidates ? checked_mul(row_tile, sizeof(KeyValueT)) : 0;
  auto candidate_offset = distance_bytes;
  if (candidate_bytes != 0) {
    constexpr auto alignment = alignof(KeyValueT);
    const auto padding       = alignment - distance_bytes % alignment;
    candidate_offset         = checked_add(distance_bytes, padding);
  }
  return checked_add(candidate_offset, candidate_bytes);
}

template <typename DataT, typename IdxT>
std::size_t float_workspace_size_impl(IdxT m,
                                      IdxT n,
                                      IdxT k,
                                      const detail::Top1nnTuning& tuning,
                                      detail::Top1nnBackend backend,
                                      [[maybe_unused]] bool store_indices)
{
  const auto rows                        = checked_ext(m);
  [[maybe_unused]] const auto candidates = checked_ext(n);
  [[maybe_unused]] const auto features   = checked_ext(k);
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
          return checked_mul(detail::fused_1nn_cutile_index_workspace_rows<float>(m), sizeof(int));
        }
      }
#endif
      return 0;
    case detail::Top1nnBackend::Cutlass: return checked_mul(rows, sizeof(int));
    case detail::Top1nnBackend::Unfused: return unfused_total_bytes(m, n, tuning);
    case detail::Top1nnBackend::Cagra: return checked_mul(rows, sizeof(uint32_t));
  }
  RAFT_FAIL("Unknown top_1_nn backend");
}

template <typename DataT, typename IdxT>
detail::Top1nnPlan<IdxT> float_probe_impl(raft::resources const& handle,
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
  checked_ext(m);
  checked_ext(n);
  checked_ext(k);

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
    plan.refine = (metric == DistanceType::L2Expanded || metric == DistanceType::L2SqrtExpanded);
    constexpr IdxT kMinTf32Features = 16;
    plan.tf32_assignment            = plan.refine && k >= kMinTf32Features;
  }

  auto resolved = requested_backend;
  if (requested_backend == detail::Top1nnBackend::Auto) {
    bool use_cutile = false;
#if CUDART_VERSION >= 13000
    use_cutile = plan.tf32_assignment &&
                 is_float_backend_available(detail::Top1nnBackend::Cutile, x, y, m, n, k, metric);
#endif
    if (use_cutile) {
      resolved = detail::Top1nnBackend::Cutile;
    } else {
      const auto prop = raft::resource::get_device_properties(handle);
      resolved        = detail::legacy_top_1_nn_backend(prop.major, m, n, metric);
    }
    if (!is_float_backend_available(resolved, x, y, m, n, k, metric)) { return plan; }
  } else if (resolved == detail::Top1nnBackend::Cagra) {
    RAFT_EXPECTS(detail::is_top_1_nn_metric_supported(resolved, metric),
                 "The CAGRA top_1_nn backend supports L2Expanded and L2SqrtExpanded only");
    RAFT_EXPECTS(store_indices, "The CAGRA top_1_nn backend always stores indices");
    const auto* index = tuning.cagra.index;
    RAFT_EXPECTS(index != nullptr && index->built(),
                 "The CAGRA top_1_nn backend requires a built index in Top1nnTuning::cagra.index");
    RAFT_EXPECTS(
      index->size() == static_cast<int64_t>(n) && index->dim() == static_cast<int64_t>(k),
      "The CAGRA index does not match the candidate set (n, k) of this invocation");
    RAFT_EXPECTS(x != nullptr && y != nullptr && m > IdxT{0} && n > IdxT{0} && k > IdxT{0},
                 "Requested top_1_nn backend is unavailable for this invocation");
  } else {
    RAFT_EXPECTS(is_float_backend_available(resolved, x, y, m, n, k, metric),
                 "Requested top_1_nn backend is unavailable for this invocation");
  }

  plan.available = true;
  plan.backend   = resolved;
  plan.workspace_bytes =
    top_1_nn_workspace_size<float, IdxT>(m, n, k, tuning, resolved, store_indices || plan.refine);
  plan.workspace_alignment =
    resolved == detail::Top1nnBackend::Cutile
      ? std::size_t{16}
      : (resolved == detail::Top1nnBackend::Unfused
           ? std::max(alignof(float), alignof(raft::KeyValuePair<IdxT, float>))
           : alignof(int));
  if (const auto label_bytes = refine_label_bytes_float(plan); label_bytes > 0) {
    plan.workspace_bytes     = checked_add(label_bytes, plan.workspace_bytes);
    plan.workspace_alignment = std::max<std::size_t>(16, plan.workspace_alignment);
  }
  if (resolved == detail::Top1nnBackend::Cutile || resolved == detail::Top1nnBackend::Cagra) {
    constexpr std::size_t alignment = 16;
    if (store_indices) {
      const auto index_bytes = checked_mul(checked_ext(m), sizeof(IdxT));
      const auto padding     = (alignment - index_bytes % alignment) % alignment;
      plan.distance_offset   = checked_add(index_bytes, padding);
    } else {
      plan.distance_offset = 0;
    }
    plan.output_bytes =
      checked_add(plan.distance_offset, checked_mul(checked_ext(m), sizeof(float)));
    plan.output_alignment = alignment;
    plan.output_layout    = detail::Top1nnOutputLayout::Separate;
    plan.norm_alignment   = alignment;
    plan.norm_policy = resolved == detail::Top1nnBackend::Cagra ? detail::Top1nnNormPolicy::None
                                                                : detail::Top1nnNormPolicy::Tf32;
  } else {
    plan.output_bytes     = checked_mul(checked_ext(m), sizeof(raft::KeyValuePair<IdxT, float>));
    plan.output_alignment = alignof(raft::KeyValuePair<IdxT, float>);
    plan.norm_alignment   = alignof(float);
  }
  return plan;
}

template <typename DataT, typename IdxT, typename OutputT, typename NormT>
void float_top_1_nn_impl(raft::resources const& handle,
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
                         DistanceType metric,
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
  RAFT_EXPECTS(metric == DistanceType::InnerProduct ||
                 plan.norm_policy == detail::Top1nnNormPolicy::None ||
                 (xn != nullptr && yn != nullptr),
               "top_1_nn requires non-null norm buffers for the requested metric");

  using output_type = std::remove_cvref_t<OutputT>;
  constexpr bool is_separate_output =
    std::is_same_v<output_type, typename detail::Top1nnOutputTypes<float, IdxT>::separate>;
  constexpr bool is_kvp_output =
    std::is_same_v<output_type, typename detail::Top1nnOutputTypes<float, IdxT>::kvp>;
  constexpr bool is_scalar_output =
    std::is_same_v<output_type, typename detail::Top1nnOutputTypes<float, IdxT>::scalar>;

  bool output_stores_indices = is_kvp_output;
  if constexpr (is_separate_output) { output_stores_indices = output.nearest_idx != nullptr; }
  RAFT_EXPECTS(output_stores_indices == plan.store_indices,
               "top_1_nn output index requirement does not match the invocation plan");
  RAFT_EXPECTS(plan.workspace_bytes == 0 || workspace != nullptr,
               "top_1_nn requires a workspace buffer for the selected backend");
  RAFT_EXPECTS(workspace_bytes >= plan.workspace_bytes,
               "top_1_nn workspace is too small for the selected backend");

  if (plan.refine) {
    RAFT_EXPECTS(init_out_buffer,
                 "Accurate top_1_nn distances cannot accumulate into an initialized output");
    using KeyValueT          = raft::KeyValuePair<IdxT, float>;
    const auto label_bytes   = refine_label_bytes_float(plan);
    auto label_plan          = plan;
    label_plan.refine        = false;
    label_plan.store_indices = true;
    label_plan.workspace_bytes -= label_bytes;
    auto* labels = workspace;
    auto* label_workspace =
      workspace == nullptr ? nullptr : static_cast<char*>(workspace) + label_bytes;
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
    // RefineNearestKind: 0=I32, 1=I64, 2=KvpI32F32, 3=KvpI64F32
    // RefineOutKind:     0=F32, 1=KvpI32F32, 2=KvpI64F32
    constexpr bool is_i64 = std::is_same_v<IdxT, int64_t>;
    if constexpr (is_separate_output) {
      auto* indices = plan.store_indices ? output.nearest_idx : static_cast<IdxT*>(labels);
      find_nearest(Top1nnOutput<IdxT, float>{indices, output.nearest_dist});
      detail::launch_top_1_nn_float_refine(handle,
                                           x,
                                           y,
                                           indices,
                                           output.nearest_dist,
                                           static_cast<int64_t>(m),
                                           static_cast<int64_t>(k),
                                           sqrt,
                                           is_i64 ? 1 : 0,
                                           0);
    } else if constexpr (is_kvp_output) {
      find_nearest(output);
      detail::launch_top_1_nn_float_refine(handle,
                                           x,
                                           y,
                                           output,
                                           output,
                                           static_cast<int64_t>(m),
                                           static_cast<int64_t>(k),
                                           sqrt,
                                           is_i64 ? 3 : 2,
                                           is_i64 ? 2 : 1);
    } else {
      auto* pairs = static_cast<KeyValueT*>(labels);
      find_nearest(pairs);
      detail::launch_top_1_nn_float_refine(handle,
                                           x,
                                           y,
                                           pairs,
                                           output,
                                           static_cast<int64_t>(m),
                                           static_cast<int64_t>(k),
                                           sqrt,
                                           is_i64 ? 3 : 2,
                                           0);
    }
    return;
  }

  if constexpr (is_scalar_output && std::is_same_v<IdxT, int>) {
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
    top_1_nn<float, int64_t, float*, float>(handle,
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
        RAFT_EXPECTS(init_out_buffer,
                     "cuTile top_1_nn does not support accumulating into an initialized output");
        if constexpr (is_separate_output) {
          detail::launch_fused_1nn_tile<float, IdxT>(handle,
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
            "Requested cuTile fused 1-NN backend does not support these data, norm, or output "
            "types");
        }
#else
        RAFT_FAIL("Requested cuTile fused 1-NN backend was not built");
#endif
        return;
      case detail::Top1nnBackend::Cutlass:
        if constexpr (is_kvp_output || is_scalar_output) {
          detail::launch_top_1_nn_float_legacy_fused<IdxT, output_type>(handle,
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
        } else {
          RAFT_FAIL(
            "Legacy fused top_1_nn requires matching norm types and native KVP or scalar output");
        }
        return;
      case detail::Top1nnBackend::Unfused:
        if constexpr (is_kvp_output || is_scalar_output) {
          detail::launch_top_1_nn_float_unfused<IdxT, output_type>(handle,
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
        } else {
          RAFT_FAIL(
            "Unfused top_1_nn requires matching norm types and native KVP or scalar output");
        }
        return;
      case detail::Top1nnBackend::Cagra:
        RAFT_EXPECTS(init_out_buffer,
                     "CAGRA top_1_nn does not support accumulating into an initialized output");
        RAFT_EXPECTS(tuning.cagra.index != nullptr && tuning.cagra.index->built(),
                     "CAGRA top_1_nn requires a built index");
        detail::top_1_nn_cagra<float, IdxT, output_type>(
          handle, output, x, m, workspace, sqrt, *tuning.cagra.index);
        return;
    }
    RAFT_FAIL("Unknown top_1_nn backend");
  }
}

inline std::size_t checked_multiply(std::size_t lhs, std::size_t rhs)
{
  RAFT_EXPECTS(rhs == 0 || lhs <= std::numeric_limits<std::size_t>::max() / rhs,
               "top_1_nn workspace size overflowed");
  return lhs * rhs;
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
    bool use_cutile = false;
#if CUDART_VERSION >= 13000
    use_cutile = plan.tf32_assignment &&
                 is_half_backend_available(detail::Top1nnBackend::Cutile, x, y, m, n, k, metric);
#endif
    if (use_cutile) {
      resolved = detail::Top1nnBackend::Cutile;
    } else {
      const auto prop = raft::resource::get_device_properties(handle);
      resolved        = detail::legacy_top_1_nn_backend(prop.major, m, n, metric);
    }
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

template <typename IdxT>
bool is_double_backend_available(detail::Top1nnBackend backend,
                                 const double* x,
                                 const double* y,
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
  return backend == detail::Top1nnBackend::Cutlass || backend == detail::Top1nnBackend::Unfused;
}

template <typename IdxT>
struct UnfusedDoubleLayout {
  IdxT row_tile                = 0;
  IdxT candidate_tile          = 0;
  std::size_t candidate_offset = 0;
  std::size_t candidate_bytes  = 0;
  std::size_t total_bytes      = 0;
};

template <typename IdxT>
UnfusedDoubleLayout<IdxT> make_unfused_double_layout(IdxT m,
                                                     IdxT n,
                                                     const detail::Top1nnTuning& tuning)
{
  const auto rows       = checked_ext(m);
  const auto candidates = checked_ext(n);
  RAFT_EXPECTS(tuning.unfused.row_tile > 0 && tuning.unfused.candidate_tile > 0,
               "Unfused top_1_nn tile dimensions must be positive");
  const auto row_tile       = std::min(tuning.unfused.row_tile, rows);
  const auto candidate_tile = std::min(tuning.unfused.candidate_tile, candidates);
  const auto distance_bytes = checked_mul(checked_mul(row_tile, candidate_tile), sizeof(double));
  using KeyValueT           = raft::KeyValuePair<IdxT, double>;
  const auto candidate_bytes =
    candidate_tile < candidates ? checked_mul(row_tile, sizeof(KeyValueT)) : 0;
  auto candidate_offset = distance_bytes;
  if (candidate_bytes != 0) {
    constexpr auto alignment = alignof(KeyValueT);
    const auto padding       = alignment - distance_bytes % alignment;
    candidate_offset         = checked_add(distance_bytes, padding);
  }
  return UnfusedDoubleLayout<IdxT>{static_cast<IdxT>(row_tile),
                                   static_cast<IdxT>(candidate_tile),
                                   candidate_offset,
                                   candidate_bytes,
                                   checked_add(candidate_offset, candidate_bytes)};
}

void run_double_legacy_fused(raft::resources const& handle,
                             void* output,
                             const double* x,
                             const double* y,
                             const double* xn,
                             const double* yn,
                             int64_t m,
                             int64_t n,
                             int64_t k,
                             void* workspace,
                             bool sqrt,
                             bool init_out_buffer,
                             DistanceType metric,
                             uint8_t out_kind)
{
  const auto stream = raft::resource::get_cuda_stream(handle);
  RAFT_CUDA_TRY(
    cudaMemsetAsync(workspace, 0, sizeof(int) * static_cast<std::size_t>(m), stream.get()));
  if (init_out_buffer) {
    RAFT_CUDA_TRY(detail::launch_top_1_nn_double_init(output, m, out_kind, stream.get()));
  }
  if (n == 0) { return; }

  const uint8_t mode_code = metric == DistanceType::CosineExpanded ? 2 : (sqrt ? 1 : 0);
  if (detail::top_1_nn_double_is_sm80_plus()) {
    detail::launch_top_1_nn_double_cutlass(x,
                                           y,
                                           xn,
                                           yn,
                                           m,
                                           n,
                                           k,
                                           output,
                                           out_kind,
                                           static_cast<int*>(workspace),
                                           mode_code,
                                           stream.get());
  } else {
    const bool is_skinny    = k < 32;
    const std::size_t bytes = sizeof(double) * static_cast<std::size_t>(k);
    const auto px           = reinterpret_cast<std::uintptr_t>(x);
    const auto py           = reinterpret_cast<std::uintptr_t>(y);
    const int veclen        = (bytes % 16 == 0 && px % 16 == 0 && py % 16 == 0) ? 2 : 1;
    RAFT_CUDA_TRY(detail::launch_top_1_nn_double_simt(output,
                                                      x,
                                                      y,
                                                      xn,
                                                      yn,
                                                      m,
                                                      n,
                                                      k,
                                                      static_cast<int*>(workspace),
                                                      out_kind,
                                                      mode_code,
                                                      veclen,
                                                      is_skinny,
                                                      stream.get()));
  }
}

template <typename IdxT, typename NativeOutputT>
void run_double_unfused(raft::resources const& handle,
                        NativeOutputT* output,
                        const double* x,
                        const double* y,
                        const double* xn,
                        const double* yn,
                        IdxT m,
                        IdxT n,
                        IdxT k,
                        const detail::Top1nnTuning& tuning,
                        void* workspace,
                        std::size_t workspace_bytes,
                        bool sqrt,
                        bool init_out_buffer,
                        DistanceType metric,
                        uint8_t out_kind)
{
  RAFT_EXPECTS(metric == DistanceType::CosineExpanded || metric == DistanceType::L2Expanded ||
                 metric == DistanceType::L2SqrtExpanded,
               "Unfused top_1_nn only supports cosine and L2 distance types");
  RAFT_EXPECTS(output != nullptr, "Unfused top_1_nn requires a native output buffer");
  const auto layout = make_unfused_double_layout(m, n, tuning);
  RAFT_EXPECTS(layout.total_bytes == 0 || workspace != nullptr,
               "Unfused top_1_nn requires a workspace buffer");
  RAFT_EXPECTS(workspace_bytes >= layout.total_bytes,
               "Unfused top_1_nn workspace is smaller than its configured tile");

  const auto stream    = raft::resource::get_cuda_stream(handle);
  auto cublas_h        = raft::resource::get_cublas_handle(handle);
  const bool is_cosine = (metric == DistanceType::CosineExpanded);
  const double alpha   = 1.0;
  const double beta    = 0.0;

  auto* candidate_min =
    layout.candidate_bytes == 0
      ? nullptr
      : reinterpret_cast<NativeOutputT*>(static_cast<char*>(workspace) + layout.candidate_offset);

  for (IdxT row_offset = 0; row_offset < m;) {
    const auto rows = std::min(layout.row_tile, static_cast<IdxT>(m - row_offset));
    auto* row_out   = output + row_offset;
    for (IdxT candidate_offset = 0; candidate_offset < n;) {
      const auto candidates =
        std::min(layout.candidate_tile, static_cast<IdxT>(n - candidate_offset));
      auto* tile_output = candidate_offset == 0 ? row_out : candidate_min;

      const double* x_tile = x + static_cast<std::size_t>(row_offset) * static_cast<std::size_t>(k);
      const double* y_tile =
        y + static_cast<std::size_t>(candidate_offset) * static_cast<std::size_t>(k);

      RAFT_CUBLAS_TRY(cublasSetStream(cublas_h, stream.get()));
      RAFT_CUBLAS_TRY(cublasGemmEx(cublas_h,
                                   CUBLAS_OP_T,
                                   CUBLAS_OP_N,
                                   static_cast<int>(candidates),
                                   static_cast<int>(rows),
                                   static_cast<int>(k),
                                   &alpha,
                                   y_tile,
                                   CUDA_R_64F,
                                   static_cast<int>(k),
                                   x_tile,
                                   CUDA_R_64F,
                                   static_cast<int>(k),
                                   &beta,
                                   workspace,
                                   CUDA_R_64F,
                                   static_cast<int>(candidates),
                                   CUBLAS_COMPUTE_64F,
                                   CUBLAS_GEMM_DEFAULT));

      RAFT_CUDA_TRY(
        detail::launch_top_1_nn_double_reduce_min(tile_output,
                                                  static_cast<const double*>(workspace),
                                                  xn + row_offset,
                                                  yn + candidate_offset,
                                                  static_cast<int64_t>(rows),
                                                  static_cast<int64_t>(candidates),
                                                  out_kind,
                                                  is_cosine,
                                                  sqrt,
                                                  candidate_offset != 0 || init_out_buffer,
                                                  stream.get()));

      if (candidate_offset != 0) {
        RAFT_CUDA_TRY(
          detail::launch_top_1_nn_double_merge_tile(row_out,
                                                    candidate_min,
                                                    static_cast<int64_t>(rows),
                                                    static_cast<int64_t>(candidate_offset),
                                                    out_kind,
                                                    stream.get()));
      }
      candidate_offset += candidates;
    }
    row_offset += rows;
  }
}

template <typename DataT, typename IdxT>
std::size_t double_workspace_size_impl(IdxT m,
                                       IdxT n,
                                       IdxT k,
                                       const detail::Top1nnTuning& tuning,
                                       detail::Top1nnBackend backend,
                                       [[maybe_unused]] bool store_indices)
{
  const auto rows = checked_ext(m);
  checked_ext(n);
  checked_ext(k);
  switch (backend) {
    case detail::Top1nnBackend::Auto:
      RAFT_FAIL("Automatic top_1_nn workspace selection requires probe_top_1_nn");
    case detail::Top1nnBackend::Cutile: return 0;
    case detail::Top1nnBackend::Cutlass: return checked_mul(rows, sizeof(int));
    case detail::Top1nnBackend::Unfused:
      return make_unfused_double_layout(m, n, tuning).total_bytes;
    case detail::Top1nnBackend::Cagra: return checked_mul(rows, sizeof(uint32_t));
  }
  RAFT_FAIL("Unknown top_1_nn backend");
}

template <typename DataT, typename IdxT>
detail::Top1nnPlan<IdxT> double_probe_impl(raft::resources const& handle,
                                           const DataT* x,
                                           const DataT* y,
                                           IdxT m,
                                           IdxT n,
                                           IdxT k,
                                           const detail::Top1nnTuning& tuning,
                                           DistanceType metric,
                                           detail::Top1nnBackend requested_backend,
                                           bool store_indices,
                                           [[maybe_unused]] bool accurate_distances)
{
  checked_ext(m);
  checked_ext(n);
  checked_ext(k);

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
    if (!is_double_backend_available(resolved, x, y, m, n, k, metric)) { return plan; }
  } else {
    RAFT_EXPECTS(is_double_backend_available(resolved, x, y, m, n, k, metric),
                 "Requested top_1_nn backend is unavailable for this invocation");
  }

  plan.available = true;
  plan.backend   = resolved;
  plan.workspace_bytes =
    top_1_nn_workspace_size<double, IdxT>(m, n, k, tuning, resolved, store_indices);
  plan.workspace_alignment =
    resolved == detail::Top1nnBackend::Unfused
      ? std::max(alignof(double), alignof(raft::KeyValuePair<IdxT, double>))
      : alignof(int);
  plan.output_bytes     = checked_mul(checked_ext(m), sizeof(raft::KeyValuePair<IdxT, double>));
  plan.output_alignment = alignof(raft::KeyValuePair<IdxT, double>);
  plan.norm_alignment   = alignof(double);
  return plan;
}

template <typename DataT, typename IdxT, typename OutputT, typename NormT>
void double_top_1_nn_impl(raft::resources const& handle,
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
                          DistanceType metric,
                          [[maybe_unused]] float metric_arg,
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
  RAFT_EXPECTS(metric == DistanceType::InnerProduct ||
                 plan.norm_policy == detail::Top1nnNormPolicy::None ||
                 (xn != nullptr && yn != nullptr),
               "top_1_nn requires non-null norm buffers for the requested metric");
  RAFT_EXPECTS(!plan.refine,
               "Accurate top_1_nn distances are currently refined only for float data");

  using output_type = std::remove_cvref_t<OutputT>;
  constexpr bool is_kvp_output =
    std::is_same_v<output_type, typename detail::Top1nnOutputTypes<double, IdxT>::kvp>;
  constexpr bool is_scalar_output =
    std::is_same_v<output_type, typename detail::Top1nnOutputTypes<double, IdxT>::scalar>;

  RAFT_EXPECTS(is_kvp_output == plan.store_indices,
               "top_1_nn output index requirement does not match the invocation plan");
  RAFT_EXPECTS(plan.workspace_bytes == 0 || workspace != nullptr,
               "top_1_nn requires a workspace buffer for the selected backend");
  RAFT_EXPECTS(workspace_bytes >= plan.workspace_bytes,
               "top_1_nn workspace is too small for the selected backend");

  constexpr uint8_t out_kind = is_scalar_output ? 0 : (std::is_same_v<IdxT, int> ? 1 : 2);

  switch (plan.backend) {
    case detail::Top1nnBackend::Auto:
      RAFT_FAIL("top_1_nn plan did not resolve its automatic backend policy");
    case detail::Top1nnBackend::Cutile:
      RAFT_FAIL("cuTile fused 1-NN backend does not support double");
    case detail::Top1nnBackend::Cagra: RAFT_FAIL("CAGRA top_1_nn backend does not support double");
    case detail::Top1nnBackend::Cutlass:
      RAFT_EXPECTS(output != nullptr, "Legacy fused 1-NN requires a native output buffer");
      run_double_legacy_fused(handle,
                              output,
                              x,
                              y,
                              xn,
                              yn,
                              static_cast<int64_t>(m),
                              static_cast<int64_t>(n),
                              static_cast<int64_t>(k),
                              workspace,
                              sqrt,
                              init_out_buffer,
                              metric,
                              out_kind);
      return;
    case detail::Top1nnBackend::Unfused:
      run_double_unfused(handle,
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
                         metric,
                         out_kind);
      return;
  }
  RAFT_FAIL("Unknown top_1_nn backend");
}

}  // namespace

template <typename DataT, typename IdxT>
std::size_t top_1_nn_workspace_size(IdxT m,
                                    IdxT n,
                                    IdxT k,
                                    const detail::Top1nnTuning& tuning,
                                    detail::Top1nnBackend backend,
                                    bool store_indices)
{
  if constexpr (std::is_same_v<DataT, float>) {
    return float_workspace_size_impl<DataT, IdxT>(m, n, k, tuning, backend, store_indices);
  } else if constexpr (std::is_same_v<DataT, double>) {
    return double_workspace_size_impl<DataT, IdxT>(m, n, k, tuning, backend, store_indices);
  } else {
    static_assert(sizeof(DataT) == 0, "Unsupported DataT for top_1_nn_workspace_size");
  }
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
  if constexpr (std::is_same_v<DataT, float>) {
    return float_probe_impl<DataT, IdxT>(
      handle, x, y, m, n, k, tuning, metric, requested_backend, store_indices, accurate_distances);
  } else if constexpr (std::is_same_v<DataT, double>) {
    return double_probe_impl<DataT, IdxT>(
      handle, x, y, m, n, k, tuning, metric, requested_backend, store_indices, accurate_distances);
  } else {
    static_assert(sizeof(DataT) == 0, "Unsupported DataT for probe_top_1_nn");
  }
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
              DistanceType metric,
              float metric_arg,
              const detail::Top1nnPlan<IdxT>& plan)
{
  if constexpr (std::is_same_v<DataT, float>) {
    float_top_1_nn_impl<DataT, IdxT, OutputT, NormT>(handle,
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
  } else if constexpr (std::is_same_v<DataT, double>) {
    double_top_1_nn_impl<DataT, IdxT, OutputT, NormT>(handle,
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
  } else {
    static_assert(sizeof(DataT) == 0, "Unsupported DataT for top_1_nn");
  }
}

#define CUVS_INSTANTIATE_TOP_1_NN_WORKSPACE_SIZE(DataT, IdxT)            \
  template CUVS_EXPORT std::size_t top_1_nn_workspace_size<DataT, IdxT>( \
    IdxT, IdxT, IdxT, const detail::Top1nnTuning&, detail::Top1nnBackend, bool)

#define CUVS_INSTANTIATE_PROBE_TOP_1_NN(DataT, IdxT)                         \
  template CUVS_EXPORT detail::Top1nnPlan<IdxT> probe_top_1_nn<DataT, IdxT>( \
    raft::resources const&,                                                  \
    const DataT*,                                                            \
    const DataT*,                                                            \
    IdxT,                                                                    \
    IdxT,                                                                    \
    IdxT,                                                                    \
    const detail::Top1nnTuning&,                                             \
    DistanceType,                                                            \
    detail::Top1nnBackend,                                                   \
    bool,                                                                    \
    bool)

#define CUVS_INSTANTIATE_TOP_1_NN(DataT, IdxT, NormT, OutputKind)                            \
  template CUVS_EXPORT void                                                                  \
  top_1_nn<DataT, IdxT, typename detail::Top1nnOutputTypes<DataT, IdxT>::OutputKind, NormT>( \
    raft::resources const&,                                                                  \
    typename detail::Top1nnOutputTypes<DataT, IdxT>::OutputKind,                             \
    const DataT*,                                                                            \
    const DataT*,                                                                            \
    const NormT*,                                                                            \
    const NormT*,                                                                            \
    IdxT,                                                                                    \
    IdxT,                                                                                    \
    IdxT,                                                                                    \
    const detail::Top1nnTuning&,                                                             \
    void*,                                                                                   \
    std::size_t,                                                                             \
    bool,                                                                                    \
    bool,                                                                                    \
    bool,                                                                                    \
    DistanceType,                                                                            \
    float,                                                                                   \
    const detail::Top1nnPlan<IdxT>&)

CUVS_INSTANTIATE_TOP_1_NN_WORKSPACE_SIZE(float, int);
CUVS_INSTANTIATE_TOP_1_NN_WORKSPACE_SIZE(float, int64_t);

CUVS_INSTANTIATE_PROBE_TOP_1_NN(float, int);
CUVS_INSTANTIATE_PROBE_TOP_1_NN(float, int64_t);

CUVS_INSTANTIATE_TOP_1_NN(float, int, float, kvp);
CUVS_INSTANTIATE_TOP_1_NN(float, int, float, scalar);
CUVS_INSTANTIATE_TOP_1_NN(float, int, float, separate);
CUVS_INSTANTIATE_TOP_1_NN(float, int64_t, float, kvp);
CUVS_INSTANTIATE_TOP_1_NN(float, int64_t, float, scalar);
CUVS_INSTANTIATE_TOP_1_NN(float, int64_t, float, separate);

#undef CUVS_INSTANTIATE_TOP_1_NN_WORKSPACE_SIZE
#undef CUVS_INSTANTIATE_PROBE_TOP_1_NN
#undef CUVS_INSTANTIATE_TOP_1_NN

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

#define CUVS_INSTANTIATE_TOP_1_NN_WORKSPACE_SIZE(DataT, IdxT)            \
  template CUVS_EXPORT std::size_t top_1_nn_workspace_size<DataT, IdxT>( \
    IdxT, IdxT, IdxT, const detail::Top1nnTuning&, detail::Top1nnBackend, bool)

#define CUVS_INSTANTIATE_PROBE_TOP_1_NN(DataT, IdxT)                         \
  template CUVS_EXPORT detail::Top1nnPlan<IdxT> probe_top_1_nn<DataT, IdxT>( \
    raft::resources const&,                                                  \
    const DataT*,                                                            \
    const DataT*,                                                            \
    IdxT,                                                                    \
    IdxT,                                                                    \
    IdxT,                                                                    \
    const detail::Top1nnTuning&,                                             \
    DistanceType,                                                            \
    detail::Top1nnBackend,                                                   \
    bool,                                                                    \
    bool)

#define CUVS_INSTANTIATE_TOP_1_NN(DataT, IdxT, NormT, OutputKind)                            \
  template CUVS_EXPORT void                                                                  \
  top_1_nn<DataT, IdxT, typename detail::Top1nnOutputTypes<DataT, IdxT>::OutputKind, NormT>( \
    raft::resources const&,                                                                  \
    typename detail::Top1nnOutputTypes<DataT, IdxT>::OutputKind,                             \
    const DataT*,                                                                            \
    const DataT*,                                                                            \
    const NormT*,                                                                            \
    const NormT*,                                                                            \
    IdxT,                                                                                    \
    IdxT,                                                                                    \
    IdxT,                                                                                    \
    const detail::Top1nnTuning&,                                                             \
    void*,                                                                                   \
    std::size_t,                                                                             \
    bool,                                                                                    \
    bool,                                                                                    \
    bool,                                                                                    \
    DistanceType,                                                                            \
    float,                                                                                   \
    const detail::Top1nnPlan<IdxT>&)

CUVS_INSTANTIATE_TOP_1_NN_WORKSPACE_SIZE(double, int);
CUVS_INSTANTIATE_TOP_1_NN_WORKSPACE_SIZE(double, int64_t);

CUVS_INSTANTIATE_PROBE_TOP_1_NN(double, int);
CUVS_INSTANTIATE_PROBE_TOP_1_NN(double, int64_t);

CUVS_INSTANTIATE_TOP_1_NN(double, int, double, kvp);
CUVS_INSTANTIATE_TOP_1_NN(double, int, double, scalar);
CUVS_INSTANTIATE_TOP_1_NN(double, int64_t, double, kvp);
CUVS_INSTANTIATE_TOP_1_NN(double, int64_t, double, scalar);

#undef CUVS_INSTANTIATE_TOP_1_NN_WORKSPACE_SIZE
#undef CUVS_INSTANTIATE_PROBE_TOP_1_NN
#undef CUVS_INSTANTIATE_TOP_1_NN

}  // namespace cuvs::distance

#include "detail/top_1_nn_float_kernels.hpp"
#include "top_1_nn_float_internal.hpp"

#include <raft/core/error.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace cuvs::distance::detail {
namespace {

inline std::size_t checked_mul(std::size_t lhs, std::size_t rhs)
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
struct UnfusedFloatLayout {
  IdxT row_tile;
  IdxT candidate_tile;
  std::size_t candidate_offset;
  std::size_t candidate_bytes;
  std::size_t total_bytes;
};

template <typename IdxT>
UnfusedFloatLayout<IdxT> make_unfused_float_layout(IdxT m, IdxT n, const Top1nnTuning& tuning)
{
  RAFT_EXPECTS(tuning.unfused.row_tile > 0 && tuning.unfused.candidate_tile > 0,
               "Unfused top_1_nn tile dimensions must be positive");

  const auto rows           = checked_extent(m);
  const auto candidates     = checked_extent(n);
  const auto row_tile       = std::min(tuning.unfused.row_tile, rows);
  const auto candidate_tile = std::min(tuning.unfused.candidate_tile, candidates);
  const auto distance_bytes = checked_mul(checked_mul(row_tile, candidate_tile), sizeof(float));

  using KeyValueT = raft::KeyValuePair<IdxT, float>;
  const auto candidate_bytes =
    candidate_tile < candidates ? checked_mul(row_tile, sizeof(KeyValueT)) : std::size_t{0};
  auto candidate_offset = distance_bytes;
  if (candidate_bytes != 0) {
    constexpr auto alignment = alignof(KeyValueT);
    const auto padding       = alignment - distance_bytes % alignment;
    candidate_offset         = checked_add(distance_bytes, padding);
  }
  return UnfusedFloatLayout<IdxT>{static_cast<IdxT>(row_tile),
                                  static_cast<IdxT>(candidate_tile),
                                  candidate_offset,
                                  candidate_bytes,
                                  checked_add(candidate_offset, candidate_bytes)};
}

template <typename OutPtrT>
constexpr uint8_t out_kind_of()
{
  if constexpr (std::is_same_v<OutPtrT, float*>) {
    return 0;
  } else if constexpr (std::is_same_v<OutPtrT, raft::KeyValuePair<int, float>*>) {
    return 1;
  } else {
    static_assert(std::is_same_v<OutPtrT, raft::KeyValuePair<int64_t, float>*>);
    return 2;
  }
}

}  // namespace

void launch_top_1_nn_cagra_epilog(raft::resources const& handle,
                                  const uint32_t* neighbors,
                                  float* dist,
                                  void* nearest_idx,
                                  int64_t m,
                                  bool idx_is_i64,
                                  bool sqrt)
{
  if (m <= 0) { return; }
  RAFT_CUDA_TRY(
    launch_top_1_nn_float_cagra_epilog_kernel(neighbors,
                                              dist,
                                              nearest_idx,
                                              m,
                                              idx_is_i64,
                                              sqrt,
                                              raft::resource::get_cuda_stream(handle).get()));
}

void launch_top_1_nn_float_refine(raft::resources const& handle,
                                  const float* x,
                                  const float* y,
                                  const void* nearest,
                                  void* distance,
                                  int64_t m,
                                  int64_t k,
                                  bool sqrt,
                                  uint8_t nearest_kind,
                                  uint8_t out_kind)
{
  if (m <= 0) { return; }
  RAFT_CUDA_TRY(launch_top_1_nn_float_refine_kernel(x,
                                                    y,
                                                    nearest,
                                                    distance,
                                                    m,
                                                    k,
                                                    sqrt,
                                                    nearest_kind,
                                                    out_kind,
                                                    raft::resource::get_cuda_stream(handle).get()));
}

template <typename IdxT, typename OutPtrT>
void launch_top_1_nn_float_legacy_fused(raft::resources const& handle,
                                        OutPtrT output,
                                        const float* x,
                                        const float* y,
                                        const float* xn,
                                        const float* yn,
                                        IdxT m,
                                        IdxT n,
                                        IdxT k,
                                        void* workspace,
                                        bool sqrt,
                                        bool init_out_buffer,
                                        bool is_row_major,
                                        DistanceType metric,
                                        float /*metric_arg*/)
{
  RAFT_EXPECTS(metric != DistanceType::InnerProduct,
               "Legacy fused top_1_nn does not support InnerProduct");
  const bool metric_ok = metric == DistanceType::CosineExpanded ||
                         metric == DistanceType::L2Expanded ||
                         metric == DistanceType::L2SqrtExpanded;
  RAFT_EXPECTS(
    metric_ok && x != nullptr && y != nullptr && m > IdxT{0} && n > IdxT{0} && k > IdxT{0},
    "Requested legacy fused 1-NN backend is unavailable for this input");
  RAFT_EXPECTS(output != nullptr, "Legacy fused 1-NN requires a native output buffer");
  RAFT_EXPECTS(is_row_major, "fusedDistanceNN only supports row major inputs");

  constexpr uint8_t out_kind = out_kind_of<OutPtrT>();
  const auto stream          = raft::resource::get_cuda_stream(handle).get();
  const int64_t m64          = static_cast<int64_t>(m);
  const int64_t n64          = static_cast<int64_t>(n);
  const int64_t k64          = static_cast<int64_t>(k);

  RAFT_CUDA_TRY(cudaMemsetAsync(workspace, 0, sizeof(int) * static_cast<std::size_t>(m64), stream));
  if (init_out_buffer) { RAFT_CUDA_TRY(launch_top_1_nn_float_init(output, m64, out_kind, stream)); }
  if (n64 == 0) { return; }

  const std::size_t bytes = sizeof(float) * static_cast<std::size_t>(k64);
  const auto px           = reinterpret_cast<std::uintptr_t>(x);
  const auto py           = reinterpret_cast<std::uintptr_t>(y);
  int veclen              = 1;
  if (bytes % 16 == 0 && px % 16 == 0 && py % 16 == 0) {
    veclen = 4;
  } else if (bytes % 8 == 0 && px % 8 == 0 && py % 8 == 0) {
    veclen = 2;
  }

  const uint8_t mode_code = metric == DistanceType::CosineExpanded ? 2 : (sqrt ? 1 : 0);
  if (top_1_nn_float_is_sm80_plus()) {
    launch_top_1_nn_float_cutlass(x,
                                  y,
                                  xn,
                                  yn,
                                  m64,
                                  n64,
                                  k64,
                                  output,
                                  out_kind,
                                  static_cast<int*>(workspace),
                                  mode_code,
                                  veclen,
                                  stream);
  } else {
    const bool is_skinny = k64 < 32;
    RAFT_CUDA_TRY(launch_top_1_nn_float_simt(output,
                                             x,
                                             y,
                                             xn,
                                             yn,
                                             m64,
                                             n64,
                                             k64,
                                             static_cast<int*>(workspace),
                                             out_kind,
                                             mode_code,
                                             veclen,
                                             is_skinny,
                                             stream));
  }
}

template <typename IdxT, typename OutPtrT>
void launch_top_1_nn_float_unfused(raft::resources const& handle,
                                   OutPtrT output,
                                   const float* x,
                                   const float* y,
                                   const float* xn,
                                   const float* yn,
                                   IdxT m,
                                   IdxT n,
                                   IdxT k,
                                   const Top1nnTuning& tuning,
                                   void* workspace,
                                   std::size_t workspace_bytes,
                                   bool sqrt,
                                   bool init_out_buffer,
                                   bool is_row_major,
                                   DistanceType metric,
                                   float /*metric_arg*/,
                                   bool strict_fp32)
{
  RAFT_EXPECTS(metric != DistanceType::InnerProduct,
               "Unfused top_1_nn does not support InnerProduct");
  RAFT_EXPECTS(metric == DistanceType::CosineExpanded || metric == DistanceType::L2Expanded ||
                 metric == DistanceType::L2SqrtExpanded,
               "Only cosine and L2 distance types are supported");
  RAFT_EXPECTS(output != nullptr, "Unfused top_1_nn requires a native output buffer");
  RAFT_EXPECTS(is_row_major, "unfusedDistanceNN only supports row major inputs");
  const auto layout = make_unfused_float_layout(m, n, tuning);
  RAFT_EXPECTS(layout.total_bytes == 0 || workspace != nullptr,
               "Unfused top_1_nn requires a workspace buffer");
  RAFT_EXPECTS(workspace_bytes >= layout.total_bytes,
               "Unfused top_1_nn workspace is smaller than its configured tile");

  using NativeOutputT        = std::remove_pointer_t<OutPtrT>;
  constexpr uint8_t out_kind = out_kind_of<OutPtrT>();
  const auto stream          = raft::resource::get_cuda_stream(handle).get();
  auto cublas_h              = raft::resource::get_cublas_handle(handle);
  const bool is_cosine       = (metric == DistanceType::CosineExpanded);
  const float alpha          = 1.0f;
  const float beta           = 0.0f;
  const cublasComputeType_t compute_type =
    strict_fp32 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_32F_FAST_TF32;

  auto* candidate_min =
    layout.candidate_bytes == 0
      ? nullptr
      : reinterpret_cast<NativeOutputT*>(static_cast<char*>(workspace) + layout.candidate_offset);

  for (IdxT row_offset = 0; row_offset < m;) {
    const auto rows = std::min(layout.row_tile, static_cast<IdxT>(m - row_offset));
    auto* row_out   = output + row_offset;
    for (IdxT candidate_offset = 0; candidate_offset < n;) {
      const auto candidates =
        std::min(layout.candidate_tile, static_cast<IdxT>(n - candidate_offset));
      RAFT_EXPECTS(rows > 0 && candidates > 0 && k > 0,
                   "unfusedDistanceNN requires non-zero m, n, and k");
      auto* tile_output = candidate_offset == 0 ? row_out : candidate_min;

      const float* x_tile = x + static_cast<std::size_t>(row_offset) * static_cast<std::size_t>(k);
      const float* y_tile =
        y + static_cast<std::size_t>(candidate_offset) * static_cast<std::size_t>(k);

      RAFT_CUBLAS_TRY(cublasSetStream(cublas_h, stream));
      RAFT_CUBLAS_TRY(cublasGemmEx(cublas_h,
                                   CUBLAS_OP_T,
                                   CUBLAS_OP_N,
                                   static_cast<int>(candidates),
                                   static_cast<int>(rows),
                                   static_cast<int>(k),
                                   &alpha,
                                   y_tile,
                                   CUDA_R_32F,
                                   static_cast<int>(k),
                                   x_tile,
                                   CUDA_R_32F,
                                   static_cast<int>(k),
                                   &beta,
                                   workspace,
                                   CUDA_R_32F,
                                   static_cast<int>(candidates),
                                   compute_type,
                                   CUBLAS_GEMM_DEFAULT));

      RAFT_CUDA_TRY(launch_top_1_nn_float_reduce_min(tile_output,
                                                     static_cast<const float*>(workspace),
                                                     xn + row_offset,
                                                     yn + candidate_offset,
                                                     static_cast<int64_t>(rows),
                                                     static_cast<int64_t>(candidates),
                                                     out_kind,
                                                     is_cosine,
                                                     sqrt,
                                                     candidate_offset != 0 || init_out_buffer,
                                                     stream));

      if (candidate_offset != 0) {
        RAFT_CUDA_TRY(launch_top_1_nn_float_merge_tile(row_out,
                                                       candidate_min,
                                                       static_cast<int64_t>(rows),
                                                       static_cast<int64_t>(candidate_offset),
                                                       out_kind,
                                                       stream));
      }
      candidate_offset += candidates;
    }
    row_offset += rows;
  }
}

template void launch_top_1_nn_float_legacy_fused<int, raft::KeyValuePair<int, float>*>(
  raft::resources const&,
  raft::KeyValuePair<int, float>*,
  const float*,
  const float*,
  const float*,
  const float*,
  int,
  int,
  int,
  void*,
  bool,
  bool,
  bool,
  DistanceType,
  float);
template void launch_top_1_nn_float_legacy_fused<int64_t, raft::KeyValuePair<int64_t, float>*>(
  raft::resources const&,
  raft::KeyValuePair<int64_t, float>*,
  const float*,
  const float*,
  const float*,
  const float*,
  int64_t,
  int64_t,
  int64_t,
  void*,
  bool,
  bool,
  bool,
  DistanceType,
  float);
template void launch_top_1_nn_float_legacy_fused<int64_t, float*>(raft::resources const&,
                                                                  float*,
                                                                  const float*,
                                                                  const float*,
                                                                  const float*,
                                                                  const float*,
                                                                  int64_t,
                                                                  int64_t,
                                                                  int64_t,
                                                                  void*,
                                                                  bool,
                                                                  bool,
                                                                  bool,
                                                                  DistanceType,
                                                                  float);

template void launch_top_1_nn_float_unfused<int, raft::KeyValuePair<int, float>*>(
  raft::resources const&,
  raft::KeyValuePair<int, float>*,
  const float*,
  const float*,
  const float*,
  const float*,
  int,
  int,
  int,
  const Top1nnTuning&,
  void*,
  std::size_t,
  bool,
  bool,
  bool,
  DistanceType,
  float,
  bool);
template void launch_top_1_nn_float_unfused<int64_t, raft::KeyValuePair<int64_t, float>*>(
  raft::resources const&,
  raft::KeyValuePair<int64_t, float>*,
  const float*,
  const float*,
  const float*,
  const float*,
  int64_t,
  int64_t,
  int64_t,
  const Top1nnTuning&,
  void*,
  std::size_t,
  bool,
  bool,
  bool,
  DistanceType,
  float,
  bool);
template void launch_top_1_nn_float_unfused<int64_t, float*>(raft::resources const&,
                                                             float*,
                                                             const float*,
                                                             const float*,
                                                             const float*,
                                                             const float*,
                                                             int64_t,
                                                             int64_t,
                                                             int64_t,
                                                             const Top1nnTuning&,
                                                             void*,
                                                             std::size_t,
                                                             bool,
                                                             bool,
                                                             bool,
                                                             DistanceType,
                                                             float,
                                                             bool);

}  // namespace cuvs::distance::detail
