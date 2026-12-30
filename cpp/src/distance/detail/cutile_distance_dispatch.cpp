/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../core/nvtx.hpp"
#include "fused_distance_nn/cutile/fused_1nn_planner.hpp"
#include "fused_distance_nn/cutile/fused_1nn_tile.hpp"
#include "kernels/distance_misc_kernels.hpp"
#include "pruned_top_1_nn/cutile/fused_filter_tile.hpp"
#include <algorithm>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuvs/core/export.hpp>
#include <cuvs/detail/jit_lto/TileAlgorithmPlanner.hpp>
#include <cuvs/detail/jit_lto/common_fragments.hpp>
#include <cuvs/detail/jit_lto/cutile_arch_tags.hpp>
#include <cuvs/detail/jit_lto/cutile_module.hpp>
#include <cuvs/detail/jit_lto/fused_distance_nn/fused_1nn_fragments.hpp>
#include <cuvs/detail/jit_lto/pruned_top_1_nn/fused_filter_fragments.hpp>
#include <limits>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <raft/util/kernel_launch.hpp>
#include <type_traits>

namespace cuvs {
namespace distance {
namespace detail {

namespace {

/** Rows per cuTile launch when the candidates do not fit in L2.
 * cuTile requires each new batch to be 16-byte aligned.
 */
constexpr int64_t kFused1nnCutileL2RowBatch = 32768;
static_assert(kFused1nnCutileL2RowBatch % 16 == 0);

/**
 * Returns true when the problem dimensions exceed the per-arch high-dim crossover thresholds.
 *
 */
template <typename DataT, typename IdxT>
bool should_use_high_dim_tile(IdxT n, IdxT k, int cc_major, int cc_minor)
{
  constexpr bool is_float = std::is_same_v<DataT, float>;
  int k_thresh            = 0;
  int n_thresh            = 0;

  if (cc_major == 9 && cc_minor == 0) {
    k_thresh = is_float ? 384 : 1536;
    n_thresh = is_float ? 100 : 1000;
  } else if (cc_major == 10 && cc_minor == 0) {
    k_thresh = 1536;
    n_thresh = 1000;
  } else if (cc_major == 10 && cc_minor == 7) {
    k_thresh = 2048;
    n_thresh = 1000;
  } else if (cc_major == 12 && cc_minor == 0) {
    // sm_120 FP32 only because FP16 high-dim tile brings negligible speedup
    if (!is_float) { return false; }
    k_thresh = 768;
    n_thresh = 1000;
  } else {
    return false;
  }

  return static_cast<int64_t>(k) >= k_thresh && static_cast<int64_t>(n) >= n_thresh;
}

bool is_16_byte_aligned(const void* ptr)
{
  return ptr == nullptr || reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0;
}

bool byte_ranges_overlap(const void* lhs, size_t lhs_bytes, const void* rhs, size_t rhs_bytes)
{
  if (lhs == nullptr || rhs == nullptr || lhs_bytes == 0 || rhs_bytes == 0) { return false; }
  const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs);
  const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs);
  return lhs_begin <= rhs_begin ? rhs_begin - lhs_begin < lhs_bytes
                                : lhs_begin - rhs_begin < rhs_bytes;
}

template <typename IdxT>
size_t checked_tensor_bytes(IdxT rows, IdxT cols, size_t element_size)
{
  const auto rows_u       = static_cast<uint64_t>(rows);
  const auto cols_u       = static_cast<uint64_t>(cols);
  constexpr auto max_size = std::numeric_limits<size_t>::max();
  if (cols_u != 0 && rows_u > max_size / cols_u) { return max_size; }
  const auto elements = rows_u * cols_u;
  if (element_size != 0 && elements > max_size / element_size) { return max_size; }
  return static_cast<size_t>(elements) * element_size;
}

template <typename DataT, typename AbiTag>
bool has_fused_1nn_tile_launcher()
{
  Fused1nnTilePlanner<DataT, AbiTag> planner;
  planner.add_entrypoint();
  return planner.try_get_launcher() != nullptr;
}

template <typename DataT, typename IdxT, typename AbiTag>
void launch_fused_1nn_tile_impl(raft::resources const& handle,
                                IdxT* nearest_idx,
                                fused_1nn_cutile_distance_t<DataT>* nearest_dist,
                                const DataT* x,
                                const DataT* y,
                                const fused_1nn_cutile_norm_t<DataT>* xn,
                                const fused_1nn_cutile_norm_t<DataT>* yn,
                                IdxT m,
                                IdxT n,
                                IdxT k,
                                cuvs::distance::DistanceType metric,
                                bool is_sqrt)
{
  const auto stream = raft::resource::get_cuda_stream(handle);
  Fused1nnTilePlanner<DataT, AbiTag> planner;
  planner.add_entrypoint();
  auto launcher = planner.try_get_launcher();
  RAFT_EXPECTS(launcher != nullptr, "Requested cuTile fused 1-NN launcher is unavailable");
  const cuvs::detail::jit_lto::CutileTileConfig tile_cfg = planner.tile_config();

  int metric_code;
  bool apply_sqrt = false;
  switch (metric) {
    case cuvs::distance::DistanceType::InnerProduct:
      metric_code = static_cast<int>(cuvs::distance::DistanceType::InnerProduct);
      break;
    case cuvs::distance::DistanceType::L2Expanded:
    case cuvs::distance::DistanceType::L2SqrtExpanded:
      metric_code = static_cast<int>(cuvs::distance::DistanceType::L2Expanded);
      apply_sqrt  = is_sqrt;
      break;
    case cuvs::distance::DistanceType::CosineExpanded:
      metric_code = static_cast<int>(cuvs::distance::DistanceType::CosineExpanded);
      break;
    default: RAFT_FAIL("Unsupported cuTile fused 1-NN metric");
  }

  IdxT shape_x[2]  = {m, k};
  IdxT stride_x[2] = {k, IdxT{1}};
  IdxT shape_y[2]  = {n, k};
  IdxT stride_y[2] = {k, IdxT{1}};
  IdxT shape_xn    = m;
  IdxT stride_xn   = IdxT{1};
  IdxT shape_yn    = n;
  IdxT stride_yn   = IdxT{1};
  IdxT shape_idx   = m;
  IdxT stride_idx  = IdxT{1};
  IdxT shape_dist  = m;
  IdxT stride_dist = IdxT{1};

  IdxT M = m;
  IdxT N = n;
  IdxT K = k;

  void* x_ptr          = const_cast<DataT*>(x);
  void* y_ptr          = const_cast<DataT*>(y);
  void* xn_ptr         = const_cast<fused_1nn_cutile_norm_t<DataT>*>(xn);
  void* yn_ptr         = const_cast<fused_1nn_cutile_norm_t<DataT>*>(yn);
  const IdxT store_idx = nearest_idx != nullptr ? IdxT{1} : IdxT{0};
  void* idx_ptr        = nearest_idx;
  void* dist_ptr       = nearest_dist;

  const int tile_m = tile_cfg.tile_m;
  dim3 grid((static_cast<uint64_t>(m) + tile_m - 1) / tile_m, 1, 1);
  dim3 block(1, 1, 1);

  using fused_1nn_cutile_kernel_t = void(void*,
                                         IdxT,
                                         IdxT,
                                         IdxT,
                                         IdxT,
                                         void*,
                                         IdxT,
                                         IdxT,
                                         IdxT,
                                         IdxT,
                                         void*,
                                         IdxT,
                                         IdxT,
                                         void*,
                                         IdxT,
                                         IdxT,
                                         void*,
                                         IdxT,
                                         IdxT,
                                         void*,
                                         IdxT,
                                         IdxT,
                                         IdxT,
                                         IdxT,
                                         IdxT,
                                         IdxT,
                                         IdxT,
                                         int);
  launcher->template dispatch<fused_1nn_cutile_kernel_t>(stream.get(),
                                                         grid,
                                                         block,
                                                         0,
                                                         x_ptr,
                                                         shape_x[0],
                                                         shape_x[1],
                                                         stride_x[0],
                                                         stride_x[1],
                                                         y_ptr,
                                                         shape_y[0],
                                                         shape_y[1],
                                                         stride_y[0],
                                                         stride_y[1],
                                                         xn_ptr,
                                                         shape_xn,
                                                         stride_xn,
                                                         yn_ptr,
                                                         shape_yn,
                                                         stride_yn,
                                                         idx_ptr,
                                                         shape_idx,
                                                         stride_idx,
                                                         dist_ptr,
                                                         shape_dist,
                                                         stride_dist,
                                                         M,
                                                         N,
                                                         K,
                                                         static_cast<IdxT>(apply_sqrt),
                                                         store_idx,
                                                         metric_code);
  RAFT_CUDA_TRY(cudaGetLastError());
}

template <typename DataT, typename IdxT>
void validate_fused_1nn_tile_launch(IdxT* nearest_idx,
                                    fused_1nn_cutile_distance_t<DataT>* nearest_dist,
                                    const DataT* x,
                                    const DataT* y,
                                    const fused_1nn_cutile_norm_t<DataT>* xn,
                                    const fused_1nn_cutile_norm_t<DataT>* yn,
                                    IdxT m,
                                    IdxT n,
                                    IdxT k,
                                    cuvs::distance::DistanceType metric,
                                    void* index_workspace)
{
  RAFT_EXPECTS(is_fused_1nn_tile_available(x, y, m, n, k, metric),
               "Requested cuTile fused 1-NN backend is unavailable for this input/device");
  RAFT_EXPECTS(nearest_dist != nullptr && is_16_byte_aligned(nearest_dist),
               "cuTile fused 1-NN requires a 16-byte-aligned distance output");
  if constexpr (std::is_same_v<IdxT, int>) {
    RAFT_EXPECTS(is_16_byte_aligned(nearest_idx),
                 "cuTile fused 1-NN requires a 16-byte-aligned int32 index output");
  }
  RAFT_EXPECTS(
    metric == cuvs::distance::DistanceType::InnerProduct || (xn != nullptr && yn != nullptr),
    "cuTile fused 1-NN requires norm buffers for this metric");
  RAFT_EXPECTS(is_16_byte_aligned(xn) && is_16_byte_aligned(yn),
               "cuTile fused 1-NN requires 16-byte-aligned norm buffers");

  const auto x_bytes    = checked_tensor_bytes(m, k, sizeof(DataT));
  const auto y_bytes    = checked_tensor_bytes(n, k, sizeof(DataT));
  const auto dist_bytes = checked_tensor_bytes(m, IdxT{1}, sizeof(*nearest_dist));
  const auto idx_bytes  = checked_tensor_bytes(m, IdxT{1}, sizeof(IdxT));
  const auto xn_bytes   = checked_tensor_bytes(m, IdxT{1}, sizeof(*xn));
  const auto yn_bytes   = checked_tensor_bytes(n, IdxT{1}, sizeof(*yn));
  RAFT_EXPECTS(!byte_ranges_overlap(nearest_dist, dist_bytes, x, x_bytes) &&
                 !byte_ranges_overlap(nearest_dist, dist_bytes, y, y_bytes) &&
                 !byte_ranges_overlap(nearest_idx, idx_bytes, x, x_bytes) &&
                 !byte_ranges_overlap(nearest_idx, idx_bytes, y, y_bytes) &&
                 !byte_ranges_overlap(nearest_idx, idx_bytes, nearest_dist, dist_bytes) &&
                 !byte_ranges_overlap(nearest_dist, dist_bytes, xn, xn_bytes) &&
                 !byte_ranges_overlap(nearest_dist, dist_bytes, yn, yn_bytes) &&
                 !byte_ranges_overlap(nearest_idx, idx_bytes, xn, xn_bytes) &&
                 !byte_ranges_overlap(nearest_idx, idx_bytes, yn, yn_bytes),
               "cuTile fused 1-NN input, norm, and output buffers must not overlap");

  if constexpr (std::is_same_v<IdxT, int64_t>) {
    RAFT_EXPECTS(nearest_idx == nullptr || index_workspace != nullptr,
                 "cuTile fused 1-NN requires int32 workspace for int64 index output");
    RAFT_EXPECTS(is_16_byte_aligned(index_workspace),
                 "cuTile fused 1-NN requires 16-byte-aligned index workspace");
    const auto workspace_rows  = static_cast<IdxT>(fused_1nn_cutile_index_workspace_rows<DataT>(m));
    const auto workspace_bytes = checked_tensor_bytes(workspace_rows, IdxT{1}, sizeof(int));
    RAFT_EXPECTS(
      !byte_ranges_overlap(index_workspace, workspace_bytes, x, x_bytes) &&
        !byte_ranges_overlap(index_workspace, workspace_bytes, y, y_bytes) &&
        !byte_ranges_overlap(index_workspace, workspace_bytes, xn, xn_bytes) &&
        !byte_ranges_overlap(index_workspace, workspace_bytes, yn, yn_bytes) &&
        !byte_ranges_overlap(index_workspace, workspace_bytes, nearest_dist, dist_bytes) &&
        !byte_ranges_overlap(index_workspace, workspace_bytes, nearest_idx, idx_bytes),
      "cuTile fused 1-NN index workspace must not overlap input or output buffers");
  }
}

}  // namespace

template <typename DataT, typename IdxT>
  requires is_fused_1nn_cutile_data_v<DataT>
bool is_fused_1nn_tile_available(
  const DataT* x, const DataT* y, IdxT m, IdxT n, IdxT k, cuvs::distance::DistanceType metric)
{
  if (!cuvs::detail::jit_lto::cutile_launch_available_on_current_device()) { return false; }
  static_assert(std::is_same_v<IdxT, int> || std::is_same_v<IdxT, int64_t>);

  if (x == nullptr || y == nullptr || m <= 0 || n <= 0 || k <= 0) { return false; }
  if (metric != cuvs::distance::DistanceType::InnerProduct &&
      metric != cuvs::distance::DistanceType::L2Expanded &&
      metric != cuvs::distance::DistanceType::L2SqrtExpanded &&
      metric != cuvs::distance::DistanceType::CosineExpanded) {
    return false;
  }

  if (!is_16_byte_aligned(x) || !is_16_byte_aligned(y)) { return false; }
  if constexpr (std::is_same_v<IdxT, int64_t>) {
    constexpr int64_t max_i32 = std::numeric_limits<int>::max();
    if (n > max_i32 || k > max_i32) { return false; }
  }

  cuvs::detail::jit_lto::CutileRuntimeCapabilities capabilities{};
  if (!cuvs::detail::jit_lto::query_current_cutile_runtime_capabilities(capabilities)) {
    return false;
  }

  constexpr int strict_pitch_elements = 16 / sizeof(DataT);
  if (k % strict_pitch_elements != 0) {
    return has_fused_1nn_tile_launcher<DataT, cutile_abi_relaxed>();
  }

  // High-dim tiles use the strict layout
  if (should_use_high_dim_tile<DataT>(n, k, capabilities.cc_major, capabilities.cc_minor)) {
    return has_fused_1nn_tile_launcher<DataT, cutile_abi_high_dim>();
  }
  return has_fused_1nn_tile_launcher<DataT, cutile_abi_strict>();
}

template <typename DataT, typename IdxT>
  requires is_fused_1nn_cutile_data_v<DataT>
void launch_fused_1nn_tile(raft::resources const& handle,
                           IdxT* nearest_idx,
                           fused_1nn_cutile_distance_t<DataT>* nearest_dist,
                           const DataT* x,
                           const DataT* y,
                           const fused_1nn_cutile_norm_t<DataT>* xn,
                           const fused_1nn_cutile_norm_t<DataT>* yn,
                           IdxT m,
                           IdxT n,
                           IdxT k,
                           cuvs::distance::DistanceType metric,
                           bool is_sqrt,
                           void* index_workspace)
{
  validate_fused_1nn_tile_launch(
    nearest_idx, nearest_dist, x, y, xn, yn, m, n, k, metric, index_workspace);

  constexpr int strict_pitch_elements = 16 / sizeof(DataT);
  cuvs::detail::jit_lto::CutileRuntimeCapabilities capabilities{};
  cuvs::detail::jit_lto::query_current_cutile_runtime_capabilities(capabilities);
  const bool use_strict_abi = k % strict_pitch_elements == 0;
  const bool use_high_dim_abi =
    use_strict_abi &&
    should_use_high_dim_tile<DataT>(n, k, capabilities.cc_major, capabilities.cc_minor);

  // Row batching for L2-optimization
  const auto candidate_bytes =
    static_cast<int64_t>(n) * static_cast<int64_t>(k) * static_cast<int64_t>(sizeof(DataT));
  const int64_t row_batch =
    candidate_bytes > raft::resource::get_device_properties(handle).l2CacheSize
      ? kFused1nnCutileL2RowBatch
      : fused_1nn_cutile_max_batch_m<DataT>;

  const auto stream = raft::resource::get_cuda_stream(handle);
  for (int64_t offset = 0; offset < static_cast<int64_t>(m);) {
    const int64_t batch_m64 = std::min<int64_t>(row_batch, static_cast<int64_t>(m) - offset);
    const int batch_m       = static_cast<int>(batch_m64);
    // int64 indices go through an int32 index workspace and are widened per batch.
    int* batch_idx = nullptr;
    if (nearest_idx != nullptr) {
      if constexpr (std::is_same_v<IdxT, int>) {
        batch_idx = nearest_idx + offset;
      } else {
        batch_idx = static_cast<int*>(index_workspace);
      }
    }

    auto launch = [&](auto abi) {
      launch_fused_1nn_tile_impl<DataT, int, decltype(abi)>(
        handle,
        batch_idx,
        nearest_dist + offset,
        x + static_cast<size_t>(offset) * static_cast<size_t>(k),
        y,
        xn == nullptr ? nullptr : xn + offset,
        yn,
        batch_m,
        static_cast<int>(n),
        static_cast<int>(k),
        metric,
        is_sqrt);
    };
    if (use_high_dim_abi) {
      launch(cutile_abi_high_dim{});
    } else if (use_strict_abi) {
      launch(cutile_abi_strict{});
    } else {
      launch(cutile_abi_relaxed{});
    }

    if constexpr (!std::is_same_v<IdxT, int>) {
      if (batch_idx != nullptr) {
        widen_i32_to_i64(nearest_idx + offset, batch_idx, batch_m, stream.get());
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      }
    }
    offset += batch_m64;
  }
}

#define CUVS_INST_IS_FUSED_1NN_TILE_AVAILABLE(DataT, IdxT)            \
  template CUVS_EXPORT bool is_fused_1nn_tile_available<DataT, IdxT>( \
    const DataT*, const DataT*, IdxT, IdxT, IdxT, cuvs::distance::DistanceType)

CUVS_INST_IS_FUSED_1NN_TILE_AVAILABLE(float, int);
CUVS_INST_IS_FUSED_1NN_TILE_AVAILABLE(float, int64_t);
CUVS_INST_IS_FUSED_1NN_TILE_AVAILABLE(half, int);
CUVS_INST_IS_FUSED_1NN_TILE_AVAILABLE(half, int64_t);

#undef CUVS_INST_IS_FUSED_1NN_TILE_AVAILABLE

#define CUVS_INST_LAUNCH_FUSED_1NN_TILE(DataT, IdxT)            \
  template CUVS_EXPORT void launch_fused_1nn_tile<DataT, IdxT>( \
    raft::resources const&,                                     \
    IdxT*,                                                      \
    fused_1nn_cutile_distance_t<DataT>*,                        \
    const DataT*,                                               \
    const DataT*,                                               \
    const fused_1nn_cutile_norm_t<DataT>*,                      \
    const fused_1nn_cutile_norm_t<DataT>*,                      \
    IdxT,                                                       \
    IdxT,                                                       \
    IdxT,                                                       \
    cuvs::distance::DistanceType,                               \
    bool,                                                       \
    void*)

CUVS_INST_LAUNCH_FUSED_1NN_TILE(float, int);
CUVS_INST_LAUNCH_FUSED_1NN_TILE(float, int64_t);
CUVS_INST_LAUNCH_FUSED_1NN_TILE(half, int);
CUVS_INST_LAUNCH_FUSED_1NN_TILE(half, int64_t);

#undef CUVS_INST_LAUNCH_FUSED_1NN_TILE

}  // namespace detail
}  // namespace distance
}  // namespace cuvs

namespace cuvs::distance::detail::pruned_nn {

namespace {

/** Must match kernel_symbol() in fused_filter_kernel.py. */
constexpr const char* kFusedFilterEntrypoint = "pruned_1nn_fused_filter_h";

struct FusedFilterTilePlanner : cuvs::detail::jit_lto::TileAlgorithmPlanner {
  using DataTag = cuvs::neighbors::detail::tag_h;

  inline static cuvs::detail::jit_lto::TileLauncherCache launcher_cache{};

  FusedFilterTilePlanner() : TileAlgorithmPlanner(kFusedFilterEntrypoint, launcher_cache)
  {
    using namespace cuvs::detail::jit_lto;
    add_static_fragment<fragment_tag_fused_filter_cubin<DataTag, cutile_arch_8_0>>();
    add_static_fragment<fragment_tag_fused_filter_cubin<DataTag, cutile_arch_8_6>>();
    add_static_fragment<fragment_tag_fused_filter_cubin<DataTag, cutile_arch_9_0>>();
    add_static_fragment<fragment_tag_fused_filter_cubin<DataTag, cutile_arch_10_0>>();
#if CUVS_CUTILE_SM103_ENABLED
    add_static_fragment<fragment_tag_fused_filter_cubin<DataTag, cutile_arch_10_3>>();
#endif
#if CUVS_CUTILE_SM107_ENABLED
    add_static_fragment<fragment_tag_fused_filter_cubin<DataTag, cutile_arch_10_7>>();
#endif
    add_static_fragment<fragment_tag_fused_filter_cubin<DataTag, cutile_arch_12_0>>();
  }
};

}  // namespace

auto fused_filter_tile_config() -> std::optional<fused_filter_tile>
{
  FusedFilterTilePlanner planner;
  if (planner.try_get_launcher() == nullptr) { return std::nullopt; }
  const auto cfg = planner.tile_config();
  return fused_filter_tile{cfg.tile_m, cfg.tile_n, cfg.tile_k};
}

void launch_fused_filter(const raft::resources& handle,
                         const half* rows,
                         int n_rows,
                         const half* centroids,
                         int n_centroids,
                         int dim,
                         const float* row_norms,
                         const float* centroid_norms,
                         const long long* best,
                         float ratio,
                         int partial_dim,
                         uint32_t* bitmap,
                         int bitmap_stride)
{
  common::nvtx::range<common::nvtx::domain::cuvs> range("pruned_1nn::fused_filter");
  FusedFilterTilePlanner planner;
  auto launcher = planner.try_get_launcher();
  RAFT_EXPECTS(launcher != nullptr, "Pruned 1-NN fused filter: no cuTile cubin for this device");
  const auto tile = planner.tile_config();

  constexpr int row_pitch_divisor = 16 / sizeof(half);
  RAFT_EXPECTS(n_rows > 0 && n_centroids > 0, "Pruned 1-NN fused filter: empty input");
  RAFT_EXPECTS(dim % row_pitch_divisor == 0,
               "Pruned 1-NN fused filter: the row pitch must be a multiple of 16 bytes");
  RAFT_EXPECTS(partial_dim > 0 && partial_dim <= dim && partial_dim % tile.tile_k == 0,
               "Pruned 1-NN fused filter: partial_dim must be a positive multiple of %d, at most "
               "dim",
               tile.tile_k);
  for (const void* ptr : {static_cast<const void*>(rows),
                          static_cast<const void*>(centroids),
                          static_cast<const void*>(row_norms),
                          static_cast<const void*>(centroid_norms),
                          static_cast<const void*>(best),
                          static_cast<const void*>(bitmap)}) {
    RAFT_EXPECTS(reinterpret_cast<uintptr_t>(ptr) % 16 == 0,
                 "Pruned 1-NN fused filter: buffers must be 16-byte aligned");
  }
  constexpr int kBitsPerWord = 32;
  RAFT_EXPECTS(tile.tile_n % kBitsPerWord == 0,
               "Pruned 1-NN filter tiles must contain whole bitmap words");
  const int64_t centroid_tiles = (int64_t{n_centroids} + tile.tile_n - 1) / tile.tile_n;
  RAFT_EXPECTS(bitmap_stride >= centroid_tiles * (tile.tile_n / kBitsPerWord),
               "Pruned 1-NN fused filter: bitmap row stride is too small");
  RAFT_EXPECTS(int64_t{n_rows} * bitmap_stride <= std::numeric_limits<int>::max(),
               "Pruned 1-NN fused filter: bitmap is too large for 32-bit indexing");

  using fused_filter_kernel_t = void(void*,
                                     int,
                                     int,
                                     int,
                                     int,  // rows
                                     void*,
                                     int,
                                     int,
                                     int,
                                     int,  // centroids
                                     void*,
                                     int,
                                     int,  // row norms
                                     void*,
                                     int,
                                     int,  // centroid norms
                                     void*,
                                     int,
                                     int,  // winners
                                     void*,
                                     int,
                                     int,
                                     int,
                                     int,  // bitmap
                                     int,  // n_centroids
                                     float,
                                     int);
  void* rows_ptr              = const_cast<half*>(rows);
  void* centroids_ptr         = const_cast<half*>(centroids);
  void* row_norms_ptr         = const_cast<float*>(row_norms);
  void* centroid_norms_ptr    = const_cast<float*>(centroid_norms);
  void* best_ptr              = const_cast<long long*>(best);
  void* bitmap_ptr            = bitmap;
  const int unit              = 1;

  dim3 grid(raft::div_rounding_up_safe(n_rows, tile.tile_m), 1, 1);
  dim3 block(1, 1, 1);
  // Each array as (pointer, shape..., stride...), then the scalars; the tile sizes are compiled in.
  raft::launch_kernel(handle,
                      grid,
                      block,
                      raft::kernel_ref<fused_filter_kernel_t>{launcher->get_kernel()},
                      rows_ptr,
                      int{n_rows},
                      int{dim},
                      int{dim},
                      int{unit},
                      centroids_ptr,
                      int{n_centroids},
                      int{dim},
                      int{dim},
                      int{unit},
                      row_norms_ptr,
                      int{n_rows},
                      int{unit},
                      centroid_norms_ptr,
                      int{n_centroids},
                      int{unit},
                      best_ptr,
                      int{n_rows},
                      int{unit},
                      bitmap_ptr,
                      int{n_rows},
                      int{bitmap_stride},
                      int{bitmap_stride},
                      int{unit},
                      int{n_centroids},
                      float{ratio},
                      int{partial_dim});
}

}  // namespace cuvs::distance::detail::pruned_nn
