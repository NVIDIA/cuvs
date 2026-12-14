/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "bounded_gemm_tile.hpp"

#include "bounded_gemm_planner.hpp"

#include <cuvs/core/export.hpp>
#include <cuvs/detail/jit_lto/cutile_compat.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/util/cuda_dev_essentials.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <raft/util/popc.cuh>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::detail {

namespace {

// The kernel indexes with int32, and a CUDA grid has at most 65535 rows of blocks.
constexpr int64_t kMaxGridY    = 65535;
constexpr int64_t kMaxInt8Dim  = std::numeric_limits<int32_t>::max() / (255 * 255);
constexpr int kAppendBlockSize = 256;

bool is_16_byte_aligned(const void* ptr) { return reinterpret_cast<std::uintptr_t>(ptr) % 16 == 0; }

/**
 * Append the set bits of a launch's mask as pairs `query * n_rows + dataset row`. Bit b of word w
 * is the pair (w / words_per_row, (w % words_per_row) * 32 + b) of the launch.
 */
RAFT_KERNEL append_set_bits_kernel(const uint32_t* mask,
                                   int64_t n_words,
                                   int64_t words_per_row,
                                   int64_t query_offset,
                                   int64_t row_offset,
                                   int64_t n_rows,
                                   int64_t* pairs,
                                   unsigned long long* count)
{
  for (int64_t w = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; w < n_words;
       w += int64_t(gridDim.x) * blockDim.x) {
    uint32_t bits = mask[w];
    while (bits != 0) {
      int const bit = __ffs(bits) - 1;
      bits &= bits - 1;
      pairs[atomicAdd(count, 1ull)] =
        (query_offset + w / words_per_row) * n_rows + row_offset + (w % words_per_row) * 32 + bit;
    }
  }
}

}  // namespace

template <typename DataT>
  requires is_bounded_gemm_cutile_data_v<DataT>
bool is_bounded_gemm_tile_available(const DataT* dataset, const DataT* queries, int64_t dim)
{
  if (!cuvs::detail::jit_lto::cutile_launch_available_on_current_device()) { return false; }
  if (dataset == nullptr || queries == nullptr || dim <= 0) { return false; }
  if (!is_16_byte_aligned(dataset) || !is_16_byte_aligned(queries)) { return false; }
  if (dim * sizeof(DataT) % 16 != 0 || dim > std::numeric_limits<int32_t>::max()) { return false; }
  if constexpr (std::is_same_v<DataT, int8_t>) {
    if (dim > kMaxInt8Dim) { return false; }
  }

  BoundedGemmTilePlanner<DataT> planner;
  planner.add_entrypoint();
  return planner.try_get_launcher() != nullptr;
}

template <typename DataT>
  requires is_bounded_gemm_cutile_data_v<DataT>
rmm::device_uvector<int64_t> launch_bounded_gemm_tile(
  raft::resources const& handle,
  const DataT* dataset,
  const bounded_gemm_cutile_distance_t<DataT>* dataset_norms,
  int64_t n_rows,
  const DataT* queries,
  const bounded_gemm_cutile_distance_t<DataT>* query_norms,
  const bounded_gemm_cutile_distance_t<DataT>* limits,
  int64_t n_queries,
  int64_t dim,
  size_t max_mask_bytes,
  int64_t max_pairs,
  int64_t* n_found)
{
  RAFT_EXPECTS(is_bounded_gemm_tile_available(dataset, queries, dim),
               "Requested cuTile bounded GEMM backend is unavailable for this input/device");
  RAFT_EXPECTS(n_rows >= 0 && n_queries >= 0 && max_pairs >= 0,
               "cuTile bounded GEMM requires nonnegative sizes");
  RAFT_EXPECTS(n_rows == 0 || n_queries <= std::numeric_limits<int64_t>::max() / n_rows,
               "cuTile bounded GEMM reports each pair as an int64");
  RAFT_EXPECTS(dataset_norms != nullptr && query_norms != nullptr && limits != nullptr,
               "cuTile bounded GEMM requires norms and limits");
  RAFT_EXPECTS(is_16_byte_aligned(dataset_norms) && is_16_byte_aligned(query_norms) &&
                 is_16_byte_aligned(limits),
               "cuTile bounded GEMM requires 16-byte-aligned norms and limits");

  const auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<int64_t> pairs(0, stream);
  if (n_found != nullptr) { *n_found = 0; }
  if (n_rows == 0 || n_queries == 0) { return pairs; }

  BoundedGemmTilePlanner<DataT> planner;
  planner.add_entrypoint();
  auto launcher = planner.try_get_launcher();
  RAFT_EXPECTS(launcher != nullptr, "Requested cuTile bounded GEMM launcher is unavailable");
  const auto tile_cfg  = planner.tile_config();
  const int64_t tile_m = tile_cfg.tile_m;
  const int64_t tile_n = tile_cfg.tile_n;

  // One launch covers batch_m x batch_n pairs, whole tiles in both directions, with one bit each.
  // Tile-aligned batches keep every launch's rows 16-byte aligned.
  const auto mask_bits = static_cast<int64_t>(max_mask_bytes) * 8;
  const int64_t batch_m =
    std::min(raft::round_up_safe(n_queries, tile_m),
             std::max(tile_m, raft::round_down_safe(mask_bits / tile_n, tile_m)));
  const int64_t batch_n =
    std::min({raft::round_up_safe(n_rows, tile_n),
              std::max(tile_n, raft::round_down_safe(mask_bits / batch_m, tile_n)),
              kMaxGridY * tile_n});
  rmm::device_uvector<uint8_t> mask(batch_m * batch_n / 8, stream);
  const auto mask_words = reinterpret_cast<const uint32_t*>(mask.data());

  // The pairs found so far, on the host to size `pairs` and on the device to append to it.
  int64_t n_pairs   = 0;
  auto device_pairs = raft::make_device_scalar<unsigned long long>(handle, 0);
  auto launch_pairs = raft::make_device_scalar<int64_t>(handle, 0);

  const int append_blocks = 8 * raft::resource::get_device_properties(handle).multiProcessorCount;

  // Each array is passed as its pointer, shape, and stride (in elements).
  using bounded_gemm_cutile_kernel_t = void(void*,  // queries
                                            int,
                                            int,
                                            int,
                                            int,
                                            void*,  // dataset
                                            int,
                                            int,
                                            int,
                                            int,
                                            void*,  // query norms
                                            int,
                                            int,
                                            void*,  // dataset norms
                                            int,
                                            int,
                                            void*,  // limits
                                            int,
                                            int,
                                            void*,  // mask
                                            int,
                                            int,
                                            int,
                                            int,
                                            int,
                                            int);
  // dispatch() takes each argument by its exact kernel parameter type.
  using norm_t   = bounded_gemm_cutile_distance_t<DataT>;
  int d          = static_cast<int>(dim);
  int one        = 1;
  void* mask_ptr = mask.data();
  for (int64_t query_offset = 0; query_offset < n_queries; query_offset += batch_m) {
    int m           = static_cast<int>(std::min(batch_m, n_queries - query_offset));
    int mask_rows   = static_cast<int>(raft::round_up_safe<int64_t>(m, tile_m));
    void* q_ptr     = const_cast<DataT*>(queries + query_offset * dim);
    void* qn_ptr    = const_cast<norm_t*>(query_norms + query_offset);
    void* limit_ptr = const_cast<norm_t*>(limits + query_offset);
    for (int64_t row_offset = 0; row_offset < n_rows; row_offset += batch_n) {
      int n         = static_cast<int>(std::min(batch_n, n_rows - row_offset));
      int mask_cols = static_cast<int>(raft::round_up_safe<int64_t>(n, tile_n) / 8);
      void* x_ptr   = const_cast<DataT*>(dataset + row_offset * dim);
      void* xn_ptr  = const_cast<norm_t*>(dataset_norms + row_offset);

      // Consecutive blocks share a dataset tile, which then stays in cache for all its queries.
      dim3 grid(mask_rows / tile_m, mask_cols * 8 / tile_n, 1);
      dim3 block(1, 1, 1);
      launcher->template dispatch<bounded_gemm_cutile_kernel_t>(stream.get(),
                                                                grid,
                                                                block,
                                                                0,
                                                                q_ptr,
                                                                m,
                                                                d,
                                                                d,
                                                                one,
                                                                x_ptr,
                                                                n,
                                                                d,
                                                                d,
                                                                one,
                                                                qn_ptr,
                                                                m,
                                                                one,
                                                                xn_ptr,
                                                                n,
                                                                one,
                                                                limit_ptr,
                                                                m,
                                                                one,
                                                                mask_ptr,
                                                                mask_rows,
                                                                mask_cols,
                                                                mask_cols,
                                                                one,
                                                                m,
                                                                n);
      RAFT_CUDA_TRY(cudaGetLastError());

      // Count the launch's pairs to make room for them.
      const int64_t n_words = int64_t{mask_rows} * (mask_cols / 4);
      const int64_t n_bits  = n_words * 32;
      raft::popc(handle,
                 raft::make_device_vector_view<const uint32_t, int64_t>(mask_words, n_words),
                 raft::make_host_scalar_view<const int64_t, int64_t>(&n_bits),
                 launch_pairs.view());
      int64_t n_launch = 0;
      raft::update_host(&n_launch, launch_pairs.data_handle(), 1, stream);
      raft::resource::sync_stream(handle, stream);
      if (n_launch == 0) { continue; }
      n_pairs += n_launch;
      // Past max_pairs the pairs are only counted, and the ones held so far are let go.
      if (n_pairs > max_pairs) {
        pairs = rmm::device_uvector<int64_t>(0, stream);
        continue;
      }
      if (static_cast<size_t>(n_pairs) > pairs.size()) {
        pairs.resize(std::min<size_t>(std::max<size_t>(n_pairs, 2 * pairs.size()), max_pairs),
                     stream);
      }

      append_set_bits_kernel<<<append_blocks, kAppendBlockSize, 0, stream.get()>>>(
        mask_words,
        n_words,
        mask_cols / 4,
        query_offset,
        row_offset,
        n_rows,
        pairs.data(),
        device_pairs.data_handle());
      RAFT_CUDA_TRY(cudaGetLastError());
    }
  }
  if (n_found != nullptr) { *n_found = n_pairs; }
  if (n_pairs <= max_pairs) { pairs.resize(n_pairs, stream); }
  return pairs;
}

#define CUVS_INST_BOUNDED_GEMM_TILE(DataT)                                           \
  template CUVS_EXPORT bool is_bounded_gemm_tile_available<DataT>(                   \
    const DataT*, const DataT*, int64_t);                                            \
  template CUVS_EXPORT rmm::device_uvector<int64_t> launch_bounded_gemm_tile<DataT>( \
    raft::resources const&,                                                          \
    const DataT*,                                                                    \
    const bounded_gemm_cutile_distance_t<DataT>*,                                    \
    int64_t,                                                                         \
    const DataT*,                                                                    \
    const bounded_gemm_cutile_distance_t<DataT>*,                                    \
    const bounded_gemm_cutile_distance_t<DataT>*,                                    \
    int64_t,                                                                         \
    int64_t,                                                                         \
    size_t,                                                                          \
    int64_t,                                                                         \
    int64_t*)

CUVS_INST_BOUNDED_GEMM_TILE(int8_t);
CUVS_INST_BOUNDED_GEMM_TILE(half);

#undef CUVS_INST_BOUNDED_GEMM_TILE

}  // namespace cuvs::neighbors::detail
