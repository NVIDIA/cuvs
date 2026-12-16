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
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cuda_dev_essentials.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/device/device_scan.cuh>
#include <thrust/iterator/transform_iterator.h>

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

/** Blocks of the kernel that walks a launch's mask: a thread per word, up to 2^20 threads. */
int append_blocks(int64_t n_words)
{
  return static_cast<int>(
    std::clamp<int64_t>(raft::div_rounding_up_safe<int64_t>(n_words, kAppendBlockSize), 1, 4096));
}

/** The number of set bits of a mask word, for the prefix sum that orders a launch's pairs. */
struct set_bit_count {
  __device__ uint32_t operator()(uint32_t word) const { return __popc(word); }
};

/**
 * Append the set bits of a launch's mask in word order, which is by query and then by dataset row.
 * Bit b of word w is the pair (w / words_per_row, (w % words_per_row) * 32 + b) of the launch, and
 * `offsets[w]` is the number of set bits before word w, so every pair has its own slot.
 *
 * With `pairs`, the pair goes to `pairs[first + its rank]` as `query * n_rows + dataset row`.
 * Otherwise it goes to slot `*count + its rank` of `out_queries` and `out_rows`, when that slot is
 * below `capacity`.
 */
RAFT_KERNEL append_set_bits_kernel(const uint32_t* mask,
                                   const uint32_t* offsets,
                                   int64_t n_words,
                                   int64_t words_per_row,
                                   int64_t query_offset,
                                   int64_t row_offset,
                                   int64_t n_rows,
                                   int64_t* pairs,
                                   int64_t first,
                                   int64_t* out_queries,
                                   int64_t* out_rows,
                                   const int64_t* count,
                                   int64_t capacity)
{
  for (int64_t w = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; w < n_words;
       w += int64_t(gridDim.x) * blockDim.x) {
    uint32_t bits = mask[w];
    if (bits == 0) { continue; }
    const int64_t query = query_offset + w / words_per_row;
    const int64_t row   = row_offset + (w % words_per_row) * 32;
    int64_t slot        = (pairs != nullptr ? first : *count) + offsets[w];
    for (; bits != 0; bits &= bits - 1, ++slot) {
      const int bit = __ffs(bits) - 1;
      if (pairs != nullptr) {
        pairs[slot] = query * n_rows + row + bit;
      } else if (slot < capacity) {
        out_queries[slot] = query;
        out_rows[slot]    = row + bit;
      }
    }
  }
}

/** The number of pairs of a launch, written to `total` and added to `count` where given. */
RAFT_KERNEL launch_total_kernel(
  const uint32_t* mask, const uint32_t* offsets, int64_t n_words, int64_t* total, int64_t* count)
{
  const int64_t n = int64_t{offsets[n_words - 1]} + __popc(mask[n_words - 1]);
  if (total != nullptr) { *total = n; }
  if (count != nullptr) { *count += n; }
}

/**
 * Run the cuTile kernel over every batch of queries by dataset rows, and call
 * `after_launch(mask words, offsets, n_words, words_per_row, query_offset, row_offset)` on each
 * batch's mask, with `offsets[w]` the number of set bits before word w.
 */
template <typename DataT, typename AfterLaunch>
void for_each_launch(raft::resources const& handle,
                     const DataT* dataset,
                     const bounded_gemm_cutile_distance_t<DataT>* dataset_norms,
                     int64_t n_rows,
                     const DataT* queries,
                     const bounded_gemm_cutile_distance_t<DataT>* query_norms,
                     const bounded_gemm_cutile_distance_t<DataT>* limits,
                     int64_t n_queries,
                     int64_t dim,
                     size_t max_mask_bytes,
                     AfterLaunch&& after_launch)
{
  RAFT_EXPECTS(is_bounded_gemm_tile_available(dataset, queries, dim),
               "Requested cuTile bounded GEMM backend is unavailable for this input/device");
  RAFT_EXPECTS(n_rows >= 0 && n_queries >= 0, "cuTile bounded GEMM requires nonnegative sizes");
  RAFT_EXPECTS(dataset_norms != nullptr && query_norms != nullptr && limits != nullptr,
               "cuTile bounded GEMM requires norms and limits");
  RAFT_EXPECTS(is_16_byte_aligned(dataset_norms) && is_16_byte_aligned(query_norms) &&
                 is_16_byte_aligned(limits),
               "cuTile bounded GEMM requires 16-byte-aligned norms and limits");
  if (n_rows == 0 || n_queries == 0) { return; }

  const auto stream = raft::resource::get_cuda_stream(handle);
  BoundedGemmTilePlanner<DataT> planner;
  planner.add_entrypoint();
  auto launcher = planner.try_get_launcher();
  RAFT_EXPECTS(launcher != nullptr, "Requested cuTile bounded GEMM launcher is unavailable");
  const auto tile_cfg  = planner.tile_config();
  const int64_t tile_m = tile_cfg.tile_m;
  const int64_t tile_n = tile_cfg.tile_n;

  // One launch covers batch_m x batch_n pairs, whole tiles in both directions, with one bit each.
  // Tile-aligned batches keep every launch's rows 16-byte aligned. A launch's pairs are counted in
  // 32 bits.
  const auto mask_bits = std::min(static_cast<int64_t>(max_mask_bytes) * 8, int64_t{1} << 32);
  const int64_t batch_m =
    std::min(raft::round_up_safe(n_queries, tile_m),
             std::max(tile_m, raft::round_down_safe(mask_bits / tile_n, tile_m)));
  const int64_t batch_n =
    std::min({raft::round_up_safe(n_rows, tile_n),
              std::max(tile_n, raft::round_down_safe(mask_bits / batch_m, tile_n)),
              kMaxGridY * tile_n});
  rmm::device_uvector<uint8_t> mask(batch_m * batch_n / 8, stream);
  rmm::device_uvector<uint32_t> offsets(mask.size() / 4, stream);
  const auto mask_words = reinterpret_cast<const uint32_t*>(mask.data());
  const auto word_bits  = thrust::make_transform_iterator(mask_words, set_bit_count{});
  size_t scan_bytes     = 0;
  RAFT_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
    nullptr, scan_bytes, word_bits, offsets.data(), offsets.size(), stream.get()));
  rmm::device_buffer scan_scratch(scan_bytes, stream);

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

      const int64_t n_words = int64_t{mask_rows} * (mask_cols / 4);
      RAFT_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
        scan_scratch.data(), scan_bytes, word_bits, offsets.data(), n_words, stream.get()));
      after_launch(
        mask_words, offsets.data(), n_words, int64_t{mask_cols / 4}, query_offset, row_offset);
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
  RAFT_EXPECTS(max_pairs >= 0, "cuTile bounded GEMM requires nonnegative sizes");
  RAFT_EXPECTS(n_rows <= 0 || n_queries <= std::numeric_limits<int64_t>::max() / n_rows,
               "cuTile bounded GEMM reports each pair as an int64");
  const auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<int64_t> pairs(0, stream);

  // The pairs found so far: `pairs` is sized from a count read back after each launch.
  int64_t n_pairs   = 0;
  auto launch_pairs = raft::make_device_scalar<int64_t>(handle, 0);
  for_each_launch(
    handle,
    dataset,
    dataset_norms,
    n_rows,
    queries,
    query_norms,
    limits,
    n_queries,
    dim,
    max_mask_bytes,
    [&](const uint32_t* mask_words,
        const uint32_t* offsets,
        int64_t n_words,
        int64_t words_per_row,
        int64_t query_offset,
        int64_t row_offset) {
      launch_total_kernel<<<1, 1, 0, stream.get()>>>(
        mask_words, offsets, n_words, launch_pairs.data_handle(), nullptr);
      RAFT_CUDA_TRY(cudaGetLastError());
      int64_t n_launch = 0;
      raft::update_host(&n_launch, launch_pairs.data_handle(), 1, stream);
      raft::resource::sync_stream(handle, stream);
      if (n_launch == 0) { return; }
      const int64_t first = n_pairs;
      n_pairs += n_launch;
      // Past max_pairs the pairs are only counted, and the ones held are let go.
      if (n_pairs > max_pairs) {
        pairs = rmm::device_uvector<int64_t>(0, stream);
        return;
      }
      if (static_cast<size_t>(n_pairs) > pairs.size()) {
        pairs.resize(std::min<size_t>(std::max<size_t>(n_pairs, 2 * pairs.size()), max_pairs),
                     stream);
      }
      append_set_bits_kernel<<<append_blocks(n_words), kAppendBlockSize, 0, stream.get()>>>(
        mask_words,
        offsets,
        n_words,
        words_per_row,
        query_offset,
        row_offset,
        n_rows,
        pairs.data(),
        first,
        nullptr,
        nullptr,
        nullptr,
        0);
      RAFT_CUDA_TRY(cudaGetLastError());
    });
  if (n_found != nullptr) { *n_found = n_pairs; }
  if (n_pairs <= max_pairs) { pairs.resize(n_pairs, stream); }
  return pairs;
}

template <typename DataT>
  requires is_bounded_gemm_cutile_data_v<DataT>
void append_bounded_gemm_tile(raft::resources const& handle,
                              const DataT* dataset,
                              const bounded_gemm_cutile_distance_t<DataT>* dataset_norms,
                              int64_t n_rows,
                              const DataT* queries,
                              const bounded_gemm_cutile_distance_t<DataT>* query_norms,
                              const bounded_gemm_cutile_distance_t<DataT>* limits,
                              int64_t n_queries,
                              int64_t dim,
                              int64_t* out_queries,
                              int64_t* out_rows,
                              int64_t capacity,
                              int64_t* count,
                              size_t max_mask_bytes)
{
  RAFT_EXPECTS(capacity >= 0 && count != nullptr &&
                 (capacity == 0 || (out_queries != nullptr && out_rows != nullptr)),
               "cuTile bounded GEMM requires output buffers");
  const auto stream = raft::resource::get_cuda_stream(handle);
  for_each_launch(
    handle,
    dataset,
    dataset_norms,
    n_rows,
    queries,
    query_norms,
    limits,
    n_queries,
    dim,
    max_mask_bytes,
    [&](const uint32_t* mask_words,
        const uint32_t* offsets,
        int64_t n_words,
        int64_t words_per_row,
        int64_t query_offset,
        int64_t row_offset) {
      // The pairs are placed from the count as it stands, which then moves on.
      append_set_bits_kernel<<<append_blocks(n_words), kAppendBlockSize, 0, stream.get()>>>(
        mask_words,
        offsets,
        n_words,
        words_per_row,
        query_offset,
        row_offset,
        n_rows,
        nullptr,
        0,
        out_queries,
        out_rows,
        count,
        capacity);
      launch_total_kernel<<<1, 1, 0, stream.get()>>>(mask_words, offsets, n_words, nullptr, count);
      RAFT_CUDA_TRY(cudaGetLastError());
    });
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
    int64_t*);                                                                       \
  template CUVS_EXPORT void append_bounded_gemm_tile<DataT>(                         \
    raft::resources const&,                                                          \
    const DataT*,                                                                    \
    const bounded_gemm_cutile_distance_t<DataT>*,                                    \
    int64_t,                                                                         \
    const DataT*,                                                                    \
    const bounded_gemm_cutile_distance_t<DataT>*,                                    \
    const bounded_gemm_cutile_distance_t<DataT>*,                                    \
    int64_t,                                                                         \
    int64_t,                                                                         \
    int64_t*,                                                                        \
    int64_t*,                                                                        \
    int64_t,                                                                         \
    int64_t*,                                                                        \
    size_t)

CUVS_INST_BOUNDED_GEMM_TILE(int8_t);
CUVS_INST_BOUNDED_GEMM_TILE(half);

#undef CUVS_INST_BOUNDED_GEMM_TILE

}  // namespace cuvs::neighbors::detail
