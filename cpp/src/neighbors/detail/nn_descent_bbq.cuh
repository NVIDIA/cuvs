/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "nn_descent_bbq_device.cuh"
#include "nn_descent_bbq_kernels.hpp"
#include "nn_descent_common.cuh"
#include <mma.h>

#include <cstdint>
#include <type_traits>

// Warp-level tensor-core dot products of i4 codes (0..15, two per byte) staged in shared memory as
// rows of RowStride bytes. A warp owns a WarpTile x WarpTile block of the output: accumulate() adds
// the dot products over one staged K range, store() writes the raw sums as raw_t.

namespace cuvs::neighbors::nn_descent::detail {

// Older architectures have incomplete INT8 fragments even when this template is not instantiated.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)

// Masks one nibble half of a packed-i4 fragment into `dst`, normalised to 0..15. The high half is
// shifted down so both halves reach the MMA at the same scale and can share one accumulator.
template <bool High, typename FragT>
__device__ __forceinline__ void select_packed_nibble(const FragT& src, FragT& dst)
{
  constexpr int kWords = FragT::num_elements / 4;
  static_assert(FragT::num_elements % 4 == 0, "fragment must be a whole number of u32 words");
  const auto* w = reinterpret_cast<const uint32_t*>(src.x);
  auto* d       = reinterpret_cast<uint32_t*>(dst.x);
#pragma unroll
  for (int i = 0; i < kWords; ++i) {
    d[i] = High ? ((w[i] >> 4) & 0x0f0f0f0fu) : (w[i] & 0x0f0f0f0fu);
  }
}

// The staged bytes are packed i4; the MMA reads them as u8 and splits the nibbles here rather than
// leaving it to ptxas. u4 MMA is native only through sm_89, and past that ptxas emits this same
// split out of line, once per MMA. Inlining it keeps the IMMAs in the loop body on every arch, and
// the 16x16x16 tile u8 allows drops SUB_M/SUB_N to 1.
template <int WarpTile, int RowStride>
struct i4_warp_mma_u8 {
  using raw_t = int;

  static constexpr int MMA_M = 16;
  static constexpr int MMA_N = 16;
  // A k-step reads 16 packed bytes = 32 codes; each nibble half is a separate MMA over MMA_K.
  static constexpr int MMA_K       = 16;
  static constexpr int KSTEP_BYTES = MMA_K;
  static constexpr int SUB_M       = WarpTile / MMA_M;
  static constexpr int SUB_N       = WarpTile / MMA_N;
  static_assert(WarpTile % MMA_M == 0 && WarpTile % MMA_N == 0,
                "the warp tile must be a whole number of native MMA tiles");
  static_assert(RowStride % 16 == 0, "row stride must preserve 16-byte IMMA row alignment");

  using a_frag_t = nvcuda::wmma::
    fragment<nvcuda::wmma::matrix_a, MMA_M, MMA_N, MMA_K, uint8_t, nvcuda::wmma::row_major>;
  using b_frag_t = nvcuda::wmma::
    fragment<nvcuda::wmma::matrix_b, MMA_M, MMA_N, MMA_K, uint8_t, nvcuda::wmma::col_major>;
  nvcuda::wmma::fragment<nvcuda::wmma::accumulator, MMA_M, MMA_N, MMA_K, int> c[SUB_M][SUB_N];

  __device__ __forceinline__ i4_warp_mma_u8()
  {
    for (int msub = 0; msub < SUB_M; ++msub) {
      for (int nsub = 0; nsub < SUB_N; ++nsub) {
        nvcuda::wmma::fill_fragment(c[msub][nsub], 0);
      }
    }
  }

  // a_frag depends only on (msub, kk); b_frag depends only on (nsub, kk) -- load each once per kk
  // and reuse across the other sub-tile index, instead of reloading redundantly inside a full
  // msub x nsub x kk cross product.
  // Kept rolled: unrolling the k-steps keeps more fragment live ranges simultaneous and costs a
  // block per SM in registers, for some intra-warp ILP.
  template <int RowBytes>
  __device__ __forceinline__ void accumulate(const uint8_t (*a)[RowStride],
                                             const uint8_t (*b)[RowStride],
                                             int row0,
                                             int col0)
  {
#pragma unroll 1
    for (int kk = 0; kk < RowBytes / KSTEP_BYTES; ++kk) {
      a_frag_t a_frag[SUB_M];
      b_frag_t b_frag[SUB_N];
      for (int msub = 0; msub < SUB_M; ++msub) {
        nvcuda::wmma::load_matrix_sync(
          a_frag[msub], a[row0 + msub * MMA_M] + kk * KSTEP_BYTES, RowStride);
      }
      for (int nsub = 0; nsub < SUB_N; ++nsub) {
        nvcuda::wmma::load_matrix_sync(
          b_frag[nsub], b[col0 + nsub * MMA_N] + kk * KSTEP_BYTES, RowStride);
      }
      // One scratch fragment per operand, reused across the halves.
      a_frag_t a_half[SUB_M];
      b_frag_t b_half[SUB_N];
      auto accumulate_half = [&](auto high_tag) {
        constexpr bool High = decltype(high_tag)::value;
        for (int msub = 0; msub < SUB_M; ++msub) {
          select_packed_nibble<High>(a_frag[msub], a_half[msub]);
        }
        for (int nsub = 0; nsub < SUB_N; ++nsub) {
          select_packed_nibble<High>(b_frag[nsub], b_half[nsub]);
        }
        for (int msub = 0; msub < SUB_M; ++msub) {
          for (int nsub = 0; nsub < SUB_N; ++nsub) {
            nvcuda::wmma::mma_sync(c[msub][nsub], a_half[msub], b_half[nsub], c[msub][nsub]);
          }
        }
      };
      accumulate_half(std::false_type{});
      accumulate_half(std::true_type{});
    }
  }

  template <int Stride>
  __device__ __forceinline__ void store(raw_t* dst, int row0, int col0) const
  {
    for (int msub = 0; msub < SUB_M; ++msub) {
      for (int nsub = 0; nsub < SUB_N; ++nsub) {
        nvcuda::wmma::store_matrix_sync(dst + (row0 + msub * MMA_M) * Stride + col0 + nsub * MMA_N,
                                        c[msub][nsub],
                                        Stride,
                                        nvcuda::wmma::mem_row_major);
      }
    }
  }
};

#endif

}  // namespace cuvs::neighbors::nn_descent::detail

namespace cuvs::neighbors::nn_descent::detail {

using bbq_raw::bbq_calculate_metric;
using bbq_raw::bbq_code_layout;
using bbq_raw::bbq_dequant_factors;
using bbq_encoding_view_t = bbq_raw::encoding;
using bbq_raw::get_dequant_factors;
using bbq_raw::packed_1b_to_4b;

template <int Planes, int RowStride, typename Index_t>
__device__ __forceinline__ void stage_tile_simt(uint8_t (*dst)[RowStride],
                                                const bbq_encoding_view_t& encoding,
                                                const Index_t* neighbors,
                                                const int count,
                                                const size_t base,
                                                const int plane_extent,
                                                const int num_load_u32,
                                                const int plane_tile_u32,
                                                const bool last_tile,
                                                const int warp_id,
                                                const int lane_id)
{
  constexpr int num_warps = BLOCK_SIZE / 32;
  for (int i = 0; i < MAX_NUM_BI_SAMPLES / num_warps; ++i) {
    const int idx = i * num_warps + warp_id;
    if (idx >= count) continue;
    auto* s         = reinterpret_cast<uint32_t*>(dst[idx]);
    const auto* src = reinterpret_cast<const uint32_t*>(
      encoding.codes + static_cast<int64_t>(neighbors[idx]) * encoding.row_bytes + base);
    for (int w = lane_id; w < num_load_u32; w += 32) {
#pragma unroll
      for (int p = 0; p < Planes; ++p) {
        s[p * plane_tile_u32 + w] = src[p * plane_extent + w];
      }
    }
    if (last_tile) {
      for (int w = num_load_u32 + lane_id; w < plane_tile_u32; w += 32) {
#pragma unroll
        for (int p = 0; p < Planes; ++p) {
          s[p * plane_tile_u32 + w] = 0;
        }
      }
    }
  }
}

template <bbq_code_layout Layout, int TileBytes, int RowStride, typename Index_t>
__device__ __forceinline__ void stage_promoted_tile(uint8_t (*dst)[RowStride],
                                                    const bbq_encoding_view_t& encoding,
                                                    const Index_t* neighbors,
                                                    const int count,
                                                    const int step,
                                                    const int native_row_bytes)
{
  static_assert(Layout == bbq_code_layout::packed_1b || Layout == bbq_code_layout::packed_4b,
                "int4 MMA path supports packed_1b (1b), packed_4b (4b)");
  constexpr int expansion       = Layout == bbq_code_layout::packed_1b ? 4 : 1;
  constexpr int native_tile     = TileBytes / expansion;
  constexpr int native_tile_u32 = native_tile / 4;
  static_assert(BLOCK_SIZE % native_tile_u32 == 0);
  constexpr int rows_per_pass = BLOCK_SIZE / native_tile_u32;
  static_assert(MAX_NUM_BI_SAMPLES % rows_per_pass == 0);

  const int base      = step * native_tile;
  const int remaining = native_row_bytes - base;
  const int num_load_u32 =
    (remaining < native_tile ? (remaining > 0 ? remaining : 0) : native_tile) / 4;

  for (int i = 0; i < MAX_NUM_BI_SAMPLES / rows_per_pass; ++i) {
    const int idx = i * rows_per_pass + threadIdx.x / native_tile_u32;
    const int w   = threadIdx.x % native_tile_u32;
    if (idx >= count) continue;
    auto* s         = reinterpret_cast<uint32_t*>(dst[idx]);
    const auto* src = reinterpret_cast<const uint32_t*>(
      encoding.codes + static_cast<int64_t>(neighbors[idx]) * encoding.row_bytes + base);
    if (w < num_load_u32) {
      if constexpr (expansion == 4) {
        reinterpret_cast<uint4*>(s)[w] = packed_1b_to_4b(src[w]);
      } else {
        s[w] = src[w];
      }
    } else {
      if constexpr (expansion == 4) {
        reinterpret_cast<uint4*>(s)[w] = uint4{0, 0, 0, 0};
      } else {
        s[w] = 0;
      }
    }
  }
}

template <typename Index_t>
__device__ __forceinline__ void stage_neighbor_lists(Index_t* new_neighbors,
                                                     Index_t* old_neighbors,
                                                     int* s_unique_counter,
                                                     const Index_t* graph_new,
                                                     const Index_t* rev_graph_new,
                                                     const Index_t* graph_old,
                                                     const Index_t* rev_graph_old,
                                                     const size_t list_id,
                                                     const int width,
                                                     const int2 new_size2,
                                                     const int2 old_size2,
                                                     int& new_size,
                                                     int& old_size)
{
  const int tx = threadIdx.x;
  if (tx < new_size2.x) {
    new_neighbors[tx] = graph_new[list_id * width + tx];
  } else if (tx < new_size) {
    new_neighbors[tx] = rev_graph_new[list_id * width + tx - new_size2.x];
  }
  if (tx < old_size2.x) {
    old_neighbors[tx] = graph_old[list_id * width + tx];
  } else if (tx < old_size) {
    old_neighbors[tx] = rev_graph_old[list_id * width + tx - old_size2.x];
  }
  __syncthreads();

  remove_duplicates(
    new_neighbors, new_size2.x, new_neighbors + new_size2.x, new_size2.y, s_unique_counter[0], 0);
  remove_duplicates(
    old_neighbors, old_size2.x, old_neighbors + old_size2.x, old_size2.y, s_unique_counter[1], 1);
  __syncthreads();
  new_size = new_size2.x + s_unique_counter[0];
  old_size = old_size2.x + s_unique_counter[1];
}

// Unified 2-phase (phase 0: new x new, phase 1: new x old) SIMT BBQ local-join kernel.
// Sharing one loop body across both phases halves PTX/SASS size and ptxas compile time with zero
// inner-loop overhead. packed_7b shares the packed_8b instantiation via packed_byte_mask (0x7f).
template <bbq_code_layout DocumentLayout,
          bbq_code_layout QueryLayout,
          typename Index_t,
          typename ID_t = InternalID_t<Index_t>,
          typename DistEpilogue_t>
__global__ void __launch_bounds__(BLOCK_SIZE)
  local_join_kernel_bbq_simt(const Index_t* graph_new,
                             const Index_t* rev_graph_new,
                             const int2* sizes_new,
                             const Index_t* graph_old,
                             const Index_t* rev_graph_old,
                             const int2* sizes_old,
                             const int width,
                             bbq_encoding_view_t dataset_document,
                             bbq_encoding_view_t dataset_query,
                             uint32_t quantizer_dim,
                             const float* centroid_norm_sq,
                             ID_t* graph,
                             DistData_t* dists,
                             int* locks,
                             cuvs::distance::DistanceType metric,
                             DistEpilogue_t dist_epilogue,
                             uint8_t packed_byte_mask)
{
  constexpr int document_planes = bbq_raw::get_code_planes(DocumentLayout);
  constexpr int query_planes    = bbq_raw::get_code_planes(QueryLayout);
  constexpr bool SelfJoin       = (DocumentLayout == QueryLayout);
  constexpr int QUERY_ROW_BYTES = 128;
  constexpr int BBQ_PAD         = alignof(uint32_t);
  constexpr int DOC_PAD         = SelfJoin ? BBQ_PAD : 0;
  static_assert((QUERY_ROW_BYTES + BBQ_PAD) % alignof(uint32_t) == 0);

  __shared__ int s_list[MAX_NUM_BI_SAMPLES * 2];
  __shared__ __align__(alignof(uint32_t)) uint8_t
    s_doc_vec[MAX_NUM_BI_SAMPLES][QUERY_ROW_BYTES / query_planes * document_planes + DOC_PAD];
  __shared__ __align__(alignof(uint32_t))
    uint8_t s_query_vec[MAX_NUM_BI_SAMPLES][QUERY_ROW_BYTES + BBQ_PAD];
  __shared__ DistData_t s_distances[MAX_NUM_BI_SAMPLES * SKEWED_MAX_NUM_BI_SAMPLES];
  __shared__ int s_unique_counter[2];
  __shared__ bbq_dequant_factors s_document_factors[MAX_NUM_BI_SAMPLES];

  if (threadIdx.x == 0) {
    s_unique_counter[0] = 0;
    s_unique_counter[1] = 0;
  }

  Index_t* new_neighbors = s_list;
  Index_t* old_neighbors = s_list + MAX_NUM_BI_SAMPLES;
  const size_t list_id   = blockIdx.x;
  const int2 new_size2   = sizes_new[list_id];
  const int2 old_size2   = sizes_old[list_id];
  int new_size           = new_size2.x + new_size2.y;
  int old_size           = old_size2.x + old_size2.y;
  const int tx           = threadIdx.x;

  if (!new_size) return;
  stage_neighbor_lists(new_neighbors,
                       old_neighbors,
                       s_unique_counter,
                       graph_new,
                       rev_graph_new,
                       graph_old,
                       rev_graph_old,
                       list_id,
                       width,
                       new_size2,
                       old_size2,
                       new_size,
                       old_size);

  const int warp_id       = threadIdx.x / 32;
  const int lane_id       = threadIdx.x % 32;
  constexpr int num_warps = BLOCK_SIZE / 32;

  for (int i = tx; i < new_size; i += BLOCK_SIZE) {
    s_document_factors[i] = get_dequant_factors(dataset_document, new_neighbors[i]);
  }
  __syncthreads();

  const int plane_bytes = static_cast<int>(dataset_document.row_bytes) / document_planes;
  assert(plane_bytes == static_cast<int>(dataset_query.row_bytes) / query_planes);
  constexpr int query_plane_tile = QUERY_ROW_BYTES / query_planes;
  constexpr int plane_tile       = query_plane_tile;
  constexpr int doc_row_bytes    = query_plane_tile * document_planes;
  static_assert(plane_tile % 4 == 0, "plane_tile must be 4-byte aligned for uint32 loads");
  static_assert((doc_row_bytes + DOC_PAD) % alignof(uint32_t) == 0,
                "document row stride must be 4-byte aligned for uint32 loads");
  static_assert(
    doc_row_bytes % document_planes == 0 && doc_row_bytes / document_planes == query_plane_tile,
    "document plane stride must match query plane stride");

  const int plane_extent             = plane_bytes / 4;
  constexpr int plane_tile_u32       = plane_tile / 4;
  constexpr int query_plane_tile_u32 = query_plane_tile / 4;
  const int n_tiles                  = ceil_div(plane_bytes, plane_tile);

  constexpr int num_pairs        = MAX_NUM_BI_SAMPLES * MAX_NUM_BI_SAMPLES;
  constexpr int pairs_per_thread = (num_pairs + BLOCK_SIZE - 1) / BLOCK_SIZE;
  const int my_col               = tx % MAX_NUM_BI_SAMPLES;

  for (int phase = 0; phase < 2; ++phase) {
    if (phase == 1) {
      if (!old_size) return;
      __syncthreads();
    }
    const Index_t* col_neighbors = (phase == 0) ? new_neighbors : old_neighbors;
    const int col_size           = (phase == 0) ? new_size : old_size;
    const bool alias_col         = SelfJoin && (phase == 0);
    const bool row_resident      = (phase == 1) && (n_tiles == 1);

    bbq_dequant_factors my_col_factors{};
    if (my_col < col_size) {
      my_col_factors = get_dequant_factors(dataset_query, col_neighbors[my_col]);
    }

    uint32_t acc[pairs_per_thread] = {};
    for (int step = 0; step < n_tiles; ++step) {
      const bool last_tile   = (step == n_tiles - 1);
      const int num_load     = last_tile ? plane_bytes - step * plane_tile : plane_tile;
      const int num_load_u32 = num_load / 4;
      const size_t base      = static_cast<size_t>(step) * plane_tile;
      if (!row_resident) {
        stage_tile_simt<document_planes, doc_row_bytes + DOC_PAD>(s_doc_vec,
                                                                  dataset_document,
                                                                  new_neighbors,
                                                                  new_size,
                                                                  base,
                                                                  plane_extent,
                                                                  num_load_u32,
                                                                  plane_tile_u32,
                                                                  last_tile,
                                                                  warp_id,
                                                                  lane_id);
      }
      if (!alias_col) {
        stage_tile_simt<query_planes, QUERY_ROW_BYTES + BBQ_PAD>(s_query_vec,
                                                                 dataset_query,
                                                                 col_neighbors,
                                                                 col_size,
                                                                 base,
                                                                 plane_extent,
                                                                 num_load_u32,
                                                                 query_plane_tile_u32,
                                                                 last_tile,
                                                                 warp_id,
                                                                 lane_id);
      }
      __syncthreads();

#pragma unroll
      for (int k = 0; k < pairs_per_thread; ++k) {
        const int pair_idx = tx + k * BLOCK_SIZE;
        if (pair_idx >= num_pairs) continue;
        const int row = pair_idx / MAX_NUM_BI_SAMPLES;
        const int col = pair_idx % MAX_NUM_BI_SAMPLES;
        if (row >= new_size || col >= col_size) continue;
        const uint8_t* row_b = alias_col ? s_doc_vec[col] : s_query_vec[col];
        if constexpr (QueryLayout == bbq_code_layout::packed_8b) {
          acc[k] += bbq_raw::code_inner_product_packed_8b(
            s_doc_vec[row], row_b, doc_row_bytes, 0, packed_byte_mask);
        } else {
          acc[k] += bbq_raw::code_inner_product(
            s_doc_vec[row], DocumentLayout, row_b, QueryLayout, doc_row_bytes);
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int k = 0; k < pairs_per_thread; ++k) {
      const int pair_idx = tx + k * BLOCK_SIZE;
      if (pair_idx >= num_pairs) continue;
      const int row = pair_idx / MAX_NUM_BI_SAMPLES;
      const int col = pair_idx % MAX_NUM_BI_SAMPLES;
      if (row >= new_size || col >= col_size) continue;
      s_distances[row * SKEWED_MAX_NUM_BI_SAMPLES + col] =
        bbq_calculate_metric(acc[k],
                             s_document_factors[row],
                             my_col_factors,
                             dataset_document,
                             dataset_query,
                             quantizer_dim,
                             centroid_norm_sq,
                             metric,
                             dist_epilogue,
                             new_neighbors[row],
                             col_neighbors[col]);
    }
    __syncthreads();

    for (int step = 0; step < ceil_div(new_size, num_warps); ++step) {
      const int idx_in_list = step * num_warps + tx / 32;
      if (idx_in_list >= new_size) continue;
      auto min_elem = get_min_item(s_list[idx_in_list],
                                   idx_in_list,
                                   col_neighbors,
                                   s_distances,
                                   true,
                                   SKEWED_MAX_NUM_BI_SAMPLES,
                                   col_size);
      if (min_elem.id() < gridDim.x) {
        insert_to_global_graph(min_elem, s_list[idx_in_list], graph, dists, locks);
      }
    }

    if (phase == 1) {
      for (int step = 0; step < ceil_div(old_size, num_warps); ++step) {
        const int idx_in_list = step * num_warps + tx / 32;
        if (idx_in_list >= old_size) continue;
        const int list_idx = idx_in_list + MAX_NUM_BI_SAMPLES;
        auto min_elem      = get_min_item(s_list[list_idx],
                                     idx_in_list,
                                     new_neighbors,
                                     s_distances,
                                     false,
                                     SKEWED_MAX_NUM_BI_SAMPLES,
                                     new_size);
        if (min_elem.id() < gridDim.x) {
          insert_to_global_graph(min_elem, s_list[list_idx], graph, dists, locks);
        }
      }
    }
  }
}

template <bbq_code_layout DocumentLayout,
          bbq_code_layout QueryLayout,
          typename Index_t,
          typename ID_t = InternalID_t<Index_t>,
          typename DistEpilogue_t>
__global__ void
#ifdef __CUDA_ARCH__
#if (__CUDA_ARCH__) == 700 || (__CUDA_ARCH__) == 800 || (__CUDA_ARCH__) == 900 || \
  (__CUDA_ARCH__) == 1000
__launch_bounds__(BLOCK_SIZE, 4)
#else
__launch_bounds__(BLOCK_SIZE)
#endif
#endif
  local_join_kernel_bbq_wmma(const Index_t* graph_new,
                             const Index_t* rev_graph_new,
                             const int2* sizes_new,
                             const Index_t* graph_old,
                             const Index_t* rev_graph_old,
                             const int2* sizes_old,
                             const int width,
                             const bbq_encoding_view_t dataset_document,
                             const bbq_encoding_view_t dataset_query,
                             uint32_t quantizer_dim,
                             const float* centroid_norm_sq,
                             ID_t* graph,
                             DistData_t* dists,
                             int* locks,
                             cuvs::distance::DistanceType metric,
                             DistEpilogue_t dist_epilogue)
{
#if (__CUDA_ARCH__ >= 750)
  constexpr int WARPS_PER_DIM = 4;
  static_assert(WARPS_PER_DIM * WARPS_PER_DIM == BLOCK_SIZE / 32,
                "warp grid must be square and match num_warps = BLOCK_SIZE/32");
  constexpr int WARP_TILE = MAX_NUM_BI_SAMPLES / WARPS_PER_DIM;
  static_assert(MAX_NUM_BI_SAMPLES % WARPS_PER_DIM == 0, "warps must evenly tile the output");

  constexpr int BBQ_ROW_BYTES = 128;
  constexpr int MMA_PAD       = 16;
  constexpr int ROW_STRIDE    = BBQ_ROW_BYTES + MMA_PAD;
  using warp_mma              = i4_warp_mma_u8<WARP_TILE, ROW_STRIDE>;
  static_assert(BBQ_ROW_BYTES % warp_mma::KSTEP_BYTES == 0, "a tile must be whole k-steps");

  constexpr int MMA_STORE_STRIDE = SKEWED_MAX_NUM_BI_SAMPLES;

  __shared__ int s_list[MAX_NUM_BI_SAMPLES * 2];
  __shared__ __align__(16) uint8_t s_row_vec[MAX_NUM_BI_SAMPLES][ROW_STRIDE];
  __shared__ __align__(16) DistData_t s_distances[MAX_NUM_BI_SAMPLES * MMA_STORE_STRIDE];
  static_assert(sizeof(s_distances) >= MAX_NUM_BI_SAMPLES * ROW_STRIDE,
                "s_col_vec aliases s_distances's memory and must fit inside it");
  auto(*s_col_vec)[ROW_STRIDE] = reinterpret_cast<uint8_t (*)[ROW_STRIDE]>(s_distances);
  __shared__ int s_unique_counter[2];
  __shared__ bbq_dequant_factors s_document_factors[MAX_NUM_BI_SAMPLES];

  if (threadIdx.x == 0) {
    s_unique_counter[0] = 0;
    s_unique_counter[1] = 0;
  }

  Index_t* new_neighbors = s_list;
  Index_t* old_neighbors = s_list + MAX_NUM_BI_SAMPLES;
  const size_t list_id   = blockIdx.x;
  const int2 new_size2   = sizes_new[list_id];
  const int2 old_size2   = sizes_old[list_id];
  int new_size           = new_size2.x + new_size2.y;
  int old_size           = old_size2.x + old_size2.y;
  const int tx           = threadIdx.x;

  if (!new_size) return;
  stage_neighbor_lists(new_neighbors,
                       old_neighbors,
                       s_unique_counter,
                       graph_new,
                       rev_graph_new,
                       graph_old,
                       rev_graph_old,
                       list_id,
                       width,
                       new_size2,
                       old_size2,
                       new_size,
                       old_size);

  const int warp_id            = threadIdx.x / 32;
  constexpr int num_warps      = BLOCK_SIZE / 32;
  const int doc_row_bytes      = static_cast<int>(dataset_document.row_bytes);
  const int query_row_bytes    = static_cast<int>(dataset_query.row_bytes);
  const int promoted_row_bytes = static_cast<int>((quantizer_dim + 1) / 2);
  const int n_tiles            = ceil_div(promoted_row_bytes, BBQ_ROW_BYTES);

  const int warp_id_y = warp_id / WARPS_PER_DIM;
  const int warp_id_x = warp_id % WARPS_PER_DIM;
  const int row0      = warp_id_y * WARP_TILE;
  const int col0      = warp_id_x * WARP_TILE;

  for (int i = tx; i < new_size; i += BLOCK_SIZE) {
    s_document_factors[i] = get_dequant_factors(dataset_document, new_neighbors[i]);
  }
  __syncthreads();

  for (int phase = 0; phase < 2; ++phase) {
    if (phase == 1) {
      if (!old_size) return;
      __syncthreads();
    }
    const Index_t* col_neighbors = (phase == 0) ? new_neighbors : old_neighbors;
    const int col_size           = (phase == 0) ? new_size : old_size;
    const bool row_resident      = (phase == 1) && (n_tiles == 1);
    const bool alias_col         = (DocumentLayout == QueryLayout) && (phase == 0);
    const auto* col_buf          = alias_col ? s_row_vec : s_col_vec;
    const bool warp_active       = row0 < new_size && col0 < col_size;
    warp_mma mma;

    for (int step = 0; step < n_tiles; ++step) {
      if (!row_resident) {
        stage_promoted_tile<DocumentLayout, BBQ_ROW_BYTES>(
          s_row_vec, dataset_document, new_neighbors, new_size, step, doc_row_bytes);
      }
      if (!alias_col) {
        stage_promoted_tile<QueryLayout, BBQ_ROW_BYTES>(
          s_col_vec, dataset_query, col_neighbors, col_size, step, query_row_bytes);
      }
      __syncthreads();
      if (warp_active) { mma.template accumulate<BBQ_ROW_BYTES>(s_row_vec, col_buf, row0, col0); }
      __syncthreads();
    }

    using raw_t    = typename warp_mma::raw_t;
    auto* raw_view = reinterpret_cast<raw_t*>(s_distances);
    if (warp_active) { mma.template store<MMA_STORE_STRIDE>(raw_view, row0, col0); }
    __syncthreads();

    const int my_col = tx % MAX_NUM_BI_SAMPLES;
    bbq_dequant_factors my_col_factors{};
    if (my_col < col_size) {
      my_col_factors = alias_col ? s_document_factors[my_col]
                                 : get_dequant_factors(dataset_query, col_neighbors[my_col]);
    }

    constexpr int total_cells = MAX_NUM_BI_SAMPLES * MAX_NUM_BI_SAMPLES;
    for (int i = tx; i < total_cells; i += BLOCK_SIZE) {
      const int row = i / MAX_NUM_BI_SAMPLES;
      const int col = i % MAX_NUM_BI_SAMPLES;
      if (row >= new_size || col >= col_size) continue;
      const int distance0    = row * MMA_STORE_STRIDE + col;
      const Index_t doc_id   = new_neighbors[row];
      const Index_t query_id = col_neighbors[col];
      const auto raw         = static_cast<uint32_t>(raw_view[distance0]);
      s_distances[distance0] = bbq_calculate_metric(raw,
                                                    s_document_factors[row],
                                                    my_col_factors,
                                                    dataset_document,
                                                    dataset_query,
                                                    quantizer_dim,
                                                    centroid_norm_sq,
                                                    metric,
                                                    dist_epilogue,
                                                    doc_id,
                                                    query_id);
    }
    __syncthreads();

    for (int step = 0; step < ceil_div(new_size, num_warps); ++step) {
      const int idx_in_list = step * num_warps + tx / 32;
      if (idx_in_list >= new_size) continue;
      auto min_elem = get_min_item(s_list[idx_in_list],
                                   idx_in_list,
                                   col_neighbors,
                                   s_distances,
                                   true,
                                   MMA_STORE_STRIDE,
                                   col_size);
      if (min_elem.id() < gridDim.x) {
        insert_to_global_graph(min_elem, s_list[idx_in_list], graph, dists, locks);
      }
    }

    if (phase == 1) {
      for (int step = 0; step < ceil_div(old_size, num_warps); ++step) {
        const int idx_in_list = step * num_warps + tx / 32;
        if (idx_in_list >= old_size) continue;
        const int list_idx = idx_in_list + MAX_NUM_BI_SAMPLES;
        auto min_elem      = get_min_item(s_list[list_idx],
                                     idx_in_list,
                                     new_neighbors,
                                     s_distances,
                                     false,
                                     MMA_STORE_STRIDE,
                                     new_size);
        if (min_elem.id() < gridDim.x) {
          insert_to_global_graph(min_elem, s_list[list_idx], graph, dists, locks);
        }
      }
    }
  }
#endif  // (__CUDA_ARCH__ >= 750)
}

CUVS_EXPORT void check_bbq_wmma_arch();

}  // namespace cuvs::neighbors::nn_descent::detail
