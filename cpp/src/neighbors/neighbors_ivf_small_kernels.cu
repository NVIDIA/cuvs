/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ivf_common_device.cuh"
#include "ivf_flat/ivf_flat_helpers_kernels.hpp"

#include <cuvs/core/export.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::ivf_flat::detail {
namespace {

constexpr uint32_t kGroupSize     = 32;
constexpr uint32_t kGroupMask     = kGroupSize - 1;
constexpr uint32_t kPackBlockSize = 256;
constexpr uint32_t kPackMaxGridY  = 65535;

__device__ __forceinline__ auto list_position(uint32_t offset,
                                              const uint32_t* indices,
                                              uint32_t row) -> uint32_t
{
  return indices == nullptr ? (offset + row) : indices[row];
}

__device__ __forceinline__ auto interleaved_offset(
  uint32_t pos, uint32_t dim, uint32_t veclen, uint32_t l, uint32_t j) -> size_t
{
  const uint32_t group_offset = pos & ~kGroupMask;
  const uint32_t ingroup_id   = (pos & kGroupMask) * veclen;
  return static_cast<size_t>(group_offset) * dim + static_cast<size_t>(l) * kGroupSize +
         ingroup_id + j;
}

template <typename ElemT>
__global__ void pack_interleaved_list_kernel(const ElemT* codes,
                                             ElemT* list_data,
                                             uint32_t n_rows,
                                             uint32_t dim,
                                             uint32_t veclen,
                                             uint32_t offset,
                                             const uint32_t* indices)
{
  const uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
  if (ix >= kGroupSize * dim) { return; }
  const uint32_t chunk_size   = kGroupSize * veclen;
  const uint32_t chunk_ix     = ix / chunk_size;
  const uint32_t in_chunk     = ix - chunk_ix * chunk_size;
  const uint32_t row_in_group = in_chunk / veclen;
  const uint32_t j            = in_chunk - row_in_group * veclen;
  const uint32_t l            = chunk_ix * veclen;
  const uint32_t n_groups     = (n_rows - 1) / kGroupSize + 1;
  for (uint32_t group = blockIdx.y; group < n_groups; group += gridDim.y) {
    const uint32_t row = group * kGroupSize + row_in_group;
    if (row < n_rows) {
      const uint32_t dst_ix = list_position(offset, indices, row);
      list_data[interleaved_offset(dst_ix, dim, veclen, l, j)] =
        codes[static_cast<size_t>(row) * dim + l + j];
    }
  }
}

template <typename ElemT>
__global__ void unpack_interleaved_list_kernel(const ElemT* list_data,
                                               ElemT* codes,
                                               uint32_t n_rows,
                                               uint32_t dim,
                                               uint32_t veclen,
                                               uint32_t offset,
                                               const uint32_t* indices)
{
  const uint32_t ix = blockIdx.x * blockDim.x + threadIdx.x;
  if (ix >= kGroupSize * dim) { return; }
  const uint32_t row_in_group = ix / dim;
  const uint32_t c            = ix - row_in_group * dim;
  const uint32_t j            = c % veclen;
  const uint32_t l            = c - j;
  const uint32_t n_groups     = (n_rows - 1) / kGroupSize + 1;
  for (uint32_t group = blockIdx.y; group < n_groups; group += gridDim.y) {
    const uint32_t row = group * kGroupSize + row_in_group;
    if (row < n_rows) {
      const uint32_t src_ix = list_position(offset, indices, row);
      codes[static_cast<size_t>(row) * dim + c] =
        list_data[interleaved_offset(src_ix, dim, veclen, l, j)];
    }
  }
}

template <typename ElemT, typename SourceIdxT>
__global__ void build_index_kernel(const uint32_t* labels,
                                   const ElemT* source_vecs,
                                   const SourceIdxT* source_ixs,
                                   ElemT* const* list_data_ptrs,
                                   int64_t* const* list_index_ptrs,
                                   uint32_t* list_sizes_ptr,
                                   int64_t n_rows,
                                   uint32_t dim,
                                   uint32_t veclen,
                                   int64_t batch_offset,
                                   bool gather_src)
{
  const int64_t i =
    static_cast<int64_t>(blockDim.x) * static_cast<int64_t>(blockIdx.x) + threadIdx.x;
  if (i >= n_rows) { return; }
  const SourceIdxT source_ix =
    source_ixs == nullptr ? static_cast<SourceIdxT>(i + batch_offset) : source_ixs[i];
  constexpr SourceIdxT kInvalid =
    (std::numeric_limits<SourceIdxT>::is_signed ? SourceIdxT{0}
                                                : std::numeric_limits<SourceIdxT>::max()) -
    1;
  constexpr SourceIdxT kUpper = std::numeric_limits<SourceIdxT>::max();
  if (source_ix == kInvalid || source_ix == kUpper) { return; }

  const uint32_t list_id              = labels[i];
  const uint32_t inlist_id            = atomicAdd(list_sizes_ptr + list_id, 1u);
  list_index_ptrs[list_id][inlist_id] = static_cast<int64_t>(source_ix);

  const uint32_t group_offset = inlist_id & ~kGroupMask;
  const uint32_t ingroup_id   = (inlist_id & kGroupMask) * veclen;
  ElemT* list_data = list_data_ptrs[list_id] + static_cast<size_t>(group_offset) * dim + ingroup_id;
  const int64_t src_row = gather_src ? static_cast<int64_t>(source_ix) : i;
  const ElemT* src_vec  = source_vecs + static_cast<size_t>(src_row) * dim;

  for (uint32_t l = 0; l < dim; l += veclen) {
    for (uint32_t j = 0; j < veclen; ++j) {
      list_data[static_cast<size_t>(l) * kGroupSize + j] = src_vec[l + j];
    }
  }
}

template <int BlockSize, typename ElemT, typename SourceIdxT>
__launch_bounds__(BlockSize) __global__
  void build_index_warp_kernel(const uint32_t* labels,
                               const ElemT* source_vecs,
                               const SourceIdxT* source_ixs,
                               ElemT* const* list_data_ptrs,
                               int64_t* const* list_index_ptrs,
                               uint32_t* list_sizes_ptr,
                               int64_t n_rows,
                               uint32_t dim,
                               uint32_t veclen,
                               int64_t batch_offset,
                               bool gather_src)
{
  constexpr uint32_t kWarpSize      = kGroupSize;
  constexpr uint32_t kWarpsPerBlock = BlockSize / kWarpSize;
  const uint32_t lane_id            = threadIdx.x % kWarpSize;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kWarpsPerBlock) +
                    static_cast<int64_t>(threadIdx.x / kWarpSize);
  if (i >= n_rows) { return; }

  const SourceIdxT source_ix =
    source_ixs == nullptr ? static_cast<SourceIdxT>(i + batch_offset) : source_ixs[i];
  constexpr SourceIdxT kInvalid =
    (std::numeric_limits<SourceIdxT>::is_signed ? SourceIdxT{0}
                                                : std::numeric_limits<SourceIdxT>::max()) -
    1;
  constexpr SourceIdxT kUpper = std::numeric_limits<SourceIdxT>::max();
  if (source_ix == kInvalid || source_ix == kUpper) { return; }

  uint32_t list_id   = 0;
  uint32_t inlist_id = 0;
  if (lane_id == 0) {
    list_id                             = labels[i];
    inlist_id                           = atomicAdd(list_sizes_ptr + list_id, 1u);
    list_index_ptrs[list_id][inlist_id] = static_cast<int64_t>(source_ix);
  }
  list_id   = __shfl_sync(0xFFFFFFFFu, list_id, 0);
  inlist_id = __shfl_sync(0xFFFFFFFFu, inlist_id, 0);

  const uint32_t group_offset = inlist_id & ~kGroupMask;
  const uint32_t ingroup_id   = (inlist_id & kGroupMask) * veclen;
  ElemT* list_data = list_data_ptrs[list_id] + static_cast<size_t>(group_offset) * dim + ingroup_id;
  const int64_t src_row = gather_src ? static_cast<int64_t>(source_ix) : i;
  const ElemT* src_vec  = source_vecs + static_cast<size_t>(src_row) * dim;

  for (uint32_t l = lane_id * veclen; l < dim; l += kWarpSize * veclen) {
    for (uint32_t j = 0; j < veclen; ++j) {
      list_data[static_cast<size_t>(l) * kGroupSize + j] = src_vec[l + j];
    }
  }
}

__global__ void fill_refinement_labels_kernel(uint32_t* labels,
                                              int64_t total,
                                              uint32_t n_candidates)
{
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) { labels[i] = static_cast<uint32_t>(i / static_cast<int64_t>(n_candidates)); }
}

__device__ inline uint32_t find_chunk_ix(uint32_t& sample_ix,
                                         uint32_t n_probes,
                                         const uint32_t* chunk_indices)
{
  uint32_t ix_min = 0;
  uint32_t ix_max = n_probes;
  do {
    const uint32_t i = (ix_min + ix_max) / 2;
    if (chunk_indices[i] <= sample_ix) {
      ix_min = i + 1;
    } else {
      ix_max = i;
    }
  } while (ix_min < ix_max);
  if (ix_min > 0) { sample_ix -= chunk_indices[ix_min - 1]; }
  return ix_min;
}

template <typename IdxT>
__launch_bounds__(256) __global__
  void postprocess_neighbors_kernel(IdxT* neighbors_out,
                                    const uint32_t* neighbors_in,
                                    const int64_t* const* db_indices,
                                    const uint32_t* clusters_to_probe,
                                    const uint32_t* chunk_indices,
                                    uint32_t n_queries,
                                    uint32_t n_probes,
                                    uint32_t topk)
{
  const uint64_t i        = threadIdx.x + 256ull * static_cast<uint64_t>(blockIdx.x);
  const uint32_t query_ix = static_cast<uint32_t>(i / static_cast<uint64_t>(topk));
  if (query_ix >= n_queries) { return; }
  const uint32_t k = static_cast<uint32_t>(i % static_cast<uint64_t>(topk));
  neighbors_in += static_cast<size_t>(query_ix) * topk;
  neighbors_out += static_cast<size_t>(query_ix) * topk;
  chunk_indices += static_cast<size_t>(query_ix) * n_probes;
  clusters_to_probe += static_cast<size_t>(query_ix) * n_probes;
  uint32_t data_ix        = neighbors_in[k];
  const uint32_t chunk_ix = find_chunk_ix(data_ix, n_probes, chunk_indices);
  const bool valid        = chunk_ix < n_probes;
  neighbors_out[k] = valid ? static_cast<IdxT>(db_indices[clusters_to_probe[chunk_ix]][data_ix])
                           : std::numeric_limits<IdxT>::max();
}

}  // namespace

cudaError_t launch_pack_interleaved_bytes(const void* codes,
                                          void* list_data,
                                          uint32_t n_rows,
                                          uint32_t dim,
                                          uint32_t veclen,
                                          uint32_t offset,
                                          const uint32_t* indices,
                                          int elem_bytes,
                                          cudaStream_t stream)
{
  if (n_rows == 0 || dim == 0) { return cudaSuccess; }
  if (veclen == 0 || dim % veclen != 0) { return cudaErrorInvalidValue; }
  const uint32_t group_elems = kGroupSize * dim;
  const uint32_t n_groups    = (n_rows - 1) / kGroupSize + 1;
  const dim3 threads(std::min(kPackBlockSize, group_elems), 1, 1);
  const dim3 blocks((group_elems - 1) / threads.x + 1, std::min(n_groups, kPackMaxGridY), 1);
  switch (elem_bytes) {
    case 1:
      pack_interleaved_list_kernel<uint8_t>
        <<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(codes),
                                         static_cast<uint8_t*>(list_data),
                                         n_rows,
                                         dim,
                                         veclen,
                                         offset,
                                         indices);
      break;
    case 2:
      pack_interleaved_list_kernel<uint16_t>
        <<<blocks, threads, 0, stream>>>(static_cast<const uint16_t*>(codes),
                                         static_cast<uint16_t*>(list_data),
                                         n_rows,
                                         dim,
                                         veclen,
                                         offset,
                                         indices);
      break;
    case 4:
      pack_interleaved_list_kernel<uint32_t>
        <<<blocks, threads, 0, stream>>>(static_cast<const uint32_t*>(codes),
                                         static_cast<uint32_t*>(list_data),
                                         n_rows,
                                         dim,
                                         veclen,
                                         offset,
                                         indices);
      break;
    default: return cudaErrorInvalidValue;
  }
  return cudaPeekAtLastError();
}

cudaError_t launch_unpack_interleaved_bytes(const void* list_data,
                                            void* codes,
                                            uint32_t n_rows,
                                            uint32_t dim,
                                            uint32_t veclen,
                                            uint32_t offset,
                                            const uint32_t* indices,
                                            int elem_bytes,
                                            cudaStream_t stream)
{
  if (n_rows == 0 || dim == 0) { return cudaSuccess; }
  if (veclen == 0 || dim % veclen != 0) { return cudaErrorInvalidValue; }
  const uint32_t group_elems = kGroupSize * dim;
  const uint32_t n_groups    = (n_rows - 1) / kGroupSize + 1;
  const dim3 threads(std::min(kPackBlockSize, group_elems), 1, 1);
  const dim3 blocks((group_elems - 1) / threads.x + 1, std::min(n_groups, kPackMaxGridY), 1);
  switch (elem_bytes) {
    case 1:
      unpack_interleaved_list_kernel<uint8_t>
        <<<blocks, threads, 0, stream>>>(static_cast<const uint8_t*>(list_data),
                                         static_cast<uint8_t*>(codes),
                                         n_rows,
                                         dim,
                                         veclen,
                                         offset,
                                         indices);
      break;
    case 2:
      unpack_interleaved_list_kernel<uint16_t>
        <<<blocks, threads, 0, stream>>>(static_cast<const uint16_t*>(list_data),
                                         static_cast<uint16_t*>(codes),
                                         n_rows,
                                         dim,
                                         veclen,
                                         offset,
                                         indices);
      break;
    case 4:
      unpack_interleaved_list_kernel<uint32_t>
        <<<blocks, threads, 0, stream>>>(static_cast<const uint32_t*>(list_data),
                                         static_cast<uint32_t*>(codes),
                                         n_rows,
                                         dim,
                                         veclen,
                                         offset,
                                         indices);
      break;
    default: return cudaErrorInvalidValue;
  }
  return cudaPeekAtLastError();
}

namespace {
template <typename ElemT, typename SourceIdxT>
void dispatch_build_index(const uint32_t* labels,
                          const ElemT* source_vecs,
                          const SourceIdxT* source_ixs,
                          ElemT* const* list_data_ptrs,
                          int64_t* const* list_index_ptrs,
                          uint32_t* list_sizes_ptr,
                          int64_t n_rows,
                          uint32_t dim,
                          uint32_t veclen,
                          int64_t batch_offset,
                          bool gather_src,
                          cudaStream_t stream)
{
  constexpr int kBuildBlockSize = 256;
  if (dim >= kGroupSize * veclen) {
    constexpr int64_t kWarpsPerBlock = kBuildBlockSize / kGroupSize;
    const unsigned int grid =
      static_cast<unsigned int>((n_rows + kWarpsPerBlock - 1) / kWarpsPerBlock);
    build_index_warp_kernel<kBuildBlockSize, ElemT, SourceIdxT>
      <<<grid, kBuildBlockSize, 0, stream>>>(labels,
                                             source_vecs,
                                             source_ixs,
                                             list_data_ptrs,
                                             list_index_ptrs,
                                             list_sizes_ptr,
                                             n_rows,
                                             dim,
                                             veclen,
                                             batch_offset,
                                             gather_src);
  } else {
    const unsigned int grid =
      static_cast<unsigned int>((n_rows + kBuildBlockSize - 1) / kBuildBlockSize);
    build_index_kernel<ElemT, SourceIdxT><<<grid, kBuildBlockSize, 0, stream>>>(labels,
                                                                                source_vecs,
                                                                                source_ixs,
                                                                                list_data_ptrs,
                                                                                list_index_ptrs,
                                                                                list_sizes_ptr,
                                                                                n_rows,
                                                                                dim,
                                                                                veclen,
                                                                                batch_offset,
                                                                                gather_src);
  }
}
}  // namespace

cudaError_t launch_build_index_bytes_i64(const uint32_t* labels,
                                         const void* source_vecs,
                                         const int64_t* source_ixs,
                                         void* const* list_data_ptrs,
                                         int64_t* const* list_index_ptrs,
                                         uint32_t* list_sizes_ptr,
                                         int64_t n_rows,
                                         uint32_t dim,
                                         uint32_t veclen,
                                         int64_t batch_offset,
                                         bool gather_src,
                                         int elem_bytes,
                                         cudaStream_t stream)
{
  if (n_rows <= 0) { return cudaSuccess; }
  switch (elem_bytes) {
    case 1:
      dispatch_build_index<uint8_t, int64_t>(labels,
                                             static_cast<const uint8_t*>(source_vecs),
                                             source_ixs,
                                             reinterpret_cast<uint8_t* const*>(list_data_ptrs),
                                             list_index_ptrs,
                                             list_sizes_ptr,
                                             n_rows,
                                             dim,
                                             veclen,
                                             batch_offset,
                                             gather_src,
                                             stream);
      break;
    case 2:
      dispatch_build_index<uint16_t, int64_t>(labels,
                                              static_cast<const uint16_t*>(source_vecs),
                                              source_ixs,
                                              reinterpret_cast<uint16_t* const*>(list_data_ptrs),
                                              list_index_ptrs,
                                              list_sizes_ptr,
                                              n_rows,
                                              dim,
                                              veclen,
                                              batch_offset,
                                              gather_src,
                                              stream);
      break;
    case 4:
      dispatch_build_index<uint32_t, int64_t>(labels,
                                              static_cast<const uint32_t*>(source_vecs),
                                              source_ixs,
                                              reinterpret_cast<uint32_t* const*>(list_data_ptrs),
                                              list_index_ptrs,
                                              list_sizes_ptr,
                                              n_rows,
                                              dim,
                                              veclen,
                                              batch_offset,
                                              gather_src,
                                              stream);
      break;
    default: return cudaErrorInvalidValue;
  }
  return cudaPeekAtLastError();
}

cudaError_t launch_build_index_f32_u32(const uint32_t* labels,
                                       const float* source_vecs,
                                       const uint32_t* source_ixs,
                                       float* const* list_data_ptrs,
                                       int64_t* const* list_index_ptrs,
                                       uint32_t* list_sizes_ptr,
                                       int64_t n_rows,
                                       uint32_t dim,
                                       uint32_t veclen,
                                       int64_t batch_offset,
                                       cudaStream_t stream)
{
  if (n_rows <= 0) { return cudaSuccess; }
  dispatch_build_index<uint32_t, uint32_t>(labels,
                                           reinterpret_cast<const uint32_t*>(source_vecs),
                                           source_ixs,
                                           reinterpret_cast<uint32_t* const*>(list_data_ptrs),
                                           list_index_ptrs,
                                           list_sizes_ptr,
                                           n_rows,
                                           dim,
                                           veclen,
                                           batch_offset,
                                           true,
                                           stream);
  return cudaPeekAtLastError();
}

cudaError_t launch_fill_refinement_labels(uint32_t* labels,
                                          int64_t n_queries,
                                          uint32_t n_candidates,
                                          cudaStream_t stream)
{
  const int64_t total = n_queries * static_cast<int64_t>(n_candidates);
  if (total <= 0) { return cudaSuccess; }
  constexpr int64_t kBlock = 256;
  const unsigned int grid  = static_cast<unsigned int>((total + kBlock - 1) / kBlock);
  fill_refinement_labels_kernel<<<grid, 256, 0, stream>>>(labels, total, n_candidates);
  return cudaPeekAtLastError();
}

cudaError_t launch_postprocess_neighbors_i64(int64_t* neighbors_out,
                                             const uint32_t* neighbors_in,
                                             const int64_t* const* db_indices,
                                             const uint32_t* clusters_to_probe,
                                             const uint32_t* chunk_indices,
                                             uint32_t n_queries,
                                             uint32_t n_probes,
                                             uint32_t topk,
                                             cudaStream_t stream)
{
  const size_t total = static_cast<size_t>(n_queries) * static_cast<size_t>(topk);
  if (total == 0) { return cudaSuccess; }
  const unsigned int grid = static_cast<unsigned int>((total + 255) / 256);
  postprocess_neighbors_kernel<int64_t><<<grid, 256, 0, stream>>>(neighbors_out,
                                                                  neighbors_in,
                                                                  db_indices,
                                                                  clusters_to_probe,
                                                                  chunk_indices,
                                                                  n_queries,
                                                                  n_probes,
                                                                  topk);
  return cudaPeekAtLastError();
}

cudaError_t launch_postprocess_neighbors_u32(uint32_t* neighbors_out,
                                             const uint32_t* neighbors_in,
                                             const int64_t* const* db_indices,
                                             const uint32_t* clusters_to_probe,
                                             const uint32_t* chunk_indices,
                                             uint32_t n_queries,
                                             uint32_t n_probes,
                                             uint32_t topk,
                                             cudaStream_t stream)
{
  const size_t total = static_cast<size_t>(n_queries) * static_cast<size_t>(topk);
  if (total == 0) { return cudaSuccess; }
  const unsigned int grid = static_cast<unsigned int>((total + 255) / 256);
  postprocess_neighbors_kernel<uint32_t><<<grid, 256, 0, stream>>>(neighbors_out,
                                                                   neighbors_in,
                                                                   db_indices,
                                                                   clusters_to_probe,
                                                                   chunk_indices,
                                                                   n_queries,
                                                                   n_probes,
                                                                   topk);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::ivf_flat::detail

namespace cuvs::neighbors::detail {
namespace {

__global__ void l2_exp_tile_epilogue_kernel(float* dist,
                                            const float* row_norms,
                                            const float* col_norms,
                                            int64_t row_off,
                                            int64_t col_off,
                                            int64_t total,
                                            int64_t n_cols,
                                            bool take_sqrt)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) { return; }
  const int64_t row = row_off + (idx / n_cols);
  const int64_t col = col_off + (idx % n_cols);
  float val         = row_norms[row] + col_norms[col] - 2.0f * dist[idx];
  val               = val < 0.0f ? 0.0f : val;
  dist[idx]         = take_sqrt ? sqrtf(val) : val;
}

__global__ void cosine_tile_epilogue_kernel(float* dist,
                                            const float* row_norms,
                                            const float* col_norms,
                                            int64_t row_off,
                                            int64_t col_off,
                                            int64_t total,
                                            int64_t n_cols)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) { return; }
  const int64_t row = row_off + (idx / n_cols);
  const int64_t col = col_off + (idx % n_cols);
  dist[idx]         = 1.0f - dist[idx] / (row_norms[row] * col_norms[col]);
}

__global__ void l2_scored_finalize_kernel(float* kept,
                                          const float* row_norms,
                                          int64_t row_off,
                                          int64_t total,
                                          int64_t current_k,
                                          bool take_sqrt)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) { return; }
  float val = row_norms[row_off + idx / current_k] + kept[idx];
  val       = val < 0.0f ? 0.0f : val;
  kept[idx] = take_sqrt ? sqrtf(val) : val;
}

__global__ void apply_filter_mask_kernel(float* dist,
                                         const uint32_t* filter_bits,
                                         int64_t row_off,
                                         int64_t col_off,
                                         int64_t total,
                                         int64_t n_cols,
                                         int64_t filter_stride,
                                         float masked_distance)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) { return; }
  const int64_t row      = row_off + (idx / n_cols);
  const int64_t col      = col_off + (idx % n_cols);
  const int64_t g_idx    = row * filter_stride + col;
  const int64_t item_idx = g_idx >> 5;
  const uint32_t bit_idx = static_cast<uint32_t>(g_idx & 31);
  if ((filter_bits[item_idx] & (uint32_t{1} << bit_idx)) == 0u) { dist[idx] = masked_distance; }
}

__global__ void scatter_tile_topk_kernel(const float* in_dist,
                                         const int64_t* in_idx,
                                         float* out_dist,
                                         int64_t* out_idx,
                                         int64_t total,
                                         int64_t current_k,
                                         int64_t out_cols,
                                         int64_t out_col_off,
                                         int64_t col_idx_off)
{
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) { return; }
  const int64_t row     = i / current_k;
  const int64_t col     = i % current_k;
  const int64_t out_pos = row * out_cols + out_col_off + col;
  out_dist[out_pos]     = in_dist[i];
  out_idx[out_pos]      = in_idx[i] + col_idx_off;
}

__global__ void fill_missing_neighbors_kernel(const float* in_dist,
                                              const int64_t* in_idx,
                                              float* out_dist,
                                              int64_t* out_idx,
                                              int64_t total,
                                              int64_t n_valid,
                                              int64_t k,
                                              float missing_distance)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) { return; }
  const int64_t row = idx / k;
  const int64_t col = idx % k;
  if (col < n_valid) {
    out_dist[idx] = in_dist[row * n_valid + col];
    out_idx[idx]  = in_idx[row * n_valid + col];
  } else {
    out_dist[idx] = missing_distance;
    out_idx[idx]  = int64_t{-1};
  }
}

__global__ void epilogue_on_csr_kernel(float* __restrict__ compressed_C,
                                       const int64_t* __restrict__ rows,
                                       const int64_t* __restrict__ cols,
                                       const float* __restrict__ q_norms,
                                       const float* __restrict__ r_norms,
                                       int64_t nnz,
                                       int mode)
{
  const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= nnz) { return; }
  const float dot    = compressed_C[tid];
  const float q_norm = q_norms[rows[tid]];
  const float r_norm = r_norms[cols[tid]];
  if (mode == 0) {
    compressed_C[tid] = -2.0f * dot + q_norm + r_norm;
  } else if (mode == 1) {
    compressed_C[tid] = sqrtf(-2.0f * dot + q_norm + r_norm);
  } else {
    compressed_C[tid] = 1.0f - dot / (q_norm * r_norm);
  }
}

inline unsigned int grid_1d(int64_t n, int64_t block = 256)
{
  return static_cast<unsigned int>((n + block - 1) / block);
}

}  // namespace

CUVS_EXPORT cudaError_t bf_l2_exp_tile_epilogue(float* dist,
                                                const float* row_norms,
                                                const float* col_norms,
                                                int64_t row_off,
                                                int64_t col_off,
                                                int64_t n_rows,
                                                int64_t n_cols,
                                                bool take_sqrt,
                                                cudaStream_t stream)
{
  const int64_t total = n_rows * n_cols;
  if (total <= 0) { return cudaSuccess; }
  l2_exp_tile_epilogue_kernel<<<grid_1d(total), 256, 0, stream>>>(
    dist, row_norms, col_norms, row_off, col_off, total, n_cols, take_sqrt);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t bf_cosine_tile_epilogue(float* dist,
                                                const float* row_norms,
                                                const float* col_norms,
                                                int64_t row_off,
                                                int64_t col_off,
                                                int64_t n_rows,
                                                int64_t n_cols,
                                                cudaStream_t stream)
{
  const int64_t total = n_rows * n_cols;
  if (total <= 0) { return cudaSuccess; }
  cosine_tile_epilogue_kernel<<<grid_1d(total), 256, 0, stream>>>(
    dist, row_norms, col_norms, row_off, col_off, total, n_cols);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t bf_l2_scored_finalize(float* kept,
                                              const float* row_norms,
                                              int64_t row_off,
                                              int64_t n_rows,
                                              int64_t current_k,
                                              bool take_sqrt,
                                              cudaStream_t stream)
{
  const int64_t total = n_rows * current_k;
  if (total <= 0) { return cudaSuccess; }
  l2_scored_finalize_kernel<<<grid_1d(total), 256, 0, stream>>>(
    kept, row_norms, row_off, total, current_k, take_sqrt);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t bf_apply_filter_mask(float* dist,
                                             const uint32_t* filter_bits,
                                             int64_t row_off,
                                             int64_t col_off,
                                             int64_t n_rows,
                                             int64_t n_cols,
                                             int64_t filter_stride,
                                             float masked_distance,
                                             cudaStream_t stream)
{
  const int64_t total = n_rows * n_cols;
  if (total <= 0) { return cudaSuccess; }
  apply_filter_mask_kernel<<<grid_1d(total), 256, 0, stream>>>(
    dist, filter_bits, row_off, col_off, total, n_cols, filter_stride, masked_distance);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t bf_scatter_tile_topk(const float* in_dist,
                                             const int64_t* in_idx,
                                             float* out_dist,
                                             int64_t* out_idx,
                                             int64_t n_rows,
                                             int64_t current_k,
                                             int64_t out_cols,
                                             int64_t out_col_off,
                                             int64_t col_idx_off,
                                             cudaStream_t stream)
{
  const int64_t total = n_rows * current_k;
  if (total <= 0) { return cudaSuccess; }
  scatter_tile_topk_kernel<<<grid_1d(total), 256, 0, stream>>>(
    in_dist, in_idx, out_dist, out_idx, total, current_k, out_cols, out_col_off, col_idx_off);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t bf_fill_missing_neighbors(const float* in_dist,
                                                  const int64_t* in_idx,
                                                  float* out_dist,
                                                  int64_t* out_idx,
                                                  int64_t n_rows,
                                                  int64_t n_valid,
                                                  int64_t k,
                                                  float missing_distance,
                                                  cudaStream_t stream)
{
  const int64_t total = n_rows * k;
  if (total <= 0) { return cudaSuccess; }
  fill_missing_neighbors_kernel<<<grid_1d(total), 256, 0, stream>>>(
    in_dist, in_idx, out_dist, out_idx, total, n_valid, k, missing_distance);
  return cudaPeekAtLastError();
}

CUVS_EXPORT cudaError_t bf_epilogue_on_csr(float* compressed_C,
                                           int64_t nnz,
                                           const int64_t* rows,
                                           const int64_t* cols,
                                           const float* q_norms,
                                           const float* r_norms,
                                           int mode,
                                           cudaStream_t stream)
{
  if (nnz <= 0 || mode < 0 || mode > 2) { return cudaSuccess; }
  epilogue_on_csr_kernel<<<grid_1d(nnz), 256, 0, stream>>>(
    compressed_C, rows, cols, q_norms, r_norms, nnz, mode);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::detail
