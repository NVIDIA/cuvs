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

namespace cuvs::neighbors::ivf_pq::detail {

namespace {

constexpr uint32_t kBatchedPqKmeansMaxDim = 16;

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void extract_subspace_residuals_kernel(const float* __restrict__ rot_src,
                                         const float* __restrict__ centers_rot,
                                         const uint32_t* __restrict__ labels,
                                         float* __restrict__ sub_trainsets,
                                         uint32_t n_subspaces,
                                         uint32_t pq_n_rows,
                                         uint32_t pq_len,
                                         uint32_t src_stride,
                                         uint32_t src_col_offset,
                                         uint32_t rot_dim,
                                         uint32_t j0)
{
  const uint32_t chunk_cols = n_subspaces * pq_len;
  const size_t total        = static_cast<size_t>(pq_n_rows) * chunk_cols;
  const size_t stride       = static_cast<size_t>(gridDim.x) * BlockSize;
  for (size_t idx = static_cast<size_t>(blockIdx.x) * BlockSize + threadIdx.x; idx < total;
       idx += stride) {
    const uint32_t i   = static_cast<uint32_t>(idx / chunk_cols);
    const uint32_t col = static_cast<uint32_t>(idx % chunk_cols);
    const uint32_t b   = col / pq_len;
    const uint32_t d   = col % pq_len;
    const uint32_t lbl = labels[i];
    const float val    = rot_src[static_cast<size_t>(i) * src_stride + src_col_offset + col] -
                      centers_rot[static_cast<size_t>(lbl) * rot_dim + j0 * pq_len + col];
    sub_trainsets[(static_cast<size_t>(b) * pq_n_rows + i) * pq_len + d] = val;
  }
}

template <uint32_t BlockSize, uint32_t FixedDim>
__launch_bounds__(BlockSize) __global__
  void batched_pq_kmeans_kernel(const float* __restrict__ X_all,
                                uint32_t* __restrict__ labels_all,
                                float* __restrict__ pq_centers_out,
                                uint32_t uniform_n_rows,
                                const size_t* __restrict__ row_offsets,
                                const uint32_t* __restrict__ row_counts,
                                const uint32_t* __restrict__ codebook_ids,
                                uint32_t K,
                                uint32_t runtime_dim,
                                uint32_t kmeans_n_iters)
{
  const uint32_t b   = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t D   = FixedDim == 0 ? runtime_dim : FixedDim;
  const uint32_t N   = row_counts != nullptr ? row_counts[b] : uniform_n_rows;
  if (N == 0) { return; }

  const size_t row_off =
    row_offsets != nullptr ? row_offsets[b] : static_cast<size_t>(b) * uniform_n_rows;
  const uint32_t out_id = codebook_ids != nullptr ? codebook_ids[b] : b;

  const float* __restrict__ X     = X_all + row_off * D;
  uint32_t* __restrict__ labels   = labels_all + row_off;
  float* __restrict__ out_centers = pq_centers_out + static_cast<size_t>(out_id) * D * K;

  extern __shared__ float smem[];
  float* s_centers  = smem;
  float* s_sums     = s_centers + K * D;
  uint32_t* s_sizes = reinterpret_cast<uint32_t*>(s_sums + K * D);
  __shared__ uint32_t s_update_count;
  __shared__ uint32_t s_random_stride;

  if (tid == 0) {
    uint32_t stride = K > 1 ? K : 1u;
    while (true) {
      uint32_t a = stride;
      uint32_t m = N;
      while (m != 0) {
        uint32_t t = a % m;
        a          = m;
        m          = t;
      }
      if (a == 1u) { break; }
      ++stride;
    }
    s_random_stride = stride;
  }

  const uint32_t KD = K * D;
  for (uint32_t idx = tid; idx < KD; idx += BlockSize) {
    s_sums[idx] = 0.0f;
  }
  if (tid < K) { s_sizes[tid] = 0u; }
  __syncthreads();

  for (uint32_t i = tid; i < N; i += BlockSize) {
    const uint32_t k = i % K;
    const float* xi  = X + static_cast<size_t>(i) * D;
#pragma unroll
    for (uint32_t d = 0; d < D; ++d) {
      atomicAdd(&s_sums[k * D + d], xi[d]);
    }
    atomicAdd(&s_sizes[k], 1u);
  }
  __syncthreads();

  for (uint32_t idx = tid; idx < KD; idx += BlockSize) {
    const uint32_t cnt = s_sizes[idx / D];
    s_centers[idx]     = cnt > 0 ? s_sums[idx] / static_cast<float>(cnt) : 0.0f;
  }
  __syncthreads();

  constexpr uint32_t kBalancingPullback = 2;
  constexpr float kLowerTol             = 0.25f;
  constexpr float kCentroidOffset       = 0.05f;
  const bool random_donor_active        = (K >= 2 && N > 0);
  const float lower_threshold  = (static_cast<float>(N) / static_cast<float>(K)) * kLowerTol;
  const uint32_t average_u     = N / K;
  const uint32_t random_stride = s_random_stride;

  uint32_t n_iters           = kmeans_n_iters;
  uint32_t balancing_counter = kBalancingPullback;

  for (uint32_t iter = 0; iter < n_iters; ++iter) {
    if (iter > 0 && random_donor_active) {
      if (tid == 0) { s_update_count = 0u; }
      __syncthreads();

      if (tid < K && static_cast<float>(s_sizes[tid]) < lower_threshold) {
        constexpr uint32_t kPrimes[40] = {
          29,   71,   113,  173,  229,  281,  349,  409,  463,  541,  601,  659,  733,  809,
          863,  941,  1013, 1069, 1151, 1223, 1291, 1373, 1451, 1511, 1583, 1657, 1733, 1811,
          1889, 1987, 2053, 2129, 2213, 2287, 2357, 2423, 2531, 2617, 2687, 2741};
        uint32_t i_primes = iter;
        uint32_t ofst;
        do {
          ofst = kPrimes[i_primes++ % 40u];
        } while (N % ofst == 0);

        uint32_t donor_row = N;
        uint32_t attempt   = 0;
        do {
          const int64_t counter =
            static_cast<int64_t>(attempt) * static_cast<int64_t>(random_stride) +
            static_cast<int64_t>(tid);
          const uint32_t candidate = static_cast<uint32_t>(
            (static_cast<int64_t>(ofst) * (counter + 1)) % static_cast<int64_t>(N));
          const uint32_t donor_size = s_sizes[labels[candidate]];
          if (donor_size >= average_u && static_cast<float>(donor_size) >= lower_threshold) {
            donor_row = candidate;
          }
          ++attempt;
        } while (donor_row >= N && attempt < N);

        if (donor_row < N) {
          atomicAdd(&s_update_count, 1u);
          const uint32_t donor_cluster = labels[donor_row];
          const float* donor_pt        = X + static_cast<size_t>(donor_row) * D;
#pragma unroll
          for (uint32_t d = 0; d < D; ++d) {
            const float dc         = s_centers[donor_cluster * D + d];
            s_centers[tid * D + d] = dc + kCentroidOffset * (donor_pt[d] - dc);
          }
        }
      }
      __syncthreads();

      if (s_update_count > 0u) {
        if (balancing_counter++ >= kBalancingPullback) {
          balancing_counter -= kBalancingPullback;
          ++n_iters;
        }
      }
    }

    for (uint32_t idx = tid; idx < KD; idx += BlockSize) {
      s_sums[idx] = 0.0f;
    }
    if (tid < K) { s_sizes[tid] = 0u; }
    __syncthreads();

    for (uint32_t i = tid; i < N; i += BlockSize) {
      float x_reg[FixedDim == 0 ? kBatchedPqKmeansMaxDim : FixedDim];
      const float* xi = X + static_cast<size_t>(i) * D;
#pragma unroll
      for (uint32_t d = 0; d < D; ++d) {
        x_reg[d] = xi[d];
      }

      uint32_t best_k = 0;
      float best_dist = 0.0f;
#pragma unroll
      for (uint32_t d = 0; d < D; ++d) {
        const float diff = x_reg[d] - s_centers[d];
        best_dist += diff * diff;
      }
      for (uint32_t k = 1; k < K; ++k) {
        float dist      = 0.0f;
        const float* ck = s_centers + k * D;
#pragma unroll
        for (uint32_t d = 0; d < D; ++d) {
          const float diff = x_reg[d] - ck[d];
          dist += diff * diff;
        }
        if (dist < best_dist) {
          best_dist = dist;
          best_k    = k;
        }
      }

      labels[i] = best_k;
#pragma unroll
      for (uint32_t d = 0; d < D; ++d) {
        atomicAdd(&s_sums[best_k * D + d], x_reg[d]);
      }
      atomicAdd(&s_sizes[best_k], 1u);
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < KD; idx += BlockSize) {
      const uint32_t cnt = s_sizes[idx / D];
      s_centers[idx]     = cnt > 0 ? s_sums[idx] / static_cast<float>(cnt) : 0.0f;
    }
    __syncthreads();
  }

  for (uint32_t idx = tid; idx < KD; idx += BlockSize) {
    const uint32_t d = idx / K;
    const uint32_t k = idx % K;
    out_centers[idx] = s_centers[k * D + d];
  }
}

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void gather_cluster_residuals_i64_kernel(const float* __restrict__ trainset,
                                           const float* __restrict__ centers,
                                           const int64_t* __restrict__ indices,
                                           const int64_t* __restrict__ src_offsets,
                                           const uint32_t* __restrict__ dst_offsets,
                                           const uint32_t* __restrict__ vec_counts,
                                           const uint32_t* __restrict__ cluster_ids,
                                           float* __restrict__ out,
                                           uint32_t dim,
                                           uint32_t dim_ext)
{
  const uint32_t b       = blockIdx.x;
  const uint32_t n_vecs  = vec_counts[b];
  const uint32_t l       = cluster_ids[b];
  const int64_t src_off  = src_offsets[b];
  const uint32_t dst_off = dst_offsets[b];
  const float* center    = centers + static_cast<size_t>(l) * dim_ext;
  const size_t total     = static_cast<size_t>(n_vecs) * dim;
  for (size_t idx = threadIdx.x; idx < total; idx += BlockSize) {
    const uint32_t v      = static_cast<uint32_t>(idx / dim);
    const uint32_t d      = static_cast<uint32_t>(idx % dim);
    const int64_t src_row = indices[src_off + v];
    out[static_cast<size_t>(dst_off + v) * dim + d] =
      trainset[static_cast<size_t>(src_row) * dim + d] - center[d];
  }
}

template <int BlockDim>
__launch_bounds__(BlockDim) __global__
  void postprocess_neighbors_i64_kernel(int64_t* neighbors_out,
                                        const uint32_t* neighbors_in,
                                        const int64_t* const* db_indices,
                                        const uint32_t* clusters_to_probe,
                                        const uint32_t* chunk_indices,
                                        uint32_t n_queries,
                                        uint32_t n_probes,
                                        uint32_t topk)
{
  const uint64_t i        = threadIdx.x + BlockDim * uint64_t(blockIdx.x);
  const uint32_t query_ix = i / uint64_t(topk);
  if (query_ix >= n_queries) { return; }
  const uint32_t k = i % uint64_t(topk);
  neighbors_in += static_cast<size_t>(query_ix) * topk;
  neighbors_out += static_cast<size_t>(query_ix) * topk;
  chunk_indices += static_cast<size_t>(query_ix) * n_probes;
  clusters_to_probe += static_cast<size_t>(query_ix) * n_probes;
  uint32_t data_ix        = neighbors_in[k];
  const uint32_t chunk_ix = ivf::detail::find_chunk_ix(data_ix, n_probes, chunk_indices);
  const bool valid        = chunk_ix < n_probes;
  neighbors_out[k]        = valid ? db_indices[clusters_to_probe[chunk_ix]][data_ix]
                                  : ivf::detail::kOutOfBoundsRecord<int64_t>;
}

__global__ void quantize_centers_int8_kernel(const float* inputs,
                                             int8_t* out,
                                             size_t total,
                                             uint32_t dim,
                                             uint32_t dim_ext,
                                             uint32_t dim_ext_int8)
{
  const size_t ix = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ix >= total) { return; }
  const uint32_t col = static_cast<uint32_t>(ix % dim_ext_int8);
  const uint32_t row = static_cast<uint32_t>(ix / dim_ext_int8);
  if (col < dim) {
    out[ix] = static_cast<int8_t>(
      fmaxf(-128.0f, fminf(127.0f, inputs[col + static_cast<size_t>(row) * dim_ext] * 128.0f)));
    return;
  }
  const float x = inputs[static_cast<size_t>(row) * dim_ext + dim];
  const float c = 64.0f / static_cast<float>(dim_ext_int8 - dim - 1);
  const float y = fmaxf(-128.0f, fminf(127.0f, x * c));
  const float z = fmaxf(-128.0f, fminf(127.0f, (y - roundf(y)) * 128.0f));
  out[ix]       = (col > dim) ? static_cast<int8_t>(roundf(y)) : static_cast<int8_t>(z);
}

}  // namespace

cudaError_t launch_extract_subspace_residuals_raw(cudaStream_t stream,
                                                  const float* rot_src,
                                                  const float* centers_rot,
                                                  const uint32_t* labels,
                                                  float* sub_trainsets,
                                                  uint32_t n_subspaces,
                                                  uint32_t pq_n_rows,
                                                  uint32_t pq_len,
                                                  uint32_t src_stride,
                                                  uint32_t src_col_offset,
                                                  uint32_t rot_dim,
                                                  uint32_t j0)
{
  const size_t total = static_cast<size_t>(pq_n_rows) * n_subspaces * pq_len;
  if (total == 0) { return cudaSuccess; }
  constexpr uint32_t kBlockSize = 256;
  const uint32_t blocks =
    static_cast<uint32_t>(std::min<size_t>((total + kBlockSize - 1) / kBlockSize, 65535u));
  extract_subspace_residuals_kernel<kBlockSize><<<blocks, kBlockSize, 0, stream>>>(rot_src,
                                                                                   centers_rot,
                                                                                   labels,
                                                                                   sub_trainsets,
                                                                                   n_subspaces,
                                                                                   pq_n_rows,
                                                                                   pq_len,
                                                                                   src_stride,
                                                                                   src_col_offset,
                                                                                   rot_dim,
                                                                                   j0);
  return cudaPeekAtLastError();
}

cudaError_t launch_batched_pq_kmeans_raw(cudaStream_t stream,
                                         const float* X,
                                         uint32_t* labels,
                                         float* pq_centers_out,
                                         uint32_t n_problems,
                                         uint32_t uniform_n_rows,
                                         const size_t* row_offsets,
                                         const uint32_t* row_counts,
                                         const uint32_t* codebook_ids,
                                         uint32_t pq_book_size,
                                         uint32_t pq_len,
                                         uint32_t kmeans_n_iters)
{
  if (n_problems == 0) { return cudaSuccess; }
  constexpr uint32_t kBlockSize = 256;
  const size_t smem_bytes =
    (2 * static_cast<size_t>(pq_book_size) * pq_len + pq_book_size) * sizeof(float);
  switch (pq_len) {
    case 1:
      batched_pq_kmeans_kernel<kBlockSize, 1>
        <<<n_problems, kBlockSize, smem_bytes, stream>>>(X,
                                                         labels,
                                                         pq_centers_out,
                                                         uniform_n_rows,
                                                         row_offsets,
                                                         row_counts,
                                                         codebook_ids,
                                                         pq_book_size,
                                                         pq_len,
                                                         kmeans_n_iters);
      break;
    case 2:
      batched_pq_kmeans_kernel<kBlockSize, 2>
        <<<n_problems, kBlockSize, smem_bytes, stream>>>(X,
                                                         labels,
                                                         pq_centers_out,
                                                         uniform_n_rows,
                                                         row_offsets,
                                                         row_counts,
                                                         codebook_ids,
                                                         pq_book_size,
                                                         pq_len,
                                                         kmeans_n_iters);
      break;
    case 4:
      batched_pq_kmeans_kernel<kBlockSize, 4>
        <<<n_problems, kBlockSize, smem_bytes, stream>>>(X,
                                                         labels,
                                                         pq_centers_out,
                                                         uniform_n_rows,
                                                         row_offsets,
                                                         row_counts,
                                                         codebook_ids,
                                                         pq_book_size,
                                                         pq_len,
                                                         kmeans_n_iters);
      break;
    case 8:
      batched_pq_kmeans_kernel<kBlockSize, 8>
        <<<n_problems, kBlockSize, smem_bytes, stream>>>(X,
                                                         labels,
                                                         pq_centers_out,
                                                         uniform_n_rows,
                                                         row_offsets,
                                                         row_counts,
                                                         codebook_ids,
                                                         pq_book_size,
                                                         pq_len,
                                                         kmeans_n_iters);
      break;
    default:
      batched_pq_kmeans_kernel<kBlockSize, 0>
        <<<n_problems, kBlockSize, smem_bytes, stream>>>(X,
                                                         labels,
                                                         pq_centers_out,
                                                         uniform_n_rows,
                                                         row_offsets,
                                                         row_counts,
                                                         codebook_ids,
                                                         pq_book_size,
                                                         pq_len,
                                                         kmeans_n_iters);
      break;
  }
  return cudaPeekAtLastError();
}

cudaError_t launch_gather_cluster_residuals_i64_raw(cudaStream_t stream,
                                                    const float* trainset,
                                                    const float* centers,
                                                    const int64_t* indices,
                                                    const int64_t* src_offsets,
                                                    const uint32_t* dst_offsets,
                                                    const uint32_t* vec_counts,
                                                    const uint32_t* cluster_ids,
                                                    float* out,
                                                    uint32_t batch_count,
                                                    uint32_t dim,
                                                    uint32_t dim_ext)
{
  if (batch_count == 0) { return cudaSuccess; }
  constexpr uint32_t kGatherBlockSize = 256;
  gather_cluster_residuals_i64_kernel<kGatherBlockSize>
    <<<batch_count, kGatherBlockSize, 0, stream>>>(trainset,
                                                   centers,
                                                   indices,
                                                   src_offsets,
                                                   dst_offsets,
                                                   vec_counts,
                                                   cluster_ids,
                                                   out,
                                                   dim,
                                                   dim_ext);
  return cudaPeekAtLastError();
}

cudaError_t launch_postprocess_neighbors_i64_raw(cudaStream_t stream,
                                                 int64_t* neighbors_out,
                                                 const uint32_t* neighbors_in,
                                                 const int64_t* const* db_indices,
                                                 const uint32_t* clusters_to_probe,
                                                 const uint32_t* chunk_indices,
                                                 uint32_t n_queries,
                                                 uint32_t n_probes,
                                                 uint32_t topk)
{
  constexpr int kPNThreads = 256;
  const size_t total       = static_cast<size_t>(n_queries) * topk;
  const uint32_t pn_blocks = static_cast<uint32_t>((total + kPNThreads - 1) / kPNThreads);
  if (pn_blocks == 0) { return cudaSuccess; }
  postprocess_neighbors_i64_kernel<kPNThreads>
    <<<pn_blocks, kPNThreads, 0, stream>>>(neighbors_out,
                                           neighbors_in,
                                           db_indices,
                                           clusters_to_probe,
                                           chunk_indices,
                                           n_queries,
                                           n_probes,
                                           topk);
  return cudaPeekAtLastError();
}

cudaError_t launch_quantize_centers_int8_raw(cudaStream_t stream,
                                             const float* centers,
                                             int8_t* centers_int8,
                                             uint32_t n_lists,
                                             uint32_t dim,
                                             uint32_t dim_ext,
                                             uint32_t dim_ext_int8)
{
  const size_t total = static_cast<size_t>(n_lists) * dim_ext_int8;
  if (total == 0) { return cudaSuccess; }
  constexpr uint32_t kBlock = 256;
  const uint32_t grid       = static_cast<uint32_t>((total + kBlock - 1) / kBlock);
  quantize_centers_int8_kernel<<<grid, kBlock, 0, stream>>>(
    centers, centers_int8, total, dim, dim_ext, dim_ext_int8);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::ivf_pq::detail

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
