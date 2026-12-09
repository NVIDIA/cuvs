/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/neighbors/directional.hpp>

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/error.hpp>
#include <raft/core/memory_type.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_dev_essentials.cuh>

#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace cuvs::neighbors::experimental::directional::detail {

/** Graph degrees the search kernels are compiled for. */
inline constexpr bool is_supported_degree(int64_t degree) { return degree == 32 || degree == 64; }

/** Values of index_params::k_ranks the search kernels are compiled for. */
inline constexpr bool is_supported_k_ranks(uint32_t k_ranks)
{
  return k_ranks == 4 || k_ranks == 8 || k_ranks == 16 || k_ranks == 32;
}

/** index_params::k_ranks with 0 resolved from the dimension: 16 up to 128 dimensions, else 32. */
inline constexpr auto resolve_k_ranks(uint32_t k_ranks, int64_t dim) -> uint32_t
{
  if (k_ranks != 0) { return k_ranks; }
  return dim <= 128 ? 16 : 32;
}

/**
 * Largest supported number of vectors. Directional beam search keeps an ID in the low 31 bits of a
 * candidate-list entry and reserves the two largest 31-bit values as sentinels.
 */
inline constexpr int64_t kMaxRows = int64_t{0x7FFFFFFE};

template <typename T>
__host__ __device__ inline auto to_float(T x) -> float
{
  if constexpr (std::is_same_v<T, half>) {
    return __half2float(x);
  } else {
    return static_cast<float>(x);
  }
}

template <typename T>
__host__ __device__ inline auto from_float(float x) -> T
{
  if constexpr (std::is_same_v<T, half>) {
    return __float2half(x);
  } else {
    return static_cast<T>(x);
  }
}

__device__ inline auto float_to_bf16_bits(float x) -> uint16_t
{
  return __bfloat16_as_ushort(__float2bfloat16(x));
}

__host__ __device__ inline auto bf16_bits_to_float(uint16_t bits) -> float
{
  // A bfloat16 is the upper half of a float.
  const uint32_t u = static_cast<uint32_t>(bits) << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

/** Size the temporary buffers of one build batch aim for. */
inline constexpr int64_t kBatchBytes = int64_t{512} << 20;

/** Size of the padded and rotated query buffers of one search batch, at most. */
inline constexpr int64_t kSearchBatchBytes = int64_t{64} << 20;

inline constexpr int kBlock = 256;

inline auto grid_for(int64_t n_threads) -> uint32_t
{
  // Grid-stride kernels: cap the grid, the loop covers the rest.
  return static_cast<uint32_t>(
    std::clamp<int64_t>(raft::ceildiv<int64_t>(n_threads, kBlock), 1, int64_t{1} << 20));
}

/** dst[i, j] = (j < src_cols ? src[i, j] : 0) for j < dst_cols; dst rows are contiguous. */
template <typename SrcT, typename DstT>
RAFT_KERNEL copy_pad_kernel(const SrcT* __restrict__ src,
                            int64_t src_stride,
                            int64_t src_cols,
                            DstT* __restrict__ dst,
                            int64_t dst_cols,
                            int64_t n_rows)
{
  const int64_t total = n_rows * dst_cols;
  for (int64_t t = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; t < total;
       t += int64_t{gridDim.x} * blockDim.x) {
    const int64_t i = t / dst_cols;
    const int64_t j = t % dst_cols;
    const float v   = j < src_cols ? to_float(src[i * src_stride + j]) : 0.0f;
    dst[t]          = from_float<DstT>(v);
  }
}

/** Values of index_params::memory_type the index can be stored in. */
inline constexpr bool is_supported_memory_type(raft::memory_type mt)
{
  return mt == raft::memory_type::device || mt == raft::memory_type::pinned;
}

/**
 * The memory resource the arrays of an index stored in `mt` are allocated from: the current device
 * resource, or pinned host memory, which the search kernel reads directly over the bus.
 */
inline auto index_memory_resource(raft::memory_type mt) -> rmm::device_async_resource_ref
{
  RAFT_EXPECTS(is_supported_memory_type(mt),
               "directional: memory_type must be raft::memory_type::device or "
               "raft::memory_type::pinned (got %d)",
               static_cast<int>(mt));
  if (mt == raft::memory_type::pinned) {
    // Never destroyed: an index may outlive any scope this function could tie the resource to.
    static auto* pinned = new rmm::mr::pinned_host_memory_resource();
    return *pinned;
  }
  return rmm::mr::get_current_device_resource_ref();
}

/** A row-major [rows, cols] array of an index stored in `mt`. */
template <typename E>
auto make_index_matrix(raft::resources const& res, raft::memory_type mt, int64_t rows, int64_t cols)
  -> raft::device_matrix<E, int64_t, raft::row_major>
{
  return raft::make_device_mdarray<E, int64_t, raft::row_major>(
    res, index_memory_resource(mt), raft::make_extents<int64_t>(rows, cols));
}

/** Gives the detail layer access to the index's private storage. */
struct index_access {
  template <typename I>
  static auto& metric(I& i)
  {
    return i.metric_;
  }
  template <typename I>
  static auto& dim(I& i)
  {
    return i.dim_;
  }
  template <typename I>
  static auto& k_ranks(I& i)
  {
    return i.k_ranks_;
  }
  template <typename I>
  static auto& memory_type(I& i)
  {
    return i.memory_type_;
  }
  template <typename I>
  static auto& medoid(I& i)
  {
    return i.medoid_;
  }
  template <typename I>
  static auto& rotator(I& i)
  {
    return i.rotator_;
  }
  template <typename I>
  static auto& dataset(I& i)
  {
    return i.dataset_;
  }
  template <typename I>
  static auto& graph(I& i)
  {
    return i.graph_;
  }
  template <typename I>
  static auto& edge_codes(I& i)
  {
    return i.edge_codes_;
  }
  template <typename I>
  static auto& edge_rescale(I& i)
  {
    return i.edge_rescale_;
  }
  template <typename I>
  static auto& edge_mag_sq(I& i)
  {
    return i.edge_mag_sq_;
  }
};

}  // namespace cuvs::neighbors::experimental::directional::detail
