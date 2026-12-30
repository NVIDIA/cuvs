/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/export.hpp>

#include <cuda/atomic>
#include <cuda/std/atomic>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

#ifndef CUVS_SYSTEM_LITTLE_ENDIAN
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define CUVS_SYSTEM_LITTLE_ENDIAN 0
#else
#define CUVS_SYSTEM_LITTLE_ENDIAN 1
#endif
#endif

#ifdef __CUDACC__
#define CUVS_DB_HD __host__ __device__
#else
#define CUVS_DB_HD
#endif

namespace cuvs::neighbors::dynamic_batching::detail {

constexpr size_t kCacheLineBytes = 64;

struct batch_token {
  uint64_t value = 0;

  constexpr inline batch_token() = default;
  CUVS_DB_HD inline explicit batch_token(uint32_t buffer_id) { id() = buffer_id; }

  CUVS_DB_HD inline auto id() noexcept -> uint32_t&
  {
    return *(reinterpret_cast<uint32_t*>(&value) + kOffsetOfId);
  }

  CUVS_DB_HD inline auto size_committed() noexcept -> uint32_t&
  {
    return *(reinterpret_cast<uint32_t*>(&value) + kOffsetOfSC);
  }

 private:
  static constexpr inline uint32_t kOffsetOfId = CUVS_SYSTEM_LITTLE_ENDIAN;
  static constexpr inline uint32_t kOffsetOfSC = 1 - kOffsetOfId;
};
static_assert(sizeof(batch_token) == sizeof(uint64_t));
static_assert(cuda::std::atomic<batch_token>::is_always_lock_free);

struct alignas(kCacheLineBytes) raw_request_pointers {
  cuda::atomic<const void*, cuda::thread_scope_system> query{nullptr};
  void* neighbors{nullptr};
  float* distances{nullptr};
};

CUVS_EXPORT cudaError_t launch_gather_inputs(
  cudaStream_t stream,
  uint32_t max_batch_size,
  uint32_t dim,
  size_t elem_bytes,
  void* batch_queries,
  raw_request_pointers* request_ptrs,
  cuda::atomic<int32_t, cuda::thread_scope_system>* remaining_time_us,
  cuda::atomic<batch_token, cuda::thread_scope_system>* batch_token_ptr,
  cuda::atomic<uint32_t, cuda::thread_scope_system>* batch_size_out,
  batch_token empty_token_value,
  cuda::atomic<uint32_t, cuda::std::thread_scope_device>* kernel_progress_counter);

CUVS_EXPORT cudaError_t launch_scatter_outputs(
  cudaStream_t stream,
  uint32_t k,
  size_t idx_bytes,
  raw_request_pointers* request_ptrs,
  const void* batch_neighbors,
  const float* batch_distances,
  cuda::atomic<uint32_t, cuda::std::thread_scope_device>* kernel_progress_counter,
  cuda::atomic<batch_token, cuda::thread_scope_system>* next_token,
  uint32_t batch_id);

}  // namespace cuvs::neighbors::dynamic_batching::detail

#undef CUVS_DB_HD
