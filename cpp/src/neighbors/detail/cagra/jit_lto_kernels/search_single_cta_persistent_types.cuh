/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../jit_lto_kernels/device_primitives.cuh"

#include <cstddef>
#include <cstdint>
#ifndef CUVS_CAGRA_JIT_LTO_STANDALONE
#include <cuda/atomic>
#endif
#include <cuda_runtime.h>
#include <limits>

namespace cuvs::neighbors::cagra::detail::single_cta_search {

// Type bundle for `job_desc_t` (DATA_T / INDEX_T / DISTANCE_T for persistent single-CTA kernels).
template <typename DataT, typename IndexT, typename DistanceT>
struct job_desc_traits {
  using DATA_T     = DataT;
  using INDEX_T    = IndexT;
  using DISTANCE_T = DistanceT;
};

// Constants for persistent kernels (shared by JIT device code and host launcher)
constexpr size_t kCacheLineBytes            = 64;
constexpr uint32_t kMaxJobsNum              = 8192;
constexpr uint32_t kMaxWorkersNum           = 4096;
constexpr uint32_t kMaxWorkersPerThread     = 256;
constexpr uint32_t kSoftMaxWorkersPerThread = 16;

// Worker handle for persistent kernels
struct alignas(kCacheLineBytes) worker_handle_t {
  using handle_t = uint64_t;
  struct value_t {
    uint32_t desc_id;
    uint32_t query_id;
  };
  union data_t {
    handle_t handle;
    value_t value;
  };
#ifdef CUVS_CAGRA_JIT_LTO_STANDALONE
  // Matches cuda::atomic<data_t, cuda::thread_scope_system> layout without pulling <cuda/atomic>.
  alignas(8) data_t data;
#else
  cuda::atomic<data_t, cuda::thread_scope_system> data;
#endif
};
static_assert(sizeof(worker_handle_t::value_t) == sizeof(worker_handle_t::handle_t));
static_assert(sizeof(worker_handle_t) == kCacheLineBytes);
static_assert(sizeof(worker_handle_t::data) == 8 && alignof(decltype(worker_handle_t::data)) == 8);
#ifndef CUVS_CAGRA_JIT_LTO_STANDALONE
static_assert(
  cuda::atomic<worker_handle_t::data_t, cuda::thread_scope_system>::is_always_lock_free);
#endif

constexpr worker_handle_t::handle_t kWaitForWork = std::numeric_limits<uint64_t>::max();
constexpr worker_handle_t::handle_t kNoMoreWork  = kWaitForWork - 1;

constexpr auto is_worker_busy(worker_handle_t::handle_t h) -> bool
{
  return (h != kWaitForWork) && (h != kNoMoreWork);
}

// Job descriptor for persistent kernels
template <typename DATASET_DESCRIPTOR_T>
struct alignas(kCacheLineBytes) job_desc_t {
  using index_type    = typename DATASET_DESCRIPTOR_T::INDEX_T;
  using distance_type = typename DATASET_DESCRIPTOR_T::DISTANCE_T;
  using data_type     = typename DATASET_DESCRIPTOR_T::DATA_T;
  struct value_t {
    uintptr_t result_indices_ptr;         // [num_queries, top_k]
    distance_type* result_distances_ptr;  // [num_queries, top_k]
    const data_type* queries_ptr;         // [num_queries, dataset_dim]
    uint32_t top_k;
    uint32_t n_queries;
  };
  using blob_elem_type = uint4;
  constexpr static inline size_t kBlobSize =
    cuvs::neighbors::detail::jit_device::div_rounding_up_safe(sizeof(value_t),
                                                              sizeof(blob_elem_type));
  union input_t {
    blob_elem_type blob[kBlobSize];  // NOLINT
    value_t value;
  } input;
#ifdef CUVS_CAGRA_JIT_LTO_STANDALONE
  // Matches cuda::atomic<bool, cuda::thread_scope_system> 4-byte atomic storage.
  alignas(4) uint32_t completion_flag;
#else
  cuda::atomic<bool, cuda::thread_scope_system> completion_flag;
#endif
};

#ifdef __CUDA_ARCH__
__device__ __forceinline__ worker_handle_t::data_t load_worker_handle_relaxed(worker_handle_t& h)
{
#ifdef CUVS_CAGRA_JIT_LTO_STANDALONE
  uint64_t raw;
  asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(raw) : "l"(&h.data.handle) : "memory");
  worker_handle_t::data_t out;
  out.handle = raw;
  return out;
#else
  return h.data.load(cuda::memory_order_relaxed);
#endif
}

__device__ __forceinline__ void store_worker_handle_relaxed(worker_handle_t& h,
                                                            worker_handle_t::handle_t val)
{
#ifdef CUVS_CAGRA_JIT_LTO_STANDALONE
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;" ::"l"(&h.data.handle), "l"(val) : "memory");
#else
  h.data.store({val}, cuda::memory_order_relaxed);
#endif
}

__device__ __forceinline__ void sys_thread_fence_acquire()
{
#ifdef CUVS_CAGRA_JIT_LTO_STANDALONE
  asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
  cuda::atomic_thread_fence(cuda::memory_order_acquire, cuda::thread_scope_system);
#endif
}

__device__ __forceinline__ void sys_thread_fence_release()
{
#ifdef CUVS_CAGRA_JIT_LTO_STANDALONE
  asm volatile("fence.acq_rel.sys;" ::: "memory");
#else
  cuda::atomic_thread_fence(cuda::memory_order_release, cuda::thread_scope_system);
#endif
}

template <typename JobDescT>
__device__ __forceinline__ void store_completion_flag_relaxed(JobDescT& desc, bool val)
{
#ifdef CUVS_CAGRA_JIT_LTO_STANDALONE
  uint32_t raw = val ? 1u : 0u;
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(&desc.completion_flag), "r"(raw)
               : "memory");
#else
  desc.completion_flag.store(val, cuda::memory_order_relaxed);
#endif
}
#endif  // __CUDA_ARCH__

}  // namespace cuvs::neighbors::cagra::detail::single_cta_search
