/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <limits>

#ifndef CUVS_SYSTEM_LITTLE_ENDIAN
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define CUVS_SYSTEM_LITTLE_ENDIAN 0
#else
#define CUVS_SYSTEM_LITTLE_ENDIAN 1
#endif
#endif

#ifndef __CUDA_ARCH__
#include "dynamic_batching_kernels.hpp"
#endif

namespace cuvs::neighbors::dynamic_batching::detail {

struct alignas(64) raw_request_pointers_dev {
  uint64_t query;
  void* neighbors;
  float* distances;
};

struct gpu_time_keeper_dev {
  __device__ __forceinline__ explicit gpu_time_keeper_dev(int32_t* cpu_provided_remaining_time_us)
    : cpu_provided_remaining_time_us_{cpu_provided_remaining_time_us}
  {
    update_timestamp();
  }

  __device__ __forceinline__ auto has_time() noexcept -> bool
  {
    if (timeout) { return false; }
    update_local_remaining_time();
    if (local_remaining_time_us_ <= 0) {
      timeout = true;
      return false;
    }
    update_cpu_provided_remaining_time();
    if (local_remaining_time_us_ <= 0) {
      timeout = true;
      return false;
    }
    return true;
  }

 private:
  int32_t* cpu_provided_remaining_time_us_;
  uint64_t timestamp_ns_           = 0;
  int32_t local_remaining_time_us_ = std::numeric_limits<int32_t>::max();
  bool timeout                     = false;

  __device__ __forceinline__ void update_timestamp() noexcept
  {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timestamp_ns_));
  }

  __device__ __forceinline__ void update_local_remaining_time() noexcept
  {
    auto prev_timestamp = timestamp_ns_;
    update_timestamp();
    local_remaining_time_us_ -= static_cast<int32_t>((timestamp_ns_ - prev_timestamp) / 1000ull);
  }

  __device__ __forceinline__ void update_cpu_provided_remaining_time() noexcept
  {
    int32_t cpu_val;
    asm volatile("ld.relaxed.sys.global.s32 %0, [%1];"
                 : "=r"(cpu_val)
                 : "l"(cpu_provided_remaining_time_us_)
                 : "memory");
    local_remaining_time_us_ = min(local_remaining_time_us_, cpu_val);
  }
};

template <typename ElemT>
__global__ void gather_inputs_kernel(ElemT* batch_queries,
                                     uint32_t dim,
                                     raw_request_pointers_dev* request_ptrs,
                                     int32_t* remaining_time_us,
                                     uint64_t* batch_token_ptr,
                                     uint32_t* batch_size_out,
                                     uint64_t empty_token_bits,
                                     uint32_t* kernel_progress_counter)
{
  const uint32_t query_id = blockIdx.x;
  __shared__ const void* query_ptr;

  if (threadIdx.x == 0) {
    query_ptr = nullptr;

    volatile uint32_t* bs_committed =
      reinterpret_cast<volatile uint32_t*>(batch_token_ptr) + 1 - CUVS_SYSTEM_LITTLE_ENDIAN;
    volatile uint8_t* batch_fully_committed =
      reinterpret_cast<volatile uint8_t*>(bs_committed) + (CUVS_SYSTEM_LITTLE_ENDIAN * 3);

    gpu_time_keeper_dev runtime{remaining_time_us};
    bool committed           = false;
    uint64_t* req_query_addr = &request_ptrs[query_id].query;
    while (true) {
      uint64_t qp_bits = 0;
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                   : "=l"(qp_bits)
                   : "l"(req_query_addr)
                   : "memory");
      query_ptr = reinterpret_cast<const void*>(qp_bits);
      if (query_ptr != nullptr) {
        asm volatile("st.relaxed.sys.global.u64 [%0], %1;"
                     :
                     : "l"(req_query_addr), "l"(uint64_t{0})
                     : "memory");
        break;
      }
      if (committed) { continue; }
      uint32_t committed_count;
      asm volatile("ld.volatile.global.u32 %0, [%1];"
                   : "=r"(committed_count)
                   : "l"(bs_committed)
                   : "memory");
      committed = (committed_count & 0x00ffffff) > query_id;
      if (committed) { continue; }
      if (committed_count > 0x00ffffff) { break; }
      if (runtime.has_time()) { continue; }
      asm volatile("st.volatile.global.u8 [%0], %1;"
                   :
                   : "l"(batch_fully_committed), "r"(1)
                   : "memory");
      asm volatile("ld.volatile.global.u32 %0, [%1];"
                   : "=r"(committed_count)
                   : "l"(bs_committed)
                   : "memory");
      committed = (committed_count & 0x00ffffff) > query_id;
      if (committed) { continue; }
      break;
    }
    uint32_t old_progress;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(old_progress)
                 : "l"(kernel_progress_counter)
                 : "memory");
    const uint32_t progress = old_progress + 1;
    if (progress >= gridDim.x) {
      uint32_t committed_count;
      asm volatile("ld.volatile.global.u32 %0, [%1];"
                   : "=r"(committed_count)
                   : "l"(bs_committed)
                   : "memory");
      committed_count &= 0x00ffffff;
      if (batch_size_out != nullptr) {
        asm volatile("st.relaxed.sys.global.u32 [%0], %1;"
                     :
                     : "l"(batch_size_out), "r"(committed_count)
                     : "memory");
      }
      asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                   :
                   : "l"(kernel_progress_counter), "r"(committed_count)
                   : "memory");
      asm volatile("st.volatile.global.u64 [%0], %1;"
                   :
                   : "l"(batch_token_ptr), "l"(empty_token_bits)
                   : "memory");
    }
  }
  __syncthreads();
  auto* query_ptr_local = static_cast<const ElemT*>(query_ptr);
  if (query_ptr_local == nullptr) { return; }
  ElemT* dst = batch_queries + static_cast<size_t>(query_id) * dim;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    dst[i] = query_ptr_local[i];
  }
}

template <typename IdxT>
__global__ void scatter_outputs_kernel(raw_request_pointers_dev* request_ptrs,
                                       const IdxT* batch_neighbors,
                                       const float* batch_distances,
                                       uint32_t k,
                                       uint32_t* kernel_progress_counter,
                                       uint64_t* next_token,
                                       uint32_t batch_id)
{
  __shared__ uint32_t batch_size;
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    uint32_t bs;
    asm volatile("atom.relaxed.gpu.global.exch.b32 %0, [%1], 0;"
                 : "=r"(bs)
                 : "l"(kernel_progress_counter)
                 : "memory");
    batch_size = bs;
  }
  __syncthreads();
  for (uint32_t i = threadIdx.y; i < batch_size; i += blockDim.y) {
    auto* request_neighbors = static_cast<IdxT*>(request_ptrs[i].neighbors);
    auto* request_distances = request_ptrs[i].distances;
    const size_t row_off    = static_cast<size_t>(i) * k;
    for (uint32_t j = threadIdx.x; j < k; j += blockDim.x) {
      request_neighbors[j] = batch_neighbors[row_off + j];
      request_distances[j] = batch_distances[row_off + j];
    }
  }
  asm volatile("fence.acq_rel.sys;" ::: "memory");
  __syncthreads();
  if (threadIdx.x != 0 || threadIdx.y != 0) { return; }
  uint32_t* id_ptr = reinterpret_cast<uint32_t*>(next_token) + CUVS_SYSTEM_LITTLE_ENDIAN;
  asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(id_ptr), "r"(batch_id) : "memory");
}

#ifdef __CUDA_ARCH__
template __global__ void gather_inputs_kernel<uint8_t>(uint8_t*,
                                                       uint32_t,
                                                       raw_request_pointers_dev*,
                                                       int32_t*,
                                                       uint64_t*,
                                                       uint32_t*,
                                                       uint64_t,
                                                       uint32_t*);
template __global__ void gather_inputs_kernel<uint16_t>(uint16_t*,
                                                        uint32_t,
                                                        raw_request_pointers_dev*,
                                                        int32_t*,
                                                        uint64_t*,
                                                        uint32_t*,
                                                        uint64_t,
                                                        uint32_t*);
template __global__ void gather_inputs_kernel<uint32_t>(uint32_t*,
                                                        uint32_t,
                                                        raw_request_pointers_dev*,
                                                        int32_t*,
                                                        uint64_t*,
                                                        uint32_t*,
                                                        uint64_t,
                                                        uint32_t*);
template __global__ void scatter_outputs_kernel<uint32_t>(raw_request_pointers_dev*,
                                                          const uint32_t*,
                                                          const float*,
                                                          uint32_t,
                                                          uint32_t*,
                                                          uint64_t*,
                                                          uint32_t);
template __global__ void scatter_outputs_kernel<uint64_t>(raw_request_pointers_dev*,
                                                          const uint64_t*,
                                                          const float*,
                                                          uint32_t,
                                                          uint32_t*,
                                                          uint64_t*,
                                                          uint32_t);
#endif

#ifndef __CUDA_ARCH__
static_assert(sizeof(raw_request_pointers) == sizeof(raw_request_pointers_dev));
static_assert(alignof(raw_request_pointers) == alignof(raw_request_pointers_dev));
static_assert(offsetof(raw_request_pointers, query) == offsetof(raw_request_pointers_dev, query));
static_assert(offsetof(raw_request_pointers, neighbors) ==
              offsetof(raw_request_pointers_dev, neighbors));
static_assert(offsetof(raw_request_pointers, distances) ==
              offsetof(raw_request_pointers_dev, distances));
static_assert(sizeof(cuda::atomic<const void*, cuda::thread_scope_system>) == sizeof(uint64_t));
static_assert(sizeof(cuda::atomic<int32_t, cuda::thread_scope_system>) == sizeof(int32_t));
static_assert(sizeof(cuda::atomic<uint32_t, cuda::thread_scope_system>) == sizeof(uint32_t));
static_assert(sizeof(cuda::atomic<uint32_t, cuda::std::thread_scope_device>) == sizeof(uint32_t));
static_assert(sizeof(cuda::atomic<batch_token, cuda::thread_scope_system>) == sizeof(uint64_t));

cudaError_t launch_gather_inputs(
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
  cuda::atomic<uint32_t, cuda::std::thread_scope_device>* kernel_progress_counter)
{
  auto* req_dev             = reinterpret_cast<raw_request_pointers_dev*>(request_ptrs);
  auto* rem_dev             = reinterpret_cast<int32_t*>(remaining_time_us);
  auto* tok_dev             = reinterpret_cast<uint64_t*>(batch_token_ptr);
  auto* bs_dev              = reinterpret_cast<uint32_t*>(batch_size_out);
  auto* prg_dev             = reinterpret_cast<uint32_t*>(kernel_progress_counter);
  const uint64_t empty_bits = empty_token_value.value;

  switch (elem_bytes) {
    case 1:
      gather_inputs_kernel<uint8_t>
        <<<max_batch_size, 32, 0, stream>>>(static_cast<uint8_t*>(batch_queries),
                                            dim,
                                            req_dev,
                                            rem_dev,
                                            tok_dev,
                                            bs_dev,
                                            empty_bits,
                                            prg_dev);
      return cudaPeekAtLastError();
    case 2:
      gather_inputs_kernel<uint16_t>
        <<<max_batch_size, 32, 0, stream>>>(static_cast<uint16_t*>(batch_queries),
                                            dim,
                                            req_dev,
                                            rem_dev,
                                            tok_dev,
                                            bs_dev,
                                            empty_bits,
                                            prg_dev);
      return cudaPeekAtLastError();
    case 4:
      gather_inputs_kernel<uint32_t>
        <<<max_batch_size, 32, 0, stream>>>(static_cast<uint32_t*>(batch_queries),
                                            dim,
                                            req_dev,
                                            rem_dev,
                                            tok_dev,
                                            bs_dev,
                                            empty_bits,
                                            prg_dev);
      return cudaPeekAtLastError();
    default: return cudaErrorInvalidValue;
  }
}

cudaError_t launch_scatter_outputs(
  cudaStream_t stream,
  uint32_t k,
  size_t idx_bytes,
  raw_request_pointers* request_ptrs,
  const void* batch_neighbors,
  const float* batch_distances,
  cuda::atomic<uint32_t, cuda::std::thread_scope_device>* kernel_progress_counter,
  cuda::atomic<batch_token, cuda::thread_scope_system>* next_token,
  uint32_t batch_id)
{
  auto* req_dev = reinterpret_cast<raw_request_pointers_dev*>(request_ptrs);
  auto* prg_dev = reinterpret_cast<uint32_t*>(kernel_progress_counter);
  auto* tok_dev = reinterpret_cast<uint64_t*>(next_token);
  auto bs       = dim3(128, 8, 1);
  switch (idx_bytes) {
    case 4:
      scatter_outputs_kernel<uint32_t>
        <<<1, bs, 0, stream>>>(req_dev,
                               static_cast<const uint32_t*>(batch_neighbors),
                               batch_distances,
                               k,
                               prg_dev,
                               tok_dev,
                               batch_id);
      return cudaPeekAtLastError();
    case 8:
      scatter_outputs_kernel<uint64_t>
        <<<1, bs, 0, stream>>>(req_dev,
                               static_cast<const uint64_t*>(batch_neighbors),
                               batch_distances,
                               k,
                               prg_dev,
                               tok_dev,
                               batch_id);
      return cudaPeekAtLastError();
    default: return cudaErrorInvalidValue;
  }
}
#endif

}  // namespace cuvs::neighbors::dynamic_batching::detail
