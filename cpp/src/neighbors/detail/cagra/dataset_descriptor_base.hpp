/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <raft/core/detail/macros.hpp>

#ifdef __CUDACC__
#include "../neighbors_device_intrinsics.cuh"
#include "device_memory_ops.hpp"
#include <raft/util/device_loads_stores.cuh>
#else
#include <vector_types.h>
#endif

#include <cstdint>

namespace cuvs::neighbors::cagra::detail {

#ifndef __CUDACC__
namespace device {
using LOAD_128BIT_T = uint4;
}  // namespace device
#endif

/**
 * @brief Dataset and distance description.
 *
 * This is the base type for the dataset/distance descriptors.
 * The actual implementations are hidden in `compute_distance_***-impl.cuh` files, which should be
 * included only in `compute_distance_***.cu` files to enforce separable compilation.
 *
 * [Note: manual dispatch]
 * The descriptor type hierarchy declared here resembles the usual C++ inheritance: the search
 * kernels take a pointer to the base type as an argument, but the actual implementation types are
 * passed by the host. The kernels only ever need two functions `setup_workspace` and
 * `compute_distance`; the choice of the implementation happens at the runtime.
 *
 * However, for performance reasons, we don't use the C++ virtual dispatch mechanics here.
 * The extra pointer-chasing and register usage overheads associated with virtual tables turn out to
 * cause a significant slowdown in the performance-critical `compute_distance`.
 * Instead, we manually dispatch the two polymorphic functions and store them as fields in the
 * descriptor structure.
 *
 * [Note: initialization/dispatch]
 * The host doesn't know the addresses of the device symbols. That means we either need to resolve
 * the device functions and store them in the descriptor directly on the device, or use
 * `cudaMemcpyFromSymbolAsync` to fetch them (note, there is same problem with classes: if an object
 * is created on the host, its pointer to the vtable would be invalid on device).
 * We take the first approach: there's an `***_init_kernel` for each descriptor instance that is
 * called before the search kernel; all it does is call a (placement) new with an appropriate type
 * and arguments in a single GPU thread.
 *
 */
template <typename DataT, typename IndexT, typename DistanceT>
struct alignas(device::LOAD_128BIT_T) dataset_descriptor_base_t {
  using base_type  = dataset_descriptor_base_t<DataT, IndexT, DistanceT>;
  using LOAD_T     = device::LOAD_128BIT_T;
  using DATA_T     = DataT;
  using INDEX_T    = IndexT;
  using DISTANCE_T = DistanceT;

  /**
   * @brief "polymorphic" `compute_distance` arguments.
   *
   * This is a tightly-packed POD arguments of `compute_distance`.
   * **Important** this structure is passed by value to `compute_distance`; it's important it
   * remains small.
   *
   * [Note: arguments layout]
   * The descriptor implementations require different sets of arguments (with couple arguments
   * overlapping). At the same time the `compute_distance` is defined such that it accepts the
   * `args_t` by value. That means the layout of the struct must be identical for all descriptor
   * implementations. We workaround this requirement by defining generic fields in this struct and
   * assignging the meaning to them on the implementation side.
   */
  struct alignas(LOAD_T) args_t {
    void* extra_ptr1;
    void* extra_ptr2;
    /** Pointer to the workspace in the shared memory (filled in every copy by a thread block). */
    uint32_t smem_ws_ptr;
    /** Dimensionality of the data/queries. */
    uint32_t dim;
    uint32_t extra_word1;
    uint32_t extra_word2;

    /**
     * Load this struct from shared memory.
     *
     * NB: until `compute_distance` is called, the arguments struct is stored in the shared memory
     * as a member of the descriptor struct. This helper functions saves a few instructions by
     * forcing the compiler to assume it is indeed in the shared memory address space.
     */
#ifdef __CUDACC__
    RAFT_DEVICE_INLINE_FUNCTION auto load() const -> args_t
    {
      constexpr int kCount = sizeof(*this) / sizeof(LOAD_T);
      using blob_type      = LOAD_T[kCount];
      args_t r;
      auto& src = reinterpret_cast<const blob_type&>(*this);
      auto& dst = reinterpret_cast<blob_type&>(r);
#pragma unroll
      for (int i = 0; i < kCount; i++) {
        device::lds(dst[i], src + i);
      }
      return r;
    }
#endif
  };

  /** Shared memory usage and team_size packed into a single uint32_t to save on memory requests. */
  struct smem_and_team_size_t {
    uint32_t value;
    RAFT_INLINE_FUNCTION constexpr smem_and_team_size_t(uint32_t smem_size_bytes,
                                                        uint32_t team_size_bitshift)
      : value{(team_size_bitshift << 24) | smem_size_bytes}
    {
    }
    /** Total dynamic shared memory required by the descriptor.  */
    RAFT_INLINE_FUNCTION constexpr auto smem_ws_size_in_bytes() const noexcept -> uint32_t
    {
      return value & 0xffffffu;
    }
    RAFT_INLINE_FUNCTION constexpr auto team_size_bitshift() const noexcept -> uint32_t
    {
      return (value >> 24) & 0xffu;
    }
    /** How many threads are involved in computing a single distance. */
    RAFT_INLINE_FUNCTION constexpr auto team_size() const noexcept -> uint32_t
    {
      return 1u << team_size_bitshift();
    }
  };
  static_assert(sizeof(smem_and_team_size_t) == sizeof(uint32_t));

  args_t args;

  /** A placeholder for an implementation-specific pointer. */
  void* extra_ptr3;
  smem_and_team_size_t smem_and_team_size;

  /** Number of records in the database. */
  INDEX_T size;

  RAFT_INLINE_FUNCTION dataset_descriptor_base_t(INDEX_T size,
                                                 uint32_t dim,
                                                 uint32_t team_size_bitshift,
                                                 uint32_t smem_ws_size_in_bytes)
    : args{nullptr, nullptr, 0, dim, 0, 0},
      extra_ptr3(nullptr),
      smem_and_team_size(smem_ws_size_in_bytes, team_size_bitshift),
      size(size)
  {
  }

  /** Total dynamic shared memory required by the descriptor.  */
  RAFT_INLINE_FUNCTION constexpr auto smem_ws_size_in_bytes() const noexcept -> uint32_t
  {
    return smem_and_team_size.smem_ws_size_in_bytes();
  }
  RAFT_INLINE_FUNCTION constexpr auto team_size_bitshift() const noexcept -> uint32_t
  {
    return smem_and_team_size.team_size_bitshift();
  }
#ifdef __CUDACC__
  RAFT_DEVICE_INLINE_FUNCTION constexpr auto team_size_bitshift_from_smem() const noexcept
    -> uint32_t
  {
    uint32_t sts;
    raft::lds(sts, reinterpret_cast<const uint32_t*>(&smem_and_team_size));
    return reinterpret_cast<smem_and_team_size_t&>(sts).team_size_bitshift();
  }
#endif

  /** How many threads are involved in computing a single distance. */
  RAFT_INLINE_FUNCTION constexpr auto team_size() const noexcept -> uint32_t
  {
    return smem_and_team_size.team_size();
  }
};

}  // namespace cuvs::neighbors::cagra::detail
