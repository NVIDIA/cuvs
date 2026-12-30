/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::nn_descent::detail {

using DistData_t = float;
constexpr int counter_interval{100};
constexpr int NUM_SAMPLES{32};
constexpr int DEGREE_ON_DEVICE{32};
constexpr int BLOCK_SIZE{512};

template <typename Index_t>
struct InternalID_t;

inline size_t roundUp32(size_t num) { return (num + 31) / 32 * 32; }

// InternalID_t uses 1 bit for marking (new or old).
template <>
struct InternalID_t<int> {
 private:
  using Index_t = int;
  Index_t id_{std::numeric_limits<Index_t>::max()};

 public:
  inline __host__ __device__ bool is_new() const { return id_ >= 0; }
  inline __host__ __device__ Index_t& id_with_flag() { return id_; }
  inline __host__ __device__ Index_t id() const
  {
    if (is_new()) return id_;
    return -id_ - 1;
  }
  inline __host__ __device__ void mark_old()
  {
    if (id_ >= 0) id_ = -id_ - 1;
  }
  inline __host__ __device__ bool operator==(const InternalID_t<int>& other) const
  {
    return id() == other.id();
  }
};

}  // namespace cuvs::neighbors::nn_descent::detail
