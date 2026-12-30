/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../defines.hpp"

#include <cstddef>

namespace cuvs::neighbors::ivf_rabitq::detail {

// block-level sorting used if topk <= kMaxTopKBlockSort; must be power of 2; increases shared mem
// usage.
inline constexpr int kMaxTopKBlockSort = 64;

// Structure for cluster-query pairs
struct ClusterQueryPair {
  int cluster_idx;
  int query_idx;
};

struct GPUClusterMetaData {
  size_t num;          // Number of vectors in this cluster.
  size_t start_index;  // Combined offset: index of first vector in the flattened arrays.

  __host__ __device__ GPUClusterMetaData(size_t num, size_t start_idx)
    : num(num), start_index(start_idx)
  {
  }

  GPUClusterMetaData() : num(0), start_index(0) {}
  GPUClusterMetaData(const GPUClusterMetaData&)            = default;
  GPUClusterMetaData& operator=(const GPUClusterMetaData&) = default;
  ~GPUClusterMetaData()                                    = default;
};

}  // namespace cuvs::neighbors::ivf_rabitq::detail
