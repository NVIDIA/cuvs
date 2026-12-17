/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/kvp.hpp>
#include <raft/core/math.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_dev_essentials.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/kernel_launch.hpp>
#include <raft/util/reduction.cuh>

#include <cstdint>

namespace cuvs::distance::detail {

template <typename IdxT>
__device__ inline IdxT nearest_index(IdxT v)
{
  return v;
}
template <typename IdxT, typename DistT>
__device__ inline IdxT nearest_index(const raft::KeyValuePair<IdxT, DistT>& v)
{
  return v.key;
}

template <typename DistT>
__device__ inline void store_distance(DistT& out, DistT d)
{
  out = d;
}
template <typename IdxT, typename DistT>
__device__ inline void store_distance(raft::KeyValuePair<IdxT, DistT>& out, DistT d)
{
  out.value = d;
}

/**
 * Exact L2 distance between each row of x and its nearest row of y, accumulated in MathT
 * (one warp per row). Optionally scaled by per-row weights.
 */
template <typename IdxT, typename NearestT, typename OutT, typename XT, typename MathT>
RAFT_KERNEL refine_distance_kernel(const XT* x,
                                   const MathT* y,
                                   const NearestT* nearest,
                                   OutT* distance,
                                   IdxT m,
                                   IdxT k,
                                   bool sqrt,
                                   const MathT* weights)
{
  const auto row =
    static_cast<int64_t>(blockIdx.x) * (blockDim.x / raft::WarpSize) + threadIdx.x / raft::WarpSize;
  if (row >= static_cast<int64_t>(m)) { return; }
  const int lane  = raft::laneId();
  const XT* xr    = x + row * k;
  const MathT* yr = y + static_cast<int64_t>(nearest_index(nearest[row])) * k;
  MathT acc       = 0;
  for (int64_t j = lane; j < k; j += raft::WarpSize) {
    const MathT diff = static_cast<MathT>(xr[j]) - yr[j];
    acc              = diff * diff + acc;
  }
  acc = raft::warpReduce(acc);
  if (lane == 0) {
    MathT d = sqrt ? raft::sqrt(acc) : acc;
    if (weights != nullptr) { d *= weights[row]; }
    store_distance(distance[row], d);
  }
}

template <typename IdxT, typename NearestT, typename OutT, typename XT, typename MathT>
void refine_distance(raft::resources const& handle,
                     const XT* x,
                     const MathT* y,
                     const NearestT* nearest,
                     OutT* distance,
                     IdxT m,
                     IdxT k,
                     bool sqrt,
                     const MathT* weights = nullptr)
{
  if (m == 0) { return; }
  constexpr int kRowsPerBlock = 8;  // one warp per row
  const auto blocks           = static_cast<unsigned>(raft::ceildiv<int64_t>(m, kRowsPerBlock));
  raft::launch_kernel(handle,
                      blocks,
                      raft::WarpSize * kRowsPerBlock,
                      refine_distance_kernel<IdxT, NearestT, OutT, XT, MathT>,
                      x,
                      y,
                      nearest,
                      distance,
                      m,
                      k,
                      sqrt,
                      weights);
}

}  // namespace cuvs::distance::detail
