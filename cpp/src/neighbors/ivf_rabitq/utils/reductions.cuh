/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#ifdef __CUDACC__
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#endif

#include <cuda_runtime.h>

namespace cuvs::neighbors::ivf_rabitq::detail {

#ifdef __CUDACC__
template <typename T>
__inline__ __device__ T warpReduceSum(T val)
{
  auto warp = cooperative_groups::tiled_partition<32>(cooperative_groups::this_thread_block());
  return cooperative_groups::reduce(warp, val, cooperative_groups::plus<T>());
}

template <int N>
struct FloatSumN {
  float v[N];

  __device__ __forceinline__ FloatSumN operator+(const FloatSumN& o) const
  {
    FloatSumN r;
#pragma unroll
    for (int k = 0; k < N; ++k) {
      r.v[k] = v[k] + o.v[k];
    }
    return r;
  }
};
#endif  // __CUDACC__

}  // namespace cuvs::neighbors::ivf_rabitq::detail
