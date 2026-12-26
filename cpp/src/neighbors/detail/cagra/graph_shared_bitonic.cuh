/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <raft/util/bitonic_sort.cuh>

#include <cstdint>

namespace cuvs::neighbors::cagra::detail::graph {
namespace {

// Keep N <= 4 fully in registers via raft::util::bitonic<N>. For N >= 8, keys/vals already spill
// to local memory, so tiling the 4-element sort/merge in registers while keeping outer stages
// rolled executes the same bitonic network without recursively unrolling the entire tree.
template <int numElementsPerThread>
__device__ __forceinline__ void sort_warp_bitonic(float (&keys)[numElementsPerThread],
                                                  uint32_t (&vals)[numElementsPerThread])
{
  if constexpr (numElementsPerThread <= 4) {
    raft::util::bitonic<numElementsPerThread>(true).sort(keys, vals);
  } else {
#pragma unroll 1
    for (int base = 0; base < numElementsPerThread; base += 4) {
      float tk[4];
      uint32_t tv[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        tk[e] = keys[base + e];
        tv[e] = vals[base + e];
      }
      raft::util::bitonic<4>((base & 4) != 0).sort(tk, tv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        keys[base + e] = tk[e];
        vals[base + e] = tv[e];
      }
    }

#pragma unroll 1
    for (int size = 8; size <= numElementsPerThread; size <<= 1) {
#pragma unroll 1
      for (int offset = 0; offset < numElementsPerThread; offset += size) {
        const bool asc = (size == numElementsPerThread) || ((offset & size) != 0);
#pragma unroll 1
        for (int s = size; s > 4; s >>= 1) {
          const int stride = s >> 1;
#pragma unroll 1
          for (int off = offset; off < offset + size; off += s) {
#pragma unroll 1
            for (int i = off; i < off + stride; ++i) {
              const int other_i = i + stride;
              const float a     = keys[i];
              const float b     = keys[other_i];
              if (asc ? (a > b) : (a < b)) {
                keys[i]          = b;
                keys[other_i]    = a;
                const uint32_t v = vals[i];
                vals[i]          = vals[other_i];
                vals[other_i]    = v;
              }
            }
          }
        }
#pragma unroll 1
        for (int base = offset; base < offset + size; base += 4) {
          float tk[4];
          uint32_t tv[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            tk[e] = keys[base + e];
            tv[e] = vals[base + e];
          }
          raft::util::bitonic<4>(asc).merge(tk, tv);
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            keys[base + e] = tk[e];
            vals[base + e] = tv[e];
          }
        }
      }
    }
  }
}

}  // namespace
}  // namespace cuvs::neighbors::cagra::detail::graph
