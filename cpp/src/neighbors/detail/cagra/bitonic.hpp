/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// TODO: This shouldn't be calling RAFT detail APIs
#include <raft/core/detail/macros.hpp>

#include <cstdint>

namespace cuvs::neighbors::cagra::detail {
namespace bitonic {

namespace detail {

template <class K, class V>
RAFT_DEVICE_INLINE_FUNCTION void swap_if_needed(K& k0, V& v0, K& k1, V& v1, const bool asc)
{
  if (asc ? (k1 < k0) : (k0 < k1)) {
    const auto tmp_k = k0;
    k0               = k1;
    k1               = tmp_k;
    const auto tmp_v = v0;
    v0               = v1;
    v1               = tmp_v;
  }
}

template <class K, class V>
RAFT_DEVICE_INLINE_FUNCTION void swap_if_needed(K& k0,
                                                V& v0,
                                                const unsigned lane_offset,
                                                const bool asc)
{
  auto k1 = __shfl_xor_sync(~0u, k0, lane_offset);
  auto v1 = __shfl_xor_sync(~0u, v0, lane_offset);
  if (asc ? (k1 < k0) : (k0 < k1)) {
    k0 = k1;
    v0 = v1;
  }
}

template <class K, class V, unsigned M>
RAFT_DEVICE_INLINE_FUNCTION void bitonic_merge_inlane(K k[M], V v[M], const bool asc)
{
#pragma unroll
  for (std::uint32_t stride = M >> 1; stride > 0; stride >>= 1) {
#pragma unroll
    for (std::uint32_t base = 0; base < M; base += stride * 2) {
#pragma unroll
      for (std::uint32_t i = 0; i < stride; ++i) {
        swap_if_needed(k[base + i], v[base + i], k[base + i + stride], v[base + i + stride], asc);
      }
    }
  }
}

template <class K, class V, unsigned N>
RAFT_DEVICE_INLINE_FUNCTION void sort_inlane(K k[N], V v[N], const bool asc)
{
  if constexpr (N == 2) {
    swap_if_needed(k[0], v[0], k[1], v[1], asc);
  } else if constexpr (N == 4) {
    // Optimal 5-comparator sorting network (vs 6 in bitonic)
    swap_if_needed(k[0], v[0], k[1], v[1], asc);
    swap_if_needed(k[2], v[2], k[3], v[3], asc);
    swap_if_needed(k[0], v[0], k[2], v[2], asc);
    swap_if_needed(k[1], v[1], k[3], v[3], asc);
    swap_if_needed(k[1], v[1], k[2], v[2], asc);
  } else if constexpr (N == 8) {
    // Optimal 19-comparator sorting network (vs 24 in bitonic)
    swap_if_needed(k[0], v[0], k[2], v[2], asc);
    swap_if_needed(k[1], v[1], k[3], v[3], asc);
    swap_if_needed(k[4], v[4], k[6], v[6], asc);
    swap_if_needed(k[5], v[5], k[7], v[7], asc);
    swap_if_needed(k[0], v[0], k[4], v[4], asc);
    swap_if_needed(k[1], v[1], k[5], v[5], asc);
    swap_if_needed(k[2], v[2], k[6], v[6], asc);
    swap_if_needed(k[3], v[3], k[7], v[7], asc);
    swap_if_needed(k[0], v[0], k[1], v[1], asc);
    swap_if_needed(k[2], v[2], k[3], v[3], asc);
    swap_if_needed(k[4], v[4], k[5], v[5], asc);
    swap_if_needed(k[6], v[6], k[7], v[7], asc);
    swap_if_needed(k[2], v[2], k[4], v[4], asc);
    swap_if_needed(k[3], v[3], k[5], v[5], asc);
    swap_if_needed(k[1], v[1], k[4], v[4], asc);
    swap_if_needed(k[3], v[3], k[6], v[6], asc);
    swap_if_needed(k[1], v[1], k[2], v[2], asc);
    swap_if_needed(k[3], v[3], k[4], v[4], asc);
    swap_if_needed(k[5], v[5], k[6], v[6], asc);
  }
}

template <unsigned X>
inline constexpr unsigned log2_pow2_v = (X <= 1) ? 0u : 1u + log2_pow2_v<(X >> 1)>;

template <class K, class V, unsigned M, unsigned H, unsigned L, unsigned K_N, unsigned log_warp>
RAFT_DEVICE_INLINE_FUNCTION void warp_topk_min_rec(const unsigned lane, K k[], V v[])
{
  if constexpr (H == log_warp) {
    static_assert(M == K_N);
#pragma unroll
    for (unsigned i = 0; i < log_warp; ++i) {
      const unsigned b = i < L ? (L - 1 - i) : i;
      const bool asc   = ((lane >> b) & 1u) == 0u;
#pragma unroll
      for (unsigned t = 0; t < K_N; ++t) {
        swap_if_needed(k[t], v[t], 1u << b, asc);
      }
    }
    if constexpr (K_N > 1) { bitonic_merge_inlane<K, V, K_N>(k, v, true); }
  } else {
    constexpr unsigned M2 = M / 2;
    const bool odd        = ((lane >> H) & 1u) != 0u;
#pragma unroll
    for (unsigned t = 0; t < M2; ++t) {
      const K send_k       = odd ? k[t] : k[M2 + t];
      const V send_v       = odd ? v[t] : v[M2 + t];
      const K mine_k       = odd ? k[M2 + t] : k[t];
      const V mine_v       = odd ? v[M2 + t] : v[t];
      const K peer_k       = __shfl_xor_sync(~0u, send_k, 1u << H);
      const V peer_v       = __shfl_xor_sync(~0u, send_v, 1u << H);
      const bool take_peer = peer_k < mine_k;
      k[t]                 = take_peer ? peer_k : mine_k;
      v[t]                 = take_peer ? peer_v : mine_v;
    }
    if constexpr (H + 1 < log_warp) {
      const bool block_asc = ((lane >> (H + 1)) & 1u) == 0u;
#pragma unroll
      for (unsigned i = 0; i <= H; ++i) {
        const unsigned b = i < L ? (L - 1 - i) : i;
        const bool asc   = (((lane >> b) & 1u) == 0u) == block_asc;
#pragma unroll
        for (unsigned t = 0; t < M2; ++t) {
          swap_if_needed(k[t], v[t], 1u << b, asc);
        }
      }
      if constexpr (M2 > 1) { bitonic_merge_inlane<K, V, M2>(k, v, block_asc); }
    }
    warp_topk_min_rec<K, V, M2, H + 1, L, K_N, log_warp>(lane, k, v);
  }
}

template <class K, class V, unsigned N, unsigned warp_size = 32>
struct warp_merge_core {
  RAFT_DEVICE_INLINE_FUNCTION void operator()(K k[N],
                                              V v[N],
                                              const std::uint32_t range,
                                              const bool asc)
  {
    const auto lane_id = threadIdx.x % warp_size;

    if (range == 1) {
      if constexpr (N == 4 || N == 8) {
        sort_inlane<K, V, N>(k, v, (lane_id & 1u) == 0u);
      } else {
        for (std::uint32_t b = 2; b <= N; b <<= 1) {
          for (std::uint32_t c = b / 2; c >= 1; c >>= 1) {
#pragma unroll
            for (std::uint32_t i = 0; i < N; i++) {
              std::uint32_t j = i ^ c;
              if (i >= j) continue;
              const auto line_id = i + (N * lane_id);
              const auto p       = static_cast<bool>(line_id & b) == static_cast<bool>(line_id & c);
              swap_if_needed(k[i], v[i], k[j], v[j], p);
            }
          }
        }
      }
      return;
    }

    const std::uint32_t b = range;
    for (std::uint32_t c = b / 2; c >= 1; c >>= 1) {
      const auto p = static_cast<bool>(lane_id & b) == static_cast<bool>(lane_id & c);
#pragma unroll
      for (std::uint32_t i = 0; i < N; i++) {
        swap_if_needed(k[i], v[i], c, p);
      }
    }
    const auto p = ((lane_id & b) == 0);
    for (std::uint32_t c = N / 2; c >= 1; c >>= 1) {
#pragma unroll
      for (std::uint32_t i = 0; i < N; i++) {
        std::uint32_t j = i ^ c;
        if (i >= j) continue;
        swap_if_needed(k[i], v[i], k[j], v[j], p);
      }
    }
  }
};

template <class K, class V, unsigned warp_size>
struct warp_merge_core<K, V, 6, warp_size> {
  RAFT_DEVICE_INLINE_FUNCTION void operator()(K k[6],
                                              V v[6],
                                              const std::uint32_t range,
                                              const bool asc)
  {
    constexpr unsigned N = 6;
    const auto lane_id   = threadIdx.x % warp_size;

    if (range == 1) {
      for (std::uint32_t i = 0; i < N; i += 3) {
        const auto p = (i == 0);
        swap_if_needed(k[0 + i], v[0 + i], k[1 + i], v[1 + i], p);
        swap_if_needed(k[1 + i], v[1 + i], k[2 + i], v[2 + i], p);
        swap_if_needed(k[0 + i], v[0 + i], k[1 + i], v[1 + i], p);
      }
      const auto p = ((lane_id & 1) == 0);
      for (std::uint32_t i = 0; i < 3; i++) {
        std::uint32_t j = i + 3;
        swap_if_needed(k[i], v[i], k[j], v[j], p);
      }
      for (std::uint32_t i = 0; i < N; i += 3) {
        swap_if_needed(k[0 + i], v[0 + i], k[1 + i], v[1 + i], p);
        swap_if_needed(k[1 + i], v[1 + i], k[2 + i], v[2 + i], p);
        swap_if_needed(k[0 + i], v[0 + i], k[1 + i], v[1 + i], p);
      }
      return;
    }

    const std::uint32_t b = range;
    for (std::uint32_t c = b / 2; c >= 1; c >>= 1) {
      const auto p = static_cast<bool>(lane_id & b) == static_cast<bool>(lane_id & c);
#pragma unroll
      for (std::uint32_t i = 0; i < N; i++) {
        swap_if_needed(k[i], v[i], c, p);
      }
    }
    const auto p = ((lane_id & b) == 0);
    for (std::uint32_t i = 0; i < 3; i++) {
      std::uint32_t j = i + 3;
      swap_if_needed(k[i], v[i], k[j], v[j], p);
    }
    for (std::uint32_t i = 0; i < N; i += N / 2) {
      swap_if_needed(k[0 + i], v[0 + i], k[1 + i], v[1 + i], p);
      swap_if_needed(k[1 + i], v[1 + i], k[2 + i], v[2 + i], p);
      swap_if_needed(k[0 + i], v[0 + i], k[1 + i], v[1 + i], p);
    }
  }
};

template <class K, class V, unsigned warp_size>
struct warp_merge_core<K, V, 3, warp_size> {
  RAFT_DEVICE_INLINE_FUNCTION void operator()(K k[3],
                                              V v[3],
                                              const std::uint32_t range,
                                              const bool asc)
  {
    constexpr unsigned N = 3;
    const auto lane_id   = threadIdx.x % warp_size;

    if (range == 1) {
      const auto p = ((lane_id & 1) == 0);
      swap_if_needed(k[0], v[0], k[1], v[1], p);
      swap_if_needed(k[1], v[1], k[2], v[2], p);
      swap_if_needed(k[0], v[0], k[1], v[1], p);
      return;
    }

    const std::uint32_t b = range;
    for (std::uint32_t c = b / 2; c >= 1; c >>= 1) {
      const auto p = static_cast<bool>(lane_id & b) == static_cast<bool>(lane_id & c);
#pragma unroll
      for (std::uint32_t i = 0; i < N; i++) {
        swap_if_needed(k[i], v[i], c, p);
      }
    }
    const auto p = ((lane_id & b) == 0);
    swap_if_needed(k[0], v[0], k[1], v[1], p);
    swap_if_needed(k[1], v[1], k[2], v[2], p);
    swap_if_needed(k[0], v[0], k[1], v[1], p);
  }
};

template <class K, class V, unsigned warp_size>
struct warp_merge_core<K, V, 2, warp_size> {
  RAFT_DEVICE_INLINE_FUNCTION void operator()(K k[2],
                                              V v[2],
                                              const std::uint32_t range,
                                              const bool asc)
  {
    constexpr unsigned N = 2;
    const auto lane_id   = threadIdx.x % warp_size;

    if (range == 1) {
      const auto p = ((lane_id & 1) == 0);
      swap_if_needed(k[0], v[0], k[1], v[1], p);
      return;
    }

    const std::uint32_t b = range;
    for (std::uint32_t c = b / 2; c >= 1; c >>= 1) {
      const auto p = static_cast<bool>(lane_id & b) == static_cast<bool>(lane_id & c);
#pragma unroll
      for (std::uint32_t i = 0; i < N; i++) {
        swap_if_needed(k[i], v[i], c, p);
      }
    }
    const auto p = ((lane_id & b) == 0);
    swap_if_needed(k[0], v[0], k[1], v[1], p);
  }
};

template <class K, class V, unsigned warp_size>
struct warp_merge_core<K, V, 1, warp_size> {
  RAFT_DEVICE_INLINE_FUNCTION void operator()(K k[1],
                                              V v[1],
                                              const std::uint32_t range,
                                              const bool asc)
  {
    const auto lane_id    = threadIdx.x % warp_size;
    const std::uint32_t b = range;
    for (std::uint32_t c = b / 2; c >= 1; c >>= 1) {
      const auto p = static_cast<bool>(lane_id & b) == static_cast<bool>(lane_id & c);
      swap_if_needed(k[0], v[0], c, p);
    }
  }
};

}  // namespace detail

template <class K, class V, unsigned N, unsigned warp_size = 32>
RAFT_DEVICE_INLINE_FUNCTION void warp_merge(K k[N], V v[N], unsigned range, const bool asc = true)
{
  detail::warp_merge_core<K, V, N, warp_size>{}(k, v, range, asc);
}

template <class K, class V, unsigned N, unsigned warp_size = 32>
RAFT_DEVICE_INLINE_FUNCTION void warp_sort(K k[N], V v[N], const bool asc = true)
{
#pragma unroll
  for (std::uint32_t range = 1; range <= warp_size; range <<= 1) {
    warp_merge<K, V, N, warp_size>(k, v, range, asc);
  }
}

// Exact ascending warp-level top-k in place: selects the smallest K_OUT (key, val)
// pairs from warp_size * N inputs into k[0..K_OUT/warp_size-1], v[0..K_OUT/warp_size-1]
// by merging opposing sorted K_OUT-blocks and keeping only the smaller half at each stage.
//
// Returns this lane's sorted block index rank_lane in [0, warp_size), so
// k[i] / v[i] hold global rank (rank_lane * (K_OUT / warp_size) + i).
template <class K, class V, unsigned N, unsigned K_OUT, unsigned warp_size = 32>
RAFT_DEVICE_INLINE_FUNCTION unsigned warp_topk(K k[N], V v[N])
{
  static_assert((warp_size & (warp_size - 1)) == 0);
  static_assert(N == 2 || N == 4 || N == 8);
  static_assert((K_OUT & (K_OUT - 1)) == 0);
  static_assert(K_OUT >= warp_size && K_OUT < N * warp_size && K_OUT >= N);

  constexpr unsigned K_N      = K_OUT / warp_size;
  constexpr unsigned L        = detail::log2_pow2_v<K_OUT / N>;
  constexpr unsigned log_warp = detail::log2_pow2_v<warp_size>;
  const unsigned lane         = threadIdx.x % warp_size;

  // Step 1: Sort each lane's N elements (even lanes ascending, odd descending)
  detail::sort_inlane<K, V, N>(k, v, (lane & 1u) == 0u);

  // Step 2: Build alternating ascending/descending sorted K_OUT-blocks
#pragma unroll
  for (unsigned s = 0; s < L; ++s) {
    const bool block_asc = ((lane >> (s + 1)) & 1u) == 0u;
#pragma unroll
    for (int b = static_cast<int>(s); b >= 0; --b) {
      const bool asc = (((lane >> b) & 1u) == 0u) == block_asc;
#pragma unroll
      for (unsigned t = 0; t < N; ++t) {
        detail::swap_if_needed(k[t], v[t], 1u << b, asc);
      }
    }
    detail::bitonic_merge_inlane<K, V, N>(k, v, block_asc);
  }

  // Step 3: Pair opposing K_OUT-blocks and keep the smaller half in place
  detail::warp_topk_min_rec<K, V, N, L, L, K_N, log_warp>(lane, k, v);

  // Compute this lane's output rank block from the permuted bit order [L-1..0, L..log_warp-1]
  unsigned rank_lane = 0;
#pragma unroll
  for (unsigned i = 0; i < log_warp; ++i) {
    const unsigned b = i < L ? (L - 1 - i) : i;
    rank_lane |= ((lane >> b) & 1u) << (log_warp - 1 - i);
  }
  return rank_lane;
}

}  // namespace bitonic
}  // namespace cuvs::neighbors::cagra::detail
