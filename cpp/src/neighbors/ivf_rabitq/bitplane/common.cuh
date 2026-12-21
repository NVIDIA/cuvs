/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <raft/core/error.hpp>

#include <cmath>
#include <cstdint>
#include <vector>

/*
 * Developer notes: the score form of an IVF-RaBitQ range index.
 *
 * Every metric is handled internally as a score `s(x, q)` where larger is better and a pair is in
 * range when `s >= t`:
 *
 *   metric          score s(x, q)          threshold t      distance from s
 *   InnerProduct    <x, q>                 radius           s
 *   CosineExpanded  <x/|x|, q/|q|>         1 - radius       1 - s
 *   L2Expanded      -|x - q|^2             -radius          -s
 *
 * Let c be the row's IVF centroid, P the random rotation, r = P(x - c) the rotated residual, and
 * y the signed levels of a code prefix (half integers). With u = P(q - c), RaBitQ estimates
 * <r, u> by f_r <y, u>, f_r = |r|^2 / <r, y>, with an error of at most eps0 * f_e * |u| except with
 * the probability given by `helpers::range_failure_probability` (f_e = |r| sqrt(1 - cos^2) / cos
 * / sqrt(D - 1), cos = <r, y> / (|r| |y|)).
 *
 * Writing <y, u> = <y, Pq> - <y, Pc>, every code level of a pair computes
 *
 *   s_hat = A(q, c) + f.y + f.x * <y, Pq>
 *   |s - s_hat| <= eps0 * f.z * |q - c| + f.w * e_q + slack
 *
 * with the per-row level factors f = (f.x, f.y, f.z, f.w):
 *
 *   inner product / cosine:  A = <c, q>      f = (f_r, <r, Pc> - f_r <y, Pc>, f_e, f_r |y|)
 *   squared L2:              A = -|q - c|^2  f = (2 f_r, -|r|^2 - 2 f_r <y, Pc>, 2 f_e, 2 f_r |y|)
 *
 * where e_q bounds the rounding of the quantized query (|Pq - q~| plus floating-point error) and
 * the slack bounds the floating-point error of the rotation (`bitplane_index::rotation_error`).
 * Code level k holds the next b_k bits of every B-bit code u (`level_bits`, most significant
 * first). Its code is the prefix of levels 0..k, P_k = b_0 + ... + b_k bits wide, with the signed
 * levels y = (u >> (B - P_k)) - (2^P_k - 1) / 2, and every level has its own factors.
 */

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

/** Most code levels an index has (one per bit of an 8-bit code). */
constexpr int kMaxLevels = 8;

/** The bits of the code levels and their prefixes, passed to kernels by value. */
struct level_layout {
  int n_levels              = 0;
  uint32_t total_bits       = 0;   ///< B, the code bits per dimension
  uint32_t bits[kMaxLevels] = {};  ///< b_k, the bits of level k
  uint32_t prefix[kMaxLevels] =
    {};  ///< P_k = b_0 + ... + b_k, the bits of the code prefix of level k
};

inline auto make_level_layout(const std::vector<uint32_t>& level_bits) -> level_layout
{
  RAFT_EXPECTS(!level_bits.empty() && level_bits.size() <= kMaxLevels,
               "ivf_rabitq bit-plane index: between 1 and 8 code levels");
  level_layout l;
  l.n_levels = static_cast<int>(level_bits.size());
  for (int k = 0; k < l.n_levels; k++) {
    RAFT_EXPECTS(level_bits[k] >= 1 && level_bits[k] <= 8,
                 "ivf_rabitq bit-plane index: level widths must be in [1, 8]");
    l.bits[k] = level_bits[k];
    l.total_bits += level_bits[k];
    l.prefix[k] = l.total_bits;
  }
  RAFT_EXPECTS(l.total_bits <= 8, "ivf_rabitq bit-plane index: at most 8 code bits per dimension");
  return l;
}

/**
 * The level schedule of an index: `level_bits` (validated: level 0 of 1, 2 or 4 bits, later
 * levels of 1 to 4 bits, summing to `bits_per_dim`), or 2-bit levels when it is empty.
 */
inline auto resolve_level_bits(uint32_t bits_per_dim, const std::vector<uint32_t>& level_bits)
  -> std::vector<uint32_t>
{
  RAFT_EXPECTS(bits_per_dim >= 1 && bits_per_dim <= 8,
               "ivf_rabitq bit-plane index: bits_per_dim must be in [1, 8]");
  std::vector<uint32_t> lb = level_bits;
  if (lb.empty()) {
    RAFT_EXPECTS(bits_per_dim % 2 == 0,
                 "ivf_rabitq bit-plane index: give level_bits for an odd bits_per_dim");
    lb.assign(bits_per_dim / 2, 2u);
  }
  uint32_t sum = 0;
  for (size_t k = 0; k < lb.size(); k++) {
    if (k == 0) {
      RAFT_EXPECTS(lb[0] == 1 || lb[0] == 2 || lb[0] == 4,
                   "ivf_rabitq bit-plane index: level 0 (the scanned level) must have 1, 2 or 4 "
                   "bits");
    } else {
      RAFT_EXPECTS(lb[k] >= 1 && lb[k] <= 4,
                   "ivf_rabitq bit-plane index: refine levels must have 1 to 4 bits");
    }
    sum += lb[k];
  }
  RAFT_EXPECTS(sum == bits_per_dim,
               "ivf_rabitq bit-plane index: level_bits must sum to bits_per_dim");
  return lb;
}
/** Dimensions per scan chunk: the code dimensionality is padded to a multiple of this. */
constexpr uint32_t kChunkDim = 64;

/**
 * Most dimensions an index has (checked at build and at load). The level-0 scans of a range search
 * keep up to 8 int8 queries of `padded_dim` bytes in shared memory: 32 KiB at 4096 dimensions,
 * within the 48 KiB every device offers without an opt-in. It also bounds every size product.
 */
constexpr uint32_t kMaxDim = 4096;

/** The code dimensionality of `dim` (checked: at most kMaxDim, before anything is allocated). */
inline auto checked_padded_dim(uint32_t dim) -> uint32_t
{
  RAFT_EXPECTS(dim <= kMaxDim,
               "ivf_rabitq bit-plane index: at most %u dimensions are supported, got %u",
               kMaxDim,
               dim);
  return (dim + kChunkDim - 1) / kChunkDim * kChunkDim;
}

/**
 * The number of rows (checked: below 2^48, so that with at most kMaxDim dimensions of at most 8
 * bits every size product of the index, n_rows * padded_dim * bits included, stays below 2^63). The
 * supported number of rows is smaller; the build and the loader check it.
 */
inline auto checked_n_rows(int64_t n_rows) -> int64_t
{
  RAFT_EXPECTS(n_rows >= 0 && n_rows < (int64_t{1} << 48),
               "ivf_rabitq bit-plane index: invalid number of rows %ld",
               static_cast<long>(n_rows));
  return n_rows;
}

/** Whether the score form of `metric` is squared L2 (else inner product). */
inline auto is_l2_score(cuvs::distance::DistanceType metric) -> bool
{
  return metric == cuvs::distance::DistanceType::L2Expanded;
}

inline void check_metric(cuvs::distance::DistanceType metric)
{
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Expanded ||
                 metric == cuvs::distance::DistanceType::InnerProduct ||
                 metric == cuvs::distance::DistanceType::CosineExpanded,
               "ivf_rabitq range index: unsupported metric (L2Expanded, InnerProduct and "
               "CosineExpanded are supported)");
}

/** Distance of a score (see the table above). */
__host__ __device__ inline auto score_to_distance(bool l2, bool cosine, float score) -> float
{
  return l2 ? -score : (cosine ? 1.0f - score : score);
}

/** gamma_n = n u / (1 - n u), u = 2^-24: the classic bound on the rounding of n-term fp32 sums. */
__host__ __device__ inline auto fp32_gamma(int64_t n) -> double
{
  const double nu = static_cast<double>(n) * 0x1p-24;
  return nu / (1.0 - nu);
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
