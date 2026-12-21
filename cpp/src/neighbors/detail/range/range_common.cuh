/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/error.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

/**
 * Internal building blocks shared by the range searches of the IVF indexes:
 * - metric helpers (this file);
 * - the batch-invariant centroid scores and the device-side probe plan (probe_plan.cuh);
 * - the pair sink the scan kernels append to, and the CSR finalization (pair_sink.cuh);
 * - the owning-output driver that searches again only the queries that need it (owning.cuh);
 */
namespace cuvs::neighbors::detail::range {

/**
 * A device array carved out of a larger allocation (non-owning, with the `data()` / `size()` of a
 * device_uvector). The per-call temporaries of a range search are carved from one workspace
 * allocation each (plan, sink, index temporaries) instead of one allocation per array.
 */
template <typename T>
struct device_array {
  T* ptr   = nullptr;
  size_t n = 0;
  [[nodiscard]] auto data() const noexcept -> T* { return ptr; }
  [[nodiscard]] auto size() const noexcept -> size_t { return n; }
};

/**
 * Byte layout of several arrays in one allocation (each aligned to 256 bytes): `add` returns an
 * offset during the sizing pass; `carve` turns an offset into a device_array once allocated.
 */
struct buffer_layout {
  size_t bytes = 0;
  template <typename T>
  auto add(size_t n) -> size_t
  {
    const size_t off = bytes;
    bytes += (n * sizeof(T) + 255) / 256 * 256;
    return off;
  }
  template <typename T>
  static auto carve(void* base, size_t offset, size_t n) -> device_array<T>
  {
    return {reinterpret_cast<T*>(static_cast<char*>(base) + offset), n};
  }
};

/** Whether `metric` is a similarity (larger is better) for range search. */
constexpr bool is_similarity(cuvs::distance::DistanceType metric) noexcept
{
  return metric == cuvs::distance::DistanceType::InnerProduct;
}

/** Throws unless range search supports `metric`. */
inline void check_range_metric(cuvs::distance::DistanceType metric)
{
  using cuvs::distance::DistanceType;
  switch (metric) {
    case DistanceType::L2Expanded:
    case DistanceType::L2SqrtExpanded:
    case DistanceType::InnerProduct:
    case DistanceType::CosineExpanded: return;
    case DistanceType::L2Unexpanded:
    case DistanceType::L2SqrtUnexpanded:
      RAFT_FAIL(
        "Range search does not support the unexpanded L2 metrics; build the index with "
        "L2Expanded or L2SqrtExpanded (the distances are the same)");
    case DistanceType::BitwiseHamming: RAFT_FAIL("Range search does not support BitwiseHamming");
    case DistanceType::CustomUDF: RAFT_FAIL("Range search does not support custom metrics (UDF)");
    default:
      RAFT_FAIL(
        "Range search supports the L2Expanded, L2SqrtExpanded, InnerProduct and CosineExpanded "
        "metrics only");
  }
}

/** Whether a pair with distance `dist` is within `radius` (false when either is NaN). */
__host__ __device__ __forceinline__ bool in_range(bool similarity, float dist, float radius)
{
  return similarity ? dist >= radius : dist <= radius;
}

/** Element `q` of a per-query vector that holds one value per query, or one for every query. */
__host__ __device__ __forceinline__ float per_query(const float* v, int64_t n, int64_t q)
{
  return v[n == 1 ? 0 : q];
}

/** The radius of query `q` (see per_query). */
__host__ __device__ __forceinline__ float radius_at(const float* radii, int64_t n_radii, int64_t q)
{
  return per_query(radii, n_radii, q);
}

/** The probe margin of query `q`: +inf without margins (every list is probed). */
__host__ __device__ __forceinline__ float margin_at(const float* margins,
                                                    int64_t n_margins,
                                                    int64_t q)
{
  return margins == nullptr ? std::numeric_limits<float>::infinity()
                            : per_query(margins, n_margins, q);
}

/**
 * The gap of list L to the radius of query q (see "Probe margins" in range_search.hpp): how far
 * the list's centroid is from reaching the radius. The probe plan and the calibration both call
 * this function on the same batch-invariant centroid scores, so their decisions agree bit for bit.
 *
 * @param metric index metric
 * @param cs <q, c_L> in fp32, with q normalized for CosineExpanded
 * @param cn |c_L|
 * @param q_sqnorm |q|^2 (L2 metrics only)
 * @param radius the query's radius
 */
__host__ __device__ inline float probe_gap(
  cuvs::distance::DistanceType metric, float cs, float cn, float q_sqnorm, float radius)
{
  using cuvs::distance::DistanceType;
  switch (metric) {
    case DistanceType::InnerProduct: return radius - (cn > 0.f ? cs / cn : 0.f);
    case DistanceType::CosineExpanded: return (1.f - radius) - (cn > 0.f ? cs / cn : 0.f);
    case DistanceType::L2Expanded:
    case DistanceType::L2SqrtExpanded: {
      // explicit fused multiply-adds (the same rounding in every kernel and on the host, whatever
      // the compiler would contract); 2 cs is exact
      const float d2 = fmaxf(fmaf(-2.f, cs, fmaf(cn, cn, q_sqnorm)), 0.f);
      return sqrtf(d2) - (metric == DistanceType::L2Expanded ? sqrtf(radius) : radius);
    }
    default: return std::numeric_limits<float>::quiet_NaN();
  }
}

}  // namespace cuvs::neighbors::detail::range
