/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../core/nvtx.hpp"
#include "../detail/ann_utils.cuh"
#include "../detail/range/owning.cuh"
#include "../detail/range/pair_sink.cuh"
#include "../detail/range/probe_plan.cuh"
#include "../detail/range/range_common.cuh"
#include "../detail/range/sample_filter.cuh"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/bitset.cuh>
#include <raft/core/detail/macros.hpp>
#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

/**
 * IVF-Flat range search.
 *
 * The probe plan (detail/range/probe_plan.cuh) turns the probed (query, list) pairs into work
 * units of (list, row tile, query group). One CTA takes a unit at a time: its queries are staged
 * in shared memory, each warp streams 32 interleaved rows of the list once for the whole group
 * (cuVS's `kIndexGroupSize` layout, `veclen`-wide loads), each lane accumulates the distances of
 * its row to every query of the group, and the in-range pairs go to the pair sink. The sink is
 * then turned into the caller's CSR output.
 */
namespace cuvs::neighbors::ivf_flat::detail::range {

namespace rd = cuvs::neighbors::detail::range;

constexpr int kThreads          = 128;
constexpr int kWarps            = kThreads / 32;
constexpr uint32_t kDimChunk    = 128;  // query elements staged in shared memory per pass
constexpr uint32_t kRowsPerUnit = 1024;

/** Accumulator of a pair's distance (exact for the integer types, as `search`). */
template <typename T, bool kL2>
struct acc_type {
  using type = float;
};
template <bool kL2>
struct acc_type<int8_t, kL2> {
  using type = std::conditional_t<kL2, uint32_t, int32_t>;
};
template <bool kL2>
struct acc_type<uint8_t, kL2> {
  using type = uint32_t;
};

/**
 * Element type of the queries the scan reads (and stages in shared memory): fp32 for float and half
 * data, the data type for int8 and uint8.
 */
template <typename T>
using query_t = std::conditional_t<std::is_integral_v<T>, T, float>;

/**
 * The factor from the stored centers of an index of `T` rows to the units of its rows and queries:
 * k-means maps integer rows to fp32 divided by a power of two (utils::mapping<float>), so their
 * centers are stored scaled down by it; 1 for floating-point rows. Scaling a centroid score or a
 * center norm by it is exact.
 */
template <typename T>
constexpr auto center_scale() -> float
{
  return std::is_integral_v<T>
           ? static_cast<float>(cuvs::spatial::knn::detail::utils::config<T>::kDivisor)
           : 1.f;
}

/** What the scan computes after accumulating a pair. */
enum class post_op : int { none = 0, sqrt = 1, cosine = 2 };

template <typename T>
struct scan_args {
  const T* const* data_ptrs;
  const int64_t* const* inds_ptrs;
  const uint32_t* list_sizes;
  const int32_t* list_query_offsets;
  const int32_t* list_queries;
  rd::plan_units_view units;     ///< the work units, decoded on the device
  const query_t<T>* queries;     ///< the batch's queries [batch, dim]
  const float* query_norms;      ///< |q| (cosine, floating-point data) or null
  const int64_t* query_sqnorms;  ///< |q|^2, exact (cosine, integer data) or null
  const float* radii;
  int64_t n_radii;
  int64_t query_offset;  ///< index of the batch's first query in the call
  uint32_t dim;
  uint32_t rows_per_unit;
  bool similarity;
  post_op post;
  const uint32_t* bitset;  ///< filter bits (indexed by dataset index) or null
  int64_t bitset_len;      ///< bits of the filter
  int64_t bitset_nbits;    ///< `original_nbits` of the filter's bitset_view
  rd::pair_sink_view sink;
};

/** Loads `kVeclen` consecutive elements of one row from the interleaved list layout. */
template <typename T, int kVeclen>
struct vec_load {
  static constexpr int kBytes = kVeclen * sizeof(T);
  using raw_t                 = std::conditional_t<
                    kBytes == 16,
                    uint4,
                    std::conditional_t<kBytes == 8, uint2, std::conditional_t<kBytes == 4, uint32_t, T>>>;
  static __device__ __forceinline__ void load(const T* p, T (&out)[kVeclen])
  {
    if constexpr (kBytes >= 4 && kBytes % 4 == 0) {
      const raw_t v = *reinterpret_cast<const raw_t*>(p);
      memcpy(out, &v, kBytes);
    } else {
#pragma unroll
      for (int i = 0; i < kVeclen; i++) {
        out[i] = p[i];
      }
    }
  }
};

template <typename T>
__device__ __forceinline__ float to_float(T x)
{
  if constexpr (std::is_same_v<T, half>) {
    return __half2float(x);
  } else {
    return static_cast<float>(x);
  }
}

/** The accumulation of one element pair (floating point data, fp32). */
template <bool kL2>
__device__ __forceinline__ float acc_float(float acc, float x, float q)
{
  if constexpr (kL2) {
    const float d = x - q;
    return fmaf(d, d, acc);
  } else {
    return fmaf(x, q, acc);
  }
}

/** Shared state of the scan of one unit (the unit's queries are staged by `range_scan_kernel`). */
struct unit_meta {
  int32_t* query;
  float* radius;
  float* qnorm;
  int64_t* qsq;
};

/**
 * Scans the rows [row0, row1) of one list against the unit's `gq` queries, with `kN >= gq` query
 * slots (the unit's slot class: no work for absent queries beyond the class). The queries are
 * staged in shared memory dimension-major (`kN` slots per dimension, zero past `gq`), so one
 * broadcast 16-byte load feeds four queries. Every pair is accumulated in increasing dimension
 * order, as in `ivf_flat::search`'s interleaved scan; floating-point data gets the same fmaf
 * sequence whatever kN, so the distances do not depend on the batch.
 */
template <typename T, int kVeclen, bool kL2, int kN, bool kPlain>
__device__ __forceinline__ void scan_unit(const scan_args<T>& a,
                                          void* qs_raw,
                                          const unit_meta& m,
                                          int gq,
                                          uint32_t row0,
                                          uint32_t row1,
                                          const T* data,
                                          const int64_t* inds)
{
  using acc_t         = typename acc_type<T, kL2>::type;
  using qs_t          = query_t<T>;
  constexpr bool kInt = std::is_integral_v<T>;
  // integer data with 4-element words: the queries are staged as words of 4 dimensions
  constexpr bool kWords = kInt && kVeclen % 4 == 0;
  constexpr int kBatch  = kVeclen >= 4 ? 4 : 8;  // vectors of a row loaded before use
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const uint32_t dim      = a.dim;
  const uint32_t n_chunks = raft::div_rounding_up_safe(dim, kDimChunk);
  auto* qs                = static_cast<qs_t*>(qs_raw);
  auto* qw                = static_cast<uint32_t*>(qs_raw);

  auto stage_queries = [&](uint32_t d0) {
    const uint32_t dc = min(kDimChunk, dim - d0);
    if constexpr (kWords) {
      for (uint32_t i = threadIdx.x; i < (kDimChunk / 4) * kN; i += kThreads) {
        const uint32_t w = i / kN, g = i % kN;
        uint32_t word = 0;
        if (int(g) < gq) {
          const qs_t* q = a.queries + int64_t(m.query[g]) * dim + d0;
#pragma unroll
          for (int j = 0; j < 4; j++) {
            const uint32_t d = 4 * w + j;
            const uint8_t b  = d < dc ? static_cast<uint8_t>(q[d]) : uint8_t{0};
            word |= uint32_t(b) << (8 * j);
          }
        }
        qw[i] = word;
      }
    } else {
      for (uint32_t i = threadIdx.x; i < kDimChunk * kN; i += kThreads) {
        const uint32_t d = i / kN, g = i % kN;
        qs[i] = int(g) < gq && d < dc ? a.queries[int64_t(m.query[g]) * dim + d0 + d] : qs_t{0};
      }
    }
  };

  if (n_chunks == 1) {
    stage_queries(0);
    __syncthreads();
  }
  for (uint32_t tile = row0; tile < row1; tile += kWarps * 32) {
    const uint32_t warp_row0 = tile + warp * 32;
    const uint32_t row       = warp_row0 + lane;
    const bool warp_active   = warp_row0 < row1;
    const bool valid         = row < row1;
    acc_t acc[kN];
#pragma unroll
    for (int g = 0; g < kN; g++) {
      acc[g] = 0;
    }
    acc_t xnorm = 0;
    // start of this warp's interleaved group of 32 rows
    const T* group = data + size_t(warp_row0 / 32) * 32 * dim;
    for (uint32_t c = 0; c < n_chunks; c++) {
      const uint32_t d0 = c * kDimChunk;
      if (n_chunks > 1) {
        __syncthreads();
        stage_queries(d0);
        __syncthreads();
      }
      if (!warp_active) { continue; }
      const uint32_t dc = min(kDimChunk, dim - d0);
      for (uint32_t db = 0; db < dc; db += kVeclen * kBatch) {
        T x[kBatch][kVeclen];
#pragma unroll
        for (int b = 0; b < kBatch; b++) {
          if (db + b * kVeclen < dc) {
            if (valid) {
              vec_load<T, kVeclen>::load(
                group + size_t(d0 + db + b * kVeclen) * 32 + lane * kVeclen, x[b]);
            } else {  // a lane past the list's last row: its group padding is never written
#pragma unroll
              for (int v = 0; v < kVeclen; v++) {
                x[b][v] = T{};
              }
            }
          }
        }
#pragma unroll
        for (int b = 0; b < kBatch; b++) {
          const uint32_t d = db + b * kVeclen;
          if (d >= dc) { break; }
          if constexpr (kWords) {
#pragma unroll
            for (int w = 0; w < kVeclen / 4; w++) {
              uint32_t xw;
              memcpy(&xw, x[b] + 4 * w, 4);
              if constexpr (!kL2) {
                if constexpr (std::is_same_v<T, int8_t>) {
                  xnorm = __dp4a(int(xw), int(xw), xnorm);
                } else {
                  xnorm = __dp4a(xw, xw, xnorm);
                }
              }
              const uint32_t* qrow = qw + (d / 4 + w) * kN;
#pragma unroll
              for (int g = 0; g < kN; g++) {
                const uint32_t qv = qrow[g];
                if constexpr (kL2) {
                  const uint32_t diff =
                    std::is_same_v<T, int8_t> ? __vabsdiffs4(xw, qv) : __vabsdiffu4(xw, qv);
                  acc[g] = __dp4a(diff, diff, acc[g]);
                } else if constexpr (std::is_same_v<T, int8_t>) {
                  acc[g] = __dp4a(int(xw), int(qv), acc[g]);
                } else {
                  acc[g] = __dp4a(xw, qv, acc[g]);
                }
              }
            }
          } else {
#pragma unroll
            for (int v = 0; v < kVeclen; v++) {
              const qs_t* qrow = qs + (d + v) * kN;
              if constexpr (kInt) {
                const int xi = static_cast<int>(x[b][v]);
                if constexpr (!kL2) { xnorm += static_cast<acc_t>(xi * xi); }
#pragma unroll
                for (int g = 0; g < kN; g++) {
                  const int qi = static_cast<int>(qrow[g]);
                  if constexpr (kL2) {
                    const int diff = xi - qi;
                    acc[g] += static_cast<acc_t>(diff * diff);
                  } else {
                    acc[g] += static_cast<acc_t>(xi * qi);
                  }
                }
              } else {
                const float xf = to_float(x[b][v]);
                if constexpr (!kL2) { xnorm = fmaf(xf, xf, xnorm); }
                if constexpr (kN % 4 == 0) {
#pragma unroll
                  for (int g = 0; g < kN; g += 4) {
                    const float4 q4 = *reinterpret_cast<const float4*>(qrow + g);
                    acc[g]          = acc_float<kL2>(acc[g], xf, q4.x);
                    acc[g + 1]      = acc_float<kL2>(acc[g + 1], xf, q4.y);
                    acc[g + 2]      = acc_float<kL2>(acc[g + 2], xf, q4.z);
                    acc[g + 3]      = acc_float<kL2>(acc[g + 3], xf, q4.w);
                  }
                } else {
#pragma unroll
                  for (int g = 0; g < kN; g++) {
                    acc[g] = acc_float<kL2>(acc[g], xf, qrow[g]);
                  }
                }
              }
            }
          }
        }
      }
    }
    if (!warp_active) { continue; }  // uniform within the warp
    int64_t id = 0;
    bool keep  = valid;
    if (valid) {
      id = inds[row];
      if (a.bitset != nullptr) {
        // the test of the IVF-Flat search filter (bitset_view::test, which honours
        // original_nbits); indices outside [0, bitset size) are filtered out
        keep = id >= 0 && id < a.bitset_len &&
               raft::core::bitset_view<uint32_t, int64_t>{
                 const_cast<uint32_t*>(a.bitset), a.bitset_len, a.bitset_nbits}
                 .test(id);  // read only
      }
    }
#pragma unroll
    for (int g = 0; g < kN; g++) {
      if (g < gq) {  // uniform within the block
        float dist;
        bool in;
        if constexpr (kInt) {
          // decide on the exact integer accumulator; only the stored distance is rounded
          const double v = static_cast<double>(acc[g]);
          const double r = static_cast<double>(m.radius[g]);
          if (a.post == post_op::cosine) {
            const double den =
              sqrt(static_cast<double>(m.qsq[g])) * sqrt(static_cast<double>(xnorm));
            const double cd = den > 0 ? 1.0 - v / den : 0.0;
            in              = den > 0 && cd <= r;  // a zero-norm query or row is never in range
            dist            = static_cast<float>(cd);
          } else if (a.post == post_op::sqrt) {
            in   = r >= 0 && v <= r * r;  // sqrt(v) <= r, exactly: r * r is exact in fp64
            dist = static_cast<float>(sqrt(v));
          } else {
            in   = a.similarity ? v >= r : v <= r;
            dist = static_cast<float>(v);
          }
        } else {
          dist         = static_cast<float>(acc[g]);
          bool defined = true;
          if (a.post == post_op::sqrt) {
            dist = sqrtf(dist);
          } else if (a.post == post_op::cosine) {
            const float denom = m.qnorm[g] * sqrtf(static_cast<float>(xnorm));
            defined           = denom > 0.f;  // a zero-norm query or row is never in range
            dist              = defined ? 1.f - dist / denom : 0.f;
          }
          in = defined && rd::in_range(a.similarity, dist, m.radius[g]);
        }
        const auto q = static_cast<uint32_t>(a.query_offset + m.query[g]);
        if constexpr (kPlain) {
          a.sink.push_warp_plain(q, keep && in, id, dist);
        } else {
          a.sink.push_warp(q, keep && in, id, dist);
        }
      }
    }
  }
}

/**
 * The range-search list scan (see the file comment). Template parameters: the data type, the
 * elements per load (`index.veclen()`), L2 (squared difference) or inner-product accumulation, the
 * most queries a unit holds, and `kPlain`: the sink has neither a cap nor a bound, so the push of a
 * pair (inlined once per query slot) leaves out their code. Each unit takes the smallest slot class
 * (1, 2, 4, 8, 16 or 32 queries, at most kGroup) that holds its queries.
 */
template <typename T, int kVeclen, bool kL2, int kGroup, bool kPlain>
RAFT_KERNEL __launch_bounds__(kThreads) range_scan_kernel(scan_args<T> a)
{
  using qs_t = query_t<T>;
  static_assert(kDimChunk % kVeclen == 0 && kDimChunk % 4 == 0);
  __shared__ alignas(16) unsigned char qs_raw[kDimChunk * kGroup * sizeof(qs_t)];
  __shared__ int32_t s_query[kGroup];
  __shared__ float s_radius[kGroup];
  __shared__ float s_qnorm[kGroup];
  __shared__ int64_t s_qsq[kGroup];
  __shared__ rd::plan_unit s_unit;
  const unit_meta m{s_query, s_radius, s_qnorm, s_qsq};
  const int64_t n_units = rd::plan_unit_count(a.units);

  for (int64_t u = blockIdx.x; u < n_units; u += gridDim.x) {
    __syncthreads();  // the previous unit is done with the shared memory
    if (threadIdx.x < 32) {
      const rd::plan_unit un = rd::plan_unit_at(a.units, u);
      if (threadIdx.x == 0) { s_unit = un; }
    }
    __syncthreads();
    const int list      = s_unit.list;
    const uint32_t row0 = s_unit.row0;
    const int32_t q0    = s_unit.query0;
    const int gq        = min(kGroup, a.list_query_offsets[list + 1] - q0);
    const uint32_t size = a.list_sizes[list];
    const uint32_t row1 = min(row0 + a.rows_per_unit, size);
    const T* data       = a.data_ptrs[list];
    const int64_t* inds = a.inds_ptrs[list];
    if (threadIdx.x < gq) {
      const int32_t q       = a.list_queries[q0 + threadIdx.x];
      s_query[threadIdx.x]  = q;
      s_radius[threadIdx.x] = rd::radius_at(a.radii, a.n_radii, a.query_offset + q);
      s_qnorm[threadIdx.x]  = a.query_norms != nullptr ? a.query_norms[q] : 0.f;
      s_qsq[threadIdx.x]    = a.query_sqnorms != nullptr ? a.query_sqnorms[q] : 0;
    }
    __syncthreads();
    // the unit's slot class (uniform in the CTA)
    if (gq <= 1) {
      scan_unit<T, kVeclen, kL2, 1, kPlain>(a, qs_raw, m, gq, row0, row1, data, inds);
    } else if constexpr (kGroup >= 8) {
      if (gq <= 2) {
        scan_unit<T, kVeclen, kL2, 2, kPlain>(a, qs_raw, m, gq, row0, row1, data, inds);
      } else if (gq <= 4) {
        scan_unit<T, kVeclen, kL2, 4, kPlain>(a, qs_raw, m, gq, row0, row1, data, inds);
      } else if (gq <= 8 || kGroup == 8) {
        scan_unit<T, kVeclen, kL2, 8, kPlain>(a, qs_raw, m, gq, row0, row1, data, inds);
      } else if constexpr (kGroup >= 32) {
        if (gq <= 16) {
          scan_unit<T, kVeclen, kL2, 16, kPlain>(a, qs_raw, m, gq, row0, row1, data, inds);
        } else {
          scan_unit<T, kVeclen, kL2, 32, kPlain>(a, qs_raw, m, gq, row0, row1, data, inds);
        }
      }
    }
  }
}

/** Queries converted to fp32 (normalized if `normalize`), and optionally their norms. */
template <typename Q>
RAFT_KERNEL queries_to_float(const Q* __restrict__ in,
                             int64_t n,
                             int64_t dim,
                             bool normalize,
                             float* __restrict__ out,
                             float* __restrict__ norms)
{
  const int64_t q = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane  = threadIdx.x % 32;
  if (q >= n) { return; }
  float s = 0.f;
  for (int64_t i = lane; i < dim; i += 32) {
    const float v = to_float(in[q * dim + i]);
    s             = fmaf(v, v, s);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
  }
  const float norm  = sqrtf(s);
  const float scale = normalize && norm > 0.f ? 1.f / norm : 1.f;
  if (out != nullptr) {
    for (int64_t i = lane; i < dim; i += 32) {
      out[q * dim + i] = to_float(in[q * dim + i]) * scale;
    }
  }
  if (lane == 0 && norms != nullptr) { norms[q] = norm; }
}

/** Exact |q|^2 of integer queries (cosine on integer data); one warp per query. */
template <typename Q>
RAFT_KERNEL integer_query_sqnorms(const Q* __restrict__ in,
                                  int64_t n,
                                  int64_t dim,
                                  int64_t* __restrict__ out)
{
  const int64_t q = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const int lane  = threadIdx.x % 32;
  if (q >= n) { return; }
  int64_t s = 0;
  for (int64_t i = lane; i < dim; i += 32) {
    const int64_t v = static_cast<int64_t>(in[q * dim + i]);
    s += v * v;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s += __shfl_xor_sync(0xffffffffu, s, o);
  }
  if (lane == 0) { out[q] = s; }
}

/** Gathers rows of the queries, and the matching radii and margins, for a subset of queries. */
template <typename Q>
RAFT_KERNEL gather_queries(const Q* __restrict__ in,
                           const float* __restrict__ radii_in,
                           int64_t n_radii,
                           const float* __restrict__ margins_in,
                           int64_t n_margins,
                           const int64_t* __restrict__ subset,
                           int64_t n,
                           int64_t dim,
                           Q* __restrict__ out,
                           float* __restrict__ radii_out,
                           float* __restrict__ margins_out)
{
  const int64_t r = blockIdx.x;
  if (r >= n) { return; }
  const int64_t src = subset[r];
  for (int64_t i = threadIdx.x; i < dim; i += blockDim.x) {
    out[r * dim + i] = in[src * dim + i];
  }
  if (threadIdx.x == 0) {
    radii_out[r] = rd::per_query(radii_in, n_radii, src);
    if (margins_in != nullptr) { margins_out[r] = rd::per_query(margins_in, n_margins, src); }
  }
}

/** Fills a device vector with a value passed by value (no host memory is read on the device). */
RAFT_KERNEL fill_value(float* out, int64_t n, float v)
{
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { out[i] = v; }
}

template <typename T, int kVeclen, bool kL2, int kGroup, bool kPlain>
void launch_scan(raft::resources const& res, const scan_args<T>& args)
{
  auto kernel = range_scan_kernel<T, kVeclen, kL2, kGroup, kPlain>;
  // the occupancy of a kernel does not change between calls (it sizes the persistent grid only)
  static const int blocks_per_sm = [kernel] {
    int b = 0;
    RAFT_CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&b, kernel, kThreads, 0));
    return b;
  }();
  // a persistent grid (the number of units is only known on the device)
  const auto& prop   = raft::resource::get_device_properties(res);
  const int64_t grid = int64_t(std::max(blocks_per_sm, 1)) * prop.multiProcessorCount;
  kernel<<<grid, kThreads, 0, raft::resource::get_cuda_stream(res).get()>>>(args);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename T, int kVeclen, bool kL2, bool kPlain>
void dispatch_group(raft::resources const& res, const scan_args<T>& args, uint32_t group)
{
  switch (group) {
    case 1: return launch_scan<T, kVeclen, kL2, 1, kPlain>(res, args);
    case 8: return launch_scan<T, kVeclen, kL2, 8, kPlain>(res, args);
    default: return launch_scan<T, kVeclen, kL2, 32, kPlain>(res, args);
  }
}

template <typename T, int kVeclen, bool kL2>
void dispatch_plain(raft::resources const& res, const scan_args<T>& args, uint32_t group)
{
  // neither a cap nor a bound: the push without their code (pair_sink_view::push_warp_plain)
  if (args.sink.max_k == 0 && args.sink.bound == nullptr) {
    return dispatch_group<T, kVeclen, kL2, true>(res, args, group);
  }
  return dispatch_group<T, kVeclen, kL2, false>(res, args, group);
}

template <typename T>
void dispatch_scan(
  raft::resources const& res, const scan_args<T>& args, uint32_t veclen, bool l2, uint32_t group)
{
  constexpr int kMaxVeclen = std::max<int>(1, 16 / sizeof(T));
  if (veclen == kMaxVeclen) {
    if (l2) { return dispatch_plain<T, kMaxVeclen, true>(res, args, group); }
    return dispatch_plain<T, kMaxVeclen, false>(res, args, group);
  }
  RAFT_EXPECTS(veclen == 1, "Unexpected IVF-Flat veclen %u", veclen);
  if (l2) { return dispatch_plain<T, 1, true>(res, args, group); }
  return dispatch_plain<T, 1, false>(res, args, group);
}

/** Queries per unit: small batches waste fewer accumulators with smaller groups. */
inline auto group_size(int64_t n_queries) -> uint32_t
{
  return n_queries <= 1 ? 1 : (n_queries <= 8 ? 8 : 32);
}

/** Largest batch of queries planned at once (bounds the plan's workspace). */
inline auto max_batch(int64_t n_lists) -> int64_t
{
  // the plan holds about 13 bytes per (query, list) pair; keep it within ~256 MiB
  return std::clamp<int64_t>((int64_t(256) << 20) / (13 * std::max<int64_t>(n_lists, 1)), 1, 4096);
}

/** The bitset of a sample filter (shared with the other IVF range searches). */
using rd::filter_bitset;

/** The bitset of a supported sample filter (none or a bitset), or throws. */
inline auto filter_bits(const cuvs::neighbors::filtering::base_filter& f) -> filter_bitset
{
  return rd::filter_bits(f, "IVF-Flat");
}

/**
 * Appends to `sink` the in-range pairs of every query (no host synchronization). Sink query
 * indices are the row indices of `queries`. A query's pairs do not depend on the other queries of
 * the call (batch invariance): the centroid scores are batch-invariant and so is the scan.
 * Queries are converted per batch: to fp32 for the plan (normalized under CosineExpanded), and to
 * the scan's query type (fp32 for half queries).
 */
template <typename T, typename Q>
void search_into_sink(raft::resources const& res,
                      const index<T, int64_t>& idx,
                      raft::device_matrix_view<const Q, int64_t, raft::row_major> queries,
                      raft::device_vector_view<const float, int64_t> radii,
                      std::optional<raft::device_vector_view<const float, int64_t>> margins,
                      const float* list_spreads,
                      filter_bitset bitset,
                      rd::pair_sink& sink)
{
  static_assert(std::is_same_v<Q, query_t<T>> ||
                (std::is_same_v<T, half> && std::is_same_v<Q, half>));
  const auto metric       = idx.metric();
  const int64_t n_queries = queries.extent(0);
  const int64_t n_lists   = idx.n_lists();
  const int64_t dim       = idx.dim();
  if (n_queries == 0 || n_lists == 0) { return; }
  auto stream       = raft::resource::get_cuda_stream(res);
  auto mr           = raft::resource::get_workspace_resource_ref(res);
  const bool cosine = metric == cuvs::distance::DistanceType::CosineExpanded;
  const bool l2     = metric == cuvs::distance::DistanceType::L2Expanded ||
                  metric == cuvs::distance::DistanceType::L2SqrtExpanded;
  constexpr bool kFloatQ = std::is_same_v<Q, float>;
  constexpr bool kHalfQ  = std::is_same_v<Q, half>;
  constexpr bool kIntQ   = std::is_integral_v<Q>;

  const int64_t batch = std::min(max_batch(n_lists), n_queries);
  // a single small batch: the planner computes the center norms in its centroid-score kernel
  const bool own_norms = n_queries > rd::kSkinnyMaxQueries;
  // fp32 queries for the plan; for half queries under cosine, also the unnormalized ones to scan
  const bool plan_copy = !kFloatQ || cosine;
  // the per-call temporaries, in one workspace allocation
  rd::buffer_layout lay;
  const size_t o_norms  = lay.add<float>(own_norms ? n_lists : 0);
  const size_t o_fq     = lay.add<float>(plan_copy ? batch * dim : 0);
  const size_t o_fscan  = lay.add<float>(kHalfQ && cosine ? batch * dim : 0);
  const size_t o_qnorms = lay.add<float>(cosine && !kIntQ ? batch : 0);
  const size_t o_qsq    = lay.add<int64_t>(cosine && kIntQ ? batch : 0);
  rmm::device_uvector<char> temps(lay.bytes, stream, mr);
  auto center_norms =
    rd::buffer_layout::carve<float>(temps.data(), o_norms, own_norms ? n_lists : 0);
  auto fq = rd::buffer_layout::carve<float>(temps.data(), o_fq, plan_copy ? batch * dim : 0);
  auto fscan =
    rd::buffer_layout::carve<float>(temps.data(), o_fscan, kHalfQ && cosine ? batch * dim : 0);
  auto qnorms =
    rd::buffer_layout::carve<float>(temps.data(), o_qnorms, cosine && !kIntQ ? batch : 0);
  auto qsq = rd::buffer_layout::carve<int64_t>(temps.data(), o_qsq, cosine && kIntQ ? batch : 0);
  if (own_norms) {
    rd::compute_row_norms(
      res,
      raft::make_device_matrix_view<const float, int64_t>(
        idx.centers().data_handle(), n_lists, dim),
      raft::make_device_vector_view<float, int64_t>(center_norms.data(), n_lists));
  }

  rd::probe_plan_params pp;
  pp.rows_per_unit     = kRowsPerUnit;
  pp.queries_per_unit  = group_size(batch);
  pp.materialize_units = false;  // the scan decodes them: no per-unit arrays
  rd::probe_plan plan(res, batch, n_lists, idx.size(), pp, mr);

  for (int64_t q0 = 0; q0 < n_queries; q0 += batch) {
    const int64_t b  = std::min(batch, n_queries - q0);
    const Q* qptr    = queries.data_handle() + q0 * dim;
    constexpr int kT = 256;
    const auto grid  = raft::div_rounding_up_safe<int64_t>(b, kT / 32);
    const float* plan_q;
    const query_t<T>* scan_q;
    if (plan_copy) {
      queries_to_float<Q><<<grid, kT, 0, stream.get()>>>(
        qptr, b, dim, cosine, fq.data(), cosine && !kIntQ ? qnorms.data() : nullptr);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    if constexpr (kFloatQ) {
      plan_q = cosine ? fq.data() : qptr;
      scan_q = qptr;
    } else if constexpr (kHalfQ) {
      plan_q = fq.data();
      if (cosine) {
        queries_to_float<half>
          <<<grid, kT, 0, stream.get()>>>(qptr, b, dim, false, fscan.data(), nullptr);
        RAFT_CUDA_TRY(cudaPeekAtLastError());
        scan_q = fscan.data();
      } else {
        scan_q = fq.data();
      }
    } else {
      plan_q = fq.data();
      scan_q = qptr;
      if (cosine) {
        integer_query_sqnorms<Q><<<grid, kT, 0, stream.get()>>>(qptr, b, dim, qsq.data());
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      }
    }
    auto slice = [&](raft::device_vector_view<const float, int64_t> v) {
      return v.extent(0) == 1
               ? v
               : raft::make_device_vector_view<const float, int64_t>(v.data_handle() + q0, b);
    };
    std::optional<raft::device_vector_view<const float, int64_t>> margins_b;
    if (margins.has_value()) { margins_b = slice(*margins); }
    rd::make_probe_plan(res,
                        metric,
                        raft::make_device_matrix_view<const float, int64_t>(plan_q, b, dim),
                        raft::make_device_matrix_view<const float, int64_t>(
                          idx.centers().data_handle(), n_lists, dim),
                        raft::make_device_vector_view<const float, int64_t>(
                          center_norms.data(), own_norms ? n_lists : 0),
                        raft::make_device_vector_view<const uint32_t, int64_t>(
                          idx.list_sizes().data_handle(), n_lists),
                        slice(radii),
                        margins_b,
                        plan,
                        list_spreads,
                        center_scale<T>());
    scan_args<T> args;
    args.data_ptrs          = idx.data_ptrs().data_handle();
    args.inds_ptrs          = idx.inds_ptrs().data_handle();
    args.list_sizes         = idx.list_sizes().data_handle();
    args.list_query_offsets = plan.list_query_offsets.data();
    args.list_queries       = plan.list_queries.data();
    args.units              = rd::units_view(plan, idx.list_sizes().data_handle());
    args.queries            = scan_q;
    args.query_norms        = cosine && !kIntQ ? qnorms.data() : nullptr;
    args.query_sqnorms      = cosine && kIntQ ? qsq.data() : nullptr;
    args.radii              = radii.data_handle();  // indexed with query_offset + q
    args.n_radii            = radii.extent(0);
    args.query_offset       = q0;
    args.dim                = static_cast<uint32_t>(dim);
    args.rows_per_unit      = pp.rows_per_unit;
    args.similarity         = rd::is_similarity(metric);
    args.post               = cosine ? post_op::cosine
                              : metric == cuvs::distance::DistanceType::L2SqrtExpanded ? post_op::sqrt
                                                                                       : post_op::none;
    args.bitset             = bitset.bits;
    args.bitset_len         = bitset.size;
    args.bitset_nbits       = bitset.nbits;
    args.sink               = sink.view();
    cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> stage("ivf_flat::range::scan");
    dispatch_scan<T>(res, args, idx.veclen(), l2, pp.queries_per_unit);
  }
}

template <typename T, typename Q>
void check_inputs(const index<T, int64_t>& idx,
                  raft::device_matrix_view<const Q, int64_t, raft::row_major> queries,
                  raft::device_vector_view<const float, int64_t> radii,
                  std::optional<raft::device_vector_view<const float, int64_t>> margins)
{
  rd::check_range_metric(idx.metric());
  RAFT_EXPECTS(queries.extent(1) == idx.dim(),
               "Number of query dimensions should equal number of dimensions in the index.");
  RAFT_EXPECTS(radii.extent(0) == 1 || radii.extent(0) == queries.extent(0),
               "radii must hold one radius per query, or a single radius");
  RAFT_EXPECTS(
    !margins.has_value() || margins->extent(0) == 1 || margins->extent(0) == queries.extent(0),
    "probe_margins must hold one margin per query, or a single margin");
  RAFT_EXPECTS(queries.extent(0) <= std::numeric_limits<uint32_t>::max(), "Too many queries");
}

/**
 * Optional caller-owned outputs and inputs, as plain pointers: the detail templates take these
 * instead of `std::optional` views (the public overloads convert), which keeps the template
 * signatures simple for the host compiler.
 */
struct range_io {
  const float* margins                  = nullptr;  ///< probe margins or null (every list)
  int64_t n_margins                     = 0;
  float* distances                      = nullptr;  ///< [capacity] or null
  cuvs::neighbors::range_status* status = nullptr;  ///< [n_queries] or null
  /** With range_select::best: [n_queries] the query bounds, in and out (owning form), or null. */
  unsigned long long* best_bound = nullptr;
  /** Host, or null: receives the pairs a halved staging holds (see range_outputs::staged). */
  int64_t* staged = nullptr;
};

inline auto margins_view(const range_io& io)
  -> std::optional<raft::device_vector_view<const float, int64_t>>
{
  if (io.margins == nullptr) { return std::nullopt; }
  return raft::make_device_vector_view<const float, int64_t>(io.margins, io.n_margins);
}

/** The caller-owned range search (see ivf_flat.hpp). */
template <typename T, typename Q>
void range_search(raft::resources const& res,
                  const range_search_params& params,
                  const index<T, int64_t>& idx,
                  raft::device_matrix_view<const Q, int64_t, raft::row_major> queries,
                  raft::device_vector_view<const float, int64_t> radii,
                  const range_io& io,
                  raft::device_vector_view<int64_t, int64_t> row_offsets,
                  raft::device_vector_view<int64_t, int64_t> indices,
                  raft::device_scalar_view<int64_t> n_neighbors,
                  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  const auto probe_margins = margins_view(io);
  std::optional<raft::device_vector_view<float, int64_t>> distances;
  if (io.distances != nullptr) {
    distances = raft::make_device_vector_view<float, int64_t>(io.distances, indices.extent(0));
  }
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> query_status;
  if (io.status != nullptr) {
    query_status = raft::make_device_vector_view<cuvs::neighbors::range_status, int64_t>(
      io.status, queries.extent(0));
  }
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_flat::range_search(n_queries = %zu, dim = %u)", size_t(queries.extent(0)), idx.dim());
  check_inputs(idx, queries, radii, probe_margins);
  RAFT_EXPECTS(row_offsets.extent(0) == queries.extent(0) + 1,
               "row_offsets must have n_queries + 1 elements");
  const auto bits = filter_bits(sample_filter);
  RAFT_EXPECTS(params.probe_list_spreads.extent(0) == 0 ||
                 params.probe_list_spreads.extent(0) == idx.n_lists(),
               "probe_list_spreads must hold one spread per list of the index, or none");
  RAFT_EXPECTS(params.max_k >= 0, "max_k must not be negative");
  RAFT_EXPECTS(params.select == cuvs::neighbors::range_select::any ||
                 params.select == cuvs::neighbors::range_select::best,
               "select must be range_select::any or range_select::best");
  RAFT_EXPECTS(
    params.total_neighbors.extent(0) == 0 || params.total_neighbors.extent(0) == queries.extent(0),
    "total_neighbors must hold one count per query, or be empty");
  RAFT_EXPECTS(params.query_status.extent(0) == 0,
               "query_status is an output of the owning form; the caller-owned form takes its "
               "statuses as an argument");
  auto mr = raft::resource::get_workspace_resource_ref(res);
  // the sink stages a workspace budget of pairs, not the absolute capacity (see pair_sink.cuh);
  // `best` stages the distances too, so that it can rank the pairs
  const bool best = params.select == cuvs::neighbors::range_select::best;
  // with `best`: up to half the free workspace at 32 B per pair, never halved below max_k + 1
  // slots (the owning form needs a staging above max_k, see range_search_owning); an empty call
  // stages none
  const uint64_t staging =
    best ? (queries.extent(0) > 0 ? rd::best_staging_capacity(res, indices.extent(0)) : 0)
         : rd::staging_capacity(res, indices.extent(0), queries.extent(0), params.max_k);
  auto sink = rd::make_pair_sink(res,
                                 queries.extent(0),
                                 staging,
                                 distances.has_value() || best,
                                 best,
                                 mr,
                                 best ? static_cast<uint64_t>(params.max_k) + 1 : 1);
  // a staging halved for lack of memory (not one bounded by the output's capacity)
  if (io.staged != nullptr && sink.capacity < staging) {
    *io.staged = static_cast<int64_t>(sink.capacity);
  }
  sink.max_k      = static_cast<uint64_t>(params.max_k);
  sink.best       = best;
  sink.similarity = rd::is_similarity(idx.metric());
  sink.reset(res);
  if (best) { sink.set_bound(res, io.best_bound); }
  const float* spreads =
    params.probe_list_spreads.extent(0) > 0 ? params.probe_list_spreads.data_handle() : nullptr;
  search_into_sink<T, Q>(res, idx, queries, radii, probe_margins, spreads, bits, sink);
  rd::finalize_range_output(
    res,
    sink,
    row_offsets,
    indices,
    distances,
    n_neighbors,
    query_status,
    params.total_neighbors.extent(0) > 0 ? params.total_neighbors.data_handle() : nullptr,
    best ? io.best_bound : nullptr,
    true,
    rd::radix_id_bits(idx.size()));
}

/** One radius for every query, uploaded by value (no host memory is read on the device). */
inline auto radius_vector(raft::resources const& res, float radius) -> rmm::device_uvector<float>
{
  auto stream = raft::resource::get_cuda_stream(res);
  rmm::device_uvector<float> r(1, stream, raft::resource::get_workspace_resource_ref(res));
  fill_value<<<1, 32, 0, stream.get()>>>(r.data(), 1, radius);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  return r;
}

/**
 * Default first-pass capacity of the owning form: 65536 pairs per query (at least 2^16 in all),
 * within what one call can stage with its output slots (rd::owning_staging_capacity). Queries
 * whose rows do not fit are searched again, so a small default costs a second pass over them.
 */
inline auto default_capacity(raft::resources const& res, int64_t n_queries, bool best) -> int64_t
{
  constexpr int64_t kPairsPerQuery = int64_t{1} << 16;
  const auto budget                = static_cast<int64_t>(rd::owning_staging_capacity(
    res, best, static_cast<uint64_t>(n_queries), rd::kOwningQueryBytes));
  return std::max<int64_t>(
    1, std::min(std::max<int64_t>(n_queries * kPairsPerQuery, int64_t(1) << 16), budget));
}

/** The owning range search (see ivf_flat.hpp). */
template <typename T, typename Q>
void range_search(raft::resources const& res,
                  const range_search_params& params,
                  const index<T, int64_t>& idx,
                  raft::device_matrix_view<const Q, int64_t, raft::row_major> queries,
                  raft::device_vector_view<const float, int64_t> radii,
                  const float* margins,
                  int64_t n_margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter)
{
  range_io base;
  base.margins   = margins;
  base.n_margins = n_margins;
  check_inputs(idx, queries, radii, margins_view(base));
  const int64_t n_queries = queries.extent(0);
  const int64_t dim       = idx.dim();
  auto stream             = raft::resource::get_cuda_stream(res);
  const int64_t capacity =
    params.capacity_hint > 0
      ? params.capacity_hint
      : default_capacity(res, n_queries, params.select == cuvs::neighbors::range_select::best);
  // IVF-Flat has no candidate buffers: band_capacity and band_need are unused
  auto search = [&](const int64_t* subset, int64_t m, const rd::range_outputs& out) {
    // every call writes the counts of its queries; the driver gathers them in query order
    auto p            = params;
    p.total_neighbors = out.total_neighbors_view();
    p.query_status    = {};
    range_io io;
    io.distances  = out.distances;
    io.status     = out.status;
    io.best_bound = out.best_bound;
    io.staged     = out.staged;
    if (subset == nullptr) {
      io.margins   = margins;
      io.n_margins = n_margins;
      range_search(res,
                   p,
                   idx,
                   queries,
                   radii,
                   io,
                   out.row_offsets_view(),
                   out.indices_view(),
                   out.n_neighbors_view(),
                   sample_filter);
      return;
    }
    auto ws = raft::resource::get_workspace_resource_ref(res);
    rmm::device_uvector<Q> q(m * dim, stream, ws);
    rmm::device_uvector<float> r(m, stream, ws);
    rmm::device_uvector<float> g(margins != nullptr ? m : 0, stream, ws);
    if (m > 0) {
      gather_queries<Q><<<m, 128, 0, stream.get()>>>(queries.data_handle(),
                                                     radii.data_handle(),
                                                     radii.extent(0),
                                                     margins,
                                                     n_margins,
                                                     subset,
                                                     m,
                                                     dim,
                                                     q.data(),
                                                     r.data(),
                                                     g.data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    if (margins != nullptr) {
      io.margins   = g.data();
      io.n_margins = m;
    }
    range_search(res,
                 p,
                 idx,
                 raft::make_device_matrix_view<const Q, int64_t>(q.data(), m, dim),
                 raft::make_device_vector_view<const float, int64_t>(r.data(), m),
                 io,
                 out.row_offsets_view(),
                 out.indices_view(),
                 out.n_neighbors_view(),
                 sample_filter);
  };
  RAFT_EXPECTS(params.max_k >= 0, "max_k must not be negative");
  RAFT_EXPECTS(
    params.total_neighbors.extent(0) == 0 || params.total_neighbors.extent(0) == n_queries,
    "total_neighbors must hold one count per query, or be empty");
  RAFT_EXPECTS(params.query_status.extent(0) == 0 || params.query_status.extent(0) == n_queries,
               "query_status must hold one status per query, or be empty");
  rd::range_search_owning(
    res,
    n_queries,
    capacity,
    search,
    result,
    params.max_k,
    params.total_neighbors.extent(0) > 0 ? params.total_neighbors.data_handle() : nullptr,
    params.query_status.extent(0) > 0 ? params.query_status.data_handle() : nullptr,
    params.select == cuvs::neighbors::range_select::best,
    // a call over a subset gathers its queries, radii and margins (see `search`)
    static_cast<uint64_t>(dim) * sizeof(Q) + sizeof(float) +
      (margins != nullptr ? sizeof(float) : 0));
}

}  // namespace cuvs::neighbors::ivf_flat::detail::range
