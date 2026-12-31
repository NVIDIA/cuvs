/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Brute-force fp64 references and checks for the range-search tests of every index.

#include <cuvs/distance/distance.hpp>

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/memory_resource>

#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

namespace cuvs::neighbors::range_test {

using cuvs::distance::DistanceType;

template <typename T>
__host__ __device__ inline double to_double(T x)
{
  if constexpr (std::is_same_v<T, half>) {
    return static_cast<double>(__half2float(x));
  } else {
    return static_cast<double>(x);
  }
}

/** gamma_n = n u / (1 - n u), u = 2^-24: the bound of n fp32 roundings (Higham). */
__host__ __device__ inline double fp32_gamma(int64_t n)
{
  const double u = 0x1p-24;
  return double(n) * u / (1.0 - double(n) * u);
}

/**
 * fp64 distance of every (query, row) pair; one thread per pair. A zero-norm query or row has no
 * cosine: its CosineExpanded distance is NaN (never in range).
 *
 * `bound` (optional) receives, per pair, a bound on the error of the search's arithmetic:
 * - floating-point data (fp32 accumulation): L2Expanded gamma_{D+2} sum (x - q)^2, InnerProduct
 *   gamma_D sum |x q|, L2SqrtExpanded the matching bound on the square root, CosineExpanded
 *   2 gamma_{D+6} (sum |x q| <= |x| |q| and |cos| <= 1);
 * - integer data: 0 (exact decisions), CosineExpanded 1e-12 (evaluated in fp64).
 */
template <typename T>
RAFT_KERNEL pairwise_fp64(const T* __restrict__ x,
                          int64_t n,
                          const T* __restrict__ q,
                          int64_t n_queries,
                          int64_t dim,
                          DistanceType metric,
                          double* __restrict__ out,
                          double* __restrict__ bound)
{
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n * n_queries) { return; }
  const int64_t qi = i / n, xi = i % n;
  double ip = 0, l2 = 0, nx = 0, nq = 0, aip = 0;
  for (int64_t d = 0; d < dim; d++) {
    const double a = to_double(x[xi * dim + d]);
    const double b = to_double(q[qi * dim + d]);
    ip += a * b;
    aip += fabs(a * b);
    l2 += (a - b) * (a - b);
    nx += a * a;
    nq += b * b;
  }
  double r;
  switch (metric) {
    case DistanceType::InnerProduct: r = ip; break;
    case DistanceType::L2Expanded: r = l2; break;
    case DistanceType::L2SqrtExpanded: r = sqrt(l2); break;
    case DistanceType::CosineExpanded: {
      const double den = sqrt(nx) * sqrt(nq);
      r                = den > 0 ? 1.0 - ip / den : NAN;
      break;
    }
    default: r = NAN;
  }
  out[i] = r;
  if (bound != nullptr) {
    double e = 0;
    if constexpr (std::is_integral_v<T>) {
      e = metric == DistanceType::CosineExpanded ? 1e-12 : 0.0;
    } else {
      switch (metric) {
        case DistanceType::InnerProduct: e = fp32_gamma(dim) * aip; break;
        case DistanceType::L2Expanded: e = fp32_gamma(dim + 2) * l2; break;
        case DistanceType::L2SqrtExpanded: {
          const double t = fp32_gamma(dim + 2) * l2;
          e              = sqrt(l2 + t) - sqrt(fmax(l2 - t, 0.0)) + 0x1p-24 * sqrt(l2 + t);
          break;
        }
        case DistanceType::CosineExpanded: e = 2 * fp32_gamma(dim + 6); break;
        default: e = 0;
      }
    }
    bound[i] = e;
  }
}

/**
 * Host copy of the fp64 distances [n_queries, n] between device queries and a device dataset, and
 * optionally of the per-pair error bounds of the search (see pairwise_fp64).
 */
template <typename T>
auto brute_force_distances(raft::resources const& res,
                           const T* dataset,
                           int64_t n,
                           const T* queries,
                           int64_t n_queries,
                           int64_t dim,
                           DistanceType metric,
                           std::vector<double>* bounds = nullptr) -> std::vector<double>
{
  auto stream = raft::resource::get_cuda_stream(res);
  rmm::device_uvector<double> d(n * n_queries, stream);
  rmm::device_uvector<double> e(bounds != nullptr ? n * n_queries : 0, stream);
  if (n * n_queries > 0) {
    pairwise_fp64<T>
      <<<raft::div_rounding_up_safe<int64_t>(n * n_queries, 256), 256, 0, stream.get()>>>(
        dataset,
        n,
        queries,
        n_queries,
        dim,
        metric,
        d.data(),
        bounds != nullptr ? e.data() : nullptr);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  std::vector<double> h(n * n_queries);
  raft::update_host(h.data(), d.data(), h.size(), stream);
  if (bounds != nullptr) {
    bounds->resize(n * n_queries);
    raft::update_host(bounds->data(), e.data(), bounds->size(), stream);
  }
  raft::resource::sync_stream(res);
  return h;
}

inline bool similarity(DistanceType m) { return m == DistanceType::InnerProduct; }

/** `d` is at least as good as `r`. */
inline bool within(DistanceType m, double d, double r) { return similarity(m) ? d >= r : d <= r; }

/**
 * The answer of every query, with a tie band: `sure` pairs are within the radius by more than
 * `tol`, `maybe` pairs are within `tol` of it on either side and may be returned or not. With
 * `tol == 0` (exact arithmetic) there is no band: pairs exactly at the radius are `sure`.
 */
struct reference {
  std::vector<std::vector<std::pair<int64_t, double>>> sure, maybe;
  /** Per-pair error bounds of `sure` (same shape), when the reference was built with bounds. */
  std::vector<std::vector<double>> sure_tol;
  [[nodiscard]] int64_t total_sure() const
  {
    int64_t s = 0;
    for (auto& v : sure) {
      s += v.size();
    }
    return s;
  }
  [[nodiscard]] int64_t total_maybe() const
  {
    int64_t s = 0;
    for (auto& v : maybe) {
      s += v.size();
    }
    return s;
  }
};

/**
 * Builds the reference from fp64 distances [n_queries, n]. `keep[x]` (optional) excludes rows, as
 * a sample filter would. The tie band of a pair is `bounds[q * n + x]` (per-pair error bounds, see
 * brute_force_distances) if given, else `tol`.
 */
inline auto make_reference(const std::vector<double>& dist,
                           int64_t n,
                           int64_t n_queries,
                           DistanceType metric,
                           const std::vector<float>& radii,
                           double tol,
                           const std::vector<bool>* keep     = nullptr,
                           const std::vector<double>* bounds = nullptr) -> reference
{
  reference ref;
  ref.sure.resize(n_queries);
  ref.maybe.resize(n_queries);
  if (bounds != nullptr) { ref.sure_tol.resize(n_queries); }
  for (int64_t q = 0; q < n_queries; q++) {
    const double r = radii[radii.size() == 1 ? 0 : q];
    if (std::isnan(r)) { continue; }
    for (int64_t x = 0; x < n; x++) {
      if (keep != nullptr && !(*keep)[x]) { continue; }
      const double d = dist[q * n + x];
      const double t = bounds != nullptr ? (*bounds)[q * n + x] : tol;
      if (t > 0 && std::abs(d - r) <= t) {
        ref.maybe[q].emplace_back(x, d);
      } else if (within(metric, d, r)) {
        ref.sure[q].emplace_back(x, d);
        if (bounds != nullptr) { ref.sure_tol[q].push_back(t); }
      }
    }
  }
  return ref;
}

/** A host copy of a CSR answer. */
struct host_csr {
  std::vector<int64_t> offsets, indices;
  std::vector<float> distances;
  [[nodiscard]] int64_t n_rows() const { return int64_t(offsets.size()) - 1; }
};

inline auto to_host_csr(raft::resources const& res,
                        raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& m) -> host_csr
{
  auto stream = raft::resource::get_cuda_stream(res);
  auto st     = m.structure_view();
  host_csr h;
  h.offsets.resize(st.get_n_rows() + 1);
  raft::update_host(h.offsets.data(), st.get_indptr().data(), h.offsets.size(), stream);
  raft::resource::sync_stream(res);
  const int64_t nnz = h.offsets.back();
  h.indices.resize(nnz);
  h.distances.resize(nnz);
  if (nnz > 0) {
    raft::update_host(h.indices.data(), st.get_indices().data(), nnz, stream);
    raft::update_host(h.distances.data(), m.get_elements().data(), nnz, stream);
  }
  raft::resource::sync_stream(res);
  return h;
}

inline auto to_host_csr(raft::resources const& res,
                        const int64_t* offsets,
                        int64_t n_queries,
                        const int64_t* indices,
                        const float* distances) -> host_csr
{
  auto stream = raft::resource::get_cuda_stream(res);
  host_csr h;
  h.offsets.resize(n_queries + 1);
  raft::update_host(h.offsets.data(), offsets, n_queries + 1, stream);
  raft::resource::sync_stream(res);
  const int64_t nnz = h.offsets.back();
  h.indices.resize(nnz);
  h.distances.resize(nnz);
  if (nnz > 0) {
    raft::update_host(h.indices.data(), indices, nnz, stream);
    if (distances != nullptr) { raft::update_host(h.distances.data(), distances, nnz, stream); }
  }
  raft::resource::sync_stream(res);
  return h;
}

/** Recall and precision of an answer against a reference (tie band counts either way). */
struct quality {
  double min_recall = 1, mean_recall = 0, share_ge_99 = 0, pair_recall = 1, precision = 1;
  int64_t false_pairs = 0, missed_pairs = 0;
  int64_t sure_pairs = 0, maybe_pairs = 0;  ///< reference pairs outside / inside the tie band
};

/**
 * Checks the structure of an answer (rows sorted by strictly increasing index; the distance of
 * every returned `sure` pair within its per-pair bound plus the fp32 rounding, or, in a reference
 * without bounds, within `dist_tol` relative to max(1, |distance|)) and computes its quality.
 * `ids` maps reference rows to dataset indices (identity if empty).
 */
inline auto check_answer(const host_csr& got,
                         const reference& ref,
                         const std::vector<int64_t>& ids,
                         double dist_tol) -> quality
{
  quality qy;
  const int64_t nq = got.n_rows();
  EXPECT_EQ(nq, int64_t(ref.sure.size()));
  int64_t sure_total = 0, sure_found = 0, returned = 0;
  int64_t share = 0;
  double sum    = 0;
  for (int64_t q = 0; q < nq; q++) {
    std::vector<std::pair<int64_t, double>> sure, maybe;
    std::vector<double> sure_tol;  // distance bound of each entry of `sure`, in the same order
    {
      std::vector<std::tuple<int64_t, double, double>> entries;
      for (size_t k = 0; k < ref.sure[q].size(); k++) {
        auto [x, d] = ref.sure[q][k];
        entries.emplace_back(
          ids.empty() ? x : ids[x], d, ref.sure_tol.empty() ? -1.0 : ref.sure_tol[q][k]);
      }
      std::sort(entries.begin(), entries.end());
      for (auto& [x, d, t] : entries) {
        sure.emplace_back(x, d);
        if (!ref.sure_tol.empty()) { sure_tol.push_back(t); }
      }
    }
    for (auto [x, d] : ref.maybe[q]) {
      maybe.emplace_back(ids.empty() ? x : ids[x], d);
    }
    std::sort(maybe.begin(), maybe.end());
    qy.sure_pairs += int64_t(sure.size());
    qy.maybe_pairs += int64_t(maybe.size());
    int64_t found = 0;
    for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
      const int64_t id = got.indices[i];
      if (i > got.offsets[q]) {
        EXPECT_LT(got.indices[i - 1], id) << "row " << q << " is not sorted by index";
      }
      auto it = std::lower_bound(
        sure.begin(), sure.end(), std::make_pair(id, -std::numeric_limits<double>::infinity()));
      if (it != sure.end() && it->first == id) {
        found++;
        if (!got.distances.empty()) {
          // the search's error bound, plus the rounding of the stored fp32 distance
          const double tol =
            sure_tol.empty() ? dist_tol * std::max(1.0, std::abs(it->second))
                             : sure_tol[it - sure.begin()] + 0x1p-23 * std::abs(it->second) + 1e-30;
          EXPECT_NEAR(got.distances[i], it->second, tol) << "query " << q << " index " << id;
        }
        continue;
      }
      auto jt = std::lower_bound(
        maybe.begin(), maybe.end(), std::make_pair(id, -std::numeric_limits<double>::infinity()));
      if (jt == maybe.end() || jt->first != id) { qy.false_pairs++; }
    }
    returned += got.offsets[q + 1] - got.offsets[q];
    sure_total += sure.size();
    sure_found += found;
    qy.missed_pairs += int64_t(sure.size()) - found;
    const double r = sure.empty() ? 1.0 : double(found) / double(sure.size());
    qy.min_recall  = std::min(qy.min_recall, r);
    sum += r;
    share += r >= 0.99 ? 1 : 0;
  }
  qy.mean_recall = nq > 0 ? sum / nq : 1;
  qy.share_ge_99 = nq > 0 ? double(share) / nq : 1;
  qy.pair_recall = sure_total > 0 ? double(sure_found) / sure_total : 1;
  qy.precision   = returned > 0 ? 1.0 - double(qy.false_pairs) / returned : 1;
  return qy;
}

/** Expects two CSR answers to be identical (offsets, indices and distance bits). */
inline void expect_identical(const host_csr& a, const host_csr& b)
{
  ASSERT_EQ(a.offsets, b.offsets);
  ASSERT_EQ(a.indices, b.indices);
  ASSERT_EQ(a.distances.size(), b.distances.size());
  for (size_t i = 0; i < a.distances.size(); i++) {
    ASSERT_EQ(std::memcmp(&a.distances[i], &b.distances[i], sizeof(float)), 0) << "pair " << i;
  }
}

/**
 * Per query, the radius that admits about `k` neighbors: the k-th best fp64 distance (or the worst
 * one if the query has fewer rows).
 */
inline auto kth_radii(const std::vector<double>& dist,
                      int64_t n,
                      int64_t n_queries,
                      DistanceType metric,
                      int64_t k) -> std::vector<float>
{
  std::vector<float> r(n_queries);
  std::vector<double> row(n);
  for (int64_t q = 0; q < n_queries; q++) {
    std::copy(dist.begin() + q * n, dist.begin() + (q + 1) * n, row.begin());
    const int64_t kk = std::clamp<int64_t>(k, 1, n) - 1;
    if (similarity(metric)) {
      std::nth_element(row.begin(), row.begin() + kk, row.end(), std::greater<double>());
    } else {
      std::nth_element(row.begin(), row.begin() + kk, row.end());
    }
    r[q] = static_cast<float>(row[kk]);
  }
  return r;
}

/**
 * The rank of a returned distance in the best-first order of `range_select::best`: its float order
 * (numerical, -0 before +0), complemented for a similarity (the largest first).
 */
inline auto best_rank(float d, DistanceType metric) -> uint32_t
{
  uint32_t b;
  std::memcpy(&b, &d, sizeof(b));
  const uint32_t o = (b & 0x80000000u) != 0 ? ~b : b | 0x80000000u;
  return similarity(metric) ? ~o : o;
}

/**
 * An answer ranked as `range_select::best` returns it: every row of `full` sorted from the best
 * pair (by best_rank, then by index) and cut to its first `k` pairs (0: whole rows).
 */
inline auto best_rows(const host_csr& full, int64_t k, DistanceType metric) -> host_csr
{
  host_csr out;
  out.offsets.push_back(0);
  for (int64_t q = 0; q < full.n_rows(); q++) {
    std::vector<std::tuple<uint32_t, int64_t, float>> row;
    for (int64_t i = full.offsets[q]; i < full.offsets[q + 1]; i++) {
      row.emplace_back(best_rank(full.distances[i], metric), full.indices[i], full.distances[i]);
    }
    std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) {
      return std::get<0>(a) != std::get<0>(b) ? std::get<0>(a) < std::get<0>(b)
                                              : std::get<1>(a) < std::get<1>(b);
    });
    const auto len = k > 0 ? std::min<int64_t>(k, int64_t(row.size())) : int64_t(row.size());
    for (int64_t i = 0; i < len; i++) {
      out.indices.push_back(std::get<1>(row[i]));
      out.distances.push_back(std::get<2>(row[i]));
    }
    out.offsets.push_back(int64_t(out.indices.size()));
  }
  return out;
}

/**
 * Checks the rows of a `range_select::best` search against the brute-force top-k of the answer:
 * every row holds min(count, k) pairs (`counts`: the search's counts; k = 0: every pair), sorted
 * from the best (as returned); every pair is within the radius up to its error bound, with its
 * distance within that bound of the fp64 one; and no pair surely in range is left out of a row
 * while it is better, by more than both error bounds, than a pair in it (a row of fewer than k
 * pairs must hold every such pair). `dist` and `bounds` are the fp64 distances and per-pair error
 * bounds [n_queries, n] (see brute_force_distances); the dataset indices are the rows. Returns the
 * number of pairs left out that way (0 for an exact search).
 */
inline auto check_best(const host_csr& got,
                       const std::vector<int64_t>& counts,
                       int64_t k,
                       const std::vector<double>& dist,
                       const std::vector<double>& bounds,
                       int64_t n,
                       DistanceType metric,
                       const std::vector<float>& radii) -> int64_t
{
  const bool sim  = similarity(metric);
  int64_t missing = 0;
  std::vector<char> in_row(n);
  for (int64_t q = 0; q < got.n_rows(); q++) {
    const double r    = radii[radii.size() == 1 ? 0 : q];
    const int64_t len = got.offsets[q + 1] - got.offsets[q];
    const bool capped = k > 0 && counts[q] > k;
    auto tol          = [&](int64_t x) {
      return bounds[q * n + x] + 0x1p-23 * std::abs(dist[q * n + x]) + 1e-30;
    };
    EXPECT_EQ(len, capped ? k : counts[q]) << "query " << q;
    std::fill(in_row.begin(), in_row.end(), 0);
    // the worst returned pair, as good as its error bound allows
    double worst =
      sim ? std::numeric_limits<double>::infinity() : -std::numeric_limits<double>::infinity();
    for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
      const int64_t x = got.indices[i];
      if (x < 0 || x >= n) {
        ADD_FAILURE() << "query " << q << " index " << x << " is not a row";
        continue;
      }
      in_row[x]      = 1;
      const double d = dist[q * n + x], t = tol(x);
      EXPECT_TRUE(within(metric, d, r) || std::abs(d - r) <= t)
        << "query " << q << " index " << x << " is out of range";
      if (!got.distances.empty()) {
        EXPECT_NEAR(got.distances[i], d, t) << "query " << q << " index " << x;
        if (i > got.offsets[q]) {
          const uint32_t a = best_rank(got.distances[i - 1], metric);
          const uint32_t b = best_rank(got.distances[i], metric);
          EXPECT_TRUE(a < b || (a == b && got.indices[i - 1] < x))
            << "row " << q << " is not sorted from the best at " << i - got.offsets[q];
        }
      }
      worst = sim ? std::min(worst, d + t) : std::max(worst, d - t);
    }
    for (int64_t x = 0; x < n; x++) {
      if (in_row[x] != 0) { continue; }
      const double d = dist[q * n + x], t = tol(x);
      if (!within(metric, d, r) || std::abs(d - r) <= t) { continue; }  // not surely in range
      if (!capped || (sim ? d - t > worst : d + t < worst)) { missing++; }
    }
  }
  return missing;
}

/**
 * Runs `run(res)` on resources whose workspace (limited to `workspace_limit` bytes) and current
 * device resource count their bytes. Returns their peaks: {device peak, workspace peak}.
 */
template <typename Run>
auto peak_memory(Run&& run, size_t workspace_limit) -> std::pair<int64_t, int64_t>
{
  rmm::mr::cuda_memory_resource upstream;
  rmm::mr::statistics_resource_adaptor workspace{upstream};
  rmm::mr::statistics_resource_adaptor device{rmm::mr::get_current_device_resource_ref()};
  struct restore {
    cuda::mr::any_device_resource prev;
    ~restore() { rmm::mr::set_current_device_resource(prev); }
  } guard{rmm::mr::set_current_device_resource(
    cuda::mr::any_device_resource{cuda::mr::device_resource_ref{device}})};
  {
    raft::resources res;
    raft::resource::set_workspace_resource(
      res,
      cuda::mr::any_device_resource{cuda::mr::device_resource_ref{workspace}},
      workspace_limit);
    run(res);
    raft::resource::sync_stream(res);
  }
  return {device.get_bytes_counter().peak, workspace.get_bytes_counter().peak};
}

}  // namespace cuvs::neighbors::range_test
