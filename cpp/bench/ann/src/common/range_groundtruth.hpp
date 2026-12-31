/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuvs::bench {

namespace detail {
/** Decode an IEEE fp16 value (bit pattern) to float, on any host. */
inline auto half_bits_to_float(uint16_t h) -> float
{
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp        = (h >> 10) & 0x1fu;
  uint32_t mant       = h & 0x3ffu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {  // subnormal: renormalize
      exp = 127 - 15 + 1;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        exp--;
      }
      bits = sign | (exp << 23) | ((mant & 0x3ffu) << 13);
    }
  } else if (exp == 0x1f) {
    bits = sign | 0x7f800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

inline auto ends_with(const std::string& s, const std::string& suffix) -> bool
{
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

}  // namespace detail

/**
 * Read a query file of the benchmark binary format (8-byte uint32 or 16-byte uint64 header,
 * detected from the file size) and convert it to `QT`. The element type of the file is implied by
 * its extension.
 */
template <typename QT>
auto read_range_queries(const std::string& file, size_t& n_rows, size_t& n_cols) -> std::vector<QT>
{
  size_t itemsize = 4;
  bool is_half    = false;
  if (detail::ends_with(file, "f16bin") || detail::ends_with(file, "hbin")) {
    itemsize = 2;
    is_half  = true;
  } else if (detail::ends_with(file, "u8bin") || detail::ends_with(file, "i8bin")) {
    itemsize = 1;
  }
  std::ifstream f(file, std::ios::binary | std::ios::ate);
  if (!f) { throw std::runtime_error("cannot open query file '" + file + "'"); }
  const uint64_t size = static_cast<uint64_t>(f.tellg());
  f.seekg(0);
  uint32_t h32[2] = {0, 0};
  f.read(reinterpret_cast<char*>(h32), sizeof(h32));
  uint64_t header = 8;
  uint64_t rows = h32[0], cols = h32[1];
  if (size != 8 + rows * cols * itemsize) {
    f.seekg(0);
    uint64_t h64[2] = {0, 0};
    f.read(reinterpret_cast<char*>(h64), sizeof(h64));
    rows   = h64[0];
    cols   = h64[1];
    header = 16;
    if (!f || size != 16 + rows * cols * itemsize) {
      throw std::runtime_error("query file '" + file + "': the size matches no header layout");
    }
  }
  f.seekg(static_cast<std::streamoff>(header));
  n_rows = rows;
  n_cols = cols;
  std::vector<QT> out(rows * cols);
  if (is_half) {
    std::vector<uint16_t> raw(rows * cols);
    f.read(reinterpret_cast<char*>(raw.data()), raw.size() * 2);
    if constexpr (std::is_same_v<QT, float>) {
      for (size_t i = 0; i < raw.size(); i++) {
        out[i] = detail::half_bits_to_float(raw[i]);
      }
    } else {
      throw std::runtime_error("query file '" + file + "': fp16 queries need a float query type");
    }
  } else {
    if (sizeof(QT) != itemsize) {
      throw std::runtime_error("query file '" + file + "' does not match the dataset type");
    }
    f.read(reinterpret_cast<char*>(out.data()), out.size() * sizeof(QT));
  }
  if (!f) { throw std::runtime_error("query file '" + file + "': short read"); }
  return out;
}

/** A range ground truth as a CSR matrix (see `range_groundtruth` for the file format). */
struct range_csr {
  std::vector<int64_t> offsets;
  std::vector<int64_t> ids;
  std::vector<float> distances;
};

namespace detail {
template <typename SizeT>
void read_range_layout(std::ifstream& f, range_csr& out)
{
  SizeT header[2];
  f.read(reinterpret_cast<char*>(header), sizeof(header));
  const uint64_t nq    = static_cast<uint64_t>(header[0]);
  const uint64_t total = static_cast<uint64_t>(header[1]);
  std::vector<SizeT> counts(nq);
  f.read(reinterpret_cast<char*>(counts.data()), nq * sizeof(SizeT));
  std::vector<SizeT> ids(total);
  f.read(reinterpret_cast<char*>(ids.data()), total * sizeof(SizeT));
  out.distances.resize(total);
  f.read(reinterpret_cast<char*>(out.distances.data()), total * sizeof(float));
  if (!f) { throw std::runtime_error("range ground truth: short read"); }
  out.offsets.assign(nq + 1, 0);
  for (uint64_t q = 0; q < nq; q++) {
    out.offsets[q + 1] = out.offsets[q] + static_cast<int64_t>(counts[q]);
  }
  if (static_cast<uint64_t>(out.offsets[nq]) != total) {
    throw std::runtime_error("range ground truth: the counts do not add up to the total");
  }
  out.ids.assign(ids.begin(), ids.end());
}
}  // namespace detail

/**
 * Read a range ground-truth file, in the 32-bit or 64-bit layout (detected from the file size).
 * The ids of a row are returned in file order.
 */
inline auto read_range_csr(const std::string& file) -> range_csr
{
  std::ifstream f(file, std::ios::binary | std::ios::ate);
  if (!f) { throw std::runtime_error("cannot open range ground truth file '" + file + "'"); }
  const uint64_t size = static_cast<uint64_t>(f.tellg());
  f.seekg(0);
  int32_t h32[2] = {0, 0};
  f.read(reinterpret_cast<char*>(h32), sizeof(h32));
  f.seekg(0);
  range_csr out;
  if (h32[0] >= 0 && h32[1] >= 0 && size == 8 + 4 * uint64_t(h32[0]) + 8 * uint64_t(h32[1])) {
    detail::read_range_layout<int32_t>(f, out);
    return out;
  }
  if (size >= 16) {
    int64_t h64[2] = {0, 0};
    f.read(reinterpret_cast<char*>(h64), sizeof(h64));
    f.seekg(0);
    if (h64[0] >= 0 && h64[1] >= 0 && size == 16 + 8 * uint64_t(h64[0]) + 12 * uint64_t(h64[1])) {
      detail::read_range_layout<int64_t>(f, out);
      return out;
    }
  }
  throw std::runtime_error("range ground truth file '" + file +
                           "': the size matches neither the 32-bit nor the 64-bit layout");
}

/**
 * Ground truth of a range search: for every query, the dataset rows within (or near) its radius,
 * as a CSR matrix sorted by row id within each query.
 *
 * File format: the big-ann-benchmarks range result layout (as used for the SSNPP range track),
 * all little-endian:
 *
 *     int32 n_queries, int32 total, int32 counts[n_queries], int32 ids[total], float32 dist[total]
 *
 * plus a 64-bit extension for answers or datasets past INT32_MAX:
 *
 *     int64 n_queries, int64 total, int64 counts[n_queries], int64 ids[total], float32 dist[total]
 *
 * The layout is detected from the file size, as for the `.fbin` headers: a file is read with the
 * layout whose size equation balances. `dist` holds the distance of the dataset's metric, in the
 * same convention as the search output: the inner product for `inner_product`, the squared
 * distance for `euclidean`. A ground-truth file for a radius must hold every pair whose distance
 * is within the radius widened by the dataset's tie tolerance, so that tie-tolerant metrics can be
 * computed exactly. The ids of a row may come in any order; they are sorted on load.
 */
class range_groundtruth {
 public:
  range_groundtruth(const std::string& file,
                    bool larger_is_better,
                    double tie_tolerance,
                    std::optional<float> radius,
                    const std::optional<std::string>& radii_file,
                    double eta = 0.0)
    : larger_is_better_{larger_is_better},
      tie_tolerance_{tie_tolerance},
      widening_{std::max(tie_tolerance, eta)}
  {
    read(file);
    if (radii_file.has_value()) {
      read_radii(*radii_file);
    } else if (radius.has_value()) {
      radii_.assign(n_queries(), *radius);
    } else {
      throw std::runtime_error("range ground truth '" + file +
                               "': neither a radius nor a radii file is given");
    }
    sort_rows();
  }

  [[nodiscard]] auto n_queries() const -> size_t { return offsets_.size() - 1; }
  /** How far past the radius the stored pairs reach: max(tie tolerance, the file's eta). */
  [[nodiscard]] auto widening() const -> double { return widening_; }
  /** The radius of each query (float, as passed to the search). */
  [[nodiscard]] auto radii() const -> const std::vector<float>& { return radii_; }

  /** Number of ground-truth pairs stored for query `q` (within the radius widened by the tie
   * tolerance). */
  [[nodiscard]] auto n_stored(size_t q) const -> size_t
  {
    return static_cast<size_t>(offsets_[q + 1] - offsets_[q]);
  }

  /** Number of true neighbors of query `q` (pairs strictly within the float radius). */
  [[nodiscard]] auto n_true(size_t q) const -> size_t
  {
    size_t c = 0;
    for (auto e = offsets_[q]; e < offsets_[q + 1]; e++) {
      if (within(dist_[e], radii_[q], 0.0)) { c++; }
    }
    return c;
  }

  /** Per-query counts used by the range metrics. */
  struct query_counts {
    size_t returned   = 0;  // pairs returned by the search
    size_t n_true     = 0;  // ground-truth pairs within the radius
    size_t n_hard     = 0;  // ground-truth pairs within the radius tightened by the tie tolerance
    size_t tp         = 0;  // returned pairs within the radius
    size_t tp_hard    = 0;  // returned pairs within the tightened radius
    size_t in_relaxed = 0;  // returned pairs within the radius widened by the tie tolerance
    size_t n_relaxed  = 0;  // ground-truth pairs within the widened radius (those stored)
  };

  /**
   * Compare the answer of query `q` with its ground truth.
   *
   * @param q query index in the ground truth
   * @param ids returned dataset ids (any order, no duplicates)
   * @param n number of returned ids
   */
  [[nodiscard]] auto compare(size_t q, const int64_t* ids, size_t n) const -> query_counts
  {
    return compare(q, ids, n, tie_tolerance_);
  }
  /**
   * As above, with the tolerance `tol` (at most `widening()`) in place of the tie tolerance. The
   * pairs are classified by their stored float32 distances, so the counts are exact up to the
   * float32 rounding of a distance within an ulp of a bound (unless the file's writer kept each
   * stored distance on its float64 side of every bound).
   */
  [[nodiscard]] auto compare(size_t q, const int64_t* ids, size_t n, double tol) const
    -> query_counts
  {
    query_counts c;
    c.returned       = n;
    const auto begin = offsets_[q];
    const auto end   = offsets_[q + 1];
    const float r    = radii_[q];
    for (auto e = begin; e < end; e++) {
      if (within(dist_[e], r, 0.0)) { c.n_true++; }
      if (within(dist_[e], r, -tol)) { c.n_hard++; }
      if (within(dist_[e], r, tol)) { c.n_relaxed++; }
    }
    const auto* first = ids_.data() + begin;
    const auto* last  = ids_.data() + end;
    for (size_t i = 0; i < n; i++) {
      const auto* it = std::lower_bound(first, last, ids[i]);
      if (it == last || *it != ids[i]) { continue; }
      const float d = dist_[it - ids_.data()];
      if (within(d, r, 0.0)) { c.tp++; }
      if (within(d, r, -tol)) { c.tp_hard++; }
      if (within(d, r, tol)) { c.in_relaxed++; }
    }
    return c;
  }

  /**
   * The `k`-th best distance of every query's stored pairs (those within the radius widened by the
   * tie tolerance), NaN for a query with at most `k` of them. Computed once per `k`.
   */
  [[nodiscard]] auto kth_best(size_t k) const -> const std::vector<float>&
  {
    std::lock_guard<std::mutex> guard(kth_mutex_);
    if (auto it = kth_.find(k); it != kth_.end()) { return it->second; }
    std::vector<float> out(n_queries(), std::numeric_limits<float>::quiet_NaN());
    std::vector<float> d;
    const bool lib = larger_is_better_;
    for (size_t q = 0; q < n_queries() && k > 0; q++) {
      d.clear();
      for (auto e = offsets_[q]; e < offsets_[q + 1]; e++) {
        if (within(dist_[e], radii_[q], tie_tolerance_)) { d.push_back(dist_[e]); }
      }
      if (d.size() <= k) { continue; }
      std::nth_element(d.begin(), d.begin() + (k - 1), d.end(), [lib](float a, float b) {
        return lib ? a > b : a < b;
      });
      out[q] = d[k - 1];
    }
    return kth_.emplace(k, std::move(out)).first->second;
  }

  /**
   * Quality of a best-`k` answer of query `q` (the `k` nearest pairs within the radius): a query
   * with at most `k` stored pairs must return its full answer and is scored as without a cap; any
   * other query is scored |returned pairs within the widened radius and at least as near as its
   * `k`-th best pair widened by the tie tolerance| / min(k, pairs within the tightened radius), at
   * most 1. `kth` is `kth_best(k)`. Returns the numerator and the denominator.
   */
  [[nodiscard]] auto compare_best(size_t q,
                                  const int64_t* ids,
                                  size_t n,
                                  size_t k,
                                  const std::vector<float>& kth) const -> std::pair<size_t, size_t>
  {
    const auto c = compare(q, ids, n);
    if (c.n_relaxed <= k) { return {c.tp_hard, c.n_hard}; }
    const double bound = static_cast<double>(kth[q]);
    const double tol   = tie_tolerance_;
    const float r      = radii_[q];
    const auto* first  = ids_.data() + offsets_[q];
    const auto* last   = ids_.data() + offsets_[q + 1];
    size_t good        = 0;
    for (size_t i = 0; i < n; i++) {
      const auto* it = std::lower_bound(first, last, ids[i]);
      if (it == last || *it != ids[i]) { continue; }
      const double d = static_cast<double>(dist_[it - ids_.data()]);
      if (!within(static_cast<float>(d), r, tol)) { continue; }
      if (larger_is_better_ ? d >= bound - tol : d <= bound + tol) { good++; }
    }
    const size_t den = std::min(k, c.n_hard);
    return {std::min(good, den), den};
  }

 private:
  /** Whether distance `d` is within radius `r` widened by `slack` (negative: tightened). */
  [[nodiscard]] auto within(float d, float r, double slack) const -> bool
  {
    const double dd = static_cast<double>(d);
    const double rr = static_cast<double>(r);
    if (std::isnan(rr) || std::isnan(dd)) { return false; }
    return larger_is_better_ ? dd >= rr - slack : dd <= rr + slack;
  }

  void read(const std::string& file)
  {
    auto csr = read_range_csr(file);
    offsets_ = std::move(csr.offsets);
    ids_     = std::move(csr.ids);
    dist_    = std::move(csr.distances);
  }

  void read_radii(const std::string& file)
  {
    // A float32 `.fbin` of shape [n_queries, 1] (8-byte uint32 header).
    std::ifstream f(file, std::ios::binary);
    if (!f) { throw std::runtime_error("cannot open radii file '" + file + "'"); }
    uint32_t h[2];
    f.read(reinterpret_cast<char*>(h), sizeof(h));
    if (!f || h[1] != 1 || h[0] != n_queries()) {
      throw std::runtime_error("radii file '" + file + "' must be a [n_queries, 1] float32 .fbin");
    }
    radii_.resize(h[0]);
    f.read(reinterpret_cast<char*>(radii_.data()), h[0] * sizeof(float));
    if (!f) { throw std::runtime_error("radii file '" + file + "': short read"); }
  }

  void sort_rows()
  {
    std::vector<int64_t> perm;
    std::vector<int64_t> ids_tmp;
    std::vector<float> dist_tmp;
    for (size_t q = 0; q < n_queries(); q++) {
      const auto b = offsets_[q];
      const auto e = offsets_[q + 1];
      if (std::is_sorted(ids_.begin() + b, ids_.begin() + e)) { continue; }
      perm.resize(e - b);
      std::iota(perm.begin(), perm.end(), int64_t{0});
      std::sort(
        perm.begin(), perm.end(), [&](int64_t x, int64_t y) { return ids_[b + x] < ids_[b + y]; });
      ids_tmp.resize(e - b);
      dist_tmp.resize(e - b);
      for (int64_t i = 0; i < e - b; i++) {
        ids_tmp[i]  = ids_[b + perm[i]];
        dist_tmp[i] = dist_[b + perm[i]];
      }
      std::copy(ids_tmp.begin(), ids_tmp.end(), ids_.begin() + b);
      std::copy(dist_tmp.begin(), dist_tmp.end(), dist_.begin() + b);
    }
  }

  bool larger_is_better_;
  double tie_tolerance_;
  double widening_;
  std::vector<int64_t> offsets_;
  std::vector<int64_t> ids_;
  std::vector<float> dist_;
  std::vector<float> radii_;
  mutable std::mutex kth_mutex_;
  mutable std::map<size_t, std::vector<float>> kth_;
};

/** Range metrics accumulated over queries. */
struct range_metrics {
  size_t n_queries       = 0;
  size_t returned        = 0;
  size_t n_true          = 0;
  size_t n_hard          = 0;
  size_t tp              = 0;
  size_t tp_hard         = 0;
  size_t in_relaxed      = 0;
  size_t answer_max      = 0;
  size_t queries_ge_0_99 = 0;
  std::vector<double> recall;  // tie-tolerant recall of every query

  void add(const range_groundtruth::query_counts& c)
  {
    n_queries++;
    returned += c.returned;
    n_true += c.n_true;
    n_hard += c.n_hard;
    tp += c.tp;
    tp_hard += c.tp_hard;
    in_relaxed += c.in_relaxed;
    answer_max = std::max(answer_max, c.n_true);
    // A query with nothing to find counts as recall 1.
    const double r = c.n_hard > 0 ? double(c.tp_hard) / double(c.n_hard) : 1.0;
    recall.push_back(r);
    if (r >= 0.99 - 1e-12) { queries_ge_0_99++; }
  }

  /** Tie-tolerant pair recall: found must-find pairs over all must-find pairs. */
  [[nodiscard]] auto pair_recall() const -> double
  {
    return n_hard > 0 ? double(tp_hard) / double(n_hard) : 1.0;
  }
  [[nodiscard]] auto pair_recall_strict() const -> double
  {
    return n_true > 0 ? double(tp) / double(n_true) : 1.0;
  }
  [[nodiscard]] auto recall_mean() const -> double
  {
    return recall.empty() ? 1.0
                          : std::accumulate(recall.begin(), recall.end(), 0.0) / recall.size();
  }
  /** The q-quantile (lower) of the per-query tie-tolerant recall. */
  [[nodiscard]] auto recall_quantile(double q) const -> double
  {
    if (recall.empty()) { return 1.0; }
    auto r       = recall;
    const auto k = static_cast<size_t>(std::floor(q * static_cast<double>(r.size() - 1) + 1e-9));
    std::nth_element(r.begin(), r.begin() + k, r.end());
    return r[k];
  }
  [[nodiscard]] auto share_ge_0_99() const -> double
  {
    return n_queries > 0 ? double(queries_ge_0_99) / double(n_queries) : 1.0;
  }
  /** Tie-tolerant precision: returned pairs within the widened radius over returned pairs. */
  [[nodiscard]] auto precision() const -> double
  {
    return returned > 0 ? double(in_relaxed) / double(returned) : 1.0;
  }
  [[nodiscard]] auto precision_strict() const -> double
  {
    return returned > 0 ? double(tp) / double(returned) : 1.0;
  }
};

/**
 * Quality of a capped answer (at most `k` pairs per query: a result cap `max_k`, or the top-k path
 * at `topk = k`), against the full answer. A query whose stored ground truth (the pairs within the
 * radius widened by the tie tolerance) has at most `k` pairs must return its full answer, and is
 * scored as without a cap (tie-tolerant recall). Any other query may return any `k` of its pairs:
 * its recall is min(returned pairs within the widened radius, d) / d, with d = min(k, pairs within
 * the tightened radius), i.e. |returned ∩ truth| / min(k, |truth|) with the tie tolerance.
 */
struct capped_metrics {
  size_t n_queries       = 0;
  size_t found           = 0;  // the numerators, summed
  size_t wanted          = 0;  // the denominators, summed
  size_t queries_ge_0_99 = 0;
  double recall_sum      = 0;

  void add(const range_groundtruth::query_counts& c, size_t k)
  {
    size_t num = 0, den = 0;
    if (c.n_relaxed <= k) {
      num = c.tp_hard;
      den = c.n_hard;
    } else {
      den = std::min(k, c.n_hard);
      num = std::min(c.in_relaxed, den);
    }
    add(num, den);
  }
  /** One query's numerator and denominator (for example `compare_best`'s). */
  void add(size_t num, size_t den)
  {
    n_queries++;
    found += num;
    wanted += den;
    const double r = den > 0 ? double(num) / double(den) : 1.0;
    recall_sum += r;
    if (r >= 0.99 - 1e-12) { queries_ge_0_99++; }
  }
  [[nodiscard]] auto recall() const -> double
  {
    return wanted > 0 ? double(found) / double(wanted) : 1.0;
  }
  [[nodiscard]] auto recall_mean() const -> double
  {
    return n_queries > 0 ? recall_sum / double(n_queries) : 1.0;
  }
  [[nodiscard]] auto share_ge_0_99() const -> double
  {
    return n_queries > 0 ? double(queries_ge_0_99) / double(n_queries) : 1.0;
  }
};

}  // namespace cuvs::bench
