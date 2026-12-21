/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Unit tests of the building blocks shared by the IVF range searches.

#include "../../../src/neighbors/detail/range/owning.cuh"
#include "../../../src/neighbors/detail/range/pair_sink.cuh"
#include "../../../src/neighbors/detail/range/probe_plan.cuh"
#include "../../../src/neighbors/detail/range/range_common.cuh"

#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/error.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda/memory_resource>
#include <cuda/stream_ref>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace cuvs::neighbors::detail::range {

using cuvs::distance::DistanceType;

namespace {

template <typename T>
auto to_device(raft::resources const& res, const std::vector<T>& h) -> rmm::device_uvector<T>
{
  auto stream = raft::resource::get_cuda_stream(res);
  rmm::device_uvector<T> d(h.size(), stream);
  raft::update_device(d.data(), h.data(), h.size(), stream);
  return d;
}

template <typename T>
auto to_host(raft::resources const& res, const T* d, size_t n) -> std::vector<T>
{
  std::vector<T> h(n);
  raft::update_host(h.data(), d, n, raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  return h;
}

auto random_floats(size_t n, uint64_t seed, float lo = -1.f, float hi = 1.f) -> std::vector<float>
{
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<float> u(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) {
    x = u(rng);
  }
  return v;
}

RAFT_KERNEL push_pairs(pair_sink_view sink,
                       const uint32_t* queries,
                       const int64_t* indices,
                       const float* distances,
                       int64_t n,
                       bool warp_push)
{
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (warp_push) {
    // push_warp takes whole warps, for lane 0's query (the pairs are sorted by query); a lane of
    // another query pushes alone
    const bool pred = i < n;
    const uint32_t q =
      __shfl_sync(0xffffffffu, pred ? queries[i] : 0u, 0);  // lane 0's query for the warp
    const bool same = pred && queries[i] == q;
    sink.push_warp(q, same, same ? indices[i] : 0, same ? distances[i] : 0.f);
    if (pred && !same) { sink.push(queries[i], indices[i], distances[i]); }
  } else if (i < n) {
    sink.push(queries[i], indices[i], distances[i]);
  }
}

/** Every unit of a plan decoded on the device (one warp per unit). */
RAFT_KERNEL decode_units(
  plan_units_view v, int64_t n, int32_t* lists, int32_t* row0s, int32_t* query0s, int64_t* count)
{
  const int64_t u = (int64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  if (u == 0 && threadIdx.x == 0) { *count = plan_unit_count(v); }
  if (u >= n) { return; }  // whole warps
  const auto un = plan_unit_at(v, u);
  if (threadIdx.x % 32 == 0) {
    lists[u]   = un.list;
    row0s[u]   = static_cast<int32_t>(un.row0);
    query0s[u] = un.query0;
  }
}

RAFT_KERNEL mark_incomplete(pair_sink_view sink,
                            const uint32_t* queries,
                            const int64_t* needs,
                            int64_t n)
{
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    // a smaller need marked after a larger one does not lower it
    sink.mark_incomplete(queries[i], 1);
    sink.mark_incomplete(queries[i], static_cast<unsigned long long>(needs[i]));
    sink.mark_incomplete(queries[i], 2);
  }
}

RAFT_KERNEL mark_stopped(pair_sink_view sink, const uint32_t* queries, int64_t n)
{
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) { sink.mark_stopped(queries[i]); }
}

/** Counts pairs that are not staged (as a pruning before the exact level counts those it drops). */
RAFT_KERNEL count_pruned(pair_sink_view sink,
                         const uint32_t* queries,
                         const int64_t* counts,
                         int64_t n)
{
  const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    atomicAdd(sink.query_counts + queries[i], static_cast<unsigned long long>(counts[i]));
  }
}

/**
 * A cap for fill_and_finalize: max_k, lower-bound counts, the stopped queries, the totals, and the
 * best pairs instead of any (`best`, with `sim` for a similarity).
 */
struct cap_case {
  uint64_t max_k          = 0;
  bool lower_bound_totals = false;
  std::set<int64_t> stopped;
  int64_t* totals = nullptr;  ///< [subset.size()] on the device, or null
  bool best       = false;
  bool sim        = false;
  /** With `best`: [subset.size()] the query bounds on the device, in and out, or null. */
  unsigned long long* bounds = nullptr;
  /** Per query: pairs counted but not staged, as a pruning before the exact level drops them. */
  std::map<int64_t, int64_t> pruned;
};

/** The rank of a distance in the best-first order (as the finalization ranks them). */
auto host_rank(float f, bool sim) -> uint32_t
{
  uint32_t b;
  std::memcpy(&b, &f, 4);
  const uint32_t o = (b & 0x80000000u) != 0 ? ~b : b | 0x80000000u;
  return sim ? ~o : o;
}

/** A row in the best-first order: by rank, then by index. */
auto best_first(std::vector<std::pair<int64_t, float>> row, bool sim)
  -> std::vector<std::pair<int64_t, float>>
{
  std::sort(row.begin(), row.end(), [sim](const auto& a, const auto& b) {
    const uint32_t ra = host_rank(a.second, sim), rb = host_rank(b.second, sim);
    return ra != rb ? ra < rb : a.first < b.first;
  });
  return row;
}

/** A reference answer: per query, the (index, distance) pairs. */
using answer_t = std::vector<std::vector<std::pair<int64_t, float>>>;

auto random_answer(int64_t n_queries, uint64_t seed, int max_per_query) -> answer_t
{
  std::mt19937_64 rng(seed);
  answer_t a(n_queries);
  for (int64_t q = 0; q < n_queries; q++) {
    const int n = std::uniform_int_distribution<int>(0, max_per_query)(rng);
    std::vector<int64_t> ids(4 * max_per_query + 8);
    std::iota(ids.begin(), ids.end(), int64_t(q) * 1000);
    std::shuffle(ids.begin(), ids.end(), rng);
    for (int i = 0; i < n; i++) {
      a[q].emplace_back(ids[i], std::uniform_real_distribution<float>(0, 1)(rng));
    }
  }
  return a;
}

/**
 * Writes the counts of the given queries' answers to `totals` [subset.size()] on the device, as a
 * search called by the owning driver reports the count of every searched query.
 */
void write_totals(raft::resources const& res,
                  const answer_t& answer,
                  const std::vector<int64_t>& subset,
                  int64_t* totals)
{
  std::vector<int64_t> c(subset.size());
  for (size_t j = 0; j < subset.size(); j++) {
    c[j] = static_cast<int64_t>(answer[subset[j]].size());
  }
  if (!c.empty()) { raft::copy(totals, c.data(), c.size(), raft::resource::get_cuda_stream(res)); }
  raft::resource::sync_stream(res);
}

/**
 * Pushes the answer of the given queries (local row j = subset[j]) into a sink and finalizes;
 * `incomplete` maps the queries that lost candidates to their candidate need, which goes to
 * `band_need` [subset.size()] when given.
 */
void fill_and_finalize(raft::resources const& res,
                       const answer_t& answer,
                       const std::vector<int64_t>& subset,
                       const std::map<int64_t, int64_t>& incomplete,
                       uint64_t sink_capacity,
                       raft::device_vector_view<int64_t, int64_t> row_offsets,
                       raft::device_vector_view<int64_t, int64_t> indices,
                       std::optional<raft::device_vector_view<float, int64_t>> distances,
                       raft::device_scalar_view<int64_t> n_neighbors,
                       std::optional<raft::device_vector_view<range_status, int64_t>> status,
                       bool warp_push,
                       uint64_t seed,
                       int64_t* band_need  = nullptr,
                       const cap_case& cap = {})
{
  auto stream = raft::resource::get_cuda_stream(res);
  std::vector<uint32_t> hq;
  std::vector<int64_t> hi;
  std::vector<float> hd;
  for (size_t j = 0; j < subset.size(); j++) {
    for (auto [id, d] : answer[subset[j]]) {
      hq.push_back(static_cast<uint32_t>(j));
      hi.push_back(id);
      hd.push_back(d);
    }
  }
  // random push order
  std::vector<size_t> order(hq.size());
  std::iota(order.begin(), order.end(), size_t{0});
  std::shuffle(order.begin(), order.end(), std::mt19937_64(seed));
  if (warp_push) {
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return hq[a] < hq[b]; });
  }
  std::vector<uint32_t> q2;
  std::vector<int64_t> i2;
  std::vector<float> d2;
  for (auto o : order) {
    q2.push_back(hq[o]);
    i2.push_back(hi[o]);
    d2.push_back(hd[o]);
  }
  pair_sink sink(res,
                 static_cast<int64_t>(subset.size()),
                 sink_capacity,
                 distances.has_value() || cap.best,
                 raft::resource::get_workspace_resource_ref(res));
  sink.max_k              = cap.max_k;
  sink.lower_bound_totals = cap.lower_bound_totals;
  sink.best               = cap.best;
  sink.similarity         = cap.sim;
  sink.reset(res);
  sink.set_bound(res, cap.bounds);
  auto dq      = to_device(res, q2);
  auto di      = to_device(res, i2);
  auto dd      = to_device(res, d2);
  const auto n = static_cast<int64_t>(q2.size());
  if (n > 0) {
    push_pairs<<<raft::div_rounding_up_safe<int64_t>(n, 128), 128, 0, stream.get()>>>(
      sink.view(), dq.data(), di.data(), dd.data(), n, warp_push);
  }
  std::vector<uint32_t> inc;
  std::vector<int64_t> needs;
  for (size_t j = 0; j < subset.size(); j++) {
    if (auto it = incomplete.find(subset[j]); it != incomplete.end()) {
      inc.push_back(static_cast<uint32_t>(j));
      needs.push_back(it->second);
    }
  }
  if (!inc.empty()) {
    auto dinc  = to_device(res, inc);
    auto dneed = to_device(res, needs);
    mark_incomplete<<<1, 256, 0, stream.get()>>>(
      sink.view(), dinc.data(), dneed.data(), int64_t(inc.size()));
    raft::resource::sync_stream(res);
  }
  std::vector<uint32_t> stop;
  for (size_t j = 0; j < subset.size(); j++) {
    if (cap.stopped.count(subset[j]) != 0) { stop.push_back(static_cast<uint32_t>(j)); }
  }
  if (!stop.empty()) {
    auto ds = to_device(res, stop);
    mark_stopped<<<1, 256, 0, stream.get()>>>(sink.view(), ds.data(), int64_t(stop.size()));
    raft::resource::sync_stream(res);
  }
  std::vector<uint32_t> pq;
  std::vector<int64_t> pc;
  for (size_t j = 0; j < subset.size(); j++) {
    if (auto it = cap.pruned.find(subset[j]); it != cap.pruned.end()) {
      pq.push_back(static_cast<uint32_t>(j));
      pc.push_back(it->second);
    }
  }
  if (!pq.empty()) {
    auto dpq = to_device(res, pq);
    auto dpc = to_device(res, pc);
    count_pruned<<<1, 256, 0, stream.get()>>>(
      sink.view(), dpq.data(), dpc.data(), int64_t(pq.size()));
    raft::resource::sync_stream(res);
  }
  finalize_range_output(
    res, sink, row_offsets, indices, distances, n_neighbors, status, cap.totals, cap.bounds);
  if (band_need != nullptr && !subset.empty()) {
    raft::copy(
      band_need, reinterpret_cast<const int64_t*>(sink.incomplete.data()), subset.size(), stream);
  }
  raft::resource::sync_stream(res);
}

}  // namespace

/**
 * The per-query cap (max_k): rows of min(count, max_k) pairs that are subsets of the answer, sorted
 * by index; counts in the totals; `truncated` past the cap; under lower-bound counts, a query with
 * max_k pairs is not `incomplete`, and `stopped` or flagged queries with exactly max_k pairs are
 * `truncated`. Several sink capacities (the sink overflows at the smallest), both push kinds.
 */
TEST(RangeDetail, FinalizeWithCap)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 256 * 1024 * 1024);
  const int64_t n_queries = 150;
  auto answer             = random_answer(n_queries, 13, 60);
  // queries 3 and 4 have exactly 7 pairs; 5 and 6 have none
  answer[3].resize(std::min<size_t>(answer[3].size(), 7));
  while (answer[3].size() < 7) {
    answer[3].emplace_back(int64_t(3) * 1000 + 990 + int64_t(answer[3].size()), 0.5f);
  }
  answer[4] = answer[3];
  for (auto& [id, d] : answer[4]) {
    id += 1000;
  }
  answer[5].clear();
  answer[6].clear();
  std::vector<int64_t> all(n_queries);
  std::iota(all.begin(), all.end(), int64_t{0});
  const std::map<int64_t, int64_t> flagged = {{1, 100}, {3, 50}, {8, 9}};
  for (uint64_t k : {uint64_t{1}, uint64_t{7}, uint64_t{1000}}) {
    for (bool lower : {false, true}) {
      for (bool warp : {false, true}) {
        int64_t capped = 0;
        for (auto& a : answer) {
          capped += std::min<int64_t>(a.size(), k);
        }
        for (int64_t sink_cap : {capped, capped / 3}) {
          SCOPED_TRACE(::testing::Message() << "max_k " << k << " lower " << lower << " warp "
                                            << warp << " sink " << sink_cap);
          auto offsets = raft::make_device_vector<int64_t, int64_t>(res, n_queries + 1);
          auto indices = raft::make_device_vector<int64_t, int64_t>(res, capped);
          auto dists   = raft::make_device_vector<float, int64_t>(res, capped);
          auto status  = raft::make_device_vector<range_status, int64_t>(res, n_queries);
          auto totals  = raft::make_device_vector<int64_t, int64_t>(res, n_queries);
          auto nn      = raft::make_device_scalar<int64_t>(res, 0);
          cap_case cap;
          cap.max_k              = k;
          cap.lower_bound_totals = lower;
          cap.stopped            = {4};
          cap.totals             = totals.data_handle();
          fill_and_finalize(res,
                            answer,
                            all,
                            flagged,
                            uint64_t(sink_cap),
                            offsets.view(),
                            indices.view(),
                            std::make_optional(dists.view()),
                            nn.view(),
                            std::make_optional(status.view()),
                            warp,
                            11,
                            nullptr,
                            cap);
          auto ho = to_host(res, offsets.data_handle(), n_queries + 1);
          auto hi = to_host(res, indices.data_handle(), capped);
          auto hd = to_host(res, dists.data_handle(), capped);
          auto hs = to_host(res, status.data_handle(), n_queries);
          auto ht = to_host(res, totals.data_handle(), n_queries);
          ASSERT_EQ(to_host(res, nn.data_handle(), 1)[0], capped);
          for (int64_t q = 0; q < n_queries; q++) {
            const auto total = static_cast<int64_t>(answer[q].size());
            const auto len   = std::min<int64_t>(total, k);
            ASSERT_EQ(ho[q + 1] - ho[q], len) << q;
            EXPECT_EQ(ht[q], total) << q;
            const bool full = total >= int64_t(k);
            const bool flag = flagged.count(q) != 0;
            const bool lost = flag && !(lower && full);
            const bool trunc =
              full && (total > int64_t(k) || (lower && (flag || cap.stopped.count(q) != 0)));
            if (lost) {
              EXPECT_EQ(hs[q], range_status::incomplete) << q;
            } else if (sink_cap == capped) {
              EXPECT_EQ(hs[q], trunc ? range_status::truncated : range_status::complete) << q;
            } else {
              EXPECT_TRUE(hs[q] == (trunc ? range_status::truncated : range_status::complete) ||
                          hs[q] == range_status::overflow)
                << q;
            }
            if (hs[q] == range_status::complete || hs[q] == range_status::truncated) {
              std::map<int64_t, float> want(answer[q].begin(), answer[q].end());
              for (int64_t i = ho[q]; i < ho[q + 1]; i++) {
                ASSERT_EQ(want.count(hi[i]), 1u) << q;
                EXPECT_EQ(hd[i], want[hi[i]]) << q;
                if (i > ho[q]) { ASSERT_LT(hi[i - 1], hi[i]) << q; }
              }
            } else {
              for (int64_t i = ho[q]; i < ho[q + 1]; i++) {
                ASSERT_EQ(hi[i], -1) << q;
              }
            }
          }
        }
      }
    }
  }
}

/**
 * The best pairs (range_select::best): rows of the min(count, max_k) best pairs (every pair without
 * a cap) in the best-first order, with their distance bits, for distances and similarities; ties
 * on one value and on copies of one pair; a row whose ties fill buckets past one CTA's tile (the
 * merge path); counts in the totals; `truncated` past the cap; a sink that holds only a third of
 * the pairs (rows it did not keep whole are `overflow` and filled); rows without distances.
 */
TEST(RangeDetail, FinalizeBest)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 256 * 1024 * 1024);
  const int64_t n_queries = 150;
  for (bool sim : {false, true}) {
    auto answer = random_answer(n_queries, sim ? 21 : 17, 60);
    // ties: query 2's distances on four values, query 10's copies of one pair, and query 12's
    // 7000 pairs on three values (more than one CTA sorts at once per value)
    for (auto& [id, d] : answer[2]) {
      d = std::floor(d * 4) / 4;
    }
    answer[10] = {{10000, .25f}, {10000, .25f}, {10001, .25f}, {9999, .5f}, {10000, .25f}};
    answer[12].clear();
    for (int i = 0; i < 7000; i++) {
      answer[12].emplace_back(int64_t{12000000} - 3 * i, float(i % 3) / 2);
    }
    if (sim) {  // similarities, negative ones too
      for (auto& a : answer) {
        for (auto& [id, d] : a) {
          d = 2 * d - 1;
        }
      }
    }
    std::vector<int64_t> all(n_queries);
    std::iota(all.begin(), all.end(), int64_t{0});
    const std::map<int64_t, int64_t> flagged = {{1, 100}, {8, 9}};
    for (uint64_t k : {uint64_t{0}, uint64_t{1}, uint64_t{7}, uint64_t{1000}}) {
      for (bool warp : {false, true}) {
        for (bool with_dist : {true, false}) {
          int64_t pairs = 0, rows = 0;
          for (auto& a : answer) {
            pairs += a.size();
            rows += k > 0 ? std::min<int64_t>(a.size(), k) : int64_t(a.size());
          }
          for (int64_t sink_cap : {pairs, pairs / 3}) {
            SCOPED_TRACE(::testing::Message() << "sim " << sim << " max_k " << k << " warp " << warp
                                              << " dist " << with_dist << " sink " << sink_cap);
            auto offsets = raft::make_device_vector<int64_t, int64_t>(res, n_queries + 1);
            auto indices = raft::make_device_vector<int64_t, int64_t>(res, rows);
            auto dists   = raft::make_device_vector<float, int64_t>(res, rows);
            auto status  = raft::make_device_vector<range_status, int64_t>(res, n_queries);
            auto totals  = raft::make_device_vector<int64_t, int64_t>(res, n_queries);
            auto nn      = raft::make_device_scalar<int64_t>(res, 0);
            std::optional<raft::device_vector_view<float, int64_t>> dview;
            if (with_dist) { dview = dists.view(); }
            cap_case cap;
            cap.max_k  = k;
            cap.totals = totals.data_handle();
            cap.best   = true;
            cap.sim    = sim;
            fill_and_finalize(res,
                              answer,
                              all,
                              flagged,
                              uint64_t(sink_cap),
                              offsets.view(),
                              indices.view(),
                              dview,
                              nn.view(),
                              std::make_optional(status.view()),
                              warp,
                              11,
                              nullptr,
                              cap);
            auto ho = to_host(res, offsets.data_handle(), n_queries + 1);
            auto hi = to_host(res, indices.data_handle(), rows);
            // the distances only when the search wrote them (initcheck: no copy of unwritten slots)
            auto hd = with_dist ? to_host(res, dists.data_handle(), rows) : std::vector<float>{};
            auto hs = to_host(res, status.data_handle(), n_queries);
            auto ht = to_host(res, totals.data_handle(), n_queries);
            ASSERT_EQ(to_host(res, nn.data_handle(), 1)[0], rows);
            int64_t written = 0;
            for (int64_t q = 0; q < n_queries; q++) {
              const auto total = static_cast<int64_t>(answer[q].size());
              const auto len   = k > 0 ? std::min<int64_t>(total, k) : total;
              ASSERT_EQ(ho[q + 1] - ho[q], len) << q;
              EXPECT_EQ(ht[q], total) << q;
              const bool trunc = k > 0 && total > int64_t(k);
              if (flagged.count(q) != 0) {
                EXPECT_EQ(hs[q], range_status::incomplete) << q;
              } else if (sink_cap == pairs) {
                EXPECT_EQ(hs[q], trunc ? range_status::truncated : range_status::complete) << q;
              } else {
                EXPECT_TRUE(hs[q] == (trunc ? range_status::truncated : range_status::complete) ||
                            hs[q] == range_status::overflow)
                  << q;
              }
              if (hs[q] == range_status::complete || hs[q] == range_status::truncated) {
                written += len > 0 ? 1 : 0;
                const auto want = best_first(answer[q], sim);
                for (int64_t i = 0; i < len; i++) {
                  ASSERT_EQ(hi[ho[q] + i], want[i].first) << q << " " << i;
                  if (with_dist) {
                    ASSERT_EQ(host_rank(hd[ho[q] + i], false), host_rank(want[i].second, false))
                      << q << " " << i;
                  }
                }
              } else {
                for (int64_t i = ho[q]; i < ho[q + 1]; i++) {
                  ASSERT_EQ(hi[i], -1) << q;
                }
              }
            }
            // a sink that holds a third of the pairs may keep no row whole
            if (sink_cap == pairs) { EXPECT_GT(written, 0); }
          }
        }
      }
    }
  }
}

/**
 * With `best`, a query whose pairs that passed are fewer than its row (its index dropped one of its
 * best pairs before ranking, e.g. a failed code bound of the bit-plane pruning) is not written:
 * `incomplete`, with no candidate need, -1 in its slots, its count as found; the other rows are
 * unchanged, and no row reads another's pairs.
 */
TEST(RangeDetail, FinalizeBestUnranked)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 64 * 1024 * 1024);
  const int64_t n_queries = 40;
  const uint64_t k        = 5;
  for (bool sim : {false, true}) {
    auto answer = random_answer(n_queries, sim ? 31 : 29, 12);
    answer[3].resize(std::min<size_t>(answer[3].size(), 2));
    answer[5].clear();
    // 3 and 5: fewer staged pairs than the row (unranked); 4: enough staged pairs (ranked)
    std::map<int64_t, int64_t> pruned = {{3, 4}, {5, 1}, {7, 2}};
    while (answer[4].size() < 7) {
      answer[4].emplace_back(4000000 + int64_t(answer[4].size()), 0.5f);
    }
    pruned[4]     = 3;
    auto unranked = [&](int64_t q) {
      const auto a = static_cast<int64_t>(answer[q].size());
      const auto p = pruned.count(q) != 0 ? pruned.at(q) : 0;
      return a < std::min<int64_t>(a + p, int64_t(k));
    };
    ASSERT_TRUE(unranked(3) && unranked(5) && !unranked(4));
    std::vector<int64_t> all(n_queries);
    std::iota(all.begin(), all.end(), int64_t{0});
    int64_t rows = 0;
    for (int64_t q = 0; q < n_queries; q++) {
      const auto p = pruned.count(q) != 0 ? pruned.at(q) : 0;
      rows += std::min<int64_t>(int64_t(answer[q].size()) + p, int64_t(k));
    }
    for (bool warp : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "sim " << sim << " warp " << warp);
      auto offsets = raft::make_device_vector<int64_t, int64_t>(res, n_queries + 1);
      auto indices = raft::make_device_vector<int64_t, int64_t>(res, rows);
      auto dists   = raft::make_device_vector<float, int64_t>(res, rows);
      auto status  = raft::make_device_vector<range_status, int64_t>(res, n_queries);
      auto totals  = raft::make_device_vector<int64_t, int64_t>(res, n_queries);
      auto need    = raft::make_device_vector<int64_t, int64_t>(res, n_queries);
      auto nn      = raft::make_device_scalar<int64_t>(res, 0);
      cap_case cap;
      cap.max_k  = k;
      cap.totals = totals.data_handle();
      cap.best   = true;
      cap.sim    = sim;
      cap.pruned = pruned;
      fill_and_finalize(res,
                        answer,
                        all,
                        {},
                        uint64_t(4 * rows + 64),
                        offsets.view(),
                        indices.view(),
                        std::make_optional(dists.view()),
                        nn.view(),
                        std::make_optional(status.view()),
                        warp,
                        13,
                        need.data_handle(),
                        cap);
      auto ho = to_host(res, offsets.data_handle(), n_queries + 1);
      auto hi = to_host(res, indices.data_handle(), rows);
      auto hd = to_host(res, dists.data_handle(), rows);
      auto hs = to_host(res, status.data_handle(), n_queries);
      auto ht = to_host(res, totals.data_handle(), n_queries);
      auto hn = to_host(res, need.data_handle(), n_queries);
      ASSERT_EQ(to_host(res, nn.data_handle(), 1)[0], rows);
      for (int64_t q = 0; q < n_queries; q++) {
        const auto p     = pruned.count(q) != 0 ? pruned.at(q) : 0;
        const auto found = static_cast<int64_t>(answer[q].size()) + p;
        const auto len   = std::min<int64_t>(found, int64_t(k));
        ASSERT_EQ(ho[q + 1] - ho[q], len) << q;
        EXPECT_EQ(ht[q], found) << q;
        if (unranked(q)) {
          EXPECT_EQ(hs[q], range_status::incomplete) << q;
          EXPECT_EQ(hn[q], 0) << q;
          for (int64_t i = ho[q]; i < ho[q + 1]; i++) {
            ASSERT_EQ(hi[i], -1) << q;
          }
          continue;
        }
        EXPECT_EQ(hs[q], found > int64_t(k) ? range_status::truncated : range_status::complete)
          << q;
        const auto want = best_first(answer[q], sim);
        for (int64_t i = 0; i < len; i++) {
          ASSERT_EQ(hi[ho[q] + i], want[i].first) << q << " " << i;
          ASSERT_EQ(host_rank(hd[ho[q] + i], false), host_rank(want[i].second, false))
            << q << " " << i;
        }
      }
    }
  }
}

class RangeProbePlan : public ::testing::TestWithParam<std::tuple<DistanceType, int64_t>> {};

/**
 * The probe plan against a host reference of the probe rule, for every metric, with no margins, a
 * shared margin, per-query margins and the cap rule: the list -> queries CSR, the work units and
 * the statistics; the units decoded on the device equal the materialized ones; and the bucketed
 * unit shapes (groups of 16 and 32 queries) lay out their units bucket by bucket.
 */
TEST_P(RangeProbePlan, MatchesHostReference)
{
  const DistanceType metric = std::get<0>(GetParam());
  raft::resources res;
  auto stream           = raft::resource::get_cuda_stream(res);
  const int64_t n_q     = 37;
  const int64_t n_lists = std::get<1>(GetParam());  // more than 1024: the planner's scan loops
  const int64_t dim     = 16;
  auto hq               = random_floats(n_q * dim, 1);
  auto hc               = random_floats(n_lists * dim, 2);
  if (metric == DistanceType::CosineExpanded) {
    for (int64_t q = 0; q < n_q; q++) {
      double s = 0;
      for (int64_t i = 0; i < dim; i++) {
        s += double(hq[q * dim + i]) * hq[q * dim + i];
      }
      for (int64_t i = 0; i < dim; i++) {
        hq[q * dim + i] = float(hq[q * dim + i] / std::sqrt(s));
      }
    }
  }
  std::mt19937_64 rng(3);
  std::vector<uint32_t> sizes(n_lists);
  for (auto& s : sizes) {
    s = std::uniform_int_distribution<int>(0, 5)(rng) == 0
          ? 0
          : std::uniform_int_distribution<uint32_t>(1, 3000)(rng);
  }
  std::vector<float> radii(n_q);
  for (auto& r : radii) {
    r = metric == DistanceType::InnerProduct ? std::uniform_real_distribution<float>(0.f, 1.f)(rng)
        : metric == DistanceType::CosineExpanded
          ? std::uniform_real_distribution<float>(0.3f, 1.f)(rng)
        : metric == DistanceType::L2Expanded ? std::uniform_real_distribution<float>(1.f, 4.f)(rng)
                                             : std::uniform_real_distribution<float>(1.f, 2.f)(rng);
  }
  radii[5] = std::nanf("");  // matches nothing
  auto dq  = to_device(res, hq);
  auto dc  = to_device(res, hc);
  auto ds  = to_device(res, sizes);
  auto dr  = to_device(res, radii);
  rmm::device_uvector<float> dn(n_lists, stream);
  compute_row_norms(res,
                    raft::make_device_matrix_view<const float, int64_t>(dc.data(), n_lists, dim),
                    raft::make_device_vector_view<float, int64_t>(dn.data(), n_lists));

  // per-list spreads of the cap rule
  std::vector<float> hsp(n_lists);
  {
    std::mt19937_64 srng(13);
    for (auto& v : hsp) {
      v = std::uniform_real_distribution<float>(0.05f, 1.f)(srng);
    }
  }
  auto dsp = to_device(res, hsp);
  for (int variant = 0; variant < 4; variant++) {
    // 0: no margins (every list); 1: one margin for every query; 2: one margin per query;
    // 3: one margin per query, cap rule
    const bool cap = variant == 3;
    std::vector<float> hm(n_q, 0.1f);
    if (variant >= 2) {
      std::mt19937_64 mrng(11);
      for (auto& m : hm) {
        m = std::uniform_real_distribution<float>(0.f, 0.3f)(mrng);
      }
    }
    auto dm = to_device(res, hm);
    for (bool tile_major : {false, true}) {
      probe_plan_params pp;
      pp.rows_per_unit    = 256;
      pp.queries_per_unit = 8;
      pp.tile_major       = tile_major;
      int64_t total_rows  = std::accumulate(sizes.begin(), sizes.end(), int64_t{0});
      probe_plan plan(
        res, n_q, n_lists, total_rows, pp, raft::resource::get_workspace_resource_ref(res));
      make_probe_plan(res,
                      metric,
                      raft::make_device_matrix_view<const float, int64_t>(dq.data(), n_q, dim),
                      raft::make_device_matrix_view<const float, int64_t>(dc.data(), n_lists, dim),
                      raft::make_device_vector_view<const float, int64_t>(dn.data(), n_lists),
                      raft::make_device_vector_view<const uint32_t, int64_t>(ds.data(), n_lists),
                      raft::make_device_vector_view<const float, int64_t>(dr.data(), n_q),
                      variant == 0
                        ? std::nullopt
                        : std::make_optional(raft::make_device_vector_view<const float, int64_t>(
                            dm.data(), variant == 1 ? 1 : n_q)),
                      plan,
                      cap ? dsp.data() : nullptr);
      auto cs    = to_host(res, plan.centroid_scores.data(), n_q * n_lists);
      auto hn    = to_host(res, dn.data(), n_lists);
      auto lqo   = to_host(res, plan.list_query_offsets.data(), n_lists + 1);
      auto nu    = to_host(res, plan.n_units.data(), 1)[0];
      auto lq    = to_host(res, plan.list_queries.data(), std::max<int32_t>(lqo[n_lists], 1));
      auto ul    = to_host(res, plan.unit_list.data(), std::max(nu, 1));
      auto ur    = to_host(res, plan.unit_row0.data(), std::max(nu, 1));
      auto uq    = to_host(res, plan.unit_query0.data(), std::max(nu, 1));
      auto stats = to_host(res, plan.stats.data(), kNumPlanStats);

      int64_t expected_units = 0, probed = 0, scanned = 0;
      std::map<std::tuple<int, int, int>, int> unit_count;
      for (int64_t l = 0; l < n_lists; l++) {
        std::vector<int32_t> expected;
        for (int64_t q = 0; q < n_q; q++) {
          double qn2 = 0;
          for (int64_t i = 0; i < dim; i++) {
            qn2 += double(hq[q * dim + i]) * hq[q * dim + i];
          }
          const float gap    = probe_gap_rule(metric,
                                           cap ? hsp.data() : nullptr,
                                           l,
                                           cs[q * n_lists + l],
                                           hn[l],
                                           float(qn2),
                                           radii[q]);
          const float margin = variant == 0 ? std::numeric_limits<float>::infinity() : hm[q];
          if (sizes[l] > 0 && gap <= margin) { expected.push_back(int32_t(q)); }
          if (std::abs(gap - margin) < (cap ? 2e-3f : 1e-4f) && sizes[l] > 0) {
            // borderline (rounding of |q|^2 differs between host and device): accept either way
            const auto got = std::find(lq.begin() + lqo[l], lq.begin() + lqo[l + 1], int32_t(q)) !=
                             lq.begin() + lqo[l + 1];
            if (got != (gap <= margin)) {
              if (got) {
                expected.push_back(int32_t(q));
              } else {
                expected.pop_back();
              }
              std::sort(expected.begin(), expected.end());
            }
          }
        }
        std::vector<int32_t> got(lq.begin() + lqo[l], lq.begin() + lqo[l + 1]);
        ASSERT_EQ(got, expected) << "list " << l << " variant " << variant;
        const int64_t groups = (expected.size() + pp.queries_per_unit - 1) / pp.queries_per_unit;
        const int64_t tiles  = (sizes[l] + pp.rows_per_unit - 1) / pp.rows_per_unit;
        expected_units += groups * tiles;
        probed += expected.size();
        scanned += int64_t(expected.size()) * sizes[l];
        for (int64_t g = 0; g < groups; g++) {
          for (int64_t t = 0; t < tiles; t++) {
            unit_count[{
              int(l), int(t * pp.rows_per_unit), int(lqo[l] + g * pp.queries_per_unit)}]++;
          }
        }
      }
      ASSERT_EQ(nu, expected_units);
      EXPECT_EQ(stats[kProbedPairs], probed);
      EXPECT_EQ(stats[kScannedRows], scanned);
      EXPECT_EQ(stats[kUnits], expected_units);
      for (int32_t u = 0; u < nu; u++) {
        auto it = unit_count.find({ul[u], ur[u], uq[u]});
        ASSERT_NE(it, unit_count.end()) << "unexpected unit " << u;
        it->second--;
      }
      for (auto& [k, v] : unit_count) {
        ASSERT_EQ(v, 0);
      }
      // the units decoded on the device (plan_unit_at) are the written ones, in the same order,
      // with or without written units
      for (bool materialize : {true, false}) {
        probe_plan_params pd = pp;
        pd.materialize_units = materialize;
        probe_plan dplan(
          res, n_q, n_lists, total_rows, pd, raft::resource::get_workspace_resource_ref(res));
        make_probe_plan(
          res,
          metric,
          raft::make_device_matrix_view<const float, int64_t>(dq.data(), n_q, dim),
          raft::make_device_matrix_view<const float, int64_t>(dc.data(), n_lists, dim),
          raft::make_device_vector_view<const float, int64_t>(dn.data(), n_lists),
          raft::make_device_vector_view<const uint32_t, int64_t>(ds.data(), n_lists),
          raft::make_device_vector_view<const float, int64_t>(dr.data(), n_q),
          variant == 0 ? std::nullopt
                       : std::make_optional(raft::make_device_vector_view<const float, int64_t>(
                           dm.data(), variant == 1 ? 1 : n_q)),
          dplan,
          cap ? dsp.data() : nullptr);
        EXPECT_EQ(dplan.unit_capacity == 0, !materialize);
        rmm::device_uvector<int32_t> dl(std::max(nu, 1), stream), dr0(std::max(nu, 1), stream),
          dq0(std::max(nu, 1), stream);
        rmm::device_uvector<int64_t> dcount(1, stream);
        decode_units<<<std::max<int64_t>(1, (int64_t(nu) * 32 + 255) / 256),
                       256,
                       0,
                       stream.get()>>>(
          units_view(dplan, ds.data()), nu, dl.data(), dr0.data(), dq0.data(), dcount.data());
        RAFT_CUDA_TRY(cudaPeekAtLastError());
        ASSERT_EQ(to_host(res, dcount.data(), 1)[0], int64_t(nu));
        if (nu > 0) {
          ASSERT_EQ(to_host(res, dl.data(), nu), std::vector<int32_t>(ul.begin(), ul.begin() + nu));
          ASSERT_EQ(to_host(res, dr0.data(), nu),
                    std::vector<int32_t>(ur.begin(), ur.begin() + nu));
          ASSERT_EQ(to_host(res, dq0.data(), nu),
                    std::vector<int32_t>(uq.begin(), uq.begin() + nu));
        }
        auto lqo2 = to_host(res, dplan.list_query_offsets.data(), n_lists + 1);
        ASSERT_EQ(lqo2, lqo);
      }
      // two further buckets: the lists probed by more than 12 queries take groups of 16, those
      // probed by more than 20 groups of 32, and the units of each bucket follow every unit of
      // the buckets before it (bucket 0: groups of 8)
      {
        probe_plan_params pb          = pp;
        pb.bucket_queries_per_unit[0] = 16;
        pb.bucket_above[0]            = 12;
        pb.bucket_queries_per_unit[1] = 32;
        pb.bucket_above[1]            = 20;
        probe_plan bplan(
          res, n_q, n_lists, total_rows, pb, raft::resource::get_workspace_resource_ref(res));
        // the unit arrays hold the most groups of one list: ceil(12 / 8), ceil(20 / 16) and
        // ceil(n_q / 32) of the three buckets
        const int64_t groups = std::max<int64_t>({2, 2, (n_q + 31) / 32});
        EXPECT_EQ(pb.max_list_groups(n_q), groups);
        EXPECT_EQ(bplan.unit_capacity,
                  groups * ((total_rows + pb.rows_per_unit - 1) / pb.rows_per_unit + n_lists));
        make_probe_plan(
          res,
          metric,
          raft::make_device_matrix_view<const float, int64_t>(dq.data(), n_q, dim),
          raft::make_device_matrix_view<const float, int64_t>(dc.data(), n_lists, dim),
          raft::make_device_vector_view<const float, int64_t>(dn.data(), n_lists),
          raft::make_device_vector_view<const uint32_t, int64_t>(ds.data(), n_lists),
          raft::make_device_vector_view<const float, int64_t>(dr.data(), n_q),
          variant == 0 ? std::nullopt
                       : std::make_optional(raft::make_device_vector_view<const float, int64_t>(
                           dm.data(), variant == 1 ? 1 : n_q)),
          bplan,
          cap ? dsp.data() : nullptr);
        ASSERT_EQ(to_host(res, bplan.list_query_offsets.data(), n_lists + 1), lqo);
        constexpr int nb = kMaxPlanBuckets;
        const auto bn    = to_host(res, bplan.n_units.data(), nb);
        std::map<std::tuple<int, int, int>, int> want[nb];
        int64_t streamed = 0;
        for (int64_t l = 0; l < n_lists; l++) {
          const int32_t c     = lqo[l + 1] - lqo[l];
          const int bucket    = c > pb.bucket_above[1] ? 2 : (c > pb.bucket_above[0] ? 1 : 0);
          const int qpu       = bucket == 2 ? 32 : (bucket == 1 ? 16 : 8);
          const int64_t tiles = (sizes[l] + pb.rows_per_unit - 1) / pb.rows_per_unit;
          const int64_t g     = (c + qpu - 1) / qpu;
          streamed += g * sizes[l];
          for (int64_t k = 0; k < g; k++) {
            for (int64_t t = 0; t < tiles; t++) {
              want[bucket][{int(l), int(t * pb.rows_per_unit), int(lqo[l] + k * qpu)}]++;
            }
          }
        }
        int64_t n_want[nb]    = {};
        int32_t first[nb + 1] = {};
        for (int b = 0; b < nb; b++) {
          for (auto& [k, v] : want[b]) {
            n_want[b] += v;
          }
          ASSERT_EQ(bn[b], n_want[b]) << "bucket " << b;
          first[b + 1] = first[b] + bn[b];
        }
        if (variant == 0) { EXPECT_GT(bn[2], 0); }  // every list is probed by 36 queries
        EXPECT_LE(int64_t(first[nb]), bplan.unit_capacity);
        const auto bstats = to_host(res, bplan.stats.data(), kNumPlanStats);
        EXPECT_EQ(bstats[kUnits], n_want[0] + n_want[1] + n_want[2]);
        EXPECT_EQ(bstats[kStreamedRows], streamed);
        const int32_t n_all = std::max(first[nb], 1);
        auto bl             = to_host(res, bplan.unit_list.data(), n_all);
        auto br             = to_host(res, bplan.unit_row0.data(), n_all);
        auto bq             = to_host(res, bplan.unit_query0.data(), n_all);
        for (int32_t u = 0; u < first[nb]; u++) {
          const int b = u < first[1] ? 0 : (u < first[2] ? 1 : 2);
          auto it     = want[b].find({bl[u], br[u], bq[u]});
          ASSERT_NE(it, want[b].end()) << "unexpected unit " << u << " of bucket " << b;
          ASSERT_GT(it->second, 0) << "unit " << u << " twice";
          it->second--;
        }
      }
      if (variant == 0) {
        // every non-empty list is probed by every query with a valid radius
        for (int64_t l = 0; l < n_lists; l++) {
          if (sizes[l] > 0) { EXPECT_EQ(lqo[l + 1] - lqo[l], n_q - 1) << l; }
        }
      }
    }
  }
}

INSTANTIATE_TEST_CASE_P(RangeDetail,
                        RangeProbePlan,
                        ::testing::Combine(::testing::Values(DistanceType::InnerProduct,
                                                             DistanceType::CosineExpanded,
                                                             DistanceType::L2Expanded,
                                                             DistanceType::L2SqrtExpanded),
                                           ::testing::Values(int64_t(100), int64_t(2500))));

struct finalize_case {
  int64_t n_queries;
  int max_per_query;
  int64_t capacity;       // output capacity above n_in (-1: exactly the total)
  int64_t sink_capacity;  // (-1: total)
  bool with_distances;
  bool warp_push;
  bool with_incomplete;
  int64_t n_in = 0;  // first slot (n_neighbors on entry)
};

class RangeFinalize : public ::testing::TestWithParam<finalize_case> {};

/**
 * The finalization against a reference answer, through the per-row buckets and the radix sort:
 * exact offsets and n_neighbors; `incomplete`, `overflow` (a row past the capacity, or not kept by
 * a full sink) or `complete` rows; written rows sorted by index; rows that fit but are not written
 * filled with -1 (NaN distances); slots before n_in and those of a row past the capacity untouched.
 */
TEST_P(RangeFinalize, MatchesReference)
{
  const auto p = GetParam();
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 256 * 1024 * 1024);
  auto stream   = raft::resource::get_cuda_stream(res);
  auto answer   = random_answer(p.n_queries, 7, p.max_per_query);
  int64_t total = 0;
  for (auto& a : answer) {
    total += a.size();
  }
  const int64_t capacity       = p.n_in + (p.capacity < 0 ? total : p.capacity);
  const uint64_t sink_capacity = p.sink_capacity < 0 ? total : p.sink_capacity;
  std::vector<int64_t> all(p.n_queries);
  std::iota(all.begin(), all.end(), int64_t{0});
  std::map<int64_t, int64_t> incomplete;
  if (p.with_incomplete) { incomplete = {{1, 100}, {4, 7}, {9, int64_t{1} << 40}}; }
  rmm::device_uvector<int64_t> offsets(p.n_queries + 1, stream);
  rmm::device_uvector<int64_t> indices(capacity, stream);
  rmm::device_uvector<float> distances(capacity, stream);
  rmm::device_uvector<int64_t> nn(1, stream);
  rmm::device_uvector<range_status> status(p.n_queries, stream);
  raft::update_device(nn.data(), &p.n_in, 1, stream);
  // sentinel content, to check that unwritten slots stay as they are
  RAFT_CUDA_TRY(cudaMemsetAsync(indices.data(), 0x7f, capacity * sizeof(int64_t), stream.get()));
  fill_and_finalize(
    res,
    answer,
    all,
    incomplete,
    sink_capacity,
    raft::make_device_vector_view<int64_t, int64_t>(offsets.data(), p.n_queries + 1),
    raft::make_device_vector_view<int64_t, int64_t>(indices.data(), capacity),
    p.with_distances ? std::make_optional(
                         raft::make_device_vector_view<float, int64_t>(distances.data(), capacity))
                     : std::nullopt,
    raft::make_device_scalar_view<int64_t>(nn.data()),
    std::make_optional(
      raft::make_device_vector_view<range_status, int64_t>(status.data(), p.n_queries)),
    p.warp_push,
    11);
  auto ho = to_host(res, offsets.data(), p.n_queries + 1);
  auto hi = to_host(res, indices.data(), capacity);  // (all set: the sentinel)
  auto hs = to_host(res, status.data(), p.n_queries);
  auto hn = to_host(res, nn.data(), 1)[0];
  // the distances of the rows within the capacity: written, or filled with NaN when the row is not
  // kept whole (the slots of a row past the capacity are never written)
  std::vector<float> hd(capacity);
  if (p.with_distances) {
    for (int64_t q = 0; q < p.n_queries; q++) {
      if (ho[q + 1] <= capacity && ho[q + 1] > ho[q]) {
        raft::update_host(hd.data() + ho[q], distances.data() + ho[q], ho[q + 1] - ho[q], stream);
      }
    }
    raft::resource::sync_stream(res);
  }
  ASSERT_EQ(hn, p.n_in + total);
  ASSERT_EQ(ho[0], p.n_in);
  const bool sink_full = static_cast<uint64_t>(total) > sink_capacity;
  for (int64_t i = 0; i < std::min(p.n_in, capacity); i++) {
    ASSERT_EQ(hi[i], 0x7f7f7f7f7f7f7f7fll);  // slots before n_in are never touched
  }
  for (int64_t q = 0; q < p.n_queries; q++) {
    ASSERT_EQ(ho[q + 1] - ho[q], int64_t(answer[q].size())) << q;
    const bool inc  = incomplete.count(q) != 0;
    const bool fits = ho[q + 1] <= capacity || ho[q + 1] == ho[q];  // an empty row always fits
    const auto s    = hs[q];
    if (inc) {
      EXPECT_EQ(s, range_status::incomplete) << q;
    } else if (!fits) {
      EXPECT_EQ(s, range_status::overflow) << q;
    } else if (!sink_full) {
      EXPECT_EQ(s, range_status::complete) << q;
    } else {
      EXPECT_TRUE(s == range_status::complete || s == range_status::overflow) << q;
    }
    const bool written = fits && s == range_status::complete;  // an incomplete row is never written
    if (fits && !written) {
      for (int64_t i = ho[q]; i < ho[q + 1]; i++) {
        EXPECT_EQ(hi[i], -1);
        if (p.with_distances) { EXPECT_TRUE(std::isnan(hd[i])) << q; }
      }
    }
    if (written) {
      auto expected = answer[q];
      std::sort(expected.begin(), expected.end());
      for (size_t k = 0; k < expected.size(); k++) {
        ASSERT_EQ(hi[ho[q] + k], expected[k].first) << q << " " << k;
        if (p.with_distances) { ASSERT_EQ(hd[ho[q] + k], expected[k].second); }
      }
    }
    if (!fits && ho[q] < capacity) {  // (non-empty rows only)
      // a row that does not fit is not written at all
      for (int64_t i = ho[q]; i < capacity; i++) {
        EXPECT_EQ(hi[i], 0x7f7f7f7f7f7f7f7fll) << q;
      }
    }
  }
}

INSTANTIATE_TEST_CASE_P(
  RangeDetail,
  RangeFinalize,
  ::testing::Values(finalize_case{50, 40, -1, -1, true, false, false},
                    finalize_case{50, 40, -1, -1, false, true, false},
                    finalize_case{50, 40, 300, -1, true, false, false},  // output overflow
                    finalize_case{50, 40, -1, 400, true, true, false},   // sink overflow
                    finalize_case{50, 40, -1, -1, true, false, true},    // incomplete queries
                    finalize_case{50, 0, -1, -1, true, false, false},    // nothing found
                    finalize_case{1, 2000, -1, -1, true, true, false},
                    finalize_case{300, 3, 0, -1, true, false, false},  // zero capacity
                    finalize_case{
                      40, 30, 0, -1, true, false, false, 77},  // count only (cap == n_in)
                    finalize_case{40, 30, -1, -1, true, true, false, 77},  // appended after n_in
                    finalize_case{0, 0, -1, -1, true, false, false, 5}));  // no queries

/** The order of a row: by index, then by the distance bits (as the finalization orders them). */
auto host_float_order(float f) -> uint32_t
{
  uint32_t b;
  std::memcpy(&b, &f, 4);
  return (b & 0x80000000u) != 0 ? ~b : b | 0x80000000u;
}

struct bucket_case {
  int64_t n_queries;
  int kind;  // 0: indices spread over +-2^40; 1: dense runs plus far outliers; 2: duplicate indices
  bool with_distances;
  bool warp_push;
};

/**
 * The finalization sorts every row by (index, distance bits) through per-row buckets: rows of very
 * different sizes (empty to 30k pairs), indices spread over a wide signed range, dense runs whose
 * bucket holds most of a row (the merge path of large buckets), and duplicate indices with equal
 * distances, signed zeros and NaNs. The output must be the reference order exactly.
 */
class RangeFinalizeBuckets : public ::testing::TestWithParam<bucket_case> {};

TEST_P(RangeFinalizeBuckets, ExactOrder)
{
  const auto p = GetParam();
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 512 * 1024 * 1024);
  auto stream = raft::resource::get_cuda_stream(res);
  std::mt19937_64 rng(97 + p.kind);
  answer_t answer(p.n_queries);
  const float nan        = std::numeric_limits<float>::quiet_NaN();
  const float specials[] = {
    0.f, -0.f, nan, -nan, 1.f, -1.f, std::numeric_limits<float>::infinity()};
  for (int64_t q = 0; q < p.n_queries; q++) {
    const int64_t size = q % 7 == 0 ? 0
                         : q % (p.n_queries > 1000 ? 50 : 5) == 1
                           ? std::uniform_int_distribution<int64_t>(5000, 30000)(rng)
                           : std::uniform_int_distribution<int64_t>(1, 700)(rng);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    if (p.kind == 0) {
      std::uniform_int_distribution<int64_t> ui(-(int64_t(1) << 40), int64_t(1) << 40);
      std::set<int64_t> seen;
      while (int64_t(seen.size()) < size) {
        seen.insert(ui(rng));
      }
      for (auto id : seen) {
        answer[q].emplace_back(id, ud(rng));
      }
    } else if (p.kind == 1) {
      // a dense run of consecutive indices and a few outliers far away: one bucket holds the run
      const int64_t base = std::uniform_int_distribution<int64_t>(0, 1 << 20)(rng);
      for (int64_t i = 0; i < size; i++) {
        answer[q].emplace_back(base + i * 3, ud(rng));
      }
      if (size > 2) {
        answer[q].back().first  = int64_t(1) << 50;
        answer[q].front().first = -(int64_t(1) << 45);
      }
    } else {
      // few distinct indices, each repeated, with equal distances, signed zeros and NaNs
      std::uniform_int_distribution<int64_t> ui(0, std::max<int64_t>(1, size / 40));
      std::uniform_int_distribution<int> us(0, 9);
      for (int64_t i = 0; i < size; i++) {
        const int sp = us(rng);
        answer[q].emplace_back(ui(rng) * 1000003, sp < 7 ? specials[sp] : float(us(rng)) * 0.25f);
      }
    }
    std::shuffle(answer[q].begin(), answer[q].end(), rng);
  }
  int64_t total = 0;
  for (auto& a : answer) {
    total += a.size();
  }
  std::vector<int64_t> all(p.n_queries);
  std::iota(all.begin(), all.end(), int64_t{0});
  rmm::device_uvector<int64_t> offsets(p.n_queries + 1, stream);
  rmm::device_uvector<int64_t> indices(std::max<int64_t>(total, 1), stream);
  rmm::device_uvector<float> distances(std::max<int64_t>(total, 1), stream);
  rmm::device_uvector<int64_t> nn(1, stream);
  rmm::device_uvector<range_status> status(p.n_queries, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(nn.data(), 0, sizeof(int64_t), stream.get()));
  fill_and_finalize(
    res,
    answer,
    all,
    {},
    uint64_t(total),
    raft::make_device_vector_view<int64_t, int64_t>(offsets.data(), p.n_queries + 1),
    raft::make_device_vector_view<int64_t, int64_t>(indices.data(), total),
    p.with_distances
      ? std::make_optional(raft::make_device_vector_view<float, int64_t>(distances.data(), total))
      : std::nullopt,
    raft::make_device_scalar_view<int64_t>(nn.data()),
    std::make_optional(
      raft::make_device_vector_view<range_status, int64_t>(status.data(), p.n_queries)),
    p.warp_push,
    13);
  auto ho = to_host(res, offsets.data(), p.n_queries + 1);
  auto hi = to_host(res, indices.data(), total);
  // distances only when requested: otherwise none is written
  auto hd = p.with_distances ? to_host(res, distances.data(), total) : std::vector<float>{};
  auto hs = to_host(res, status.data(), p.n_queries);
  ASSERT_EQ(ho[p.n_queries], total);
  for (int64_t q = 0; q < p.n_queries; q++) {
    ASSERT_EQ(hs[q], range_status::complete) << q;
    auto expected = answer[q];
    std::sort(expected.begin(), expected.end(), [](const auto& a, const auto& b) {
      return a.first < b.first ||
             (a.first == b.first && host_float_order(a.second) < host_float_order(b.second));
    });
    ASSERT_EQ(ho[q + 1] - ho[q], int64_t(expected.size())) << q;
    for (size_t k = 0; k < expected.size(); k++) {
      ASSERT_EQ(hi[ho[q] + k], expected[k].first) << q << " " << k;
      if (p.with_distances &&
          host_float_order(hd[ho[q] + k]) != host_float_order(expected[k].second)) {
        std::ostringstream os;
        for (size_t j = (k > 12 ? k - 12 : 0); j < std::min(expected.size(), k + 12); j++) {
          os << j << ": got " << hi[ho[q] + j] << " " << std::hex << host_float_order(hd[ho[q] + j])
             << " exp " << std::dec << expected[j].first << " " << std::hex
             << host_float_order(expected[j].second) << std::dec << "\n";
        }
        FAIL() << "row " << q << " size " << expected.size() << " at " << k << "\n" << os.str();
      }
    }
  }
}

INSTANTIATE_TEST_CASE_P(RangeDetail,
                        RangeFinalizeBuckets,
                        ::testing::Values(bucket_case{40, 0, true, false},
                                          bucket_case{40, 0, false, true},
                                          bucket_case{40, 1, true, true},
                                          bucket_case{40, 1, false, false},
                                          bucket_case{40, 2, true, false},
                                          bucket_case{2500, 0, true, true},
                                          bucket_case{1, 1, true, false}));

/**
 * The owning driver searches the queries that lost candidates again, each with the candidate
 * capacity it reported, until the result is the reference answer; a search that marks a query
 * incomplete without reporting a larger capacity is an error.
 */
TEST(RangeDetail, OwningDriver)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 256 * 1024 * 1024);
  const int64_t n_queries = 120;
  auto answer             = random_answer(n_queries, 5, 60);
  // the candidate capacity of the first call is 1000 (the index's default). Query 7 loses
  // candidates below a capacity of 5000; query 9 below 3000, and below 2000 it reports a need of
  // only 2000 (as when a level's input was itself truncated); query 11 below 2^20
  constexpr int64_t kDefault       = 1000;
  std::map<int64_t, int64_t> needs = {{7, 5000}, {9, 3000}, {11, int64_t{1} << 20}};
  std::map<int64_t, std::vector<int64_t>> searched_with;  // query -> candidate capacities
  int calls   = 0;
  auto search = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
    calls++;
    std::vector<int64_t> ids;
    if (subset != nullptr) {
      ids = to_host(res, subset, m);
      EXPECT_TRUE(std::is_sorted(ids.begin(), ids.end()));
    } else {
      ids.resize(n_queries);
      std::iota(ids.begin(), ids.end(), int64_t{0});
    }
    const int64_t band = out.band_capacity > 0 ? out.band_capacity : kDefault;
    std::map<int64_t, int64_t> incomplete;
    for (auto q : ids) {
      searched_with[q].push_back(band);
      if (auto it = needs.find(q); it != needs.end() && band < it->second) {
        incomplete[q] = (q == 9 && band < 2000) ? 2000 : it->second;
      }
    }
    fill_and_finalize(res,
                      answer,
                      ids,
                      incomplete,
                      uint64_t(out.capacity) + 10,
                      out.row_offsets_view(),
                      out.indices_view(),
                      std::make_optional(out.distances_view()),
                      out.n_neighbors_view(),
                      std::make_optional(out.status_view()),
                      false,
                      uint64_t(calls),
                      out.band_need);
    write_totals(res, answer, ids, out.total_neighbors);
  };
  auto out =
    raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 1 << 20);
  range_search_owning(res, n_queries, 500, search, out);
  EXPECT_GE(calls, 3);
  // every re-run of an incomplete query has exactly the capacity it reported (shared with the
  // queries of its class: 2000 and 3000 are not within a factor of 2 of 5000 and 2^20)
  EXPECT_EQ(searched_with[7].front(), kDefault);
  EXPECT_EQ(searched_with[7].back(), 5000);
  EXPECT_EQ(searched_with[9], (std::vector<int64_t>{kDefault, 2000, 3000}));
  EXPECT_EQ(searched_with[11], (std::vector<int64_t>{kDefault, int64_t{1} << 20}));
  auto st           = out.structure_view();
  auto ptr          = to_host(res, st.get_indptr().data(), n_queries + 1);
  const int64_t nnz = ptr[n_queries];
  auto ind          = to_host(res, st.get_indices().data(), nnz);
  auto val          = to_host(res, out.get_elements().data(), nnz);
  for (int64_t q = 0; q < n_queries; q++) {
    auto expected = answer[q];
    std::sort(expected.begin(), expected.end());
    ASSERT_EQ(ptr[q + 1] - ptr[q], int64_t(expected.size())) << q;
    for (size_t k = 0; k < expected.size(); k++) {
      ASSERT_EQ(ind[ptr[q] + k], expected[k].first);
      ASSERT_EQ(val[ptr[q] + k], expected[k].second);
    }
  }

  // an index that marks a query incomplete without reporting a larger capacity breaks the
  // contract (its re-runs could repeat forever)
  auto no_need = [&](const int64_t* subset, int64_t m, const range_outputs& o) {
    std::vector<int64_t> ids(n_queries);
    if (subset != nullptr) {
      ids = to_host(res, subset, m);
    } else {
      std::iota(ids.begin(), ids.end(), int64_t{0});
    }
    std::map<int64_t, int64_t> incomplete;
    for (auto q : ids) {
      if (q == 3) { incomplete[q] = o.band_capacity > 0 ? o.band_capacity : 1; }
    }
    fill_and_finalize(res,
                      answer,
                      ids,
                      incomplete,
                      uint64_t(o.capacity) + 10,
                      o.row_offsets_view(),
                      o.indices_view(),
                      std::make_optional(o.distances_view()),
                      o.n_neighbors_view(),
                      std::make_optional(o.status_view()),
                      false,
                      1,
                      o.band_need);
    write_totals(res, answer, ids, o.total_neighbors);
  };
  auto out2 =
    raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 1 << 20);
  EXPECT_THROW(range_search_owning(res, n_queries, 1 << 16, no_need, out2), raft::logic_error);
}

/**
 * A heavy-tailed answer: one row of more than 2^21 pairs (int64 offsets), a few of 10^5, many
 * small or empty, with the large rows incomplete in the first call; the owning result equals the
 * reference.
 */
TEST(RangeDetail, OwningDriverHeavyTail)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, int64_t{1} << 30);
  const int64_t n_queries                = 64;
  answer_t answer                        = random_answer(n_queries, 13, 8);
  const std::map<int64_t, int64_t> sizes = {
    {3, (int64_t{1} << 21) + 77}, {10, 100000}, {40, 250000}};
  for (auto [q, n] : sizes) {
    answer[q].clear();
    for (int64_t i = 0; i < n; i++) {
      answer[q].emplace_back(i * 3 + q, float(i % 1000) * 1e-3f);
    }
  }
  std::map<int64_t, int64_t> rounds_of;
  auto search = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
    std::vector<int64_t> ids(n_queries);
    if (subset != nullptr) {
      ids = to_host(res, subset, m);
    } else {
      std::iota(ids.begin(), ids.end(), int64_t{0});
    }
    // a query keeps its candidates once the capacity reaches its answer size
    const int64_t band = out.band_capacity > 0 ? out.band_capacity : 16384;
    std::map<int64_t, int64_t> incomplete;
    for (auto q : ids) {
      rounds_of[q]++;
      const auto n = static_cast<int64_t>(answer[q].size());
      if (n > band) { incomplete[q] = n; }
    }
    fill_and_finalize(res,
                      answer,
                      ids,
                      incomplete,
                      staging_capacity(res, out.capacity),
                      out.row_offsets_view(),
                      out.indices_view(),
                      std::make_optional(out.distances_view()),
                      out.n_neighbors_view(),
                      std::make_optional(out.status_view()),
                      false,
                      uint64_t(m),
                      out.band_need);
    write_totals(res, answer, ids, out.total_neighbors);
  };
  auto out =
    raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 1 << 30);
  range_search_owning(res, n_queries, 4096, search, out);
  for (auto [q, n] : sizes) {
    // the first call, the re-run with the exact capacity, and one with the exact pair count
    EXPECT_LE(rounds_of[q], 3) << q;
  }
  auto st  = out.structure_view();
  auto ptr = to_host(res, st.get_indptr().data(), n_queries + 1);
  auto ind = to_host(res, st.get_indices().data(), ptr[n_queries]);
  auto val = to_host(res, out.get_elements().data(), ptr[n_queries]);
  for (int64_t q = 0; q < n_queries; q++) {
    auto expected = answer[q];
    std::sort(expected.begin(), expected.end());
    ASSERT_EQ(ptr[q + 1] - ptr[q], int64_t(expected.size())) << q;
    for (size_t k = 0; k < expected.size(); k++) {
      ASSERT_EQ(ind[ptr[q] + k], expected[k].first) << q;
      ASSERT_EQ(val[ptr[q] + k], expected[k].second) << q;
    }
  }
}

/**
 * 64-bit slots: the first slot n_in may be past 2^31, and neither a count-only pass nor an append
 * allocates or touches slots before n_in.
 */
TEST(RangeDetail, LargeAbsoluteSlots)
{
  raft::resources res;
  auto stream      = raft::resource::get_cuda_stream(res);
  const int64_t nq = 9;
  auto answer      = random_answer(nq, 11, 20);
  std::vector<int64_t> all(nq);
  std::iota(all.begin(), all.end(), int64_t{0});
  int64_t total = 0;
  for (auto& r : answer) {
    total += r.size();
  }
  for (int64_t n_in :
       {int64_t(std::numeric_limits<int32_t>::max()) - 7, int64_t(3) << 30, int64_t(5) << 32}) {
    auto offs = raft::make_device_vector<int64_t, int64_t>(res, nq + 1);
    auto st   = raft::make_device_vector<range_status, int64_t>(res, nq);
    auto nn   = raft::make_device_scalar<int64_t>(res, n_in);
    rmm::device_uvector<int64_t> ibuf(total + 1, stream);
    rmm::device_uvector<float> dbuf(total + 1, stream);
    // the buffers hold slots [n_in, n_in + total]: a view shifted by -n_in, of which only slots
    // >= n_in are accessed (a count-only pass accesses none)
    int64_t* ibase = ibuf.data() - n_in;
    float* dbase   = dbuf.data() - n_in;
    fill_and_finalize(
      res,
      answer,
      all,
      {},
      uint64_t(total),
      offs.view(),
      raft::make_device_vector_view<int64_t, int64_t>(ibase, n_in),
      std::make_optional(raft::make_device_vector_view<float, int64_t>(dbase, n_in)),
      nn.view(),
      std::make_optional(st.view()),
      false,
      1);
    auto o      = to_host(res, offs.data_handle(), nq + 1);
    auto status = to_host(res, st.data_handle(), nq);
    ASSERT_EQ(o[0], n_in);
    EXPECT_EQ(to_host(res, nn.data_handle(), 1)[0], n_in + total);
    for (int64_t q = 0; q < nq; q++) {
      ASSERT_EQ(o[q + 1] - o[q], int64_t(answer[q].size()));
      EXPECT_EQ(status[q], answer[q].empty() ? range_status::complete : range_status::overflow);
    }
    // append with exactly the space needed
    raft::update_device(nn.data_handle(), &n_in, 1, stream);
    fill_and_finalize(
      res,
      answer,
      all,
      {},
      uint64_t(total),
      offs.view(),
      raft::make_device_vector_view<int64_t, int64_t>(ibase, n_in + total),
      std::make_optional(raft::make_device_vector_view<float, int64_t>(dbase, n_in + total)),
      nn.view(),
      std::make_optional(st.view()),
      true,
      2);
    auto ind = to_host(res, ibuf.data(), total);
    auto dst = to_host(res, dbuf.data(), total);
    status   = to_host(res, st.data_handle(), nq);
    for (int64_t q = 0; q < nq; q++) {
      ASSERT_EQ(status[q], range_status::complete);
      auto expected = answer[q];
      std::sort(expected.begin(), expected.end());
      for (size_t k = 0; k < expected.size(); k++) {
        ASSERT_EQ(ind[o[q] - n_in + k], expected[k].first);
        ASSERT_EQ(dst[o[q] - n_in + k], expected[k].second);
      }
    }
  }
}

/** Copies of one index (after extend with duplicate indices) come out ordered by distance. */
TEST(RangeDetail, DuplicateIndicesByDistance)
{
  raft::resources res;
  answer_t answer(3);
  answer[0] = {{5, 0.3f}, {5, 0.1f}, {2, 0.7f}, {9, 0.5f}, {5, 0.2f}, {9, 0.4f}};
  answer[1] = {{7, 0.9f}, {7, 0.9f}, {7, -0.f}, {7, 0.f}};
  answer[2] = {};
  const std::vector<std::vector<std::pair<int64_t, float>>> expected = {
    {{2, 0.7f}, {5, 0.1f}, {5, 0.2f}, {5, 0.3f}, {9, 0.4f}, {9, 0.5f}},
    {{7, -0.f}, {7, 0.f}, {7, 0.9f}, {7, 0.9f}},
    {}};
  const int64_t total      = 10;
  std::vector<int64_t> all = {0, 1, 2};
  std::vector<int64_t> first_ind;
  std::vector<uint32_t> first_bits;
  for (uint64_t seed = 1; seed <= 6; seed++) {
    auto offs = raft::make_device_vector<int64_t, int64_t>(res, 4);
    auto inds = raft::make_device_vector<int64_t, int64_t>(res, total);
    auto dsts = raft::make_device_vector<float, int64_t>(res, total);
    auto nn   = raft::make_device_scalar<int64_t>(res, 0);
    fill_and_finalize(res,
                      answer,
                      all,
                      {},
                      total,
                      offs.view(),
                      inds.view(),
                      std::make_optional(dsts.view()),
                      nn.view(),
                      std::nullopt,
                      seed % 2 == 0,
                      seed);
    auto o   = to_host(res, offs.data_handle(), 4);
    auto ind = to_host(res, inds.data_handle(), total);
    auto dst = to_host(res, dsts.data_handle(), total);
    std::vector<uint32_t> bits(total);
    std::memcpy(bits.data(), dst.data(), total * sizeof(float));
    for (int q = 0; q < 3; q++) {
      ASSERT_EQ(o[q + 1] - o[q], int64_t(expected[q].size()));
      for (size_t k = 0; k < expected[q].size(); k++) {
        EXPECT_EQ(ind[o[q] + k], expected[q][k].first) << "seed " << seed;
        EXPECT_EQ(std::signbit(dst[o[q] + k]), std::signbit(expected[q][k].second));
        EXPECT_EQ(dst[o[q] + k], expected[q][k].second) << "seed " << seed;
      }
    }
    if (seed == 1) {
      first_ind  = ind;
      first_bits = bits;
    } else {
      EXPECT_EQ(ind, first_ind);
      EXPECT_EQ(bits, first_bits);  // the same bits whatever the push order
    }
  }
}

/**
 * Centroid scores against fp64 over several 64 x 64 tiles and a dimension that is not a multiple
 * of the 16-element stage, and batch invariance: a query's scores are the same bits alone, in a
 * batch, or at another position.
 */
TEST(RangeDetail, CentroidScoresTilesAndBatchInvariance)
{
  raft::resources res;
  auto stream      = raft::resource::get_cuda_stream(res);
  const int64_t nq = 150, nl = 200, dim = 70;
  auto hq = random_floats(nq * dim, 21);
  auto hc = random_floats(nl * dim, 22, -2.f, 2.f);
  auto dq = to_device(res, hq);
  auto dc = to_device(res, hc);
  rmm::device_uvector<float> all(nq * nl, stream);
  auto centers = raft::make_device_matrix_view<const float, int64_t>(dc.data(), nl, dim);
  compute_centroid_scores(res,
                          raft::make_device_matrix_view<const float, int64_t>(dq.data(), nq, dim),
                          centers,
                          all.data());
  auto s         = to_host(res, all.data(), nq * nl);
  const double u = 0x1p-24, gamma = dim * u / (1 - dim * u);
  for (int64_t q = 0; q < nq; q++) {
    for (int64_t l = 0; l < nl; l++) {
      double ip = 0, aip = 0;
      for (int64_t d = 0; d < dim; d++) {
        const double p = double(hq[q * dim + d]) * hc[l * dim + d];
        ip += p;
        aip += std::abs(p);
      }
      ASSERT_LE(std::abs(double(s[q * nl + l]) - ip), gamma * aip + 1e-30) << q << " " << l;
    }
  }
  for (auto [q0, b] : std::vector<std::pair<int64_t, int64_t>>{{0, 1},
                                                               {63, 1},
                                                               {64, 1},
                                                               {149, 1},
                                                               {50, 37},
                                                               {1, 128},
                                                               {3, 2},
                                                               {7, 3},
                                                               {20, 5},
                                                               {33, 8},
                                                               {90, 13},
                                                               {134, 16},
                                                               {120, 17}}) {
    rmm::device_uvector<float> part(b * nl, stream);
    compute_centroid_scores(
      res,
      raft::make_device_matrix_view<const float, int64_t>(dq.data() + q0 * dim, b, dim),
      centers,
      part.data());
    auto h = to_host(res, part.data(), b * nl);
    ASSERT_EQ(std::memcmp(h.data(), s.data() + q0 * nl, b * nl * sizeof(float)), 0)
      << "batch [" << q0 << ", " << q0 + b << ")";
  }
}

/**
 * Small batches (at most kSkinnyMaxQueries queries) take the fused one-thread-per-list kernel for
 * the scores, |q|^2, the center norms and the probe decisions; every query must get the same
 * scores, |q|^2 and probe bits as in a large batch (the tiled kernels), and the norms computed by
 * the planner must be those of compute_row_norms, bit for bit.
 */
TEST(RangeDetail, SmallBatchProbeMatchesLargeBatch)
{
  raft::resources res;
  auto stream       = raft::resource::get_cuda_stream(res);
  const int64_t nq  = 40;
  const int64_t nl  = 1100;
  const int64_t dim = 100;
  auto hq           = random_floats(nq * dim, 31);
  auto hc           = random_floats(nl * dim, 32, -1.5f, 1.5f);
  std::mt19937_64 rng(33);
  std::vector<uint32_t> sizes(nl);
  for (auto& s : sizes) {
    s = std::uniform_int_distribution<int>(0, 6)(rng) == 0
          ? 0
          : std::uniform_int_distribution<uint32_t>(1, 500)(rng);
  }
  const int64_t total_rows = std::accumulate(sizes.begin(), sizes.end(), int64_t{0});
  auto dq                  = to_device(res, hq);
  auto dc                  = to_device(res, hc);
  auto ds                  = to_device(res, sizes);
  rmm::device_uvector<float> dn(nl, stream);
  auto centers = raft::make_device_matrix_view<const float, int64_t>(dc.data(), nl, dim);
  compute_row_norms(res, centers, raft::make_device_vector_view<float, int64_t>(dn.data(), nl));
  auto hn         = to_host(res, dn.data(), nl);
  const int words = (nl + 31) / 32;
  auto ws         = raft::resource::get_workspace_resource_ref(res);
  for (auto metric : {DistanceType::InnerProduct,
                      DistanceType::CosineExpanded,
                      DistanceType::L2Expanded,
                      DistanceType::L2SqrtExpanded}) {
    std::vector<float> radii(nq), margins(nq);
    for (int64_t q = 0; q < nq; q++) {
      radii[q]   = metric == DistanceType::InnerProduct     ? 0.5f
                   : metric == DistanceType::CosineExpanded ? 0.8f
                   : metric == DistanceType::L2Expanded     ? 30.f
                                                            : 5.5f;
      margins[q] = std::uniform_real_distribution<float>(0.f, 1.5f)(rng);
    }
    auto dr = to_device(res, radii);
    auto dm = to_device(res, margins);
    probe_plan_params pp;
    pp.rows_per_unit    = 128;
    pp.queries_per_unit = 8;
    std::vector<float> hsp(nl);
    for (auto& v : hsp) {
      v = std::uniform_real_distribution<float>(0.05f, 1.f)(rng);
    }
    auto dsp             = to_device(res, hsp);
    const float* spreads = nullptr;
    auto plan_of         = [&](int64_t q0, int64_t b, bool norms) {
      auto plan = std::make_unique<probe_plan>(res, b, nl, total_rows, pp, ws);
      make_probe_plan(
        res,
        metric,
        raft::make_device_matrix_view<const float, int64_t>(dq.data() + q0 * dim, b, dim),
        centers,
        raft::make_device_vector_view<const float, int64_t>(dn.data(), norms ? nl : 0),
        raft::make_device_vector_view<const uint32_t, int64_t>(ds.data(), nl),
        raft::make_device_vector_view<const float, int64_t>(dr.data() + q0, b),
        std::make_optional(raft::make_device_vector_view<const float, int64_t>(dm.data() + q0, b)),
        *plan,
        spreads);
      return plan;
    };
    // |q|^2 is computed (and written) for the L2 metrics only
    const bool l2 = metric == DistanceType::L2Expanded || metric == DistanceType::L2SqrtExpanded;
    for (bool cap : {false, true}) {
      spreads          = cap ? dsp.data() : nullptr;
      auto big         = plan_of(0, nq, true);
      auto big_scores  = to_host(res, big->centroid_scores.data(), nq * nl);
      auto big_mask    = to_host(res, big->probe_mask.data(), nq * words);
      auto big_sqnorms = l2 ? to_host(res, big->query_sqnorms.data(), nq) : std::vector<float>{};
      for (auto [q0, b] : std::vector<std::pair<int64_t, int64_t>>{
             {0, 1}, {5, 2}, {9, 3}, {12, 4}, {17, 7}, {24, 8}, {1, 13}, {24, 16}}) {
        for (bool norms : {true, false}) {
          auto small  = plan_of(q0, b, norms);
          auto scores = to_host(res, small->centroid_scores.data(), b * nl);
          auto mask   = to_host(res, small->probe_mask.data(), b * words);
          auto counts = to_host(res, small->list_query_counts.data(), nl);
          ASSERT_EQ(std::memcmp(scores.data(), big_scores.data() + q0 * nl, b * nl * sizeof(float)),
                    0)
            << int(metric) << " [" << q0 << ", +" << b << ")";
          ASSERT_EQ(std::memcmp(mask.data(), big_mask.data() + q0 * words, b * words * 4), 0)
            << int(metric) << " [" << q0 << ", +" << b << ") norms " << norms;
          if (l2) {
            auto sq = to_host(res, small->query_sqnorms.data(), b);
            ASSERT_EQ(std::memcmp(sq.data(), big_sqnorms.data() + q0, b * sizeof(float)), 0);
          }
          if (!norms) {
            auto pn = to_host(res, small->center_norms.data(), nl);
            ASSERT_EQ(std::memcmp(pn.data(), hn.data(), nl * sizeof(float)), 0);
          }
          for (int64_t l = 0; l < nl; l++) {
            int32_t c = 0;
            for (int64_t q = 0; q < b; q++) {
              c += (mask[q * words + l / 32] >> (l % 32)) & 1u;
            }
            ASSERT_EQ(counts[l], c) << l;
          }
        }
      }
    }
  }
}

/**
 * The owning driver with a small staging budget: the re-runs are split into calls that fit in it,
 * and a query with more pairs than one call can stage is an error.
 */
TEST(RangeDetail, OwningDriverChunks)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 2 * 1024 * 1024);
  const int64_t budget = int64_t(staging_capacity(res, std::numeric_limits<int64_t>::max()));
  ASSERT_GT(budget, 1000);
  const int64_t n_queries = 200;
  auto answer             = random_answer(n_queries, 9, int(3 * budget / n_queries));
  int calls               = 0;
  auto search             = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
    calls++;
    std::vector<int64_t> ids;
    if (subset != nullptr) {
      ids = to_host(res, subset, m);
    } else {
      ids.resize(n_queries);
      std::iota(ids.begin(), ids.end(), int64_t{0});
    }
    int64_t pairs = 0;
    for (auto q : ids) {
      pairs += answer[q].size();
    }
    if (subset != nullptr) { EXPECT_LE(pairs, budget) << "a re-run that does not fit"; }
    fill_and_finalize(res,
                      answer,
                      ids,
                                  {},
                      staging_capacity(res, out.capacity),
                      out.row_offsets_view(),
                      out.indices_view(),
                      std::make_optional(out.distances_view()),
                      out.n_neighbors_view(),
                      std::make_optional(out.status_view()),
                      false,
                      uint64_t(calls));
    write_totals(res, answer, ids, out.total_neighbors);
  };
  auto out =
    raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 1 << 20);
  range_search_owning(res, n_queries, 100, search, out);
  EXPECT_GE(calls, 3);  // the first call, then at least two chunks
  auto st  = out.structure_view();
  auto ptr = to_host(res, st.get_indptr().data(), n_queries + 1);
  auto ind = to_host(res, st.get_indices().data(), ptr[n_queries]);
  for (int64_t q = 0; q < n_queries; q++) {
    auto expected = answer[q];
    std::sort(expected.begin(), expected.end());
    ASSERT_EQ(ptr[q + 1] - ptr[q], int64_t(expected.size())) << q;
    for (size_t k = 0; k < expected.size(); k++) {
      ASSERT_EQ(ind[ptr[q] + k], expected[k].first);
    }
  }
  // one query with more pairs than one call can stage
  answer_t big(1);
  for (int64_t i = 0; i < budget + 10; i++) {
    big[0].emplace_back(i, 0.f);
  }
  answer       = big;
  auto search1 = [&](const int64_t*, int64_t, const range_outputs& o) {
    std::vector<int64_t> ids = {0};
    fill_and_finalize(res,
                      answer,
                      ids,
                      {},
                      staging_capacity(res, o.capacity),
                      o.row_offsets_view(),
                      o.indices_view(),
                      std::make_optional(o.distances_view()),
                      o.n_neighbors_view(),
                      std::make_optional(o.status_view()),
                      false,
                      1);
    write_totals(res, answer, ids, o.total_neighbors);
  };
  auto out1 = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, 1, 1 << 30);
  EXPECT_THROW(range_search_owning(res, 1, 10, search1, out1), raft::logic_error);
}

/**
 * The owning driver when a call's staging is smaller than the free workspace implies (the search
 * halved it after an allocation failure, see make_pair_sink): several large queries packed into
 * one call, whose pairs interleave, complete no row there. Once the search reports the staging it
 * got, the next calls are packed to it and every query completes; without the report, the same
 * calls repeat until the driver gives up.
 */
TEST(RangeDetail, OwningDriverShrunkStaging)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 8 * 1024 * 1024);
  const int64_t budget = int64_t(staging_capacity(res, std::numeric_limits<int64_t>::max()));
  const int64_t got    = budget / 4;  // the staging a call gets
  ASSERT_GT(got, 1000);
  const int64_t n_queries = 4;
  // each query more than half of the staging a call gets, all of them less than the budget
  answer_t answer(n_queries);
  for (int64_t q = 0; q < n_queries; q++) {
    for (int64_t i = 0; i < got * 6 / 10; i++) {
      answer[q].emplace_back(q * got + i, float(i % 97));
    }
  }
  for (bool report : {true, false}) {
    SCOPED_TRACE(::testing::Message() << "staging reported: " << report);
    int calls   = 0;
    auto search = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
      calls++;
      std::vector<int64_t> ids;
      if (subset != nullptr) {
        ids = to_host(res, subset, m);
      } else {
        ids.resize(n_queries);
        std::iota(ids.begin(), ids.end(), int64_t{0});
      }
      if (report && out.staged != nullptr) { *out.staged = got; }
      fill_and_finalize(res,
                        answer,
                        ids,
                        {},
                        uint64_t(got),
                        out.row_offsets_view(),
                        out.indices_view(),
                        std::make_optional(out.distances_view()),
                        out.n_neighbors_view(),
                        std::make_optional(out.status_view()),
                        false,
                        uint64_t(calls));
      write_totals(res, answer, ids, out.total_neighbors);
    };
    auto out = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(
      res, n_queries, n_queries * got);
    if (!report) {
      EXPECT_THROW(range_search_owning(res, n_queries, n_queries * got, search, out),
                   raft::logic_error);
      continue;
    }
    range_search_owning(res, n_queries, n_queries * got, search, out);
    EXPECT_EQ(calls, 1 + n_queries);  // the first call, then one query per call
    auto st  = out.structure_view();
    auto ptr = to_host(res, st.get_indptr().data(), n_queries + 1);
    auto ind = to_host(res, st.get_indices().data(), ptr[n_queries]);
    for (int64_t q = 0; q < n_queries; q++) {
      auto expected = answer[q];
      std::sort(expected.begin(), expected.end());
      ASSERT_EQ(ptr[q + 1] - ptr[q], int64_t(expected.size())) << q;
      for (size_t k = 0; k < expected.size(); k++) {
        ASSERT_EQ(ind[ptr[q] + k], expected[k].first);
      }
    }
  }
}

/**
 * A halving can fall below what the memory holds: a staging of 7 pairs that cannot be allocated
 * is halved to 3, while 4 would fit. The driver packs several queries to the 3 pairs it got, but
 * still searches a query of 4 pairs alone, where its staging (4) is allocated and the row
 * completes (the search below allocates its staging like make_pair_sink: the request, at most the
 * call's slots and the workspace's 17 pairs, halved while above the 4 the device holds).
 */
TEST(RangeDetail, OwningDriverHalvedBelowARow)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 8 * 1024 * 1024);
  constexpr int64_t kWorkspace = 17, kDevice = 4;
  const answer_t answer = {
    {{10, 0.5f}, {11, 0.25f}, {12, 0.75f}, {13, 0.125f}}, {{20, 0.5f}, {21, 0.25f}}, {{30, 0.5f}}};
  const int64_t n_queries = int64_t(answer.size());
  std::vector<int64_t> requested;
  auto search = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
    std::vector<int64_t> ids;
    if (subset != nullptr) {
      ids = to_host(res, subset, m);
    } else {
      ids.resize(n_queries);
      std::iota(ids.begin(), ids.end(), int64_t{0});
    }
    const int64_t want = std::min(out.capacity, kWorkspace);
    int64_t got        = want;
    while (got > kDevice) {
      got /= 2;
    }
    requested.push_back(want);
    if (got < want && out.staged != nullptr) { *out.staged = got; }
    fill_and_finalize(res,
                      answer,
                      ids,
                      {},
                      uint64_t(got),
                      out.row_offsets_view(),
                      out.indices_view(),
                      std::make_optional(out.distances_view()),
                      out.n_neighbors_view(),
                      std::make_optional(out.status_view()),
                      false,
                      uint64_t(requested.size()));
    write_totals(res, answer, ids, out.total_neighbors);
  };
  auto out = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 7);
  range_search_owning(res, n_queries, 7, search, out);
  ASSERT_GE(requested.size(), 2u);
  EXPECT_EQ(requested[0], 7);  // halved to 3
  EXPECT_EQ(requested[1], 4);  // query 0 alone
  auto st  = out.structure_view();
  auto ptr = to_host(res, st.get_indptr().data(), n_queries + 1);
  auto ind = to_host(res, st.get_indices().data(), ptr[n_queries]);
  for (int64_t q = 0; q < n_queries; q++) {
    auto expected = answer[q];
    std::sort(expected.begin(), expected.end());
    ASSERT_EQ(ptr[q + 1] - ptr[q], int64_t(expected.size())) << q;
    for (size_t k = 0; k < expected.size(); k++) {
      ASSERT_EQ(ind[ptr[q] + k], expected[k].first);
    }
  }
}

/**
 * The owning driver with the best pairs: a call stages all of its queries' pairs, so the queries
 * whose pairs did not fit are searched again in calls whose pairs fit, with output slots for their
 * (capped) rows only; the merged rows are the best pairs, with their counts.
 */
TEST(RangeDetail, OwningDriverBest)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 2 * 1024 * 1024);
  auto stream          = raft::resource::get_cuda_stream(res);
  const int64_t budget = int64_t(best_staging_capacity(res, std::numeric_limits<int64_t>::max()));
  ASSERT_GT(budget, 1000);
  ASSERT_LT(budget, int64_t(staging_capacity(res, std::numeric_limits<int64_t>::max())));
  const int64_t n_queries = 200;
  auto answer             = random_answer(n_queries, 19, int(5 * budget / n_queries));
  for (int64_t k : {int64_t{0}, int64_t{5}}) {
    SCOPED_TRACE(::testing::Message() << "max_k " << k);
    auto slots_of = [&](int64_t q) {
      const auto n = static_cast<int64_t>(answer[q].size());
      return k > 0 ? std::min(n, k) : n;
    };
    int calls   = 0;
    auto search = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
      calls++;
      std::vector<int64_t> ids;
      if (subset != nullptr) {
        ids = to_host(res, subset, m);
      } else {
        ids.resize(n_queries);
        std::iota(ids.begin(), ids.end(), int64_t{0});
      }
      int64_t pairs = 0, slots = 0;
      for (auto q : ids) {
        pairs += answer[q].size();
        slots += slots_of(q);
      }
      if (subset != nullptr) {
        EXPECT_LE(pairs, budget) << "a re-run that does not fit";
        EXPECT_EQ(out.capacity, std::max<int64_t>(slots, 1)) << "a re-run's output slots";
      }
      cap_case cap;
      cap.max_k  = uint64_t(k);
      cap.totals = out.total_neighbors;
      cap.best   = true;
      cap.bounds = out.best_bound;
      fill_and_finalize(res,
                        answer,
                        ids,
                        {},
                        best_staging_capacity(res, out.capacity),
                        out.row_offsets_view(),
                        out.indices_view(),
                        std::make_optional(out.distances_view()),
                        out.n_neighbors_view(),
                        std::make_optional(out.status_view()),
                        false,
                        uint64_t(calls),
                        out.band_need,
                        cap);
    };
    auto out =
      raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 1 << 20);
    rmm::device_uvector<int64_t> totals(n_queries, stream);
    range_search_owning(res, n_queries, 100, search, out, k, totals.data(), nullptr, true);
    EXPECT_GE(calls, 3);  // the first call, then at least two chunks
    auto st  = out.structure_view();
    auto ptr = to_host(res, st.get_indptr().data(), n_queries + 1);
    auto ind = to_host(res, st.get_indices().data(), ptr[n_queries]);
    auto val = to_host(res, out.get_elements().data(), ptr[n_queries]);
    auto tot = to_host(res, totals.data(), n_queries);
    for (int64_t q = 0; q < n_queries; q++) {
      const auto want = best_first(answer[q], false);
      ASSERT_EQ(ptr[q + 1] - ptr[q], slots_of(q)) << q;
      EXPECT_EQ(tot[q], int64_t(answer[q].size())) << q;
      for (int64_t i = 0; i < slots_of(q); i++) {
        ASSERT_EQ(ind[ptr[q] + i], want[i].first) << q;
        ASSERT_EQ(val[ptr[q] + i], want[i].second) << q;
      }
    }
  }
}

/**
 * The owning driver with the best pairs, for queries whose call drops one of their best pairs
 * before ranking (a failed code bound of the bit-plane pruning: `incomplete` with no candidate
 * need). They are searched again with `exact_rank`; a re-run that then loses candidates takes the
 * candidate-capacity path, still with `exact_rank`; and an `exact_rank` call that drops a best pair
 * again is an error.
 */
TEST(RangeDetail, OwningDriverBestUnranked)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 16 * 1024 * 1024);
  auto stream             = raft::resource::get_cuda_stream(res);
  const int64_t n_queries = 60, k = 5;
  auto answer = random_answer(n_queries, 23, 12);
  std::set<int64_t> unranked;
  for (int64_t q = 0; q < n_queries; q += 3) {
    if (int64_t(answer[q].size()) < k) { unranked.insert(q); }
  }
  ASSERT_GE(unranked.size(), 3u);
  const int64_t band_query = *unranked.begin();  // its first exact_rank call loses candidates
  for (bool fail_again : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "fail again " << fail_again);
    std::map<int64_t, int> exact_calls;
    int calls   = 0;
    auto search = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
      calls++;
      std::vector<int64_t> ids;
      if (subset != nullptr) {
        ids = to_host(res, subset, m);
      } else {
        ids.resize(n_queries);
        std::iota(ids.begin(), ids.end(), int64_t{0});
      }
      std::map<int64_t, int64_t> lost;
      cap_case cap;
      cap.max_k  = uint64_t(k);
      cap.totals = out.total_neighbors;
      cap.best   = true;
      cap.bounds = out.best_bound;
      for (auto q : ids) {
        if (out.exact_rank) {
          EXPECT_EQ(unranked.count(q), 1u) << "an exact_rank call of a ranked query " << q;
          const int c = ++exact_calls[q];
          if (fail_again) {
            cap.pruned[q] = 1;
          } else if (q == band_query && c == 1) {
            lost[q] = 2 * out.band_capacity + 64;
          }
        } else if (unranked.count(q) != 0) {
          cap.pruned[q] = 1;
        }
      }
      fill_and_finalize(res,
                        answer,
                        ids,
                        lost,
                        best_staging_capacity(res, out.capacity),
                        out.row_offsets_view(),
                        out.indices_view(),
                        std::make_optional(out.distances_view()),
                        out.n_neighbors_view(),
                        std::make_optional(out.status_view()),
                        false,
                        uint64_t(calls),
                        out.band_need,
                        cap);
    };
    auto out =
      raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 1 << 20);
    rmm::device_uvector<int64_t> totals(n_queries, stream);
    if (fail_again) {
      EXPECT_THROW(
        range_search_owning(res, n_queries, 100, search, out, k, totals.data(), nullptr, true),
        raft::logic_error);
      continue;
    }
    range_search_owning(res, n_queries, 100, search, out, k, totals.data(), nullptr, true);
    for (auto q : unranked) {
      EXPECT_EQ(exact_calls[q], q == band_query ? 2 : 1) << q;
    }
    auto st  = out.structure_view();
    auto ptr = to_host(res, st.get_indptr().data(), n_queries + 1);
    auto ind = to_host(res, st.get_indices().data(), ptr[n_queries]);
    auto val = to_host(res, out.get_elements().data(), ptr[n_queries]);
    auto tot = to_host(res, totals.data(), n_queries);
    for (int64_t q = 0; q < n_queries; q++) {
      const auto want = best_first(answer[q], false);
      const auto len  = std::min<int64_t>(int64_t(answer[q].size()), k);
      ASSERT_EQ(ptr[q + 1] - ptr[q], len) << q;
      EXPECT_EQ(tot[q], int64_t(answer[q].size())) << q;
      for (int64_t i = 0; i < len; i++) {
        ASSERT_EQ(ind[ptr[q] + i], want[i].first) << q;
        ASSERT_EQ(val[ptr[q] + i], want[i].second) << q;
      }
    }
  }
}

/**
 * The owning driver with the best pairs under a cap, for a query with more pairs than one call can
 * stage: its first call overflows, the call keeps max_k of its pairs and returns their bound, and
 * the re-run with it stages only the pairs that can be among the best, so the query completes with
 * its best rows and exact count. Without a cap, a row of more pairs than one call can stage is
 * still an error.
 */
TEST(RangeDetail, OwningDriverBestHeavyQuery)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 2 * 1024 * 1024);
  auto stream          = raft::resource::get_cuda_stream(res);
  const int64_t budget = int64_t(best_staging_capacity(res, std::numeric_limits<int64_t>::max()));
  const int64_t n_queries = 30;
  auto answer             = random_answer(n_queries, 23, 40);
  answer[0].clear();
  std::mt19937_64 rng(5);
  for (int64_t i = 0; i < 3 * budget; i++) {
    answer[0].emplace_back(int64_t{7} * i + 3, std::uniform_real_distribution<float>(0, 1)(rng));
  }
  for (int64_t k : {int64_t{1}, int64_t{10}, int64_t{0}}) {
    SCOPED_TRACE(::testing::Message() << "max_k " << k);
    int calls   = 0;
    auto search = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
      calls++;
      std::vector<int64_t> ids;
      if (subset != nullptr) {
        ids = to_host(res, subset, m);
      } else {
        ids.resize(n_queries);
        std::iota(ids.begin(), ids.end(), int64_t{0});
      }
      cap_case cap;
      cap.max_k  = uint64_t(k);
      cap.totals = out.total_neighbors;
      cap.best   = true;
      cap.bounds = out.best_bound;
      fill_and_finalize(res,
                        answer,
                        ids,
                        {},
                        best_staging_capacity(res, out.capacity),
                        out.row_offsets_view(),
                        out.indices_view(),
                        std::make_optional(out.distances_view()),
                        out.n_neighbors_view(),
                        std::make_optional(out.status_view()),
                        false,
                        uint64_t(calls),
                        out.band_need,
                        cap);
    };
    auto out =
      raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 1 << 20);
    rmm::device_uvector<int64_t> totals(n_queries, stream);
    if (k == 0) {
      EXPECT_THROW(
        range_search_owning(res, n_queries, 100, search, out, k, totals.data(), nullptr, true),
        raft::logic_error);
      continue;
    }
    range_search_owning(res, n_queries, 100, search, out, k, totals.data(), nullptr, true);
    EXPECT_GE(calls, 2);  // the first call overflows; query 0 is searched again with its bound
    auto st  = out.structure_view();
    auto ptr = to_host(res, st.get_indptr().data(), n_queries + 1);
    auto ind = to_host(res, st.get_indices().data(), ptr[n_queries]);
    auto val = to_host(res, out.get_elements().data(), ptr[n_queries]);
    auto tot = to_host(res, totals.data(), n_queries);
    for (int64_t q = 0; q < n_queries; q++) {
      const auto want = best_first(answer[q], false);
      const auto len  = std::min<int64_t>(int64_t(want.size()), k);
      ASSERT_EQ(ptr[q + 1] - ptr[q], len) << q;
      EXPECT_EQ(tot[q], int64_t(answer[q].size())) << q;
      for (int64_t i = 0; i < len; i++) {
        ASSERT_EQ(ind[ptr[q] + i], want[i].first) << q;
        ASSERT_EQ(val[ptr[q] + i], want[i].second) << q;
      }
    }
  }
}

/**
 * A device memory resource (cudaMalloc) whose allocations fail with rmm::out_of_memory on demand,
 * while armed: those of at least `fail_at_least` bytes, and the next one after `fail_next`. Copies
 * share their state.
 */
class failing_resource {
 public:
  struct state {
    bool armed           = false;
    size_t fail_at_least = 0;  ///< 0: none
    bool fail_next       = false;
    int64_t failed_large = 0;
    int64_t failed_next  = 0;
  };

  void* allocate(cuda::stream_ref, std::size_t bytes, std::size_t)
  {
    auto& s = *state_;
    if (s.armed && s.fail_next) {
      s.fail_next = false;
      s.failed_next++;
      throw rmm::out_of_memory("failing_resource: the allocation after fail_next");
    }
    if (s.armed && s.fail_at_least > 0 && bytes >= s.fail_at_least) {
      s.failed_large++;
      throw rmm::out_of_memory("failing_resource: a large allocation");
    }
    void* p = nullptr;
    RAFT_CUDA_TRY(cudaMalloc(&p, std::max<std::size_t>(bytes, 1)));
    return p;
  }
  void deallocate(cuda::stream_ref, void* p, std::size_t, std::size_t) noexcept { cudaFree(p); }
  void* allocate_sync(std::size_t bytes, std::size_t alignment)
  {
    return allocate(cuda::stream_ref{cudaStream_t{nullptr}}, bytes, alignment);
  }
  void deallocate_sync(void* p, std::size_t bytes, std::size_t alignment) noexcept
  {
    deallocate(cuda::stream_ref{cudaStream_t{nullptr}}, p, bytes, alignment);
  }
  [[nodiscard]] bool operator==(failing_resource const& o) const noexcept
  {
    return state_ == o.state_;
  }
  [[nodiscard]] bool operator!=(failing_resource const& o) const noexcept
  {
    return state_ != o.state_;
  }
  constexpr friend void get_property(failing_resource const&, cuda::mr::device_accessible) noexcept
  {
  }
  [[nodiscard]] auto get() const -> state& { return *state_; }

 private:
  std::shared_ptr<state> state_ = std::make_shared<state>();
};
static_assert(cuda::mr::resource_with<failing_resource, cuda::mr::device_accessible>);

namespace {

/** The rows of an owning CSR result on the host: offsets, indices and distances. */
auto owning_rows(raft::resources const& res,
                 raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& out,
                 int64_t n_queries)
  -> std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<float>>
{
  auto st  = out.structure_view();
  auto ptr = to_host(res, st.get_indptr().data(), n_queries + 1);
  return {ptr,
          to_host(res, st.get_indices().data(), ptr[n_queries]),
          to_host(res, out.get_elements().data(), ptr[n_queries])};
}

/** Expects the rows of `got` to be the answer: each query's pairs sorted by index. */
void expect_answer(
  const std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<float>>& got,
  const answer_t& answer)
{
  const auto& [ptr, ind, val] = got;
  for (size_t q = 0; q < answer.size(); q++) {
    auto expected = answer[q];
    std::sort(expected.begin(), expected.end());
    ASSERT_EQ(ptr[q + 1] - ptr[q], int64_t(expected.size())) << q;
    for (size_t k = 0; k < expected.size(); k++) {
      ASSERT_EQ(ind[ptr[q] + k], expected[k].first) << q;
      ASSERT_EQ(val[ptr[q] + k], expected[k].second) << q;
    }
  }
}

}  // namespace

/**
 * The owning driver's workspace holds one call's buffers at a time: at the entry of every call,
 * exactly that call's outputs and, while a query that lost candidates waits to be searched again,
 * the rows already complete (in their call's slots for the first call and for a later call whose
 * rows fill at least half of its slots, else in a copy of 12 bytes per pair). The queries that
 * lost candidates are searched again first; once every row length is known, rows go straight into
 * the result. Nothing stays in the workspace, and the rows are a single call's, bit for bit.
 */
TEST(RangeDetail, OwningDriverHoldsOneCall)
{
  rmm::mr::cuda_memory_resource upstream;
  rmm::mr::statistics_resource_adaptor stats{upstream};
  raft::resources res;
  raft::resource::set_workspace_resource(
    res, cuda::mr::any_device_resource{cuda::mr::device_resource_ref{stats}}, size_t{256} << 20);
  const int64_t n_queries    = 150;
  const auto answer          = random_answer(n_queries, 29, 300);
  constexpr int64_t kDefault = 1000;
  // A first call of 2000 slots completes no row with pairs here: its pair sink (2010 pairs)
  // overflows, and every such row within its slots lost some. A first call of 100000 slots holds
  // every row and fills less than half of them (150 rows of at most 300 pairs).
  struct driver_case {
    int64_t hint;
    std::map<int64_t, int64_t> needs;  ///< the candidate capacity the queries that lose them need
    bool grow;  ///< a query reports at most 4 times the capacity it was searched with as its need
    int min_kept, max_kept;  ///< calls whose rows wait in their outputs
    int compacted;           ///< calls whose rows wait in a copy
    int min_calls;
    std::vector<int64_t> second;  ///< the queries of the second call (searched first in a pass)
  };
  const std::vector<driver_case> cases{
    // no query loses candidates: every row length is known after the first call
    {2000, {}, false, 0, 0, 0, 2, {}},
    // queries 3 and 70 lose candidates: the two are searched again first, then the queries that
    // overflowed go straight into the result (the first call completed none, so nothing waits)
    {2000, {{3, 4000}, {70, 4000}}, false, 0, 0, 0, 3, {3, 70}},
    // a first call that holds every row, kept all the same; query 3 is searched again (4000)
    // before query 70 (100000): its row (2c + 64 slots for c pairs) waits in a copy. This case
    // carries the check that a kept call's rows are not copied (12 bytes per slot, not per pair)
    {100000, {{3, 4000}, {70, 100000}}, false, 1, 1, 1, 3, {3}},
    // query 70 loses candidates in several passes (4000, 16000, 64000, then 100000): the rows of
    // the queries that overflowed (their exact counts: full calls) wait in their call's outputs
    {2000, {{70, 100000}}, true, 1, 1 << 20, 0, 6, {70}},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(::testing::Message()
                 << "capacity hint " << c.hint << ", queries losing candidates " << c.needs.size()
                 << ", growing " << c.grow);
    std::set<int64_t> unknown;  // queries whose row length the driver does not know yet
    for (int64_t q = 0; q < n_queries; q++) {
      unknown.insert(q);
    }
    int64_t waiting = 0;  // bytes of the rows completed by earlier calls, while they wait
    int calls = 0, kept = 0, compacted = 0;
    auto search = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
      calls++;
      const auto held = stats.get_bytes_counter().value;
      int64_t want    = int64_t(kOwningSlotBytes) * out.capacity + int64_t(kOwningQueryBytes) * m +
                     2 * int64_t(sizeof(int64_t));
      if (subset != nullptr) { want += m * int64_t(sizeof(int64_t)); }
      if (!unknown.empty()) { want += waiting; }
      EXPECT_EQ(held, want) << "call " << calls;
      std::vector<int64_t> ids;
      if (subset != nullptr) {
        ids = to_host(res, subset, m);
      } else {
        ids.resize(n_queries);
        std::iota(ids.begin(), ids.end(), int64_t{0});
      }
      // the queries that lost candidates are searched again first
      if (calls == 2 && !c.second.empty()) { EXPECT_EQ(ids, c.second); }
      const int64_t band = out.band_capacity > 0 ? out.band_capacity : kDefault;
      std::map<int64_t, int64_t> incomplete;
      for (auto q : ids) {
        if (auto it = c.needs.find(q); it != c.needs.end() && band < it->second) {
          incomplete[q] = c.grow ? std::min(it->second, 4 * band) : it->second;
        }
      }
      fill_and_finalize(res,
                        answer,
                        ids,
                        incomplete,
                        uint64_t(out.capacity) + 10,
                        out.row_offsets_view(),
                        out.indices_view(),
                        std::make_optional(out.distances_view()),
                        out.n_neighbors_view(),
                        std::make_optional(out.status_view()),
                        false,
                        uint64_t(calls),
                        out.band_need);
      write_totals(res, answer, ids, out.total_neighbors);
      const auto status = to_host(res, out.status, size_t(m));
      int64_t done      = 0;  // pairs of the rows this call completed
      for (int64_t j = 0; j < m; j++) {
        if (status[j] == range_status::complete) { done += int64_t(answer[ids[j]].size()); }
        if (status[j] != range_status::incomplete) { unknown.erase(ids[j]); }
      }
      // while a row length is unknown, the call's rows wait: in its outputs for the first call
      // (over every query) and for a later one whose rows fill at least half of its slots (they are
      // not copied), else in a copy of them
      if (!unknown.empty() && done > 0) {
        if (subset == nullptr || 2 * done >= out.capacity) {
          waiting += int64_t(kOwningSlotBytes) * out.capacity;
          kept++;
        } else {
          waiting += int64_t(kOwningSlotBytes) * done;
          compacted++;
        }
      }
    };
    auto out =
      raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 1 << 20);
    range_search_owning(res, n_queries, c.hint, search, out);
    EXPECT_GE(calls, c.min_calls);
    EXPECT_GE(kept, c.min_kept);
    EXPECT_LE(kept, c.max_kept);
    EXPECT_EQ(compacted, c.compacted);
    EXPECT_EQ(stats.get_bytes_counter().value, 0);
    const auto got = owning_rows(res, out, n_queries);
    expect_answer(got, answer);
    // a single call
    std::map<int64_t, int64_t> none;
    auto once = [&](const int64_t*, int64_t m, const range_outputs& o) {
      std::vector<int64_t> ids(n_queries);
      std::iota(ids.begin(), ids.end(), int64_t{0});
      ASSERT_EQ(m, n_queries);
      fill_and_finalize(res,
                        answer,
                        ids,
                        none,
                        uint64_t(o.capacity),
                        o.row_offsets_view(),
                        o.indices_view(),
                        std::make_optional(o.distances_view()),
                        o.n_neighbors_view(),
                        std::make_optional(o.status_view()),
                        false,
                        7,
                        o.band_need);
      write_totals(res, answer, ids, o.total_neighbors);
    };
    auto ref =
      raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 1 << 20);
    range_search_owning(res, n_queries, 1 << 20, once, ref);
    EXPECT_EQ(got, owning_rows(res, ref, n_queries));
  }
}

/**
 * The owning driver when the workspace runs out of memory below its limit (here on demand): a
 * call's outputs that cannot be allocated are halved, and the rows of a later call that fill less
 * than half of its slots, copied out while a query that lost candidates waits, stay in that call's
 * outputs when that copy cannot be allocated. The rows are the answer.
 */
TEST(RangeDetail, OwningDriverOutOfWorkspace)
{
  failing_resource fail;
  raft::resources res;
  raft::resource::set_workspace_resource(
    res, cuda::mr::any_device_resource{fail}, size_t{256} << 20);
  auto& st                = fail.get();
  st.fail_at_least        = size_t{2} << 20;
  const int64_t n_queries = 64;
  const auto answer       = random_answer(n_queries, 31, 12000);
  int64_t total           = 0;
  for (const auto& row : answer) {
    total += int64_t(row.size());
  }
  // the first call's 2^20 slots are halved to 2^17 (below 2 MiB of indices), fewer than the pairs
  ASSERT_GT(total, int64_t{1} << 17);
  // query 5's row is the second call's (searched again first): it has pairs
  ASSERT_GT(answer[5].size(), 0u);
  int calls   = 0;
  auto search = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
    st.armed = false;  // the search's own buffers
    calls++;
    if (calls == 1) { EXPECT_EQ(out.capacity, int64_t{1} << 17); }
    std::vector<int64_t> ids;
    if (subset != nullptr) {
      ids = to_host(res, subset, m);
    } else {
      ids.resize(n_queries);
      std::iota(ids.begin(), ids.end(), int64_t{0});
    }
    // queries 5 and 6 lose candidates below capacities of 4000 and 100000 (the first call's is
    // 1000): query 5 is searched again first, alone
    std::map<int64_t, int64_t> incomplete;
    const int64_t band = out.band_capacity > 0 ? out.band_capacity : 1000;
    int64_t pairs      = 0;
    for (auto q : ids) {
      pairs += int64_t(answer[q].size());
      if (q == 5 && band < 4000) { incomplete[q] = 4000; }
      if (q == 6 && band < 100000) { incomplete[q] = 100000; }
    }
    fill_and_finalize(res,
                      answer,
                      ids,
                      incomplete,
                      uint64_t(std::max<int64_t>(pairs, 1)),
                      out.row_offsets_view(),
                      out.indices_view(),
                      std::make_optional(out.distances_view()),
                      out.n_neighbors_view(),
                      std::make_optional(out.status_view()),
                      false,
                      uint64_t(calls),
                      out.band_need);
    write_totals(res, answer, ids, out.total_neighbors);
    st.armed = true;
    // the first call's rows wait in its slots; query 5's row (2c + 64 slots for its c pairs) waits
    // for query 6 (searched next): its copy is the next allocation
    if (calls == 2) { st.fail_next = true; }
  };
  st.armed = true;
  auto out =
    raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 1 << 20);
  range_search_owning(res, n_queries, int64_t{1} << 20, search, out);
  st.armed = false;
  EXPECT_GE(st.failed_large, 3);  // 2^20, 2^19 and 2^18 slots
  EXPECT_EQ(st.failed_next, 1);
  EXPECT_GE(calls, 3);
  expect_answer(owning_rows(res, out, n_queries), answer);
}

/**
 * A search whose row changes length between calls (it is not batch-invariant) is an error: the
 * result is laid out from the exact count of the call that overflowed.
 */
TEST(RangeDetail, OwningDriverRowLengthChange)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 64 * 1024 * 1024);
  const int64_t n_queries = 10;
  const auto answer       = random_answer(n_queries, 37, 50);
  int64_t big             = 0;  // the query with the most pairs
  for (int64_t q = 1; q < n_queries; q++) {
    if (answer[q].size() > answer[big].size()) { big = q; }
  }
  ASSERT_GT(answer[big].size(), 1u);
  auto changed = answer;
  changed[big].emplace_back(big * 1000 + 999, 0.5f);  // one more pair when searched again
  std::map<int64_t, int64_t> none;
  auto search = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
    std::vector<int64_t> ids;
    if (subset != nullptr) {
      ids = to_host(res, subset, m);
    } else {
      ids.resize(n_queries);
      std::iota(ids.begin(), ids.end(), int64_t{0});
    }
    const auto& a = subset == nullptr ? answer : changed;
    fill_and_finalize(res,
                      a,
                      ids,
                      none,
                      uint64_t(out.capacity) + 10,
                      out.row_offsets_view(),
                      out.indices_view(),
                      std::make_optional(out.distances_view()),
                      out.n_neighbors_view(),
                      std::make_optional(out.status_view()),
                      false,
                      1,
                      out.band_need);
    write_totals(res, a, ids, out.total_neighbors);
  };
  auto out =
    raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 1 << 20);
  // the query overflows a first call of one slot; searched again, it has one more pair
  EXPECT_THROW(range_search_owning(res, n_queries, 1, search, out), raft::logic_error);
}

/**
 * A query alone at the limit of one call's staging. The call's workspace holds the query's pairs
 * (52 bytes each: twice the staging budget's 20 and an output slot's 12), its per-query buffers,
 * the subset's index, the search's gathered inputs (here 400 bytes per query) and kOwningCallBytes:
 * a query with as many pairs as that leaves room for completes, one with a pair more is an error
 * that names the bytes it needs. The search below allocates its gathered inputs before it sizes
 * its staging from the free workspace, as the indexes do.
 */
TEST(RangeDetail, OwningDriverLoneQueryAtTheLimit)
{
  constexpr size_t kLimit      = size_t{4} << 20;
  constexpr uint64_t kGathered = 400;
  const uint64_t query_bytes   = kOwningQueryBytes + sizeof(int64_t) + kGathered;
  const auto stage =
    int64_t((kLimit - kOwningCallBytes - query_bytes) / owning_bytes_per_pair(false));
  for (int64_t extra : {int64_t{0}, int64_t{1}}) {
    SCOPED_TRACE(::testing::Message() << stage + extra << " pairs, " << stage << " fit");
    raft::resources res;
    raft::resource::set_workspace_resource(res, rmm::mr::cuda_memory_resource{}, kLimit);
    ASSERT_EQ(raft::resource::get_workspace_free_bytes(res), kLimit);
    auto stream = raft::resource::get_cuda_stream(res);
    answer_t answer(1);
    for (int64_t i = 0; i < stage + extra; i++) {
      answer[0].emplace_back(i, float(i % 101) * 0.01f);
    }
    std::map<int64_t, int64_t> none;
    auto search = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
      std::vector<int64_t> ids = {0};
      rmm::device_uvector<char> gathered(subset != nullptr ? kGathered * m : 0,
                                         stream,
                                         raft::resource::get_workspace_resource_ref(res));
      fill_and_finalize(res,
                        answer,
                        ids,
                        none,
                        staging_capacity(res, out.capacity),
                        out.row_offsets_view(),
                        out.indices_view(),
                        std::make_optional(out.distances_view()),
                        out.n_neighbors_view(),
                        std::make_optional(out.status_view()),
                        false,
                        3,
                        out.band_need);
      write_totals(res, answer, ids, out.total_neighbors);
    };
    auto out = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, 1, 1 << 30);
    if (extra == 0) {
      range_search_owning(res, 1, 1, search, out, 0, nullptr, nullptr, false, kGathered);
      expect_answer(owning_rows(res, out, 1), answer);
      continue;
    }
    const uint64_t needs =
      uint64_t(stage + 1) * owning_bytes_per_pair(false) + query_bytes + kOwningCallBytes;
    try {
      range_search_owning(res, 1, 1, search, out, 0, nullptr, nullptr, false, kGathered);
      ADD_FAILURE() << "a query one pair past the limit was searched";
    } catch (const raft::logic_error& e) {
      const std::string what = e.what();
      EXPECT_NE(what.find("increase the workspace"), std::string::npos) << what;
      EXPECT_NE(what.find("this query needs " + std::to_string(needs) + " bytes free"),
                std::string::npos)
        << what;
    }
  }
}

/**
 * The owning form's statuses (query_status): `complete` or `truncated` per query, from the call
 * that completed it. Under lower-bound counts, a query that stopped with exactly max_k pairs has a
 * count of max_k, as a complete row of max_k pairs does: the status tells them apart.
 */
TEST(RangeDetail, OwningDriverQueryStatus)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, 256 * 1024 * 1024);
  auto stream             = raft::resource::get_cuda_stream(res);
  const int64_t n_queries = 40;
  constexpr uint64_t k    = 7;
  auto answer             = random_answer(n_queries, 31, 30);
  // queries 3 and 4: exactly k pairs each; 4 stopped deciding its candidates (a lower bound)
  answer[3].resize(std::min<size_t>(answer[3].size(), k));
  while (answer[3].size() < k) {
    answer[3].emplace_back(int64_t(3) * 1000 + 990 + int64_t(answer[3].size()), 0.5f);
  }
  answer[4] = answer[3];
  for (auto& [id, d] : answer[4]) {
    id += 1000;
  }
  auto search = [&](const int64_t* subset, int64_t m, const range_outputs& out) {
    std::vector<int64_t> ids;
    if (subset != nullptr) {
      ids = to_host(res, subset, m);
    } else {
      ids.resize(n_queries);
      std::iota(ids.begin(), ids.end(), int64_t{0});
    }
    cap_case cap;
    cap.max_k              = k;
    cap.lower_bound_totals = true;
    cap.stopped            = {4};
    cap.totals             = out.total_neighbors;
    fill_and_finalize(res,
                      answer,
                      ids,
                      {},
                      uint64_t(out.capacity) + 10,
                      out.row_offsets_view(),
                      out.indices_view(),
                      std::make_optional(out.distances_view()),
                      out.n_neighbors_view(),
                      std::make_optional(out.status_view()),
                      false,
                      1,
                      out.band_need,
                      cap);
  };
  auto out =
    raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, n_queries, 1 << 20);
  rmm::device_uvector<int64_t> totals(n_queries, stream);
  rmm::device_uvector<range_status> status(n_queries, stream);
  range_search_owning(res, n_queries, 100, search, out, int64_t(k), totals.data(), status.data());
  auto ht = to_host(res, totals.data(), n_queries);
  auto hs = to_host(res, status.data(), n_queries);
  EXPECT_EQ(ht[3], int64_t(k));
  EXPECT_EQ(ht[4], int64_t(k));
  EXPECT_EQ(hs[3], range_status::complete);
  EXPECT_EQ(hs[4], range_status::truncated);
  for (int64_t q = 0; q < n_queries; q++) {
    if (q == 3 || q == 4) { continue; }
    const auto total = static_cast<int64_t>(answer[q].size());
    EXPECT_EQ(hs[q], total > int64_t(k) ? range_status::truncated : range_status::complete) << q;
  }
}

}  // namespace cuvs::neighbors::detail::range
