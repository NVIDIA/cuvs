/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// The exact level's pairs regrouped by row (exact_regroup_kernel, one cooperative launch): the
// regroup is a permutation of the exact level's pairs ordered by bucket, the whole search answers
// the same with it and without it (rows, distance bits, statuses), also with searches on several
// threads and streams at once, the gate keeps the per-query exact level where it must, a failed
// regroup allocation, a failed cooperative launch and a captured stream fall back to it, and the
// memory estimate is the regroup's allocation.

#include "../../../src/neighbors/ivf_rabitq/bitplane/scan_planner.hpp"
#include "../../../src/neighbors/ivf_rabitq/bitplane/search.cuh"
#include "../range_test_utils.cuh"
#include "bitplane_test_data.cuh"
#include "row_file_test_utils.cuh"

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda/stream_ref>

#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <optional>
#include <random>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq {

namespace {

namespace bp = detail::bitplane;
namespace rt = cuvs::neighbors::range_test;
using cuvs::distance::DistanceType;

/**
 * This thread's regroup control, reset with `mode` (-1 the automatic gate, 0 off, 1 forced); the
 * automatic gate again at scope exit. Mode 1 also takes the device-side threshold to 0, so that the
 * gated batches decide regrouped pairs.
 */
struct regroup_scope {
  explicit regroup_scope(int mode)
  {
    bp::exact_regroup_control()      = {};
    bp::exact_regroup_control().mode = mode;
    if (mode == 1) { bp::exact_regroup_control().min_bytes = 0; }
  }
  regroup_scope(const regroup_scope&)                    = delete;
  auto operator=(const regroup_scope&) -> regroup_scope& = delete;
  ~regroup_scope() { bp::exact_regroup_control() = {}; }
};

/** A caller-owned range search's whole answer on the host. */
struct full_answer {
  rt::host_csr csr;
  std::vector<range_status> status;
};

void expect_same(const full_answer& a, const full_answer& b)
{
  rt::expect_identical(a.csr, b.csr);
  EXPECT_EQ(a.status, b.status);
}

/**
 * Under a cap (`any`) the rows of truncated queries hold some of their pairs, which ones may vary
 * from call to call (range_search.hpp): those rows are compared by size, the others byte for byte.
 */
void expect_same_capped(const full_answer& a, const full_answer& b)
{
  ASSERT_EQ(a.status, b.status);
  ASSERT_EQ(a.csr.offsets, b.csr.offsets);
  for (size_t q = 0; q < a.status.size(); q++) {
    if (a.status[q] == range_status::truncated) { continue; }
    for (int64_t i = a.csr.offsets[q]; i < a.csr.offsets[q + 1]; i++) {
      ASSERT_EQ(a.csr.indices[i], b.csr.indices[i]) << "query " << q;
      ASSERT_EQ(std::memcmp(&a.csr.distances[i], &b.csr.distances[i], sizeof(float)), 0)
        << "query " << q;
    }
  }
}

template <typename T>
auto search_all(raft::resources const& res,
                const range_search_params& sp,
                const bitplane_index<T, int64_t>& index,
                raft::device_matrix_view<const float, int64_t> queries,
                raft::device_vector_view<const float, int64_t> radii,
                const cuvs::neighbors::filtering::base_filter& filter =
                  cuvs::neighbors::filtering::none_sample_filter{}) -> full_answer
{
  const int64_t nq  = queries.extent(0);
  const int64_t cap = int64_t{1} << 21;
  auto offs         = raft::make_device_vector<int64_t, int64_t>(res, nq + 1);
  auto inds         = raft::make_device_vector<int64_t, int64_t>(res, cap);
  auto dsts         = raft::make_device_vector<float, int64_t>(res, cap);
  auto nn           = raft::make_device_scalar<int64_t>(res, 0);
  auto st           = raft::make_device_vector<range_status, int64_t>(res, nq);
  range_search(res,
               sp,
               index,
               queries,
               radii,
               std::nullopt,
               offs.view(),
               inds.view(),
               std::make_optional(dsts.view()),
               nn.view(),
               std::make_optional(st.view()),
               filter);
  full_answer a;
  a.csr    = rt::to_host_csr(res, offs.data_handle(), nq, inds.data_handle(), dsts.data_handle());
  a.status = test::to_host(res, st.view());
  EXPECT_LE(a.csr.offsets.back(), cap);
  return a;
}

/** The rows of `data` [n, dim] in the index's order. */
template <typename T>
auto rows_by_position(raft::resources const& res,
                      const std::vector<T>& data,
                      const bitplane_index<T, int64_t>& index,
                      uint32_t dim) -> std::vector<T>
{
  std::vector<typename bitplane_index<T, int64_t>::id_map_type> ids(index.size());
  raft::copy(
    ids.data(), index.indices().data_handle(), ids.size(), raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  std::vector<T> rows(data.size());
  for (size_t p = 0; p < ids.size(); p++) {
    std::copy_n(data.begin() + int64_t{ids[p]} * dim, dim, rows.begin() + p * dim);
  }
  return rows;
}

/** Clustered rows, queries near rows and fresh, about 40 neighbors per query. */
struct regroup_data {
  int64_t n    = 20011;  // not a multiple of the 512 positions of a bucket
  uint32_t dim = 64;
  int64_t nq   = 300;
  std::vector<float> rows, queries, radii;

  regroup_data(raft::resources const& res, DistanceType metric)
  {
    rows = test::clustered_data(n, dim, 24, 77);
    if (metric == DistanceType::CosineExpanded) { test::normalize_rows(rows, n, dim); }
    for (auto& v : rows) {  // representable in half precision, so both row types agree
      v = __half2float(__float2half(v));
    }
    std::mt19937_64 rng(5);
    std::normal_distribution<float> normal(0.f, 1.f);
    queries.resize(nq * dim);
    for (int64_t q = 0; q < nq; q++) {
      const int64_t src = static_cast<int64_t>(rng() % n);
      for (uint32_t d = 0; d < dim; d++) {
        queries[q * dim + d] = q % 5 == 4 ? normal(rng) : rows[src * dim + d] + 0.1f * normal(rng);
      }
    }
    auto d_rows     = test::to_device(res, rows, n, dim);
    auto d_q        = test::to_device(res, queries, nq, dim);
    const auto dist = rt::brute_force_distances<float>(
      res, d_rows.data_handle(), n, d_q.data_handle(), nq, dim, metric);
    radii = rt::kth_radii(dist, n, nq, metric, 40);
  }
};

template <typename T>
auto rows_as(const std::vector<float>& v) -> std::vector<T>
{
  std::vector<T> out(v.size());
  for (size_t i = 0; i < v.size(); i++) {
    out[i] = static_cast<T>(v[i]);
  }
  return out;
}

}  // namespace

/**
 * The regroup alone: per query a run of keys (none, some, a full buffer), with runs of consecutive
 * positions (neighboring keys in one bucket, as the scan appends them) and scattered ones; the
 * regrouped pairs are a permutation of the keys' (query, position) pairs with non-decreasing
 * buckets. Also more queries than one grid row (65535).
 */
TEST(IvfRabitqExactRegroup, PermutationOrderedByBucket)
{
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  for (auto [nq, pq, n_rows] : {std::tuple<int64_t, uint32_t, int64_t>{1, 5000, 1000},
                                std::tuple<int64_t, uint32_t, int64_t>{37, 3000, 100003},
                                std::tuple<int64_t, uint32_t, int64_t>{70001, 8, 4097}}) {
    SCOPED_TRACE(::testing::Message() << "nq " << nq << " pq " << pq << " rows " << n_rows);
    std::mt19937_64 rng(nq + pq);
    std::vector<bp::key_t> keys(nq * pq, 0);
    std::vector<int64_t> offsets(nq + 1, 0);
    std::vector<std::pair<uint32_t, uint32_t>> want;
    for (int64_t q = 0; q < nq; q++) {
      const uint32_t count = q % 7 == 0 ? 0 : (q % 7 == 1 ? pq : static_cast<uint32_t>(rng() % pq));
      uint32_t pos         = static_cast<uint32_t>(rng() % n_rows);
      for (uint32_t j = 0; j < count; j++) {
        // runs of consecutive positions, then a jump
        pos = static_cast<uint32_t>(rng() % 8 == 0 ? rng() % n_rows : (pos + 1) % n_rows);
        keys[q * pq + j] =
          (static_cast<uint64_t>(q % 1000) << 32) | pos;  // the list part is ignored
        want.emplace_back(static_cast<uint32_t>(q), pos);
      }
      offsets[q + 1] = offsets[q] + count;
    }
    rmm::device_uvector<bp::key_t> d_keys(keys.size(), stream);
    rmm::device_uvector<int64_t> d_offsets(offsets.size(), stream);
    raft::update_device(d_keys.data(), keys.data(), keys.size(), stream);
    raft::update_device(d_offsets.data(), offsets.data(), offsets.size(), stream);
    const auto layout = bp::make_regroup_layout(n_rows, pq, nq, true);
    ASSERT_EQ(layout.n_buckets, (n_rows >> bp::kRegroupShift) + 1);
    rmm::device_uvector<uint8_t> ws(layout.bytes, stream);
    auto* pairs  = reinterpret_cast<uint64_t*>(ws.data() + layout.pairs);
    auto* counts = reinterpret_cast<unsigned long long*>(ws.data() + layout.counts);
    auto* starts = reinterpret_cast<unsigned long long*>(ws.data() + layout.starts);
    ASSERT_TRUE(bp::regroup_exact_pairs(
      res,
      bp::key_source{d_keys.data(), d_offsets.data(), pq, static_cast<uint32_t>(nq)},
      layout.n_buckets,
      counts,
      starts,
      pairs))
      << "the cooperative launch failed";
    const int64_t m = offsets.back();
    std::vector<uint64_t> got(m);
    std::vector<unsigned long long> h_counts(layout.n_buckets), h_ends(layout.n_buckets);
    raft::update_host(got.data(), pairs, m, stream);
    raft::update_host(h_counts.data(), counts, layout.n_buckets, stream);
    raft::update_host(h_ends.data(), starts, layout.n_buckets, stream);
    raft::resource::sync_stream(res);
    // ordered by bucket, each bucket's cursor at its end
    unsigned long long end = 0;
    for (int64_t k = 0; k < layout.n_buckets; k++) {
      end += h_counts[k];
      ASSERT_EQ(h_ends[k], end) << "bucket " << k;
    }
    ASSERT_EQ(end, static_cast<unsigned long long>(m));
    std::vector<std::pair<uint32_t, uint32_t>> have;
    for (int64_t i = 0; i < m; i++) {
      const auto pos = static_cast<uint32_t>(got[i]);
      if (i > 0) {
        ASSERT_LE(static_cast<uint32_t>(got[i - 1]) >> bp::kRegroupShift, pos >> bp::kRegroupShift)
          << "pair " << i;
      }
      have.emplace_back(static_cast<uint32_t>(got[i] >> 32), pos);
    }
    std::sort(want.begin(), want.end());
    std::sort(have.begin(), have.end());
    ASSERT_EQ(have, want);
  }
}

/** Metric, half rows, refine levels, rows in the index's order. */
using regroup_case = std::tuple<DistanceType, bool, bool, bool>;

class IvfRabitqExactRegroupSearch : public ::testing::TestWithParam<regroup_case> {
 protected:
  template <typename T>
  void run()
  {
    const auto metric      = std::get<0>(GetParam());
    const bool refine      = std::get<2>(GetParam());
    const bool by_position = std::get<3>(GetParam());
    regroup_data data(res_, metric);
    bitplane_index_params ip;
    ip.metric       = metric;
    ip.n_lists      = 64;
    ip.bits_per_dim = refine ? 4 : 2;
    ip.level_bits   = refine ? std::vector<uint32_t>{2, 2} : std::vector<uint32_t>{2};
    const auto rows = rows_as<T>(data.rows);
    auto d_rows     = test::to_device(res_, rows, data.n, data.dim);
    auto index      = build(res_, ip, raft::make_const_mdspan(d_rows.view()));
    std::optional<raft::device_matrix<T, int64_t>> d_ordered;
    if (by_position) {
      d_ordered.emplace(
        test::to_device(res_, rows_by_position(res_, rows, index, data.dim), data.n, data.dim));
      index.update_rows(res_, raft::make_const_mdspan(d_ordered->view()), row_order::index);
    }
    auto d_q      = test::to_device(res_, data.queries, data.nq, data.dim);
    auto d_r      = test::to_device(res_, data.radii);
    const auto qv = raft::make_const_mdspan(d_q.view());
    const auto rv = raft::make_const_mdspan(d_r.view());
    // a filter: every row whose index is not a multiple of 5
    std::vector<uint32_t> words(raft::div_rounding_up_safe<int64_t>(data.n, 32), 0);
    for (int64_t i = 0; i < data.n; i++) {
      if (i % 5 != 0) { words[i / 32] |= 1u << (i % 32); }
    }
    cuvs::core::bitset<uint32_t, int64_t> bs(res_, data.n);
    raft::update_device(
      bs.data(), words.data(), words.size(), raft::resource::get_cuda_stream(res_));
    cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(bs.view());
    const cuvs::neighbors::filtering::none_sample_filter none;
    for (bool exact : {false, true}) {
      for (int64_t batch : {int64_t{64}, int64_t{128}, int64_t{0}}) {  // 0: one batch of 300
        for (bool filtered : {false, true}) {
          SCOPED_TRACE(::testing::Message()
                       << "exact " << exact << " batch " << batch << " filtered " << filtered);
          range_search_params sp;
          sp.exact     = exact;
          sp.max_batch = batch;
          const cuvs::neighbors::filtering::base_filter& f =
            filtered ? static_cast<const cuvs::neighbors::filtering::base_filter&>(filter) : none;
          full_answer off, on, automatic;
          {
            regroup_scope scope(0);
            off = search_all(res_, sp, index, qv, rv, f);
            EXPECT_EQ(bp::exact_regroup_control().batches, 0);
          }
          ASSERT_GT(off.csr.offsets.back(), 0);
          const int64_t batches =
            (data.nq + (batch > 0 ? batch : data.nq) - 1) / (batch > 0 ? batch : data.nq);
          int64_t attempts = 0;  // the exact-level calls that take the regroup (internal batches)
          {
            regroup_scope scope(1);
            on = search_all(res_, sp, index, qv, rv, f);
            EXPECT_EQ(bp::exact_regroup_control().batches, batches);
            EXPECT_EQ(bp::exact_regroup_control().fallbacks, 0);
            EXPECT_EQ(bp::exact_regroup_control().launch_fallbacks, 0);
            attempts = bp::exact_regroup_control().batches + bp::exact_regroup_control().fallbacks;
          }
          expect_same(on, off);
          {  // exact_regroup off (the default): the plain exact level, no regroup at all
            regroup_scope scope(-1);
            automatic = search_all(res_, sp, index, qv, rv, f);
            EXPECT_EQ(bp::exact_regroup_control().batches, 0);
            EXPECT_EQ(bp::exact_regroup_control().fallbacks, 0);
            EXPECT_EQ(bp::exact_regroup_control().launch_fallbacks, 0);
            EXPECT_EQ(bp::exact_regroup_control().bytes, 0u);
          }
          expect_same(automatic, off);
          {
            regroup_scope scope(-1);
            auto with          = sp;
            with.exact_regroup = true;
            automatic          = search_all(res_, with, index, qv, rv, f);
            EXPECT_GT(bp::exact_regroup_control().batches, 0);  // batches of 64 or more queries
          }
          expect_same(automatic, off);
          {  // every regroup allocation fails: the per-query exact level, the same answer
            regroup_scope scope(1);
            bp::exact_regroup_control().simulate_oom = true;
            expect_same(search_all(res_, sp, index, qv, rv, f), off);
            EXPECT_EQ(bp::exact_regroup_control().batches, 0);
            EXPECT_EQ(bp::exact_regroup_control().fallbacks, attempts);  // every one of them
          }
          {  // every cooperative launch fails: the per-query exact level, the same answer
            regroup_scope scope(1);
            bp::exact_regroup_control().simulate_launch_error = cudaErrorCooperativeLaunchTooLarge;
            expect_same(search_all(res_, sp, index, qv, rv, f), off);
            EXPECT_EQ(bp::exact_regroup_control().batches, 0);
            EXPECT_EQ(bp::exact_regroup_control().launch_fallbacks, attempts);
          }
        }
      }
    }
    // small batches: the automatic gate keeps the per-query exact level, the forced one does not
    range_search_params sp;
    sp.max_batch     = 16;
    sp.exact_regroup = true;
    full_answer off;
    {
      regroup_scope scope(0);
      off = search_all(res_, sp, index, qv, rv);
    }
    {
      regroup_scope scope(-1);
      expect_same(search_all(res_, sp, index, qv, rv), off);
      EXPECT_EQ(bp::exact_regroup_control().batches, 0);
    }
    {
      regroup_scope scope(1);
      expect_same(search_all(res_, sp, index, qv, rv), off);
      EXPECT_EQ(bp::exact_regroup_control().batches, (data.nq + 15) / 16);
    }
    // a failed regroup allocation: the per-query exact level, the same answer
    {
      regroup_scope scope(1);
      bp::exact_regroup_control().simulate_oom = true;
      expect_same(search_all(res_, sp, index, qv, rv), off);
      EXPECT_EQ(bp::exact_regroup_control().batches, 0);
      EXPECT_EQ(bp::exact_regroup_control().fallbacks, (data.nq + 15) / 16);
    }
  }

  raft::resources res_;
};

/**
 * A search answers the same (rows, distance bits, statuses) with the regroup forced, off, gated by
 * `exact_regroup`, and after a failed regroup allocation or cooperative launch, over every metric,
 * fp32 and fp16 rows, with and without refine levels and filters, at several batch sizes.
 */
TEST_P(IvfRabitqExactRegroupSearch, SameAnswerWithAndWithout)
{
  if (std::get<1>(GetParam())) {
    run<half>();
  } else {
    run<float>();
  }
}

INSTANTIATE_TEST_SUITE_P(Cases,
                         IvfRabitqExactRegroupSearch,
                         ::testing::Combine(::testing::Values(DistanceType::InnerProduct,
                                                              DistanceType::L2Expanded,
                                                              DistanceType::CosineExpanded),
                                            ::testing::Bool(),
                                            ::testing::Bool(),
                                            ::testing::Bool()));

/**
 * Where the gate keeps the per-query exact level whatever the mode: a cap (`any`), `best`, rows
 * in host memory, rows read from a file. The answers are those of the per-query level.
 */
TEST(IvfRabitqExactRegroup, GateKeepsThePerQueryLevel)
{
  raft::resources res;
  regroup_data data(res, DistanceType::L2Expanded);
  bitplane_index_params ip;
  ip.n_lists                = 64;
  ip.bits_per_dim           = 2;
  ip.level_bits             = {2};
  auto d_rows               = test::to_device(res, data.rows, data.n, data.dim);
  auto index                = build(res, ip, raft::make_const_mdspan(d_rows.view()));
  auto d_q                  = test::to_device(res, data.queries, data.nq, data.dim);
  auto d_r                  = test::to_device(res, data.radii);
  const auto qv             = raft::make_const_mdspan(d_q.view());
  const auto rv             = raft::make_const_mdspan(d_r.view());
  auto same_without_regroup = [&](const range_search_params& sp, const char* what) {
    SCOPED_TRACE(what);
    full_answer off;
    {
      regroup_scope scope(0);
      off = search_all(res, sp, index, qv, rv);
    }
    regroup_scope scope(1);
    const auto on = search_all(res, sp, index, qv, rv);
    if (sp.max_k > 0 && sp.select == cuvs::neighbors::range_select::any) {
      expect_same_capped(on, off);
    } else {
      expect_same(on, off);
    }
    EXPECT_EQ(bp::exact_regroup_control().batches, 0);
  };
  range_search_params capped;
  capped.max_k = 5;
  same_without_regroup(capped, "capped any");
  range_search_params best;
  best.select = cuvs::neighbors::range_select::best;
  best.max_k  = 5;
  same_without_regroup(best, "best");
  const range_search_params plain;
  auto pinned = raft::make_pinned_matrix<float, int64_t>(res, data.n, data.dim);
  std::copy(data.rows.begin(), data.rows.end(), pinned.data_handle());
  index.update_rows(
    res, raft::make_host_matrix_view<const float, int64_t>(pinned.data_handle(), data.n, data.dim));
  same_without_regroup(plain, "host rows");
  test::temp_file file("ivf_rabitq_regroup_rows");
  test::write_bin_file(file.path, data.rows.data(), data.n, data.dim, sizeof(float), 8);
  index.update_rows(res, row_file{file.path, 8});
  same_without_regroup(plain, "file rows");
}

/**
 * The regroup's decision on the device (regroup_taken) at its threshold: a batch whose exact level
 * reads m * row_bytes of rows takes the regroup at the threshold m * row_bytes and not at one byte
 * more; the answer is the per-query level's either way, and the device probe shows which exact
 * kernel decided the pairs. The default threshold leaves this small batch to the per-query level.
 */
TEST(IvfRabitqExactRegroup, DeviceGateAtTheThreshold)
{
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  regroup_data data(res, DistanceType::L2Expanded);
  for (bool refine : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "refine " << refine);
    bitplane_index_params ip;
    ip.n_lists          = 64;
    ip.bits_per_dim     = refine ? 4 : 2;
    ip.level_bits       = refine ? std::vector<uint32_t>{2, 2} : std::vector<uint32_t>{2};
    auto d_rows         = test::to_device(res, data.rows, data.n, data.dim);
    auto index          = build(res, ip, raft::make_const_mdspan(d_rows.view()));
    constexpr int64_t b = 128;  // one internal batch of the gate's size
    auto d_q            = test::to_device(res, data.queries, data.nq, data.dim);
    auto d_r            = test::to_device(res, data.radii);
    const auto qv =
      raft::make_device_matrix_view<const float, int64_t>(d_q.data_handle(), b, data.dim);
    const auto rv = raft::make_device_vector_view<const float, int64_t>(d_r.data_handle(), b);
    range_search_params sp;
    sp.max_batch     = b;
    sp.exact_regroup = true;
    full_answer off;
    {
      regroup_scope scope(0);
      off = search_all(res, sp, index, qv, rv);
    }
    rmm::device_uvector<unsigned long long> probe(2, stream);
    // the launches that decided regrouped pairs, and the batch's exact-level pairs
    auto run = [&](int mode, int64_t min_bytes) {
      RAFT_CUDA_TRY(cudaMemsetAsync(probe.data(), 0, 2 * sizeof(unsigned long long), stream.get()));
      regroup_scope scope(mode);
      bp::exact_regroup_control().min_bytes = min_bytes;
      bp::exact_regroup_control().probe     = probe.data();
      expect_same(search_all(res, sp, index, qv, rv), off);
      EXPECT_EQ(bp::exact_regroup_control().batches, 1);
      unsigned long long h[2] = {0, 0};
      raft::update_host(h, probe.data(), 2, stream);
      raft::resource::sync_stream(res);
      return std::pair<unsigned long long, unsigned long long>{h[0], h[1]};
    };
    const auto [decided, m] = run(1, 0);
    ASSERT_GT(m, 0u);
    EXPECT_GT(decided, 0u);
    const uint64_t at = m * data.dim * sizeof(float);
    EXPECT_GT(run(1, static_cast<int64_t>(at)).first, 0u);      // at the threshold: regrouped
    EXPECT_EQ(run(1, static_cast<int64_t>(at) + 1).first, 0u);  // one byte more: per query
    ASSERT_LT(at, bp::kRegroupMinBytes);
    EXPECT_EQ(run(-1, -1).first, 0u);  // the default threshold: per query
  }
}

/**
 * A cooperative launch the device cannot take as configured (the test hook returns each error the
 * regroup falls back on, without launching): the batch's pairs are decided query by query, with
 * the per-query level's answer, and the probe shows that neither the regroup's kernel nor a
 * regrouped decision ran; the next call, without the hook, regroups again. Any other launch error
 * (an earlier launch's, which the call can return) is thrown.
 */
TEST(IvfRabitqExactRegroup, LaunchFailureKeepsThePerQueryLevel)
{
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  regroup_data data(res, DistanceType::InnerProduct);
  for (bool refine : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "refine " << refine);
    bitplane_index_params ip;
    ip.metric       = DistanceType::InnerProduct;
    ip.n_lists      = 64;
    ip.bits_per_dim = refine ? 4 : 2;
    ip.level_bits   = refine ? std::vector<uint32_t>{2, 2} : std::vector<uint32_t>{2};
    auto d_rows     = test::to_device(res, data.rows, data.n, data.dim);
    auto index      = build(res, ip, raft::make_const_mdspan(d_rows.view()));
    auto d_q        = test::to_device(res, data.queries, data.nq, data.dim);
    auto d_r        = test::to_device(res, data.radii);
    const auto qv   = raft::make_const_mdspan(d_q.view());
    const auto rv   = raft::make_const_mdspan(d_r.view());
    range_search_params sp;
    sp.max_batch            = 128;
    const int64_t n_batches = (data.nq + 127) / 128;
    full_answer off;
    {
      regroup_scope scope(0);
      off = search_all(res, sp, index, qv, rv);
    }
    rmm::device_uvector<unsigned long long> probe(2, stream);
    for (cudaError_t err : {cudaErrorCooperativeLaunchTooLarge,
                            cudaErrorNotSupported,
                            cudaErrorNotPermitted,
                            cudaErrorLaunchOutOfResources,
                            cudaErrorInvalidConfiguration,
                            cudaSuccess}) {
      SCOPED_TRACE(::testing::Message() << "launch result " << cudaGetErrorName(err));
      const bool fail = err != cudaSuccess;
      RAFT_CUDA_TRY(cudaMemsetAsync(probe.data(), 0, 2 * sizeof(unsigned long long), stream.get()));
      regroup_scope scope(1);
      bp::exact_regroup_control().simulate_launch_error = err;
      bp::exact_regroup_control().probe                 = probe.data();
      expect_same(search_all(res, sp, index, qv, rv), off);
      EXPECT_EQ(bp::exact_regroup_control().batches, fail ? 0 : n_batches);
      EXPECT_EQ(bp::exact_regroup_control().launch_fallbacks, fail ? n_batches : 0);
      unsigned long long h[2] = {0, 0};
      raft::update_host(h, probe.data(), 2, stream);
      raft::resource::sync_stream(res);
      if (fail) {
        EXPECT_EQ(h[0], 0u);  // no launch decided regrouped pairs
        EXPECT_EQ(h[1], 0u);  // the regroup's kernel never ran
      } else {
        EXPECT_EQ(h[0], static_cast<unsigned long long>(n_batches));
        EXPECT_GT(h[1], 0u);
      }
    }
    {  // an error other than these is not swallowed
      regroup_scope scope(1);
      bp::exact_regroup_control().simulate_launch_error = cudaErrorLaunchFailure;
      EXPECT_THROW(search_all(res, sp, index, qv, rv), raft::cuda_error);
      EXPECT_EQ(bp::exact_regroup_control().launch_fallbacks, 0);
    }
    {  // and the next call answers, regrouped
      regroup_scope scope(1);
      expect_same(search_all(res, sp, index, qv, rv), off);
      EXPECT_EQ(bp::exact_regroup_control().batches, n_batches);
    }
  }
}

/**
 * Searches on several host threads at once, each on its own stream, every batch regrouped (one
 * cooperative launch per batch, from every thread): each answers as the per-query level, rows,
 * distance bits and statuses, and every regroup was launched (no fallback).
 */
TEST(IvfRabitqExactRegroup, ConcurrentSearchesOnStreams)
{
  raft::resources res;
  regroup_data data(res, DistanceType::L2Expanded);
  bitplane_index_params ip;
  ip.n_lists      = 64;
  ip.bits_per_dim = 4;
  ip.level_bits   = {2, 2};
  auto d_rows     = test::to_device(res, data.rows, data.n, data.dim);
  auto index      = build(res, ip, raft::make_const_mdspan(d_rows.view()));
  auto d_q        = test::to_device(res, data.queries, data.nq, data.dim);
  auto d_r        = test::to_device(res, data.radii);
  const auto qv   = raft::make_const_mdspan(d_q.view());
  const auto rv   = raft::make_const_mdspan(d_r.view());
  std::vector<range_search_params> sps(2);
  sps[0].max_batch = 64;
  sps[1].max_batch = 128;
  sps[1].exact     = true;
  std::vector<full_answer> want(sps.size());
  for (size_t c = 0; c < sps.size(); c++) {
    regroup_scope scope(0);
    want[c] = search_all(res, sps[c], index, qv, rv);
    ASSERT_GT(want[c].csr.offsets.back(), 0);
  }
  raft::resource::sync_stream(res);
  constexpr int kThreads = 4, kRounds = 3;
  struct thread_result {
    std::vector<full_answer> answers;  // [round * configs + config]
    int64_t batches = 0, fallbacks = 0, launch_fallbacks = 0;
  };
  std::vector<thread_result> results(kThreads);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; t++) {
    threads.emplace_back([&, t]() {
      cudaStream_t s;
      RAFT_CUDA_TRY(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
      {
        raft::resources r;
        raft::resource::set_cuda_stream(r, cuda::stream_ref(s));
        // a stream-ordered workspace: no allocation synchronizes the device
        raft::resource::set_workspace_resource(
          r, rmm::mr::cuda_async_memory_resource{}, size_t{1} << 30);
        regroup_scope scope(1);  // this thread's control
        for (int round = 0; round < kRounds; round++) {
          for (size_t c = 0; c < sps.size(); c++) {
            // the threads start the configurations in different orders
            const auto& sp = sps[(c + t) % sps.size()];
            results[t].answers.push_back(search_all(r, sp, index, qv, rv));
          }
        }
        raft::resource::sync_stream(r);
        results[t].batches          = bp::exact_regroup_control().batches;
        results[t].fallbacks        = bp::exact_regroup_control().fallbacks;
        results[t].launch_fallbacks = bp::exact_regroup_control().launch_fallbacks;
      }
      RAFT_CUDA_TRY(cudaStreamDestroy(s));
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  int64_t per_round = 0;
  for (const auto& sp : sps) {
    per_round += (data.nq + sp.max_batch - 1) / sp.max_batch;
  }
  for (int t = 0; t < kThreads; t++) {
    SCOPED_TRACE(::testing::Message() << "thread " << t);
    ASSERT_EQ(results[t].answers.size(), kRounds * sps.size());
    for (size_t i = 0; i < results[t].answers.size(); i++) {
      expect_same(results[t].answers[i], want[(i + t) % sps.size()]);
    }
    EXPECT_EQ(results[t].batches, kRounds * per_round);
    EXPECT_EQ(results[t].fallbacks, 0);
    EXPECT_EQ(results[t].launch_fallbacks, 0);
  }
}

/**
 * A call captured into a CUDA graph keeps the per-query exact level (its workspace is a graph
 * memory node, so a regroup allocation could not fall back): the regroup counter does not move
 * during the capture, and the replay answers as the same call regrouped outside a graph.
 */
TEST(IvfRabitqExactRegroup, NotWhileCaptured)
{
  raft::resources res;
  regroup_data data(res, DistanceType::InnerProduct);
  bitplane_index_params ip;
  ip.metric       = DistanceType::InnerProduct;
  ip.n_lists      = 64;
  ip.bits_per_dim = 2;
  ip.level_bits   = {2};
  auto d_rows     = test::to_device(res, data.rows, data.n, data.dim);
  auto index      = build(res, ip, raft::make_const_mdspan(d_rows.view()));
  raft::resource::sync_stream(res);
  cudaStream_t s;
  RAFT_CUDA_TRY(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  {
    raft::resources r2;
    raft::resource::set_cuda_stream(r2, cuda::stream_ref(s));
    raft::resource::set_workspace_resource(
      r2, rmm::mr::cuda_async_memory_resource{}, size_t{1} << 30);
    auto d_q          = test::to_device(r2, data.queries, data.nq, data.dim);
    auto d_r          = test::to_device(r2, data.radii);
    const auto qv     = raft::make_const_mdspan(d_q.view());
    const auto rv     = raft::make_const_mdspan(d_r.view());
    const int64_t cap = int64_t{1} << 20;
    range_search_params sp;
    regroup_scope scope(1);
    auto a = search_all(r2, sp, index, qv, rv);  // regrouped, outside a graph
    EXPECT_EQ(bp::exact_regroup_control().batches, 1);
    auto offs = raft::make_device_vector<int64_t, int64_t>(r2, data.nq + 1);
    auto inds = raft::make_device_vector<int64_t, int64_t>(r2, cap);
    auto dsts = raft::make_device_vector<float, int64_t>(r2, cap);
    auto nn   = raft::make_device_scalar<int64_t>(r2, 0);
    auto st   = raft::make_device_vector<range_status, int64_t>(r2, data.nq);
    raft::resource::sync_stream(r2);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    RAFT_CUDA_TRY(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
    range_search(r2,
                 sp,
                 index,
                 qv,
                 rv,
                 std::nullopt,
                 offs.view(),
                 inds.view(),
                 std::make_optional(dsts.view()),
                 nn.view(),
                 std::make_optional(st.view()));
    RAFT_CUDA_TRY(cudaStreamEndCapture(s, &graph));
    EXPECT_EQ(bp::exact_regroup_control().batches, 1) << "regrouped during the capture";
    RAFT_CUDA_TRY(cudaGraphInstantiate(&exec, graph, 0));
    RAFT_CUDA_TRY(cudaGraphLaunch(exec, s));
    RAFT_CUDA_TRY(cudaStreamSynchronize(s));
    full_answer b;
    b.csr =
      rt::to_host_csr(r2, offs.data_handle(), data.nq, inds.data_handle(), dsts.data_handle());
    b.status = test::to_host(r2, st.view());
    expect_same(b, a);
    RAFT_CUDA_TRY(cudaGraphExecDestroy(exec));
    RAFT_CUDA_TRY(cudaGraphDestroy(graph));
  }
  RAFT_CUDA_TRY(cudaStreamDestroy(s));
}

/**
 * The search workspace estimate's regroup_bytes is the regroup's allocation: without refine
 * levels the pairs (8 bytes per slot of one buffer) and the bucket counters, with refine levels
 * the counters only (the pairs take a consumed buffer); 0 under a cap and without
 * `exact_regroup` (the default), which allocates none.
 */
TEST(IvfRabitqExactRegroup, EstimateIsTheAllocation)
{
  raft::resources res;
  regroup_data data(res, DistanceType::L2Expanded);
  auto d_q = test::to_device(res, data.queries, data.nq, data.dim);
  auto d_r = test::to_device(res, data.radii);
  for (bool refine : {false, true}) {
    SCOPED_TRACE(::testing::Message() << "refine " << refine);
    bitplane_index_params ip;
    ip.n_lists      = 64;
    ip.bits_per_dim = refine ? 4 : 2;
    ip.level_bits   = refine ? std::vector<uint32_t>{2, 2} : std::vector<uint32_t>{2};
    auto d_rows     = test::to_device(res, data.rows, data.n, data.dim);
    auto index      = build(res, ip, raft::make_const_mdspan(d_rows.view()));
    range_search_params sp;
    sp.max_batch     = 64;
    sp.band_capacity = 4096;
    const auto q64 =
      raft::make_device_matrix_view<const float, int64_t>(d_q.data_handle(), 64, data.dim);
    const auto r64 = raft::make_device_vector_view<const float, int64_t>(d_r.data_handle(), 64);
    ASSERT_FALSE(sp.exact_regroup);
    EXPECT_EQ(bitplane_memory(data.n, data.dim, ip, sp, 64, sizeof(float)).search->regroup_bytes,
              0u);
    {
      regroup_scope scope(-1);
      search_all(res, sp, index, q64, r64);
      EXPECT_EQ(bp::exact_regroup_control().batches, 0);
      EXPECT_EQ(bp::exact_regroup_control().bytes, 0u);
    }
    sp.exact_regroup = true;
    const auto est   = bitplane_memory(data.n, data.dim, ip, sp, 64, sizeof(float));
    ASSERT_TRUE(est.search.has_value());
    ASSERT_EQ(est.search->batch, 64);
    const uint64_t counters = 2 * ((8 * uint64_t(data.n / 512 + 1) + 255) / 256 * 256);
    EXPECT_EQ(est.search->regroup_bytes, (refine ? 0 : 8 * 4096 * 64) + counters);
    EXPECT_EQ(est.search->total_bytes,
              est.search->band_bytes + est.search->plan_bytes + est.search->query_bytes +
                est.search->regroup_bytes);
    regroup_scope scope(-1);
    search_all(res, sp, index, q64, r64);
    EXPECT_EQ(bp::exact_regroup_control().batches, 1);
    EXPECT_EQ(bp::exact_regroup_control().bytes, est.search->regroup_bytes);
    // under a cap there is no regroup
    sp.max_k = 3;
    EXPECT_EQ(bitplane_memory(data.n, data.dim, ip, sp, 64, sizeof(float)).search->regroup_bytes,
              0u);
  }
}

}  // namespace cuvs::neighbors::ivf_rabitq
