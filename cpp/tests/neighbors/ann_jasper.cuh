/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../test_utils.cuh"
#include "ann_utils.cuh"

#include <cuvs/core/bitset.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/jasper.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/itertools.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/stream>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cuvs::neighbors::jasper {

using jasper_index = index<half, uint32_t>;

constexpr uint32_t kNotFound = std::numeric_limits<uint32_t>::max();

struct cast_to_half_op {
  __device__ auto operator()(float x) const -> half { return __float2half(x); }
};

struct AnnJasperInputs {
  int n_rows;
  int dim;
  int graph_degree;
  cuvs::distance::DistanceType metric;
  int k;
  int beam_width;
  double min_recall;
};

inline auto operator<<(std::ostream& os, const AnnJasperInputs& p) -> std::ostream&
{
  os << "{n_rows=" << p.n_rows << ", dim=" << p.dim << ", graph_degree=" << p.graph_degree
     << ", metric=" << print_metric{p.metric} << ", k=" << p.k << ", beam_width=" << p.beam_width
     << ", min_recall=" << p.min_recall << "}";
  return os;
}

/** Search results copied to the host. */
struct host_results {
  std::vector<uint32_t> ids;
  std::vector<float> dists;
};

/**
 * Fixture holding a pool of `2 * n_rows` random vectors. The vector with pool row `i` always gets
 * stable ID `i`: tests build on a prefix of the pool and extend with the following rows, in order.
 * Ground truth is computed on the host over any set of live IDs.
 */
class AnnJasperTest : public ::testing::TestWithParam<AnnJasperInputs> {
 public:
  AnnJasperTest()
    : ps_(::testing::TestWithParam<AnnJasperInputs>::GetParam()),
      stream_(raft::resource::get_cuda_stream(res_)),
      pool_(0, stream_),
      queries_(0, stream_)
  {
  }

 protected:
  static constexpr int kQueries = 100;

  void SetUp() override
  {
    pool_rows_ = 2 * static_cast<int64_t>(ps_.n_rows);
    pool_.resize(pool_rows_ * ps_.dim, stream_);
    queries_.resize(int64_t{kQueries} * ps_.dim, stream_);
    raft::random::RngState rng(1234ULL);
    random_half(rng, pool_.data(), pool_rows_ * ps_.dim);
    random_half(rng, queries_.data(), int64_t{kQueries} * ps_.dim);

    std::vector<half> pool_h(pool_.size());
    std::vector<half> queries_h(queries_.size());
    raft::update_host(pool_h.data(), pool_.data(), pool_.size(), stream_);
    raft::update_host(queries_h.data(), queries_.data(), queries_.size(), stream_);
    raft::resource::sync_stream(res_);
    pool_f_.resize(pool_h.size());
    queries_f_.resize(queries_h.size());
    std::transform(
      pool_h.begin(), pool_h.end(), pool_f_.begin(), [](half h) { return __half2float(h); });
    std::transform(queries_h.begin(), queries_h.end(), queries_f_.begin(), [](half h) {
      return __half2float(h);
    });
  }

  void TearDown() override { raft::resource::sync_stream(res_); }

  void random_half(raft::random::RngState& rng, half* out, int64_t n)
  {
    rmm::device_uvector<float> tmp(n, stream_);
    raft::random::normal(res_, rng, tmp.data(), n, 0.1f, 2.0f);
    raft::linalg::map(res_,
                      raft::make_device_vector_view<half, int64_t>(out, n),
                      cast_to_half_op{},
                      raft::make_device_vector_view<const float, int64_t>(tmp.data(), n));
  }

  [[nodiscard]] auto is_ip() const -> bool
  {
    return ps_.metric == cuvs::distance::DistanceType::InnerProduct;
  }

  /** Pool rows `[begin, end)` as a device matrix view. */
  [[nodiscard]] auto pool_rows(int64_t begin, int64_t end) const
    -> raft::device_matrix_view<const half, int64_t, raft::row_major>
  {
    return raft::make_device_matrix_view<const half, int64_t>(
      pool_.data() + begin * ps_.dim, end - begin, ps_.dim);
  }

  [[nodiscard]] auto query_view() const
    -> raft::device_matrix_view<const half, int64_t, raft::row_major>
  {
    return raft::make_device_matrix_view<const half, int64_t>(queries_.data(), kQueries, ps_.dim);
  }

  [[nodiscard]] auto make_index_params() const -> index_params
  {
    index_params params;
    params.metric       = ps_.metric;
    params.graph_degree = static_cast<uint32_t>(ps_.graph_degree);
    return params;
  }

  auto build_prefix(int64_t n, const index_params& params) -> jasper_index
  {
    return build(res_, params, pool_rows(0, n));
  }

  /** Extend with pool rows `[begin, end)` and check that they get IDs `begin, begin + 1, ...`. */
  void extend_rows(jasper_index& idx, int64_t begin, int64_t end)
  {
    auto new_ids = raft::make_device_vector<uint32_t, int64_t>(res_, end - begin);
    extend_params params;
    extend(res_, params, pool_rows(begin, end), new_ids.view(), &idx);
    std::vector<uint32_t> ids_h(end - begin);
    raft::update_host(ids_h.data(), new_ids.data_handle(), ids_h.size(), stream_);
    raft::resource::sync_stream(res_);
    for (int64_t i = 0; i < end - begin; i++) {
      ASSERT_EQ(ids_h[i], static_cast<uint32_t>(begin + i)) << "at position " << i;
    }
  }

  void remove_ids(jasper_index& idx, const std::vector<uint32_t>& ids)
  {
    auto ids_d = raft::make_device_vector<uint32_t, int64_t>(res_, ids.size());
    raft::update_device(ids_d.data_handle(), ids.data(), ids.size(), stream_);
    remove(res_, raft::make_const_mdspan(ids_d.view()), &idx);
    raft::resource::sync_stream(res_);
  }

  auto run_search(const jasper_index& idx,
                  int k,
                  int beam_width,
                  const cuvs::neighbors::filtering::base_filter& filter =
                    cuvs::neighbors::filtering::none_sample_filter{}) -> host_results
  {
    auto neighbors = raft::make_device_matrix<uint32_t, int64_t>(res_, kQueries, k);
    auto distances = raft::make_device_matrix<float, int64_t>(res_, kQueries, k);
    search_params params;
    params.beam_width = static_cast<uint32_t>(beam_width);
    search(res_, params, idx, query_view(), neighbors.view(), distances.view(), filter);
    host_results out;
    out.ids.resize(int64_t{kQueries} * k);
    out.dists.resize(int64_t{kQueries} * k);
    raft::update_host(out.ids.data(), neighbors.data_handle(), out.ids.size(), stream_);
    raft::update_host(out.dists.data(), distances.data_handle(), out.dists.size(), stream_);
    raft::resource::sync_stream(res_);
    return out;
  }

  /** Exact k-NN of every query among the pool rows in `live`. */
  [[nodiscard]] auto ground_truth(const std::vector<uint32_t>& live, int k) const -> host_results
  {
    host_results out;
    out.ids.assign(int64_t{kQueries} * k, kNotFound);
    out.dists.assign(
      int64_t{kQueries} * k,
      is_ip() ? std::numeric_limits<float>::lowest() : std::numeric_limits<float>::max());
    std::vector<std::pair<float, uint32_t>> cand(live.size());
    for (int q = 0; q < kQueries; q++) {
      const float* qv = queries_f_.data() + int64_t{q} * ps_.dim;
      for (size_t i = 0; i < live.size(); i++) {
        const float* xv = pool_f_.data() + int64_t{live[i]} * ps_.dim;
        float acc       = 0.0f;
        for (int d = 0; d < ps_.dim; d++) {
          acc += is_ip() ? qv[d] * xv[d] : (qv[d] - xv[d]) * (qv[d] - xv[d]);
        }
        cand[i] = {is_ip() ? -acc : acc, live[i]};
      }
      const size_t kk = std::min<size_t>(k, cand.size());
      std::partial_sort(cand.begin(), cand.begin() + kk, cand.end());
      for (size_t j = 0; j < kk; j++) {
        out.ids[int64_t{q} * k + j]   = cand[j].second;
        out.dists[int64_t{q} * k + j] = is_ip() ? -cand[j].first : cand[j].first;
      }
    }
    return out;
  }

  /** Recall of `got` against exact search over `live`. */
  auto check_recall(const host_results& got,
                    const std::vector<uint32_t>& live,
                    int k,
                    double min_recall) -> testing::AssertionResult
  {
    auto expected = ground_truth(live, k);
    return eval_neighbours(
      expected.ids, got.ids, expected.dists, got.dists, kQueries, k, 0.003, min_recall);
  }

  static void expect_none_of(const host_results& got, const std::unordered_set<uint32_t>& banned)
  {
    for (size_t i = 0; i < got.ids.size(); i++) {
      ASSERT_EQ(banned.count(got.ids[i]), 0u)
        << "search returned excluded ID " << got.ids[i] << " at position " << i;
    }
  }

  static auto iota_ids(uint32_t begin, uint32_t end) -> std::vector<uint32_t>
  {
    std::vector<uint32_t> ids(end - begin);
    std::iota(ids.begin(), ids.end(), begin);
    return ids;
  }

  /** Split `live` into a random `fraction` that is returned and the remainder left in `live`. */
  static auto take_random(std::vector<uint32_t>& live, double fraction, uint64_t seed)
    -> std::vector<uint32_t>
  {
    std::mt19937_64 gen(seed);
    std::shuffle(live.begin(), live.end(), gen);
    const auto n = static_cast<size_t>(fraction * live.size());
    std::vector<uint32_t> taken(live.end() - n, live.end());
    live.resize(live.size() - n);
    std::sort(live.begin(), live.end());
    return taken;
  }

  /** The index's slot -> stable ID map, on the host. */
  auto host_slot_ids(const jasper_index& idx) -> std::vector<uint32_t>
  {
    std::vector<uint32_t> ids(idx.n_slots());
    raft::update_host(ids.data(), idx.slot_ids().data_handle(), ids.size(), stream_);
    raft::resource::sync_stream(res_);
    return ids;
  }

  /**
   * After consolidate: no live slot has an edge to a removed slot, and removed slots have no
   * edges.
   */
  void check_consolidated(const jasper_index& idx, const std::unordered_set<uint32_t>& removed)
  {
    const auto n   = static_cast<int64_t>(idx.n_slots());
    const auto deg = static_cast<int64_t>(idx.graph_degree());
    std::vector<uint32_t> graph(n * deg);
    raft::update_host(graph.data(), idx.graph().data_handle(), graph.size(), stream_);
    auto slot_ids = host_slot_ids(idx);
    for (int64_t s = 0; s < n; s++) {
      const bool s_removed = removed.count(slot_ids[s]) > 0;
      for (int64_t j = 0; j < deg; j++) {
        const uint32_t nb = graph[s * deg + j];
        if (s_removed) {
          ASSERT_EQ(nb, kNotFound) << "removed slot " << s << " still has edges";
        } else if (nb != kNotFound) {
          ASSERT_LT(nb, n);
          ASSERT_EQ(removed.count(slot_ids[nb]), 0u)
            << "live slot " << s << " has an edge to removed slot " << nb;
        }
      }
    }
  }

  // ------------------------------------------------------------------------------------------
  // Tests
  // ------------------------------------------------------------------------------------------

  void test_build_search()
  {
    auto idx = build_prefix(ps_.n_rows, make_index_params());
    ASSERT_EQ(idx.size(), static_cast<uint32_t>(ps_.n_rows));
    ASSERT_EQ(idx.n_slots(), static_cast<uint32_t>(ps_.n_rows));
    ASSERT_EQ(idx.n_deleted(), 0u);
    ASSERT_EQ(idx.next_id(), static_cast<uint32_t>(ps_.n_rows));
    ASSERT_EQ(idx.dim(), static_cast<uint32_t>(ps_.dim));
    ASSERT_EQ(idx.graph_degree(), static_cast<uint32_t>(ps_.graph_degree));
    ASSERT_EQ(idx.graph().extent(0), ps_.n_rows);
    ASSERT_EQ(idx.graph().extent(1), ps_.graph_degree);

    auto got = run_search(idx, ps_.k, ps_.beam_width);
    EXPECT_TRUE(check_recall(got, iota_ids(0, ps_.n_rows), ps_.k, ps_.min_recall));
  }

  void test_extend()
  {
    const int64_t n0 = ps_.n_rows / 2;
    auto idx         = build_prefix(n0, make_index_params());
    ASSERT_EQ(idx.capacity(), static_cast<uint32_t>(n0));
    // Two batches; the first forces the storage to grow.
    extend_rows(idx, n0, ps_.n_rows - ps_.n_rows / 4);
    extend_rows(idx, ps_.n_rows - ps_.n_rows / 4, ps_.n_rows);
    ASSERT_EQ(idx.size(), static_cast<uint32_t>(ps_.n_rows));
    ASSERT_EQ(idx.next_id(), static_cast<uint32_t>(ps_.n_rows));
    ASSERT_GE(idx.capacity(), static_cast<uint32_t>(ps_.n_rows));

    auto got = run_search(idx, ps_.k, ps_.beam_width);
    EXPECT_TRUE(check_recall(got, iota_ids(0, ps_.n_rows), ps_.k, ps_.min_recall - 0.05));
  }

  void test_remove(bool with_filter)
  {
    auto idx     = build_prefix(ps_.n_rows, make_index_params());
    auto live    = iota_ids(0, ps_.n_rows);
    auto removed = take_random(live, 0.2, 42);
    remove_ids(idx, removed);
    ASSERT_EQ(idx.size(), live.size());
    ASSERT_EQ(idx.n_deleted(), removed.size());
    ASSERT_EQ(idx.n_slots(), static_cast<uint32_t>(ps_.n_rows));

    std::unordered_set<uint32_t> excluded(removed.begin(), removed.end());
    host_results got;
    if (with_filter) {
      // Filter out another 10% of the live IDs on top of the removed ones.
      auto filtered = take_random(live, 0.1, 7);
      excluded.insert(filtered.begin(), filtered.end());
      auto filtered_d = raft::make_device_vector<int64_t, int64_t>(res_, filtered.size());
      std::vector<int64_t> filtered64(filtered.begin(), filtered.end());
      raft::update_device(filtered_d.data_handle(), filtered64.data(), filtered64.size(), stream_);
      cuvs::core::bitset<uint32_t, int64_t> allowed(
        res_, raft::make_const_mdspan(filtered_d.view()), idx.next_id());
      got = run_search(
        idx, ps_.k, ps_.beam_width, cuvs::neighbors::filtering::bitset_filter(allowed.view()));
    } else {
      got = run_search(idx, ps_.k, ps_.beam_width);
    }
    expect_none_of(got, excluded);
    // The graph still routes through removed vectors, so recall stays close to a fresh build.
    EXPECT_TRUE(check_recall(got, live, ps_.k, ps_.min_recall - 0.1));
  }

  void test_consolidate()
  {
    auto idx     = build_prefix(ps_.n_rows, make_index_params());
    auto live    = iota_ids(0, ps_.n_rows);
    auto removed = take_random(live, 0.5, 43);
    remove_ids(idx, removed);
    consolidate(res_, consolidate_params{}, &idx);
    raft::resource::sync_stream(res_);
    ASSERT_EQ(idx.size(), live.size());
    ASSERT_EQ(idx.n_deleted(), removed.size());

    check_consolidated(idx, std::unordered_set<uint32_t>(removed.begin(), removed.end()));
    auto got = run_search(idx, ps_.k, ps_.beam_width);
    expect_none_of(got, std::unordered_set<uint32_t>(removed.begin(), removed.end()));
    EXPECT_TRUE(check_recall(got, live, ps_.k, ps_.min_recall - 0.05));
  }

  void test_compact()
  {
    auto idx     = build_prefix(ps_.n_rows, make_index_params());
    auto live    = iota_ids(0, ps_.n_rows);
    auto removed = take_random(live, 0.3, 44);
    remove_ids(idx, removed);
    const auto capacity = idx.capacity();
    compact(res_, &idx);
    raft::resource::sync_stream(res_);

    ASSERT_EQ(idx.size(), live.size());
    ASSERT_EQ(idx.n_slots(), live.size());
    ASSERT_EQ(idx.n_deleted(), 0u);
    ASSERT_EQ(idx.capacity(), capacity);
    ASSERT_EQ(idx.next_id(), static_cast<uint32_t>(ps_.n_rows));

    // Surviving IDs are unchanged: the slots hold exactly the live IDs.
    auto slot_ids = host_slot_ids(idx);
    std::sort(slot_ids.begin(), slot_ids.end());
    ASSERT_EQ(slot_ids, live);

    // The stored vectors moved with their IDs.
    {
      auto slots    = host_slot_ids(idx);
      const auto ld = idx.dataset().stride(0);
      std::vector<half> rows(static_cast<size_t>(idx.n_slots()) * ld);
      raft::update_host(rows.data(), idx.dataset().data_handle(), rows.size(), stream_);
      raft::resource::sync_stream(res_);
      for (size_t s = 0; s < slots.size(); s++) {
        for (int d = 0; d < ps_.dim; d++) {
          ASSERT_EQ(__half2float(rows[s * ld + d]), pool_f_[int64_t{slots[s]} * ps_.dim + d])
            << "slot " << s << " does not hold the vector of ID " << slots[s];
        }
      }
    }

    auto got = run_search(idx, ps_.k, ps_.beam_width);
    expect_none_of(got, std::unordered_set<uint32_t>(removed.begin(), removed.end()));
    EXPECT_TRUE(check_recall(got, live, ps_.k, ps_.min_recall - 0.05));

    // IDs no longer equal slots: extend continues the ID sequence, and remove must look IDs up.
    extend_rows(idx, ps_.n_rows, ps_.n_rows + ps_.n_rows / 10);
    for (uint32_t id = ps_.n_rows; id < static_cast<uint32_t>(ps_.n_rows + ps_.n_rows / 10); id++) {
      live.push_back(id);
    }
    auto removed2 = take_random(live, 0.1, 45);
    remove_ids(idx, removed2);
    got = run_search(idx, ps_.k, ps_.beam_width);
    expect_none_of(got, std::unordered_set<uint32_t>(removed2.begin(), removed2.end()));
    EXPECT_TRUE(check_recall(got, live, ps_.k, ps_.min_recall - 0.1));
  }

  void test_update_cycles()
  {
    const int64_t n0   = ps_.n_rows / 2;
    const int64_t step = ps_.n_rows / 10;
    auto idx           = build_prefix(n0, make_index_params());
    auto live          = iota_ids(0, n0);
    int64_t next_row   = n0;
    std::unordered_set<uint32_t> all_removed;
    for (int round = 0; round < 4; round++) {
      auto gone = take_random(live, 0.1, 100 + round);
      remove_ids(idx, gone);
      all_removed.insert(gone.begin(), gone.end());

      extend_rows(idx, next_row, next_row + step);
      for (int64_t r = next_row; r < next_row + step; r++) {
        live.push_back(static_cast<uint32_t>(r));
      }
      next_row += step;

      consolidate(res_, consolidate_params{}, &idx);
      if (round % 2 == 1) { compact(res_, &idx); }
      raft::resource::sync_stream(res_);

      ASSERT_EQ(idx.size(), live.size()) << "round " << round;
      ASSERT_EQ(idx.next_id(), static_cast<uint32_t>(next_row)) << "round " << round;
      if (round % 2 == 1) { ASSERT_EQ(idx.n_deleted(), 0u) << "round " << round; }
      auto got = run_search(idx, ps_.k, ps_.beam_width);
      expect_none_of(got, all_removed);
      EXPECT_TRUE(check_recall(got, live, ps_.k, ps_.min_recall - 0.1)) << "round " << round;
    }
  }

  void test_serialize()
  {
    auto idx     = build_prefix(ps_.n_rows, make_index_params());
    auto live    = iota_ids(0, ps_.n_rows);
    auto removed = take_random(live, 0.1, 46);
    remove_ids(idx, removed);
    auto before = run_search(idx, ps_.k, ps_.beam_width);

    tmp_index_file file;
    serialize(res_, file.filename, idx);
    jasper_index loaded(res_);
    deserialize(res_, file.filename, &loaded);

    ASSERT_EQ(loaded.metric(), idx.metric());
    ASSERT_EQ(loaded.size(), idx.size());
    ASSERT_EQ(loaded.n_slots(), idx.n_slots());
    ASSERT_EQ(loaded.n_deleted(), idx.n_deleted());
    ASSERT_EQ(loaded.next_id(), idx.next_id());
    ASSERT_EQ(loaded.medoid(), idx.medoid());
    ASSERT_EQ(loaded.dim(), idx.dim());
    ASSERT_EQ(loaded.graph_degree(), idx.graph_degree());

    auto after = run_search(loaded, ps_.k, ps_.beam_width);
    ASSERT_EQ(before.ids, after.ids);
    ASSERT_EQ(before.dists, after.dists);

    // The loaded index keeps working: consolidate, compact and extend it.
    compact(res_, &loaded);
    extend_rows(loaded, ps_.n_rows, ps_.n_rows + 10);
    ASSERT_EQ(loaded.size(), live.size() + 10);
  }

  raft::resources res_;
  AnnJasperInputs ps_;
  cuda::stream_ref stream_;
  int64_t pool_rows_ = 0;
  rmm::device_uvector<half> pool_;
  rmm::device_uvector<half> queries_;
  std::vector<float> pool_f_;
  std::vector<float> queries_f_;
};

inline auto generate_inputs() -> std::vector<AnnJasperInputs>
{
  // fp16 Gaussian data, which has no low intrinsic dimension and is the hard case for a graph.
  // Thresholds sit a little below the recall measured on an sm_120 GPU; recall grows
  // with graph degree, and inner product on unnormalized data is harder.
  std::vector<AnnJasperInputs> inputs;
  auto add = [&](std::vector<AnnJasperInputs> v) {
    inputs.insert(inputs.end(), v.begin(), v.end());
  };
  using cuvs::distance::DistanceType;
  // Measured minimum recall per degree: 0.679 (16), 0.860 (32), 0.958 (64).
  for (auto [degree, min_recall] : {std::pair{16, 0.6}, std::pair{32, 0.8}, std::pair{64, 0.9}}) {
    add(raft::util::itertools::product<AnnJasperInputs>({2000, 10000},
                                                        {3, 17, 64, 128},
                                                        {degree},
                                                        {DistanceType::L2Expanded},
                                                        {10},
                                                        {64},
                                                        {min_recall}));
  }
  // Measured minimum recall per degree: 0.738 (32), 0.894 (64).
  for (auto [degree, min_recall] : {std::pair{32, 0.65}, std::pair{64, 0.8}}) {
    add(raft::util::itertools::product<AnnJasperInputs>(
      {10000}, {17, 128}, {degree}, {DistanceType::InnerProduct}, {10}, {64}, {min_recall}));
  }
  // Larger k and beam width. Measured: 0.968 (L2), 0.977 (IP).
  add(raft::util::itertools::product<AnnJasperInputs>(
    {10000},
    {96},
    {32},
    {DistanceType::L2Expanded, DistanceType::InnerProduct},
    {64},
    {256},
    {0.9}));
  return inputs;
}

/** Inputs for the update tests: one moderate size per metric and degree. */
inline auto generate_update_inputs() -> std::vector<AnnJasperInputs>
{
  auto l2 = raft::util::itertools::product<AnnJasperInputs>(
    {5000}, {64, 33}, {32, 64}, {cuvs::distance::DistanceType::L2Expanded}, {10}, {64}, {0.85});
  auto ip = raft::util::itertools::product<AnnJasperInputs>(
    {5000}, {64}, {32}, {cuvs::distance::DistanceType::InnerProduct}, {10}, {64}, {0.7});
  l2.insert(l2.end(), ip.begin(), ip.end());
  return l2;
}

}  // namespace cuvs::neighbors::jasper
