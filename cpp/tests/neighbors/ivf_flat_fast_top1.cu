/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../src/neighbors/ivf_flat/detail/ivf_flat_assign.hpp"
#include "../test_utils.cuh"
#include <cuvs/core/bitset.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/linalg/map.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_flat {

using cuvs::distance::DistanceType;

// Source ids are offset beyond the 32-bit range, so an id that went through a 32-bit value shows.
constexpr int64_t kIdOffset = int64_t{5'000'000'000};

struct inputs {
  int64_t n_rows;
  int64_t n_queries;
  int64_t dim;
  uint32_t n_lists;
  uint32_t n_probes;  // 0: all lists
  DistanceType metric;
};

inline auto operator<<(std::ostream& os, const inputs& p) -> std::ostream&
{
  return os << "{rows=" << p.n_rows << " nq=" << p.n_queries << " dim=" << p.dim
            << " n_lists=" << p.n_lists << " n_probes=" << p.n_probes
            << " metric=" << static_cast<int>(p.metric) << "}";
}

class FastTop1Test : public ::testing::TestWithParam<inputs> {
 protected:
  void SetUp() override
  {
    const inputs p = GetParam();
    if (!detail::fused_available(static_cast<int>(p.dim))) {
      GTEST_SKIP() << "the fast path cannot run on this device";
    }
    stream_ = raft::resource::get_cuda_stream(res_).get();
    data_   = std::make_unique<raft::device_matrix<float, int64_t>>(
      raft::make_device_matrix<float, int64_t>(res_, p.n_rows, p.dim));
    queries_ = std::make_unique<raft::device_matrix<float, int64_t>>(
      raft::make_device_matrix<float, int64_t>(res_, p.n_queries, p.dim));
    raft::random::RngState rng(4321ULL);
    raft::random::normal(res_, rng, data_->data_handle(), p.n_rows * p.dim, 0.f, 1.f);
    raft::random::normal(res_, rng, queries_->data_handle(), p.n_queries * p.dim, 0.f, 1.f);

    index_params ip;
    ip.metric                   = p.metric;
    ip.n_lists                  = p.n_lists;
    ip.kmeans_n_iters           = 10;
    ip.kmeans_trainset_fraction = 1.0;
    ip.add_data_on_build        = false;
    idx_                        = std::make_unique<index<float, int64_t>>(
      build(res_, ip, raft::make_const_mdspan(data_->view())));
    auto ids = raft::make_device_vector<int64_t, int64_t>(res_, p.n_rows);
    raft::linalg::map_offset(res_, ids.view(), raft::add_const_op<int64_t>(kIdOffset));
    extend(res_,
           raft::make_const_mdspan(data_->view()),
           std::make_optional(raft::make_const_mdspan(ids.view())),
           idx_.get());
    raft::resource::sync_stream(res_);
  }

  // Runs ivf_flat::search with k = 1 and the given mode.
  void search_with(fast_top1_mode mode, std::vector<int64_t>& ids, std::vector<float>& dists)
  {
    const inputs p = GetParam();
    search_params sp;
    sp.n_probes  = p.n_probes == 0 ? p.n_lists : p.n_probes;
    sp.fast_top1 = mode;
    auto nb      = raft::make_device_matrix<int64_t, int64_t>(res_, p.n_queries, 1);
    auto di      = raft::make_device_matrix<float, int64_t>(res_, p.n_queries, 1);
    search(res_, sp, *idx_, raft::make_const_mdspan(queries_->view()), nb.view(), di.view());
    ids.resize(p.n_queries);
    dists.resize(p.n_queries);
    raft::update_host(ids.data(), nb.data_handle(), ids.size(), stream_);
    raft::update_host(dists.data(), di.data_handle(), dists.size(), stream_);
    raft::resource::sync_stream(res_);
  }

  // Checks the fast path against the default search over the current index.
  void expect_matches_default()
  {
    const inputs p = GetParam();
    std::vector<int64_t> ids_off, ids_on;
    std::vector<float> d_off, d_on;
    search_with(fast_top1_mode::OFF, ids_off, d_off);
    search_with(fast_top1_mode::ON, ids_on, d_on);
    const bool min_close = cuvs::distance::is_min_close(p.metric);
    int64_t same         = 0;
    int64_t far          = 0;
    for (int64_t q = 0; q < p.n_queries; q++) {
      ASSERT_GE(ids_on[q], kIdOffset) << "query " << q;
      const double tol = 1e-3 * std::max(1.0, std::fabs(double(d_off[q])));
      if (ids_on[q] == ids_off[q]) {
        same++;
        EXPECT_NEAR(d_on[q], d_off[q], tol) << "query " << q;
      } else {
        // A near-tie: the fast path's winner is at most marginally worse.
        const double worse = min_close ? double(d_on[q]) - d_off[q] : double(d_off[q]) - d_on[q];
        const double near  = 0.02 * std::max(1.0, std::fabs(double(d_off[q])));
        if (p.n_probes == 0) {
          EXPECT_LE(worse, near) << "query " << q;
        } else if (worse > near) {
          far++;
        }
      }
    }
    // Probing every list makes both searches exhaustive; with fewer probes the lists chosen can
    // differ between the TF32 and fp32 routing. A query whose nearest vector is in a list that only
    // one of them probed ends up far from the other's winner, so a few such queries are expected.
    const double min_agree = p.n_probes == 0 ? 0.99 : 0.9;
    EXPECT_GE(double(same) / double(p.n_queries), min_agree);
    EXPECT_LE(far, p.n_queries / 200);
  }

  raft::device_resources res_;
  cudaStream_t stream_ = nullptr;
  std::unique_ptr<raft::device_matrix<float, int64_t>> data_, queries_;
  std::unique_ptr<index<float, int64_t>> idx_;
};

// The fast path returns the stored (64-bit) source ids and the fp32 distance of the winner, and
// agrees with the default path up to near-ties in the TF32 scores.
TEST_P(FastTop1Test, MatchesDefaultSearch)
{
  const inputs p = GetParam();
  expect_matches_default();
  std::vector<int64_t> ids;
  std::vector<float> dists;
  search_with(fast_top1_mode::ON, ids, dists);
  for (int64_t q = 0; q < p.n_queries; q++) {
    ASSERT_LT(ids[q], kIdOffset + p.n_rows) << "query " << q;
  }
}

// ON throws where the fast path cannot serve the call, and OFF is not affected.
TEST_P(FastTop1Test, ThrowsWhenUnsupported)
{
  const inputs p = GetParam();
  search_params sp;
  sp.n_probes  = 4;
  sp.fast_top1 = fast_top1_mode::ON;
  auto q       = raft::make_const_mdspan(queries_->view());

  // k != 1
  {
    auto nb = raft::make_device_matrix<int64_t, int64_t>(res_, p.n_queries, 2);
    auto di = raft::make_device_matrix<float, int64_t>(res_, p.n_queries, 2);
    EXPECT_THROW(search(res_, sp, *idx_, q, nb.view(), di.view()), raft::exception);
  }
  auto nb = raft::make_device_matrix<int64_t, int64_t>(res_, p.n_queries, 1);
  auto di = raft::make_device_matrix<float, int64_t>(res_, p.n_queries, 1);
  // a sample filter
  {
    cuvs::core::bitset<uint32_t, int64_t> bits(res_, p.n_rows);
    auto filter = cuvs::neighbors::filtering::bitset_filter(bits.view());
    EXPECT_THROW(search(res_, sp, *idx_, q, nb.view(), di.view(), filter), raft::exception);
  }
  // a custom metric
  {
    auto with_udf       = sp;
    with_udf.metric_udf = "unused";
    EXPECT_THROW(search(res_, with_udf, *idx_, q, nb.view(), di.view()), raft::exception);
  }
  // the same call is fine with the default path
  sp.fast_top1 = fast_top1_mode::OFF;
  EXPECT_NO_THROW(search(res_, sp, *idx_, q, nb.view(), di.view()));
}

// Concurrent first calls compute the norms once and all see the same, complete values.
TEST_P(FastTop1Test, ConcurrentFirstCalls)
{
  const inputs p         = GetParam();
  constexpr int kThreads = 4;
  std::vector<std::vector<int64_t>> ids(kThreads);
  std::vector<std::vector<float>> dists(kThreads);
  std::vector<std::thread> threads;
  for (int t = 0; t < kThreads; t++) {
    threads.emplace_back([&, t] {
      raft::device_resources res;
      search_params sp;
      sp.n_probes  = p.n_probes == 0 ? p.n_lists : p.n_probes;
      sp.fast_top1 = fast_top1_mode::ON;
      auto nb      = raft::make_device_matrix<int64_t, int64_t>(res, p.n_queries, 1);
      auto di      = raft::make_device_matrix<float, int64_t>(res, p.n_queries, 1);
      search(res, sp, *idx_, raft::make_const_mdspan(queries_->view()), nb.view(), di.view());
      ids[t].resize(p.n_queries);
      dists[t].resize(p.n_queries);
      auto s = raft::resource::get_cuda_stream(res);
      raft::update_host(ids[t].data(), nb.data_handle(), p.n_queries, s);
      raft::update_host(dists[t].data(), di.data_handle(), p.n_queries, s);
      raft::resource::sync_stream(res);
    });
  }
  for (auto& th : threads) {
    th.join();
  }
  for (int t = 1; t < kThreads; t++) {
    EXPECT_EQ(ids[t], ids[0]);
    EXPECT_EQ(dists[t], dists[0]);
  }
}

// Vectors added after a call that used the fast path are found by the next one: copies of queries
// are their own nearest neighbors, and far-away scaled vectors are not picked. (`extend` hands the
// index its new lists, which also discards the norms kept so far.)
TEST_P(FastTop1Test, ExtendedVectorsAreFound)
{
  const inputs p = GetParam();
  std::vector<int64_t> ids;
  std::vector<float> dists;
  search_with(fast_top1_mode::ON, ids, dists);  // fills the norms
  constexpr int64_t kCopies = 64;
  const int64_t n_added     = 2 * kCopies;
  auto added                = raft::make_device_matrix<float, int64_t>(res_, n_added, p.dim);
  raft::copy(added.data_handle(), queries_->data_handle(), kCopies * p.dim, stream_);
  // 10 x another query: far from every query in L2, and orthogonal-ish in direction.
  raft::linalg::map(res_,
                    raft::make_device_vector_view<const float, int64_t>(
                      queries_->data_handle() + kCopies * p.dim, kCopies * p.dim),
                    raft::make_device_vector_view<float, int64_t>(
                      added.data_handle() + kCopies * p.dim, kCopies * p.dim),
                    raft::mul_const_op<float>(10.0f));
  auto added_ids = raft::make_device_vector<int64_t, int64_t>(res_, n_added);
  raft::linalg::map_offset(res_, added_ids.view(), raft::add_const_op<int64_t>(2 * kIdOffset));
  extend(res_,
         raft::make_const_mdspan(added.view()),
         std::make_optional(raft::make_const_mdspan(added_ids.view())),
         idx_.get());
  expect_matches_default();
  if (p.metric != DistanceType::InnerProduct) {
    // a copy of a query is its own nearest neighbor (not so by inner product)
    search_with(fast_top1_mode::ON, ids, dists);
    for (int64_t q = 0; q < kCopies; q++) {
      EXPECT_EQ(ids[q], 2 * kIdOffset + q) << "query " << q;
      EXPECT_NEAR(dists[q], 0.0f, 1e-3f) << "query " << q;
    }
  }
}

// Rows rewritten in place keep the sizes of the lists, so only discarding the norms kept by the
// index makes the next call see the new rows. The non-const `lists()` does that. The rows are
// replaced by far-away scaled vectors, whose norms are much larger than those of the old rows.
TEST_P(FastTop1Test, InPlaceListEditInvalidatesNorms)
{
  const inputs p = GetParam();
  if (p.metric == DistanceType::InnerProduct) { GTEST_SKIP() << "no norms are kept"; }
  std::vector<int64_t> ids;
  std::vector<float> dists;
  search_with(fast_top1_mode::ON, ids, dists);  // fills the norms

  constexpr uint32_t kRows = 8;
  auto& lists              = idx_->lists();
  uint32_t label           = 0;
  while (label < lists.size() && lists[label]->size.load() < kRows) {
    label++;
  }
  ASSERT_LT(label, lists.size());
  auto codes = raft::make_device_matrix<float, uint32_t>(res_, kRows, p.dim);
  raft::linalg::map(
    res_,
    raft::make_device_vector_view<const float, int64_t>(queries_->data_handle(), kRows * p.dim),
    raft::make_device_vector_view<float, int64_t>(codes.data_handle(), kRows * p.dim),
    raft::mul_const_op<float>(10.0f));
  helpers::codepacker::pack(
    res_, raft::make_const_mdspan(codes.view()), idx_->veclen(), 0, lists[label]->data.view());
  raft::resource::sync_stream(res_);
  expect_matches_default();
}

// Lists grown in place through the const `lists()` leave the norms kept by the index describing
// fewer rows. The next call must not use them: it recomputes them, so the added rows, which are far
// from every query, still do not win. Only L2 tells far rows apart this way.
TEST_P(FastTop1Test, GrownListsWithoutInvalidationRecomputeNorms)
{
  const inputs p = GetParam();
  if (p.metric != DistanceType::L2Expanded && p.metric != DistanceType::L2SqrtExpanded) {
    GTEST_SKIP() << "far rows are told apart by L2 only";
  }
  constexpr uint32_t kFarRows = 4;
  if (p.n_probes != 0 || p.n_queries < kFarRows) {
    GTEST_SKIP() << "the lists that grow must be probed";
  }
  std::vector<int64_t> ids, ids_grown;
  std::vector<float> dists, dists_grown;
  search_with(fast_top1_mode::ON, ids, dists);  // fills the norms

  auto far_rows = raft::make_device_matrix<float, uint32_t>(res_, kFarRows, p.dim);
  raft::linalg::map(
    res_,
    raft::make_device_vector_view<const float, int64_t>(queries_->data_handle(), kFarRows * p.dim),
    raft::make_device_vector_view<float, int64_t>(far_rows.data_handle(), kFarRows * p.dim),
    raft::mul_const_op<float>(100.0f));
  bool grown = false;
  for (const auto& list : std::as_const(*idx_).lists()) {
    const uint32_t old_size = list->size.load();
    const uint32_t n_add    = std::min<uint32_t>(kFarRows, list->indices.extent(0) - old_size);
    if (n_add == 0) { continue; }
    helpers::codepacker::pack(
      res_,
      raft::make_device_matrix_view<const float, uint32_t>(far_rows.data_handle(), n_add, p.dim),
      idx_->veclen(),
      old_size,
      list->data.view());
    std::vector<int64_t> new_ids(n_add, 3 * kIdOffset);
    raft::update_device(list->indices.data_handle() + old_size, new_ids.data(), n_add, stream_);
    list->size.store(old_size + n_add);
    grown = true;
  }
  if (!grown) { GTEST_SKIP() << "no list has spare capacity"; }
  raft::resource::sync_stream(res_);

  search_with(fast_top1_mode::ON, ids_grown, dists_grown);
  EXPECT_EQ(ids_grown, ids);
  EXPECT_EQ(dists_grown, dists);
}

// With little workspace the queries are processed in tiles, with the same result.
TEST_P(FastTop1Test, SmallWorkspaceGivesTheSameResult)
{
  const inputs p = GetParam();
  std::vector<int64_t> ids, ids_small;
  std::vector<float> dists, dists_small;
  search_with(fast_top1_mode::ON, ids, dists);

  raft::device_resources res;
  raft::resource::set_workspace_to_pool_resource(res, 4 * 1024 * 1024);
  search_params sp;
  sp.n_probes  = p.n_probes == 0 ? p.n_lists : p.n_probes;
  sp.fast_top1 = fast_top1_mode::ON;
  auto nb      = raft::make_device_matrix<int64_t, int64_t>(res, p.n_queries, 1);
  auto di      = raft::make_device_matrix<float, int64_t>(res, p.n_queries, 1);
  search(res, sp, *idx_, raft::make_const_mdspan(queries_->view()), nb.view(), di.view());
  ids_small.resize(p.n_queries);
  dists_small.resize(p.n_queries);
  auto s = raft::resource::get_cuda_stream(res);
  raft::update_host(ids_small.data(), nb.data_handle(), p.n_queries, s);
  raft::update_host(dists_small.data(), di.data_handle(), p.n_queries, s);
  raft::resource::sync_stream(res);
  EXPECT_EQ(ids_small, ids);
  EXPECT_EQ(dists_small, dists);
}

// A query view that is not 16-byte aligned gives the same result as an aligned copy.
TEST_P(FastTop1Test, MisalignedQueries)
{
  const inputs p = GetParam();
  std::vector<int64_t> ids, ids_shifted;
  std::vector<float> dists, dists_shifted;
  search_with(fast_top1_mode::ON, ids, dists);

  const int64_t n = p.n_queries * p.dim;
  auto buffer     = raft::make_device_vector<float, int64_t>(res_, n + 1);
  raft::copy(buffer.data_handle() + 1, queries_->data_handle(), n, stream_);
  search_params sp;
  sp.n_probes  = p.n_probes == 0 ? p.n_lists : p.n_probes;
  sp.fast_top1 = fast_top1_mode::ON;
  auto nb      = raft::make_device_matrix<int64_t, int64_t>(res_, p.n_queries, 1);
  auto di      = raft::make_device_matrix<float, int64_t>(res_, p.n_queries, 1);
  search(res_,
         sp,
         *idx_,
         raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
           buffer.data_handle() + 1, p.n_queries, p.dim),
         nb.view(),
         di.view());
  ids_shifted.resize(p.n_queries);
  dists_shifted.resize(p.n_queries);
  raft::update_host(ids_shifted.data(), nb.data_handle(), ids_shifted.size(), stream_);
  raft::update_host(dists_shifted.data(), di.data_handle(), dists_shifted.size(), stream_);
  raft::resource::sync_stream(res_);
  EXPECT_EQ(ids_shifted, ids);
  EXPECT_EQ(dists_shifted, dists);
}

// A dimension that is not a multiple of 4 is rejected by ON.
TEST(FastTop1Unsupported, DimNotDivisibleByFour)
{
  raft::device_resources res;
  constexpr int64_t n = 500, dim = 30;
  auto data    = raft::make_device_matrix<float, int64_t>(res, n, dim);
  auto queries = raft::make_device_matrix<float, int64_t>(res, 8, dim);
  raft::random::RngState rng(1ULL);
  raft::random::normal(res, rng, data.data_handle(), n * dim, 0.f, 1.f);
  raft::random::normal(res, rng, queries.data_handle(), 8 * dim, 0.f, 1.f);
  index_params ip;
  ip.n_lists = 8;
  auto idx   = build(res, ip, raft::make_const_mdspan(data.view()));
  search_params sp;
  sp.fast_top1 = fast_top1_mode::ON;
  auto nb      = raft::make_device_matrix<int64_t, int64_t>(res, 8, 1);
  auto di      = raft::make_device_matrix<float, int64_t>(res, 8, 1);
  EXPECT_THROW(search(res, sp, idx, raft::make_const_mdspan(queries.view()), nb.view(), di.view()),
               raft::exception);
}

const std::vector<inputs> kInputs = {
  {20000, 2000, 64, 64, 0, DistanceType::L2Expanded},
  {20000, 2000, 64, 64, 0, DistanceType::L2SqrtExpanded},
  {20000, 2000, 64, 64, 0, DistanceType::InnerProduct},
  {20000, 2000, 64, 64, 0, DistanceType::CosineExpanded},
  {20000, 2000, 64, 64, 8, DistanceType::L2Expanded},
  {20000, 2000, 64, 64, 8, DistanceType::CosineExpanded},
  {30000, 1500, 96, 100, 10, DistanceType::L2Expanded},
  {30000, 1500, 128, 100, 0, DistanceType::InnerProduct},
};

INSTANTIATE_TEST_CASE_P(FastTop1, FastTop1Test, ::testing::ValuesIn(kInputs));

}  // namespace cuvs::neighbors::ivf_flat
