/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../range_test_utils.cuh"

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/bitset.cuh>
#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>

namespace cuvs::neighbors::ivf_flat {

using cuvs::distance::DistanceType;
namespace rt = cuvs::neighbors::range_test;

struct range_inputs {
  int64_t n_rows;
  int64_t dim;
  uint32_t n_lists;
  int64_t n_queries;
  DistanceType metric;
  int64_t k_target;  // the radius admits about this many neighbors per query
  bool per_query;    // one radius per query (else one for the batch)
};

inline auto operator<<(std::ostream& os, const range_inputs& p) -> std::ostream&
{
  return os << "{n=" << p.n_rows << ", dim=" << p.dim << ", n_lists=" << p.n_lists
            << ", nq=" << p.n_queries << ", metric=" << int(p.metric) << ", k=" << p.k_target
            << ", per_query=" << p.per_query << "}";
}

template <typename T>
auto make_values(int64_t n, int64_t dim, bool normalize, uint64_t seed) -> std::vector<T>
{
  std::mt19937_64 rng(seed);
  std::vector<T> out(n * dim);
  if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
    const int lo = std::is_same_v<T, int8_t> ? -12 : 0, hi = std::is_same_v<T, int8_t> ? 12 : 24;
    std::uniform_int_distribution<int> u(lo, hi);
    for (auto& v : out) {
      v = static_cast<T>(u(rng));
    }
  } else {
    std::normal_distribution<float> g(0.f, 1.f);
    std::vector<float> row(dim);
    for (int64_t r = 0; r < n; r++) {
      double s = 0;
      for (auto& v : row) {
        v = g(rng);
        s += double(v) * v;
      }
      const float scale = normalize ? float(1.0 / std::sqrt(s)) : 1.f;
      for (int64_t d = 0; d < dim; d++) {
        out[r * dim + d] = static_cast<T>(row[d] * scale);
      }
    }
  }
  return out;
}

/** Queries: half near dataset rows (so that answers are not empty), half random. */
template <typename T>
auto make_queries(const std::vector<T>& data,
                  int64_t n,
                  int64_t dim,
                  int64_t n_queries,
                  bool normalize,
                  uint64_t seed) -> std::vector<T>
{
  auto rnd = make_values<T>(n_queries, dim, normalize, seed);
  std::mt19937_64 rng(seed + 1);
  for (int64_t q = 0; q < n_queries; q += 2) {
    const int64_t src = std::uniform_int_distribution<int64_t>(0, n - 1)(rng);
    for (int64_t d = 0; d < dim; d++) {
      if constexpr (std::is_integral_v<T>) {
        rnd[q * dim + d] = data[src * dim + d];
      } else {
        rnd[q * dim + d] =
          static_cast<T>(0.9f * float(data[src * dim + d]) + 0.1f * float(rnd[q * dim + d]));
      }
    }
  }
  return rnd;
}

template <typename T>
class RangeIvfFlatTest : public ::testing::TestWithParam<range_inputs> {
 protected:
  void SetUp() override
  {
    raft::resource::set_workspace_to_pool_resource(res_, int64_t(1) << 30);
    p_ = GetParam();
    const bool nz =
      p_.metric == DistanceType::InnerProduct || p_.metric == DistanceType::CosineExpanded;
    data_h_    = make_values<T>(p_.n_rows, p_.dim, nz, 42);
    queries_h_ = make_queries<T>(data_h_, p_.n_rows, p_.dim, p_.n_queries, nz, 43);
    tune_h_    = make_queries<T>(data_h_, p_.n_rows, p_.dim, 4 * p_.n_queries, nz, 44);
    data_.emplace(raft::make_device_matrix<T, int64_t>(res_, p_.n_rows, p_.dim));
    queries_.emplace(raft::make_device_matrix<T, int64_t>(res_, p_.n_queries, p_.dim));
    tune_.emplace(raft::make_device_matrix<T, int64_t>(res_, 4 * p_.n_queries, p_.dim));
    raft::update_device(data_->data_handle(), data_h_.data(), data_h_.size(), stream());
    raft::update_device(queries_->data_handle(), queries_h_.data(), queries_h_.size(), stream());
    raft::update_device(tune_->data_handle(), tune_h_.data(), tune_h_.size(), stream());
    index_params ip;
    ip.n_lists                  = p_.n_lists;
    ip.metric                   = p_.metric;
    ip.kmeans_trainset_fraction = 1.0;
    index_.emplace(build(res_, ip, raft::make_const_mdspan(data_->view())));
    dist_  = rt::brute_force_distances(res_,
                                      data_->data_handle(),
                                      p_.n_rows,
                                      queries_->data_handle(),
                                      p_.n_queries,
                                      p_.dim,
                                      p_.metric,
                                      &bounds_);
    radii_ = rt::kth_radii(dist_, p_.n_rows, p_.n_queries, p_.metric, p_.k_target);
    if (!p_.per_query) {
      auto r = radii_;
      std::nth_element(r.begin(), r.begin() + r.size() / 2, r.end());
      radii_ = {r[r.size() / 2]};
    } else if (p_.n_queries > 1) {
      radii_[1] = std::nanf("");  // matches nothing
    }
    radii_d_.emplace(raft::make_device_vector<float, int64_t>(res_, radii_.size()));
    raft::update_device(radii_d_->data_handle(), radii_.data(), radii_.size(), stream());
    // tie band: the per-pair bound of the search's fp32 arithmetic (see rt::pairwise_fp64), and no
    // band for integer data, whose decisions are exact
    ref_ =
      rt::make_reference(dist_, p_.n_rows, p_.n_queries, p_.metric, radii_, 0.0, nullptr, &bounds_);
  }

  auto stream() { return raft::resource::get_cuda_stream(res_); }

  auto radii_view() { return raft::make_const_mdspan(radii_d_->view()); }

  /** The radii of queries [q0, q0 + b): the batch radius, or a slice of the per-query radii. */
  auto radii_slice(int64_t q0, int64_t b) -> raft::device_vector_view<const float, int64_t>
  {
    if (radii_.size() == 1) { return radii_view(); }
    return raft::make_device_vector_view<const float, int64_t>(radii_d_->data_handle() + q0, b);
  }

  auto owning(const range_search_params& sp,
              raft::device_matrix_view<const T, int64_t, raft::row_major> q,
              raft::device_vector_view<const float, int64_t> radii,
              const cuvs::neighbors::filtering::base_filter& filter =
                cuvs::neighbors::filtering::none_sample_filter{},
              std::optional<raft::device_vector_view<const float, int64_t>> margins = std::nullopt)
    -> rt::host_csr
  {
    auto out =
      raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res_, q.extent(0), p_.n_rows);
    range_search(res_, sp, *index_, q, radii, margins, out, filter);
    return rt::to_host_csr(res_, out);
  }

  void test_exact()
  {
    range_search_params sp;
    int64_t n_maybe = 0;
    for (auto& v : ref_.maybe) {
      n_maybe += v.size();
    }
    const int64_t cap = ref_.total_sure() + n_maybe + 16;
    auto offs         = raft::make_device_vector<int64_t, int64_t>(res_, p_.n_queries + 1);
    auto inds         = raft::make_device_vector<int64_t, int64_t>(res_, cap);
    auto dsts         = raft::make_device_vector<float, int64_t>(res_, cap);
    auto nn           = raft::make_device_scalar<int64_t>(res_, 0);
    auto st           = raft::make_device_vector<range_status, int64_t>(res_, p_.n_queries);
    range_search(res_,
                 sp,
                 *index_,
                 raft::make_const_mdspan(queries_->view()),
                 radii_view(),
                 std::nullopt,
                 offs.view(),
                 inds.view(),
                 std::make_optional(dsts.view()),
                 nn.view(),
                 std::make_optional(st.view()));
    int64_t total = 0;
    raft::update_host(&total, nn.data_handle(), 1, stream());
    raft::resource::sync_stream(res_);
    ASSERT_LE(total, cap) << "more pairs than the reference allows";
    auto got = rt::to_host_csr(
      res_, offs.data_handle(), p_.n_queries, inds.data_handle(), dsts.data_handle());
    std::vector<range_status> status(p_.n_queries);
    raft::update_host(status.data(), st.data_handle(), p_.n_queries, stream());
    raft::resource::sync_stream(res_);
    ASSERT_EQ(total, got.offsets.back());
    for (auto s : status) {
      ASSERT_EQ(s, range_status::complete);
    }
    auto qy = rt::check_answer(got, ref_, {}, 0.0);
    EXPECT_EQ(qy.missed_pairs, 0) << p_;
    EXPECT_EQ(qy.false_pairs, 0) << p_;
    // the tie band leaves almost every pair checked: besides the pair that defines each query's
    // radius (its k-th neighbor, exactly at the radius), at most 2% of the pairs
    EXPECT_LE(qy.maybe_pairs, p_.n_queries + qy.sure_pairs / 50) << p_;
    if constexpr (std::is_integral_v<T>) {
      if (p_.metric != DistanceType::CosineExpanded) { EXPECT_EQ(qy.maybe_pairs, 0) << p_; }
    }
    if (p_.per_query && p_.n_queries > 1) { EXPECT_EQ(got.offsets[2] - got.offsets[1], 0); }

    // owning form: identical
    auto own = owning(sp, raft::make_const_mdspan(queries_->view()), radii_view());
    rt::expect_identical(own, got);
    // repeated: identical
    rt::expect_identical(owning(sp, raft::make_const_mdspan(queries_->view()), radii_view()), got);
    exact_ = got;
  }

  void test_overflow()
  {
    range_search_params sp;
    const int64_t total = exact_.offsets.back();
    if (total < 4) { return; }
    const int64_t cap = total / 2;
    auto offs         = raft::make_device_vector<int64_t, int64_t>(res_, p_.n_queries + 1);
    auto inds         = raft::make_device_vector<int64_t, int64_t>(res_, cap);
    auto dsts         = raft::make_device_vector<float, int64_t>(res_, cap);
    auto nn           = raft::make_device_scalar<int64_t>(res_, 0);
    auto st           = raft::make_device_vector<range_status, int64_t>(res_, p_.n_queries);
    range_search(res_,
                 sp,
                 *index_,
                 raft::make_const_mdspan(queries_->view()),
                 radii_view(),
                 std::nullopt,
                 offs.view(),
                 inds.view(),
                 std::make_optional(dsts.view()),
                 nn.view(),
                 std::make_optional(st.view()));
    std::vector<int64_t> o(p_.n_queries + 1), ind(cap);
    std::vector<range_status> status(p_.n_queries);
    int64_t n = 0;
    raft::update_host(o.data(), offs.data_handle(), o.size(), stream());
    raft::update_host(status.data(), st.data_handle(), p_.n_queries, stream());
    raft::update_host(&n, nn.data_handle(), 1, stream());
    raft::resource::sync_stream(res_);
    // the rows within the capacity: written, or filled with -1 when the sink did not keep the row
    // whole (the slots of a row past the capacity are never written)
    for (int64_t q = 0; q < p_.n_queries; q++) {
      if (o[q + 1] <= cap && o[q + 1] > o[q]) {
        raft::update_host(ind.data() + o[q], inds.data_handle() + o[q], o[q + 1] - o[q], stream());
      }
    }
    raft::resource::sync_stream(res_);
    EXPECT_EQ(n, total);
    EXPECT_EQ(o, exact_.offsets);  // exact even when the output overflows
    int64_t n_overflow = 0;
    for (int64_t q = 0; q < p_.n_queries; q++) {
      const auto s = status[q];
      ASSERT_NE(s, range_status::incomplete);
      if (s == range_status::complete) {
        if (o[q + 1] > o[q]) { ASSERT_LE(o[q + 1], cap); }  // an empty row is always complete
        for (int64_t i = o[q]; i < o[q + 1]; i++) {
          ASSERT_EQ(ind[i], exact_.indices[i]);
        }
      } else {
        n_overflow++;
        if (o[q + 1] <= cap) {
          for (int64_t i = o[q]; i < o[q + 1]; i++) {
            ASSERT_EQ(ind[i], -1);
          }
        }
      }
      if (o[q + 1] > cap && o[q + 1] > o[q]) { EXPECT_EQ(s, range_status::overflow); }
    }
    EXPECT_GT(n_overflow, 0);
    // the owning form with a tiny first pass searches the overflowing queries again
    range_search_params small;
    small.capacity_hint = 1;
    rt::expect_identical(owning(small, raft::make_const_mdspan(queries_->view()), radii_view()),
                         exact_);
  }

  void test_batches()
  {
    range_search_params sp;
    for (int64_t step : {int64_t(1), int64_t(7), int64_t(33)}) {
      rt::host_csr cat;
      cat.offsets = {0};
      for (int64_t q0 = 0; q0 < p_.n_queries; q0 += step) {
        const int64_t b = std::min(step, p_.n_queries - q0);
        auto qv         = raft::make_device_matrix_view<const T, int64_t>(
          queries_->data_handle() + q0 * p_.dim, b, p_.dim);
        auto part = owning(sp, qv, radii_slice(q0, b));
        for (int64_t j = 0; j < b; j++) {
          cat.offsets.push_back(cat.offsets.back() + part.offsets[j + 1] - part.offsets[j]);
        }
        cat.indices.insert(cat.indices.end(), part.indices.begin(), part.indices.end());
        cat.distances.insert(cat.distances.end(), part.distances.begin(), part.distances.end());
      }
      rt::expect_identical(cat, exact_);
    }
  }

  void test_filter()
  {
    // keep the rows whose index is not a multiple of 3
    std::vector<bool> keep(p_.n_rows);
    for (int64_t i = 0; i < p_.n_rows; i++) {
      keep[i] = i % 3 != 0;
    }
    cuvs::core::bitset<uint32_t, int64_t> bs(res_, p_.n_rows);
    std::vector<uint32_t> words(raft::div_rounding_up_safe<int64_t>(p_.n_rows, 32), 0);
    for (int64_t i = 0; i < p_.n_rows; i++) {
      if (keep[i]) { words[i / 32] |= 1u << (i % 32); }
    }
    raft::update_device(bs.data(), words.data(), words.size(), stream());
    cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(bs.view());
    auto got = owning(
      range_search_params{}, raft::make_const_mdspan(queries_->view()), radii_view(), filter);
    auto ref =
      rt::make_reference(dist_, p_.n_rows, p_.n_queries, p_.metric, radii_, 0.0, &keep, &bounds_);
    auto qy = rt::check_answer(got, ref, {}, 0.0);
    EXPECT_EQ(qy.missed_pairs, 0);
    EXPECT_EQ(qy.false_pairs, 0);
  }

  /** Two batches appended through n_neighbors, a count-only call, a host radius, no queries. */
  void test_append_and_count()
  {
    const int64_t nq = p_.n_queries, h = nq / 2;
    const int64_t total = exact_.offsets.back();
    auto offs           = raft::make_device_vector<int64_t, int64_t>(res_, nq + 1);
    auto inds           = raft::make_device_vector<int64_t, int64_t>(res_, total);
    auto dsts           = raft::make_device_vector<float, int64_t>(res_, total);
    auto nn             = raft::make_device_scalar<int64_t>(res_, 0);
    for (int part = 0; part < 2; part++) {
      const int64_t q0 = part == 0 ? 0 : h;
      const int64_t b  = part == 0 ? h : nq - h;
      range_search(res_,
                   range_search_params{},
                   *index_,
                   raft::make_device_matrix_view<const T, int64_t>(
                     queries_->data_handle() + q0 * p_.dim, b, p_.dim),
                   radii_slice(q0, b),
                   std::nullopt,
                   raft::make_device_vector_view<int64_t, int64_t>(offs.data_handle() + q0, b + 1),
                   inds.view(),
                   std::make_optional(dsts.view()),
                   nn.view());
    }
    rt::expect_identical(
      rt::to_host_csr(res_, offs.data_handle(), nq, inds.data_handle(), dsts.data_handle()),
      exact_);
    // count only: no capacity; exact offsets and count, and every non-empty row overflows
    auto none = raft::make_device_vector<int64_t, int64_t>(res_, 0);
    auto st   = raft::make_device_vector<range_status, int64_t>(res_, nq);
    auto nn0  = raft::make_device_scalar<int64_t>(res_, 0);
    range_search(res_,
                 range_search_params{},
                 *index_,
                 raft::make_const_mdspan(queries_->view()),
                 radii_view(),
                 std::nullopt,
                 offs.view(),
                 none.view(),
                 std::nullopt,
                 nn0.view(),
                 std::make_optional(st.view()));
    std::vector<int64_t> o(nq + 1);
    std::vector<range_status> status(nq);
    int64_t n = 0;
    raft::update_host(o.data(), offs.data_handle(), nq + 1, stream());
    raft::update_host(status.data(), st.data_handle(), nq, stream());
    raft::update_host(&n, nn0.data_handle(), 1, stream());
    raft::resource::sync_stream(res_);
    EXPECT_EQ(o, exact_.offsets);
    EXPECT_EQ(n, total);
    for (int64_t q = 0; q < nq; q++) {
      EXPECT_EQ(status[q], o[q + 1] > o[q] ? range_status::overflow : range_status::complete);
    }
    // one host radius: the same as a device radius
    if (radii_.size() == 1) {
      auto out =
        raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res_, nq, p_.n_rows);
      range_search(res_,
                   range_search_params{},
                   *index_,
                   raft::make_const_mdspan(queries_->view()),
                   radii_[0],
                   std::nullopt,
                   out);
      rt::expect_identical(rt::to_host_csr(res_, out), exact_);
    }
    // no queries: row_offsets[0] is n_neighbors, which is unchanged
    auto q0   = raft::make_device_matrix_view<const T, int64_t>(queries_->data_handle(), 0, p_.dim);
    auto off0 = raft::make_device_vector<int64_t, int64_t>(res_, 1);
    auto nnz  = raft::make_device_scalar<int64_t>(res_, 3);
    range_search(res_,
                 range_search_params{},
                 *index_,
                 q0,
                 radii_slice(0, 0),
                 std::nullopt,
                 off0.view(),
                 inds.view(),
                 std::nullopt,
                 nnz.view());
    int64_t o0 = -1, n0 = -1;
    raft::update_host(&o0, off0.data_handle(), 1, stream());
    raft::update_host(&n0, nnz.data_handle(), 1, stream());
    raft::resource::sync_stream(res_);
    EXPECT_EQ(o0, 3);
    EXPECT_EQ(n0, 3);
  }

  raft::resources res_;
  range_inputs p_;
  std::vector<T> data_h_, queries_h_, tune_h_;
  std::optional<raft::device_matrix<T, int64_t>> data_, queries_, tune_;
  std::optional<raft::device_vector<float, int64_t>> radii_d_;
  std::optional<index<T, int64_t>> index_;
  std::vector<double> dist_, bounds_;
  std::vector<float> radii_;
  rt::reference ref_;
  rt::host_csr exact_;
};

inline auto small_inputs() -> std::vector<range_inputs>
{
  std::vector<range_inputs> v;
  for (int64_t dim : {64, 96, 128, 192, 768, 100}) {
    for (auto m : {DistanceType::InnerProduct,
                   DistanceType::CosineExpanded,
                   DistanceType::L2Expanded,
                   DistanceType::L2SqrtExpanded}) {
      v.push_back({4000, dim, 32, 40, m, 30, true});
    }
  }
  v.push_back({4000, 64, 32, 40, DistanceType::InnerProduct, 300, false});
  v.push_back({4000, 64, 32, 1, DistanceType::L2Expanded, 30, false});  // a single query
  v.push_back(
    {4000, 64, 32, 300, DistanceType::InnerProduct, 10, true});     // several groups per list
  v.push_back({50, 16, 4, 20, DistanceType::L2Expanded, 5, true});  // tiny lists
  return v;
}

inline auto medium_inputs() -> std::vector<range_inputs>
{
  return {{200000, 128, 512, 64, DistanceType::InnerProduct, 100, true},
          {200000, 128, 512, 64, DistanceType::L2Expanded, 100, false},
          {100000, 768, 256, 32, DistanceType::CosineExpanded, 1000, true}};
}

/**
 * Per element type: the exact answer against brute force in both forms, exact offsets and
 * `overflow` statuses at half the capacity, batch invariance, a bitset filter, appends through
 * n_neighbors and a count-only call.
 */
#define CUVS_IVF_FLAT_RANGE_TESTS(T, NAME)                                   \
  using NAME = RangeIvfFlatTest<T>;                                          \
  TEST_P(NAME, Exact)                                                        \
  {                                                                          \
    this->test_exact();                                                      \
    this->test_overflow();                                                   \
    this->test_batches();                                                    \
    this->test_filter();                                                     \
    this->test_append_and_count();                                           \
  }                                                                          \
  INSTANTIATE_TEST_CASE_P(Small, NAME, ::testing::ValuesIn(small_inputs())); \
  INSTANTIATE_TEST_CASE_P(Medium, NAME, ::testing::ValuesIn(medium_inputs()));

}  // namespace cuvs::neighbors::ivf_flat
