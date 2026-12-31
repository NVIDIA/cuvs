/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../../src/neighbors/ivf_rabitq/bitplane/rotation.cuh"
#include "../../../src/neighbors/ivf_rabitq/bitplane/scan_planner.hpp"
#include "../../../src/neighbors/ivf_rabitq/bitplane/search.cuh"
#include "../range_property_utils.cuh"
#include "../range_test_utils.cuh"
#include "bitplane_test_data.cuh"
#include "row_file_test_utils.cuh"

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/util/file_io.hpp>

#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/memory_type.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cuda/stream_ref>

#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <ostream>
#include <random>
#include <set>
#include <sstream>
#include <tuple>
#include <type_traits>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq {

namespace rt = cuvs::neighbors::range_test;
namespace rp = cuvs::neighbors::range_property;
using cuvs::distance::DistanceType;

/** range_failure_probability matches reference values; range_error_multiplier is its inverse. */
TEST(IvfRabitqRangeFailureBudget, ExactTail)
{
  // P(sqrt(D - 1) z > eps0), z a coordinate of a uniform unit vector in R^(D - 1); reference values
  // from independent numerical integration of the density
  EXPECT_NEAR(helpers::range_failure_probability(4.26, 768), 9.2887e-6, 1e-9);
  EXPECT_NEAR(helpers::range_failure_probability(4.26, 64), 2.41873e-6, 1e-10);
  EXPECT_NEAR(helpers::range_failure_probability(4.75, 768), 8.7290e-7, 1e-10);
  EXPECT_EQ(helpers::range_failure_probability(30.0, 768), 0.0);
  EXPECT_NEAR(helpers::range_failure_probability(0.0, 768), 0.5, 1e-12);
  // the inverse, rounded up to 1e-3; three code levels at a budget of 1e-5 give eps0 = 4.479
  EXPECT_NEAR(helpers::range_error_multiplier(1e-5, 768), 4.244, 1e-9);
  EXPECT_NEAR(helpers::range_error_multiplier(1e-5 / 3, 768), 4.479, 1e-9);
  for (int64_t d : {64, 128, 192, 256, 1024}) {
    for (double p : {1e-2, 1e-5, 1e-7}) {
      const double e = helpers::range_error_multiplier(p, d);
      EXPECT_LE(helpers::range_failure_probability(e, d), p);
      EXPECT_GT(helpers::range_failure_probability(e - 1e-3, d), p);
    }
  }
}

struct range_inputs {
  int64_t n_rows;
  int64_t n_queries;
  uint32_t dim;
  uint32_t n_lists;
  uint32_t bits;
  std::vector<uint32_t> level_bits;
  factor_dtype level0_factors;
  DistanceType metric;
  rotation_kind rotation;
  bool half_rows;
  cuvs::cluster::kmeans::kmeans_type kmeans = cuvs::cluster::kmeans::kmeans_type::KMeansBalanced;
};

inline auto operator<<(std::ostream& os, const range_inputs& p) -> std::ostream&
{
  os << "{n=" << p.n_rows << ", nq=" << p.n_queries << ", dim=" << p.dim << ", lists=" << p.n_lists
     << ", bits=" << p.bits << ", levels={";
  for (size_t k = 0; k < p.level_bits.size(); k++) {
    os << (k ? "," : "") << p.level_bits[k];
  }
  return os << "}, f16=" << (p.level0_factors == factor_dtype::float16)
            << ", metric=" << static_cast<int>(p.metric) << ", rot=" << static_cast<int>(p.rotation)
            << ", half=" << p.half_rows << ", kmeans=" << static_cast<int>(p.kmeans) << "}";
}

/** Owning search of a whole batch, returned on the host. */
template <typename T>
auto owning_search(
  raft::resources const& res,
  const range_search_params& sp,
  const bitplane_index<T, int64_t>& index,
  raft::device_matrix_view<const float, int64_t> queries,
  raft::device_vector_view<const float, int64_t> radii,
  std::optional<raft::device_vector_view<const float, int64_t>> margins = std::nullopt,
  const cuvs::neighbors::filtering::base_filter& filter =
    cuvs::neighbors::filtering::none_sample_filter{}) -> rt::host_csr
{
  auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(
    res, queries.extent(0), index.size());
  range_search(res, sp, index, queries, radii, margins, csr, filter);
  return rt::to_host_csr(res, csr);
}

/** Whether the device runs the tensor-core scan (sm_80 and newer). */
inline bool device_has_mma()
{
  int dev = 0, major = 0;
  RAFT_CUDA_TRY(cudaGetDevice(&dev));
  RAFT_CUDA_TRY(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
  return major >= 8;
}

/**
 * Pairs whose returned distance is further from the fp64 distance than from the radius. A pair
 * accepted by a code level has its whole interval (estimate +- half-width) inside the radius, so
 * |estimate - distance| <= half-width <= |radius - estimate| unless its bound failed; pairs decided
 * by the exact level have fp32 distances.
 */
inline auto estimate_violations(const rt::host_csr& got,
                                const std::vector<double>& dist,
                                int64_t n,
                                const std::vector<float>& radii) -> int64_t
{
  int64_t bad = 0;
  for (int64_t q = 0; q + 1 < int64_t(got.offsets.size()); q++) {
    const double r = radii[radii.size() == 1 ? 0 : q];
    for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
      const double t = dist[q * n + got.indices[i]];
      const double e = got.distances[i];
      bad += std::abs(e - t) > std::abs(r - e) + 1e-4 * std::max(1.0, std::abs(t));
    }
  }
  return bad;
}

class IvfRabitqRangeTest : public ::testing::TestWithParam<range_inputs> {
 protected:
  void SetUp() override
  {
    p_    = GetParam();
    data_ = test::clustered_data(p_.n_rows, p_.dim, 12, 1234 + p_.dim);
    // queries: perturbed dataset rows (dense neighborhoods) and fresh points
    std::mt19937_64 rng(99);
    std::normal_distribution<float> normal(0.f, 1.f);
    queries_.resize(p_.n_queries * p_.dim);
    for (int64_t q = 0; q < p_.n_queries; q++) {
      const int64_t src = static_cast<int64_t>(rng() % p_.n_rows);
      for (uint32_t d = 0; d < p_.dim; d++) {
        queries_[q * p_.dim + d] =
          q % 4 == 3 ? 1.5f * normal(rng) : data_[src * p_.dim + d] + 0.15f * normal(rng);
      }
    }
    if (p_.half_rows) {
      // the reference is computed on the rounded rows: half -> float is exact
      for (auto& v : data_) {
        v = __half2float(__float2half(v));
      }
    }
    d_queries_ = test::to_device(res_, queries_, p_.n_queries, p_.dim);
    dist_      = rt::brute_force_distances<float>(
      res_,
      test::to_device(res_, data_, p_.n_rows, p_.dim).data_handle(),
      p_.n_rows,
      d_queries_.data_handle(),
      p_.n_queries,
      p_.dim,
      p_.metric,
      &bounds_);
    // about 40 neighbors per query, a few with empty answers (radius beyond the nearest row)
    radii_ = rt::kth_radii(dist_, p_.n_rows, p_.n_queries, p_.metric, 40);
    for (int64_t q = 0; q < p_.n_queries; q += 17) {
      const float tiny = p_.metric == DistanceType::InnerProduct ? 1e30f : -1.0f;
      radii_[q]        = tiny;
    }
    d_radii_           = test::to_device(res_, radii_);
    ip_.metric         = p_.metric;
    ip_.n_lists        = p_.n_lists;
    ip_.bits_per_dim   = p_.bits;
    ip_.level_bits     = p_.level_bits;
    ip_.level0_factors = p_.level0_factors;
    ip_.rotation       = p_.rotation;
    ip_.kmeans_type    = p_.kmeans;
  }

  template <typename T>
  void run()
  {
    auto d_rows_f = test::to_device(res_, data_, p_.n_rows, p_.dim);
    std::vector<T> rows_t(data_.size());
    for (size_t i = 0; i < data_.size(); i++) {
      rows_t[i] = static_cast<T>(data_[i]);
    }
    auto d_rows   = test::to_device(res_, rows_t, p_.n_rows, p_.dim);
    auto index    = build(res_, ip_, raft::make_const_mdspan(d_rows.view()));
    const auto qv = raft::make_const_mdspan(d_queries_.view());
    const auto rv = raft::make_const_mdspan(d_radii_.view());
    // exact reference, the per-pair fp32 error bounds as the tie band (and distance tolerance)
    auto ref =
      rt::make_reference(dist_, p_.n_rows, p_.n_queries, p_.metric, radii_, 0, nullptr, &bounds_);
    // the same answer set with a vanishing tie band, for the code estimates (no distance check)
    auto ref_codes = rt::make_reference(dist_, p_.n_rows, p_.n_queries, p_.metric, radii_, 1e-9);

    range_search_params sp;
    sp.exact   = true;
    auto exact = owning_search(res_, sp, index, qv, rv);
    auto qe    = rt::check_answer(exact, ref, {}, 1e-5);
    EXPECT_EQ(qe.false_pairs, 0) << "exact mode returned a pair outside the radius";
    EXPECT_GE(qe.pair_recall, 0.999);
    EXPECT_GT(ref.total_sure(), 0);

    sp.exact    = false;
    auto approx = owning_search(res_, sp, index, qv, rv);
    // the code estimates are checked against their half-widths below, not against a tolerance
    auto qa = rt::check_answer(approx, ref_codes, {}, std::numeric_limits<double>::infinity());
    EXPECT_LE(qa.false_pairs, std::max<int64_t>(2, ref.total_sure() / 1000));
    EXPECT_GE(qa.pair_recall, 0.999);
    EXPECT_LE(estimate_violations(approx, dist_, p_.n_rows, radii_),
              std::max<int64_t>(2, ref.total_sure() / 1000))
      << "code estimates outside their half-width";

    // small internal batches, and every scan kernel, give the same bytes
    for (bool exact_mode : {false, true}) {
      sp.exact     = exact_mode;
      sp.max_batch = 5;
      rt::expect_identical(owning_search(res_, sp, index, qv, rv), exact_mode ? exact : approx);
      sp.max_batch       = 0;
      sp.kernel          = scan_kernel::dp4a;
      sp.scan_group_size = 8;
      rt::expect_identical(owning_search(res_, sp, index, qv, rv), exact_mode ? exact : approx);
      if (device_has_mma()) {
        sp.kernel          = scan_kernel::mma;
        sp.scan_group_size = 16;
        rt::expect_identical(owning_search(res_, sp, index, qv, rv), exact_mode ? exact : approx);
      }
      sp.kernel          = scan_kernel::automatic;
      sp.scan_group_size = 0;
    }

    // the same index with its refine levels and id map in pinned host memory: identical answers
    {
      std::stringstream ss;
      serialize(res_, ss, index);
      bitplane_index<T, int64_t> h(res_);
      deserialize(res_, ss, &h, 1u, memory_placement::host);
      h.update_rows(res_, raft::make_const_mdspan(d_rows.view()));
      for (bool exact_mode : {false, true}) {
        sp.exact = exact_mode;
        rt::expect_identical(owning_search(res_, sp, h, qv, rv), exact_mode ? exact : approx);
      }
    }
    // an index built straight into host placements answers as well
    {
      auto ih          = ip_;
      ih.device_levels = 1;
      ih.id_map        = memory_placement::host;
      auto h           = build(res_, ih, raft::make_const_mdspan(d_rows.view()));
      sp.exact         = true;
      auto qh          = rt::check_answer(owning_search(res_, sp, h, qv, rv), ref, {}, 1e-5);
      EXPECT_EQ(qh.false_pairs, 0);
      EXPECT_GE(qh.pair_recall, 0.999);
    }

    // batch invariance and determinism: chunks of 1, 7 and 33 queries give the same bytes
    for (int64_t chunk : {int64_t{1}, int64_t{7}, int64_t{33}}) {
      for (bool exact_mode : {false, true}) {
        sp.exact = exact_mode;
        rt::host_csr joined;
        joined.offsets.push_back(0);
        for (int64_t first = 0; first < p_.n_queries; first += chunk) {
          const int64_t m = std::min(chunk, p_.n_queries - first);
          auto part       = owning_search(
            res_,
            sp,
            index,
            raft::make_device_matrix_view<const float, int64_t>(
              d_queries_.data_handle() + first * p_.dim, m, p_.dim),
            raft::make_device_vector_view<const float, int64_t>(d_radii_.data_handle() + first, m));
          for (int64_t q = 0; q < m; q++) {
            for (int64_t i = part.offsets[q]; i < part.offsets[q + 1]; i++) {
              joined.indices.push_back(part.indices[i]);
              joined.distances.push_back(part.distances[i]);
            }
            joined.offsets.push_back(int64_t(joined.indices.size()));
          }
        }
        rt::expect_identical(joined, exact_mode ? exact : approx);
      }
    }

    // placements of the rows give the same answers, byte for byte
    auto same_answers = [&](const bitplane_index<T, int64_t>& ix, const char* what) {
      SCOPED_TRACE(what);
      for (bool exact_mode : {false, true}) {
        sp.exact = exact_mode;
        rt::expect_identical(owning_search(res_, sp, ix, qv, rv), exact_mode ? exact : approx);
      }
    };
    // rows in pinned host memory
    auto pinned = raft::make_pinned_matrix<T, int64_t>(res_, p_.n_rows, p_.dim);
    std::copy(rows_t.begin(), rows_t.end(), pinned.data_handle());
    index.update_rows(
      res_, raft::make_host_matrix_view<const T, int64_t>(pinned.data_handle(), p_.n_rows, p_.dim));
    same_answers(index, "host rows");
    // rows read from a file with a cuvs-bench header
    test::temp_file file("ivf_rabitq_bitplane_rows");
    test::write_bin_file(file.path, rows_t.data(), p_.n_rows, p_.dim, sizeof(T), 8);
    const auto header = cuvs::util::read_bin_file_header(file.path, sizeof(T));
    ASSERT_EQ(header.data_offset, 8u);
    ASSERT_EQ(header.n_rows, uint64_t(p_.n_rows));
    ASSERT_EQ(header.n_cols, uint64_t{p_.dim});
    index.update_rows(res_, row_file{file.path, header.data_offset});
    EXPECT_FALSE(index.rows().has_value());
    same_answers(index, "file rows");
    index.update_rows(res_, row_file{file.path, header.data_offset, io_mode::pinned});
    EXPECT_TRUE(index.rows().has_value());
    same_answers(index, "file rows read into pinned memory");
    // host levels and id map with file rows (direct reads)
    {
      std::stringstream ss;
      serialize(res_, ss, index);
      bitplane_index<T, int64_t> h(res_);
      deserialize(res_, ss, &h, 1u, memory_placement::host);
      h.update_rows(res_, row_file{file.path, header.data_offset, io_mode::direct});
      same_answers(h, "host levels and id map, file rows (direct)");
    }
  }

  raft::resources res_;
  range_inputs p_;
  bitplane_index_params ip_;
  std::vector<float> data_, queries_;
  std::vector<double> dist_, bounds_;
  std::vector<float> radii_;
  raft::device_matrix<float, int64_t> d_queries_ =
    raft::make_device_matrix<float, int64_t>(res_, 0, 0);
  raft::device_vector<float, int64_t> d_radii_ = raft::make_device_vector<float, int64_t>(res_, 0);
};

/**
 * Exact and code-decided answers match brute force (code estimates within their half-widths), and
 * batching, scan kernels and the placements of levels, id map and rows keep the answer.
 */
TEST_P(IvfRabitqRangeTest, AgainstBruteForce)
{
  if (p_.half_rows) {
    run<half>();
  } else {
    run<float>();
  }
}

INSTANTIATE_TEST_SUITE_P(IvfRabitqRange,
                         IvfRabitqRangeTest,
                         ::testing::Values(range_inputs{4000,
                                                        64,
                                                        64,
                                                        16,
                                                        6,
                                                        {},
                                                        factor_dtype::float32,
                                                        DistanceType::InnerProduct,
                                                        rotation_kind::haar,
                                                        false},
                                           range_inputs{4000,
                                                        64,
                                                        64,
                                                        16,
                                                        6,
                                                        {1, 2, 3},
                                                        factor_dtype::float16,
                                                        DistanceType::L2Expanded,
                                                        rotation_kind::haar,
                                                        true},
                                           range_inputs{4000,
                                                        64,
                                                        96,
                                                        16,
                                                        4,
                                                        {},
                                                        factor_dtype::float32,
                                                        DistanceType::CosineExpanded,
                                                        rotation_kind::haar,
                                                        false},
                                           range_inputs{4000,
                                                        64,
                                                        100,
                                                        16,
                                                        2,
                                                        {},
                                                        factor_dtype::float16,
                                                        DistanceType::L2Expanded,
                                                        rotation_kind::fht_kac,
                                                        false},
                                           range_inputs{4000,
                                                        64,
                                                        128,
                                                        16,
                                                        6,
                                                        {2, 4},
                                                        factor_dtype::float32,
                                                        DistanceType::CosineExpanded,
                                                        rotation_kind::fht_kac,
                                                        true},
                                           range_inputs{4000,
                                                        48,
                                                        192,
                                                        16,
                                                        6,
                                                        {1, 1, 2, 2},
                                                        factor_dtype::float32,
                                                        DistanceType::InnerProduct,
                                                        rotation_kind::haar,
                                                        false},
                                           range_inputs{4000,
                                                        48,
                                                        192,
                                                        16,
                                                        4,
                                                        {4},
                                                        factor_dtype::float16,
                                                        DistanceType::L2Expanded,
                                                        rotation_kind::haar,
                                                        false},
                                           range_inputs{3000,
                                                        48,
                                                        320,
                                                        16,
                                                        6,
                                                        {1, 2, 3},
                                                        factor_dtype::float16,
                                                        DistanceType::CosineExpanded,
                                                        rotation_kind::haar,
                                                        true},
                                           range_inputs{3000,
                                                        48,
                                                        320,
                                                        16,
                                                        6,
                                                        {},
                                                        factor_dtype::float32,
                                                        DistanceType::InnerProduct,
                                                        rotation_kind::fht_kac,
                                                        false},
                                           range_inputs{3000,
                                                        32,
                                                        768,
                                                        8,
                                                        6,
                                                        {1, 2, 3},
                                                        factor_dtype::float16,
                                                        DistanceType::CosineExpanded,
                                                        rotation_kind::haar,
                                                        true},
                                           range_inputs{3000,
                                                        32,
                                                        768,
                                                        8,
                                                        8,
                                                        {4, 4},
                                                        factor_dtype::float32,
                                                        DistanceType::L2Expanded,
                                                        rotation_kind::haar,
                                                        false},
                                           range_inputs{20000,
                                                        96,
                                                        128,
                                                        64,
                                                        6,
                                                        {},
                                                        factor_dtype::float32,
                                                        DistanceType::InnerProduct,
                                                        rotation_kind::haar,
                                                        false},
                                           // Lloyd's k-means lists
                                           range_inputs{4000,
                                                        64,
                                                        128,
                                                        16,
                                                        6,
                                                        {},
                                                        factor_dtype::float32,
                                                        DistanceType::L2Expanded,
                                                        rotation_kind::haar,
                                                        false,
                                                        cuvs::cluster::kmeans::kmeans_type::KMeans},
                                           range_inputs{4000,
                                                        64,
                                                        96,
                                                        16,
                                                        6,
                                                        {1, 2, 3},
                                                        factor_dtype::float16,
                                                        DistanceType::InnerProduct,
                                                        rotation_kind::haar,
                                                        true,
                                                        cuvs::cluster::kmeans::kmeans_type::KMeans},
                                           range_inputs{
                                             3000,
                                             48,
                                             192,
                                             16,
                                             4,
                                             {2, 2},
                                             factor_dtype::float32,
                                             DistanceType::CosineExpanded,
                                             rotation_kind::fht_kac,
                                             false,
                                             cuvs::cluster::kmeans::kmeans_type::KMeans}));

/**
 * An L2 index of 6,000 clustered rows (D = 96, 32 lists, 6 bits) and 40 queries next to its rows,
 * with radii at about 200 neighbors, for the tests of the search contract.
 */
class IvfRabitqRangeContractTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    n_       = 6000;
    nq_      = 40;
    dim_     = 96;
    data_    = test::clustered_data(n_, dim_, 10, 5);
    queries_ = std::vector<float>(data_.begin(), data_.begin() + nq_ * dim_);
    for (auto& v : queries_) {
      v += 0.01f;
    }
    d_data_    = test::to_device(res_, data_, n_, dim_);
    d_queries_ = test::to_device(res_, queries_, nq_, dim_);
    dist_      = rt::brute_force_distances<float>(res_,
                                             d_data_.data_handle(),
                                             n_,
                                             d_queries_.data_handle(),
                                             nq_,
                                             dim_,
                                             DistanceType::L2Expanded,
                                             &bounds_);
    radii_     = rt::kth_radii(dist_, n_, nq_, DistanceType::L2Expanded, 200);
    d_radii_   = test::to_device(res_, radii_);
    bitplane_index_params ip;
    ip.metric       = DistanceType::L2Expanded;
    ip.n_lists      = 32;
    ip.bits_per_dim = 6;
    index_.emplace(build(res_, ip, raft::make_const_mdspan(d_data_.view())));
  }

  /** The fixture's data with another level schedule (L2, 6 bits). */
  auto build_levels(const std::vector<uint32_t>& level_bits, factor_dtype f0)
    -> bitplane_index<float, int64_t>
  {
    bitplane_index_params ip;
    ip.metric         = DistanceType::L2Expanded;
    ip.n_lists        = 32;
    ip.bits_per_dim   = 6;
    ip.level_bits     = level_bits;
    ip.level0_factors = f0;
    return build(res_, ip, raft::make_const_mdspan(d_data_.view()));
  }

  /** Data, queries and radii of the fixture's kind (n_ rows, nq_ queries) at another dimension. */
  struct dim_data {
    raft::device_matrix<float, int64_t> data;
    raft::device_matrix<float, int64_t> queries;
    raft::device_vector<float, int64_t> radii;

    [[nodiscard]] auto qv() const { return raft::make_const_mdspan(queries.view()); }
    [[nodiscard]] auto rv() const { return raft::make_const_mdspan(radii.view()); }
  };

  auto make_dim_data(uint32_t dim) -> dim_data
  {
    const auto data = test::clustered_data(n_, dim, 10, 5 + dim);
    std::vector<float> queries(data.begin(), data.begin() + nq_ * dim);
    for (auto& v : queries) {
      v += 0.01f;
    }
    auto d_data     = test::to_device(res_, data, n_, dim);
    auto d_queries  = test::to_device(res_, queries, nq_, dim);
    const auto dist = rt::brute_force_distances<float>(
      res_, d_data.data_handle(), n_, d_queries.data_handle(), nq_, dim, DistanceType::L2Expanded);
    const auto radii = rt::kth_radii(dist, n_, nq_, DistanceType::L2Expanded, 200);
    return dim_data{std::move(d_data), std::move(d_queries), test::to_device(res_, radii)};
  }

  /** An index of `d` (L2, 6 bits) with the level schedule `level_bits` (empty: 2-bit levels). */
  auto build_on(const dim_data& d, const std::vector<uint32_t>& level_bits, factor_dtype f0)
    -> bitplane_index<float, int64_t>
  {
    bitplane_index_params ip;
    ip.metric         = DistanceType::L2Expanded;
    ip.n_lists        = 32;
    ip.bits_per_dim   = 6;
    ip.level_bits     = level_bits;
    ip.level0_factors = f0;
    return build(res_, ip, raft::make_const_mdspan(d.data.view()));
  }

  /**
   * The row of the tensor-core scan's dispatch table (plan_mma_epilogue) a search of `index` with
   * `sp` takes in groups of `group` queries (as search.cuh sets the scan's arguments).
   */
  static auto table_row(const bitplane_index<float, int64_t>& index,
                        const range_search_params& sp,
                        bool filtered,
                        uint32_t group) -> detail::bitplane::scan_epilogue
  {
    const bool best = sp.select == cuvs::neighbors::range_select::best;
    detail::bitplane::mma_scan_search s;
    s.level0_bits     = index.level_bits()[0];
    s.group           = group;
    s.padded_dim      = index.padded_dim();
    s.fp32_factors    = index.level0_factor_dtype() == factor_dtype::float32;
    s.filtered        = filtered;
    s.exact           = sp.exact || best;
    s.refine_accepted = best && sp.max_k > 0 && index.n_levels() > 1;
    return detail::bitplane::plan_mma_epilogue(s);
  }

  /**
   * A search of `index` with `sp` in every tensor-core group (16, 32, 64 and the automatic choice)
   * gives the dp4a scan's answer (in groups of 8): the same rows, bit for bit, or under an `any`
   * cap the same row sizes and untruncated rows, the truncated ones holding pairs of the uncapped
   * answer (which pairs depends on the order the kernels stage them).
   */
  template <typename Filter = cuvs::neighbors::filtering::none_sample_filter>
  void expect_scans_agree(const bitplane_index<float, int64_t>& index,
                          raft::device_matrix_view<const float, int64_t> qv,
                          raft::device_vector_view<const float, int64_t> rv,
                          range_search_params sp,
                          const Filter& filter = Filter{})
  {
    const bool capped_any = sp.max_k > 0 && sp.select == cuvs::neighbors::range_select::any;
    sp.kernel             = scan_kernel::dp4a;
    sp.scan_group_size    = 8;
    const auto base       = owning_search(res_, sp, index, qv, rv, std::nullopt, filter);
    rt::host_csr full;
    if (capped_any) {
      auto u  = sp;
      u.max_k = 0;
      full    = owning_search(res_, u, index, qv, rv, std::nullopt, filter);
    }
    for (uint32_t g : {16u, 32u, 64u, 0u}) {
      SCOPED_TRACE(::testing::Message() << "tensor-core group " << g);
      sp.kernel          = g == 0 ? scan_kernel::automatic : scan_kernel::mma;
      sp.scan_group_size = g;
      const auto got     = owning_search(res_, sp, index, qv, rv, std::nullopt, filter);
      if (!capped_any) {
        rt::expect_identical(got, base);
        continue;
      }
      ASSERT_EQ(got.offsets, base.offsets);
      for (int64_t q = 0; q + 1 < int64_t(got.offsets.size()); q++) {
        const bool truncated = full.offsets[q + 1] - full.offsets[q] > sp.max_k;
        std::map<int64_t, float> want;
        for (int64_t i = full.offsets[q]; i < full.offsets[q + 1]; i++) {
          want[full.indices[i]] = full.distances[i];
        }
        for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
          if (!truncated) { ASSERT_EQ(got.indices[i], base.indices[i]) << q; }
          ASSERT_EQ(want.count(got.indices[i]), 1u) << q;
          ASSERT_EQ(std::memcmp(&got.distances[i], &want[got.indices[i]], sizeof(float)), 0) << q;
        }
      }
    }
  }

  raft::resources res_;
  int64_t n_, nq_;
  uint32_t dim_;
  std::vector<float> data_, queries_, radii_;
  std::vector<double> dist_, bounds_;
  raft::device_matrix<float, int64_t> d_data_ =
    raft::make_device_matrix<float, int64_t>(res_, 0, 0);
  raft::device_matrix<float, int64_t> d_queries_ =
    raft::make_device_matrix<float, int64_t>(res_, 0, 0);
  raft::device_vector<float, int64_t> d_radii_ = raft::make_device_vector<float, int64_t>(res_, 0);
  std::optional<bitplane_index<float, int64_t>> index_;
};

/**
 * The caller-owned form keeps exact row offsets under output overflow (count-only, and a third of
 * the capacity) and marks the rows of incomplete queries with -1 slots; the owning form searches
 * overflowed and incomplete queries again and returns the full answer.
 */
TEST_F(IvfRabitqRangeContractTest, OverflowCountOnlyAndOwningRerun)
{
  range_search_params sp;
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  // query 5 has an empty answer
  std::vector<float> radii = radii_;
  radii[5]                 = -1.0f;
  auto d_r                 = test::to_device(res_, radii);
  const auto rv            = raft::make_const_mdspan(d_r.view());
  auto full                = owning_search(res_, sp, *index_, qv, rv);
  const int64_t total      = full.offsets.back();
  ASSERT_GT(total, 1000);
  ASSERT_EQ(full.offsets[6], full.offsets[5]);

  auto caller_owned = [&](const range_search_params& p, int64_t capacity) {
    auto offs   = raft::make_device_vector<int64_t, int64_t>(res_, nq_ + 1);
    auto inds   = raft::make_device_vector<int64_t, int64_t>(res_, capacity);
    auto dists  = raft::make_device_vector<float, int64_t>(res_, capacity);
    auto nn     = raft::make_device_scalar<int64_t>(res_, 0);
    auto status = raft::make_device_vector<range_status, int64_t>(res_, nq_);
    range_search(res_,
                 p,
                 *index_,
                 qv,
                 rv,
                 std::nullopt,
                 offs.view(),
                 inds.view(),
                 std::make_optional(dists.view()),
                 nn.view(),
                 std::make_optional(status.view()));
    return std::make_tuple(test::to_host(res_, offs.view()),
                           test::to_host(res_, inds.view()),
                           test::to_host(res_, status.view()));
  };

  // a count-only pass (capacity 0) and a pass with a third of the capacity
  for (int64_t capacity : {int64_t{0}, total / 3}) {
    auto [h_offs, h_inds, h_status] = caller_owned(sp, capacity);
    EXPECT_EQ(h_offs, full.offsets) << "row offsets must be exact under overflow";
    EXPECT_EQ(h_status[5], range_status::complete) << "an empty row is complete";
    for (int64_t q = 0; q < nq_; q++) {
      if (h_status[q] == range_status::complete) {
        // complete rows fit, wherever an empty one sits
        ASSERT_TRUE(h_offs[q + 1] <= capacity || h_offs[q + 1] == h_offs[q]) << "query " << q;
        for (int64_t i = h_offs[q]; i < h_offs[q + 1]; i++) {
          ASSERT_EQ(h_inds[i], full.indices[i]);
        }
      } else {
        EXPECT_EQ(h_status[q], range_status::overflow);
      }
    }
  }

  // tiny band buffers: some queries are incomplete; their rows are not written (a written row is
  // complete), and their counts are lower bounds
  {
    auto p                          = sp;
    p.band_capacity                 = 64;
    auto [h_offs, h_inds, h_status] = caller_owned(p, total);
    int64_t incomplete              = 0;
    for (int64_t q = 0; q < nq_; q++) {
      const std::set<int64_t> want(full.indices.begin() + full.offsets[q],
                                   full.indices.begin() + full.offsets[q + 1]);
      const std::set<int64_t> got(h_inds.begin() + h_offs[q], h_inds.begin() + h_offs[q + 1]);
      if (h_status[q] == range_status::incomplete) {
        incomplete++;
        EXPECT_LE(h_offs[q + 1] - h_offs[q], full.offsets[q + 1] - full.offsets[q])
          << "query " << q;
        ASSERT_LE(h_offs[q + 1], total);
        for (int64_t i = h_offs[q]; i < h_offs[q + 1]; i++) {
          ASSERT_EQ(h_inds[i], -1) << "query " << q << " slot " << i;
        }
      } else {
        EXPECT_EQ(h_status[q], range_status::complete);
        EXPECT_EQ(got, want) << "query " << q;
      }
    }
    EXPECT_GT(incomplete, 0) << "a band capacity of 64 must make some query incomplete";
  }

  // the owning form with a tiny first-round capacity re-runs the overflowed rows
  sp.capacity_hint = 10;
  rt::expect_identical(owning_search(res_, sp, *index_, qv, rv), full);
  // and with tiny band buffers it re-runs the incomplete queries with larger ones
  sp.capacity_hint = 0;
  sp.band_capacity = 64;
  rt::expect_identical(owning_search(res_, sp, *index_, qv, rv), full);
  // small internal batches
  sp.band_capacity = 0;
  sp.max_batch     = 3;
  rt::expect_identical(owning_search(res_, sp, *index_, qv, rv), full);
}

/**
 * The default band capacity comes from the free workspace: under a small one it is the floor
 * (2^14 pairs per query) and a call is searched in smaller batches, with the same answer.
 */
TEST_F(IvfRabitqRangeContractTest, DefaultBandFromTheFreeWorkspace)
{
  namespace bp  = cuvs::neighbors::ivf_rabitq::detail::bitplane;
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  raft::resource::sync_stream(res_);
  raft::resources small;
  raft::resource::set_workspace_to_pool_resource(small, size_t{24} << 20);
  range_search_params sp;
  const int64_t budget = bp::band_budget(raft::resource::get_workspace_free_bytes(small));
  EXPECT_LE(budget, int64_t{6} << 20);
  EXPECT_EQ(bp::band_per_query(sp, nq_, budget), uint32_t{1} << 14);
  EXPECT_LT(budget / (24 * (int64_t{1} << 14)), nq_);  // the call is split
  // the fixture's workspace holds a full batch at the default capacity
  const int64_t large = bp::band_budget(raft::resource::get_workspace_free_bytes(res_));
  EXPECT_GT(bp::band_per_query(sp, nq_, large), uint32_t{1} << 14);
  for (bool exact : {false, true}) {
    sp.exact = exact;
    rt::expect_identical(owning_search(small, sp, *index_, qv, rv),
                         owning_search(res_, sp, *index_, qv, rv));
  }
}

/**
 * A workspace whose limit is above the memory it can allocate (as on a device that holds a large
 * index): the default bands of a batch fail to allocate before the batch pushes a pair, their
 * share is halved until they fit, and the answer is the one of an unconstrained workspace.
 */
TEST_F(IvfRabitqRangeContractTest, BandsShrinkWhenTheirAllocationFails)
{
  const auto qv   = raft::make_const_mdspan(d_queries_.view());
  const auto rv   = raft::make_const_mdspan(d_radii_.view());
  const auto want = owning_search(res_, range_search_params{}, *index_, qv, rv);
  raft::resource::sync_stream(res_);
  {
    // 256 MiB of real memory under a 4 GiB workspace limit: the first bands (a quarter of 4 GiB)
    // cannot be allocated
    rmm::mr::limiting_resource_adaptor cap(rmm::mr::cuda_memory_resource{}, size_t{256} << 20);
    struct restore {
      cuda::mr::any_device_resource prev;
      ~restore() { rmm::mr::set_current_device_resource(prev); }
    } guard{rmm::mr::set_current_device_resource(cap)};
    raft::resources small;
    raft::resource::set_workspace_to_global_resource(small, size_t{4} << 30);
    ASSERT_GE(raft::resource::get_workspace_free_bytes(small), size_t{4} << 30);
    rt::expect_identical(owning_search(small, range_search_params{}, *index_, qv, rv), want);
  }
}

/**
 * The owning form's memory when it searches queries again (a first call of 10 slots and band
 * buffers of 64 pairs: overflowed and incomplete queries): the current device resource holds only
 * the result (8 bytes per row offset and 12 per pair), and the workspace peak exceeds that of a
 * search whose first call holds every row (the answer's pairs as the capacity hint, the default
 * bands) by at most the complete rows waiting for an incomplete query and what a later call
 * gathers for the queries it searches again (their indices, queries, radii and bounds). Waiting
 * rows take the first call's slots, 12 bytes each (10 uncapped; under a cap max_k per query, as in
 * the search compared with), and at most 24 bytes per pair in later calls (12 per pair, or per
 * slot of a call they fill at least half of). The rows are the same, bit for bit, also with
 * `best`, uncapped and under a cap.
 */
TEST_F(IvfRabitqRangeContractTest, OwningReRunMemory)
{
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  raft::resource::sync_stream(res_);
  struct mode {
    bool best;
    int64_t max_k;
  };
  for (auto [best, max_k] : {mode{false, 0}, mode{true, 0}, mode{true, 20}}) {
    SCOPED_TRACE(::testing::Message() << "best " << best << ", max_k " << max_k);
    range_search_params p;
    p.max_k = max_k;
    if (best) { p.select = cuvs::neighbors::range_select::best; }
    rt::host_csr rows;
    auto search = [&](int64_t hint, int64_t band) {
      p.capacity_hint = hint;
      p.band_capacity = band;
      return rt::peak_memory(
        [&](raft::resources const& r) {
          auto out =
            raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(r, nq_, index_->size());
          range_search(r, p, *index_, qv, rv, std::nullopt, out);
          rows = rt::to_host_csr(r, out);
        },
        size_t{256} << 20);
    };
    search(0, 0);
    const auto full   = rows;
    const int64_t nnz = full.offsets[nq_];
    ASSERT_GT(nnz, 10 * nq_);
    const auto [device_one, workspace_one] = search(nnz, 0);
    rt::expect_identical(rows, full);
    const auto [device_again, workspace_again] = search(10, 64);
    rt::expect_identical(rows, full);
    const int64_t result = 8 * (nq_ + 1) + 12 * nnz;
    EXPECT_LE(device_one, result);
    EXPECT_LE(device_again, result);
    EXPECT_LE(workspace_again,
              workspace_one + 12 * 10 + 24 * nnz + nq_ * (8 + 4 * int64_t(dim_) + 4 + 8));
  }
}

/**
 * The owning form's workspace peak is within the estimate (`bitplane_memory`'s search workspace and
 * owning outputs, for 4 GiB of free workspace) when the queries that lost candidates are searched
 * again while the first call's rows wait in its slots: a first call that holds every row, with
 * band buffers small enough that some queries lose candidates.
 */
TEST_F(IvfRabitqRangeContractTest, OwningPeakWithinEstimate)
{
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  raft::resource::sync_stream(res_);
  const auto full   = owning_search(res_, range_search_params{}, *index_, qv, rv);
  const int64_t nnz = full.offsets[nq_];
  ASSERT_GT(nnz, 0);
  // the owning form's first call of nnz slots is a caller-owned search of every query with that
  // capacity: the first band capacity with which some queries lose candidates, and the complete
  // rows hold at least half of the pairs (the first call's slots are kept whatever their fill;
  // this one is also a call a later one would keep)
  int64_t band = 0;
  for (int64_t b : {16, 32, 64, 128, 256, 512, 1024, 2048, 4096}) {
    range_search_params sp;
    sp.band_capacity = b;
    auto offs        = raft::make_device_vector<int64_t, int64_t>(res_, nq_ + 1);
    auto inds        = raft::make_device_vector<int64_t, int64_t>(res_, nnz);
    auto nn          = raft::make_device_scalar<int64_t>(res_, 0);
    auto status      = raft::make_device_vector<range_status, int64_t>(res_, nq_);
    range_search(res_,
                 sp,
                 *index_,
                 qv,
                 rv,
                 std::nullopt,
                 offs.view(),
                 inds.view(),
                 std::nullopt,
                 nn.view(),
                 std::make_optional(status.view()));
    const auto ho    = test::to_host(res_, offs.view());
    const auto hs    = test::to_host(res_, status.view());
    int64_t lost     = 0;
    int64_t complete = 0;
    for (int64_t q = 0; q < nq_; q++) {
      if (hs[q] == range_status::incomplete) { lost++; }
      if (hs[q] == range_status::complete) { complete += ho[q + 1] - ho[q]; }
    }
    if (lost > 0 && 2 * complete >= nnz) {
      band = b;
      break;
    }
  }
  ASSERT_GT(band, 0) << "no band capacity loses candidates of some queries while the complete "
                        "rows fill at least half of the first call's slots";
  range_search_params p;
  p.capacity_hint = nnz;
  p.band_capacity = band;
  rt::host_csr rows;
  const auto [device_peak, workspace_peak] = rt::peak_memory(
    [&](raft::resources const& r) {
      auto out =
        raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(r, nq_, index_->size());
      range_search(r, p, *index_, qv, rv, std::nullopt, out);
      rows = rt::to_host_csr(r, out);
    },
    size_t{4} << 30);
  rt::expect_identical(rows, full);
  bitplane_index_params ip;  // the fixture's
  ip.metric       = DistanceType::L2Expanded;
  ip.n_lists      = 32;
  ip.bits_per_dim = 6;
  const auto est  = bitplane_memory(int64_t(index_->size()), dim_, ip, p, nq_, sizeof(float));
  ASSERT_TRUE(est.search.has_value());
  EXPECT_LE(uint64_t(workspace_peak), est.search->total_bytes + est.search->owning_bytes);
  EXPECT_LE(device_peak, 8 * (nq_ + 1) + 12 * nnz);
}

/**
 * Forced dp4a query groups of 1 to 8 give the same bytes, and so do tensor-core groups of 16 to 64
 * at the padded dimensions of the specialized tensor-core instances.
 */
TEST_F(IvfRabitqRangeContractTest, ForcedGroupSizesAgree)
{
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  for (const auto& lb : {std::vector<uint32_t>{1, 2, 3}, std::vector<uint32_t>{4, 2}}) {
    auto index = build_levels(lb, factor_dtype::float32);
    range_search_params sp;
    sp.kernel          = scan_kernel::dp4a;
    sp.scan_group_size = 1;
    auto base          = owning_search(res_, sp, index, qv, rv);
    for (uint32_t g : {2u, 4u, 8u}) {
      sp.scan_group_size = g;
      rt::expect_identical(owning_search(res_, sp, index, qv, rv), base);
    }
  }
  // the default schedule at the padded dimensions of the specialized tensor-core scan instances
  // (128, 256 and 768; see plan_mma_epilogue): every dp4a and tensor-core group
  auto groups_agree = [&](const bitplane_index<float, int64_t>& index,
                          raft::device_matrix_view<const float, int64_t> q,
                          raft::device_vector_view<const float, int64_t> r) {
    SCOPED_TRACE(::testing::Message() << "padded dim " << index.padded_dim());
    range_search_params sp;
    sp.kernel          = scan_kernel::dp4a;
    sp.scan_group_size = 1;
    auto base          = owning_search(res_, sp, index, q, r);
    for (uint32_t g : {2u, 4u, 8u}) {
      sp.scan_group_size = g;
      rt::expect_identical(owning_search(res_, sp, index, q, r), base);
    }
    if (!device_has_mma()) { return; }
    sp.kernel = scan_kernel::mma;
    for (uint32_t g : {16u, 32u, 64u}) {
      sp.scan_group_size = g;
      rt::expect_identical(owning_search(res_, sp, index, q, r), base);
    }
  };
  groups_agree(*index_, qv, rv);
  for (uint32_t dim : {200u, 768u}) {
    const auto d = make_dim_data(dim);
    groups_agree(build_on(d, {}, factor_dtype::float32), d.qv(), d.rv());
  }
}

/**
 * The tensor-core scan gives the dp4a scan's answers, bit for bit (integer dot products are exact
 * and both kernels share the epilogue), for 1-, 2- and 4-bit level-0 codes, both factor types, and
 * padded dimensions with and without specialized instances.
 */
TEST_F(IvfRabitqRangeContractTest, TensorCoreScanAgreesWithDp4a)
{
  if (!device_has_mma()) { GTEST_SKIP() << "the tensor-core scan needs sm_80 or newer"; }
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  std::vector<std::pair<std::vector<uint32_t>, factor_dtype>> schedules{
    {{2, 2, 2}, factor_dtype::float32},
    {{1, 2, 3}, factor_dtype::float16},
    {{1, 1, 2, 2}, factor_dtype::float32},
    {{4, 2}, factor_dtype::float16}};
  for (const auto& [lb, f0] : schedules) {
    auto index = build_levels(lb, f0);
    for (bool exact : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "level 0 " << lb[0] << " bits, exact " << exact);
      range_search_params sp;
      sp.exact = exact;
      expect_scans_agree(index, qv, rv, sp);
    }
  }
  // the padded dimensions of the specialized instances (plan_mma_epilogue: 256 and 768 here, 128
  // above) and one without them (192), with fp32 (specialized) and fp16 (general) factors
  for (uint32_t dim : {200u, 768u, 160u}) {
    const auto d = make_dim_data(dim);
    for (auto f0 : {factor_dtype::float32, factor_dtype::float16}) {
      auto index = build_on(d, {}, f0);
      for (bool exact : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "padded dim " << index.padded_dim() << ", f16 "
                                          << (f0 == factor_dtype::float16) << ", exact " << exact);
        range_search_params sp;
        sp.exact = exact;
        expect_scans_agree(index, d.qv(), d.rv(), sp);
      }
    }
  }
}

/**
 * Every row of the tensor-core scan's dispatch table (plan_mma_epilogue) gives the dp4a scan's
 * answers: the specialized instances (`any` uncapped and capped, without the exact level; `exact`,
 * uncapped and capped, and `best` without pruning) and each precondition that sends a search to the
 * general instances (`best` pruned under a cap, i.e. refine_accepted; a sample filter; fp16 level-0
 * factors; a padded dimension without instances; 64-query groups, in every comparison; 1- and 4-bit
 * level 0, in TensorCoreScanAgreesWithDp4a).
 */
TEST_F(IvfRabitqRangeContractTest, ScanInstancesAgree)
{
  if (!device_has_mma()) { GTEST_SKIP() << "the tensor-core scan needs sm_80 or newer"; }
  namespace bp  = detail::bitplane;
  using epi     = bp::scan_epilogue;
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  // keep the rows whose index is not a multiple of 3
  std::vector<uint32_t> words(raft::div_rounding_up_safe<int64_t>(n_, 32), 0);
  for (int64_t i = 0; i < n_; i++) {
    if (i % 3 != 0) { words[i / 32] |= 1u << (i % 32); }
  }
  cuvs::core::bitset<uint32_t, int64_t> bs(res_, n_);
  raft::update_device(bs.data(), words.data(), words.size(), raft::resource::get_cuda_stream(res_));
  const cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(bs.view());
  auto mode = [](bool exact, int64_t max_k, bool best) {
    range_search_params sp;
    sp.exact        = exact;
    sp.max_k        = max_k;
    sp.exact_totals = max_k > 0;
    if (best) { sp.select = cuvs::neighbors::range_select::best; }
    return sp;
  };
  // the search's row of the table in 16- and 32-query groups, then its answers
  auto check = [&](const bitplane_index<float, int64_t>& index,
                   raft::device_matrix_view<const float, int64_t> q,
                   raft::device_vector_view<const float, int64_t> r,
                   const range_search_params& sp,
                   bool filtered,
                   epi want) {
    SCOPED_TRACE(::testing::Message()
                 << "padded dim " << index.padded_dim() << ", f16 "
                 << (index.level0_factor_dtype() == factor_dtype::float16) << ", exact " << sp.exact
                 << ", max_k " << sp.max_k << ", best "
                 << (sp.select == cuvs::neighbors::range_select::best) << ", filter " << filtered);
    EXPECT_EQ(table_row(index, sp, filtered, 16), want);
    EXPECT_EQ(table_row(index, sp, filtered, 32), want);
    EXPECT_EQ(table_row(index, sp, filtered, 64), epi::general);
    if (filtered) {
      expect_scans_agree(index, q, r, sp, filter);
    } else {
      expect_scans_agree(index, q, r, sp);
    }
  };
  // the specialized instances
  check(*index_, qv, rv, mode(false, 0, false), false, epi::any);
  check(*index_, qv, rv, mode(false, 10, false), false, epi::any);  // under a cap
  check(*index_, qv, rv, mode(true, 0, false), false, epi::exact);
  check(*index_, qv, rv, mode(true, 10, false), false, epi::exact);
  check(*index_, qv, rv, mode(false, 0, true), false, epi::exact);  // best, uncapped: not pruned
  // the fallbacks to the general instances
  check(*index_, qv, rv, mode(false, 10, true), false, epi::general);  // best pruned
  check(*index_, qv, rv, mode(false, 0, false), true, epi::general);   // a filter
  check(*index_, qv, rv, mode(true, 0, false), true, epi::general);
  {
    auto f16 = build_levels({}, factor_dtype::float16);
    check(f16, qv, rv, mode(false, 0, false), false, epi::general);
    check(f16, qv, rv, mode(true, 0, false), false, epi::general);
  }
  {
    const auto d = make_dim_data(160);  // padded to 192
    auto index   = build_on(d, {}, factor_dtype::float32);
    check(index, d.qv(), d.rv(), mode(false, 0, false), false, epi::general);
    check(index, d.qv(), d.rv(), mode(true, 0, false), false, epi::general);
  }
  // the other specialized padded dimensions: with the above, every specialized instance
  for (uint32_t dim : {200u, 768u}) {
    const auto d = make_dim_data(dim);
    auto index   = build_on(d, {}, factor_dtype::float32);
    check(index, d.qv(), d.rv(), mode(false, 0, false), false, epi::any);
    check(index, d.qv(), d.rv(), mode(false, 10, false), false, epi::any);
    check(index, d.qv(), d.rv(), mode(true, 10, false), false, epi::exact);
  }
}

/**
 * The search workspace estimate (bands, probe plan, regroup counters, owning outputs) and the band
 * budget follow their formulas (10^9 rows, D = 128, 2^16 lists).
 */
TEST(IvfRabitqRangeScanPlanner, SearchWorkspaceEstimate)
{
  bitplane_index_params ip;
  ip.n_lists        = 1 << 16;
  ip.bits_per_dim   = 6;
  ip.level_bits     = {1, 2, 3};
  ip.level0_factors = factor_dtype::float16;
  const uint64_t n = 1'000'000'000ULL, nl = 1 << 16;
  auto check = [&](const range_search_params& sp, int64_t n_queries, int64_t batch, uint64_t pq) {
    const auto est = bitplane_memory(int64_t(n), 128, ip, sp, n_queries);
    ASSERT_TRUE(est.search.has_value());
    const auto& s = *est.search;
    EXPECT_EQ(s.batch, batch);
    const uint64_t b = uint64_t(batch), g = s.group;
    EXPECT_EQ(s.band_bytes, b * (3 * 8 * pq + 48));
    // the probe plan: 12 bytes per possible work unit, the per-(query, list) arrays
    const uint64_t units = (b + g - 1) / g * ((n + 127) / 128 + nl);
    EXPECT_GE(s.plan_bytes, 12 * units + 8 * b * nl);
    EXPECT_LT(s.plan_bytes, 12 * units + 8 * b * nl + (16ULL << 20));
    // the exact level's regroup (`exact_regroup`, uncapped `any`, batches of 64 or more): refine
    // levels here, so only the bucket counters (the pairs take a consumed buffer)
    EXPECT_EQ(s.regroup_bytes,
              sp.exact_regroup && batch >= 64 && sp.max_k == 0
                ? 2 * ((8 * (n / 512 + 1) + 255) / 256 * 256)
                : 0);
    EXPECT_EQ(s.total_bytes, s.band_bytes + s.plan_bytes + s.query_bytes + s.regroup_bytes);
    // the index part is the same as without search parameters
    EXPECT_EQ(est.device_bytes, bitplane_memory(int64_t(n), 128, ip).device_bytes);
  };
  // the default band capacity: the band budget (1 GiB here) over a full batch, in [2^14, 2^20]
  range_search_params sp;
  check(sp, 100000, 1024, (uint64_t{1} << 30) / (24 * 1024));
  // the probe plan of the header's example: about 3.6 GB (the lists probed by more than 16
  // queries in groups of 32)
  EXPECT_EQ(bitplane_memory(int64_t(n), 128, ip, sp, 100000).search->group, 32u);
  EXPECT_NEAR(
    double(bitplane_memory(int64_t(n), 128, ip, sp, 100000).search->plan_bytes), 3.57e9, 0.01e9);
  check(sp, 10, 10, uint64_t{1} << 20);  // a small call is one batch
  EXPECT_EQ(bitplane_memory(int64_t(n), 128, ip, sp, 10).search->group, 16u);
  sp.exact_regroup = true;
  check(sp, 100000, 1024, (uint64_t{1} << 30) / (24 * 1024));
  check(sp, 10, 10, uint64_t{1} << 20);  // fewer than 64 queries: no regroup
  sp.max_batch = 128;
  check(sp, 100000, 128, (uint64_t{1} << 30) / (24 * 128));
  EXPECT_NEAR(
    double(bitplane_memory(int64_t(n), 128, ip, sp, 100000).search->plan_bytes), 0.447e9, 0.01e9);
  sp.band_capacity = 16384;
  check(sp, 100000, 128, 16384);
  // the band budget: a quarter of the free workspace, and at least one query of 2^14 pairs
  namespace bp = detail::bitplane;
  EXPECT_EQ(bp::band_budget(uint64_t{64} << 20), int64_t{16} << 20);
  EXPECT_EQ(bp::band_budget(uint64_t{64} << 30), int64_t{16} << 30);
  EXPECT_EQ(bp::band_budget(0), 24 * 16384);
  // a small free workspace: the floor, and smaller batches
  EXPECT_EQ(bp::band_per_query(range_search_params{}, 1024, bp::band_budget(uint64_t{64} << 20)),
            16384u);
  EXPECT_EQ(bp::band_per_query(range_search_params{}, 512, bp::kBandBudget),
            (uint64_t{1} << 30) / (24 * 512));
  EXPECT_EQ(bp::band_per_query(range_search_params{}, 8, bp::band_budget(uint64_t{64} << 20)),
            (uint64_t{16} << 20) / (24 * 8));
  // 8 GiB free (the default workspace of a 32 GiB GPU): 87381 at 1024 queries, 699050 at 128
  EXPECT_EQ(bp::band_per_query(range_search_params{}, 1024, bp::band_budget(uint64_t{8} << 30)),
            87381u);
  EXPECT_EQ(bp::band_per_query(range_search_params{}, 128, bp::band_budget(uint64_t{8} << 30)),
            699050u);
  EXPECT_EQ(bp::band_per_query(range_search_params{}, 85, bp::band_budget(uint64_t{8} << 30)),
            uint32_t{1} << 20);
  sp.band_capacity = 1 << 20;  // the band budget (1 GiB) limits the batch
  sp.max_batch     = 0;
  const auto est   = bitplane_memory(int64_t(n), 128, ip, sp, 100000);
  EXPECT_EQ(est.search->batch, (int64_t{1} << 30) / (24 * (int64_t{1} << 20)));
  // the owning form's outputs. Its first call's: 12 bytes per slot and 25 per query (33 under a
  // cap with best); by default 65536 slots per query, at most what one call stages from 4 GiB free
  // (less the call's fixed and per-query bytes, over 52 bytes per pair, 76 with best), as the
  // search's default capacity. And one later call's: at most that staging of slots (under a cap,
  // max_k per query), 12 bytes each, and per query those 25 (33) bytes, 8 more and the gathered
  // query, radius and margin (4 * 128 + 8)
  namespace rd = cuvs::neighbors::detail::range;
  auto owning  = [&](const range_search_params& o, int64_t n_queries) {
    return bitplane_memory(int64_t(n), 128, ip, o, n_queries).search->owning_bytes;
  };
  auto stage = [](uint64_t n_queries, uint64_t query_bytes, uint64_t per_pair) {
    return ((uint64_t{4} << 30) - rd::kOwningCallBytes - n_queries * query_bytes) / per_pair;
  };
  auto later = [](uint64_t n_queries, uint64_t query_bytes, uint64_t slots) {
    return 12 * slots + n_queries * (query_bytes + 8 + 4 * 128 + 8);
  };
  raft::resources free4;
  raft::resource::set_workspace_to_global_resource(free4, size_t{4} << 30);
  ASSERT_EQ(raft::resource::get_workspace_free_bytes(free4), size_t{4} << 30);
  range_search_params o;
  EXPECT_EQ(owning(o, 1000),
            12 * 1000 * uint64_t{65536} + 25 * 1000 + later(1000, 25, stage(1000, 25, 52)));
  EXPECT_EQ(owning(o, 100000),
            12 * stage(100000, 25, 52) + 25 * 100000 + later(100000, 25, stage(100000, 25, 52)));
  EXPECT_EQ(owning(o, 100000),
            12 * uint64_t(detail::bitplane::default_capacity(free4, 100000, false)) + 25 * 100000 +
              later(100000, 25, stage(100000, 25, 52)));
  o.capacity_hint = 12345;
  EXPECT_EQ(owning(o, 1000),
            uint64_t{12} * 12345 + 25 * 1000 + later(1000, 25, stage(1000, 25, 52)));
  o.capacity_hint = 0;
  o.select        = cuvs::neighbors::range_select::best;
  EXPECT_EQ(owning(o, 100000),
            12 * stage(100000, 25, 76) + 25 * 100000 + later(100000, 25, stage(100000, 25, 76)));
  EXPECT_EQ(owning(o, 100000),
            12 * uint64_t(detail::bitplane::default_capacity(free4, 100000, true)) + 25 * 100000 +
              later(100000, 25, stage(100000, 25, 76)));
  o.max_k = 10;
  EXPECT_EQ(owning(o, 1000), uint64_t{12} * 10 * 1000 + 33 * 1000 + later(1000, 33, 10 * 1000));
  EXPECT_EQ(owning(o, 100000000),
            12 * stage(100000000, 33, 76) + 33 * uint64_t{100000000} +
              later(100000000, 33, stage(100000000, 33, 76)));
  o.select = cuvs::neighbors::range_select::any;
  EXPECT_EQ(owning(o, 1000), uint64_t{12} * 10 * 1000 + 25 * 1000 + later(1000, 25, 10 * 1000));
}

/**
 * The plan of a batch with three buckets: its unit arrays hold the most query groups of one list
 * (ceil(b / 32): the lists of the earlier buckets have one group each), and the estimate is the
 * storage of the plan the search allocates.
 */
TEST(IvfRabitqRangeScanPlanner, PlanEstimateIsThePlan)
{
  namespace bp = detail::bitplane;
  namespace rd = cuvs::neighbors::detail::range;
  raft::resources res;
  bitplane_index_params ip;
  ip.n_lists         = 4096;
  const int64_t n    = 10'000'000;
  const uint32_t dim = 128;
  const bp::scan_device dev{80, 227 * 1024};  // as bitplane_memory
  for (int64_t b : {32, 128, 1024}) {
    SCOPED_TRACE(::testing::Message() << "b " << b);
    range_search_params sp;
    sp.max_batch   = b;
    const auto est = bitplane_memory(n, dim, ip, sp, b);
    ASSERT_EQ(est.search->batch, b);
    const auto choice = bp::plan_scan_kernel(scan_kernel::automatic, 0, b, dim, dev);
    ASSERT_EQ(choice.bucket_group[0], 16u);
    ASSERT_EQ(choice.bucket_group[1], 32u);
    const auto pp = bp::plan_params(choice);
    EXPECT_EQ(pp.max_list_groups(b), (b + 31) / 32);
    EXPECT_EQ(est.search->group, 32u);
    rd::probe_plan plan(res, b, ip.n_lists, n, pp, raft::resource::get_workspace_resource_ref(res));
    const int64_t per_grp = (n + bp::kRowsPerScanUnit - 1) / bp::kRowsPerScanUnit + ip.n_lists;
    EXPECT_EQ(plan.unit_capacity, (b + 31) / 32 * per_grp);
    EXPECT_EQ(est.search->plan_bytes, plan.storage.size());
    EXPECT_EQ(est.search->plan_bytes, rd::probe_plan::storage_bytes(b, ip.n_lists, n, pp));
  }
}

/**
 * The scan planner picks dp4a or 16- and 32-query tensor-core buckets from the batch, dimension,
 * architecture and shared memory; explicit kernels and groups apply to every list (dp4a before
 * sm_80), and a group that does not suit its kernel is rejected.
 */
TEST(IvfRabitqRangeScanPlanner, Heuristic)
{
  namespace bp = cuvs::neighbors::ivf_rabitq::detail::bitplane;
  const bp::scan_device ampere{80, 163 * 1024};
  const bp::scan_device turing{75, 64 * 1024};
  auto plan = [](const bp::scan_device& dev,
                 int64_t b,
                 uint32_t dim,
                 scan_kernel k = scan_kernel::automatic,
                 uint32_t g    = 0) { return bp::plan_scan_kernel(k, g, b, dim, dev); };
  // the tensor-core groups of the further buckets, and their thresholds: {16 above 4, 32 above 16}
  auto buckets = [](const bp::scan_choice& c) {
    return std::vector<int64_t>{
      c.bucket_group[0], c.bucket_above[0], c.bucket_group[1], c.bucket_above[1]};
  };
  const std::vector<int64_t> none{0, 0, 0, 0}, two{16, 4, 0, 0}, three{16, 4, 32, 16};
  EXPECT_EQ(plan(ampere, 1, 768).kernel, scan_kernel::dp4a);
  EXPECT_EQ(plan(ampere, 1, 768).group, 1u);
  EXPECT_EQ(buckets(plan(ampere, 1, 768)), none);
  EXPECT_EQ(plan(ampere, 3, 768).group, 4u);
  // automatic: dp4a for every list while no list can be probed by more than 4 queries; else dp4a
  // for the lists probed by at most 4, 16-query tensor-core groups up to 16 queries, 32 above
  EXPECT_EQ(buckets(plan(ampere, 4, 768)), none);
  EXPECT_EQ(buckets(plan(ampere, 4, 128)), none);
  EXPECT_EQ(plan(ampere, 5, 768).kernel, scan_kernel::dp4a);
  EXPECT_EQ(plan(ampere, 5, 768).group, 8u);
  EXPECT_EQ(buckets(plan(ampere, 5, 768)), two);
  EXPECT_EQ(buckets(plan(ampere, 8, 128)), two);
  EXPECT_EQ(buckets(plan(ampere, 16, 128)), two);
  EXPECT_EQ(buckets(plan(ampere, 17, 128)), three);
  EXPECT_EQ(plan(ampere, 128, 128).kernel, scan_kernel::dp4a);
  EXPECT_EQ(plan(ampere, 128, 128).group, 8u);
  EXPECT_EQ(buckets(plan(ampere, 128, 768)), three);
  EXPECT_EQ(plan(ampere, 1024, 768).group, 8u);
  EXPECT_EQ(buckets(plan(ampere, 1024, 128)), three);
  // explicit kernels and groups apply to every list
  EXPECT_EQ(plan(ampere, 256, 128, scan_kernel::mma).group, 16u);
  EXPECT_EQ(buckets(plan(ampere, 256, 128, scan_kernel::mma)), none);
  EXPECT_EQ(plan(ampere, 128, 768, scan_kernel::mma).group, 32u);
  EXPECT_EQ(buckets(plan(ampere, 128, 128, scan_kernel::dp4a)), none);
  EXPECT_EQ(plan(ampere, 1024, 768, scan_kernel::mma, 64).group, 64u);
  // no tensor-core scan before sm_80, even when requested
  EXPECT_EQ(plan(turing, 1024, 768).kernel, scan_kernel::dp4a);
  EXPECT_EQ(buckets(plan(turing, 1024, 768)), none);
  EXPECT_EQ(plan(turing, 1024, 768, scan_kernel::mma, 32).kernel, scan_kernel::dp4a);
  EXPECT_EQ(plan(turing, 1024, 768, scan_kernel::mma, 32).group, 8u);
  // the query block must fit in shared memory: a bucket's group fits, or the bucket is not used
  EXPECT_EQ(plan(ampere, 1024, 4096, scan_kernel::mma, 64).group, 32u);
  EXPECT_EQ(plan(bp::scan_device{80, 48 * 1024}, 1024, 4096).kernel, scan_kernel::dp4a);
  EXPECT_EQ(buckets(plan(bp::scan_device{80, 48 * 1024}, 1024, 4096)), none);
  EXPECT_EQ(buckets(plan(bp::scan_device{80, 96 * 1024}, 1024, 4096)), two);
  EXPECT_EQ(buckets(plan(ampere, 1024, 4096)), three);
  // explicit choices
  EXPECT_EQ(plan(ampere, 1024, 768, scan_kernel::dp4a).group, 8u);
  EXPECT_EQ(plan(ampere, 2, 768, scan_kernel::mma).group, 16u);
  EXPECT_EQ(plan(ampere, 2, 768, scan_kernel::automatic, 64).kernel, scan_kernel::mma);
  EXPECT_THROW(plan(ampere, 2, 768, scan_kernel::mma, 8), raft::logic_error);
  EXPECT_THROW(plan(ampere, 2, 768, scan_kernel::dp4a, 16), raft::logic_error);
}

/**
 * plan_mma_epilogue sends 2-bit level-0 searches in 16- or 32-query groups at padded dimensions
 * 128, 256 and 768, with fp32 factors, no filter and no refine-accepted pairs, to the specialized
 * `any` or `exact` instance, and every other search to the general one.
 */
TEST(IvfRabitqRangeScanPlanner, EpilogueDispatchTable)
{
  namespace bp = detail::bitplane;
  using epi    = bp::scan_epilogue;
  const bp::mma_scan_search base{};  // 2-bit level 0, 16-query groups, D = 128, fp32, no filter
  auto with = [&](auto change) {
    auto s = base;
    change(s);
    return bp::plan_mma_epilogue(s);
  };
  EXPECT_EQ(bp::plan_mma_epilogue(base), epi::any);
  EXPECT_EQ(with([](auto& s) { s.exact = true; }), epi::exact);
  for (uint32_t pd : {128u, 256u, 768u}) {
    for (uint32_t g : {16u, 32u}) {
      for (bool exact : {false, true}) {
        EXPECT_EQ(with([&](auto& s) {
                    s.padded_dim = pd;
                    s.group      = g;
                    s.exact      = exact;
                  }),
                  exact ? epi::exact : epi::any)
          << pd << " " << g;
      }
    }
  }
  // every precondition, with and without the exact level
  for (bool exact : {false, true}) {
    auto general = [&](auto change) {
      return with([&](auto& s) {
        s.exact = exact;
        change(s);
      });
    };
    EXPECT_EQ(general([](auto& s) { s.refine_accepted = true; }), epi::general);
    EXPECT_EQ(general([](auto& s) { s.filtered = true; }), epi::general);
    EXPECT_EQ(general([](auto& s) { s.fp32_factors = false; }), epi::general);
    EXPECT_EQ(general([](auto& s) { s.group = 64; }), epi::general);
    for (uint32_t bits : {1u, 4u}) {
      EXPECT_EQ(general([&](auto& s) { s.level0_bits = bits; }), epi::general) << bits;
    }
    for (uint32_t pd : {64u, 192u, 320u, 512u, 1024u, 1536u, 4096u}) {
      EXPECT_EQ(general([&](auto& s) { s.padded_dim = pd; }), epi::general) << pd;
    }
  }
}

/**
 * Special L2 radii and margins: NaN and negative radii match nothing, +inf matches every row, +inf
 * margins give the certified answer, and a host scalar radius equals a one-element device radius.
 */
TEST_F(IvfRabitqRangeContractTest, SpecialRadiiAndMargins)
{
  range_search_params sp;
  sp.exact      = true;
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  // NaN and negative radii match nothing; +inf matches every row of every probed list
  std::vector<float> r(nq_, std::nanf(""));
  for (int64_t q = 1; q < nq_; q += 3) {
    r[q] = -1.0f;
  }
  r[2]     = std::numeric_limits<float>::infinity();
  auto d_r = test::to_device(res_, r);
  auto ans = owning_search(res_, sp, *index_, qv, raft::make_const_mdspan(d_r.view()));
  for (int64_t q = 0; q < nq_; q++) {
    const int64_t len = ans.offsets[q + 1] - ans.offsets[q];
    EXPECT_EQ(len, q == 2 ? n_ : 0) << "query " << q;
  }
  // +inf margins probe every list: the same answer as the certified rule in exact mode
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  std::vector<float> inf_margin{std::numeric_limits<float>::infinity()};
  auto d_m       = test::to_device(res_, inf_margin);
  auto with_inf  = owning_search(res_, sp, *index_, qv, rv, raft::make_const_mdspan(d_m.view()));
  auto certified = owning_search(res_, sp, *index_, qv, rv);
  rt::expect_identical(with_inf, certified);
  // a host scalar radius equals a one-element device radius
  auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res_, nq_, n_);
  range_search(res_, sp, *index_, qv, radii_[0], std::nullopt, csr);
  std::vector<float> one{radii_[0]};
  auto d_one = test::to_device(res_, one);
  rt::expect_identical(rt::to_host_csr(res_, csr),
                       owning_search(res_, sp, *index_, qv, raft::make_const_mdspan(d_one.view())));
}

/**
 * Special radii under the inner product (in range when <x, q> >= radius) and cosine (1 - cos in
 * [0, 2]): NaN matches nothing, and the infinities and the ends of each metric's range match
 * nothing or every row.
 */
TEST_F(IvfRabitqRangeContractTest, SpecialRadiiInnerProductAndCosine)
{
  range_search_params sp;
  sp.exact        = true;
  const auto qv   = raft::make_const_mdspan(d_queries_.view());
  const float inf = std::numeric_limits<float>::infinity();
  const float nan = std::nanf("");
  auto counts     = [&](const bitplane_index<float, int64_t>& index, float r) {
    std::vector<float> one{r};
    auto d_one = test::to_device(res_, one);
    auto ans   = owning_search(res_, sp, index, qv, raft::make_const_mdspan(d_one.view()));
    std::vector<int64_t> c(nq_);
    for (int64_t q = 0; q < nq_; q++) {
      c[q] = ans.offsets[q + 1] - ans.offsets[q];
    }
    return c;
  };
  const std::vector<int64_t> none(nq_, 0), all(nq_, n_);
  for (auto metric : {DistanceType::InnerProduct, DistanceType::CosineExpanded}) {
    bitplane_index_params ip;
    ip.metric  = metric;
    ip.n_lists = 32;
    auto index = build(res_, ip, raft::make_const_mdspan(d_data_.view()));
    EXPECT_EQ(counts(index, nan), none);
    if (metric == DistanceType::InnerProduct) {
      // similarity: in range when <x, q> >= radius
      EXPECT_EQ(counts(index, inf), none);
      EXPECT_EQ(counts(index, -inf), all);
      EXPECT_EQ(counts(index, std::numeric_limits<float>::max()), none);
    } else {
      // 1 - cos lies in [0, 2]
      EXPECT_EQ(counts(index, -0.5f), none);
      EXPECT_EQ(counts(index, -inf), none);
      EXPECT_EQ(counts(index, 2.0f), all);
      EXPECT_EQ(counts(index, 3.0f), all);
      EXPECT_EQ(counts(index, inf), all);
    }
  }
}

/** Under the cosine metric a zero-norm query or row is never in range, whatever the radius. */
TEST_F(IvfRabitqRangeContractTest, CosineZeroVectors)
{
  std::vector<float> data = data_;
  std::fill(data.begin(), data.begin() + dim_, 0.0f);  // row 0
  std::vector<float> queries(queries_.begin() + dim_, queries_.begin() + 6 * dim_);
  std::fill(queries.begin(), queries.begin() + dim_, 0.0f);  // query 0
  const int64_t nq = 5;
  auto d_data      = test::to_device(res_, data, n_, dim_);
  auto d_q         = test::to_device(res_, queries, nq, dim_);
  bitplane_index_params ip;
  ip.metric  = DistanceType::CosineExpanded;
  ip.n_lists = 32;
  auto index = build(res_, ip, raft::make_const_mdspan(d_data.view()));
  for (bool exact : {false, true}) {
    range_search_params sp;
    sp.exact = exact;
    for (float r : {0.5f, 1.0f, 2.0f, std::numeric_limits<float>::infinity()}) {
      std::vector<float> one{r};
      auto d_one = test::to_device(res_, one);
      auto ans   = owning_search(res_,
                               sp,
                               index,
                               raft::make_const_mdspan(d_q.view()),
                               raft::make_const_mdspan(d_one.view()));
      EXPECT_EQ(ans.offsets[1] - ans.offsets[0], 0) << "zero query, radius " << r;
      for (int64_t q = 1; q < nq; q++) {
        const bool has_zero_row = ans.offsets[q + 1] > ans.offsets[q] &&
                                  ans.indices[ans.offsets[q]] == 0;  // rows are sorted by index
        EXPECT_FALSE(has_zero_row) << "query " << q << ", radius " << r << ", exact " << exact;
        if (r >= 2.0f) {
          EXPECT_EQ(ans.offsets[q + 1] - ans.offsets[q], n_ - 1) << "every non-zero row";
        }
      }
    }
  }
}

/**
 * A sample filter removes exactly the filtered rows from the answer (also with 8- and 64-bit
 * bitset words, and with a bitset shorter than the index); a host radius in the caller-owned form
 * equals a one-element device radius.
 */
TEST_F(IvfRabitqRangeContractTest, SampleFilterAndHostRadius)
{
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  // keep the rows whose index is not a multiple of 3
  std::vector<bool> keep(n_);
  std::vector<uint32_t> words(raft::div_rounding_up_safe<int64_t>(n_, 32), 0);
  for (int64_t i = 0; i < n_; i++) {
    keep[i] = i % 3 != 0;
    if (keep[i]) { words[i / 32] |= 1u << (i % 32); }
  }
  cuvs::core::bitset<uint32_t, int64_t> bs(res_, n_);
  raft::update_device(bs.data(), words.data(), words.size(), raft::resource::get_cuda_stream(res_));
  cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(bs.view());
  for (bool exact : {false, true}) {
    range_search_params sp;
    sp.exact    = exact;
    auto got    = owning_search(res_, sp, *index_, qv, rv, std::nullopt, filter);
    auto unfilt = owning_search(res_, sp, *index_, qv, rv);
    // the filtered answer is the unfiltered one without the removed rows
    rt::host_csr want;
    want.offsets.push_back(0);
    for (int64_t q = 0; q < nq_; q++) {
      for (int64_t i = unfilt.offsets[q]; i < unfilt.offsets[q + 1]; i++) {
        if (keep[unfilt.indices[i]]) {
          want.indices.push_back(unfilt.indices[i]);
          want.distances.push_back(unfilt.distances[i]);
        }
      }
      want.offsets.push_back(int64_t(want.indices.size()));
    }
    rt::expect_identical(got, want);
    auto ref =
      exact
        ? rt::make_reference(dist_, n_, nq_, DistanceType::L2Expanded, radii_, 0, &keep, &bounds_)
        : rt::make_reference(dist_, n_, nq_, DistanceType::L2Expanded, radii_, 1e-9, &keep);
    auto qy =
      rt::check_answer(got, ref, {}, exact ? 1e-5 : std::numeric_limits<double>::infinity());
    EXPECT_GE(qy.pair_recall, 0.999);
    // the bit test of the search filter, which honours original_nbits: the same keep set as 8-bit
    // words read as 32-bit words (64-bit words too; an original_nbits that is not a power of two
    // is rejected), and a bitset shorter than the index (the rows past it are filtered out)
    {
      std::vector<uint8_t> bytes(raft::div_rounding_up_safe<int64_t>(n_, 8), 0);
      for (int64_t i = 0; i < n_; i++) {
        if (keep[i]) { bytes[i / 8] |= uint8_t(1u << (i % 8)); }
      }
      cuvs::core::bitset<uint32_t, int64_t> bs8(res_, n_, false);
      raft::update_device(reinterpret_cast<uint8_t*>(bs8.data()),
                          bytes.data(),
                          bytes.size(),
                          raft::resource::get_cuda_stream(res_));
      auto view8 = bs8.view();
      view8.set_original_nbits(8);
      cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter8(view8);
      rt::expect_identical(owning_search(res_, sp, *index_, qv, rv, std::nullopt, filter8), got);
      view8.set_original_nbits(64);
      cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter64(view8);
      rt::expect_identical(owning_search(res_, sp, *index_, qv, rv, std::nullopt, filter64), got);
      view8.set_original_nbits(12);
      cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter12(view8);
      EXPECT_THROW(owning_search(res_, sp, *index_, qv, rv, std::nullopt, filter12),
                   raft::logic_error);
      const int64_t short_n = n_ / 2;
      cuvs::core::bitset<uint32_t, int64_t> bs_short(res_, short_n, true);
      cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter_short(bs_short.view());
      auto part = owning_search(res_, sp, *index_, qv, rv, std::nullopt, filter_short);
      rt::host_csr want_short;
      want_short.offsets.push_back(0);
      for (int64_t q = 0; q < nq_; q++) {
        for (int64_t i = unfilt.offsets[q]; i < unfilt.offsets[q + 1]; i++) {
          if (unfilt.indices[i] < short_n) {
            want_short.indices.push_back(unfilt.indices[i]);
            want_short.distances.push_back(unfilt.distances[i]);
          }
        }
        want_short.offsets.push_back(int64_t(want_short.indices.size()));
      }
      rt::expect_identical(part, want_short);
    }
  }
  // a host radius in the caller-owned form equals a one-element device radius
  range_search_params sp;
  sp.exact          = true;
  const int64_t cap = int64_t{1} << 18;
  auto run          = [&](bool host_radius) {
    auto offs = raft::make_device_vector<int64_t, int64_t>(res_, nq_ + 1);
    auto inds = raft::make_device_vector<int64_t, int64_t>(res_, cap);
    auto dsts = raft::make_device_vector<float, int64_t>(res_, cap);
    auto nn   = raft::make_device_scalar<int64_t>(res_, 0);
    if (host_radius) {
      range_search(res_,
                   sp,
                   *index_,
                   qv,
                   radii_[0],
                   std::nullopt,
                   offs.view(),
                   inds.view(),
                   std::make_optional(dsts.view()),
                   nn.view(),
                   std::nullopt,
                   filter);
    } else {
      range_search(res_,
                   sp,
                   *index_,
                   qv,
                   raft::make_device_vector_view<const float, int64_t>(d_radii_.data_handle(), 1),
                   std::nullopt,
                   offs.view(),
                   inds.view(),
                   std::make_optional(dsts.view()),
                   nn.view(),
                   std::nullopt,
                   filter);
    }
    return rt::to_host_csr(res_, offs.data_handle(), nq_, inds.data_handle(), dsts.data_handle());
  };
  rt::expect_identical(run(true), run(false));
}

/** The caller-owned form is stream-ordered: it can be captured into a CUDA graph and replayed. */
TEST_F(IvfRabitqRangeContractTest, CallerOwnedFormIsGraphCapturable)
{
  raft::resource::sync_stream(res_);
  cudaStream_t s;
  RAFT_CUDA_TRY(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  {
    raft::resources r2;
    raft::resource::set_cuda_stream(r2, cuda::stream_ref(s));
    // a stream-ordered workspace: the captured call's allocations become graph memory nodes
    raft::resource::set_workspace_resource(
      r2, rmm::mr::cuda_async_memory_resource{}, size_t{1} << 30);
    const auto qv     = raft::make_const_mdspan(d_queries_.view());
    const auto rv     = raft::make_const_mdspan(d_radii_.view());
    const int64_t cap = int64_t{1} << 18;
    for (bool exact : {false, true}) {
      range_search_params sp;
      sp.exact      = exact;
      auto a_offs   = raft::make_device_vector<int64_t, int64_t>(r2, nq_ + 1);
      auto a_inds   = raft::make_device_vector<int64_t, int64_t>(r2, cap);
      auto a_dsts   = raft::make_device_vector<float, int64_t>(r2, cap);
      auto a_nn     = raft::make_device_scalar<int64_t>(r2, 0);
      auto a_status = raft::make_device_vector<range_status, int64_t>(r2, nq_);
      auto b_offs   = raft::make_device_vector<int64_t, int64_t>(r2, nq_ + 1);
      auto b_inds   = raft::make_device_vector<int64_t, int64_t>(r2, cap);
      auto b_dsts   = raft::make_device_vector<float, int64_t>(r2, cap);
      auto b_nn     = raft::make_device_scalar<int64_t>(r2, 0);
      auto b_status = raft::make_device_vector<range_status, int64_t>(r2, nq_);
      // also warms the workspace pool and the per-device caches
      range_search(r2,
                   sp,
                   *index_,
                   qv,
                   rv,
                   std::nullopt,
                   a_offs.view(),
                   a_inds.view(),
                   std::make_optional(a_dsts.view()),
                   a_nn.view(),
                   std::make_optional(a_status.view()));
      raft::resource::sync_stream(r2);
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      RAFT_CUDA_TRY(cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed));
      range_search(r2,
                   sp,
                   *index_,
                   qv,
                   rv,
                   std::nullopt,
                   b_offs.view(),
                   b_inds.view(),
                   std::make_optional(b_dsts.view()),
                   b_nn.view(),
                   std::make_optional(b_status.view()));
      RAFT_CUDA_TRY(cudaStreamEndCapture(s, &graph));
      RAFT_CUDA_TRY(cudaGraphInstantiate(&exec, graph, 0));
      RAFT_CUDA_TRY(cudaGraphLaunch(exec, s));
      RAFT_CUDA_TRY(cudaStreamSynchronize(s));
      rt::expect_identical(
        rt::to_host_csr(r2, a_offs.data_handle(), nq_, a_inds.data_handle(), a_dsts.data_handle()),
        rt::to_host_csr(r2, b_offs.data_handle(), nq_, b_inds.data_handle(), b_dsts.data_handle()));
      EXPECT_EQ(test::to_host(r2, a_status.view()), test::to_host(r2, b_status.view()));
      RAFT_CUDA_TRY(cudaGraphExecDestroy(exec));
      RAFT_CUDA_TRY(cudaGraphDestroy(graph));
    }
  }
  RAFT_CUDA_TRY(cudaStreamDestroy(s));
}

/** Writes `n` keys of query `q` into a band (one thread per key). */
RAFT_KERNEL append_keys_kernel(detail::bitplane::key_sink sink,
                               detail::bitplane::accept_sink out,
                               uint32_t q,
                               uint32_t n)
{
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  // stored keys are (list << 32) | position; the list here is q
  if (i < n) { detail::bitplane::append_one(q, (uint64_t{q} << 32) | i, sink, out); }
}

/**
 * The per-query counters of the undecided-pair buffers are 64-bit: a count past 2^32 keeps
 * dropping keys and marking its query incomplete instead of wrapping to the start of the buffer,
 * and the query's reported need is its final count.
 */
TEST(IvfRabitqRangeBand, CountersDoNotWrap)
{
  namespace bp = cuvs::neighbors::ivf_rabitq::detail::bitplane;
  namespace rd = cuvs::neighbors::detail::range;
  raft::resources res;
  auto stream = raft::resource::get_cuda_stream(res);
  auto mr     = raft::resource::get_workspace_resource_ref(res);
  bp::carve_layout layout;
  bp::band b(layout, 2, 4);
  rmm::device_uvector<uint8_t> work(layout.bytes, stream, mr);
  b.attach(work.data());
  b.reset(stream.get());
  const unsigned long long start = (1ull << 32) - 2;
  raft::copy(b.counts, &start, 1, stream);
  rd::pair_sink sink(res, 2, 16, false, mr);
  sink.reset(res);
  const bp::accept_sink out{sink.view(), 0};
  append_keys_kernel<<<1, 32, 0, stream.get()>>>(b.sink(), out, 0, 4);
  append_keys_kernel<<<1, 32, 0, stream.get()>>>(b.sink(), out, 1, 3);
  b.finish(stream.get());
  std::vector<unsigned long long> counts(2);
  std::vector<int64_t> offsets(3);
  raft::copy(counts.data(), b.counts, 2, stream);
  raft::copy(offsets.data(), b.offsets, 3, stream);
  raft::resource::sync_stream(res);
  EXPECT_EQ(counts[0], (1ull << 32) + 2);
  EXPECT_EQ(counts[1], 3u);
  EXPECT_EQ(offsets, (std::vector<int64_t>{0, 4, 7}));
  std::vector<bp::key_t> keys(3);  // query 1's keys (query 0 stored none)
  raft::copy(keys.data(), b.keys + 4, 3, stream);
  auto offs   = raft::make_device_vector<int64_t, int64_t>(res, 3);
  auto inds   = raft::make_device_vector<int64_t, int64_t>(res, 16);
  auto nn     = raft::make_device_scalar<int64_t>(res, 0);
  auto status = raft::make_device_vector<range_status, int64_t>(res, 2);
  rd::finalize_range_output(res,
                            sink,
                            offs.view(),
                            inds.view(),
                            std::nullopt,
                            nn.view(),
                            std::make_optional(status.view()));
  const auto h_status = test::to_host(res, status.view());
  EXPECT_EQ(h_status[0], range_status::incomplete);
  EXPECT_EQ(h_status[1], range_status::complete);
  std::vector<unsigned long long> need(2);
  raft::copy(need.data(), sink.incomplete.data(), 2, stream);
  raft::resource::sync_stream(res);
  EXPECT_EQ(need[0], (1ull << 32) + 2);
  EXPECT_EQ(need[1], 0u);
  std::set<bp::key_t> q1(keys.begin(), keys.end());
  EXPECT_EQ(q1, (std::set<bp::key_t>{(1ull << 32) | 0, (1ull << 32) | 1, (1ull << 32) | 2}));
}

/** Lane l appends l % 5 pairs through warp_append: pair j of query (l + 7 j) % n_q, at 4 l + j. */
RAFT_KERNEL warp_append_kernel(detail::bitplane::key_sink sink,
                               detail::bitplane::accept_sink out,
                               uint32_t n_q,
                               uint32_t list)
{
  const uint32_t l = threadIdx.x;
  detail::bitplane::key_t keys[4];
  for (uint32_t j = 0; j < 4; j++) {
    keys[j] = (uint64_t{(l + 7 * j) % n_q} << 32) | (4 * l + j);
  }
  detail::bitplane::warp_append<4>(keys, static_cast<int>(l % 5), list, sink, out);
}

/**
 * warp_append takes the slots of the lanes appending to one query with one atomic per round: every
 * pair is counted, a query's buffer holds exactly its pairs when they fit (query 0: 20 of 20) and
 * distinct ones of them when they do not (query 1: 21), and a full query reports its final count as
 * its need, also past 2^32 (query 2).
 */
TEST(IvfRabitqRangeBand, WarpAppendCountsEveryPair)
{
  namespace bp = cuvs::neighbors::ivf_rabitq::detail::bitplane;
  namespace rd = cuvs::neighbors::detail::range;
  raft::resources res;
  auto stream            = raft::resource::get_cuda_stream(res);
  auto mr                = raft::resource::get_workspace_resource_ref(res);
  constexpr uint32_t n_q = 3, per_query = 20, list = 9;
  bp::carve_layout layout;
  bp::band b(layout, n_q, per_query);
  rmm::device_uvector<uint8_t> work(layout.bytes, stream, mr);
  b.attach(work.data());
  b.reset(stream.get());
  const unsigned long long start = (1ull << 32) - 2;
  raft::copy(b.counts + 2, &start, 1, stream);
  rd::pair_sink sink(res, n_q, 16, false, mr);
  sink.reset(res);
  const bp::accept_sink out{sink.view(), 0};
  warp_append_kernel<<<1, 32, 0, stream.get()>>>(b.sink(), out, n_q, list);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  std::vector<std::set<bp::key_t>> want(n_q);
  for (uint32_t l = 0; l < 32; l++) {
    for (uint32_t j = 0; j < l % 5; j++) {
      want[(l + 7 * j) % n_q].insert((uint64_t{list} << 32) | (4 * l + j));
    }
  }
  ASSERT_EQ(want[0].size(), 20u);
  ASSERT_EQ(want[1].size(), 21u);
  std::vector<unsigned long long> counts(n_q), need(n_q);
  raft::copy(counts.data(), b.counts, n_q, stream);
  raft::copy(need.data(), sink.incomplete.data(), n_q, stream);
  std::vector<bp::key_t> keys(2 * per_query);  // queries 0 and 1 fill their buffers; 2 stores none
  raft::copy(keys.data(), b.keys, 2 * per_query, stream);
  raft::resource::sync_stream(res);
  EXPECT_EQ(counts[0], 20u);
  EXPECT_EQ(counts[1], 21u);
  EXPECT_EQ(counts[2], start + want[2].size());
  EXPECT_EQ(need[0], 0u);
  EXPECT_EQ(need[1], 21u);
  EXPECT_EQ(need[2], start + want[2].size());
  const std::set<bp::key_t> got0(keys.begin(), keys.begin() + per_query);
  const std::set<bp::key_t> got1(keys.begin() + per_query, keys.end());
  EXPECT_EQ(got0, want[0]);
  EXPECT_EQ(got1.size(), size_t{per_query});
  EXPECT_TRUE(std::includes(want[1].begin(), want[1].end(), got1.begin(), got1.end()));
}

/**
 * Heavy-tailed answers: near-duplicate clusters give one query more than 2^21 pairs (int64
 * offsets) and others 10^5 to 10^6, a shell of rows at the radius gives a query 1.5 * 10^5
 * undecided pairs, and the other queries have one pair or none. With tiny undecided-pair buffers
 * (and with the default ones) the owning form re-runs the incomplete queries with the capacity
 * they report and returns the answer of buffers large enough for every query, with and without
 * the exact level.
 */
TEST(IvfRabitqRangeOwning, HeavyTailedAnswers)
{
  raft::resources res;
  raft::resource::set_workspace_to_pool_resource(res, size_t{3} << 30);
  constexpr uint32_t dim = 32;
  std::mt19937_64 rng(77);
  std::normal_distribution<float> normal(0.f, 1.f);
  std::uniform_real_distribution<float> uniform(-1.f, 1.f);
  auto point = [&](float scale) {
    std::vector<float> v(dim);
    for (auto& x : v) {
      x = scale * normal(rng);
    }
    return v;
  };
  const auto ca = point(4.f), cb = point(4.f), cc = point(4.f);
  const int64_t n_bg = 20000, n_a = (int64_t{1} << 21) + 30000, n_b = 150000, n_c = 120000;
  const int64_t n   = n_bg + n_a + n_b + n_c;
  const float shell = 1.f;  // squared radius of the shell around cb
  std::vector<float> data(n * dim);
  int64_t row = 0;
  auto put    = [&](const std::vector<float>& v) {
    std::copy(v.begin(), v.end(), data.begin() + row++ * dim);
  };
  auto near = [&](const std::vector<float>& c, float sigma) {
    auto v = c;
    for (auto& x : v) {
      x += sigma * normal(rng);
    }
    return v;
  };
  for (int64_t i = 0; i < n_bg; i++) {
    put(point(1.f));
  }
  for (int64_t i = 0; i < n_a; i++) {
    put(near(ca, 0.01f));
  }
  for (int64_t i = 0; i < n_b; i++) {
    auto u   = point(1.f);
    float uu = 0;
    for (auto x : u) {
      uu += x * x;
    }
    const float scale = std::sqrt(shell * (1.f + 1e-4f * uniform(rng)) / uu);
    auto v            = cb;
    for (uint32_t d = 0; d < dim; d++) {
      v[d] += scale * u[d];
    }
    put(v);
  }
  for (int64_t i = 0; i < n_c; i++) {
    put(near(cc, 0.01f));
  }
  // squared L2 radii: the whole cluster of ca (about 0.0032 from its center), half of it, half of
  // the shell, the whole cluster of cc, then background rows (one pair each) and fresh points
  // (none)
  std::vector<float> queries, radii;
  auto query = [&](const std::vector<float>& q, float r) {
    queries.insert(queries.end(), q.begin(), q.end());
    radii.push_back(r);
  };
  query(ca, 0.05f);
  query(ca, 0.0032f);
  query(cb, shell);
  query(cc, 0.05f);
  for (int i = 0; i < 20; i++) {
    query(near(std::vector<float>(data.begin() + i * 97 * dim, data.begin() + (i * 97 + 1) * dim),
               1e-3f),
          0.01f);
    query(point(1.f), 0.01f);
  }
  const int64_t nq = int64_t(radii.size());
  auto d_data      = test::to_device(res, data, n, dim);
  auto d_queries   = test::to_device(res, queries, nq, dim);
  auto d_radii     = test::to_device(res, radii);
  bitplane_index_params ip;
  ip.metric        = DistanceType::L2Expanded;
  ip.n_lists       = 16;
  ip.bits_per_dim  = 6;
  const auto index = build(res, ip, raft::make_const_mdspan(d_data.view()));
  const auto qv    = raft::make_const_mdspan(d_queries.view());
  const auto rv    = raft::make_const_mdspan(d_radii.view());
  // brute force (fp64 on the GPU, one query at a time), the per-pair fp32 error bounds as the tie
  // band
  rt::reference truth;
  truth.sure.resize(nq);
  truth.maybe.resize(nq);
  truth.sure_tol.resize(nq);
  for (int64_t q = 0; q < nq; q++) {
    std::vector<double> bounds;
    const auto dist = rt::brute_force_distances<float>(res,
                                                       d_data.data_handle(),
                                                       n,
                                                       d_queries.data_handle() + q * dim,
                                                       1,
                                                       dim,
                                                       DistanceType::L2Expanded,
                                                       &bounds);
    auto r =
      rt::make_reference(dist, n, 1, DistanceType::L2Expanded, {radii[q]}, 0, nullptr, &bounds);
    truth.sure[q]     = std::move(r.sure[0]);
    truth.maybe[q]    = std::move(r.maybe[0]);
    truth.sure_tol[q] = std::move(r.sure_tol[0]);
  }
  ASSERT_GE(int64_t(truth.sure[0].size()), int64_t{1} << 21);

  for (bool exact : {false, true}) {
    range_search_params sp;
    sp.exact = exact;
    // the reference: buffers large enough for every query, small batches
    rt::host_csr want;
    {
      auto p                 = sp;
      p.band_capacity        = int64_t{1} << 22;
      p.max_batch            = 4;
      const int64_t capacity = int64_t{6} << 20;
      auto offs              = raft::make_device_vector<int64_t, int64_t>(res, nq + 1);
      auto inds              = raft::make_device_vector<int64_t, int64_t>(res, capacity);
      auto dists             = raft::make_device_vector<float, int64_t>(res, capacity);
      auto nn                = raft::make_device_scalar<int64_t>(res, 0);
      auto status            = raft::make_device_vector<range_status, int64_t>(res, nq);
      range_search(res,
                   p,
                   index,
                   qv,
                   rv,
                   std::nullopt,
                   offs.view(),
                   inds.view(),
                   std::make_optional(dists.view()),
                   nn.view(),
                   std::make_optional(status.view()));
      for (auto s : test::to_host(res, status.view())) {
        ASSERT_EQ(s, range_status::complete);
      }
      want = rt::to_host_csr(res, offs.data_handle(), nq, inds.data_handle(), dists.data_handle());
    }
    auto row = [&](int64_t q) { return want.offsets[q + 1] - want.offsets[q]; };
    ASSERT_GE(row(0), int64_t{1} << 21) << "exact " << exact;
    EXPECT_GT(row(1), 300000);
    EXPECT_GT(row(2), 30000);
    EXPECT_GE(row(3), n_c);
    for (int i = 0; i < 20; i++) {
      EXPECT_EQ(row(4 + 2 * i), 1) << i;
      EXPECT_EQ(row(5 + 2 * i), 0) << i;
    }
    // against brute force; without the exact level, the distances are code estimates (unchecked)
    auto got = want;
    if (!exact) { got.distances.clear(); }
    const auto qy = rt::check_answer(got, truth, {}, 1e-5);
    if (exact) {
      EXPECT_EQ(qy.false_pairs, 0) << "exact mode returned a pair outside the radius";
    } else {
      EXPECT_LE(qy.false_pairs, std::max<int64_t>(2, truth.total_sure() / 1000));
    }
    EXPECT_GE(qy.pair_recall, 0.999) << "exact " << exact;
    EXPECT_GE(qy.min_recall, 0.99) << "exact " << exact;
    // tiny buffers: the large queries are incomplete in the first round and re-run until complete
    for (int64_t band : {int64_t{64}, int64_t{0}}) {
      auto p          = sp;
      p.band_capacity = band;
      rt::expect_identical(owning_search(res, p, index, qv, rv), want);
    }
    // a cap of 1000 pairs per query: rows of the answer, the exact counts of the heavy rows
    {
      auto p            = sp;
      p.max_k           = 1000;
      p.exact_totals    = true;
      auto tot          = raft::make_device_vector<int64_t, int64_t>(res, nq);
      p.total_neighbors = tot.view();
      auto got          = owning_search(res, p, index, qv, rv);
      auto ht           = test::to_host(res, tot.view());
      for (int64_t q = 0; q < nq; q++) {
        ASSERT_EQ(got.offsets[q + 1] - got.offsets[q], std::min<int64_t>(row(q), 1000)) << q;
        EXPECT_EQ(ht[q], row(q)) << q;
        for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
          ASSERT_TRUE(std::binary_search(want.indices.begin() + want.offsets[q],
                                         want.indices.begin() + want.offsets[q + 1],
                                         got.indices[i]))
            << q;
        }
      }
    }
    // the best pairs (exact distances): the answer ranked, every pair of the heavy rows staged
    if (exact) {
      for (int64_t k : {int64_t{1}, int64_t{1000}}) {
        auto p            = sp;
        p.select          = cuvs::neighbors::range_select::best;
        p.max_k           = k;
        auto tot          = raft::make_device_vector<int64_t, int64_t>(res, nq);
        p.total_neighbors = tot.view();
        rt::expect_identical(owning_search(res, p, index, qv, rv),
                             rt::best_rows(want, k, DistanceType::L2Expanded));
        auto ht = test::to_host(res, tot.view());
        for (int64_t q = 0; q < nq; q++) {
          if (row(q) > k) {
            EXPECT_GE(ht[q], k) << q;  // a lower bound: pairs pruned before the exact level
            EXPECT_LE(ht[q], row(q)) << q;
          } else {
            EXPECT_EQ(ht[q], row(q)) << q;
          }
        }
      }
      // the heavy query alone, max_k = 10: its pairs lie within a narrow band of distances (within
      // the codes' error of each other), so few can be pruned; never more are read or staged
      auto pe          = sp;
      pe.band_capacity = int64_t{1} << 22;
      auto pk          = pe;
      pk.select        = cuvs::neighbors::range_select::best;
      pk.max_k         = 10;
      const auto q0 =
        raft::make_device_matrix_view<const float, int64_t>(d_queries.data_handle(), 1, dim);
      const auto r0 = raft::make_device_vector_view<const float, int64_t>(d_radii.data_handle(), 1);
      const auto te = detail::bitplane::trace_range_search(res, pe, index, q0, r0);
      const auto tb = detail::bitplane::trace_range_search(res, pk, index, q0, r0);
      EXPECT_LE(tb.level_counts.back(), te.level_counts.back());
      EXPECT_LE(tb.staged, te.staged);
    }
  }
}

/**
 * The refine levels' record layouts (aligned, packed) and placements (device memory: the records
 * read in place; pinned host memory: staged through shared memory; both, with one of two refine
 * levels on the host) give the same answers, bit for bit: uncapped, exact, and best-k, over level
 * schedules whose records fill a 4 KiB block or not, and above 1,024 padded dimensions, where a
 * lane of the refine kernel reads more than one 32-dimension chunk of every level.
 */
TEST(IvfRabitqRangeRecords, LayoutsAndPlacementsAgree)
{
  raft::resources res;
  const int64_t n = 6000, nq = 40;
  struct shape {
    uint32_t dim;
    std::vector<uint32_t> level_bits;
  };
  for (const auto& sh : {shape{96, {2, 2, 2}},
                         shape{200, {2, 2}},
                         shape{64, {1, 2, 3}},
                         shape{1536, {2, 2, 2}},
                         shape{2048, {2, 2, 2}}}) {
    auto data = test::clustered_data(n, sh.dim, 8, 31);
    std::vector<float> queries(data.begin(), data.begin() + nq * sh.dim);
    auto d_data      = test::to_device(res, data, n, sh.dim);
    auto d_queries   = test::to_device(res, queries, nq, sh.dim);
    const auto dist  = rt::brute_force_distances<float>(res,
                                                       d_data.data_handle(),
                                                       n,
                                                       d_queries.data_handle(),
                                                       nq,
                                                       sh.dim,
                                                       DistanceType::L2Expanded,
                                                       nullptr);
    const auto radii = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 60);
    auto d_radii     = test::to_device(res, radii);
    const auto qv    = raft::make_const_mdspan(d_queries.view());
    const auto rv    = raft::make_const_mdspan(d_radii.view());
    bitplane_index_params ip;
    ip.n_lists      = 16;
    ip.bits_per_dim = 0;
    for (auto b : sh.level_bits) {
      ip.bits_per_dim += b;
    }
    ip.level_bits = sh.level_bits;
    auto a        = build(res, ip, raft::make_const_mdspan(d_data.view()));
    std::vector<bitplane_index<float, int64_t>> others;
    others.push_back(test::relayout(res, a, record_layout::packed, 0));
    others.push_back(test::relayout(res, a, record_layout::aligned, 1));
    others.push_back(test::relayout(res, a, record_layout::packed, 1));
    if (sh.level_bits.size() > 2) {  // level 1 in device memory, level 2 on the host
      others.push_back(test::relayout(res, a, record_layout::aligned, 2));
      others.push_back(test::relayout(res, a, record_layout::packed, 2));
    }
    if (sh.dim == 96) {  // 48-byte packed records against 64-byte aligned ones
      EXPECT_EQ(a.level_record_bytes(1), 64u);
      EXPECT_EQ(others[0].level_record_bytes(1), 48u);
    }
    range_search_params plain, exact, best;
    exact.exact = true;
    best.max_k  = 25;
    best.select = cuvs::neighbors::range_select::best;
    for (const auto* sp : {&plain, &exact, &best}) {
      const auto want = owning_search(res, *sp, a, qv, rv);
      for (const auto& o : others) {
        rt::expect_identical(owning_search(res, *sp, o, qv, rv), want);
      }
    }
  }
}

/**
 * The exact level's fp32 sums, the reference its decisions and returned distances are defined on:
 * lane l of a warp sums dimensions l, l + 32, ... of a pair in order (fmaf), then the 32 lane sums
 * are added by butterfly (xor 16, 8, 4, 2, 1): `s` (<q, x> or |x - q|^2) and, for the inner
 * product, `sa` (sum |q x|). This pins the arithmetic whatever the kernel's schedule: how many
 * pairs a warp takes at once, and in which order it loads them.
 */
struct lane_sums {
  float s  = 0.f;
  float sa = 0.f;
};

template <typename T>
auto lane_order_sums(const T* x, const float* q, uint32_t dim, DistanceType metric) -> lane_sums
{
  float v[32] = {}, va[32] = {};
  for (uint32_t l = 0; l < 32; l++) {
    for (uint32_t i = l; i < dim; i += 32) {
      float xi = 0.f;
      if constexpr (std::is_same_v<T, half>) {
        xi = __half2float(x[i]);
      } else {
        xi = x[i];
      }
      if (metric == DistanceType::L2Expanded) {
        const float df = xi - q[i];
        v[l]           = std::fmaf(df, df, v[l]);
      } else {
        v[l]  = std::fmaf(q[i], xi, v[l]);
        va[l] = std::fmaf(std::fabs(q[i]), std::fabs(xi), va[l]);
      }
    }
  }
  for (uint32_t o = 16; o > 0; o >>= 1) {
    float t[32], ta[32];
    for (uint32_t l = 0; l < 32; l++) {
      t[l]  = v[l] + v[l ^ o];
      ta[l] = va[l] + va[l ^ o];
    }
    std::copy(t, t + 32, v);
    std::copy(ta, ta + 32, va);
  }
  return {v[0], va[0]};
}

/**
 * The exact level's fp32 decision on the lane-order sums, with the a-priori margin of the kernel
 * (search.cuh: gamma_dim = fp32_gamma(dim) + 2^-23; exact_decide: + 2^-22, and 4 u more for L2):
 * 1 in, -1 out, 0 inside the margin (decided in fp64).
 */
inline auto fp32_decision(const lane_sums& ls, float radius, uint32_t dim, DistanceType metric)
  -> int
{
  const double g = detail::bitplane::fp32_gamma(dim) + 0x1p-23 + 0x1p-22;
  const double r = static_cast<double>(radius);
  if (metric == DistanceType::L2Expanded) {
    const double mg = (g + 4.0 * 0x1p-24) * ls.s;
    return ls.s + mg <= r ? 1 : (ls.s - mg > r ? -1 : 0);
  }
  const double mg = g * ls.sa;
  return ls.s - mg >= r ? 1 : (ls.s + mg < r ? -1 : 0);
}

/**
 * Exact-mode answers against the lane-order sums. Every returned pair is classified by the
 * kernel's own margin: a pair decided in fp32 must have the lane-order fp32 sum as its distance,
 * bit for bit; a pair inside the margin must have its fp64 distance; a pair the fp32 pass rejects
 * must not be returned. The queries are searched whole and in subsets of 1 to 13, so that the
 * exact level's pairs per warp step, and the pairs of a warp's last step, vary between launches.
 * `file_rows`: the rows are read from a file (the gathered path of the exact level).
 */
template <typename T>
void expect_lane_order_distances(DistanceType metric,
                                 uint32_t dim,
                                 const std::vector<uint32_t>& lb,
                                 bool file_rows = false)
{
  SCOPED_TRACE(::testing::Message()
               << "metric " << int(metric) << " dim " << dim << " levels " << lb.size() << " half "
               << (std::is_same_v<T, half>) << " file rows " << file_rows);
  raft::resources res;
  const int64_t n = 8000, nq = 160;
  auto data = test::clustered_data(n, dim, 10, 77 + dim);
  std::vector<T> rows(data.size());
  for (size_t i = 0; i < data.size(); i++) {
    rows[i] = static_cast<T>(data[i]);
    if constexpr (std::is_same_v<T, half>) {
      data[i] = __half2float(rows[i]);  // the reference reads the stored rows
    }
  }
  std::vector<float> queries(data.begin(), data.begin() + nq * dim);
  for (auto& v : queries) {
    v += 0.02f;
  }
  auto d_rows     = test::to_device(res, rows, n, dim);
  auto d_data     = test::to_device(res, data, n, dim);
  auto d_queries  = test::to_device(res, queries, nq, dim);
  const auto dist = rt::brute_force_distances<float>(
    res, d_data.data_handle(), n, d_queries.data_handle(), nq, dim, metric, nullptr);
  const auto radii = rt::kth_radii(dist, n, nq, metric, 400);
  auto d_radii     = test::to_device(res, radii);
  bitplane_index_params ip;
  ip.metric       = metric;
  ip.n_lists      = 16;
  ip.bits_per_dim = 0;
  for (auto b : lb) {
    ip.bits_per_dim += b;
  }
  ip.level_bits = lb;
  auto index    = build(res, ip, raft::make_const_mdspan(d_rows.view()));
  test::temp_file file{"ivf_rabitq_exact_rows"};
  if (file_rows) {
    test::write_bin_file(file.path, rows.data(), n, dim, sizeof(T), 8);
    index.update_rows(res, row_file{file.path, 8});
  }
  range_search_params sp;
  sp.exact     = true;
  int64_t fp32 = 0, fp64 = 0;
  auto check = [&](int64_t q0, int64_t k) {
    const auto qv = raft::make_device_matrix_view<const float, int64_t>(
      d_queries.data_handle() + q0 * dim, k, dim);
    const auto rv =
      raft::make_device_vector_view<const float, int64_t>(d_radii.data_handle() + q0, k);
    const auto got = owning_search(res, sp, index, qv, rv);
    for (int64_t qi = 0; qi < k; qi++) {
      const int64_t q = q0 + qi;
      for (int64_t i = got.offsets[qi]; i < got.offsets[qi + 1]; i++) {
        const int64_t id = got.indices[i];
        const auto ls =
          lane_order_sums(rows.data() + id * dim, queries.data() + q * dim, dim, metric);
        const int dcs = fp32_decision(ls, radii[q], dim, metric);
        ASSERT_NE(dcs, -1) << "query " << q << " row " << id << ": rejected by the fp32 pass";
        if (dcs == 1) {
          ASSERT_EQ(got.distances[i], ls.s) << "query " << q << " row " << id;
          fp32++;
        } else {
          const double t = dist[q * n + id];
          ASSERT_LE(std::abs(got.distances[i] - t), 1e-6 * std::max(1.0, std::abs(t)))
            << "query " << q << " row " << id << " (inside the fp32 margin: an fp64 distance)";
          fp64++;
        }
      }
    }
  };
  check(0, nq);
  for (int64_t k : {1, 2, 3, 5, 7, 9, 13}) {
    for (int64_t q0 = 0; q0 + k <= nq; q0 += 37) {
      check(q0, k);
    }
  }
  EXPECT_GT(fp32, 10 * nq);
  EXPECT_GT(fp64, 0) << "no returned pair was inside the fp32 margin: the fp64 path was not run";
}

/**
 * Cosine: the exact level normalizes the query in fp32 on the device, so the host checks the
 * answers against fp64 (distances within 1e-5, nothing outside the radius by more than that), over
 * the same whole and subset searches, with device and file rows.
 */
template <typename T>
void expect_cosine_exact(uint32_t dim, bool file_rows)
{
  SCOPED_TRACE(::testing::Message() << "cosine dim " << dim << " file rows " << file_rows);
  raft::resources res;
  const int64_t n = 6000, nq = 96;
  auto data = test::clustered_data(n, dim, 10, 91 + dim);
  std::vector<T> rows(data.size());
  for (size_t i = 0; i < data.size(); i++) {
    rows[i] = static_cast<T>(data[i]);
    if constexpr (std::is_same_v<T, half>) { data[i] = __half2float(rows[i]); }
  }
  std::vector<float> queries(data.begin(), data.begin() + nq * dim);
  for (auto& v : queries) {
    v += 0.02f;
  }
  auto d_rows      = test::to_device(res, rows, n, dim);
  auto d_data      = test::to_device(res, data, n, dim);
  auto d_queries   = test::to_device(res, queries, nq, dim);
  const auto dist  = rt::brute_force_distances<float>(res,
                                                     d_data.data_handle(),
                                                     n,
                                                     d_queries.data_handle(),
                                                     nq,
                                                     dim,
                                                     DistanceType::CosineExpanded,
                                                     nullptr);
  const auto radii = rt::kth_radii(dist, n, nq, DistanceType::CosineExpanded, 300);
  auto d_radii     = test::to_device(res, radii);
  bitplane_index_params ip;
  ip.metric       = DistanceType::CosineExpanded;
  ip.n_lists      = 16;
  ip.bits_per_dim = 2;
  auto index      = build(res, ip, raft::make_const_mdspan(d_rows.view()));
  test::temp_file file{"ivf_rabitq_exact_cos_rows"};
  if (file_rows) {
    test::write_bin_file(file.path, rows.data(), n, dim, sizeof(T), 8);
    index.update_rows(res, row_file{file.path, 8});
  }
  range_search_params sp;
  sp.exact      = true;
  int64_t pairs = 0;
  auto check    = [&](int64_t q0, int64_t k) {
    const auto qv = raft::make_device_matrix_view<const float, int64_t>(
      d_queries.data_handle() + q0 * dim, k, dim);
    const auto rv =
      raft::make_device_vector_view<const float, int64_t>(d_radii.data_handle() + q0, k);
    const auto got = owning_search(res, sp, index, qv, rv);
    for (int64_t qi = 0; qi < k; qi++) {
      const int64_t q = q0 + qi;
      for (int64_t i = got.offsets[qi]; i < got.offsets[qi + 1]; i++) {
        const double t = dist[q * n + got.indices[i]];
        ASSERT_LE(std::abs(got.distances[i] - t), 1e-5) << "query " << q;
        ASSERT_LE(t, radii[q] + 1e-5) << "query " << q << ": outside the radius";
        pairs++;
      }
    }
  };
  check(0, nq);
  for (int64_t k : {1, 3, 7, 13}) {
    for (int64_t q0 = 0; q0 + k <= nq; q0 += 29) {
      check(q0, k);
    }
  }
  EXPECT_GT(pairs, 10 * nq);
}

/**
 * Exact-mode distances are the lane-order fp32 sums, bit for bit (fp64 inside the margin), for L2
 * and the inner product, float and half rows, D up to 1,536, and rows in device memory or a file.
 */
TEST(IvfRabitqRangeExact, DistancesAreLaneOrderSums)
{
  for (auto metric : {DistanceType::L2Expanded, DistanceType::InnerProduct}) {
    expect_lane_order_distances<float>(metric, 96, {2});
    expect_lane_order_distances<half>(metric, 96, {2});
    expect_lane_order_distances<half>(metric, 200, {1, 2});
    expect_lane_order_distances<float>(metric, 1536, {2});
    expect_lane_order_distances<half>(metric, 96, {2}, true);  // rows from a file
    expect_lane_order_distances<float>(metric, 200, {2}, true);
  }
}

/**
 * Exact-mode cosine distances are within 1e-5 of fp64, for float and half rows, in device memory
 * and read from a file.
 */
TEST(IvfRabitqRangeExact, CosineAgainstFp64)
{
  expect_cosine_exact<float>(96, false);
  expect_cosine_exact<half>(200, false);
  expect_cosine_exact<half>(96, true);
}

/**
 * An index owns its memory: built, and loaded, with its refine levels and id map in pinned host
 * memory under resources destroyed right after, it is searched with other resources (the same
 * answer as the index it was serialized from, the brute-force answer for the build) and destroyed
 * last.
 */
TEST(IvfRabitqRangeOwning, IndexOutlivesItsResources)
{
  raft::resources res;
  const int64_t n = 4000, nq = 24;
  const uint32_t dim = 64;
  auto data          = test::clustered_data(n, dim, 8, 21);
  std::vector<float> queries(data.begin(), data.begin() + nq * dim);
  auto d_data    = test::to_device(res, data, n, dim);
  auto d_queries = test::to_device(res, queries, nq, dim);
  std::vector<double> bounds;
  const auto dist  = rt::brute_force_distances<float>(res,
                                                     d_data.data_handle(),
                                                     n,
                                                     d_queries.data_handle(),
                                                     nq,
                                                     dim,
                                                     DistanceType::L2Expanded,
                                                     &bounds);
  const auto radii = rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 30);
  auto d_radii     = test::to_device(res, radii);
  const auto qv    = raft::make_const_mdspan(d_queries.view());
  const auto rv    = raft::make_const_mdspan(d_radii.view());
  bitplane_index_params ip;
  ip.n_lists       = 16;
  ip.device_levels = 1;
  ip.id_map        = memory_placement::host;
  range_search_params sp;
  sp.exact = true;

  std::stringstream ss;
  rt::host_csr want;
  {
    auto source = build(res, ip, raft::make_const_mdspan(d_data.view()));
    want        = owning_search(res, sp, source, qv, rv);
    serialize(res, ss, source);
  }
  std::optional<bitplane_index<float, int64_t>> built, loaded;
  {
    raft::resources tmp;
    built.emplace(build(tmp, ip, raft::make_const_mdspan(d_data.view())));
  }
  {
    raft::resources tmp;
    loaded.emplace(tmp);
    deserialize(tmp, ss, &*loaded);
    loaded->update_rows(tmp, raft::make_const_mdspan(d_data.view()));
  }
  for (const auto* x : {&*built, &*loaded}) {
    ASSERT_EQ(x->device_levels(), 1u);
    ASSERT_EQ(x->id_map_placement(), memory_placement::host);
    EXPECT_NE(raft::get_pointer_memory_info(x->indices().data_handle()).type,
              raft::memory_type::device);
    EXPECT_NE(raft::get_pointer_memory_info(x->level_data(x->n_levels() - 1)).type,
              raft::memory_type::device);
  }
  rt::expect_identical(owning_search(res, sp, *loaded, qv, rv), want);
  const auto ref =
    rt::make_reference(dist, n, nq, DistanceType::L2Expanded, radii, 0, nullptr, &bounds);
  const auto qy = rt::check_answer(owning_search(res, sp, *built, qv, rv), ref, {}, 1e-5);
  EXPECT_EQ(qy.false_pairs, 0);
  EXPECT_GE(qy.pair_recall, 0.999);
  built.reset();
  loaded.reset();
  raft::resource::sync_stream(res);
}

/**
 * Probe margins calibrated on the queries' ground truth at the loosest radius keep exact-mode
 * answers free of false pairs, with a recall of at least 0.99 for 90% of the queries.
 */
TEST_F(IvfRabitqRangeContractTest, CalibratedMarginsKeepRecall)
{
  // ground truth of the tuning queries at the loosest radius
  const float loose = *std::max_element(radii_.begin(), radii_.end());
  std::vector<int64_t> off{0}, idx;
  std::vector<float> dst;
  for (int64_t q = 0; q < nq_; q++) {
    for (int64_t x = 0; x < n_; x++) {
      if (dist_[q * n_ + x] <= loose) {
        idx.push_back(x);
        dst.push_back(static_cast<float>(dist_[q * n_ + x]));
      }
    }
    off.push_back(int64_t(idx.size()));
  }
  auto d_off = test::to_device(res_, off);
  auto d_idx = test::to_device(res_, idx);
  auto d_dst = test::to_device(res_, dst);
  cuvs::neighbors::range_calibration_params cp;
  cp.radii = {loose};
  auto cal = calibrate_range(res_,
                             cp,
                             *index_,
                             raft::make_const_mdspan(d_queries_.view()),
                             raft::make_const_mdspan(d_off.view()),
                             raft::make_const_mdspan(d_idx.view()),
                             raft::make_const_mdspan(d_dst.view()));
  ASSERT_EQ(cal.margins.size(), 1u);
  auto margins = raft::make_device_vector<float, int64_t>(res_, nq_);
  cuvs::neighbors::compute_probe_margins(
    res_, cal, raft::make_const_mdspan(d_radii_.view()), margins.view());
  range_search_params sp;
  sp.exact = true;
  auto ans = owning_search(res_,
                           sp,
                           *index_,
                           raft::make_const_mdspan(d_queries_.view()),
                           raft::make_const_mdspan(d_radii_.view()),
                           raft::make_const_mdspan(margins.view()));
  auto ref =
    rt::make_reference(dist_, n_, nq_, DistanceType::L2Expanded, radii_, 0, nullptr, &bounds_);
  auto qy = rt::check_answer(ans, ref, {}, 1e-5);
  EXPECT_EQ(qy.false_pairs, 0);
  EXPECT_GE(qy.share_ge_99, 0.9);  // the tuning queries themselves: coverage 0.995 per query
}

/**
 * The per-query cap (max_k): rows of min(count, max_k) pairs of the uncapped answer (sorted, the
 * same distances); exact counts with exact_totals, lower bounds of at least max_k for truncated
 * rows without; without exact_totals a query that holds max_k decided pairs stops: fewer pairs
 * reach the refine and exact levels (the trace of the levels), and lost candidates do not make it
 * incomplete.
 */
TEST_F(IvfRabitqRangeContractTest, MaxK)
{
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  range_search_params base;
  const auto full = owning_search(res_, base, *index_, qv, rv);
  auto count      = [&](int64_t q) { return full.offsets[q + 1] - full.offsets[q]; };
  auto totals     = raft::make_device_vector<int64_t, int64_t>(res_, nq_);
  for (bool exact_totals : {true, false}) {
    for (int64_t k : {int64_t{1}, int64_t{17}}) {
      SCOPED_TRACE(::testing::Message() << "max_k " << k << " exact_totals " << exact_totals);
      auto p            = base;
      p.max_k           = k;
      p.exact_totals    = exact_totals;
      p.total_neighbors = totals.view();
      auto qs           = raft::make_device_vector<range_status, int64_t>(res_, nq_);
      p.query_status    = qs.view();
      auto got          = owning_search(res_, p, *index_, qv, rv);
      p.query_status    = {};
      auto ht           = test::to_host(res_, totals.view());
      auto hqs          = test::to_host(res_, qs.view());
      for (int64_t q = 0; q < nq_; q++) {
        ASSERT_EQ(got.offsets[q + 1] - got.offsets[q], std::min(count(q), k)) << q;
        // the owning form's statuses: a complete row is the whole answer
        EXPECT_EQ(hqs[q], count(q) > k ? range_status::truncated : range_status::complete) << q;
        std::map<int64_t, float> want;
        for (int64_t i = full.offsets[q]; i < full.offsets[q + 1]; i++) {
          want[full.indices[i]] = full.distances[i];
        }
        for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
          ASSERT_EQ(want.count(got.indices[i]), 1u) << q;
          EXPECT_EQ(got.distances[i], want[got.indices[i]]) << q;
          if (i > got.offsets[q]) { ASSERT_LT(got.indices[i - 1], got.indices[i]) << q; }
        }
        if (exact_totals || count(q) < k) {
          EXPECT_EQ(ht[q], count(q)) << q;
        } else {
          EXPECT_GE(ht[q], k) << q;
          EXPECT_LE(ht[q], count(q)) << q;
        }
      }
      // the caller-owned form: n_queries * max_k slots always suffice
      const int64_t cap = nq_ * k;
      auto offs         = raft::make_device_vector<int64_t, int64_t>(res_, nq_ + 1);
      auto inds         = raft::make_device_vector<int64_t, int64_t>(res_, cap);
      auto nn           = raft::make_device_scalar<int64_t>(res_, 0);
      auto status       = raft::make_device_vector<range_status, int64_t>(res_, nq_);
      range_search(res_,
                   p,
                   *index_,
                   qv,
                   rv,
                   std::nullopt,
                   offs.view(),
                   inds.view(),
                   std::nullopt,
                   nn.view(),
                   std::make_optional(status.view()));
      auto hs = test::to_host(res_, status.view());
      for (int64_t q = 0; q < nq_; q++) {
        if (count(q) > k) {
          EXPECT_EQ(hs[q], range_status::truncated) << q;
        } else if (count(q) < k || exact_totals) {
          EXPECT_EQ(hs[q], range_status::complete) << q;
        } else {
          EXPECT_TRUE(hs[q] == range_status::complete || hs[q] == range_status::truncated) << q;
        }
      }
    }
  }
  // batch invariance: smaller internal batches give the same counts, statuses and full rows
  {
    auto p            = base;
    p.max_k           = 17;
    p.total_neighbors = totals.view();
    auto one          = owning_search(res_, p, *index_, qv, rv);
    auto t1           = test::to_host(res_, totals.view());
    p.max_batch       = 7;
    auto split        = owning_search(res_, p, *index_, qv, rv);
    EXPECT_EQ(test::to_host(res_, totals.view()), t1);
    ASSERT_EQ(split.offsets, one.offsets);
    for (int64_t q = 0; q < nq_; q++) {
      if (count(q) > 17) { continue; }  // which pairs a truncated row holds may vary
      for (int64_t i = one.offsets[q]; i < one.offsets[q + 1]; i++) {
        ASSERT_EQ(split.indices[i], one.indices[i]) << q;
        ASSERT_EQ(split.distances[i], one.distances[i]) << q;
      }
    }
  }
  // the levels: with exact totals every pair is decided as without a cap; without, the queries
  // that hold max_k decided pairs leave the later levels
  auto p         = base;
  p.max_k        = 1;
  auto all       = detail::bitplane::trace_range_search(res_, base, *index_, qv, rv);
  p.exact_totals = true;
  auto exact     = detail::bitplane::trace_range_search(res_, p, *index_, qv, rv);
  p.exact_totals = false;
  auto stopped   = detail::bitplane::trace_range_search(res_, p, *index_, qv, rv);
  ASSERT_EQ(all.level_counts.size(), index_->n_levels());
  EXPECT_EQ(exact.level_counts, all.level_counts);
  ASSERT_GT(all.level_counts.back(), 0);
  for (size_t l = 0; l < all.level_counts.size(); l++) {
    EXPECT_LE(stopped.level_counts[l], all.level_counts[l]) << l;
  }
  EXPECT_LT(stopped.level_counts.back(), all.level_counts.back() / 2)
    << "the queries with a decided pair do not reach the exact level";
  // tiny candidate buffers: queries with max_k decided pairs are truncated, not incomplete
  auto statuses = [&](const range_search_params& sp) {
    const int64_t cap = int64_t{1} << 18;
    auto offs         = raft::make_device_vector<int64_t, int64_t>(res_, nq_ + 1);
    auto inds         = raft::make_device_vector<int64_t, int64_t>(res_, cap);
    auto nn           = raft::make_device_scalar<int64_t>(res_, 0);
    auto status       = raft::make_device_vector<range_status, int64_t>(res_, nq_);
    range_search(res_,
                 sp,
                 *index_,
                 qv,
                 rv,
                 std::nullopt,
                 offs.view(),
                 inds.view(),
                 std::nullopt,
                 nn.view(),
                 std::make_optional(status.view()));
    auto hs = test::to_host(res_, status.view());
    return std::count(hs.begin(), hs.end(), range_status::incomplete);
  };
  auto tiny          = base;
  tiny.band_capacity = 64;
  const auto lost    = statuses(tiny);
  ASSERT_GT(lost, 0) << "a band capacity of 64 must make some query incomplete";
  tiny.max_k = 1;
  EXPECT_LT(statuses(tiny), lost);
  // and the owning form returns valid capped rows with them
  auto got = owning_search(res_, tiny, *index_, qv, rv);
  for (int64_t q = 0; q < nq_; q++) {
    ASSERT_EQ(got.offsets[q + 1] - got.offsets[q], std::min<int64_t>(count(q), 1)) << q;
  }
}

/**
 * The best pairs (range_select::best): ranked by exact distances, as the uncapped exact-mode search
 * ranked on the host (bit for bit), and against the brute-force top-k of the answer filtered at the
 * radius; exact counts and no early stop, whatever exact_totals; k = 1, 17, more than any answer,
 * and no cap; both forms; batch invariance (max_batch = 7); determinism; and on an inner-product
 * index of rows that appear twice, ties broken by index, also at the cut.
 */
TEST_F(IvfRabitqRangeContractTest, SelectBest)
{
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  range_search_params ex;
  ex.exact        = true;
  const auto full = owning_search(res_, ex, *index_, qv, rv);
  std::vector<int64_t> counts(nq_);
  int64_t smallest = n_;
  for (int64_t q = 0; q < nq_; q++) {
    counts[q] = full.offsets[q + 1] - full.offsets[q];
    smallest  = std::min(smallest, counts[q]);
  }
  ASSERT_GT(smallest, 17);
  auto totals = raft::make_device_vector<int64_t, int64_t>(res_, nq_);
  for (bool exact_totals : {false, true}) {
    for (int64_t k : {int64_t{1}, int64_t{17}, int64_t{1000}, int64_t{0}}) {
      SCOPED_TRACE(::testing::Message() << "max_k " << k << " exact_totals " << exact_totals);
      range_search_params p;
      p.select          = cuvs::neighbors::range_select::best;
      p.max_k           = k;
      p.exact_totals    = exact_totals;
      p.total_neighbors = totals.view();
      const auto want   = rt::best_rows(full, k, DistanceType::L2Expanded);
      const auto got    = owning_search(res_, p, *index_, qv, rv);
      rt::expect_identical(got, want);
      // counts: exact, or (under a cap without exact_totals, when pairs were pruned before the
      // exact level) lower bounds of at least max_k
      const auto ht = test::to_host(res_, totals.view());
      for (int64_t q = 0; q < nq_; q++) {
        if (exact_totals || k == 0 || k >= counts[q]) {
          EXPECT_EQ(ht[q], counts[q]) << q;
        } else {
          EXPECT_GE(ht[q], k) << q;
          EXPECT_LE(ht[q], counts[q]) << q;
        }
      }
      const auto missing =
        rt::check_best(got, counts, k, dist_, bounds_, n_, DistanceType::L2Expanded, radii_);
      if (k > 0 && k < smallest) {
        EXPECT_EQ(missing, 0);  // far from the radius: no code level rejects such a pair
      } else {
        EXPECT_LE(missing, std::max<int64_t>(1, full.offsets[nq_] / 1000));
      }
      rt::expect_identical(owning_search(res_, p, *index_, qv, rv), got);
      auto pb            = p;
      pb.max_batch       = 7;
      pb.total_neighbors = {};
      rt::expect_identical(owning_search(res_, pb, *index_, qv, rv), got);
      if (k == 0) { continue; }
      // the caller-owned form: n_queries * max_k slots
      const int64_t cap = nq_ * k;
      auto offs         = raft::make_device_vector<int64_t, int64_t>(res_, nq_ + 1);
      auto inds         = raft::make_device_vector<int64_t, int64_t>(res_, cap);
      auto dsts         = raft::make_device_vector<float, int64_t>(res_, cap);
      auto nn           = raft::make_device_scalar<int64_t>(res_, 0);
      auto status       = raft::make_device_vector<range_status, int64_t>(res_, nq_);
      range_search(res_,
                   p,
                   *index_,
                   qv,
                   rv,
                   std::nullopt,
                   offs.view(),
                   inds.view(),
                   std::make_optional(dsts.view()),
                   nn.view(),
                   std::make_optional(status.view()));
      auto hs = test::to_host(res_, status.view());
      for (int64_t q = 0; q < nq_; q++) {
        EXPECT_EQ(hs[q], counts[q] > k ? range_status::truncated : range_status::complete) << q;
      }
      rt::expect_identical(
        rt::to_host_csr(res_, offs.data_handle(), nq_, inds.data_handle(), dsts.data_handle()),
        want);
    }
  }

  // a huge answer (a radius past every row): with max_k = 1 or 10 most pairs are pruned before the
  // exact level and never staged, and the rows are the exact answer ranked
  {
    double far = 0;
    for (auto v : dist_) {
      far = std::max(far, v);
    }
    std::vector<float> all_r(nq_, static_cast<float>(far * 1.01));
    auto d_all       = test::to_device(res_, all_r);
    const auto av    = raft::make_const_mdspan(d_all.view());
    const auto every = owning_search(res_, ex, *index_, qv, av);
    ASSERT_EQ(every.offsets[nq_], n_ * nq_);
    const auto te = detail::bitplane::trace_range_search(res_, ex, *index_, qv, av);
    for (int64_t k : {int64_t{1}, int64_t{10}}) {
      SCOPED_TRACE(::testing::Message() << "every row, max_k " << k);
      range_search_params p;
      p.select = cuvs::neighbors::range_select::best;
      p.max_k  = k;
      rt::expect_identical(owning_search(res_, p, *index_, qv, av),
                           rt::best_rows(every, k, DistanceType::L2Expanded));
      const auto tb = detail::bitplane::trace_range_search(res_, p, *index_, qv, av);
      EXPECT_LT(tb.level_counts.back() * 10, te.level_counts.back());
      EXPECT_LT(tb.staged * 10, te.staged);
    }
  }

  // inner product over rows that appear twice (row n / 2 + r is row r): every pair ties with the
  // other copy's, so a cut at an odd k falls among ties
  const int64_t half = n_ / 2;
  std::vector<float> twice(data_.begin(), data_.begin() + half * dim_);
  twice.insert(twice.end(), data_.begin(), data_.begin() + half * dim_);
  auto d_twice = test::to_device(res_, twice, n_, dim_);
  std::vector<double> ip_bounds;
  const auto ip_dist  = rt::brute_force_distances<float>(res_,
                                                        d_twice.data_handle(),
                                                        n_,
                                                        d_queries_.data_handle(),
                                                        nq_,
                                                        dim_,
                                                        DistanceType::InnerProduct,
                                                        &ip_bounds);
  const auto ip_radii = rt::kth_radii(ip_dist, n_, nq_, DistanceType::InnerProduct, 200);
  auto d_ip_radii     = test::to_device(res_, ip_radii);
  const auto irv      = raft::make_const_mdspan(d_ip_radii.view());
  bitplane_index_params ip;
  ip.metric          = DistanceType::InnerProduct;
  ip.n_lists         = 32;
  ip.bits_per_dim    = 6;
  const auto index   = build(res_, ip, raft::make_const_mdspan(d_twice.view()));
  const auto ip_full = owning_search(res_, ex, index, qv, irv);
  std::vector<int64_t> ip_counts(nq_);
  for (int64_t q = 0; q < nq_; q++) {
    ip_counts[q] = ip_full.offsets[q + 1] - ip_full.offsets[q];
  }
  for (int64_t k : {int64_t{1}, int64_t{11}}) {
    SCOPED_TRACE(::testing::Message() << "inner product, max_k " << k);
    range_search_params p;
    p.select       = cuvs::neighbors::range_select::best;
    p.max_k        = k;
    const auto got = owning_search(res_, p, index, qv, irv);
    rt::expect_identical(got, rt::best_rows(ip_full, k, DistanceType::InnerProduct));
    EXPECT_EQ(rt::check_best(
                got, ip_counts, k, ip_dist, ip_bounds, n_, DistanceType::InnerProduct, ip_radii),
              0);
    // the copies tie: the next pair after the cut is the other copy of the last one
    const auto next = rt::best_rows(ip_full, k + 1, DistanceType::InnerProduct);
    int64_t split   = 0;
    for (int64_t q = 0; q < nq_; q++) {
      if (ip_counts[q] <= k) { continue; }
      const int64_t a = next.indices[next.offsets[q] + k - 1],
                    b = next.indices[next.offsets[q] + k];
      if (rt::best_rank(next.distances[next.offsets[q] + k - 1], DistanceType::InnerProduct) ==
            rt::best_rank(next.distances[next.offsets[q] + k], DistanceType::InnerProduct) &&
          b == a + half) {
        split++;
      }
    }
    EXPECT_GT(split, nq_ / 2);
  }
}

/** A copy of a vector in pinned host memory. */
template <typename T>
struct pinned_copy {
  explicit pinned_copy(const std::vector<T>& h)
  {
    RAFT_CUDA_TRY(cudaMallocHost(&ptr, std::max<size_t>(h.size(), 1) * sizeof(T)));
    std::copy(h.begin(), h.end(), ptr);
  }
  ~pinned_copy() { RAFT_CUDA_TRY_NO_THROW(cudaFreeHost(ptr)); }
  pinned_copy(const pinned_copy&)            = delete;
  pinned_copy& operator=(const pinned_copy&) = delete;
  T* ptr                                     = nullptr;
};

/**
 * A capped device for a calibration: a limiting adaptor of `limit` bytes over CUDA (with a pool
 * over it when `pool`) as the current device resource, and the workspace of `res` on top of it. The
 * current device resource it replaces is restored after `res` is gone.
 */
struct capped_device {
  capped_device(size_t limit, bool pool)
    : cap(rmm::mr::cuda_memory_resource{}, limit),
      pool_mr(cuda::mr::any_device_resource{cap}, 0, limit / 256 * 256),
      guard{pool ? rmm::mr::set_current_device_resource(pool_mr)
                 : rmm::mr::set_current_device_resource(cap)}
  {
    raft::resource::set_workspace_to_global_resource(res, limit);
  }

  rmm::mr::limiting_resource_adaptor cap;
  rmm::mr::pool_memory_resource pool_mr;
  struct restore {
    cuda::mr::any_device_resource prev;
    ~restore() { rmm::mr::set_current_device_resource(prev); }
  } guard;
  raft::resources res;

  capped_device(const capped_device&)            = delete;
  capped_device& operator=(const capped_device&) = delete;
};

/**
 * The best pairs when code bounds fail often (failure_probability 0.4): pruning before the exact
 * level trusts them, so a failed bound can change which pairs rank among the best, but a row is
 * never garbage. Every written row holds distinct dataset indices in range by the exact rule, with
 * their exact distances, sorted from the best, min(count, max_k) of them. A caller-owned row whose
 * pruning dropped one of its best pairs (fewer pairs passed than its row) is `incomplete` with
 * -1 slots, and the owning form completes such a query without pruning; the test checks the slots
 * of such rows where they occur, and on these data none occurs. Run it under memcheck and
 * initcheck too.
 */
TEST_F(IvfRabitqRangeContractTest, SelectBestUnderBoundFailures)
{
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  auto totals   = raft::make_device_vector<int64_t, int64_t>(res_, nq_);
  // rows of min(count, k) distinct in-range pairs with their exact distances, sorted from the best
  // (with statuses: complete or truncated, or incomplete with -1 slots, counted in n_incomplete)
  auto well_formed = [&](const rt::host_csr& got,
                         const std::vector<range_status>* status,
                         const std::vector<int64_t>& count,
                         int64_t k,
                         int64_t& n_incomplete) {
    n_incomplete = 0;
    for (int64_t q = 0; q < nq_; q++) {
      const int64_t len = got.offsets[q + 1] - got.offsets[q];
      ASSERT_EQ(len, std::min(count[q], k)) << q;
      if (status != nullptr && (*status)[q] == range_status::incomplete) {
        n_incomplete++;
        for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
          ASSERT_EQ(got.indices[i], -1) << q;
        }
        continue;
      }
      if (status != nullptr) {
        ASSERT_TRUE((*status)[q] == range_status::complete ||
                    (*status)[q] == range_status::truncated)
          << q << " " << int((*status)[q]);
      }
      std::set<int64_t> seen;
      for (int64_t i = got.offsets[q]; i < got.offsets[q + 1]; i++) {
        const int64_t id = got.indices[i];
        ASSERT_TRUE(id >= 0 && id < n_) << q << " " << id;
        ASSERT_TRUE(seen.insert(id).second) << q << " " << id;
        const double d = dist_[q * n_ + id];
        ASSERT_LE(d, double(radii_[q]) + bounds_[q * n_ + id]) << q << " " << id;
        ASSERT_NEAR(got.distances[i], d, bounds_[q * n_ + id] + 1e-4 * std::max(1.0, std::abs(d)))
          << q;
        if (i > got.offsets[q]) {
          ASSERT_TRUE(got.distances[i - 1] < got.distances[i] ||
                      (got.distances[i - 1] == got.distances[i] && got.indices[i - 1] < id))
            << q << " " << i;
        }
      }
    }
  };
  for (int64_t k : {int64_t{1}, int64_t{17}}) {
    for (bool exact_totals : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "max_k " << k << " exact_totals " << exact_totals);
      range_search_params p;
      p.select              = cuvs::neighbors::range_select::best;
      p.max_k               = k;
      p.exact_totals        = exact_totals;
      p.failure_probability = 0.4;
      p.total_neighbors     = totals.view();
      const auto got        = owning_search(res_, p, *index_, qv, rv);
      const auto count      = test::to_host(res_, totals.view());
      int64_t n_incomplete  = 0;
      well_formed(got, nullptr, count, k, n_incomplete);
      EXPECT_EQ(n_incomplete, 0);
      // the caller-owned form: its unranked rows are incomplete
      const int64_t cap = nq_ * k;
      auto offs         = raft::make_device_vector<int64_t, int64_t>(res_, nq_ + 1);
      auto inds         = raft::make_device_vector<int64_t, int64_t>(res_, cap);
      auto dsts         = raft::make_device_vector<float, int64_t>(res_, cap);
      auto nn           = raft::make_device_scalar<int64_t>(res_, 0);
      auto status       = raft::make_device_vector<range_status, int64_t>(res_, nq_);
      range_search(res_,
                   p,
                   *index_,
                   qv,
                   rv,
                   std::nullopt,
                   offs.view(),
                   inds.view(),
                   std::make_optional(dsts.view()),
                   nn.view(),
                   std::make_optional(status.view()));
      const auto hs     = test::to_host(res_, status.view());
      const auto counts = test::to_host(res_, totals.view());
      well_formed(
        rt::to_host_csr(res_, offs.data_handle(), nq_, inds.data_handle(), dsts.data_handle()),
        &hs,
        counts,
        k,
        n_incomplete);
    }
  }
}

/**
 * In small workspaces the calibration walks the ground truth in several chunks and splits the
 * queries across chunks; the calibration is the same, bit for bit, as in the default workspace,
 * also with the ground truth in pinned host memory. The small workspace is a limit on the workspace
 * alone, or a limiting adaptor (with or without a pool over it) as the current device resource with
 * the workspace on top: nothing the calibration allocates grows with the pairs.
 */
TEST_F(IvfRabitqRangeContractTest, CalibrationInBoundedWorkspace)
{
  namespace rd = cuvs::neighbors::detail::range;
  auto loosest = [&](int k) {
    auto r = rt::kth_radii(dist_, n_, nq_, DistanceType::L2Expanded, k);
    return *std::max_element(r.begin(), r.end());
  };
  // ground truth at a loose radius: thousands of pairs per query
  cuvs::neighbors::range_calibration_params cp;
  cp.radii       = {loosest(100), loosest(1000), loosest(3000)};
  cp.coverage    = 0.9;
  cp.alpha       = 0.1;
  const float lr = cp.radii[2];
  std::vector<int64_t> off{0}, idx;
  std::vector<float> dst;
  int64_t smallest = std::numeric_limits<int64_t>::max();
  for (int64_t q = 0; q < nq_; q++) {
    for (int64_t x = 0; x < n_; x++) {
      if (dist_[q * n_ + x] <= lr) {
        idx.push_back(x);
        dst.push_back(static_cast<float>(dist_[q * n_ + x]));
      }
    }
    off.push_back(int64_t(idx.size()));
    smallest = std::min(smallest, off[q + 1] - off[q]);
  }
  const auto nnz = int64_t(idx.size());
  auto d_off     = test::to_device(res_, off);
  auto d_idx     = test::to_device(res_, idx);
  auto d_dst     = test::to_device(res_, dst);
  pinned_copy<int64_t> p_off(off), p_idx(idx);
  pinned_copy<float> p_dst(dst);
  const auto qv  = raft::make_const_mdspan(d_queries_.view());
  auto calibrate = [&](
                     raft::resources const& r, const int64_t* o, const int64_t* i, const float* d) {
    return calibrate_range(r,
                           cp,
                           *index_,
                           qv,
                           raft::make_device_vector_view<const int64_t, int64_t>(o, nq_ + 1),
                           raft::make_device_vector_view<const int64_t, int64_t>(i, nnz),
                           raft::make_device_vector_view<const float, int64_t>(d, nnz));
  };
  auto ref = calibrate(res_, d_off.data_handle(), d_idx.data_handle(), d_dst.data_handle());
  ASSERT_EQ(ref.margins.size(), 3u);
  ASSERT_EQ(ref.rule, cuvs::neighbors::range_probe_rule::gap);
  auto bits = [](const std::vector<float>& v) {
    std::vector<uint32_t> u(v.size());
    if (!v.empty()) { std::memcpy(u.data(), v.data(), v.size() * sizeof(float)); }
    return u;
  };
  for (size_t limit : {size_t{64} << 10, size_t{1} << 20}) {
    // a chunk holds at most limit / (2 kCalibrationMinBytesPerPair) pairs: several chunks, and in
    // the smaller workspace every query spans several (the lists of all the pairs alone would not
    // fit)
    const auto chunk = int64_t(limit / (2 * rd::kCalibrationMinBytesPerPair));
    ASSERT_GT(nnz, 2 * chunk);
    if (limit < (size_t{1} << 20)) {
      ASSERT_GT(nnz * int64_t(sizeof(int32_t)), int64_t(limit));
      ASSERT_GT(smallest, chunk);
    }
    auto check = [&](raft::resources const& r, const char* how) {
      for (bool pinned : {false, true}) {
        auto cal = pinned
                     ? calibrate(r, p_off.ptr, p_idx.ptr, p_dst.ptr)
                     : calibrate(r, d_off.data_handle(), d_idx.data_handle(), d_dst.data_handle());
        SCOPED_TRACE(::testing::Message() << "workspace " << limit << how
                                          << (pinned ? ", pinned" : ", device") << " ground truth");
        EXPECT_EQ(cal.rule, ref.rule);
        EXPECT_EQ(bits(cal.radii), bits(ref.radii));
        EXPECT_EQ(bits(cal.margins), bits(ref.margins));
        EXPECT_EQ(cal.n_queries, ref.n_queries);
        EXPECT_EQ(cal.n_lists, ref.n_lists);
        EXPECT_EQ(cal.dim, ref.dim);
        EXPECT_EQ(cal.centroid_checksum, ref.centroid_checksum);
      }
    };
    {
      raft::resources small;
      raft::resource::set_workspace_to_global_resource(small, limit);
      check(small, "");
    }
    for (bool pool : {false, true}) {
      capped_device cd(limit, pool);
      check(cd.res, pool ? ", pool over a capped device" : ", capped device");
    }
  }
}

/**
 * The per-pair error bound of a code level, measured: at a large failure probability, the share
 * of (query, row) pairs whose estimate errs by more than its half-width (eps0 f_error |q - c|, plus
 * the rounding of fp16 level-0 factors) on each side, for every level, against the Haar-model
 * probability, over several rotation seeds (see below). Every metric's factor form is covered, at
 * a padded dimension (D = 100 -> 128) and with fp16 level-0 factors.
 */
TEST(IvfRabitqRangeBound, EmpiricalViolationRate)
{
  raft::resources res;
  const int64_t n = 4000, nq = 60;
  const std::vector<double> probs{0.05, 0.2};
  struct bound_case {
    DistanceType metric;
    uint32_t dim;
    std::vector<uint32_t> level_bits;
    factor_dtype f0;
    rotation_kind rotation;
    bool haar_bound;  // the Haar model's rate; fht_kac (no such guarantee): a loose check
  };
  const std::vector<bound_case> cases{
    {DistanceType::InnerProduct, 128, {2, 2, 2}, factor_dtype::float32, rotation_kind::haar, true},
    {DistanceType::InnerProduct,
     128,
     {2, 2, 2},
     factor_dtype::float32,
     rotation_kind::fht_kac,
     false},
    {DistanceType::L2Expanded, 100, {1, 2, 3}, factor_dtype::float32, rotation_kind::haar, true},
    {DistanceType::CosineExpanded,
     100,
     {2, 2, 2},
     factor_dtype::float16,
     rotation_kind::haar,
     true}};
  for (const auto& bc : cases) {
    const uint32_t dim = bc.dim;
    const bool l2      = bc.metric == DistanceType::L2Expanded;
    const bool cosine  = bc.metric == DistanceType::CosineExpanded;
    std::map<std::pair<uint32_t, size_t>, std::pair<std::vector<double>, std::vector<double>>>
      rates;
    uint32_t pd = 0;
    for (uint64_t seed : {11ULL, 23ULL, 47ULL, 59ULL, 71ULL, 83ULL, 97ULL, 101ULL}) {
      auto data = test::clustered_data(n, dim, 8, seed);
      if (bc.metric == DistanceType::InnerProduct) { test::normalize_rows(data, n, dim); }
      std::vector<float> queries(data.begin() + 100 * dim, data.begin() + (100 + nq) * dim);
      for (auto& v : queries) {
        v += 0.05f;
      }
      auto d_data = test::to_device(res, data, n, dim);
      bitplane_index_params ip;
      ip.metric         = bc.metric;
      ip.n_lists        = 8;
      ip.bits_per_dim   = 6;
      ip.level_bits     = bc.level_bits;
      ip.level0_factors = bc.f0;
      ip.rotation       = bc.rotation;
      ip.seed           = seed;
      auto index        = build(res, ip, raft::make_const_mdspan(d_data.view()));
      pd                = index.padded_dim();
      // the vectors the scores use: normalized for the cosine metric
      std::vector<float> x = data, qs = queries;
      if (cosine) {
        test::normalize_rows(x, n, dim);
        test::normalize_rows(qs, nq, dim);
      }
      // rotated queries, as the search computes them
      std::vector<float> qpad(nq * pd, 0.0f);
      for (int64_t q = 0; q < nq; q++) {
        std::copy(qs.begin() + q * dim, qs.begin() + (q + 1) * dim, qpad.begin() + q * pd);
      }
      auto d_qpad = test::to_device(res, qpad, nq, pd);
      auto d_u    = raft::make_device_matrix<float, int64_t>(res, nq, pd);
      detail::bitplane::rotate_rows(res, index, d_qpad.data_handle(), d_u.data_handle(), nq);
      auto u            = test::to_host(res, d_u.view());
      auto offsets      = test::to_host(res, index.list_offsets());
      auto ids          = test::to_host(res, index.indices());
      auto centers      = test::to_host(res, index.centers());
      const uint32_t nl = index.n_levels();
      std::vector<std::vector<uint8_t>> levels(nl);
      for (uint32_t k = 0; k < nl; k++) {
        levels[k] = test::level_to_host(res, index, k);
      }
      std::vector<half> h0;
      std::vector<float> s0;
      if (bc.f0 == factor_dtype::float16) {
        h0 = test::to_host(res, index.level0_factors_half());
        s0 = test::to_host(res, index.level0_factor_scales());
      }
      std::vector<double> eps0(probs.size());
      for (size_t k = 0; k < probs.size(); k++) {
        eps0[k] = helpers::range_error_multiplier(probs[k], pd);
      }
      std::vector<uint32_t> prefix(pd);
      std::vector<double> y(pd);
      for (uint32_t level = 0; level < nl; level++) {
        const auto factors = test::factors_to_host(res, index, level);
        uint32_t pbits     = 0;
        for (uint32_t k = 0; k <= level; k++) {
          pbits += bc.level_bits[k];
        }
        std::vector<int64_t> over(probs.size(), 0), under(probs.size(), 0);
        int64_t pairs = 0;
        for (uint32_t l = 0; l < index.n_lists(); l++) {
          for (int64_t pos = offsets[l]; pos < offsets[l + 1]; pos++) {
            const float* f = factors.data() + pos * 4;
            if (!std::isfinite(f[2])) { continue; }
            // the rounding of fp16 level-0 factors (as the decision adds it)
            double e_fr = 0, e_fa = 0;
            if (level == 0 && bc.f0 == factor_dtype::float16) {
              e_fr =
                (std::ldexp(std::fabs(__half2float(h0[pos * 4 + 0])), -10) + std::ldexp(1.0, -24)) *
                s0[l * 4 + 0];
              e_fa =
                (std::ldexp(std::fabs(__half2float(h0[pos * 4 + 1])), -10) + std::ldexp(1.0, -24)) *
                s0[l * 4 + 1];
            }
            for (uint32_t d = 0; d < pd; d++) {
              uint32_t v = 0;
              for (uint32_t k = 0; k <= level; k++) {
                const uint32_t b = bc.level_bits[k];
                v = (v << b) | test::level_value(levels[k], pos, index.level_row_bytes(k), d, b);
              }
              y[d] = double(v) - 0.5 * double((1u << pbits) - 1u);
            }
            const float* xr = x.data() + ids[pos] * dim;
            const float* c  = centers.data() + int64_t(l) * dim;
            for (int64_t q = 0; q < nq; q++) {
              double yu = 0;
              for (uint32_t d = 0; d < pd; d++) {
                yu += y[d] * u[q * pd + d];
              }
              const float* qq = qs.data() + q * dim;
              double cq = 0, xq = 0, d2 = 0, x2 = 0;
              for (uint32_t d = 0; d < dim; d++) {
                cq += double(c[d]) * qq[d];
                xq += double(xr[d]) * qq[d];
                d2 += (double(qq[d]) - c[d]) * (double(qq[d]) - c[d]);
                x2 += (double(xr[d]) - qq[d]) * (double(xr[d]) - qq[d]);
              }
              // score form: <x, q> (inner product, cosine) or -|x - q|^2 (L2)
              const double a     = l2 ? -d2 : cq;
              const double truth = l2 ? -x2 : xq;
              const double err   = (a + f[1] + f[0] * yu) - truth;
              const double extra = e_fr * std::fabs(yu) + e_fa;
              const double term  = f[2] * std::sqrt(d2);
              pairs++;
              for (size_t k = 0; k < probs.size(); k++) {
                over[k] += err > eps0[k] * term + extra;
                under[k] += -err > eps0[k] * term + extra;
              }
            }
          }
        }
        for (size_t k = 0; k < probs.size(); k++) {
          const double r_over = double(over[k]) / pairs, r_under = double(under[k]) / pairs;
          rates[{level, k}].first.push_back(r_over);
          rates[{level, k}].second.push_back(r_under);
        }
      }
    }
    // The randomness is the rotation, drawn once per index: the pairs of one index share it (and
    // rows share codes), so they are not independent draws and a binomial interval over pairs is
    // far too narrow (the per-seed rates spread several binomial errors). The seeds are independent
    // replicates: test the mean over seeds against delta with the standard error across seeds,
    // from above (the bound holds) and from below (it is not loose by mistake).
    for (const auto& [key, rr] : rates) {
      const auto [level, k] = key;
      const double delta =
        helpers::range_failure_probability(helpers::range_error_multiplier(probs[k], pd), pd);
      for (int side = 0; side < 2; side++) {
        const auto& v = side == 0 ? rr.first : rr.second;
        double m = 0, m2 = 0;
        for (double x : v) {
          m += x;
          m2 += x * x;
        }
        m /= v.size();
        const double se = std::sqrt(std::max(0.0, m2 / v.size() - m * m) / (v.size() - 1));
        std::printf(
          "[bound] metric=%d D=%u f16=%d rotation=%d level=%u p=%.2f delta=%.4f %s mean=%.4f "
          "se=%.4f ratio=%.3f\n",
          static_cast<int>(bc.metric),
          dim,
          static_cast<int>(bc.f0 == factor_dtype::float16),
          static_cast<int>(bc.rotation),
          level,
          probs[k],
          delta,
          side == 0 ? "over " : "under",
          m,
          se,
          m / delta);
        if (bc.haar_bound) {
          EXPECT_LE(m, delta + 3 * se + 1e-3);
          EXPECT_GE(m, 0.7 * delta - 3 * se);
        } else {
          // fht_kac: its rates on these seeds are within 3% of delta; this loose window catches a
          // gross change, and does not claim the Haar model's bound for it
          EXPECT_LE(m, 1.5 * delta + 3 * se + 1e-3);
          EXPECT_GE(m, 0.5 * delta - 3 * se);
        }
      }
    }
  }
}

/** An index and data of the one-query invariance test (IvfRabitqRangeOneQuery). */
struct one_query_inputs {
  int64_t n_rows;
  uint32_t dim;
  uint32_t n_lists;
  DistanceType metric;
  bool half_rows;
  factor_dtype level0_factors;
  int64_t neighbors;           ///< radii at about this many neighbors per query
  std::vector<int64_t> sizes;  ///< the batches the queries are searched in
  rotation_kind rotation = rotation_kind::haar;
};

inline auto operator<<(std::ostream& os, const one_query_inputs& p) -> std::ostream&
{
  return os << "{n=" << p.n_rows << ", dim=" << p.dim << ", lists=" << p.n_lists
            << ", metric=" << static_cast<int>(p.metric) << ", half=" << p.half_rows
            << ", f16=" << (p.level0_factors == factor_dtype::float16)
            << ", neighbors=" << p.neighbors << ", rot=" << static_cast<int>(p.rotation) << "}";
}

/**
 * A query searched alone (the one-query paths: the rotation's one-row kernel, the plan scan's
 * tiles, the finalization's one CTA) gives the bytes of its row in batches of 2, 16, 128 (and
 * 1,024: the tiled rotation) queries, with its status and count, in the owning and caller-owned
 * forms: `any` uncapped and capped at 1, 10 and the radius's neighbors (with and without exact
 * counts), `best` capped at the same, exact and code-decided modes, certified and margin probing,
 * a filter, small candidate buffers (incomplete queries, `any` and `best`), a small workspace
 * (a small staging, owning form; not with the 768-dimension batches of 1,024), a caller-owned
 * output one slot short (overflow), float and half rows, fp16 level-0 factors, the three metrics,
 * the Haar and fht_kac rotations, rows below and above one CTA tile of pairs, 64 or 5,000 lists (a
 * plan scan of several tiles), and the padded dimensions of the specialized tensor-core scan
 * instances (128, 256 and 768 with fp32 factors; see plan_mma_epilogue) and others (1,024).
 */
class IvfRabitqRangeOneQuery : public ::testing::TestWithParam<one_query_inputs> {
 protected:
  template <typename T>
  void run()
  {
    const auto p = GetParam();
    raft::resources res;
    raft::resource::set_workspace_to_pool_resource(res, int64_t{2} << 30);
    auto stream      = raft::resource::get_cuda_stream(res);
    const int64_t nq = 48;
    auto data        = test::clustered_data(p.n_rows, p.dim, 16, 4321 + p.dim);
    std::mt19937_64 rng(p.dim + p.n_lists);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<float> queries(nq * p.dim);
    for (int64_t q = 0; q < nq; q++) {
      const int64_t src = static_cast<int64_t>(rng() % p.n_rows);
      for (uint32_t d = 0; d < p.dim; d++) {
        queries[q * p.dim + d] =
          q % 4 == 3 ? 1.5f * normal(rng) : data[src * p.dim + d] + 0.15f * normal(rng);
      }
    }
    if (p.half_rows) {
      for (auto& v : data) {
        v = __half2float(__float2half(v));
      }
    }
    std::vector<T> rows_t(data.size());
    for (size_t i = 0; i < data.size(); i++) {
      rows_t[i] = static_cast<T>(data[i]);
    }
    auto d_rows    = test::to_device(res, rows_t, p.n_rows, p.dim);
    auto d_queries = test::to_device(res, queries, nq, p.dim);
    const auto dist =
      rt::brute_force_distances<float>(res,
                                       test::to_device(res, data, p.n_rows, p.dim).data_handle(),
                                       p.n_rows,
                                       d_queries.data_handle(),
                                       nq,
                                       p.dim,
                                       p.metric);
    auto radii = rt::kth_radii(dist, p.n_rows, nq, p.metric, p.neighbors);
    for (int64_t q = 0; q < nq; q += 17) {  // a few empty answers
      radii[q] = p.metric == DistanceType::InnerProduct ? 1e30f : -1.0f;
    }
    bitplane_index_params ip;
    ip.metric                        = p.metric;
    ip.n_lists                       = p.n_lists;
    ip.bits_per_dim                  = 4;
    ip.level_bits                    = {2, 2};
    ip.level0_factors                = p.level0_factors;
    ip.rotation                      = p.rotation;
    auto index                       = build(res, ip, raft::make_const_mdspan(d_rows.view()));
    const std::vector<int64_t> check = {0, 1, 5, 17, 23, 42};

    // a filter: the rows whose index is not a multiple of 3
    std::vector<uint32_t> words(raft::div_rounding_up_safe<int64_t>(p.n_rows, 32), 0);
    for (int64_t i = 0; i < p.n_rows; i++) {
      if (i % 3 != 0) { words[i / 32] |= 1u << (i % 32); }
    }
    cuvs::core::bitset<uint32_t, int64_t> bs(res, p.n_rows);
    raft::update_device(bs.data(), words.data(), words.size(), stream);
    const cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t> filter(bs.view());
    const cuvs::neighbors::filtering::none_sample_filter none{};

    const rp::device_batch all(res, queries, p.dim, radii);
    int64_t mode = 0;
    // a small workspace (1 MiB): a staging of at most about 26,000 pairs, which the pairs of a
    // large batch can overflow (the owning form then searches those queries again; not asserted
    // here, see RangeFinalizeOneQuery.OwningRerunMatchesGeneralPath)
    raft::resources small;
    raft::resource::set_workspace_to_pool_resource(small, size_t{1} << 20);
    auto check_mode = [&](range_search_params sp,
                          bool capped_any,
                          bool exact_counts,
                          std::optional<float> margin,
                          bool filtered,
                          bool small_workspace = false) {
      SCOPED_TRACE(::testing::Message()
                   << "mode " << mode << ": exact " << sp.exact << " select "
                   << static_cast<int>(sp.select) << " max_k " << sp.max_k << " exact_totals "
                   << sp.exact_totals << " band " << sp.band_capacity << " margin "
                   << (margin.has_value() ? *margin : -1.f) << " filter " << filtered
                   << " small workspace " << small_workspace);
      rp::invariance_inputs in;
      in.owning_only  = small_workspace;
      in.queries      = &queries;
      in.dim          = p.dim;
      in.radii        = &radii;
      in.margin       = margin;
      in.capped_any   = capped_any;
      in.exact_counts = exact_counts;
      rt::host_csr full;
      if (capped_any) {  // the uncapped rows of the same mode
        auto u  = sp;
        u.max_k = 0;
        auto mv = raft::make_device_vector<float, int64_t>(res, 1);
        std::optional<raft::device_vector_view<const float, int64_t>> mo;
        if (margin.has_value()) {
          const float h = *margin;
          raft::update_device(mv.data_handle(), &h, 1, stream);
          mo = raft::make_const_mdspan(mv.view());
        }
        full    = filtered
                    ? owning_search(
                     res, u, index, all.queries_view(0, nq), all.radii_view(0, nq), mo, filter)
                    : owning_search(res, u, index, all.queries_view(0, nq), all.radii_view(0, nq), mo);
        in.full = &full;
      }
      raft::resources const& r = small_workspace ? small : res;
      const auto bad =
        filtered
          ? rp::check_one_query_invariance(r, sp, index, in, check, p.sizes, filter, 77 + mode)
          : rp::check_one_query_invariance(r, sp, index, in, check, p.sizes, none, 77 + mode);
      EXPECT_EQ(bad.first, 0);
      EXPECT_GT(bad.second, 0) << "no pair compared: the radii give empty rows";
      mode++;
    };
    range_search_params sp;
    sp.exact = true;
    check_mode(sp, false, true, std::nullopt, false);  // any, uncapped, exact
    sp.exact = false;
    check_mode(sp, false, true, std::nullopt, false);  // code-decided (distances from u)
    for (int64_t k : {int64_t{1}, int64_t{10}, p.neighbors}) {
      auto c         = sp;
      c.max_k        = k;
      c.exact        = true;
      c.exact_totals = true;
      check_mode(c, true, true, std::nullopt, false);  // capped any, exact counts
      c.exact        = false;
      c.exact_totals = false;
      check_mode(c, true, false, std::nullopt, false);  // capped any, lower-bound counts
      c.select = cuvs::neighbors::range_select::best;
      check_mode(c, false, true, std::nullopt, false);  // best (unique rows)
    }
    {
      // margin probing (the skinny probe's own path), at the first of these margins whose rows hold
      // pairs (the margins are in the units of the metric's probe gaps)
      float margin = 0.f;
      for (float m : {0.f, 0.25f, 1.f, 4.f, 16.f, 64.f, 256.f}) {
        margin  = m;
        auto mv = raft::make_device_vector<float, int64_t>(res, 1);
        raft::update_device(mv.data_handle(), &m, 1, stream);
        const auto rows = owning_search(res,
                                        sp,
                                        index,
                                        all.queries_view(0, nq),
                                        all.radii_view(0, nq),
                                        raft::make_const_mdspan(mv.view()));
        int64_t pairs   = 0;  // of the queries the check searches
        for (int64_t q : check) {
          pairs += rows.offsets[q + 1] - rows.offsets[q];
        }
        if (pairs > 0) { break; }
      }
      check_mode(sp, false, true, margin, false);
    }
    check_mode(sp, false, true, std::nullopt, true);  // filtered
    {
      auto c   = sp;
      c.max_k  = 10;
      c.select = cuvs::neighbors::range_select::best;
      check_mode(c, false, true, std::nullopt, true);  // filtered best
    }
    {
      auto c          = sp;
      c.exact         = true;
      c.band_capacity = 4;  // queries lose candidates: incomplete in the caller-owned form
      check_mode(c, false, true, std::nullopt, false);
      // capped best with small candidate buffers: incomplete best queries (ranked for their bound
      // only in the first pass), searched again by the owning form
      c.select = cuvs::neighbors::range_select::best;
      c.max_k  = 10;
      check_mode(c, false, true, std::nullopt, false);
    }
    // a small workspace: a small staging (owning form; any, and capped best).
    // The owning form gathers the queries it searches again into the workspace (dim floats each)
    // before their search sizes its staging, so this runs where a batch of them takes at most a
    // quarter of the 1 MiB (at 768 dimensions in batches of 1,024 the re-run would not fit the
    // undecided-pair buffers of one query, an error that asks for a larger workspace)
    const int64_t largest = *std::max_element(p.sizes.begin(), p.sizes.end());
    if (largest * int64_t{p.dim} * int64_t{sizeof(float)} <= int64_t{1} << 18) {
      check_mode(sp, false, true, std::nullopt, false, true);
      auto c   = sp;
      c.max_k  = 10;
      c.select = cuvs::neighbors::range_select::best;
      check_mode(c, false, true, std::nullopt, false, true);
    }

    // overflow: a caller-owned output one slot short of the query's row, alone and in a batch
    // whose other queries find nothing (the same slots before and after it)
    {
      SCOPED_TRACE("overflow");
      const auto full =
        owning_search(res, sp, index, all.queries_view(0, nq), all.radii_view(0, nq));
      for (int64_t q : check) {
        const int64_t cnt = full.offsets[q + 1] - full.offsets[q];
        if (cnt == 0) { continue; }
        for (int64_t m : {int64_t{1}, int64_t{16}}) {
          const int64_t pos = m / 2;
          std::vector<int64_t> order(m, q);
          std::vector<float> r(m, p.metric == DistanceType::InnerProduct ? 1e30f : -1.0f);
          r[pos] = radii[q];
          const rp::device_batch b(res, rp::gather(queries, p.dim, order), p.dim, r);
          const int64_t n_in = 2, capacity = n_in + cnt - 1;
          auto offs         = raft::make_device_vector<int64_t, int64_t>(res, m + 1);
          auto inds         = raft::make_device_vector<int64_t, int64_t>(res, capacity);
          auto dsts         = raft::make_device_vector<float, int64_t>(res, capacity);
          auto nn           = raft::make_device_scalar<int64_t>(res, n_in);
          auto status       = raft::make_device_vector<range_status, int64_t>(res, m);
          auto tot          = raft::make_device_vector<int64_t, int64_t>(res, m);
          auto c            = sp;
          c.total_neighbors = tot.view();
          range_search(res,
                       c,
                       index,
                       b.queries_view(0, m),
                       b.radii_view(0, m),
                       std::nullopt,
                       offs.view(),
                       inds.view(),
                       std::make_optional(dsts.view()),
                       nn.view(),
                       std::make_optional(status.view()));
          const auto hs = rp::to_host(res, status.data_handle(), m);
          const auto ht = rp::to_host(res, tot.data_handle(), m);
          const auto ho = rp::to_host(res, offs.data_handle(), m + 1);
          EXPECT_EQ(hs[pos], range_status::overflow) << "query " << q << " in " << m;
          EXPECT_EQ(ht[pos], cnt) << "query " << q << " in " << m;
          EXPECT_EQ(ho[pos + 1] - ho[pos], cnt) << "query " << q << " in " << m;
          EXPECT_EQ(rp::to_host(res, nn.data_handle(), 1)[0], n_in + cnt);
        }
      }
    }
  }
};

/**
 * A query searched alone gives the bytes, status and count of its row in a batch (the cases are
 * listed on the fixture).
 */
TEST_P(IvfRabitqRangeOneQuery, MatchesBatched)
{
  if (GetParam().half_rows) {
    run<half>();
  } else {
    run<float>();
  }
}

INSTANTIATE_TEST_SUITE_P(
  IvfRabitqRangeOneQuery,
  IvfRabitqRangeOneQuery,
  ::testing::Values(
    one_query_inputs{
      20000, 96, 64, DistanceType::L2Expanded, false, factor_dtype::float32, 40, {2, 16, 128}},
    one_query_inputs{20000,
                     768,
                     64,
                     DistanceType::InnerProduct,
                     true,
                     factor_dtype::float16,
                     40,
                     {2, 16, 128, 1024}},
    one_query_inputs{
      12000, 1000, 64, DistanceType::CosineExpanded, false, factor_dtype::float32, 40, {2, 16}},
    one_query_inputs{
      20000, 96, 5000, DistanceType::L2Expanded, false, factor_dtype::float32, 300, {2, 16, 128}},
    one_query_inputs{
      20000, 96, 5000, DistanceType::InnerProduct, true, factor_dtype::float16, 3000, {2, 16}},
    one_query_inputs{
      20000, 128, 64, DistanceType::L2Expanded, false, factor_dtype::float32, 2500, {2, 16}},
    one_query_inputs{20000,
                     96,
                     64,
                     DistanceType::L2Expanded,
                     false,
                     factor_dtype::float32,
                     40,
                     {2, 16, 128},
                     rotation_kind::fht_kac},
    // the specialized tensor-core scan instances of padded dimensions 256 and 768 (fp32 factors)
    one_query_inputs{
      20000, 200, 64, DistanceType::L2Expanded, false, factor_dtype::float32, 40, {2, 16, 128}},
    one_query_inputs{20000,
                     768,
                     64,
                     DistanceType::CosineExpanded,
                     false,
                     factor_dtype::float32,
                     40,
                     {2, 16, 128}}));

/**
 * A search of one query captured into a CUDA graph (as cuvs-bench's cuda_graph option captures it)
 * replays the eager answer, bit for bit, of whatever query its input buffers hold: two queries
 * alternate in the captured buffers between replays (updated in place), so a replay that did not
 * re-zero the plan scan's ticket and status words or the finalization's counters would show. Rows
 * below and above one CTA tile of pairs (the one-CTA finalization, and the general kernels behind
 * it), uncapped, capped `any` (a truncated row: its size, and its pairs with their distance bits
 * in the uncapped row) and `best`; 4,096 lists (a plan scan of two tiles).
 */
TEST(IvfRabitqRangeOneQuery, GraphCaptureReplaysTheSameAnswer)
{
  raft::resources res;
  static auto* async_mr = new rmm::mr::cuda_async_memory_resource();
  raft::resource::set_workspace_resource(
    res, cuda::mr::any_device_resource{cuda::mr::device_resource_ref{*async_mr}});
  auto stream        = raft::resource::get_cuda_stream(res);
  const int64_t n    = 20000;
  const uint32_t dim = 96;
  auto data          = test::clustered_data(n, dim, 16, 99);
  auto d_rows        = test::to_device(res, data, n, dim);
  bitplane_index_params ip;
  ip.n_lists      = 4096;
  ip.bits_per_dim = 4;
  ip.level_bits   = {2, 2};
  auto index      = build(res, ip, raft::make_const_mdspan(d_rows.view()));
  // two queries (rows 7 and 1234), their distances to every row
  std::vector<float> two(2 * dim);
  std::copy(data.begin() + 7 * dim, data.begin() + 8 * dim, two.begin());
  std::copy(data.begin() + 1234 * dim, data.begin() + 1235 * dim, two.begin() + dim);
  auto d_two      = test::to_device(res, two, 2, dim);
  const auto dist = rt::brute_force_distances<float>(
    res, d_rows.data_handle(), n, d_two.data_handle(), 2, dim, DistanceType::L2Expanded);
  // the captured input buffers
  auto d_q = raft::make_device_matrix<float, int64_t>(res, 1, dim);
  auto d_r = raft::make_device_vector<float, int64_t>(res, 1);
  for (int64_t neighbors : {int64_t{30}, int64_t{5000}}) {
    const auto radii = rt::kth_radii(dist, n, 2, DistanceType::L2Expanded, neighbors);
    auto load        = [&](int which) {  // query `which` into the captured buffers
      raft::copy(d_q.data_handle(), d_two.data_handle() + which * dim, dim, stream);
      raft::copy(d_r.data_handle(), radii.data() + which, 1, stream);
      raft::resource::sync_stream(res);
    };
    std::vector<std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<uint32_t>, int>>
      uncapped(2);
    for (int mode = 0; mode < 3; mode++) {
      SCOPED_TRACE(::testing::Message() << "neighbors " << neighbors << " mode " << mode);
      range_search_params sp;
      sp.max_k = mode == 0 ? 0 : 100;
      sp.select =
        mode == 2 ? cuvs::neighbors::range_select::best : cuvs::neighbors::range_select::any;
      const int64_t capacity = 2 * neighbors + 64;
      auto offs              = raft::make_device_vector<int64_t, int64_t>(res, 2);
      auto inds              = raft::make_device_vector<int64_t, int64_t>(res, capacity);
      auto dsts              = raft::make_device_vector<float, int64_t>(res, capacity);
      auto nn                = raft::make_device_scalar<int64_t>(res, 0);
      auto status            = raft::make_device_vector<range_status, int64_t>(res, 1);
      auto issue             = [&]() {
        RAFT_CUDA_TRY(cudaMemsetAsync(nn.data_handle(), 0, sizeof(int64_t), stream.get()));
        RAFT_CUDA_TRY(
          cudaMemsetAsync(inds.data_handle(), 0xff, capacity * sizeof(int64_t), stream.get()));
        RAFT_CUDA_TRY(
          cudaMemsetAsync(dsts.data_handle(), 0xff, capacity * sizeof(float), stream.get()));
        range_search(res,
                     sp,
                     index,
                     raft::make_const_mdspan(d_q.view()),
                     raft::make_const_mdspan(d_r.view()),
                     std::nullopt,
                     offs.view(),
                     inds.view(),
                     std::make_optional(dsts.view()),
                     nn.view(),
                     std::make_optional(status.view()));
      };
      auto snapshot = [&]() {
        auto o = rp::to_host(res, offs.data_handle(), 2);
        auto i = rp::to_host(res, inds.data_handle(), capacity);
        auto d = rp::to_host(res, dsts.data_handle(), capacity);
        auto s = rp::to_host(res, status.data_handle(), 1);
        std::vector<uint32_t> db(d.size());
        std::memcpy(db.data(), d.data(), d.size() * 4);
        return std::make_tuple(o, i, db, int(s[0]));
      };
      // the eager answers of both queries
      std::vector<decltype(snapshot())> eager(2);
      for (int which = 0; which < 2; which++) {
        load(which);
        issue();
        eager[which] = snapshot();
        ASSERT_GT(std::get<0>(eager[which])[1], 0) << "query " << which;
        if (mode == 0) { uncapped[which] = eager[which]; }
      }
      // a truncated `any` row holds an unspecified subset: its size, and its pairs (with their
      // distance bits) among the query's uncapped row
      auto agrees = [&](const decltype(snapshot())& got, int which) {
        if (got == eager[which]) { return true; }
        if (mode != 1 || neighbors <= sp.max_k) { return false; }
        const auto& [o, i, d, st]     = got;
        const auto& [uo, ui, ud, ust] = uncapped[which];
        if (o != std::get<0>(eager[which]) || st != std::get<3>(eager[which])) { return false; }
        for (int64_t e = o[0]; e < o[1]; e++) {
          bool found = false;
          for (int64_t f = uo[0]; f < uo[1] && !found; f++) {
            found = ui[f] == i[e] && ud[f] == d[e];
          }
          if (!found) { return false; }
        }
        return true;
      };
      load(0);
      cudaGraph_t graph;
      RAFT_CUDA_TRY(cudaStreamBeginCapture(stream.get(), cudaStreamCaptureModeThreadLocal));
      issue();
      RAFT_CUDA_TRY(cudaStreamEndCapture(stream.get(), &graph));
      cudaGraphExec_t exec;
      RAFT_CUDA_TRY(cudaGraphInstantiate(&exec, graph, 0));
      for (int which : {0, 1, 0, 1}) {
        load(which);
        RAFT_CUDA_TRY(cudaGraphLaunch(exec, stream.get()));
        EXPECT_TRUE(agrees(snapshot(), which)) << "replay of query " << which;
      }
      RAFT_CUDA_TRY(cudaGraphExecDestroy(exec));
      RAFT_CUDA_TRY(cudaGraphDestroy(graph));
    }
  }
}

}  // namespace cuvs::neighbors::ivf_rabitq
