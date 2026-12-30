/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../src/preprocessing/quantize/detail/bbq_cpu_quantize.hpp"
#include "ann_cagra.cuh"

#include <cuvs/core/dataset/bbq.hpp>
#include <cuvs/neighbors/cagra.hpp>

#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/random/rng_state.hpp>

#include <gtest/gtest.h>

#include <cuda/stream>

#include <cstdint>
#include <map>
#include <optional>
#include <sstream>
#include <tuple>
#include <utility>
#include <vector>

namespace cuvs::neighbors::cagra {

struct AnnCagraBbqInputs {
  int n_queries;
  int n_rows;
  int dim;
  int k;
  int graph_degree;
  cuvs::distance::DistanceType metric;
  /** Query-side layout; the code width follows from it. */
  cuvs::preprocessing::quantize::bbq::bbq_code_layout layout;
  /**
   * Document-side layout of a second, coarser encoding. When set, the rows are encoded into a
   * document and a query dataset, and the asymmetric NN-descent path is used.
   */
  std::optional<cuvs::preprocessing::quantize::bbq::bbq_code_layout> second_layout;
  /** Fraction of the full-precision build's recall that the BBQ build must retain. */
  double min_recall_ratio;
};

inline ::std::ostream& operator<<(::std::ostream& os, const AnnCagraBbqInputs& p)
{
  os << "{n_queries=" << p.n_queries << ", n_rows=" << p.n_rows << ", dim=" << p.dim
     << ", k=" << p.k << ", graph_degree=" << p.graph_degree << ", metric="
     << cuvs::neighbors::print_metric{static_cast<cuvs::distance::DistanceType>((int)p.metric)}
     << ", layout=" << static_cast<int>(p.layout) << ", second_layout="
     << (p.second_layout.has_value() ? static_cast<int>(*p.second_layout) : -1) << "}";
  return os;
}

class AnnCagraBbqTest : public ::testing::TestWithParam<AnnCagraBbqInputs> {
 public:
  AnnCagraBbqTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnCagraBbqInputs>::GetParam()),
      database(0, stream_),
      search_queries(0, stream_)
  {
  }

  /** Drop the graphs and reference recalls shared between the cases of this suite. */
  static void TearDownTestSuite()
  {
    bbq_builds_.clear();
    dense_graphs_.clear();
    dense_reference_recalls_.clear();
  }

 protected:
  using bbq_code_layout = cuvs::preprocessing::quantize::bbq::bbq_code_layout;
  using bbq_dataset_t   = cuvs::neighbors::device_bbq_dataset<float, int64_t>;

  /** Seed of the generator SetUp() draws the database and the queries from. */
  static constexpr uint64_t kDataSeed = 1234ULL;

  /**
   * Everything the database and default_index_params() depend on; this keys the dense graph
   * build. SetUp() draws the database first from kDataSeed, so n_queries and k do not affect
   * the database or the built graphs.
   */
  using dense_graph_key_type = std::tuple<uint64_t, int, int, int, cuvs::distance::DistanceType>;
  /** dense_graph_key_type plus (n_queries, k): everything the dense reference recall uses. */
  using dense_recall_key_type = std::tuple<dense_graph_key_type, int, int>;
  /** dense_graph_key_type plus the code layouts: everything the BBQ graph depends on. */
  using bbq_key_type =
    std::tuple<dense_graph_key_type, bbq_code_layout, std::optional<bbq_code_layout>>;

  [[nodiscard]] auto dense_graph_key() const -> dense_graph_key_type
  {
    return {kDataSeed, ps.n_rows, ps.dim, ps.graph_degree, ps.metric};
  }

  [[nodiscard]] auto dense_recall_key() const -> dense_recall_key_type
  {
    return {dense_graph_key(), ps.n_queries, ps.k};
  }

  [[nodiscard]] auto bbq_key() const -> bbq_key_type
  {
    return {dense_graph_key(), ps.layout, ps.second_layout};
  }

  /** What the single dense `cagra::build` of a graph key returned. */
  struct dense_graph_result {
    std::vector<uint32_t> graph;
    cuvs::distance::DistanceType metric;
    uint32_t graph_size;
    uint32_t graph_degree;

    [[nodiscard]] auto graph_view() const
    {
      return raft::make_host_matrix_view<const uint32_t, int64_t>(
        graph.data(), graph_size, graph_degree);
    }
  };

  /** What the single BBQ `cagra::build` of a graph key returned. */
  struct bbq_build_result {
    /** The optimized graph. Kept on the host, so every test binds its own device copy. */
    std::vector<uint32_t> graph;
    cuvs::distance::DistanceType metric;
    uint32_t graph_size;
    uint32_t graph_degree;
    int64_t dataset_rows;
    bool codes_null;

    [[nodiscard]] auto graph_view() const
    {
      return raft::make_host_matrix_view<const uint32_t, int64_t>(
        graph.data(), graph_size, graph_degree);
    }
  };

  /** The document side: the coarser second layout when set, `layout` otherwise. */
  [[nodiscard]] auto document_layout() const { return ps.second_layout.value_or(ps.layout); }

  /** Quantize the float database on the host in @p layout and upload the codes. */
  auto quantize_database(cuvs::preprocessing::quantize::bbq::bbq_code_layout layout)
    -> bbq_dataset_t
  {
    cuvs::preprocessing::quantize::bbq::detail::validate_layout_pair(ps.layout, document_layout());
    std::vector<float> host_data(static_cast<size_t>(ps.n_rows) * ps.dim);
    raft::update_host(host_data.data(), database.data(), host_data.size(), stream_);
    raft::resource::sync_stream(handle_);

    return cuvs::preprocessing::quantize::bbq::detail::quantize_to_device(
      handle_, host_data.data(), ps.n_rows, ps.dim, ps.metric, layout);
  }

  /** The query side of an asymmetric build, in `layout`; none for a symmetric one. */
  auto quantize_query_database() -> std::optional<bbq_dataset_t>
  {
    if (!ps.second_layout.has_value()) { return std::nullopt; }
    return quantize_database(ps.layout);
  }

  /** Builds from the document dataset alone, or against the query dataset when there is one. */
  auto build_bbq_index(cagra::index_params const& params,
                       bbq_dataset_t const& document,
                       std::optional<bbq_dataset_t> const& query) -> device_bbq_index<float>
  {
    std::optional<device_bbq_dataset_view<float, int64_t>> query_view;
    if (query.has_value()) { query_view = query->view(); }
    return cagra::build(handle_, params, document.view(), query_view);
  }

  [[nodiscard]] auto default_index_params() const -> cagra::index_params
  {
    cagra::index_params params;
    params.metric                    = ps.metric;
    params.graph_degree              = ps.graph_degree;
    params.intermediate_graph_degree = 2 * ps.graph_degree;
    // The BBQ path always uses nn-descent; pin the dense baseline to it as well so the two builds
    // differ only in the precision of the distances driving graph construction.
    params.graph_build_params =
      cagra::graph_build_params::nn_descent_params(params.intermediate_graph_degree, ps.metric);
    return params;
  }

  /**
   * The BBQ graph of the current graph key. Graph construction dominates this suite's run time
   * and does not depend on the test or query count, so cases with the same bbq_key() share one
   * `cagra::build`.
   *
   * It runs with `attach_dataset_on_build = false`, the path testGraphOnlyBuild() checks; the
   * graph does not depend on that flag. bbq_index() then binds the codes through the same
   * constructor the default path uses. Only a host copy of the graph is cached: the cache holds
   * no device memory, and every test builds, moves and serializes its own index.
   */
  auto bbq_build() -> bbq_build_result const&
  {
    const auto key = bbq_key();
    if (auto it = bbq_builds_.find(key); it != bbq_builds_.end()) { return it->second; }

    auto params                    = default_index_params();
    params.attach_dataset_on_build = false;

    auto document = quantize_database(document_layout());
    auto query    = quantize_query_database();
    auto index    = build_bbq_index(params, document, query);

    bbq_build_result result{std::vector<uint32_t>(index.graph().size()),
                            index.metric(),
                            index.graph_size(),
                            index.graph_degree(),
                            index.dataset().n_rows(),
                            index.dataset().data_view().codes.data_handle() == nullptr};
    raft::copy(result.graph.data(), index.graph().data_handle(), result.graph.size(), stream_);
    raft::resource::sync_stream(handle_);
    return bbq_builds_.emplace(key, std::move(result)).first->second;
  }

  /**
   * The index `cagra::build` returns by default (`attach_dataset_on_build = true`): the graph
   * of @p built bound to @p document through the same constructor the build uses for that.
   * @p document backs the view held by the index, so it must outlive it.
   */
  auto bbq_index(bbq_build_result const& built, bbq_dataset_t const& document)
    -> device_bbq_index<float>
  {
    return device_bbq_index<float>(handle_, built.metric, document.view(), built.graph_view());
  }

  /**
   * Host copy of the full-precision CAGRA graph for dense_graph_key(). Shared across code
   * layouts and query counts so the dense NN-descent build runs once per metric.
   */
  auto dense_graph(cuvs::neighbors::device_padded_dataset_view<float, int64_t> const& dataset)
    -> dense_graph_result const&
  {
    const auto key = dense_graph_key();
    if (auto it = dense_graphs_.find(key); it != dense_graphs_.end()) { return it->second; }

    auto dense_index = cagra::build(handle_, default_index_params(), dataset);
    dense_graph_result result{std::vector<uint32_t>(dense_index.graph().size()),
                              dense_index.metric(),
                              dense_index.graph_size(),
                              dense_index.graph_degree()};
    raft::copy(
      result.graph.data(), dense_index.graph().data_handle(), result.graph.size(), stream_);
    raft::resource::sync_stream(handle_);
    return dense_graphs_.emplace(key, std::move(result)).first->second;
  }

  /**
   * Recall of the full-precision CAGRA baseline for dense_recall_key(). Does not depend on the
   * code layouts, so it is searched once per (metric, n_queries, k) over dense_graph().
   */
  auto dense_reference_recall(
    cuvs::neighbors::device_padded_dataset_view<float, int64_t> const& dataset,
    std::vector<uint32_t> const& ground_truth) -> double
  {
    const auto key = dense_recall_key();
    if (auto it = dense_reference_recalls_.find(key); it != dense_reference_recalls_.end()) {
      return it->second;
    }

    auto const& built = dense_graph(dataset);
    device_padded_index<float> dense_index(handle_, built.metric, dataset, built.graph_view());
    const double recall = search_recall(dense_index, ground_truth);
    dense_reference_recalls_.emplace(key, recall);
    return recall;
  }

  /** Brute-force top-k over the current database, as the ground truth for recall. */
  auto naive_neighbours() -> std::vector<uint32_t>
  {
    size_t queries_size = static_cast<size_t>(ps.n_queries) * ps.k;
    std::vector<uint32_t> indices_naive(queries_size);
    rmm::device_uvector<float> distances_naive_dev(queries_size, stream_);
    rmm::device_uvector<uint32_t> indices_naive_dev(queries_size, stream_);
    cuvs::test_helpers::naive_knn<float, float, uint32_t>(handle_,
                                                          distances_naive_dev.data(),
                                                          indices_naive_dev.data(),
                                                          search_queries.data(),
                                                          database.data(),
                                                          ps.n_queries,
                                                          ps.n_rows,
                                                          ps.dim,
                                                          ps.k,
                                                          ps.metric);
    raft::update_host(indices_naive.data(), indices_naive_dev.data(), queries_size, stream_);
    raft::resource::sync_stream(handle_);
    return indices_naive;
  }

  /** Top-k neighbors @p index returns for the test queries. */
  template <typename IndexT>
  auto search_neighbors(IndexT const& index, cagra::search_params search_params = {})
    -> std::vector<uint32_t>
  {
    size_t queries_size = static_cast<size_t>(ps.n_queries) * ps.k;
    rmm::device_uvector<float> distances_dev(queries_size, stream_);
    rmm::device_uvector<uint32_t> indices_dev(queries_size, stream_);

    auto search_queries_view = raft::make_device_matrix_view<const float, int64_t>(
      search_queries.data(), ps.n_queries, ps.dim);
    auto indices_out_view =
      raft::make_device_matrix_view<uint32_t, int64_t>(indices_dev.data(), ps.n_queries, ps.k);
    auto dists_out_view =
      raft::make_device_matrix_view<float, int64_t>(distances_dev.data(), ps.n_queries, ps.k);

    cagra::search(
      handle_, search_params, index, search_queries_view, indices_out_view, dists_out_view);

    std::vector<uint32_t> indices_cagra(queries_size);
    raft::update_host(indices_cagra.data(), indices_dev.data(), queries_size, stream_);
    raft::resource::sync_stream(handle_);
    return indices_cagra;
  }

  template <typename IndexT>
  auto search_recall(IndexT const& index, std::vector<uint32_t> const& ground_truth) -> double
  {
    auto [recall, match_count, total_count] =
      calc_recall(ground_truth, search_neighbors(index), ps.n_queries, ps.k);
    return recall;
  }

  /**
   * The end-to-end contract: a graph built purely from quantized codes navigates the uncompressed
   * vectors nearly as well as one built from the full-precision vectors. Comparing against a dense
   * build on the same data and parameters keeps the bar independent of how much recall the search
   * configuration itself can reach.
   */
  void testSearchRecall()
  {
    // CAGRA search has no L2SqrtExpanded kernels, so this metric is only exercised by the
    // build-side tests below.
    if (ps.metric == cuvs::distance::DistanceType::L2SqrtExpanded) {
      GTEST_SKIP() << "CAGRA search does not support L2SqrtExpanded";
    }

    auto ground_truth = naive_neighbours();
    auto database_view =
      raft::make_device_matrix_view<const float, int64_t>(database.data(), ps.n_rows, ps.dim);
    cuvs::neighbors::test::padded_device_matrix_for_cagra<float> device_padded(handle_,
                                                                               database_view);

    const double reference_recall = dense_reference_recall(device_padded.view, ground_truth);

    double bbq_recall = 0.0;
    {
      auto const& built = bbq_build();
      // `document` backs the view held by the built index, so it must outlive it.
      auto document    = quantize_database(document_layout());
      auto graph_index = bbq_index(built, document);
      ASSERT_EQ(graph_index.graph_size(), static_cast<uint32_t>(ps.n_rows));

      // Rebinding the uncompressed vectors is what makes the BBQ-built graph searchable.
      auto index = cagra::update_dataset(handle_, std::move(graph_index), device_padded.view);
      bbq_recall = search_recall(index, ground_truth);
    }

    const double min_recall = ps.min_recall_ratio * reference_recall;
    RAFT_LOG_INFO(
      "CAGRA BBQ build (n_queries=%d, metric=%d, layout=%d, second_layout=%d): recall=%f, dense "
      "reference=%f, retained=%.1f%% (required >= %.1f%%)",
      ps.n_queries,
      static_cast<int>(ps.metric),
      static_cast<int>(ps.layout),
      ps.second_layout.has_value() ? static_cast<int>(*ps.second_layout) : -1,
      bbq_recall,
      reference_recall,
      100.0 * bbq_recall / reference_recall,
      100.0 * ps.min_recall_ratio);

    // A broken baseline would make the ratio check meaningless.
    ASSERT_GT(reference_recall, 0.7) << "the full-precision CAGRA baseline is unexpectedly poor";
    EXPECT_GE(bbq_recall, min_recall)
      << "recall " << bbq_recall << " retains only " << 100.0 * bbq_recall / reference_recall
      << "% of the full-precision build's " << reference_recall;
  }

  /** The optimized graph has the requested shape and refers only to existing rows. */
  void testGraphShape()
  {
    auto const& built = bbq_build();
    auto document     = quantize_database(document_layout());
    auto index        = bbq_index(built, document);

    ASSERT_EQ(index.graph_size(), static_cast<uint32_t>(ps.n_rows));
    ASSERT_EQ(index.graph_degree(), static_cast<uint32_t>(ps.graph_degree));
    // The BBQ dataset view is attached by default, so the index reports the quantized shape.
    ASSERT_EQ(index.size(), static_cast<uint32_t>(ps.n_rows));
    ASSERT_EQ(index.dim(), static_cast<uint32_t>(ps.dim));

    auto graph_host = raft::make_host_matrix<uint32_t, int64_t>(ps.n_rows, ps.graph_degree);
    raft::copy(graph_host.data_handle(), index.graph().data_handle(), graph_host.size(), stream_);
    raft::resource::sync_stream(handle_);

    for (int64_t i = 0; i < ps.n_rows; i++) {
      for (int64_t j = 0; j < ps.graph_degree; j++) {
        ASSERT_LT(graph_host(i, j), static_cast<uint32_t>(ps.n_rows))
          << "graph node " << i << " has an out-of-range neighbor at position " << j;
      }
    }
  }

  /**
   * A BBQ index file holds the graph alone: the codes and their quantizer live outside the
   * index, so the restored graph only becomes searchable once a dataset is reattached, and then
   * it answers exactly as the original did.
   */
  void testSerializeRoundTrip()
  {
    if (ps.metric == cuvs::distance::DistanceType::L2SqrtExpanded) {
      GTEST_SKIP() << "CAGRA search does not support L2SqrtExpanded";
    }

    auto database_view =
      raft::make_device_matrix_view<const float, int64_t>(database.data(), ps.n_rows, ps.dim);
    cuvs::neighbors::test::padded_device_matrix_for_cagra<float> device_padded(handle_,
                                                                               database_view);

    auto const& built = bbq_build();
    auto document     = quantize_database(document_layout());
    auto graph_index  = bbq_index(built, document);

    std::stringstream stored;
    cagra::serialize(handle_, stored, graph_index);

    device_bbq_index<float> restored{handle_};
    cagra::deserialize(handle_, stored, &restored);

    ASSERT_EQ(restored.size(), graph_index.size());
    ASSERT_EQ(restored.graph_size(), graph_index.graph_size());
    ASSERT_EQ(restored.graph_degree(), graph_index.graph_degree());
    EXPECT_EQ(restored.metric(), graph_index.metric());
    EXPECT_EQ(restored.dataset().n_rows(), 0);
    EXPECT_EQ(restored.dataset().data_view().codes.data_handle(), nullptr);

    auto original   = cagra::update_dataset(handle_, std::move(graph_index), device_padded.view);
    auto reattached = cagra::update_dataset(handle_, std::move(restored), device_padded.view);
    // Use single-CTA kernel to check for exact search results.
    cagra::search_params search_params;
    search_params.algo = cagra::search_algo::SINGLE_CTA;
    EXPECT_EQ(search_neighbors(reattached, search_params),
              search_neighbors(original, search_params));
  }

  /** `attach_dataset_on_build = false` yields a graph without any dataset binding. */
  void testGraphOnlyBuild()
  {
    // bbq_build() is that build; check what it returned.
    auto const& built = bbq_build();

    ASSERT_EQ(built.graph_size, static_cast<uint32_t>(ps.n_rows));
    ASSERT_EQ(built.graph_degree, static_cast<uint32_t>(ps.graph_degree));
    EXPECT_EQ(built.dataset_rows, 0);
    EXPECT_TRUE(built.codes_null);
  }

  /** Only NN-descent graph construction and the four BBQ metrics are accepted. */
  void testUnsupportedParams()
  {
    auto document = quantize_database(document_layout());
    auto query    = quantize_query_database();

    auto ivf_pq_params               = default_index_params();
    ivf_pq_params.graph_build_params = cagra::graph_build_params::ivf_pq_params(
      raft::matrix_extent<int64_t>(ps.n_rows, ps.dim), ps.metric);
    EXPECT_THROW(build_bbq_index(ivf_pq_params, document, query), raft::exception);

    auto iterative_params               = default_index_params();
    iterative_params.graph_build_params = cagra::graph_build_params::iterative_search_params();
    EXPECT_THROW(build_bbq_index(iterative_params, document, query), raft::exception);

    auto l1_params   = default_index_params();
    l1_params.metric = cuvs::distance::DistanceType::L1;
    EXPECT_THROW(build_bbq_index(l1_params, document, query), raft::exception);
  }

  void SetUp() override
  {
    // nn-descent rejects packed_4b below sm_75.
    if (ps.layout == cuvs::preprocessing::quantize::bbq::bbq_code_layout::packed_4b &&
        cuvs::neighbors::device_compute_capability() < 75) {
      GTEST_SKIP() << "packed_4b requires int4 tensor cores (compute capability 7.5 or newer)";
    }
    database.resize(static_cast<size_t>(ps.n_rows) * ps.dim, stream_);
    search_queries.resize(static_cast<size_t>(ps.n_queries) * ps.dim, stream_);
    raft::random::RngState r(kDataSeed);
    InitDataset(handle_, database.data(), ps.n_rows, ps.dim, ps.metric, r);
    InitDataset(handle_, search_queries.data(), ps.n_queries, ps.dim, ps.metric, r);
    raft::resource::sync_stream(handle_);
  }

  void TearDown() override
  {
    raft::resource::sync_stream(handle_);
    database.resize(0, stream_);
    search_queries.resize(0, stream_);
  }

 private:
  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnCagraBbqInputs ps;
  rmm::device_uvector<float> database;
  rmm::device_uvector<float> search_queries;

  // Shared between the cases of this suite and cleared in TearDownTestSuite(). Host memory
  // only: one graph_size x graph_degree graph per unique graph key (~0.5 MiB each here) and
  // one recall per dense_recall_key(). gtest runs all parameter sets of one TEST_P before
  // the next TEST_P, so a single-entry cache would never hit.
  static inline std::map<bbq_key_type, bbq_build_result> bbq_builds_{};
  static inline std::map<dense_graph_key_type, dense_graph_result> dense_graphs_{};
  static inline std::map<dense_recall_key_type, double> dense_reference_recalls_{};
};

/**
 * Search runs on exact distances, so recall mostly reflects how well a graph built from `bits`-wide
 * codes navigates. Quality degrades gracefully as the codes get coarser, so the fraction of the
 * full-precision build's recall that must be retained is looser for the narrow codes.
 */
inline const std::vector<AnnCagraBbqInputs> bbq_inputs = [] {
  using cuvs::preprocessing::quantize::bbq::bbq_code_layout;
  using opt_layout = std::optional<bbq_code_layout>;
  const std::vector<std::tuple<bbq_code_layout, opt_layout, double>> code_specs{
    {bbq_code_layout::packed_1b, opt_layout{}, 0.85},
    {bbq_code_layout::transposed_2b, opt_layout{}, 0.92},
    {bbq_code_layout::transposed_2b, opt_layout{bbq_code_layout::packed_1b}, 0.92},
    {bbq_code_layout::packed_4b, opt_layout{}, 0.95},
    {bbq_code_layout::packed_4b, opt_layout{bbq_code_layout::packed_1b}, 0.90},
    {bbq_code_layout::transposed_4b, opt_layout{bbq_code_layout::packed_1b}, 0.90},
    {bbq_code_layout::transposed_4b, opt_layout{bbq_code_layout::transposed_2b}, 0.88},
    {bbq_code_layout::packed_7b, opt_layout{}, 0.95},
    {bbq_code_layout::packed_8b, opt_layout{}, 0.95}};

  // Many queries: AUTO selects the single-CTA search on every GPU (the query count exceeds twice
  // the SM count), which gives a stable recall. Fewer queries: AUTO selects the multi-CTA search
  // and the recall is measured over fewer neighbors, so the bounds are relaxed.
  constexpr double small_query_slack = 0.04;
  const std::vector<std::pair<int, double>> query_sets{{500, 0.0}, {100, small_query_slack}};

  std::vector<AnnCagraBbqInputs> out;
  for (const auto& [n_queries, slack] : query_sets) {
    for (const auto& [layout, second_layout, min_recall_ratio] : code_specs) {
      const auto batch = raft::util::itertools::product<AnnCagraBbqInputs>(
        {n_queries},
        {4000},  // n_rows
        {128},   // dim
        {10},    // k
        {32},    // graph_degree
        {cuvs::distance::DistanceType::L2Expanded,
         // cuvs::distance::DistanceType::L2SqrtExpanded,
         cuvs::distance::DistanceType::InnerProduct,
         cuvs::distance::DistanceType::CosineExpanded},
        {layout},
        {second_layout},
        {min_recall_ratio - slack});
      out.insert(out.end(), batch.begin(), batch.end());
    }
  }
  return out;
}();

}  // namespace cuvs::neighbors::cagra
