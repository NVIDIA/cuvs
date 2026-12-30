/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../cuvs_test_helpers.hpp"
#include "../test_utils.cuh"
#include "ann_utils.cuh"
#include <cuda/stream>
#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_rabitq.hpp>
#include <raft/util/integer_utils.hpp>

#include <memory>
#include <optional>

namespace cuvs::neighbors::ivf_rabitq {

struct ivf_rabitq_inputs {
  uint32_t num_db_vecs             = 4096;
  uint32_t num_queries             = 1024;
  uint32_t dim                     = 64;
  uint32_t k                       = 10;
  std::optional<double> min_recall = std::nullopt;

  cuvs::neighbors::ivf_rabitq::index_params index_params;
  cuvs::neighbors::ivf_rabitq::search_params search_params;

  // Set some default parameters for tests
  ivf_rabitq_inputs() { index_params.n_lists = max(32u, min(1024u, num_db_vecs / 128u)); }
};

inline auto operator<<(std::ostream& os, const ivf_rabitq::search_mode& p) -> std::ostream&
{
  switch (p) {
    case ivf_rabitq::search_mode::LUT16: os << "search_mode::LUT16"; break;
    case ivf_rabitq::search_mode::LUT32: os << "search_mode::LUT32"; break;
    case ivf_rabitq::search_mode::QUANT4: os << "search_mode::QUANT4"; break;
    case ivf_rabitq::search_mode::QUANT8: os << "search_mode::QUANT8"; break;
    default: RAFT_FAIL("unreachable code");
  }
  return os;
}

inline auto operator<<(std::ostream& os, const ivf_rabitq_inputs& p) -> std::ostream&
{
  ivf_rabitq_inputs dflt;
  bool need_comma = false;
#define PRINT_DIFF_V(spec, val)       \
  do {                                \
    if (dflt spec != p spec) {        \
      if (need_comma) { os << ", "; } \
      os << #spec << " = " << val;    \
      need_comma = true;              \
    }                                 \
  } while (0)
#define PRINT_DIFF(spec) PRINT_DIFF_V(spec, p spec)

  os << "ivf_rabitq_inputs {";
  PRINT_DIFF(.num_db_vecs);
  PRINT_DIFF(.num_queries);
  PRINT_DIFF(.dim);
  PRINT_DIFF(.k);
  PRINT_DIFF_V(.min_recall, p.min_recall.value_or(0));
  PRINT_DIFF(.index_params.n_lists);
  PRINT_DIFF(.index_params.bits_per_dim);
  PRINT_DIFF(.index_params.kmeans_n_iters);
  PRINT_DIFF(.index_params.fast_quantize_flag);
  PRINT_DIFF(.search_params.n_probes);
  PRINT_DIFF(.search_params.mode);
  os << "}";
  return os;
}

template <typename EvalT, typename DataT, typename IdxT>
class ivf_rabitq_test : public ::testing::TestWithParam<ivf_rabitq_inputs> {
 public:
  enum class build_variant {
    device,
    host,
    device_serialize,
    host_serialize,
    forced_streaming,
  };

  ivf_rabitq_test()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<ivf_rabitq_inputs>::GetParam())
  {
  }

  void ensure_host_database()
  {
    if (!data_->h_database.empty()) { return; }
    const size_t n_elems = size_t{ps.num_db_vecs} * size_t{ps.dim};
    data_->h_database.resize(n_elems);
    auto data_stream = raft::resource::get_cuda_stream(data_->res);
    raft::copy(data_->h_database.data(), data_->database.data(), n_elems, data_stream);
    raft::resource::sync_stream(data_->res);
  }

  void load_or_create_data()
  {
    const data_key key{ps.num_db_vecs, ps.num_queries, ps.dim, ps.k, ps.index_params.metric};
    auto it = std::find_if(
      data_cache().begin(), data_cache().end(), [&key](const auto& e) { return e->key == key; });
    if (it != data_cache().end()) {
      auto entry = *it;
      data_cache().erase(it);
      data_cache().push_back(entry);
      data_ = std::move(entry);
      return;
    }

    const size_t db_elems     = size_t{ps.num_db_vecs} * size_t{ps.dim};
    const size_t q_elems      = size_t{ps.num_queries} * size_t{ps.dim};
    const size_t queries_size = size_t{ps.num_queries} * size_t{ps.k};

    auto entry       = std::make_shared<cached_data>(key);
    auto data_stream = raft::resource::get_cuda_stream(entry->res);
    entry->database.resize(db_elems, data_stream);
    entry->search_queries.resize(q_elems, data_stream);

    raft::random::RngState r(1234ULL);
    if constexpr (std::is_same<DataT, float>{}) {
      cuvs::test_helpers::uniform(
        entry->res, r, entry->database.data(), db_elems, DataT(0.1), DataT(2.0));
      cuvs::test_helpers::uniform(
        entry->res, r, entry->search_queries.data(), q_elems, DataT(0.1), DataT(2.0));
    } else {
      cuvs::test_helpers::uniform_int(
        entry->res, r, entry->database.data(), db_elems, DataT(1), DataT(20));
      cuvs::test_helpers::uniform_int(
        entry->res, r, entry->search_queries.data(), q_elems, DataT(1), DataT(20));
    }

    rmm::device_uvector<EvalT> distances_naive_dev(queries_size, data_stream);
    rmm::device_uvector<IdxT> indices_naive_dev(queries_size, data_stream);
    const auto metric    = static_cast<cuvs::distance::DistanceType>((int)ps.index_params.metric);
    const bool bf_metric = metric == cuvs::distance::DistanceType::L2Expanded ||
                           metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                           metric == cuvs::distance::DistanceType::InnerProduct ||
                           metric == cuvs::distance::DistanceType::CosineExpanded;
    if constexpr (std::is_same_v<DataT, float> && std::is_same_v<EvalT, float> &&
                  std::is_same_v<IdxT, int64_t>) {
      if (bf_metric) {
        cuvs::neighbors::brute_force::index_params bf_ip;
        bf_ip.metric    = metric;
        auto bf_db_view = raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
          entry->database.data(),
          static_cast<int64_t>(ps.num_db_vecs),
          static_cast<int64_t>(ps.dim));
        auto bf_index = cuvs::neighbors::brute_force::build(entry->res, bf_ip, bf_db_view);
        cuvs::neighbors::brute_force::search_params bf_sp;
        auto bf_q_view = raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
          entry->search_queries.data(),
          static_cast<int64_t>(ps.num_queries),
          static_cast<int64_t>(ps.dim));
        auto bf_idx_view = raft::make_device_matrix_view<int64_t, int64_t, raft::row_major>(
          indices_naive_dev.data(),
          static_cast<int64_t>(ps.num_queries),
          static_cast<int64_t>(ps.k));
        auto bf_dist_view = raft::make_device_matrix_view<float, int64_t, raft::row_major>(
          distances_naive_dev.data(),
          static_cast<int64_t>(ps.num_queries),
          static_cast<int64_t>(ps.k));
        cuvs::neighbors::brute_force::search(
          entry->res, bf_sp, bf_index, bf_q_view, bf_idx_view, bf_dist_view);
      } else {
        cuvs::test_helpers::naive_knn<EvalT, DataT, IdxT>(entry->res,
                                                          distances_naive_dev.data(),
                                                          indices_naive_dev.data(),
                                                          entry->search_queries.data(),
                                                          entry->database.data(),
                                                          ps.num_queries,
                                                          ps.num_db_vecs,
                                                          ps.dim,
                                                          ps.k,
                                                          metric);
      }
    } else {
      cuvs::test_helpers::naive_knn<EvalT, DataT, IdxT>(entry->res,
                                                        distances_naive_dev.data(),
                                                        indices_naive_dev.data(),
                                                        entry->search_queries.data(),
                                                        entry->database.data(),
                                                        ps.num_queries,
                                                        ps.num_db_vecs,
                                                        ps.dim,
                                                        ps.k,
                                                        metric);
    }

    entry->distances_ref.resize(queries_size);
    raft::update_host(
      entry->distances_ref.data(), distances_naive_dev.data(), queries_size, data_stream);
    entry->indices_ref.resize(queries_size);
    raft::update_host(
      entry->indices_ref.data(), indices_naive_dev.data(), queries_size, data_stream);
    raft::resource::sync_stream(entry->res);

    entry->device_bytes = (db_elems + q_elems) * sizeof(DataT);
    if (entry->device_bytes <= kDataCacheBytes) {
      size_t cached_bytes = entry->device_bytes;
      for (const auto& e : data_cache()) {
        cached_bytes += e->device_bytes;
      }
      while (cached_bytes > kDataCacheBytes && !data_cache().empty()) {
        cached_bytes -= data_cache().front()->device_bytes;
        data_cache().erase(data_cache().begin());
      }
      data_cache().push_back(entry);
    }
    data_ = std::move(entry);
  }

  auto build_only(raft::resources const& res)
  {
    auto ipams = ps.index_params;

    auto database_view = raft::make_device_matrix_view<const DataT, IdxT>(
      data_->database.data(), ps.num_db_vecs, ps.dim);
    return cuvs::neighbors::ivf_rabitq::build(res, ipams, database_view);
  }

  auto build_only_host_input(raft::resources const& res)
  {
    auto ipams = ps.index_params;
    ensure_host_database();
    auto database_view = raft::make_host_matrix_view<const DataT, IdxT>(
      data_->h_database.data(), ps.num_db_vecs, ps.dim);
    return cuvs::neighbors::ivf_rabitq::build(res, ipams, database_view);
  }

  auto build_serialize(raft::resources const& res)
  {
    tmp_index_file index_file;
    auto idx_to_serialize = build_only(res);
    cuvs::neighbors::ivf_rabitq::serialize(res, index_file.filename, idx_to_serialize);
    cuvs::neighbors::ivf_rabitq::index<IdxT> deserialized_index(res);
    cuvs::neighbors::ivf_rabitq::deserialize(res, index_file.filename, &deserialized_index);
    return deserialized_index;
  }

  auto build_host_input_serialize(raft::resources const& res)
  {
    tmp_index_file index_file;
    auto idx_to_serialize = build_only_host_input(res);
    cuvs::neighbors::ivf_rabitq::serialize(res, index_file.filename, idx_to_serialize);
    cuvs::neighbors::ivf_rabitq::index<IdxT> deserialized_index(res);
    cuvs::neighbors::ivf_rabitq::deserialize(res, index_file.filename, &deserialized_index);
    return deserialized_index;
  }

  auto build_with_forced_streaming(raft::resources const& res)
  {
    auto ipams = ps.index_params;
    // Force streaming construction even if dataset fits in GPU memory
    ipams.force_streaming = true;
    // Use batch size that ensures at least 2-3 batches for typical test sizes
    // but scales reasonably for larger datasets
    ipams.streaming_batch_size = std::max(size_t{1000}, size_t{ps.num_db_vecs / 3});

    ensure_host_database();
    auto database_view = raft::make_host_matrix_view<const DataT, IdxT>(
      data_->h_database.data(), ps.num_db_vecs, ps.dim);
    return cuvs::neighbors::ivf_rabitq::build(res, ipams, database_view);
  }

  template <typename BuildIndex>
  void run_cached(build_variant variant, BuildIndex build_index)
  {
    const index_key key{variant,
                        ps.num_db_vecs,
                        ps.dim,
                        ps.index_params.n_lists,
                        ps.index_params.bits_per_dim,
                        ps.index_params.kmeans_n_iters,
                        ps.index_params.fast_quantize_flag,
                        ps.index_params.metric};
    std::shared_ptr<cached_index> entry;
    auto it = std::find_if(
      index_cache().begin(), index_cache().end(), [&key](const auto& e) { return e->key == key; });
    if (it != index_cache().end()) {
      entry = *it;
      index_cache().erase(it);
      index_cache().push_back(entry);
    } else {
      entry = std::make_shared<cached_index>(key);
      entry->idx.emplace(build_index(entry->res));
      raft::resource::sync_stream(entry->res);
      const size_t padded_dim = raft::round_up_safe<size_t>(ps.dim, size_t{64});
      entry->device_bytes =
        padded_dim * padded_dim * sizeof(float) +
        size_t{ps.num_db_vecs} * (padded_dim * ps.index_params.bits_per_dim / 8 + sizeof(IdxT));
      if (entry->device_bytes <= kIndexCacheBytes) {
        size_t cached_bytes = entry->device_bytes;
        for (const auto& e : index_cache()) {
          cached_bytes += e->device_bytes;
        }
        while (cached_bytes > kIndexCacheBytes && !index_cache().empty()) {
          cached_bytes -= index_cache().front()->device_bytes;
          index_cache().erase(index_cache().begin());
        }
        index_cache().push_back(entry);
      }
    }
    search_and_eval(*entry->idx);
  }

  void search_and_eval(index<IdxT>& idx)
  {
    double compression_ratio = sizeof(DataT) * 8 / ps.index_params.bits_per_dim;

    size_t queries_size = size_t{ps.num_queries} * size_t{ps.k};
    std::vector<IdxT> indices_ivf_rabitq(queries_size);
    std::vector<EvalT> distances_ivf_rabitq(queries_size);

    rmm::device_uvector<EvalT> distances_ivf_rabitq_dev(queries_size, stream_);
    rmm::device_uvector<IdxT> indices_ivf_rabitq_dev(queries_size, stream_);

    auto query_view = raft::make_device_matrix_view<DataT, uint32_t>(
      data_->search_queries.data(), ps.num_queries, ps.dim);
    auto inds_view = raft::make_device_matrix_view<IdxT, uint32_t>(
      indices_ivf_rabitq_dev.data(), ps.num_queries, ps.k);
    auto dists_view = raft::make_device_matrix_view<EvalT, uint32_t>(
      distances_ivf_rabitq_dev.data(), ps.num_queries, ps.k);

    cuvs::neighbors::ivf_rabitq::search(
      handle_, ps.search_params, idx, query_view, inds_view, dists_view);

    raft::update_host(
      distances_ivf_rabitq.data(), distances_ivf_rabitq_dev.data(), queries_size, stream_);
    raft::update_host(
      indices_ivf_rabitq.data(), indices_ivf_rabitq_dev.data(), queries_size, stream_);
    raft::resource::sync_stream(handle_);

    // A very conservative lower bound on recall
    double min_recall = 0.5;
    // Use explicit per-test min recall value if provided.
    min_recall = ps.min_recall.value_or(min_recall);

    ASSERT_TRUE(cuvs::neighbors::eval_neighbours(data_->indices_ref,
                                                 indices_ivf_rabitq,
                                                 data_->distances_ref,
                                                 distances_ivf_rabitq,
                                                 ps.num_queries,
                                                 ps.k,
                                                 0.0001 * compression_ratio,
                                                 min_recall))
      << ps;
  }

  void SetUp() override  // NOLINT
  {
    load_or_create_data();
  }

  void TearDown() override  // NOLINT
  {
    cudaGetLastError();
    raft::resource::sync_stream(handle_);
    data_.reset();
  }

  static void TearDownTestSuite()
  {
    index_cache().clear();
    data_cache().clear();
  }

 private:
  struct data_key {
    uint32_t num_db_vecs;
    uint32_t num_queries;
    uint32_t dim;
    uint32_t k;
    cuvs::distance::DistanceType metric;

    bool operator==(const data_key&) const = default;
  };

  struct cached_data {
    data_key key;
    raft::resources res;
    rmm::device_uvector<DataT> database;
    rmm::device_uvector<DataT> search_queries;
    std::vector<DataT> h_database;
    std::vector<IdxT> indices_ref;
    std::vector<EvalT> distances_ref;
    size_t device_bytes = 0;

    explicit cached_data(const data_key& k)
      : key(k),
        database(0, raft::resource::get_cuda_stream(res)),
        search_queries(0, raft::resource::get_cuda_stream(res))
    {
    }
  };

  struct index_key {
    build_variant variant;
    uint32_t num_db_vecs;
    uint32_t dim;
    uint32_t n_lists;
    uint32_t bits_per_dim;
    uint32_t kmeans_n_iters;
    bool fast_quantize_flag;
    cuvs::distance::DistanceType metric;

    bool operator==(const index_key&) const = default;
  };

  struct cached_index {
    index_key key;
    /** Must be declared before idx so IVFGPU::handle_ stays valid while cached. */
    raft::resources res;
    std::optional<cuvs::neighbors::ivf_rabitq::index<IdxT>> idx;
    size_t device_bytes = 0;

    explicit cached_index(const index_key& k) : key(k) {}
  };

  static constexpr size_t kDataCacheBytes  = size_t{128} << 20;
  static constexpr size_t kIndexCacheBytes = size_t{64} << 20;
  static std::vector<std::shared_ptr<cached_data>>& data_cache()
  {
    static std::vector<std::shared_ptr<cached_data>> cache;
    return cache;
  }
  static std::vector<std::shared_ptr<cached_index>>& index_cache()
  {
    static std::vector<std::shared_ptr<cached_index>> cache;
    return cache;
  }

  raft::resources handle_;
  cuda::stream_ref stream_;
  ivf_rabitq_inputs ps;                // NOLINT
  std::shared_ptr<cached_data> data_;  // NOLINT
};

/* Test cases */
using test_cases_t = std::vector<ivf_rabitq_inputs>;

// concatenate parameter sets for different type
template <typename T>
auto operator+(const std::vector<T>& a, const std::vector<T>& b) -> std::vector<T>
{
  std::vector<T> res = a;
  res.insert(res.end(), b.begin(), b.end());
  return res;
}

inline auto defaults() -> test_cases_t { return {ivf_rabitq_inputs{}}; }

template <typename B, typename A, typename F>
auto map(const std::vector<A>& xs, F f) -> std::vector<B>
{
  std::vector<B> ys(xs.size());
  std::transform(xs.begin(), xs.end(), ys.begin(), f);
  return ys;
}

inline auto with_dims(const std::vector<uint32_t>& dims) -> test_cases_t
{
  return map<ivf_rabitq_inputs>(dims, [](uint32_t d) {
    ivf_rabitq_inputs x;
    x.dim = d;
    return x;
  });
}

inline auto small_dims() -> test_cases_t { return with_dims({1, 2, 3, 4, 5, 6, 7, 8}); }

inline auto big_dims() -> test_cases_t
{
  return with_dims({512, 513, 1023, 1024, 1025, 2048, 2049, 2050});
}

inline auto var_n_probes() -> test_cases_t
{
  ivf_rabitq_inputs dflt;
  std::vector<uint32_t> xs;
  for (auto x = dflt.index_params.n_lists; x >= 1; x /= 2) {
    xs.push_back(x);
  }
  return map<ivf_rabitq_inputs>(xs, [](uint32_t n_probes) {
    ivf_rabitq_inputs x;
    x.search_params.n_probes = n_probes;
    // reduce `min_recall` for low `n_probes`
    if (n_probes <= 5) { x.min_recall = 0.08 * n_probes; }
    return x;
  });
}

inline auto var_k() -> test_cases_t
{
  return map<ivf_rabitq_inputs, uint32_t>({1, 5, 10, 32, 64, 16384}, [](uint32_t k) {
    ivf_rabitq_inputs x;
    x.k           = k;
    x.num_db_vecs = max(x.num_db_vecs, k * 2);
    if (k > 64) x.num_queries = 64;  // reduce runtime of large-k tests
    return x;
  });
}

inline auto var_bits_per_dim() -> test_cases_t
{
  ivf_rabitq_inputs dflt;
  std::vector<uint32_t> xs;
  for (auto x = 1; x <= 9; ++x) {
    xs.push_back(x);
  }
  return map<ivf_rabitq_inputs>(xs, [](uint32_t bits_per_dim) {
    ivf_rabitq_inputs x;
    x.index_params.bits_per_dim = bits_per_dim;
    if (bits_per_dim == 1) { x.min_recall = 0.3; }
    return x;
  });
}

inline auto var_search_mode() -> test_cases_t
{
  ivf_rabitq_inputs dflt;
  std::vector<cuvs::neighbors::ivf_rabitq::search_mode> xs{ivf_rabitq::search_mode::LUT16,
                                                           ivf_rabitq::search_mode::LUT32,
                                                           ivf_rabitq::search_mode::QUANT4,
                                                           ivf_rabitq::search_mode::QUANT8};

  return map<ivf_rabitq_inputs>(xs, [](cuvs::neighbors::ivf_rabitq::search_mode mode) {
    ivf_rabitq_inputs x;
    x.search_params.mode = mode;
    return x;
  });
}

inline auto var_search_mode_1_bit() -> test_cases_t
{
  ivf_rabitq_inputs dflt;
  std::vector<cuvs::neighbors::ivf_rabitq::search_mode> xs{ivf_rabitq::search_mode::LUT16,
                                                           ivf_rabitq::search_mode::LUT32,
                                                           ivf_rabitq::search_mode::QUANT4,
                                                           ivf_rabitq::search_mode::QUANT8};

  return map<ivf_rabitq_inputs>(xs, [](cuvs::neighbors::ivf_rabitq::search_mode mode) {
    ivf_rabitq_inputs x;
    x.search_params.mode        = mode;
    x.index_params.bits_per_dim = 1;
    x.min_recall                = 0.3;
    return x;
  });
}

/* Test instantiations */

#define TEST_BUILD_SEARCH(type)                                                             \
  TEST_P(type, build_search) /* NOLINT */                                                   \
  {                                                                                         \
    this->run_cached(type::build_variant::device,                                           \
                     [this](raft::resources const& res) { return this->build_only(res); }); \
  }

#define TEST_BUILD_HOST_INPUT_SEARCH(type)                                           \
  TEST_P(type, build_host_input_search) /* NOLINT */                                 \
  {                                                                                  \
    this->run_cached(type::build_variant::host, [this](raft::resources const& res) { \
      return this->build_only_host_input(res);                                       \
    });                                                                              \
  }

#define TEST_BUILD_SERIALIZE_SEARCH(type)                                                        \
  TEST_P(type, build_serialize_search) /* NOLINT */                                              \
  {                                                                                              \
    this->run_cached(type::build_variant::device_serialize,                                      \
                     [this](raft::resources const& res) { return this->build_serialize(res); }); \
  }

#define TEST_BUILD_HOST_INPUT_SERIALIZE_SEARCH(type)                                           \
  TEST_P(type, build_host_input_serialize_search) /* NOLINT */                                 \
  {                                                                                            \
    this->run_cached(type::build_variant::host_serialize, [this](raft::resources const& res) { \
      return this->build_host_input_serialize(res);                                            \
    });                                                                                        \
  }

#define TEST_BUILD_FORCED_STREAMING(type)                                                        \
  TEST_P(type, build_forced_streaming) /* NOLINT */                                              \
  {                                                                                              \
    this->run_cached(type::build_variant::forced_streaming, [this](raft::resources const& res) { \
      return this->build_with_forced_streaming(res);                                             \
    });                                                                                          \
  }

#define INSTANTIATE(type, vals) \
  INSTANTIATE_TEST_SUITE_P(IvfRabitq, type, ::testing::ValuesIn(vals)); /* NOLINT */

/* Empty lists */

enum class dataset_input { device, host, host_streaming };

struct ivf_rabitq_empty_lists_inputs {
  uint32_t dim;
  dataset_input input;
};

inline auto operator<<(std::ostream& os, const ivf_rabitq_empty_lists_inputs& p) -> std::ostream&
{
  const char* input = p.input == dataset_input::device ? "device"
                      : p.input == dataset_input::host ? "host"
                                                       : "host_streaming";
  return os << "ivf_rabitq_empty_lists_inputs {.dim = " << p.dim << ", .input = " << input << "}";
}

/**
 * The dataset has fewer distinct rows than there are lists. Identical rows are always assigned to
 * the same list, so k-means is guaranteed to leave some lists empty. The index must still build
 * from device and host input, and search must still find the nearest rows.
 */
class ivf_rabitq_empty_lists_test : public ::testing::TestWithParam<ivf_rabitq_empty_lists_inputs> {
 protected:
  void run()
  {
    constexpr int64_t kRows     = 4096;
    constexpr int64_t kDistinct = 8;
    constexpr int64_t kQueries  = 2 * kDistinct;
    constexpr int64_t kK        = 10;
    constexpr uint32_t kLists   = 32;
    constexpr float kSpacing    = 0.25f;
    constexpr float kOffset     = 0.1f;

    auto ps     = GetParam();
    auto dim    = static_cast<int64_t>(ps.dim);
    auto stream = raft::resource::get_cuda_stream(handle_);

    // Row i is the point kSpacing * (i % kDistinct) on the diagonal. Query q is offset from the
    // distinct row q % kDistinct by +-kOffset in every dimension, so that row is its unique nearest
    // distinct row at squared L2 distance kOffset^2 * dim.
    auto h_dataset = raft::make_host_matrix<float, int64_t>(kRows, dim);
    for (int64_t i = 0; i < kRows; i++) {
      for (int64_t j = 0; j < dim; j++) {
        h_dataset(i, j) = kSpacing * static_cast<float>(i % kDistinct);
      }
    }
    auto h_queries = raft::make_host_matrix<float, int64_t>(kQueries, dim);
    for (int64_t i = 0; i < kQueries; i++) {
      for (int64_t j = 0; j < dim; j++) {
        h_queries(i, j) =
          kSpacing * static_cast<float>(i % kDistinct) + (i < kDistinct ? kOffset : -kOffset);
      }
    }
    auto d_dataset = raft::make_device_matrix<float, int64_t>(handle_, kRows, dim);
    auto d_queries = raft::make_device_matrix<float, int64_t>(handle_, kQueries, dim);
    raft::copy(d_dataset.data_handle(), h_dataset.data_handle(), h_dataset.size(), stream);
    raft::copy(d_queries.data_handle(), h_queries.data_handle(), h_queries.size(), stream);

    index_params ipams;
    ipams.n_lists = kLists;
    if (ps.input == dataset_input::host_streaming) {
      ipams.force_streaming      = true;
      ipams.streaming_batch_size = kRows;
    }
    auto idx = ps.input == dataset_input::device
                 ? build(handle_, ipams, raft::make_const_mdspan(d_dataset.view()))
                 : build(handle_, ipams, raft::make_const_mdspan(h_dataset.view()));

    // Probe every list, because an empty list's centroid can be closer to a query than the
    // centroid of the list that holds its neighbors.
    search_params sparams;
    sparams.n_probes = kLists;
    auto neighbors   = raft::make_device_matrix<int64_t, int64_t>(handle_, kQueries, kK);
    auto distances   = raft::make_device_matrix<float, int64_t>(handle_, kQueries, kK);
    search(handle_,
           sparams,
           idx,
           raft::make_const_mdspan(d_queries.view()),
           neighbors.view(),
           distances.view());

    std::vector<int64_t> h_neighbors(kQueries * kK);
    std::vector<float> h_distances(kQueries * kK);
    raft::copy(h_neighbors.data(), neighbors.data_handle(), h_neighbors.size(), stream);
    raft::copy(h_distances.data(), distances.data_handle(), h_distances.size(), stream);
    raft::resource::sync_stream(handle_);

    // Every row has kRows / kDistinct > kK copies, so all kK neighbors are copies of the nearest
    // distinct row. The next nearest distinct row is (kSpacing - kOffset)^2 * dim away.
    const float expected_dist = kOffset * kOffset * static_cast<float>(dim);
    for (int64_t q = 0; q < kQueries; q++) {
      for (int64_t j = 0; j < kK; j++) {
        auto neighbor = h_neighbors[q * kK + j];
        auto dist     = h_distances[q * kK + j];
        ASSERT_TRUE(neighbor >= 0 && neighbor < kRows)
          << ps << ": query " << q << ", neighbor " << j << " = " << neighbor;
        ASSERT_EQ(neighbor % kDistinct, q % kDistinct)
          << ps << ": query " << q << ", neighbor " << j << " = " << neighbor;
        ASSERT_NEAR(dist, expected_dist, 0.1f * expected_dist)
          << ps << ": query " << q << ", neighbor " << j << " = " << neighbor;
      }
    }
  }

  raft::resources handle_;
};

inline auto empty_lists_inputs() -> std::vector<ivf_rabitq_empty_lists_inputs>
{
  std::vector<ivf_rabitq_empty_lists_inputs> xs;
  for (uint32_t dim : {1, 2, 7, 64, 100}) {
    for (auto input : {dataset_input::device, dataset_input::host, dataset_input::host_streaming}) {
      xs.push_back({dim, input});
    }
  }
  return xs;
}

}  // namespace cuvs::neighbors::ivf_rabitq
