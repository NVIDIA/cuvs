// Experiment harness, the rebalancing test: one dataset with its queries and ground truth (load_eval_data),
// and one build + search + measurement (run_one). Not part of the library. Used by
// TEST(PqExperiment, Rebalancing) in pq_exp_main.cu.
#pragma once

#include "pq_exp_ivf_pq_build.cuh"  // build_batched
#include "pq_exp_util.cuh"          // file reading, compute_recall

#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace pq_exp {

// The fixed choices (the values of the library's benchmark configurations).
constexpr uint32_t kNumLists       = 1024;  // coarse lists
constexpr double kTrainsetFraction = 0.1;   // the share of the dataset used for training
constexpr uint32_t kNumProbes      = 100;   // lists probed by the search
constexpr int64_t kNumNeighbors    = 10;    // neighbors returned per query: recall (top 10)

// A dataset with what is needed to measure recall.
struct eval_data {
  int64_t n_rows = 0, dim = 0, n_queries = 0, true_ids_per_query = 0;
  std::vector<float> dataset;           // [n_rows, dim], host memory (as the library's build takes it)
  std::vector<float> queries;           // [n_queries, dim]
  std::vector<int32_t> true_ids;        // [n_queries, true_ids_per_query]: ids of the exact nearest neighbors
  std::vector<double> true_squared;     // [n_queries, kNumNeighbors]: squared distances to the true nearest neighbors
  int64_t n_zero_norm = 0;              // the number of base vectors of norm 0 (see compute_error)
};

// The squared L2 distance between two vectors.
inline double squared_distance(const float* x, const float* y, int64_t dim)
{
  double sum = 0;
  for (int64_t i = 0; i < dim; i++) {
    const double diff = double(x[i]) - double(y[i]);
    sum += diff * diff;
  }
  return sum;
}

// Reads the base file (all rows) and, from the same folder, the queries (quer*.fbin) and the exact
// nearest neighbors (groundtruth*neighbors.ibin). The distances to the true neighbors are computed here
// from the base vectors (the distance files of the datasets are not used).
inline eval_data load_eval_data(const char* base_path)
{
  eval_data d;
  d.n_rows = fbin_rows(base_path);
  d.dim    = fbin_dim(base_path);
  d.dataset.resize(size_t(d.n_rows) * size_t(d.dim));
  fbin_read(base_path, d.n_rows, d.dim, d.dataset.data());

  int64_t queries_dim = 0, true_ids_rows = 0;
  d.queries      = bin_read_all<float>(find_sibling(base_path, "quer", ".fbin").c_str(), d.n_queries, queries_dim);
  d.true_ids = bin_read_all<int32_t>(find_sibling(base_path, "groundtruth", "neighbors.ibin").c_str(), true_ids_rows, d.true_ids_per_query);
  RAFT_EXPECTS(queries_dim == d.dim, "queries have dim %ld, the dataset %ld", (long)queries_dim, (long)d.dim);
  RAFT_EXPECTS(true_ids_rows == d.n_queries && d.true_ids_per_query >= kNumNeighbors, "the ground truth does not match the queries");

  for (int64_t i = 0; i < d.n_rows; i++) {  // the base vectors of norm 0 (the loop stops at the first non-zero number)
    const float* row = d.dataset.data() + i * d.dim;
    int64_t j        = 0;
    while (j < d.dim && row[j] == 0.0f) j++;
    if (j == d.dim) d.n_zero_norm++;
  }

  d.true_squared.resize(d.n_queries * kNumNeighbors);
  for (int64_t q = 0; q < d.n_queries; q++) {
    for (int64_t r = 0; r < kNumNeighbors; r++) {
      const int64_t id = d.true_ids[q * d.true_ids_per_query + r];
      RAFT_EXPECTS(id >= 0 && id < d.n_rows, "ground-truth id %ld is not in the %ld rows", (long)id, (long)d.n_rows);
      d.true_squared[q * kNumNeighbors + r] = squared_distance(d.queries.data() + q * d.dim, d.dataset.data() + id * d.dim, d.dim);
    }
  }
  return d;
}

// The mean relative reconstruction error of the index: for every indexed vector, the squared distance
// between the vector and its PQ reconstruction (decoded from the index) divided by the squared norm of
// the vector, averaged over all the vectors. A vector of norm 0 has no relative error: it is left out
// of the average (data.n_zero_norm counts them; the test prints that number with every table).
inline double compute_error(raft::resources& handle,
                            const cuvs::neighbors::ivf_pq::index<int64_t>& idx,
                            const eval_data& data)
{
  cudaStream_t stream    = raft::resource::get_cuda_stream(handle).get();
  const uint32_t n_lists = idx.n_lists();
  std::vector<uint32_t> list_sizes(n_lists);
  std::vector<const int64_t*> list_ids(n_lists);  // device pointers to the source ids of each list
  raft::update_host(list_sizes.data(), idx.list_sizes().data_handle(), n_lists, stream);
  raft::update_host(list_ids.data(), idx.inds_ptrs().data_handle(), n_lists, stream);
  raft::resource::sync_stream(handle);

  double sum      = 0;
  int64_t n_total = 0;
  const std::vector<float> zero_vector(data.dim, 0.0f);  // zeros: the distance to it is the squared norm
  for (uint32_t list = 0; list < n_lists; list++) {
    const uint32_t size = list_sizes[list];
    if (size == 0) continue;
    // decode the whole list
    auto decoded = raft::make_device_matrix<float, uint32_t>(handle, size, uint32_t(data.dim));
    cuvs::neighbors::ivf_pq::helpers::codepacker::reconstruct_list_data(handle, idx, decoded.view(), list, 0);
    std::vector<float> h_decoded(size_t(size) * size_t(data.dim));
    std::vector<int64_t> h_ids(size);
    raft::update_host(h_decoded.data(), decoded.data_handle(), h_decoded.size(), stream);
    raft::update_host(h_ids.data(), list_ids[list], size_t(size), stream);
    raft::resource::sync_stream(handle);
    // compare each decoded vector with the original (looked up by its id)
    for (uint32_t i = 0; i < size; i++) {
      const float* original       = data.dataset.data() + h_ids[i] * data.dim;
      const float* decoded_vector = h_decoded.data() + size_t(i) * size_t(data.dim);
      const double error          = squared_distance(original, decoded_vector, data.dim);
      const double norm           = squared_distance(original, zero_vector.data(), data.dim);
      if (norm > 0) {
        sum += error / norm;
        n_total++;
      }
    }
  }
  return sum / double(n_total);
}

// The 1%-recall, rank by rank. For every query the EXACT distances of the k returned neighbors are
// computed from the dataset (not the approximate ones of the PQ search) and sorted. The i-th closest
// returned neighbor counts if its distance is at most (1 + tolerance) times the distance of the true i-th
// nearest neighbor. Returns the share of the returned neighbors that count (1 = all of them).
inline double compute_eps_recall(const eval_data& data, const std::vector<int64_t>& returned_ids, double tolerance)
{
  const double allowed_factor = (1.0 + tolerance) * (1.0 + tolerance);  // the distances are squared
  int64_t n_close             = 0;
  std::vector<double> returned_squared(kNumNeighbors);  // exact squared distances of the k neighbors returned for one query
  for (int64_t query = 0; query < data.n_queries; query++) {
    const float* query_vector = data.queries.data() + query * data.dim;

    // 1. the exact distance from the query to each returned neighbor
    for (int64_t i = 0; i < kNumNeighbors; i++) {
      const int64_t id = returned_ids[query * kNumNeighbors + i];
      RAFT_EXPECTS(id >= 0 && id < data.n_rows, "the search returned the id %ld", (long)id);
      returned_squared[i] = squared_distance(query_vector, data.dataset.data() + id * data.dim, data.dim);
    }
    // 2. closest first
    std::sort(returned_squared.begin(), returned_squared.end());
    // 3. the i-th closest returned neighbor counts if it is within the tolerance of the true i-th nearest neighbor
    const double* true_squared = data.true_squared.data() + query * kNumNeighbors;
    for (int64_t i = 0; i < kNumNeighbors; i++) {
      if (returned_squared[i] <= allowed_factor * true_squared[i]) n_close++;
    }
  }
  return double(n_close) / (double(data.n_queries) * double(kNumNeighbors));
}

struct measurement {
  double error      = 0;  // mean relative reconstruction error of the index (see compute_error)
  double recall     = 0;  // recall (top 10)
  double eps_recall = 0;  // the 1%-recall, rank by rank (see compute_eps_recall)
};

// Builds the index with pq_dim = dim / pq_len, trained with or without the library's rebalancing,
// using the share `trainset_fraction` of the dataset for the training. If `cost_curve` is not null, the
// total k-means cost of the training is written there (every kCostEvery iterations).
inline cuvs::neighbors::ivf_pq::index<int64_t> build_index(raft::resources& handle,
                                                           const eval_data& data,
                                                           int pq_len,
                                                           uint32_t pq_bits,
                                                           bool rebalance,
                                                           uint32_t n_iters,
                                                           double trainset_fraction,
                                                           std::vector<double>* cost_curve = nullptr,
                                                           cuvs::neighbors::ivf_pq::detail::pq_exp_variant variant =
                                                             cuvs::neighbors::ivf_pq::detail::pq_exp_variant::old_loop)
{
  RAFT_EXPECTS(data.dim % pq_len == 0, "dim %ld is not divisible by pq_len %d", (long)data.dim, pq_len);

  cuvs::neighbors::ivf_pq::index_params params;
  params.n_lists                  = kNumLists;
  params.pq_dim                   = uint32_t(data.dim / pq_len);
  params.pq_bits                  = pq_bits;
  params.kmeans_n_iters           = n_iters;
  params.codebook_kind            = cuvs::neighbors::ivf_pq::codebook_gen::PER_SUBSPACE;
  params.metric                   = cuvs::distance::DistanceType::L2Expanded;
  params.add_data_on_build        = true;  // encode the dataset so that the index can be searched
  params.kmeans_trainset_fraction = trainset_fraction;
  // The copy of the library's training code reads these two switches from the environment.
  setenv("PQ_EXP_RUN_EM", "1", 1);
  setenv("PQ_EXP_BALANCE", rebalance ? "on" : "off", 1);

  auto dataset_view = raft::make_host_matrix_view<const float, int64_t>(data.dataset.data(), data.n_rows, data.dim);
  cuvs::neighbors::ivf_pq::detail::pq_exp_options opts;
  opts.cost_curve = cost_curve;
  opts.variant    = variant;
  return cuvs::neighbors::ivf_pq::detail::build_batched<float, int64_t>(handle, params, dataset_view, opts);
}

// A copy of `data` with the dataset rows in a random order (the same seed always gives the same
// order) and the ground-truth ids renamed to the new row numbers. The queries and the distances to
// the true neighbors do not depend on the order, so they are copied as they are.
inline eval_data permuted_copy(const eval_data& data, uint32_t seed)
{
  std::vector<int64_t> order(data.n_rows);
  std::iota(order.begin(), order.end(), int64_t{0});
  std::mt19937_64 random_generator(seed);
  std::shuffle(order.begin(), order.end(), random_generator);

  std::vector<int32_t> new_row(data.n_rows);  // original row r is row new_row[r] of the copy
  for (int64_t i = 0; i < data.n_rows; i++) { new_row[order[i]] = int32_t(i); }

  eval_data copy;
  copy.n_rows             = data.n_rows;
  copy.dim                = data.dim;
  copy.n_queries          = data.n_queries;
  copy.true_ids_per_query = data.true_ids_per_query;
  copy.queries            = data.queries;
  copy.true_squared       = data.true_squared;
  copy.n_zero_norm        = data.n_zero_norm;
  copy.dataset.resize(data.dataset.size());
  for (int64_t i = 0; i < data.n_rows; i++) {  // row i of the copy is row order[i] of the original
    std::copy_n(data.dataset.begin() + order[i] * data.dim, data.dim, copy.dataset.begin() + i * data.dim);
  }
  copy.true_ids.resize(data.true_ids.size());
  for (size_t j = 0; j < data.true_ids.size(); j++) { copy.true_ids[j] = new_row[data.true_ids[j]]; }
  return copy;
}

// Searches `idx` with the queries of `data` (kNumProbes probes) and returns the ids found, kNumNeighbors
// per query.
inline std::vector<int64_t> search_index(raft::resources& handle,
                                         const cuvs::neighbors::ivf_pq::index<int64_t>& idx,
                                         const eval_data& data)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();

  auto d_queries   = raft::make_device_matrix<float, int64_t>(handle, data.n_queries, data.dim);
  auto d_neighbors = raft::make_device_matrix<int64_t, int64_t>(handle, data.n_queries, kNumNeighbors);
  auto d_distances = raft::make_device_matrix<float, int64_t>(handle, data.n_queries, kNumNeighbors);
  raft::update_device(d_queries.data_handle(), data.queries.data(), data.queries.size(), stream);
  cuvs::neighbors::ivf_pq::search_params search_params;
  search_params.n_probes = kNumProbes;
  cuvs::neighbors::ivf_pq::search(handle,
                                  search_params,
                                  idx,
                                  raft::make_const_mdspan(d_queries.view()),
                                  d_neighbors.view(),
                                  d_distances.view());

  std::vector<int64_t> returned_ids(data.n_queries * kNumNeighbors);
  raft::update_host(returned_ids.data(), d_neighbors.data_handle(), returned_ids.size(), stream);
  raft::resource::sync_stream(handle);
  return returned_ids;
}

// One build and one search: the index with pq_dim = dim / pq_len, trained with or without the
// library's rebalancing, searched with the queries of `data`.
inline measurement run_one(raft::resources& handle,
                           const eval_data& data,
                           int pq_len,
                           uint32_t pq_bits,
                           bool rebalance,
                           uint32_t n_iters,
                           cuvs::neighbors::ivf_pq::detail::pq_exp_variant variant =
                             cuvs::neighbors::ivf_pq::detail::pq_exp_variant::old_loop)
{
  auto idx = build_index(handle, data, pq_len, pq_bits, rebalance, n_iters, kTrainsetFraction, nullptr, variant);

  const double error      = compute_error(handle, idx, data);
  const auto returned_ids = search_index(handle, idx, data);
  return {error,
          compute_recall(returned_ids, data.true_ids, data.n_queries, kNumNeighbors, data.true_ids_per_query),
          compute_eps_recall(data, returned_ids, 0.01)};
}

}  // namespace pq_exp
