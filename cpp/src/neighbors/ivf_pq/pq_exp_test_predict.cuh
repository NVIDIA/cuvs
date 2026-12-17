// Experiment harness, tests of predict_batched and the cuTile predict: correctness and time.
// Not part of the library. Included by pq_exp_main.cu.
#pragma once

#include <gtest/gtest.h>

#include "pq_exp_ivf_pq_build.cuh"  // build_batched, timers, compare helpers
#include "pq_exp_new.cuh"           // new batched versions
#include "pq_exp_old.cuh"           // old / reference versions
#include "pq_exp_rebalancing.cuh"   // load_eval_data, run_one
#include "pq_exp_util.cuh"          // env_int, file reading, timing statistics, recall

#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace pqd = cuvs::neighbors::ivf_pq::detail;
using namespace pq_exp;

namespace {

// Correctness test for predict_batched: random points and random centers (no build).
//   1. the answer key: for every row, the nearest center and its exact squared distance, computed
//      on the CPU in double (no expansion, no norms, no TF32: it does not depend on any backend)
//   2. predict_batched, one call for all problems
//   3. the old code: the library's predict, one call per problem
//   4. each of the two is compared with the answer key: the exact distance to its label must be
//      within `tol` of the best exact distance (a nearly-as-close center is fine: two centers can
//      be so close that rounding decides). The agreement (the same label as the answer key) is
//      printed too.
// Only ours is asserted; the old code is printed for information (on a GPU where it uses cuTile it
// runs in TF32).
void check_predict(int64_t n_batches, int64_t n_clusters, int64_t n_rows, int64_t dim)
{
  raft::resources handle;
  auto mr     = raft::resource::get_workspace_resource_ref(handle);
  auto stream = raft::resource::get_cuda_stream(handle);

  const int64_t n_total_rows = n_batches * n_rows;
  const int64_t n_centers    = n_batches * n_clusters * dim;

  // Stacked inputs: problem b is rows b * n_rows .. (b + 1) * n_rows - 1 of the dataset. Random, on
  // the GPU, and a copy on the host for the answer key.
  auto dataset = raft::make_device_vector<float, int64_t>(handle, n_total_rows * dim);
  auto centers = raft::make_device_vector<float, int64_t>(handle, n_centers);
  raft::random::RngState rng(1234);
  raft::random::normal(handle, rng, dataset.data_handle(), n_total_rows * dim, 0.0f, 1.0f);
  raft::random::normal(handle, rng, centers.data_handle(), n_centers, 0.0f, 1.0f);
  std::vector<float> h_dataset(n_total_rows * dim), h_centers(n_centers);
  raft::update_host(h_dataset.data(), dataset.data_handle(), n_total_rows * dim, stream);
  raft::update_host(h_centers.data(), centers.data_handle(), n_centers, stream);
  raft::resource::sync_stream(handle);

  // The exact squared distance, in double, from row `row` to center `center` of its problem.
  auto exact_dist = [&](int64_t row, int64_t center) {
    const float* x = h_dataset.data() + row * dim;
    const float* c = h_centers.data() + (row / n_rows) * n_clusters * dim + center * dim;
    double sum     = 0.0;
    for (int64_t p = 0; p < dim; p++) {
      const double diff = double(x[p]) - double(c[p]);
      sum += diff * diff;
    }
    return sum;
  };

  // 1. The answer key.
  std::vector<uint32_t> key_label(n_total_rows, 0);
  std::vector<double> key_dist(n_total_rows);
  for (int64_t i = 0; i < n_total_rows; i++) {
    key_dist[i] = exact_dist(i, 0);
    for (int64_t j = 1; j < n_clusters; j++) {
      const double d = exact_dist(i, j);
      if (d < key_dist[i]) {
        key_dist[i] = d;
        key_label[i] = uint32_t(j);
      }
    }
  }

  cuvs::cluster::kmeans::balanced_params params;
  params.metric = cuvs::distance::DistanceType::L2Expanded;

  // 2. New: one call for all problems.
  auto labels = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_rows);
  pqd::predict_batched(handle,
                       params,
                       n_batches,
                       centers.data_handle(),
                       n_clusters,
                       dim,
                       dataset.data_handle(),
                       nullptr,  // dataset_norm: not used
                       n_rows,
                       labels.data_handle());

  // 3. Old: the library's predict, one call per problem.
  auto labels_old = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_rows);
  for (int64_t b = 0; b < n_batches; b++) {
    cuvs::cluster::kmeans::detail::predict(handle,
                                           params,
                                           centers.data_handle() + b * n_clusters * dim,
                                           n_clusters,
                                           dim,
                                           dataset.data_handle() + b * n_rows * dim,
                                           n_rows,
                                           labels_old.data_handle() + b * n_rows,
                                           cuvs::spatial::knn::detail::utils::mapping<float>{},
                                           mr);
  }

  // 4. Compare each with the answer key. Index 0 is ours and index 1 is the old code.
  std::vector<uint32_t> h_labels[2];
  h_labels[0].resize(n_total_rows);
  h_labels[1].resize(n_total_rows);
  raft::update_host(h_labels[0].data(), labels.data_handle(), n_total_rows, stream);
  raft::update_host(h_labels[1].data(), labels_old.data_handle(), n_total_rows, stream);
  raft::resource::sync_stream(handle);

  // A row is a violation if the gap (exact distance to its label - best exact distance) is more
  // than tol * (1 + best distance), or if the label is not a valid center number.
  const double tol   = 1e-4;
  const char* who[2] = {"ours", "old"};
  for (int v = 0; v < 2; v++) {
    size_t same = 0, violations = 0;
    double max_gap = 0;
    for (int64_t i = 0; i < n_total_rows; i++) {
      const uint32_t label = h_labels[v][i];
      if (label == key_label[i]) { same++; }
      if (label >= n_clusters) {
        violations++;
        continue;
      }
      const double gap = exact_dist(i, label) - key_dist[i];
      if (gap > tol * (1.0 + key_dist[i])) { violations++; }
      max_gap = std::max(max_gap, gap);
    }
    std::printf(
      "[compare] predict %-5s b=%ld k=%ld n=%ld d=%ld  agree=%.4f%%  violations=%zu  "
      "max_gap=%.3e  -> %s\n",
      who[v],
      (long)n_batches,
      (long)n_clusters,
      (long)n_rows,
      (long)dim,
      100.0 * double(same) / double(n_total_rows),
      violations,
      max_gap,
      violations == 0 ? "MATCH" : "MISMATCH");
    if (v == 0) { EXPECT_EQ(violations, 0u); }  // the old code (v = 1) is for information only
  }
}

// Performance of predict alone: the old way (the library's predict, one call per problem) against
// predict_batched (one call for all problems). Random points and centers, no correctness check
// (check_predict does that). The sizes are those of PQ training: n_batches = pq_dim,
// n_clusters = 2^pq_bits, n_rows = pq_n_rows, dim = pq_len.
// Both are timed the same way: PQ_EXP_WARMUP untimed runs, then PQ_EXP_REPEATS timed runs, median.
void time_predict(int64_t n_batches, int64_t n_clusters, int64_t n_rows, int64_t dim)
{
  raft::resources handle;
  auto mr = raft::resource::get_workspace_resource_ref(handle);

  const int64_t n_total_rows = n_batches * n_rows;
  auto dataset = raft::make_device_vector<float, int64_t>(handle, n_total_rows * dim);
  auto centers = raft::make_device_vector<float, int64_t>(handle, n_batches * n_clusters * dim);
  auto labels  = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_rows);
  raft::random::RngState rng(1234);
  raft::random::normal(handle, rng, dataset.data_handle(), n_total_rows * dim, 0.0f, 1.0f);
  raft::random::normal(handle, rng, centers.data_handle(), n_batches * n_clusters * dim, 0.0f, 1.0f);

  cuvs::cluster::kmeans::balanced_params params;
  params.metric = cuvs::distance::DistanceType::L2Expanded;

  const int n_warmup  = std::max(0, env_int("PQ_EXP_WARMUP", 1));
  const int n_repeats = std::max(1, env_int("PQ_EXP_REPEATS", 5));

  // Old: one library predict per problem.
  float old_ms = pqd::time_ms(
    handle,
    [&]() {
      for (int64_t b = 0; b < n_batches; b++) {
        cuvs::cluster::kmeans::detail::predict(handle,
                                               params,
                                               centers.data_handle() + b * n_clusters * dim,
                                               n_clusters,
                                               dim,
                                               dataset.data_handle() + b * n_rows * dim,
                                               n_rows,
                                               labels.data_handle() + b * n_rows,
                                               cuvs::spatial::knn::detail::utils::mapping<float>{},
                                               mr);
      }
    },
    n_warmup,
    n_repeats);

  // New: one call for all problems.
  float new_ms = pqd::time_ms(
    handle,
    [&]() {
      pqd::predict_batched(handle,
                           params,
                           n_batches,
                           centers.data_handle(),
                           n_clusters,
                           dim,
                           dataset.data_handle(),
                           nullptr,  // dataset_norm: not used
                           n_rows,
                           labels.data_handle());
    },
    n_warmup,
    n_repeats);

  char stage[96];
  std::snprintf(stage,
                sizeof(stage),
                "pq_dim=%ld centers=%ld rows=%ld pq_len=%ld",
                (long)n_batches,
                (long)n_clusters,
                (long)n_rows,
                (long)dim);
  pqd::print_timing(stage, old_ms, new_ms);
}

// Correctness of the cuTile predict (top_1_nn_cutile_batched) and, for comparison, of our unfused predict
// (top_1_nn_unfused_batched), against the same answer key as check_predict: the nearest center and its
// exact squared distance, computed on the CPU in double. A label counts as right if its exact distance
// is within a bound of the best one: two centers that are nearly as close can be swapped by rounding.
// The unfused path is plain float32 (bound 1e-4 * (1 + best distance)). The cuTile kernel rounds its
// inputs to TF32 and picks the center with the smallest computed score, so the exact score of its pick
// can exceed that of the true nearest center by at most the sum of the two TF32 score errors (see
// tf32_score_error). max_gap is the distance gap (twice the score gap); max_gap/bound is the worst row's
// gap as a fraction of its bound (above 1 = a violation). The agreement (the same label as the answer key) is
// printed too. Only the cuTile result is asserted. Needs PQ_EXP_CUBIN (and PQ_EXP_TILE_M if tile_m is not 128).
void check_predict_cutile(int64_t n_batches, int64_t n_clusters, int64_t n_rows, int64_t dim)
{
  raft::resources handle;
  auto stream = raft::resource::get_cuda_stream(handle);

  const int64_t n_total_rows = n_batches * n_rows;
  const int64_t n_centers    = n_batches * n_clusters * dim;

  auto dataset = raft::make_device_vector<float, int64_t>(handle, n_total_rows * dim);
  auto centers = raft::make_device_vector<float, int64_t>(handle, n_centers);
  raft::random::RngState rng(1234);
  raft::random::normal(handle, rng, dataset.data_handle(), n_total_rows * dim, 0.0f, 1.0f);
  raft::random::normal(handle, rng, centers.data_handle(), n_centers, 0.0f, 1.0f);
  std::vector<float> h_dataset(n_total_rows * dim), h_centers(n_centers);
  raft::update_host(h_dataset.data(), dataset.data_handle(), n_total_rows * dim, stream);
  raft::update_host(h_centers.data(), centers.data_handle(), n_centers, stream);
  raft::resource::sync_stream(handle);

  auto exact_dist = [&](int64_t row, int64_t center) {
    const float* x = h_dataset.data() + row * dim;
    const float* c = h_centers.data() + (row / n_rows) * n_clusters * dim + center * dim;
    double sum     = 0.0;
    for (int64_t p = 0; p < dim; p++) {
      const double diff = double(x[p]) - double(c[p]);
      sum += diff * diff;
    }
    return sum;
  };

  // The answer key.
  std::vector<uint32_t> key_label(n_total_rows, 0);
  std::vector<double> key_dist(n_total_rows);
  for (int64_t i = 0; i < n_total_rows; i++) {
    key_dist[i] = exact_dist(i, 0);
    for (int64_t j = 1; j < n_clusters; j++) {
      const double d = exact_dist(i, j);
      if (d < key_dist[i]) {
        key_dist[i]  = d;
        key_label[i] = uint32_t(j);
      }
    }
  }

  // Both predicts. The labels are filled with a value that is not a center number first, so that a
  // kernel that writes nothing (or too little) shows up as violations.
  auto labels_cutile  = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_rows);
  auto labels_unfused = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_rows);
  RAFT_CUDA_TRY(cudaMemsetAsync(labels_cutile.data_handle(), 0xFF, n_total_rows * sizeof(uint32_t), stream.get()));
  RAFT_CUDA_TRY(cudaMemsetAsync(labels_unfused.data_handle(), 0xFF, n_total_rows * sizeof(uint32_t), stream.get()));
  pqd::top_1_nn_cutile_batched(handle,
                               n_batches,
                               centers.data_handle(),
                               n_clusters,
                               dim,
                               dataset.data_handle(),
                               n_rows,
                               labels_cutile.data_handle());
  pqd::top_1_nn_unfused_batched(handle,
                                n_batches,
                                centers.data_handle(),
                                n_clusters,
                                dim,
                                dataset.data_handle(),
                                n_rows,
                                labels_unfused.data_handle());

  std::vector<uint32_t> h_labels[2];
  h_labels[0].resize(n_total_rows);
  h_labels[1].resize(n_total_rows);
  raft::update_host(h_labels[0].data(), labels_cutile.data_handle(), n_total_rows, stream);
  raft::update_host(h_labels[1].data(), labels_unfused.data_handle(), n_total_rows, stream);
  raft::resource::sync_stream(handle);

  // sum_p |x_p * c_p|: the size of the dot product x.c, which is what the TF32 rounding error scales with.
  auto abs_dot = [&](int64_t row, int64_t center) {
    const float* x = h_dataset.data() + row * dim;
    const float* c = h_centers.data() + (row / n_rows) * n_clusters * dim + center * dim;
    double sum     = 0.0;
    for (int64_t p = 0; p < dim; p++) {
      sum += std::abs(double(x[p]) * double(c[p]));
    }
    return sum;
  };

  // The score the kernel works with, in double: score = 0.5 * |c|^2 - x.c. The squared distance is
  // |x|^2 + 2 * score, so for the same point, distance differences are twice score differences.
  auto exact_score = [&](int64_t row, int64_t center) {
    const float* x = h_dataset.data() + row * dim;
    const float* c = h_centers.data() + (row / n_rows) * n_clusters * dim + center * dim;
    double norm = 0.0, dot = 0.0;
    for (int64_t p = 0; p < dim; p++) {
      norm += double(c[p]) * double(c[p]);
      dot += double(x[p]) * double(c[p]);
    }
    return 0.5 * norm - dot;
  };

  // The most the TF32 rounding can change the score of one center. The kernel rounds x_p and c_p to TF32:
  // each is off by at most u times its size, u = 2^-11 (half the spacing of the 10-bit mantissa, relative).
  // A product x_p * c_p is then off by at most 2u |x_p c_p| (two roundings), and the sum over p by at most
  // 2u * sum|x_p c_p|. The norm and the float32 additions are much more precise and are left out.
  auto tf32_score_error = [&](int64_t row, int64_t center) {
    const double u = 1.0 / 2048.0;  // 2^-11
    return 2.0 * u * abs_dot(row, center);
  };

  const char* who[2] = {"cutile", "unfused"};
  for (int v = 0; v < 2; v++) {
    size_t same = 0, violations = 0;
    double max_gap = 0, max_ratio = 0;
    for (int64_t i = 0; i < n_total_rows; i++) {
      const uint32_t label = h_labels[v][i];
      if (label == key_label[i]) { same++; }
      if (label >= n_clusters) {
        violations++;
        continue;
      }
      const double gap = exact_dist(i, label) - key_dist[i];  // distance gap, printed
      double checked_gap, bound;
      if (v == 0) {
        // cuTile (TF32): the kernel picked `label` because its computed score was not larger than that of
        // the true nearest center, so the true scores can be out of order by at most the two errors:
        //   score(label) - score(true nearest) <= error(label) + error(true nearest)
        checked_gap = exact_score(i, label) - exact_score(i, key_label[i]);
        bound       = tf32_score_error(i, label) + tf32_score_error(i, key_label[i]);
      } else {
        // Unfused (float32): a loose fixed tolerance on the distance gap.
        checked_gap = gap;
        bound       = 1e-4 * (1.0 + key_dist[i]);
      }
      if (checked_gap > bound) { violations++; }
      if (bound > 0) { max_ratio = std::max(max_ratio, checked_gap / bound); }
      max_gap = std::max(max_gap, gap);
    }
    std::printf(
      "[compare] predict %-7s b=%ld k=%ld n=%ld d=%ld  agree=%.4f%%  violations=%zu  "
      "max_gap=%.3e  max_gap/bound=%.3f  -> %s\n",
      who[v],
      (long)n_batches,
      (long)n_clusters,
      (long)n_rows,
      (long)dim,
      100.0 * double(same) / double(n_total_rows),
      violations,
      max_gap,
      max_ratio,
      violations == 0 ? "MATCH" : "MISMATCH");
    if (v == 0) { EXPECT_EQ(violations, 0u); }  // the unfused path (v = 1) is for information only
  }
}

// Performance of the cuTile predict against our unfused predict (a GEMM and a reduction, plain float32),
// on random points and centers. The sizes are those of PQ training (see time_predict). Timed like
// time_predict: PQ_EXP_WARMUP untimed runs, then PQ_EXP_REPEATS timed runs, median. In the printed line
// "old" is the unfused predict and "new" the cuTile one.
void time_predict_cutile(int64_t n_batches, int64_t n_clusters, int64_t n_rows, int64_t dim)
{
  raft::resources handle;

  const int64_t n_total_rows = n_batches * n_rows;
  auto dataset = raft::make_device_vector<float, int64_t>(handle, n_total_rows * dim);
  auto centers = raft::make_device_vector<float, int64_t>(handle, n_batches * n_clusters * dim);
  auto labels  = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_rows);
  raft::random::RngState rng(1234);
  raft::random::normal(handle, rng, dataset.data_handle(), n_total_rows * dim, 0.0f, 1.0f);
  raft::random::normal(handle, rng, centers.data_handle(), n_batches * n_clusters * dim, 0.0f, 1.0f);

  const int n_warmup  = std::max(0, env_int("PQ_EXP_WARMUP", 1));
  const int n_repeats = std::max(1, env_int("PQ_EXP_REPEATS", 5));

  float unfused_ms = pqd::time_ms(
    handle,
    [&]() {
      pqd::top_1_nn_unfused_batched(handle,
                                    n_batches,
                                    centers.data_handle(),
                                    n_clusters,
                                    dim,
                                    dataset.data_handle(),
                                    n_rows,
                                    labels.data_handle());
    },
    n_warmup,
    n_repeats);

  float cutile_ms = pqd::time_ms(
    handle,
    [&]() {
      pqd::top_1_nn_cutile_batched(handle,
                                   n_batches,
                                   centers.data_handle(),
                                   n_clusters,
                                   dim,
                                   dataset.data_handle(),
                                   n_rows,
                                   labels.data_handle());
    },
    n_warmup,
    n_repeats);

  char stage[96];
  std::snprintf(stage,
                sizeof(stage),
                "pq_dim=%ld centers=%ld rows=%ld pq_len=%ld",
                (long)n_batches,
                (long)n_clusters,
                (long)n_rows,
                (long)dim);
  pqd::print_timing(stage, unfused_ms, cutile_ms);
}

}  // namespace

// Correctness of predict_batched against the naive exact reference (see check_predict):
//   ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.Predict
TEST(PqExperiment, Predict)
{
  check_predict(32, 256, 20000, 4);  // PQ-like
  check_predict(1, 256, 65536, 4);   // one batch, the real number of rows
  check_predict(32, 16, 4096, 8);    // 4-bit
  check_predict(4, 64, 100, 3);      // tiny, odd dim
  // number of centers against the 128 threads of a block
  check_predict(8, 100, 5000, 4);
  check_predict(8, 128, 5000, 4);
  check_predict(8, 200, 5000, 4);
  check_predict(8, 256, 5000, 2);
  // the vector length
  check_predict(8, 256, 5000, 1);
  check_predict(8, 256, 5000, 7);
  check_predict(8, 256, 5000, 32);
  check_predict(8, 256, 5000, 128);
  // many problems
  check_predict(300, 256, 200, 4);
}

// The cuTile predict: correctness against the exact answer key, then its time against the unfused
// predict. Export the cubin first (pq_exp_export_predict.py), then run from ~/workspace/cuvs:
//   PQ_EXP_CUBIN=<path of the cubin> PQ_EXP_TILE_M=<its tile_m>
//     ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.PredictCutile
TEST(PqExperiment, PredictCutile)
{
  // correctness: the sizes of PQ training, a number of rows that is not a multiple of tile_m, fewer
  // centers than the tile, 4-bit codebooks, odd dimension, one problem
  check_predict_cutile(32, 256, 20000, 4);
  check_predict_cutile(8, 256, 5000, 2);
  check_predict_cutile(8, 256, 5000, 8);
  check_predict_cutile(8, 100, 5000, 4);
  check_predict_cutile(8, 16, 4096, 4);
  check_predict_cutile(4, 64, 100, 3);
  check_predict_cutile(1, 256, 65536, 2);
}

// The time of the cuTile predict against the unfused predict, without any correctness check. Same
// environment variables as PredictCutile; run from ~/workspace/cuvs:
//   PQ_EXP_CUBIN=<path of the cubin> PQ_EXP_TILE_M=<its tile_m>
//     ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.PredictBatchedPerf
TEST(PqExperiment, PredictBatchedPerf)
{
  cudaDeviceProp prop;
  cudaGetDeviceProperties(&prop, 0);
  std::printf("GPU: %s, %d SMs\n", prop.name, prop.multiProcessorCount);
  // pq_len 8, 4 and 2 of the openai data set (pq_dim = 1536 / pq_len)
  time_predict_cutile(192, 256, 65536, 8);
  time_predict_cutile(384, 256, 65536, 4);
  time_predict_cutile(768, 256, 65536, 2);
}

// Performance of predict alone, old (a loop of library predicts) against predict_batched
// (see time_predict). One parameter changes at a time around the base point
// n_batches (pq_dim) = 192, n_clusters = 256, n_rows = 65536, dim (pq_len) = 8:
//   ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.PredictBatchedvsLibraryPerf
TEST(PqExperiment, PredictBatchedvsLibraryPerf)
{
  std::printf(
    "\n=== GROUP A: HERE I VARY pq_dim (number of problems) ===\n"
    "    fixed: pq_len=8  centers=256  rows=65536\n");
  time_predict(12, 256, 65536, 8);
  time_predict(48, 256, 65536, 8);
  time_predict(192, 256, 65536, 8);  // base
  time_predict(768, 256, 65536, 8);
  std::printf(
    "\n=== GROUP B: HERE I VARY pq_len (vector length, the k of the GEMM) ===\n"
    "    fixed: pq_dim=192  centers=256  rows=65536\n");
  time_predict(192, 256, 65536, 2);
  time_predict(192, 256, 65536, 8);  // base
  time_predict(192, 256, 65536, 32);
  time_predict(192, 256, 65536, 128);
  std::printf(
    "\n=== GROUP C: HERE I VARY centers (2^pq_bits) ===\n"
    "    fixed: pq_dim=192  pq_len=8  rows=65536\n");
  time_predict(192, 16, 65536, 8);
  time_predict(192, 64, 65536, 8);
  time_predict(192, 256, 65536, 8);  // base
  std::printf(
    "\n=== GROUP D: HERE I VARY rows (rows per problem, pq_n_rows) ===\n"
    "    fixed: pq_dim=192  pq_len=8  centers=256\n");
  time_predict(192, 256, 4096, 8);
  time_predict(192, 256, 16384, 8);
  time_predict(192, 256, 65536, 8);  // base
}

// Profiling target: one predict_batched call on random data, nothing else (no old path, no timing).
// Sizes come from env vars (defaults: the base point). For example, pq_len 4 or 8:
//   PQ_EXP_PQ_LEN=4 PQ_EXP_PQ_DIM=192 ncu --section SpeedOfLight
//     ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.PredictOnce
TEST(PqExperiment, PredictOnce)
{
  const int64_t n_batches  = env_int("PQ_EXP_PQ_DIM", 192);
  const int64_t n_clusters = env_int("PQ_EXP_CENTERS", 256);
  const int64_t n_rows     = env_int("PQ_EXP_ROWS", 65536);
  const int64_t dim        = env_int("PQ_EXP_PQ_LEN", 8);

  raft::resources handle;
  auto dataset = raft::make_device_vector<float, int64_t>(handle, n_batches * n_rows * dim);
  auto centers = raft::make_device_vector<float, int64_t>(handle, n_batches * n_clusters * dim);
  auto labels  = raft::make_device_vector<uint32_t, int64_t>(handle, n_batches * n_rows);
  raft::random::RngState rng(1234);
  raft::random::normal(handle, rng, dataset.data_handle(), n_batches * n_rows * dim, 0.0f, 1.0f);
  raft::random::normal(
    handle, rng, centers.data_handle(), n_batches * n_clusters * dim, 0.0f, 1.0f);

  cuvs::cluster::kmeans::balanced_params params;
  params.metric = cuvs::distance::DistanceType::L2Expanded;

  pqd::predict_batched(handle,
                       params,
                       n_batches,
                       centers.data_handle(),
                       n_clusters,
                       dim,
                       dataset.data_handle(),
                       nullptr,  // dataset_norm: not used
                       n_rows,
                       labels.data_handle());
  raft::resource::sync_stream(handle);
}
