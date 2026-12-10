// Experiment harness, tests of calc_centers_and_sizes_batched: correctness and time against the library's calc_centers_and_sizes.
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

// Correctness test for calc_centers_and_sizes_batched: random data and random labels, then compare
// n_batches calls of the library's calc_centers_and_sizes (the reference) with one batched call.
//
// TODO: also test reset_counters = false (previous centers and sizes as input). PQ never uses it,
// so this test only covers reset_counters = true.
void check_calc_centers(int64_t n_batches, int64_t n_clusters, int64_t n_rows, int64_t dim)
{
  raft::resources handle;
  auto mr = raft::resource::get_workspace_resource_ref(handle);

  const int64_t n_total_rows     = n_batches * n_rows;
  const int64_t n_total_clusters = n_batches * n_clusters;

  // Stacked inputs: batch b is rows b*n_rows .. (b+1)*n_rows-1.
  auto dataset = raft::make_device_vector<float, int64_t>(handle, n_total_rows * dim);
  auto labels  = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_rows);
  raft::random::RngState rng(1234);
  raft::random::normal(handle, rng, dataset.data_handle(), n_total_rows * dim, 0.0f, 1.0f);
  raft::random::uniformInt(handle, rng, labels.view(), uint32_t(0), uint32_t(n_clusters));

  // Outputs: old (looped, the reference) and batched.
  auto old_centers     = raft::make_device_vector<float, int64_t>(handle, n_total_clusters * dim);
  auto old_sizes       = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_clusters);
  auto batched_centers = raft::make_device_vector<float, int64_t>(handle, n_total_clusters * dim);
  auto batched_sizes   = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_clusters);

  // Old: one call per batch, on batch j's slice of every buffer.
  for (int64_t j = 0; j < n_batches; j++) {
    cuvs::cluster::kmeans::detail::calc_centers_and_sizes(
      handle,
      old_centers.data_handle() + j * n_clusters * dim,
      old_sizes.data_handle() + j * n_clusters,
      n_clusters,
      dim,
      dataset.data_handle() + j * n_rows * dim,
      n_rows,
      labels.data_handle() + j * n_rows,
      true,   // reset_counters
      false,  // is_packed_binary
      cuvs::spatial::knn::detail::utils::mapping<float>{},
      mr);
  }

  // New: one call for all batches.
  pqd::calc_centers_and_sizes_batched(handle,
                                      batched_centers.data_handle(),
                                      batched_sizes.data_handle(),
                                      n_batches,
                                      n_clusters,
                                      dim,
                                      dataset.data_handle(),
                                      n_rows,
                                      labels.data_handle(),
                                      true,   // reset_counters
                                      false,  // is_packed_binary
                                      cuvs::spatial::knn::detail::utils::mapping<float>{},
                                      mr);

  // Compare. Sizes are integers (exact); centers allow a little rounding (atomicAdd order).
  char name[96];
  std::snprintf(name,
                sizeof(name),
                "sizes   b=%ld k=%ld n=%ld d=%ld",
                (long)n_batches,
                (long)n_clusters,
                (long)n_rows,
                (long)dim);
  auto sizes_r = pqd::compare_device(handle,
                                     batched_sizes.data_handle(),
                                     old_sizes.data_handle(),
                                     size_t(n_total_clusters),
                                     0.0,
                                     0.0);
  pqd::print_compare(name, sizes_r);
  EXPECT_EQ(sizes_r.n_bad, 0u);

  std::snprintf(name,
                sizeof(name),
                "centers b=%ld k=%ld n=%ld d=%ld",
                (long)n_batches,
                (long)n_clusters,
                (long)n_rows,
                (long)dim);
  auto centers_r = pqd::compare_device(handle,
                                       batched_centers.data_handle(),
                                       old_centers.data_handle(),
                                       size_t(n_total_clusters * dim));
  pqd::print_compare(name, centers_r);
  EXPECT_EQ(centers_r.n_bad, 0u);
}

// Performance of calc_centers_and_sizes alone: the library's version, one call per problem, against
// calc_centers_and_sizes_batched (one call for all problems). Random data and labels, no correctness check
// (check_calc_centers does that). Timed like time_predict: PQ_EXP_WARMUP untimed runs, then
// PQ_EXP_REPEATS timed runs, median.
void time_calc_centers(int64_t n_batches, int64_t n_clusters, int64_t n_rows, int64_t dim)
{
  raft::resources handle;
  auto mr = raft::resource::get_workspace_resource_ref(handle);

  const int64_t n_total_rows     = n_batches * n_rows;
  const int64_t n_total_clusters = n_batches * n_clusters;
  auto dataset = raft::make_device_vector<float, int64_t>(handle, n_total_rows * dim);
  auto labels  = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_rows);
  auto centers = raft::make_device_vector<float, int64_t>(handle, n_total_clusters * dim);
  auto sizes   = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_clusters);
  raft::random::RngState rng(1234);
  raft::random::normal(handle, rng, dataset.data_handle(), n_total_rows * dim, 0.0f, 1.0f);
  raft::random::uniformInt(handle, rng, labels.view(), uint32_t(0), uint32_t(n_clusters));

  const int n_warmup  = std::max(0, env_int("PQ_EXP_WARMUP", 1));
  const int n_repeats = std::max(1, env_int("PQ_EXP_REPEATS", 5));

  // Old: one library calc_centers_and_sizes per problem.
  float old_ms = pqd::time_ms(
    handle,
    [&]() {
      for (int64_t b = 0; b < n_batches; b++) {
        cuvs::cluster::kmeans::detail::calc_centers_and_sizes(
          handle,
          centers.data_handle() + b * n_clusters * dim,
          sizes.data_handle() + b * n_clusters,
          n_clusters,
          dim,
          dataset.data_handle() + b * n_rows * dim,
          n_rows,
          labels.data_handle() + b * n_rows,
          true,   // reset_counters
          false,  // is_packed_binary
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
      pqd::calc_centers_and_sizes_batched(handle,
                                          centers.data_handle(),
                                          sizes.data_handle(),
                                          n_batches,
                                          n_clusters,
                                          dim,
                                          dataset.data_handle(),
                                          n_rows,
                                          labels.data_handle(),
                                          true,   // reset_counters
                                          false,  // is_packed_binary
                                          cuvs::spatial::knn::detail::utils::mapping<float>{},
                                          mr);
    },
    n_warmup,
    n_repeats);

  char stage[96];
  std::snprintf(stage,
                sizeof(stage),
                "calc: pq_dim=%ld centers=%ld rows=%ld pq_len=%ld",
                (long)n_batches,
                (long)n_clusters,
                (long)n_rows,
                (long)dim);
  pqd::print_timing(stage, old_ms, new_ms);
}

}  // namespace

// Correctness of calc_centers_and_sizes_batched against the looped old version:
//   ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.CalcCentersAndSizes
TEST(PqExperiment, CalcCentersAndSizes)
{
  check_calc_centers(32, 256, 65536, 4);  // PQ-like
  check_calc_centers(1, 256, 65536, 4);   // one batch
  check_calc_centers(32, 16, 4096, 8);    // 4-bit
  check_calc_centers(4, 64, 100, 3);      // tiny: empty clusters, odd dim
}

// Performance of calc_centers_and_sizes_batched against the looped library version (PQ-like sizes):
//   ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.CalcCentersAndSizesPerf
TEST(PqExperiment, CalcCentersAndSizesPerf)
{
  time_calc_centers(48, 256, 65536, 2);   // deep, pq_len 2
  time_calc_centers(24, 256, 65536, 4);   // deep, pq_len 4
  time_calc_centers(12, 256, 65536, 8);   // deep, pq_len 8
  time_calc_centers(192, 256, 65536, 2);  // more subspaces (49,152 bins)
}
