// Experiment harness, test of adjust_centers_batched (the extension rule on the GPU) against the
// library's adjust_centers. Not part of the library. Included by pq_exp_main.cu.
#pragma once

#include <gtest/gtest.h>

#include "pq_exp_new.cuh"   // new batched versions
#include "pq_exp_old.cuh"   // old / reference versions
#include "pq_exp_util.cuh"  // env_int, file reading, timing statistics, recall

#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace pqd = cuvs::neighbors::ivf_pq::detail;
using namespace pq_exp;

namespace {

// Correctness test for adjust_centers_batched and the extension rule it applies on the GPU: the
// library's adjust_centers (the reference: one call per subspace, and the host applies the rule
// `if (counter++ >= pullback) { counter -= pullback; n_iters++; }` to its own copy of the state, as
// balancing_em_iters does) against ONE call of adjust_centers_batched, for the iterations
// 1..n_check_iters. Both start from the same centers, labels and sizes, and every iteration moves the
// centers in place, so the donor rows change from iteration to iteration (balancing_step).
//   - The labels use only the first half of the clusters, so the other half is empty: many receivers
//     in every subspace, in many warps at once. This is what the "the rule applies once per subspace
//     per iteration" claim (most_recent_adjustment) has to survive.
//   - Every third subspace starts with a limit of 2 iterations, to test the mask.
// The centers must match exactly (same arithmetic, same donor rows), and so must the state:
// n_iters_vec, balancing_counter_vec and max_iters against the host's simulation.
void check_adjust_centers(int64_t n_batches,
                          int64_t n_clusters,
                          int64_t n_rows,
                          int64_t dim,
                          uint32_t n_iters,
                          uint32_t n_check_iters)
{
  raft::resources handle;
  auto mr     = raft::resource::get_workspace_resource_ref(handle);
  auto stream = raft::resource::get_cuda_stream(handle);

  const int64_t n_total_rows     = n_batches * n_rows;
  const int64_t n_total_clusters = n_batches * n_clusters;
  const uint32_t pullback        = 2;      // what build_clusters passes
  const float lower_tolerance    = 0.25f;  // what the PQ training uses
  const float upper_tolerance    = 4.0f;   // not used by the Random donor selection
  const float centroid_offset    = 0.05f;

  // Random points; labels from the first half of the clusters only (the other half stays empty).
  auto dataset = raft::make_device_vector<float, int64_t>(handle, n_total_rows * dim);
  auto labels  = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_rows);
  raft::random::RngState rng(1234);
  raft::random::normal(handle, rng, dataset.data_handle(), n_total_rows * dim, 0.0f, 1.0f);
  raft::random::uniformInt(
    handle, rng, labels.view(), uint32_t(0), uint32_t(std::max<int64_t>(1, n_clusters / 2)));

  // The centers and sizes that match those labels (the library's calc_centers_and_sizes, one call per
  // subspace). library_centers is the reference's copy, batched_centers the batched one's.
  auto sizes       = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_clusters);
  auto library_centers = raft::make_device_vector<float, int64_t>(handle, n_total_clusters * dim);
  auto batched_centers = raft::make_device_vector<float, int64_t>(handle, n_total_clusters * dim);
  for (int64_t b = 0; b < n_batches; b++) {
    cuvs::cluster::kmeans::detail::calc_centers_and_sizes(
      handle,
      library_centers.data_handle() + b * n_clusters * dim,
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
  RAFT_CUDA_TRY(cudaMemcpyAsync(batched_centers.data_handle(),
                                library_centers.data_handle(),
                                size_t(n_total_clusters * dim) * sizeof(float),
                                cudaMemcpyDeviceToDevice,
                                stream.get()));

  // The state of the extension rule: the host's simulation (the reference) and the GPU's arrays.
  std::vector<uint32_t> sim_n_iters(n_batches), sim_counter(n_batches, pullback);
  for (int64_t b = 0; b < n_batches; b++) { sim_n_iters[b] = (b % 3 == 0) ? 2u : n_iters; }
  auto n_iters_vec = raft::make_device_vector<uint32_t, int64_t>(handle, n_batches);
  auto counter_vec = raft::make_device_vector<uint32_t, int64_t>(handle, n_batches);
  auto most_recent = raft::make_device_vector<uint32_t, int64_t>(handle, n_batches);
  auto max_iters   = raft::make_device_vector<uint32_t, int64_t>(handle, 1);
  const uint32_t sim_max0 = *std::max_element(sim_n_iters.begin(), sim_n_iters.end());
  raft::update_device(n_iters_vec.data_handle(), sim_n_iters.data(), size_t(n_batches), stream);
  raft::update_device(counter_vec.data_handle(), sim_counter.data(), size_t(n_batches), stream);
  raft::update_device(max_iters.data_handle(), &sim_max0, size_t(1), stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(
    most_recent.data_handle(), 0, size_t(n_batches) * sizeof(uint32_t), stream.get()));
  raft::resource::sync_stream(handle);

  size_t n_adjusted = 0;  // (subspace, iteration) pairs in which the reference moved a center
  size_t n_extended = 0;  // how many times the reference extended a limit
  for (uint32_t iter = 1; iter <= n_check_iters; iter++) {
    // The reference: the library's adjust_centers for every subspace that is still running, then the rule.
    for (int64_t b = 0; b < n_batches; b++) {
      if (iter >= sim_n_iters[b]) { continue; }  // this subspace has finished its iterations
      const bool did_adjust = cuvs::cluster::kmeans::detail::adjust_centers(
        handle,
        library_centers.data_handle() + b * n_clusters * dim,
        n_clusters,
        dim,
        dataset.data_handle() + b * n_rows * dim,
        n_rows,
        labels.data_handle() + b * n_rows,
        sizes.data_handle() + b * n_clusters,
        lower_tolerance,
        upper_tolerance,
        centroid_offset,
        cuvs::cluster::kmeans::balanced_donor_selection::Random,
        iter,
        cuvs::spatial::knn::detail::utils::mapping<float>{},
        mr);
      if (did_adjust) {
        n_adjusted++;
        if (sim_counter[b]++ >= pullback) {
          sim_counter[b] -= pullback;
          sim_n_iters[b]++;
          n_extended++;
        }
      }
    }

    // The batched version: one call for all the subspaces.
    pqd::adjust_centers_batched(handle,
                                batched_centers.data_handle(),
                                n_batches,
                                n_clusters,
                                dim,
                                dataset.data_handle(),
                                n_rows,
                                labels.data_handle(),
                                sizes.data_handle(),
                                lower_tolerance,
                                centroid_offset,
                                iter,
                                pullback,
                                n_iters_vec.data_handle(),
                                counter_vec.data_handle(),
                                most_recent.data_handle(),
                                max_iters.data_handle());

    // Compare the centers (exactly) and the state (against the simulation).
    char name[112];
    std::snprintf(name,
                  sizeof(name),
                  "adjust centers b=%ld k=%ld n=%ld d=%ld iter=%u",
                  (long)n_batches,
                  (long)n_clusters,
                  (long)n_rows,
                  (long)dim,
                  iter);
    auto centers_r = pqd::compare_device(handle,
                                         batched_centers.data_handle(),
                                         library_centers.data_handle(),
                                         size_t(n_total_clusters * dim),
                                         0.0,
                                         0.0);
    pqd::print_compare(name, centers_r);
    EXPECT_EQ(centers_r.n_bad, 0u);

    std::vector<uint32_t> got_n_iters(n_batches), got_counter(n_batches);
    uint32_t got_max = 0;
    raft::update_host(got_n_iters.data(), n_iters_vec.data_handle(), size_t(n_batches), stream);
    raft::update_host(got_counter.data(), counter_vec.data_handle(), size_t(n_batches), stream);
    raft::update_host(&got_max, max_iters.data_handle(), size_t(1), stream);
    raft::resource::sync_stream(handle);
    size_t state_bad = 0;
    for (int64_t b = 0; b < n_batches; b++) {
      if (got_n_iters[b] != sim_n_iters[b] || got_counter[b] != sim_counter[b]) { state_bad++; }
    }
    if (got_max != *std::max_element(sim_n_iters.begin(), sim_n_iters.end())) { state_bad++; }
    std::printf("[compare] adjust state  iter=%u: %zu mismatches (n_iters_vec, counters, max_iters)\n",
                iter,
                state_bad);
    EXPECT_EQ(state_bad, 0u);
  }
  std::printf("[compare] adjust summary b=%ld: %zu (subspace, iteration) adjustments, %zu limits extended\n",
              (long)n_batches,
              n_adjusted,
              n_extended);
  EXPECT_GT(n_adjusted, 0u);  // the test must actually adjust something
}

}  // namespace

// Correctness of adjust_centers_batched, with the extension rule it applies on the GPU, against the
// library's adjust_centers (see check_adjust_centers):
//   ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.AdjustCenters
TEST(PqExperiment, AdjustCenters)
{
  check_adjust_centers(12, 256, 4096, 2, 25, 6);  // PQ-like: pq_len 2, 8 bits
  check_adjust_centers(12, 256, 4096, 8, 25, 6);  // pq_len 8
  check_adjust_centers(1, 256, 4096, 2, 25, 6);   // one subspace
  check_adjust_centers(6, 16, 1024, 4, 25, 6);    // 4 bits
}
