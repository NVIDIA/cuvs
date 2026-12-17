// Experiment harness, tests of the setup steps of the build: build_clusters and the residuals (and the histogram scratch).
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

// Test of the wiring of build_clusters_batched against build_clusters_old (the steps they both have
// so far: the label initialization, calc_centers_and_sizes and predict). Random points, no build.
// The old way is one call per subspace; the batched way is one call for all of them. The centers and
// the sizes are the result of the first two steps and must be the same (up to rounding). The labels
// come from predict: the old code uses the library's predict, which may be TF32 on this GPU, so the
// labels are printed for information and not asserted (the Predict test checks them).
void check_build_clusters(int64_t n_batches, int64_t n_clusters, int64_t n_rows, int64_t dim)
{
  raft::resources handle;
  const int64_t n_total_rows     = n_batches * n_rows;
  const int64_t n_total_clusters = n_batches * n_clusters;

  auto x = raft::make_device_vector<float, int64_t>(handle, n_total_rows * dim);
  raft::random::RngState rng(1234);
  raft::random::normal(handle, rng, x.data_handle(), n_total_rows * dim, 0.0f, 1.0f);

  auto old_centers = raft::make_device_vector<float, int64_t>(handle, n_total_clusters * dim);
  auto old_labels  = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_rows);
  auto old_sizes   = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_clusters);
  auto new_centers = raft::make_device_vector<float, int64_t>(handle, n_total_clusters * dim);
  auto new_labels  = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_rows);
  auto new_sizes   = raft::make_device_vector<uint32_t, int64_t>(handle, n_total_clusters);

  cuvs::cluster::kmeans::balanced_params params;
  params.metric = cuvs::distance::DistanceType::L2Expanded;

  // Old: one call per subspace, on subspace j's slice of every buffer.
  for (int64_t j = 0; j < n_batches; j++) {
    auto x_j = raft::make_device_matrix_view<const float, int64_t>(
      x.data_handle() + j * n_rows * dim, n_rows, dim);
    auto centers_j = raft::make_device_matrix_view<float, int64_t>(
      old_centers.data_handle() + j * n_clusters * dim, n_clusters, dim);
    auto labels_j = raft::make_device_vector_view<uint32_t, int64_t>(
      old_labels.data_handle() + j * n_rows, n_rows);
    auto sizes_j = raft::make_device_vector_view<uint32_t, int64_t>(
      old_sizes.data_handle() + j * n_clusters, n_clusters);
    pqd::build_clusters_old(handle,
                            params,
                            x_j,
                            centers_j,
                            labels_j,
                            sizes_j,
                            cuvs::spatial::knn::detail::utils::mapping<float>{});
  }

  // New: one call for all subspaces.
  auto x_view = raft::make_mdspan<const float, int64_t, raft::row_major, false, true>(
    x.data_handle(), raft::make_extents<int64_t>(n_batches, n_rows, dim));
  auto centers_view = raft::make_mdspan<float, int64_t, raft::row_major, false, true>(
    new_centers.data_handle(), raft::make_extents<int64_t>(n_batches, n_clusters, dim));
  auto labels_view = raft::make_device_matrix_view<uint32_t, int64_t>(
    new_labels.data_handle(), n_batches, n_rows);
  auto sizes_view = raft::make_device_matrix_view<uint32_t, int64_t>(
    new_sizes.data_handle(), n_batches, n_clusters);
  pqd::build_clusters_batched(handle,
                              params,
                              x_view,
                              centers_view,
                              labels_view,
                              sizes_view,
                              cuvs::spatial::knn::detail::utils::mapping<float>{});

  char name[96];
  std::snprintf(name, sizeof(name), "kmeans centers b=%ld k=%ld n=%ld d=%ld",
                (long)n_batches, (long)n_clusters, (long)n_rows, (long)dim);
  auto centers_r = pqd::compare_device(
    handle, new_centers.data_handle(), old_centers.data_handle(), size_t(n_total_clusters * dim));
  pqd::print_compare(name, centers_r);
  EXPECT_EQ(centers_r.n_bad, 0u);

  std::snprintf(name, sizeof(name), "kmeans sizes   b=%ld k=%ld n=%ld d=%ld",
                (long)n_batches, (long)n_clusters, (long)n_rows, (long)dim);
  auto sizes_r = pqd::compare_device(
    handle, new_sizes.data_handle(), old_sizes.data_handle(), size_t(n_total_clusters), 0.0, 0.0);
  pqd::print_compare(name, sizes_r);
  EXPECT_EQ(sizes_r.n_bad, 0u);

  std::snprintf(name, sizeof(name), "kmeans labels  b=%ld k=%ld n=%ld d=%ld (information)",
                (long)n_batches, (long)n_clusters, (long)n_rows, (long)dim);
  pqd::print_compare(name,
                     pqd::compare_device(handle,
                                         new_labels.data_handle(),
                                         old_labels.data_handle(),
                                         size_t(n_total_rows),
                                         0.0,
                                         0.0));
}

// Correctness test for residuals_batched: random inputs (no build). The old way is the per-subspace
// loop of train_per_subset (copy the rotated coarse centers selected by the labels, then one gemm per
// subspace); the batched way is one call. The results must be the same (up to rounding).
// rot_dim = pq_dim * pq_len, and it is at least dim (the rotation pads the data).
void check_residuals(
  int64_t pq_dim, int64_t pq_len, int64_t dim, int64_t n_lists, int64_t pq_n_rows)
{
  raft::resources handle;
  auto stream           = raft::resource::get_cuda_stream(handle);
  const int64_t rot_dim = pq_dim * pq_len;
  ASSERT_GE(rot_dim, dim);

  auto trainset    = raft::make_device_vector<float, int64_t>(handle, pq_n_rows * dim);
  auto labels      = raft::make_device_vector<uint32_t, int64_t>(handle, pq_n_rows);
  auto rotation    = raft::make_device_vector<float, int64_t>(handle, rot_dim * dim);
  auto centers_rot = raft::make_device_vector<float, int64_t>(handle, n_lists * rot_dim);
  raft::random::RngState rng(1234);
  raft::random::normal(handle, rng, trainset.data_handle(), pq_n_rows * dim, 0.0f, 1.0f);
  raft::random::normal(handle, rng, rotation.data_handle(), rot_dim * dim, 0.0f, 1.0f);
  raft::random::normal(handle, rng, centers_rot.data_handle(), n_lists * rot_dim, 0.0f, 1.0f);
  raft::random::uniformInt(handle, rng, labels.view(), uint32_t(0), uint32_t(n_lists));

  // New: one call for all subspaces. Layout [pq_dim, pq_n_rows, pq_len].
  const int64_t total = pq_dim * pq_n_rows * pq_len;
  auto batched        = raft::make_device_vector<float, int64_t>(handle, total);
  pqd::residuals_batched(handle,
                         trainset.data_handle(),
                         labels.data_handle(),
                         rotation.data_handle(),
                         centers_rot.data_handle(),
                         pq_n_rows,
                         dim,
                         rot_dim,
                         pq_dim,
                         batched.data_handle());

  // Old: one subspace at a time, into the same layout.
  auto old_residuals = raft::make_device_vector<float, int64_t>(handle, total);
  for (int64_t j = 0; j < pq_dim; j++) {
    float* old_j = old_residuals.data_handle() + j * pq_n_rows * pq_len;
    cuvs::spatial::knn::detail::utils::copy_selected<float, float, size_t, uint32_t>(
      size_t(pq_n_rows),
      size_t(pq_len),
      centers_rot.data_handle() + pq_len * j,
      labels.data_handle(),
      size_t(rot_dim),
      old_j,
      size_t(pq_len),
      stream);
    float alpha = 1.0;
    float beta  = -1.0;
    raft::linalg::gemm(handle,
                       true,
                       false,
                       int(pq_len),
                       int(pq_n_rows),
                       int(dim),
                       &alpha,
                       rotation.data_handle() + dim * pq_len * j,
                       int(dim),
                       trainset.data_handle(),
                       int(dim),
                       &beta,
                       old_j,
                       int(pq_len),
                       stream.get());
  }

  char name[96];
  std::snprintf(name,
                sizeof(name),
                "residuals pq_dim=%ld len=%ld d=%ld n=%ld",
                (long)pq_dim,
                (long)pq_len,
                (long)dim,
                (long)pq_n_rows);
  auto r = pqd::compare_device(handle, batched.data_handle(), old_residuals.data_handle(), size_t(total));
  pqd::print_compare(name, r);
  EXPECT_EQ(r.n_bad, 0u);
}

}  // namespace

// Correctness of residuals_batched against the per-subspace loop (see check_residuals):
//   ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.Residuals
TEST(PqExperiment, Residuals)
{
  check_residuals(32, 4, 128, 256, 50000);  // PQ-like (the default toy run)
  check_residuals(1, 128, 128, 256, 20000); // one subspace
  check_residuals(32, 4, 100, 64, 10000);   // padded: rot_dim 128 > dim 100
  check_residuals(10, 3, 30, 17, 500);      // odd pq_len, few coarse clusters
  check_residuals(12, 128, 1536, 100, 1000); // long subspaces
  check_residuals(768, 2, 1536, 256, 2000); // many subspaces (pq768 on 1536 dims)
}

// The wiring of build_clusters_batched against build_clusters_old (see check_build_clusters):
//   ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.BuildClusters
TEST(PqExperiment, BuildClusters)
{
  check_build_clusters(32, 256, 20000, 4);  // PQ-like
  check_build_clusters(1, 256, 65536, 4);   // one subspace, the real number of rows
  check_build_clusters(32, 16, 4096, 8);    // 4-bit
  check_build_clusters(4, 64, 100, 3);      // tiny, odd dim
}

// How much scratch CUB's histogram asks for in calc_centers_and_sizes_batched (countLabels,
// kmeans_common.cuh:138): the size query only, as countLabels makes it. Nothing is allocated or run.
// The histogram has n_batches * n_clusters bins and n_batches * n_rows samples:
//   ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.HistogramScratch
TEST(PqExperiment, HistogramScratch)
{
  raft::resources handle;
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  const int64_t n_clusters = 256;
  const int64_t n_rows     = 65536;
  for (int64_t n_batches : {1, 32, 192, 384, 768, 1536}) {
    const int64_t n_bins    = n_batches * n_clusters;
    const int64_t n_samples = n_batches * n_rows;
    size_t bytes            = 0;
    RAFT_CUDA_TRY(cub::DeviceHistogram::HistogramEven(nullptr,
                                                      bytes,
                                                      static_cast<const uint32_t*>(nullptr),
                                                      static_cast<uint32_t*>(nullptr),
                                                      n_bins + 1,
                                                      int64_t(0),
                                                      n_bins,
                                                      n_samples,
                                                      stream));
    std::printf("[info] histogram scratch: n_batches=%ld  bins=%ld  samples=%ld  ->  %.1f MB\n",
                (long)n_batches,
                (long)n_bins,
                (long)n_samples,
                double(bytes) / 1e6);
  }
}
