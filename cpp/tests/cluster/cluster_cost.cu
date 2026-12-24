/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/cluster/kmeans.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/random/make_blobs.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cuda_dev_essentials.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <raft/util/kernel_launch.hpp>
#include <raft/util/reduction.cuh>

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <vector>

namespace cuvs::cluster::kmeans {

enum class Distribution { Uniform, Blobs };

struct ClusterCostInputs {
  Distribution distribution;
  int64_t n_cols;
  int64_t n_clusters;
  bool row_aligned = false;  // 16-byte alignment of row address
};

inline std::ostream& operator<<(std::ostream& os, const ClusterCostInputs& p)
{
  return os << (p.distribution == Distribution::Uniform ? "uniform" : "blobs") << " K=" << p.n_cols
            << " N=" << p.n_clusters << " row_aligned=" << p.row_aligned;
}

__global__ void compute_centroid_norms(const float* c, int64_t N, int64_t K, float* c_norms)
{
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= N) { return; }
  const float* cr = c + i * K;
  float c_norm    = 0;
  for (int64_t j = 0; j < K; j++) {
    c_norm = fmaf(cr[j], cr[j], c_norm);
  }
  c_norms[i] = c_norm;
}

__global__ void reference_distances(const float* x,
                                    const float* c,
                                    const float* c_norms,
                                    int64_t M,
                                    int64_t N,
                                    int64_t K,
                                    float* fp32_distance,
                                    double* fp64_distance)
{
  constexpr int kWarpsPerBlock = 8;
  constexpr int kTileN         = raft::WarpSize;
  constexpr int kTileK         = raft::WarpSize;

  const int warp_id = threadIdx.x / raft::WarpSize;
  const int lane    = raft::laneId();
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_id;
  const float* xr   = row < M ? x + row * K : nullptr;

  __shared__ float s_c[kTileN][kTileK + 1];
  __shared__ float s_c_norm[kTileN];
  __shared__ float s_x[kWarpsPerBlock][kTileK + 1];

  float x_norm = 0;
  if (row < M) {
    for (int64_t j = 0; j < K; j++) {
      x_norm = fmaf(xr[j], xr[j], x_norm);
    }
  }
  float best_fp32  = std::numeric_limits<float>::max();
  double best_fp64 = std::numeric_limits<double>::max();

  // Tile centroids through shared memory so global loads of both x and c are coalesced while
  // preserving the exact j = 0..K-1 fmaf/fma accumulation order for every (row, centroid) pair.
  for (int64_t c0 = 0; c0 < N; c0 += kTileN) {
    if (warp_id == 0) {
      const int64_t ci = c0 + lane;
      s_c_norm[lane]   = ci < N ? c_norms[ci] : 0.0f;
    }
    const int64_t ci = c0 + lane;
    float dot        = 0;
    double direct    = 0;

    for (int64_t k0 = 0; k0 < K; k0 += kTileK) {
      const int tile_k = (K - k0 < kTileK) ? static_cast<int>(K - k0) : kTileK;
#pragma unroll
      for (int cn = warp_id; cn < kTileN; cn += kWarpsPerBlock) {
        const int64_t g_ci = c0 + cn;
        if (g_ci < N && lane < tile_k) { s_c[cn][lane] = c[g_ci * K + k0 + lane]; }
      }
      if (row < M && lane < tile_k) { s_x[warp_id][lane] = xr[k0 + lane]; }
      __syncthreads();

      if (row < M && ci < N) {
        for (int jj = 0; jj < tile_k; ++jj) {
          const float xv    = s_x[warp_id][jj];
          const float cv    = s_c[lane][jj];
          dot               = fmaf(xv, cv, dot);
          const double diff = double(xv) - double(cv);
          direct            = fma(diff, diff, direct);
        }
      }
      __syncthreads();
    }

    if (row < M && ci < N) {
      // FP32 baseline uses expanded formula (|x|^2 + |c|^2 - 2 x.c)
      best_fp32 = fminf(best_fp32, fmaxf(x_norm + s_c_norm[lane] - 2.0f * dot, 0.0f));
      // groundtruth FP64 uses more-precise canonical formula (x - c)^2
      best_fp64 = fmin(best_fp64, direct);
    }
  }

  if (row >= M) { return; }
  // best centroid per warp
  best_fp32 = raft::warpReduce(best_fp32, raft::min_op{});
  best_fp64 = raft::warpReduce(best_fp64, raft::min_op{});
  if (lane == 0) {
    fp32_distance[row] = best_fp32;
    fp64_distance[row] = best_fp64;
  }
}

/** Pairwise sum in a fixed order (the same addition tree on every GPU), accumulated in T. */
template <typename T>
T pairwise_sum(const T* v, std::size_t n)
{
  if (n <= 8) {
    T total{0};
    for (std::size_t i = 0; i < n; i++) {
      total += v[i];
    }
    return total;
  }
  return pairwise_sum(v, n / 2) + pairwise_sum(v + n / 2, n - n / 2);
}

/** Relative errors of the cluster_cost API and of the native FP32 baseline against FP64. */
struct CostErrors {
  double api;
  double fp32;
};

CostErrors cost_errors(raft::resources const& handle, const ClusterCostInputs& p, uint64_t seed)
{
  const int64_t M = 10000, K = p.n_cols, N = p.n_clusters;

  // Initialize X and C, either uniformly or as blobs.
  auto x_buf = raft::make_device_vector<float, int64_t>(handle, M * K + 1);
  auto x     = raft::make_device_matrix_view<float, int64_t>(
    x_buf.data_handle() + (p.row_aligned ? 0 : 1), M, K);
  auto c = raft::make_device_matrix<float, int64_t>(handle, N, K);
  raft::random::RngState rng(seed);
  // Uniform C
  raft::random::uniform(handle, rng, c.data_handle(), N * K, -10.0f, 10.0f);
  if (p.distribution == Distribution::Uniform) {
    // Uniform X
    raft::random::uniform(handle, rng, x.data_handle(), M * K, -10.0f, 10.0f);
  } else {
    // Blobs X
    auto labels = raft::make_device_vector<int64_t, int64_t>(handle, M);
    raft::random::make_blobs<float, int64_t>(handle,
                                             x,
                                             labels.view(),
                                             N,
                                             std::make_optional(c.view()),
                                             std::nullopt,
                                             1.0f,
                                             true,
                                             -10.0f,
                                             10.0f,
                                             seed);
  }

  // Ground truth and the native FP32 baseline
  auto c_norms          = raft::make_device_vector<float, int64_t>(handle, N);
  auto distance         = raft::make_device_vector<float, int64_t>(handle, M);
  auto fp64_distance    = raft::make_device_vector<double, int64_t>(handle, M);
  constexpr int threads = 256;
  raft::launch_kernel(handle,
                      static_cast<unsigned>(raft::ceildiv<int64_t>(N, threads)),
                      threads,
                      compute_centroid_norms,
                      c.data_handle(),
                      N,
                      K,
                      c_norms.data_handle());
  raft::launch_kernel(handle,
                      static_cast<unsigned>(raft::ceildiv<int64_t>(M, threads / raft::WarpSize)),
                      threads,
                      reference_distances,
                      x.data_handle(),
                      c.data_handle(),
                      c_norms.data_handle(),
                      M,
                      N,
                      K,
                      distance.data_handle(),
                      fp64_distance.data_handle());
  auto stream = raft::resource::get_cuda_stream(handle);
  std::vector<double> host_fp64(M);
  std::vector<float> host_fp32(M);
  raft::copy(host_fp64.data(), fp64_distance.data_handle(), M, stream);
  raft::copy(host_fp32.data(), distance.data_handle(), M, stream);
  raft::resource::sync_stream(handle);
  const double truth = pairwise_sum(host_fp64.data(), host_fp64.size());
  EXPECT_GT(truth, 0.0);
  const double fp32_cost = double(pairwise_sum(host_fp32.data(), host_fp32.size()));
  float api_cost         = 0;
  cluster_cost(handle,
               raft::make_const_mdspan(x),
               raft::make_const_mdspan(c.view()),
               raft::make_host_scalar_view(&api_cost));

  return {std::abs(api_cost - truth) / truth, std::abs(fp32_cost - truth) / truth};
}

class ClusterCostTest : public ::testing::TestWithParam<ClusterCostInputs> {
 public:
  static void SetUpTestSuite() { suite_handle_ = std::make_unique<raft::device_resources>(); }
  static void TearDownTestSuite() { suite_handle_.reset(); }

 protected:
  void run()
  {
    const auto p      = GetParam();
    const auto errors = cost_errors(*suite_handle_, p, 42);
    // Tolerance dictates the maximum cluster cost error against the native FP32 baseline.
    const double tolerance = p.distribution == Distribution::Uniform ? 6e-7 : 3e-7;
    EXPECT_LE(errors.api, errors.fp32 + tolerance)
      << "cluster_cost: " << errors.api << " vs native FP32 " << errors.fp32;
  }

 private:
  static inline std::unique_ptr<raft::device_resources> suite_handle_{};
};

TEST_P(ClusterCostTest, MaxPrecisionLossAgainstNativeFP32) { run(); }

const std::vector<ClusterCostInputs> cluster_cost_inputs = [] {
  std::vector<ClusterCostInputs> inputs;
  for (auto distribution : {Distribution::Uniform, Distribution::Blobs}) {
    for (int64_t K : {4, 16, 64, 256}) {
      for (int64_t N : {100, 1000, 10000}) {
        inputs.push_back({distribution, K, N, true});
      }
    }
  }
  // Misaligned tests: falls back to non-cutile backends. Inefficient GEMM, so keep test small.
  inputs.push_back({Distribution::Blobs, 4, 1000, false});
  inputs.push_back({Distribution::Blobs, 64, 1000, false});
  return inputs;
}();

INSTANTIATE_TEST_SUITE_P(ClusterCostTests,
                         ClusterCostTest,
                         ::testing::ValuesIn(cluster_cost_inputs));

/** Errors of cluster_cost and of the native FP32 baseline over 5 seeds and a grid of K and N. */
std::vector<CostErrors> errors_over_seeds(Distribution distribution)
{
  raft::device_resources handle;
  std::vector<CostErrors> errors;
  for (uint64_t seed = 1; seed <= 5; seed++) {
    for (int64_t K : {4, 16, 64, 256}) {
      for (int64_t N : {100, 1000}) {
        errors.push_back(cost_errors(handle, {distribution, K, N, true}, seed));
      }
    }
  }
  return errors;
}

TEST(ClusterCostBlobs, WinsMoreOftenThanNativeFp32)
{
  int wins = 0, losses = 0;
  for (const auto& errors : errors_over_seeds(Distribution::Blobs)) {
    wins += errors.api < errors.fp32;
    losses += errors.api > errors.fp32;
  }
  EXPECT_GE(wins, 3 * losses) << wins << " wins, " << losses << " losses";
}

}  // namespace cuvs::cluster::kmeans
