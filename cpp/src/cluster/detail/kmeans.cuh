/*
 * SPDX-FileCopyrightText: Copyright (c) 2020-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../core/nvtx.hpp"
#include "../../distance/detail/refine_distance.cuh"
#include "../../neighbors/detail/ann_utils.cuh"
#include "kmeans_ann_assignment_core.cuh"
#include "kmeans_batch_loader.cuh"
#include "kmeans_common.cuh"
#include "kmeans_fp16_input.cuh"

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/distance/distance.hpp>

#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/mdarray.hpp>
#include <raft/core/mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/pinned_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/map_then_reduce.cuh>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/reduce.cuh>
#include <raft/linalg/reduce_cols_by_key.cuh>
#include <raft/matrix/gather.cuh>
#include <raft/matrix/init.cuh>
#include <raft/matrix/sample_rows.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <ctime>
#include <limits>
#include <optional>
#include <random>
#include <type_traits>

namespace cuvs::cluster::kmeans::detail {

static const std::string CUVS_NAME = "cuvs";

template <typename DataT, typename IndexT>
void cluster_cost(
  raft::resources const& handle,
  raft::device_matrix_view<const DataT, IndexT> X,
  raft::device_matrix_view<const DataT, IndexT> centroids,
  raft::device_scalar_view<DataT> cost,
  raft::device_vector_view<const DataT, IndexT> norms,
  raft::device_vector_view<DataT, IndexT> distances,
  rmm::device_uvector<DataT>& distance_buffer,
  rmm::device_uvector<char>& workspace,
  int batch_samples,
  int batch_centroids,
  std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weight = std::nullopt,
  std::optional<raft::device_vector_view<const DataT, IndexT>> tf32_norms    = std::nullopt)
{
  auto n_samples = static_cast<IndexT>(X.extent(0));
  RAFT_EXPECTS(norms.extent(0) >= n_samples, "Cached norms must cover the input rows");
  norms     = raft::make_device_vector_view<const DataT, IndexT>(norms.data_handle(), n_samples);
  distances = raft::make_device_vector_view<DataT, IndexT>(distances.data_handle(), n_samples);

  minClusterDistanceCompute<DataT, IndexT>(
    handle,
    X,
    raft::make_device_matrix_view<DataT, IndexT>(
      const_cast<DataT*>(centroids.data_handle()), centroids.extent(0), centroids.extent(1)),
    distances,
    norms,
    distance_buffer,
    cuvs::distance::DistanceType::L2Expanded,
    batch_samples,
    batch_centroids,
    workspace,
    tf32_norms,
    /*accurate_distances=*/true);

  if (sample_weight.has_value()) {
    raft::linalg::map(
      handle, distances, raft::mul_op{}, raft::make_const_mdspan(distances), sample_weight.value());
  }
  computeClusterCost(handle, distances, workspace, cost, raft::identity_op{}, raft::add_op{});
}

template <typename InputT, typename DataT, typename IndexT>
void cluster_cost_from_labels(
  raft::resources const& handle,
  raft::device_matrix_view<const InputT, IndexT> X,
  raft::device_matrix_view<const DataT, IndexT> centroids,
  const IndexT* labels,
  raft::device_scalar_view<DataT> cost,
  raft::device_vector_view<DataT, IndexT> distances,
  rmm::device_uvector<char>& workspace,
  std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weight = std::nullopt)
{
  const IndexT n_samples = X.extent(0);
  distances = raft::make_device_vector_view<DataT, IndexT>(distances.data_handle(), n_samples);
  cuvs::distance::detail::refine_distance(
    handle,
    X.data_handle(),
    centroids.data_handle(),
    labels,
    distances.data_handle(),
    n_samples,
    X.extent(1),
    /*sqrt=*/false,
    sample_weight.has_value() ? sample_weight->data_handle() : nullptr);
  computeClusterCost(handle, distances, workspace, cost, raft::identity_op{}, raft::add_op{});
}

// =========================================================
// Init functions
// =========================================================

// Selects 'n_clusters' samples randomly from X
template <typename DataT, typename IndexT>
void initRandom(raft::resources const& handle,
                const cuvs::cluster::kmeans::params& params,
                raft::device_matrix_view<const DataT, IndexT> X,
                raft::device_matrix_view<DataT, IndexT> centroids)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("initRandom");
  auto n_clusters = params.n_clusters;
  cuvs::cluster::kmeans::detail::shuffleAndGather<DataT, IndexT>(
    handle, X, centroids, n_clusters, params.rng_state.seed);
}

/*
 * @brief Selects 'n_clusters' samples from the input X using kmeans++ algorithm.

 * @note  This is the algorithm described in
 *        "k-means++: the advantages of careful seeding". 2007, Arthur, D. and Vassilvitskii, S.
 *        ACM-SIAM symposium on Discrete algorithms.
 *
 * Scalable kmeans++ pseudocode
 * 1: C = sample a point uniformly at random from X
 * 2: while |C| < k
 * 3:   Sample x in X with probability p_x = d^2(x, C) / phi_X (C)
 * 4:   C = C U {x}
 * 5: end for
 *
 * When sample_weight is given, every x counts w_x times: step 1 samples x with probability
 * w_x / sum(w), step 3 with probability w_x d^2(x, C) / sum_y w_y d^2(y, C).
 */
template <typename DataT, typename IndexT>
void kmeansPlusPlus(
  raft::resources const& handle,
  const cuvs::cluster::kmeans::params& params,
  raft::device_matrix_view<const DataT, IndexT> X,
  raft::device_matrix_view<DataT, IndexT> centroidsRawData,
  rmm::device_uvector<char>& workspace,
  std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weight = std::nullopt)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("kmeansPlusPlus");
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  auto n_samples      = X.extent(0);
  auto n_features     = X.extent(1);
  auto n_clusters     = params.n_clusters;
  auto metric         = params.metric;

  RAFT_EXPECTS(!sample_weight.has_value() || sample_weight->extent(0) == n_samples,
               "invalid parameter (sample_weight!=n_samples)");

  // number of seeding trials for each center (except the first)
  auto n_trials = 2 + static_cast<int>(std::ceil(log(n_clusters)));

  RAFT_LOG_DEBUG(
    "Run sequential k-means++ to select %d centroids from %d input samples "
    "(%d seeding trials per iterations)",
    n_clusters,
    n_samples,
    n_trials);

  auto dataBatchSize = getDataBatchSize(params.batch_samples, n_samples);

  // temporary buffers
  auto indices            = raft::make_device_vector<IndexT, IndexT>(handle, n_trials);
  auto centroidCandidates = raft::make_device_matrix<DataT, IndexT>(handle, n_trials, n_features);
  auto costPerCandidate   = raft::make_device_vector<DataT, IndexT>(handle, n_trials);
  auto minClusterDistance = raft::make_device_vector<DataT, IndexT>(handle, n_samples);
  auto distBuffer         = raft::make_device_matrix<DataT, IndexT>(handle, n_trials, n_samples);
  auto normalizedWeight =
    raft::make_device_vector<DataT, IndexT>(handle, sample_weight.has_value() ? n_samples : 0);
  auto weightedMinClusterDistance =
    raft::make_device_vector<DataT, IndexT>(handle, sample_weight.has_value() ? n_samples : 0);

  rmm::device_uvector<DataT> L2NormBuf_OR_DistBuf(0, stream);
  rmm::device_scalar<DataT> clusterCost(stream);
  rmm::device_scalar<cub::KeyValuePair<int, DataT>> minClusterIndexAndDistance(stream);

  // Device and matrix views
  raft::device_vector_view<IndexT, IndexT> indices_view(indices.data_handle(), n_trials);
  auto const_weights_view           = raft::make_const_mdspan(minClusterDistance.view());
  auto const_normalized_weight_view = raft::make_const_mdspan(normalizedWeight.view());
  auto sampling_weights_view        = sample_weight.has_value()
                                        ? raft::make_const_mdspan(weightedMinClusterDistance.view())
                                        : const_weights_view;
  const DataT* weight_ptr = sample_weight.has_value() ? normalizedWeight.data_handle() : nullptr;
  auto const_indices_view =
    raft::make_device_vector_view<const IndexT, IndexT>(indices.data_handle(), n_trials);
  auto const_X_view =
    raft::make_device_matrix_view<const DataT, IndexT>(X.data_handle(), n_samples, n_features);
  raft::device_matrix_view<DataT, IndexT> candidates_view(
    centroidCandidates.data_handle(), n_trials, n_features);

  // L2 norm of X: ||c||^2
  auto L2NormX   = raft::make_device_vector<DataT, IndexT>(handle, n_samples);
  auto Tf32NormX = raft::make_device_vector<DataT, IndexT>(
    handle, kmeans_may_require_tf32_norms_v<DataT> ? n_samples : IndexT{0});
  std::optional<raft::device_vector_view<const DataT, IndexT>> tf32_normx_view = std::nullopt;
  const bool needs_norms = metric == cuvs::distance::DistanceType::L2Expanded ||
                           metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                           metric == cuvs::distance::DistanceType::CosineExpanded;
  if (needs_norms) {
    bool use_tf32_norms = false;
    if constexpr (kmeans_may_require_tf32_norms_v<DataT>) {
      const auto plan = probe_kmeans_top_1_nn(handle,
                                              X.data_handle(),
                                              centroidsRawData.data_handle(),
                                              n_samples,
                                              static_cast<IndexT>(n_clusters),
                                              n_features,
                                              metric,
                                              params.batch_samples,
                                              params.batch_centroids,
                                              cuvs::distance::detail::Top1nnBackend::Auto,
                                              false);
      use_tf32_norms =
        plan.available && plan.norm_policy == cuvs::distance::detail::Top1nnNormPolicy::Tf32;
    }
    if constexpr (kmeans_may_require_tf32_norms_v<DataT>) {
      if (use_tf32_norms) {
        compute_fp32_tf32_norms(handle,
                                X,
                                L2NormX.view(),
                                Tf32NormX.view(),
                                metric == cuvs::distance::DistanceType::CosineExpanded);
        tf32_normx_view = raft::make_const_mdspan(Tf32NormX.view());
      } else {
        raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
          handle, X, L2NormX.view());
      }
    } else {
      raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(handle, X, L2NormX.view());
    }
  }

  raft::random::RngState rng(params.rng_state.seed, params.rng_state.type);
  std::mt19937 gen(params.rng_state.seed);
  std::uniform_int_distribution<> dis(0, n_samples - 1);

  if (sample_weight.has_value()) {
    auto d_wt_sum = raft::make_device_scalar<DataT>(handle, DataT{0});
    weightSum(handle, *sample_weight, d_wt_sum.view(), true);
    const DataT* d_wt_sum_ptr = d_wt_sum.data_handle();
    raft::linalg::map(
      handle,
      normalizedWeight.view(),
      [n_samples, d_wt_sum_ptr] __device__(DataT w) {
        return w / *d_wt_sum_ptr * static_cast<DataT>(n_samples);
      },
      *sample_weight);
  }

  // <<< Step-1 >>>: C <-- sample a point uniformly (or proportionally to sample_weight) from X
  IndexT initialCentroidIdx = 0;
  if (sample_weight.has_value()) {
    raft::random::discrete(handle,
                           rng,
                           raft::make_device_vector_view<IndexT, IndexT>(indices.data_handle(), 1),
                           const_normalized_weight_view);
    raft::copy(handle,
               raft::make_host_scalar_view(&initialCentroidIdx),
               raft::make_device_scalar_view(indices.data_handle()));
    raft::resource::sync_stream(handle);
  } else {
    initialCentroidIdx = dis(gen);
  }
  auto initialCentroid = raft::make_device_matrix_view<const DataT, IndexT>(
    X.data_handle() + initialCentroidIdx * n_features, 1, n_features);
  int n_clusters_picked = 1;

  // store the chosen centroid in the buffer
  raft::copy(handle,
             raft::make_device_vector_view(centroidsRawData.data_handle(), initialCentroid.size()),
             raft::make_device_vector_view(initialCentroid.data_handle(), initialCentroid.size()));

  //  C = initial set of centroids
  auto centroids = raft::make_device_matrix_view<DataT, IndexT>(
    centroidsRawData.data_handle(), initialCentroid.extent(0), initialCentroid.extent(1));
  // <<< End of Step-1 >>>

  // Calculate cluster distance, d^2(x, C), for all the points x in X to the nearest centroid
  cuvs::cluster::kmeans::detail::minClusterDistanceCompute<DataT, IndexT>(handle,
                                                                          X,
                                                                          centroids,
                                                                          minClusterDistance.view(),
                                                                          L2NormX.view(),
                                                                          L2NormBuf_OR_DistBuf,
                                                                          params.metric,
                                                                          params.batch_samples,
                                                                          params.batch_centroids,
                                                                          workspace,
                                                                          tf32_normx_view);

  RAFT_LOG_DEBUG(" k-means++ - Sampled %d/%d centroids", n_clusters_picked, n_clusters);

  // <<<< Step-2 >>> : while |C| < k
  while (n_clusters_picked < n_clusters) {
    // <<< Step-3 >>> : Sample x in X with probability p_x = d^2(x, C) / phi_X (C)
    // Choose 'n_trials' centroid candidates from X with probability proportional to the squared
    // distance to the nearest existing cluster

    if (sample_weight.has_value()) {
      raft::linalg::map(handle,
                        weightedMinClusterDistance.view(),
                        raft::mul_op{},
                        const_weights_view,
                        const_normalized_weight_view);
    }
    raft::random::discrete(handle, rng, indices_view, sampling_weights_view);
    raft::matrix::gather(handle, const_X_view, const_indices_view, candidates_view);

    // Calculate pairwise distance between X and the centroid candidates
    // Output - pwd [n_trials x n_samples]
    auto pwd = distBuffer.view();
    cuvs::cluster::kmeans::detail::pairwise_distance_kmeans<DataT, IndexT>(
      handle, centroidCandidates.view(), X, pwd, metric);

    // Update nearest cluster distance for each centroid candidate
    // Note pwd and minDistBuf points to same buffer which currently holds pairwise distance values.
    // Outputs minDistanceBuf[n_trials x n_samples] where minDistance[i, :] contains updated
    // minClusterDistance that includes candidate-i
    auto minDistBuf = distBuffer.view();
    raft::linalg::matrix_vector_op<raft::Apply::ALONG_ROWS>(
      handle,
      raft::make_const_mdspan(pwd),
      raft::make_const_mdspan(minClusterDistance.view()),
      minDistBuf,
      raft::min_op{});

    // Calculate costPerCandidate[n_trials] where costPerCandidate[i] is the cluster cost when using
    // centroid candidate-i
    raft::linalg::reduce<raft::Apply::ALONG_ROWS>(
      handle,
      raft::make_device_matrix_view<const DataT, IndexT, raft::row_major>(
        minDistBuf.data_handle(), minDistBuf.extent(0), minDistBuf.extent(1)),
      raft::make_device_vector_view<DataT, IndexT>(costPerCandidate.data_handle(),
                                                   minDistBuf.extent(0)),
      static_cast<DataT>(0),
      false,
      [weight_ptr] __device__(DataT d, IndexT j) {
        return weight_ptr == nullptr ? d : d * weight_ptr[j];
      });

    // Greedy Choice - Choose the candidate that has minimum cluster cost
    // ArgMin operation below identifies the index of minimum cost in costPerCandidate
    {
      // Determine temporary device storage requirements
      size_t temp_storage_bytes = 0;
      cub::DeviceReduce::ArgMin(nullptr,
                                temp_storage_bytes,
                                costPerCandidate.data_handle(),
                                minClusterIndexAndDistance.data(),
                                costPerCandidate.extent(0),
                                stream);

      // Allocate temporary storage
      workspace.resize(temp_storage_bytes, stream);

      // Run argmin-reduction
      cub::DeviceReduce::ArgMin(workspace.data(),
                                temp_storage_bytes,
                                costPerCandidate.data_handle(),
                                minClusterIndexAndDistance.data(),
                                costPerCandidate.extent(0),
                                stream);

      int bestCandidateIdx = -1;
      raft::copy(handle,
                 raft::make_host_scalar_view(&bestCandidateIdx),
                 raft::make_device_scalar_view(&minClusterIndexAndDistance.data()->key));
      raft::resource::sync_stream(handle);
      /// <<< End of Step-3 >>>

      /// <<< Step-4 >>>: C = C U {x}
      // Update minimum cluster distance corresponding to the chosen centroid candidate
      raft::copy(handle,
                 raft::make_device_vector_view(minClusterDistance.data_handle(), n_samples),
                 raft::make_device_vector_view(
                   minDistBuf.data_handle() + bestCandidateIdx * n_samples, n_samples));

      raft::copy(handle,
                 raft::make_device_vector_view(
                   centroidsRawData.data_handle() + n_clusters_picked * n_features, n_features),
                 raft::make_device_vector_view(
                   centroidCandidates.data_handle() + bestCandidateIdx * n_features, n_features));

      ++n_clusters_picked;
      /// <<< End of Step-4 >>>
    }

    RAFT_LOG_DEBUG(" k-means++ - Sampled %d/%d centroids", n_clusters_picked, n_clusters);
  }  /// <<<< Step-5 >>>
}

template <typename InputT, typename IndexT>
IndexT kmeans_padded_features(raft::resources const& handle,
                              const cuvs::cluster::kmeans::params& pams,
                              const InputT* X,
                              IndexT n_samples,
                              IndexT n_features,
                              bool single_pass)
{
  constexpr IndexT kPitch = 16 / sizeof(InputT);
  if (!pams.auto_pad_features || n_features % kPitch == 0) { return 0; }

  constexpr bool is_float = std::is_same_v<InputT, float>;
  constexpr bool is_half  = std::is_same_v<InputT, half>;
  if constexpr (!is_float && !is_half) {
    // TODO support fp8/int8
    return 0;
  } else {
    constexpr int64_t kMaxFullDimFeatures   = 128;
    constexpr int kMinPaddedClusters        = 200;
    constexpr int kMinSinglePassClusters    = 500;
    constexpr int64_t kMinSinglePassSamples = 250000;
    constexpr int64_t kMinSinglePassWork    = 30000000;  // n_samples * n_clusters
    const IndexT padded                     = raft::round_up_safe<IndexT>(n_features, kPitch);
    const auto n_rows                       = static_cast<int64_t>(n_samples);
    // Skip padding if padded X or centroids would overflow IndexT (divide to avoid overflow).
    const auto max_rows = static_cast<int64_t>(std::numeric_limits<IndexT>::max() / padded);
    if (n_rows > max_rows || static_cast<int64_t>(pams.n_clusters) > max_rows) { return 0; }
    // Up to kMaxFullDimFeatures, always pad.
    // Above that, only pad if num clusters is large enough to justify the extra memory and compute.
    if (is_float && padded > kMaxFullDimFeatures &&
        pams.n_clusters < (single_pass ? kMinSinglePassClusters : kMinPaddedClusters)) {
      return 0;
    }
    if (is_float && single_pass && n_rows < kMinSinglePassSamples &&
        n_rows * pams.n_clusters < kMinSinglePassWork) {
      return 0;
    }
    // Only pad if backend is Cutile
    const auto plan = probe_kmeans_top_1_nn(handle,
                                            X,
                                            X,
                                            n_samples,
                                            static_cast<IndexT>(pams.n_clusters),
                                            padded,
                                            pams.metric,
                                            pams.batch_samples,
                                            pams.batch_centroids,
                                            cuvs::distance::detail::Top1nnBackend::Auto);
    return plan.available && plan.backend == cuvs::distance::detail::Top1nnBackend::Cutile
             ? padded
             : IndexT{0};
  }
}

template <typename DataT, typename IndexT>
void copy_columns(raft::resources const& handle,
                  raft::device_matrix_view<const DataT, IndexT> src,
                  raft::device_matrix_view<DataT, IndexT> dst)
{
  const int64_t src_cols = src.extent(1);
  const int64_t dst_cols = dst.extent(1);
  const DataT* in        = src.data_handle();
  raft::linalg::map_offset(
    handle,
    raft::make_device_vector_view<DataT, int64_t>(dst.data_handle(), dst.size()),
    [in, src_cols, dst_cols] __device__(int64_t i) {
      const int64_t row = i / dst_cols;
      const int64_t col = i % dst_cols;
      return col < src_cols ? in[row * src_cols + col] : static_cast<DataT>(0.0f);
    });
}

template <typename DataT, typename IndexT>
auto make_padded_copy(raft::resources const& handle,
                      raft::device_matrix_view<const DataT, IndexT> X,
                      IndexT padded)
{
  auto X_padded = raft::make_device_mdarray<DataT, IndexT, raft::row_major>(
    handle,
    raft::resource::get_large_workspace_resource_ref(handle),
    raft::make_extents<IndexT>(X.extent(0), padded));
  copy_columns(handle, X, X_padded.view());
  return X_padded;
}

template <typename DataT,
          typename IndexT,
          typename Accessor,
          typename InputT         = DataT,
          typename WeightAccessor = Accessor>
void kmeans_fit(
  raft::resources const& handle,
  const cuvs::cluster::kmeans::params& pams,
  raft::mdspan<const InputT, raft::matrix_extent<IndexT>, raft::row_major, Accessor> X,
  std::optional<
    raft::mdspan<const DataT, raft::vector_extent<IndexT>, raft::layout_right, WeightAccessor>>
    sample_weight,
  raft::device_matrix_view<DataT, IndexT> centroids,
  raft::host_scalar_view<DataT> inertia,
  raft::host_scalar_view<IndexT> n_iter,
  std::optional<std::reference_wrapper<rmm::device_uvector<char>>> workspace = std::nullopt);

/*
 * @brief Selects 'n_clusters' samples from X using scalable kmeans++ algorithm.

 * @note  This is the algorithm described in
 *        "Scalable K-Means++", 2012, Bahman Bahmani, Benjamin Moseley,
 *         Andrea Vattani, Ravi Kumar, Sergei Vassilvitskii,
 *         https://arxiv.org/abs/1203.6402

 * Scalable kmeans++ pseudocode
 * 1: C = sample a point uniformly at random from X
 * 2: psi = phi_X (C)
 * 3: for O( log(psi) ) times do
 * 4:   C' = sample each point x in X independently with probability
 *           p_x = l * (d^2(x, C) / phi_X (C) )
 * 5:   C = C U C'
 * 6: end for
 * 7: For x in C, set w_x to be the number of points in X closer to x than any
 * other point in C
 * 8: Recluster the weighted points in C into k clusters

 * TODO: Resizing is needed to use mdarray instead of rmm::device_uvector

 */
template <typename DataT, typename IndexT>
void initScalableKMeansPlusPlus(raft::resources const& handle,
                                const cuvs::cluster::kmeans::params& params,
                                raft::device_matrix_view<const DataT, IndexT> X,
                                raft::device_matrix_view<DataT, IndexT> centroidsRawData,
                                rmm::device_uvector<char>& workspace)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "initScalableKMeansPlusPlus");
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  auto n_samples      = X.extent(0);
  auto n_features     = X.extent(1);
  auto n_clusters     = params.n_clusters;
  auto metric         = params.metric;

  raft::random::RngState rng(params.rng_state.seed, params.rng_state.type);

  // <<<< Step-1 >>> : C <- sample a point uniformly at random from X
  std::mt19937 gen(params.rng_state.seed);
  std::uniform_int_distribution<> dis(0, n_samples - 1);

  auto cIdx            = dis(gen);
  auto initialCentroid = raft::make_device_matrix_view<const DataT, IndexT>(
    X.data_handle() + cIdx * n_features, 1, n_features);

  // flag the sample that is chosen as initial centroid
  std::vector<uint8_t> h_isSampleCentroid(n_samples);
  std::fill(h_isSampleCentroid.begin(), h_isSampleCentroid.end(), 0);
  h_isSampleCentroid[cIdx] = 1;

  // device buffer to flag the sample that is chosen as initial centroid
  auto isSampleCentroid = raft::make_device_vector<uint8_t, IndexT>(handle, n_samples);

  raft::copy(handle,
             raft::make_device_vector_view(isSampleCentroid.data_handle(), isSampleCentroid.size()),
             raft::make_host_vector_view(h_isSampleCentroid.data(), isSampleCentroid.size()));

  rmm::device_uvector<DataT> centroidsBuf(initialCentroid.size(), stream);

  // reset buffer to store the chosen centroid
  raft::copy(handle,
             raft::make_device_vector_view(centroidsBuf.data(), initialCentroid.size()),
             raft::make_device_vector_view(initialCentroid.data_handle(), initialCentroid.size()));

  auto potentialCentroids = raft::make_device_matrix_view<DataT, IndexT>(
    centroidsBuf.data(), initialCentroid.extent(0), initialCentroid.extent(1));
  // <<< End of Step-1 >>>

  // temporary buffer to store L2 norm of centroids or distance matrix,
  // destructor releases the resource
  rmm::device_uvector<DataT> L2NormBuf_OR_DistBuf(0, stream);

  // L2 norm of X: ||x||^2
  auto L2NormX   = raft::make_device_vector<DataT, IndexT>(handle, n_samples);
  auto Tf32NormX = raft::make_device_vector<DataT, IndexT>(
    handle, kmeans_may_require_tf32_norms_v<DataT> ? n_samples : IndexT{0});
  std::optional<raft::device_vector_view<const DataT, IndexT>> tf32_normx_view = std::nullopt;
  const bool needs_norms = metric == cuvs::distance::DistanceType::L2Expanded ||
                           metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                           metric == cuvs::distance::DistanceType::CosineExpanded;
  if (needs_norms) {
    bool use_tf32_norms = false;
    if constexpr (kmeans_may_require_tf32_norms_v<DataT>) {
      const auto plan = probe_kmeans_top_1_nn(handle,
                                              X.data_handle(),
                                              centroidsRawData.data_handle(),
                                              n_samples,
                                              static_cast<IndexT>(n_clusters),
                                              n_features,
                                              metric,
                                              params.batch_samples,
                                              params.batch_centroids,
                                              cuvs::distance::detail::Top1nnBackend::Auto,
                                              false);
      use_tf32_norms =
        plan.available && plan.norm_policy == cuvs::distance::detail::Top1nnNormPolicy::Tf32;
    }
    if constexpr (kmeans_may_require_tf32_norms_v<DataT>) {
      if (use_tf32_norms) {
        compute_fp32_tf32_norms(handle,
                                X,
                                L2NormX.view(),
                                Tf32NormX.view(),
                                metric == cuvs::distance::DistanceType::CosineExpanded);
        tf32_normx_view = raft::make_const_mdspan(Tf32NormX.view());
      } else {
        raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
          handle, X, L2NormX.view());
      }
    } else {
      raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(handle, X, L2NormX.view());
    }
  }

  auto minClusterDistanceVec = raft::make_device_vector<DataT, IndexT>(handle, n_samples);
  auto uniformRands          = raft::make_device_vector<DataT, IndexT>(handle, n_samples);
  rmm::device_scalar<DataT> clusterCost(stream);

  // <<< Step-2 >>>: psi <- phi_X (C)
  cuvs::cluster::kmeans::detail::minClusterDistanceCompute<DataT, IndexT>(
    handle,
    X,
    potentialCentroids,
    minClusterDistanceVec.view(),
    L2NormX.view(),
    L2NormBuf_OR_DistBuf,
    params.metric,
    params.batch_samples,
    params.batch_centroids,
    workspace,
    tf32_normx_view);

  // compute partial cluster cost from the samples in rank
  cuvs::cluster::kmeans::detail::computeClusterCost(
    handle,
    minClusterDistanceVec.view(),
    workspace,
    raft::make_device_scalar_view(clusterCost.data()),
    raft::identity_op{},
    raft::add_op{});

  auto psi = clusterCost.value(stream);

  // <<< End of Step-2 >>>

  // Scalable kmeans++ paper claims 8 rounds is sufficient
  raft::resource::sync_stream(handle, stream);
  int niter = std::min(8, (int)ceil(log(psi)));
  RAFT_LOG_DEBUG("KMeans||: psi = %g, log(psi) = %g, niter = %d ", psi, log(psi), niter);

  auto newMinClusterDistanceVec = raft::make_device_vector<DataT, IndexT>(handle, n_samples);

  // <<<< Step-3 >>> : for O( log(psi) ) times do
  for (int iter = 0; iter < niter; ++iter) {
    RAFT_LOG_DEBUG("KMeans|| - Iteration %d: # potential centroids sampled - %d",
                   iter,
                   potentialCentroids.extent(0));

    // <<<< Step-4 >>> : Sample each point x in X independently and identify new
    // potentialCentroids
    raft::random::uniform(
      handle, rng, uniformRands.data_handle(), uniformRands.extent(0), (DataT)0, (DataT)1);

    cuvs::cluster::kmeans::detail::SamplingOp<DataT, IndexT> select_op(
      psi,
      params.oversampling_factor,
      n_clusters,
      uniformRands.data_handle(),
      isSampleCentroid.data_handle());

    rmm::device_uvector<DataT> CpRaw(0, stream);
    cuvs::cluster::kmeans::detail::sampleCentroids<DataT, IndexT>(handle,
                                                                  X,
                                                                  minClusterDistanceVec.view(),
                                                                  isSampleCentroid.view(),
                                                                  select_op,
                                                                  CpRaw,
                                                                  workspace);
    auto Cp = raft::make_device_matrix_view<DataT, IndexT>(
      CpRaw.data(), CpRaw.size() / n_features, n_features);
    /// <<<< End of Step-4 >>>>

    /// <<<< Step-5 >>> : C = C U C'
    // append the data in Cp to the buffer holding the potentialCentroids
    centroidsBuf.resize(centroidsBuf.size() + Cp.size(), stream);
    raft::copy(handle,
               raft::make_device_vector_view(centroidsBuf.data() + centroidsBuf.size() - Cp.size(),
                                             Cp.size()),
               raft::make_device_vector_view(Cp.data_handle(), Cp.size()));

    IndexT tot_centroids = potentialCentroids.extent(0) + Cp.extent(0);
    potentialCentroids =
      raft::make_device_matrix_view<DataT, IndexT>(centroidsBuf.data(), tot_centroids, n_features);
    /// <<<< End of Step-5 >>>

    // Update d(x, C) using only the newly sampled candidates.
    if (Cp.extent(0) > 0 && iter + 1 < niter) {
      cuvs::cluster::kmeans::detail::minClusterDistanceCompute<DataT, IndexT>(
        handle,
        X,
        Cp,
        newMinClusterDistanceVec.view(),
        L2NormX.view(),
        L2NormBuf_OR_DistBuf,
        params.metric,
        params.batch_samples,
        params.batch_centroids,
        workspace,
        tf32_normx_view);

      raft::linalg::map(handle,
                        minClusterDistanceVec.view(),
                        raft::min_op{},
                        raft::make_const_mdspan(minClusterDistanceVec.view()),
                        raft::make_const_mdspan(newMinClusterDistanceVec.view()));

      cuvs::cluster::kmeans::detail::computeClusterCost(
        handle,
        minClusterDistanceVec.view(),
        workspace,
        raft::make_device_scalar_view<DataT>(clusterCost.data()),
        raft::identity_op{},
        raft::add_op{});

      psi = clusterCost.value(stream);
    }
  }  /// <<<< Step-6 >>>

  RAFT_LOG_DEBUG("KMeans||: total # potential centroids sampled - %d",
                 potentialCentroids.extent(0));

  if ((int)potentialCentroids.extent(0) > n_clusters) {
    // <<< Step-7 >>>: For x in C, set w_x to be the number of pts closest to X
    // temporary buffer to store the sample count per cluster, destructor
    // releases the resource
    auto weight = raft::make_device_vector<DataT, IndexT>(handle, potentialCentroids.extent(0));

    cuvs::cluster::kmeans::detail::countSamplesInCluster<DataT, IndexT>(
      handle, params, X, L2NormX.view(), potentialCentroids, workspace, weight.view());

    // <<< end of Step-7 >>>

    // Step-8: Recluster the weighted points in C into k clusters
    cuvs::cluster::kmeans::detail::kmeansPlusPlus<DataT, IndexT>(
      handle,
      params,
      potentialCentroids,
      centroidsRawData,
      workspace,
      raft::make_const_mdspan(weight.view()));
  } else if ((int)potentialCentroids.extent(0) < n_clusters) {
    // supplement with random
    auto n_random_clusters = n_clusters - potentialCentroids.extent(0);

    RAFT_LOG_DEBUG(
      "[Warning!] KMeans||: found fewer than %d centroids during "
      "initialization (found %d centroids, remaining %d centroids will be "
      "chosen randomly from input samples)",
      n_clusters,
      potentialCentroids.extent(0),
      n_random_clusters);

    // generate `n_random_clusters` centroids
    cuvs::cluster::kmeans::params rand_params;
    rand_params.init       = cuvs::cluster::kmeans::params::InitMethod::Random;
    rand_params.n_clusters = n_random_clusters;
    initRandom<DataT, IndexT>(handle, rand_params, X, centroidsRawData);

    // copy centroids generated during kmeans|| iteration to the buffer
    raft::copy(
      handle,
      raft::make_device_vector_view(centroidsRawData.data_handle() + n_random_clusters * n_features,
                                    potentialCentroids.size()),
      raft::make_device_vector_view(potentialCentroids.data_handle(), potentialCentroids.size()));
  } else {
    // found the required n_clusters
    raft::copy(
      handle,
      raft::make_device_vector_view(centroidsRawData.data_handle(), potentialCentroids.size()),
      raft::make_device_vector_view(potentialCentroids.data_handle(), potentialCentroids.size()));
  }
}

/**
 * @brief Unified k-means fit (works with host or device data).
 *
 * @tparam DataT    Data / weight type
 * @tparam IndexT   Index type
 * @tparam Accessor Accessor policy (host or device); deduced from X
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     pams          Parameters for the KMeans model.
 * @param[in]     X             Training instances to cluster (host or device).
 *                              Row-major, [n_samples x n_features].
 * @param[in]     sample_weight Optional weights for each observation in X.
 *                              [n_samples].  When std::nullopt, uniform weights
 *                              are used.
 * @param[inout]  centroids     [in] When init is InitMethod::Array, used as
 *                              the initial cluster centers.
 *                              [out] The final centroids produced by the
 *                              algorithm.  [n_clusters x n_features].
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 * @param[out]    n_iter        Number of iterations run for the best
 *                              initialization.
 */
template <typename DataT,
          typename IndexT,
          typename Accessor,
          typename InputT,
          typename WeightAccessor>
void kmeans_fit(
  raft::resources const& handle,
  const cuvs::cluster::kmeans::params& pams,
  raft::mdspan<const InputT, raft::matrix_extent<IndexT>, raft::row_major, Accessor> X,
  std::optional<
    raft::mdspan<const DataT, raft::vector_extent<IndexT>, raft::layout_right, WeightAccessor>>
    sample_weight,
  raft::device_matrix_view<DataT, IndexT> centroids,
  raft::host_scalar_view<DataT> inertia,
  raft::host_scalar_view<IndexT> n_iter,
  std::optional<std::reference_wrapper<rmm::device_uvector<char>>> workspace)
{
  RAFT_EXPECTS(pams.metric == cuvs::distance::DistanceType::L2Expanded ||
                 pams.metric == cuvs::distance::DistanceType::L2SqrtExpanded,
               "kmeans only supports L2Expanded or L2SqrtExpanded distance metrics.");
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("kmeans_fit");
  auto n_samples      = X.extent(0);
  auto n_features     = X.extent(1);
  auto n_clusters     = pams.n_clusters;
  auto metric         = pams.metric;
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();

  if (sample_weight.has_value())
    RAFT_EXPECTS(sample_weight.value().extent(0) == n_samples,
                 "invalid parameter (sample_weight!=n_samples)");
  RAFT_EXPECTS(n_clusters > 0, "invalid parameter (n_clusters<=0)");
  RAFT_EXPECTS(pams.tol > 0, "invalid parameter (tol<=0)");
  RAFT_EXPECTS(pams.oversampling_factor >= 0, "invalid parameter (oversampling_factor<0)");
  RAFT_EXPECTS(static_cast<IndexT>(centroids.extent(0)) == n_clusters,
               "invalid parameter (centroids.extent(0) != n_clusters)");
  RAFT_EXPECTS(centroids.extent(1) == n_features,
               "invalid parameter (centroids.extent(1) != n_features)");

  raft::default_logger().set_level(pams.verbosity);
  if constexpr (raft::is_device_mdspan_v<decltype(X)>) {
    const IndexT padded =
      kmeans_padded_features(handle, pams, X.data_handle(), n_samples, n_features, false);
    if (padded > 0) {
      RAFT_LOG_DEBUG("KMeans.fit: padding n_features %zu -> %zu",
                     static_cast<size_t>(n_features),
                     static_cast<size_t>(padded));
      auto X_padded = make_padded_copy(handle, X, padded);
      auto centroids_padded =
        raft::make_device_matrix<DataT, IndexT>(handle, static_cast<IndexT>(n_clusters), padded);
      if (pams.init == cuvs::cluster::kmeans::params::InitMethod::Array) {
        copy_columns(handle, raft::make_const_mdspan(centroids), centroids_padded.view());
      }
      kmeans_fit(handle,
                 pams,
                 raft::make_const_mdspan(X_padded.view()),
                 sample_weight,
                 centroids_padded.view(),
                 inertia,
                 n_iter,
                 workspace);
      copy_columns(handle, raft::make_const_mdspan(centroids_padded.view()), centroids);
      return;
    }
  }

  IndexT device_buffer_samples = static_cast<IndexT>(pams.device_buffer_samples);
  if (device_buffer_samples <= 0 || device_buffer_samples > static_cast<IndexT>(n_samples)) {
    device_buffer_samples = static_cast<IndexT>(n_samples);
  }

  constexpr bool data_on_device = raft::is_device_mdspan_v<decltype(X)>;

  constexpr bool native_fp16  = std::is_same_v<InputT, half>;
  constexpr bool may_use_tf32 = !native_fp16 && kmeans_may_require_tf32_norms_v<DataT>;
  static_assert(std::is_same_v<InputT, DataT> ||
                (native_fp16 && std::is_same_v<DataT, float> && data_on_device));
  std::optional<fp16_kmeans_input<IndexT>> fp16_input;
  if constexpr (native_fp16) { fp16_input.emplace(handle); }

  const DataT* weight_ptr =
    sample_weight.has_value() ? sample_weight.value().data_handle() : nullptr;

  auto d_wt_sum = raft::make_device_scalar<DataT>(handle, static_cast<DataT>(n_samples));
  if (sample_weight.has_value()) {
    weightSum(handle, sample_weight.value(), d_wt_sum.view(), true);
  }

  rmm::device_uvector<char> local_workspace(0, stream);
  rmm::device_uvector<char>& ws = workspace.has_value() ? workspace->get() : local_workspace;

  if (data_on_device && device_buffer_samples != static_cast<IndexT>(n_samples)) {
    RAFT_LOG_WARN(
      "KMeans: device_buffer_samples (%zu) ignored when data resides on device; using n_samples "
      "(%zu)",
      static_cast<size_t>(device_buffer_samples),
      static_cast<size_t>(n_samples));
    device_buffer_samples = static_cast<IndexT>(n_samples);
  }

  // Preallocate the host-side KMeans++ init sample buffer.
  std::optional<raft::device_matrix<DataT, IndexT>> init_sample;
  if constexpr (!data_on_device) {
    if (pams.init == cuvs::cluster::kmeans::params::InitMethod::KMeansPlusPlus) {
      IndexT default_init_size =
        std::min(static_cast<IndexT>(std::int64_t{3} * n_clusters), n_samples);
      IndexT init_sample_size = pams.init_size > 0
                                  ? std::min(static_cast<IndexT>(pams.init_size), n_samples)
                                  : default_init_size;

      if (pams.init_size <= 0 && init_sample_size < n_samples) {
        RAFT_LOG_WARN(
          "KMeans.fit: KMeans++ initialization is using a random subsample of %zu/%zu host rows "
          "(params.init_size=0 defaults to min(3 * n_clusters, n_samples) for host data). "
          "Set params.init_size to n_samples to use the full dataset for seeding.",
          static_cast<size_t>(init_sample_size),
          static_cast<size_t>(n_samples));
      }

      init_sample = raft::make_device_matrix<DataT, IndexT>(handle, init_sample_size, n_features);
    }
  }

  auto init_centroids = [&](const cuvs::cluster::kmeans::params& iter_params,
                            raft::device_matrix_view<DataT, IndexT> centroidsRawData) {
    if (iter_params.init == cuvs::cluster::kmeans::params::InitMethod::Array) {
      raft::copy(handle, centroidsRawData, centroids);
      return;
    }

    raft::random::RngState random_state(iter_params.rng_state.seed);

    if (iter_params.init == cuvs::cluster::kmeans::params::InitMethod::Random) {
      if constexpr (native_fp16) {
        auto samples = raft::make_device_matrix<half, IndexT>(handle, n_clusters, n_features);
        raft::matrix::sample_rows(handle, random_state, X, samples.view());
        raft::linalg::unaryOp(centroidsRawData.data_handle(),
                              samples.data_handle(),
                              samples.size(),
                              raft::cast_op<float>{},
                              stream);
      } else {
        raft::matrix::sample_rows(handle, random_state, X, centroidsRawData);
      }
    } else if (iter_params.init == cuvs::cluster::kmeans::params::InitMethod::KMeansPlusPlus) {
      auto run_kmeanspp = [&](raft::device_matrix_view<const DataT, IndexT> init_data) {
        if (iter_params.oversampling_factor == 0)
          kmeansPlusPlus<DataT, IndexT>(handle, iter_params, init_data, centroidsRawData, ws);
        else
          initScalableKMeansPlusPlus<DataT, IndexT>(
            handle, iter_params, init_data, centroidsRawData, ws);
      };

      if constexpr (data_on_device) {
        if constexpr (native_fp16) {
          // Existing FP32 seeding remains unchanged. This initialization-only buffer
          // is released before Lloyd iterations; assignment never promotes the dataset.
          auto seed_data = raft::make_device_matrix<float, IndexT>(handle, n_samples, n_features);
          raft::linalg::unaryOp(
            seed_data.data_handle(), X.data_handle(), X.size(), raft::cast_op<float>{}, stream);
          run_kmeanspp(raft::make_const_mdspan(seed_data.view()));
        } else {
          run_kmeanspp(X);
        }
      } else {
        auto init_sample_view = init_sample->view();
        if (init_sample_view.extent(0) == n_samples) {
          raft::copy(handle, init_sample_view, X);
        } else {
          raft::matrix::sample_rows(handle, random_state, X, init_sample_view);
        }
        run_kmeanspp(raft::make_const_mdspan(init_sample_view));
      }
    } else {
      THROW("unknown initialization method to select initial centers");
    }
  };

  auto n_init = pams.n_init;
  if (pams.init == cuvs::cluster::kmeans::params::InitMethod::Array && n_init != 1) {
    RAFT_LOG_DEBUG(
      "Explicit initial center position passed: performing only one init in "
      "k-means instead of n_init=%d",
      n_init);
    n_init = 1;
  }
  if constexpr (native_fp16) {
    if (pams.init == cuvs::cluster::kmeans::params::InitMethod::Array) {
      expect_fp16_range(handle, raft::make_const_mdspan(centroids));
    }
  }

  IndexT centroid_buf_size = n_clusters * n_features;
  rmm::device_uvector<DataT> cur_centroids_buf(centroid_buf_size, stream);
  rmm::device_uvector<DataT> new_centroids_buf(centroid_buf_size, stream);
  DataT* cur_centroids_ptr = cur_centroids_buf.data();
  DataT* new_centroids_ptr = new_centroids_buf.data();

  rmm::device_uvector<char> assignment_output(0, stream);
  auto minClusterDistance = raft::make_device_vector<DataT, IndexT>(handle, device_buffer_samples);
  auto batch_weights_buf  = raft::make_device_vector<DataT, IndexT>(handle, device_buffer_samples);
  rmm::device_uvector<DataT> L2NormBuf_OR_DistBuf(0, stream);

  auto centroid_sums      = raft::make_device_matrix<DataT, IndexT>(handle, n_clusters, n_features);
  auto weight_per_cluster = raft::make_device_vector<DataT, IndexT>(handle, n_clusters);
  auto clustering_cost    = raft::make_device_scalar<DataT>(handle, DataT{0});
  auto batch_cost         = raft::make_device_scalar<DataT>(handle, DataT{0});
  rmm::device_uvector<char> batch_workspace(device_buffer_samples, stream);

  // Optional CAGRA-based nearest-centroid assignment (float + L2 only; see use_ann_assignment).
  // It is the `Top1nnBackend::Cagra` backend of top_1_nn, fed with an index over the centroids.
  const bool use_ann = use_ann_assignment<DataT>(pams, n_clusters, n_features);
  cuvs::distance::detail::top_1_nn_cagra_index ann_index;
  const auto assignment_backend = use_ann ? cuvs::distance::detail::Top1nnBackend::Cagra
                                          : cuvs::distance::detail::Top1nnBackend::Auto;

  // Last Lloyd iteration's assignment, reused by the final inertia pass when it has settled
  // (needs at least two iterations to judge that).
  const bool record_labels = !use_ann && pams.max_iter >= 2;
  auto fit_labels = raft::make_device_vector<IndexT, IndexT>(handle, record_labels ? n_samples : 0);

  auto batch_mr = raft::resource::get_large_workspace_resource_ref(handle);
  auto [batch_copy_stream, enable_prefetch] =
    cuvs::spatial::knn::detail::utils::get_prefetch_stream(handle);
  const std::size_t recycle_offset = enable_prefetch ? 2 : 1;

  kmeans_batch_loader<InputT, IndexT, data_on_device> data_batches(
    handle, X, device_buffer_samples, batch_copy_stream, batch_mr, enable_prefetch);
  const IndexT l2_norm_size = data_on_device ? n_samples : device_buffer_samples;
  auto L2NormBatch          = raft::make_device_vector<DataT, IndexT>(handle, l2_norm_size);
  auto Tf32NormBatch =
    raft::make_device_vector<DataT, IndexT>(handle, may_use_tf32 ? l2_norm_size : IndexT{0});
  // Host-path weight batches: only materialized when weights are provided and
  // the data resides on host
  std::optional<kmeans_batch_loader<DataT, IndexT, false>> weight_batches;
  if constexpr (!data_on_device) {
    if (weight_ptr != nullptr) {
      auto weight_view =
        raft::make_host_matrix_view<const DataT, IndexT>(weight_ptr, n_samples, IndexT{1});
      weight_batches.emplace(
        handle, weight_view, device_buffer_samples, batch_copy_stream, batch_mr, enable_prefetch);
    } else {
      raft::matrix::fill(handle, batch_weights_buf.view(), DataT{1});
    }
  } else if (weight_ptr == nullptr) {
    raft::matrix::fill(handle, batch_weights_buf.view(), DataT{1});
  }

  std::optional<raft::device_vector<DataT, IndexT>> prenormalized_weights;
  if constexpr (data_on_device) {
    if (weight_ptr != nullptr) {
      prenormalized_weights.emplace(raft::make_device_vector<DataT, IndexT>(handle, n_samples));
      const DataT* d_wt_sum_ptr = d_wt_sum.data_handle();
      raft::linalg::map(
        handle,
        prenormalized_weights->view(),
        [n_samples, d_wt_sum_ptr] __device__(DataT w) {
          return w * static_cast<DataT>(n_samples) / *d_wt_sum_ptr;
        },
        sample_weight.value());
    }
  }

  // Copies and rescales `wt_data` into `batch_weights_buf` so that weights
  // are normalized to sum to n_samples.
  const DataT* d_wt_sum_ptr  = d_wt_sum.data_handle();
  auto prepare_batch_weights = [&](const DataT* wt_data, IndexT cur_batch_size) {
    if (wt_data != nullptr) {
      raft::copy(batch_weights_buf.data_handle(), wt_data, cur_batch_size, stream);
      auto bw = raft::make_device_vector_view<DataT, IndexT>(batch_weights_buf.data_handle(),
                                                             cur_batch_size);
      raft::linalg::map(
        handle,
        bw,
        [n_samples, d_wt_sum_ptr] __device__(DataT w) {
          return w * static_cast<DataT>(n_samples) / *d_wt_sum_ptr;
        },
        raft::make_const_mdspan(bw));
    }
    return raft::make_device_vector_view<const DataT, IndexT>(batch_weights_buf.data_handle(),
                                                              cur_batch_size);
  };

  auto cur_batch_weights = [&](IndexT batch_offset, const DataT* wt_data, IndexT cur_batch_size) {
    if constexpr (data_on_device) {
      const DataT* base = prenormalized_weights.has_value()
                            ? prenormalized_weights->data_handle() + batch_offset
                            : batch_weights_buf.data_handle();
      return raft::make_device_vector_view<const DataT, IndexT>(base, cur_batch_size);
    } else {
      return prepare_batch_weights(wt_data, cur_batch_size);
    }
  };

  auto prefetch_batch = [&](std::size_t batch_pos) {
    (void)data_batches.prefetch(batch_pos);
    if (weight_batches.has_value()) { (void)weight_batches->prefetch(batch_pos); }
  };

  RAFT_LOG_DEBUG(
    "KMeans.fit: n_samples=%zu, n_features=%zu, n_clusters=%d, device_buffer_samples=%zu",
    static_cast<size_t>(n_samples),
    static_cast<size_t>(n_features),
    n_clusters,
    static_cast<size_t>(device_buffer_samples));

  // Norms are also needed by the final exact inertia pass of an ANN fit, so they are computed
  // whenever the metric uses them.
  bool need_compute_norms = metric == cuvs::distance::DistanceType::L2Expanded ||
                            metric == cuvs::distance::DistanceType::L2SqrtExpanded;
  auto assignment_uses_tf32 =
    [&](const InputT* batch_ptr, IndexT batch_size, const DataT* centroid_ptr) {
      if constexpr (may_use_tf32) {
        const auto plan = probe_kmeans_top_1_nn(handle,
                                                batch_ptr,
                                                centroid_ptr,
                                                batch_size,
                                                static_cast<IndexT>(n_clusters),
                                                n_features,
                                                metric,
                                                pams.batch_samples,
                                                pams.batch_centroids,
                                                cuvs::distance::detail::Top1nnBackend::Auto);
        return plan.available && plan.norm_policy == cuvs::distance::detail::Top1nnNormPolicy::Tf32;
      } else {
        return false;
      }
    };
  auto compute_batch_norms = [&](const InputT* batch_ptr, IndexT batch_size, bool use_tf32_norms) {
    auto batch_view =
      raft::make_device_matrix_view<const InputT, IndexT>(batch_ptr, batch_size, n_features);
    auto norm_view =
      raft::make_device_vector_view<DataT, IndexT>(L2NormBatch.data_handle(), batch_size);
    if constexpr (native_fp16) {
      raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
        handle, batch_view, norm_view);
    } else if constexpr (may_use_tf32) {
      if (use_tf32_norms) {
        auto tf32_norm_view =
          raft::make_device_vector_view<float, IndexT>(Tf32NormBatch.data_handle(), batch_size);
        compute_fp32_tf32_norms(handle, batch_view, norm_view, tf32_norm_view);
      } else {
        raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
          handle, batch_view, norm_view);
      }
    } else {
      raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
        handle, batch_view, norm_view);
    }
  };

  bool device_uses_tf32 = false;
  if constexpr (data_on_device) {
    device_uses_tf32 = assignment_uses_tf32(X.data_handle(), n_samples, cur_centroids_ptr);
    if (need_compute_norms) { compute_batch_norms(X.data_handle(), n_samples, device_uses_tf32); }
  }

  std::mt19937 gen(pams.rng_state.seed);
  inertia[0] = std::numeric_limits<DataT>::max();

  for (int seed_iter = 0; seed_iter < n_init; ++seed_iter) {
    cuvs::cluster::kmeans::params iter_params = pams;
    iter_params.rng_state.seed                = gen();

    RAFT_LOG_DEBUG("KMeans.fit: n_init iteration %d/%d (seed=%llu)",
                   seed_iter + 1,
                   n_init,
                   (unsigned long long)iter_params.rng_state.seed);

    cur_centroids_ptr = cur_centroids_buf.data();
    new_centroids_ptr = new_centroids_buf.data();
    init_centroids(
      iter_params,
      raft::make_device_matrix_view<DataT, IndexT>(cur_centroids_ptr, n_clusters, n_features));

    DataT iter_inertia    = std::numeric_limits<DataT>::max();
    IndexT n_current_iter = 0;
    auto sqrdNormError    = raft::make_device_scalar<DataT>(handle, DataT{0});

    auto d_prior_cost = raft::make_device_scalar<DataT>(handle, DataT{0});
    // Relative cost change of the last iteration: |cost(i) - cost(i-1)| / |cost(i)|.
    auto d_last_cost_change = raft::make_device_scalar<DataT>(handle, DataT{0});
    auto d_done_flag        = raft::make_device_scalar<int>(handle, 0);
    auto h_done_flag        = raft::make_pinned_scalar<int>(handle, 0);

    for (n_current_iter = 1; n_current_iter <= iter_params.max_iter; ++n_current_iter) {
      if (n_current_iter > 1) {
        raft::resource::sync_stream(handle);
        if (*h_done_flag.data_handle()) {
          n_current_iter--;
          RAFT_LOG_DEBUG("Threshold triggered after %d iterations. Terminating early.",
                         n_current_iter);
          break;
        }
      }

      RAFT_LOG_DEBUG("KMeans.fit: Iteration-%d", n_current_iter);

      raft::matrix::fill(handle, centroid_sums.view(), DataT{0});
      raft::matrix::fill(handle, weight_per_cluster.view(), DataT{0});
      raft::matrix::fill(handle, clustering_cost.view(), DataT{0});

      // Complete iteration setup before starting the cold pipeline, so no potentially blocking
      // CUDA setup remains between the first transfer and its first consumer.
      data_batches.start();
      if (weight_batches.has_value()) { weight_batches->start(); }

      auto centroids_const = raft::make_device_matrix_view<const DataT, IndexT>(
        cur_centroids_ptr, n_clusters, n_features);
      auto new_centroids_view =
        raft::make_device_matrix_view<DataT, IndexT>(new_centroids_ptr, n_clusters, n_features);

      if constexpr (native_fp16) { fp16_input->refresh(handle, centroids_const); }

      // ANN index is rebuilt on EVERY iteration: the centroids change each iteration, so an index
      // built earlier would describe stale centroid positions.
      if (use_ann) {
        build_ann_index<DataT>(handle,
                               iter_params,
                               ann_index,
                               cur_centroids_ptr,
                               static_cast<int64_t>(n_clusters),
                               static_cast<int64_t>(n_features));
      }

      for (std::size_t batch_pos = 0; batch_pos < data_batches.num_batches(); ++batch_pos) {
        const auto data_batch = data_batches.acquire(batch_pos);
        std::optional<kmeans_batch<DataT>> weight_batch;
        if (weight_batches.has_value()) {
          weight_batch.emplace(weight_batches->acquire(batch_pos));
        }

        IndexT cur_batch_size = static_cast<IndexT>(data_batch.size());
        const DataT* wt_data  = weight_batch.has_value() ? weight_batch->data() : nullptr;

        auto batch_data_view = raft::make_device_matrix_view<const InputT, IndexT>(
          data_batch.data(), cur_batch_size, n_features);
        auto batch_weights_view =
          cur_batch_weights(static_cast<IndexT>(data_batch.offset()), wt_data, cur_batch_size);

        const bool batch_uses_tf32 =
          data_on_device ? device_uses_tf32
                         : assignment_uses_tf32(
                             data_batch.data(), cur_batch_size, centroids_const.data_handle());
        if constexpr (!data_on_device) {
          if (need_compute_norms) {
            compute_batch_norms(data_batch.data(), cur_batch_size, batch_uses_tf32);
          }
        }

        // An already-full or single-buffer pipeline makes this a no-op. During two-buffer cold
        // fill, submit the first real consumer before making the second H2D eligible, so CUDA can
        // dispatch both at batch-ready.
        prefetch_batch((batch_pos + 1) % data_batches.num_batches());

        const auto l2_norm_offset =
          data_on_device ? static_cast<IndexT>(data_batch.offset()) : IndexT{0};
        auto l2_const_view = raft::make_device_vector_view<const DataT, IndexT>(
          L2NormBatch.data_handle() + l2_norm_offset, cur_batch_size);
        std::optional<raft::device_vector_view<const DataT, IndexT>> tf32_const_view = std::nullopt;
        if constexpr (kmeans_may_require_tf32_norms_v<DataT>) {
          if (batch_uses_tf32) {
            tf32_const_view = raft::make_device_vector_view<const DataT, IndexT>(
              Tf32NormBatch.data_handle() + l2_norm_offset, cur_batch_size);
          }
        }

        std::optional<raft::device_vector_view<IndexT, IndexT>> batch_labels = std::nullopt;
        if (record_labels) {
          batch_labels = raft::make_device_vector_view<IndexT, IndexT>(
            fit_labels.data_handle() + static_cast<IndexT>(data_batch.offset()), cur_batch_size);
        }
        if constexpr (native_fp16) {
          fp16_input->process(handle,
                              batch_data_view,
                              batch_weights_view,
                              centroids_const,
                              metric,
                              iter_params.batch_samples,
                              iter_params.batch_centroids,
                              assignment_output,
                              l2_const_view,
                              L2NormBuf_OR_DistBuf,
                              ws,
                              centroid_sums.view(),
                              weight_per_cluster.view(),
                              clustering_cost.view(),
                              batch_workspace,
                              batch_cost.view(),
                              batch_labels);
        } else {
          process_batch<DataT, IndexT>(handle,
                                       batch_data_view,
                                       batch_weights_view,
                                       centroids_const,
                                       metric,
                                       iter_params.batch_samples,
                                       iter_params.batch_centroids,
                                       assignment_output,
                                       l2_const_view,
                                       tf32_const_view,
                                       L2NormBuf_OR_DistBuf,
                                       ws,
                                       centroid_sums.view(),
                                       weight_per_cluster.view(),
                                       clustering_cost.view(),
                                       batch_workspace,
                                       batch_cost.view(),
                                       assignment_backend,
                                       use_ann ? &ann_index : nullptr,
                                       batch_labels);
        }

        // The slot is reusable only after every batch consumer above has been submitted. With two
        // buffers the other slot already holds the next batch; with one buffer, refill this slot
        // with that next batch. Modulo arithmetic naturally crosses pass boundaries.
        const auto next_batch_pos = (batch_pos + recycle_offset) % data_batches.num_batches();
        data_batches.recycle(data_batch, next_batch_pos);
        if (weight_batch.has_value()) { weight_batches->recycle(*weight_batch, next_batch_pos); }
      }

      finalize_centroids<DataT, IndexT>(handle,
                                        raft::make_const_mdspan(centroid_sums.view()),
                                        raft::make_const_mdspan(weight_per_cluster.view()),
                                        centroids_const,
                                        new_centroids_view);

      compute_centroid_shift<DataT, IndexT>(handle,
                                            raft::make_const_mdspan(centroids_const),
                                            raft::make_const_mdspan(new_centroids_view),
                                            sqrdNormError.view());

      std::swap(cur_centroids_ptr, new_centroids_ptr);

      auto d_cost_view  = raft::make_device_scalar_view<const DataT>(clustering_cost.data_handle());
      auto d_prior_view = d_prior_cost.view();
      auto d_change_view = d_last_cost_change.view();
      auto d_norm_view   = raft::make_device_scalar_view<const DataT>(sqrdNormError.data_handle());
      auto d_done_view   = d_done_flag.view();
      DataT tol          = iter_params.tol;
      int iter           = n_current_iter;

      raft::linalg::map_offset(
        handle,
        raft::make_device_vector_view<int, int>(d_done_flag.data_handle(), 1),
        [=] __device__(int) {
          // Before check_convergence replaces the prior cost with the current one.
          const DataT cur_cost = *d_cost_view.data_handle();
          *d_change_view.data_handle() =
            raft::abs(cur_cost - *d_prior_view.data_handle()) / raft::abs(cur_cost);
          check_convergence(d_cost_view, d_prior_view, d_norm_view, tol, iter, d_done_view);
          return *d_done_view.data_handle();
        });

      raft::copy(handle,
                 raft::make_pinned_scalar_view(h_done_flag.data_handle()),
                 raft::make_device_scalar_view<const int>(d_done_flag.data_handle()));
      // The next pass's input pipeline is already staged. The compute stream still serializes
      // centroid finalization and convergence before it can consume it.
    }

    // Reuse labels from the last iteration if the inertia has stabilized within 0.1%
    constexpr DataT kReuseCostTol = DataT{1e-3};  // 0.1%
    const IndexT n_done = std::min(n_current_iter, static_cast<IndexT>(iter_params.max_iter));
    bool reuse_labels   = false;
    if (record_labels && n_done >= 2) {
      DataT last_cost_change;
      raft::copy(&last_cost_change, d_last_cost_change.data_handle(), 1, stream);
      raft::resource::sync_stream(handle);
      reuse_labels = last_cost_change <= kReuseCostTol;
    }
    auto centroids_const =
      raft::make_device_matrix_view<const DataT, IndexT>(cur_centroids_ptr, n_clusters, n_features);

    auto add_batch_cost = [&]() {
      raft::linalg::add(clustering_cost.data_handle(),
                        clustering_cost.data_handle(),
                        batch_cost.data_handle(),
                        1,
                        stream);
    };

    iter_inertia = DataT{0};
    raft::matrix::fill(handle, clustering_cost.view(), DataT{0});
    data_batches.start();
    if (weight_batches.has_value()) { weight_batches->start(); }
    for (std::size_t batch_pos = 0; batch_pos < data_batches.num_batches(); ++batch_pos) {
      const auto data_batch = data_batches.acquire(batch_pos);
      std::optional<kmeans_batch<DataT>> weight_batch;
      if (weight_batches.has_value()) { weight_batch.emplace(weight_batches->acquire(batch_pos)); }

      IndexT cur_batch_size = static_cast<IndexT>(data_batch.size());
      const DataT* wt_data  = weight_batch.has_value() ? weight_batch->data() : nullptr;

      const IndexT batch_offset = static_cast<IndexT>(data_batch.offset());
      auto batch_data_view      = raft::make_device_matrix_view<const InputT, IndexT>(
        data_batch.data(), cur_batch_size, n_features);
      std::optional<raft::device_vector_view<const DataT, IndexT>> batch_sw = std::nullopt;
      if (weight_ptr != nullptr) {
        batch_sw = cur_batch_weights(batch_offset, wt_data, cur_batch_size);
      }
      const bool prefetch_next =
        batch_pos + 1 < data_batches.num_batches() || seed_iter + 1 < n_init;

      if (reuse_labels) {
        if (prefetch_next) { prefetch_batch((batch_pos + 1) % data_batches.num_batches()); }
        cluster_cost_from_labels(handle,
                                 batch_data_view,
                                 centroids_const,
                                 fit_labels.data_handle() + batch_offset,
                                 batch_cost.view(),
                                 minClusterDistance.view(),
                                 ws,
                                 batch_sw);
        add_batch_cost();
      } else {
        const bool batch_uses_tf32 =
          data_on_device ? device_uses_tf32
                         : assignment_uses_tf32(
                             data_batch.data(), cur_batch_size, centroids_const.data_handle());
        if constexpr (!data_on_device) {
          if (need_compute_norms) {
            compute_batch_norms(data_batch.data(), cur_batch_size, batch_uses_tf32);
          }
        }
        const auto l2_norm_offset =
          data_on_device ? static_cast<IndexT>(data_batch.offset()) : IndexT{0};
        auto l2_const_view = raft::make_device_vector_view<const DataT, IndexT>(
          L2NormBatch.data_handle() + l2_norm_offset, cur_batch_size);
        std::optional<raft::device_vector_view<const DataT, IndexT>> tf32_const_view = std::nullopt;
        if constexpr (kmeans_may_require_tf32_norms_v<DataT>) {
          if (batch_uses_tf32) {
            tf32_const_view = raft::make_device_vector_view<const DataT, IndexT>(
              Tf32NormBatch.data_handle() + l2_norm_offset, cur_batch_size);
          }
        }

        if (prefetch_next) { prefetch_batch((batch_pos + 1) % data_batches.num_batches()); }

        if constexpr (native_fp16) {
          // Final inertia uses the authoritative FP32 centroids, not their FP16 shadow.
          // Promote only reusable bounded chunks; assignment never promotes the whole dataset.
          const IndexT tile = getDataBatchSize(
            iter_params.batch_samples > 0 ? iter_params.batch_samples : 32768, cur_batch_size);
          for (IndexT offset = 0; offset < cur_batch_size;) {
            const IndexT rows = std::min(tile, cur_batch_size - offset);
            const auto batch  = fp16_input->promote(
              handle,
              raft::make_device_matrix_view<const half, IndexT>(
                batch_data_view.data_handle() + static_cast<size_t>(offset) * n_features,
                rows,
                n_features));
            std::optional<raft::device_vector_view<const float, IndexT>> weights;
            if (batch_sw) {
              weights = raft::make_device_vector_view<const float, IndexT>(
                batch_sw->data_handle() + offset, rows);
            }
            cluster_cost(handle,
                         batch,
                         centroids_const,
                         batch_cost.view(),
                         raft::make_device_vector_view<const float, IndexT>(
                           l2_const_view.data_handle() + offset, rows),
                         minClusterDistance.view(),
                         L2NormBuf_OR_DistBuf,
                         ws,
                         iter_params.batch_samples,
                         iter_params.batch_centroids,
                         weights);
            add_batch_cost();
            offset += rows;
          }
        } else {
          cuvs::cluster::kmeans::detail::cluster_cost(handle,
                                                      batch_data_view,
                                                      centroids_const,
                                                      batch_cost.view(),
                                                      l2_const_view,
                                                      minClusterDistance.view(),
                                                      L2NormBuf_OR_DistBuf,
                                                      ws,
                                                      iter_params.batch_samples,
                                                      iter_params.batch_centroids,
                                                      batch_sw,
                                                      tf32_const_view);
          add_batch_cost();
        }
      }

      const bool needs_future_batch =
        batch_pos + recycle_offset < data_batches.num_batches() || seed_iter + 1 < n_init;
      if (needs_future_batch) {
        const auto next_batch_pos = (batch_pos + recycle_offset) % data_batches.num_batches();
        data_batches.recycle(data_batch, next_batch_pos);
        if (weight_batch.has_value()) { weight_batches->recycle(*weight_batch, next_batch_pos); }
      } else {
        data_batches.release(data_batch);
        if (weight_batch.has_value()) { weight_batches->release(*weight_batch); }
      }
    }
    raft::copy(&iter_inertia, clustering_cost.data_handle(), 1, stream);
    raft::resource::sync_stream(handle);

    if (iter_inertia < inertia[0]) {
      inertia[0] = iter_inertia;
      n_iter[0]  = std::min(n_current_iter, static_cast<IndexT>(iter_params.max_iter));
      raft::copy(centroids.data_handle(), cur_centroids_ptr, centroid_buf_size, stream);
    }
    RAFT_LOG_DEBUG("KMeans.fit after iteration-%d/%d: inertia - %f, n_iter - %d",
                   seed_iter + 1,
                   n_init,
                   inertia[0],
                   n_iter[0]);
  }
  RAFT_LOG_DEBUG("KMeans.fit: async call returned (fit could still be running on the device)");
}

template <typename DataT, typename IndexT = int>
void kmeans_fit(raft::resources const& handle,
                const cuvs::cluster::kmeans::params& pams,
                const DataT* X,
                const DataT* sample_weight,
                DataT* centroids,
                IndexT n_samples,
                IndexT n_features,
                DataT& inertia,
                IndexT& n_iter)
{
  auto XView = raft::make_device_matrix_view<const DataT, IndexT>(X, n_samples, n_features);
  auto centroidsView =
    raft::make_device_matrix_view<DataT, IndexT>(centroids, pams.n_clusters, n_features);
  std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weightView = std::nullopt;
  if (sample_weight)
    sample_weightView =
      raft::make_device_vector_view<const DataT, IndexT>(sample_weight, n_samples);
  auto inertiaView = raft::make_host_scalar_view(&inertia);
  auto n_iterView  = raft::make_host_scalar_view(&n_iter);

  kmeans_fit(handle, pams, XView, sample_weightView, centroidsView, inertiaView, n_iterView);
}

template <typename DataT, typename IndexT>
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::host_matrix_view<const DataT, IndexT> X,
         std::optional<raft::host_vector_view<const DataT, IndexT>> sample_weight,
         raft::device_matrix_view<DataT, IndexT> centroids,
         raft::host_scalar_view<DataT> inertia,
         raft::host_scalar_view<IndexT> n_iter)
{
  kmeans_fit(handle, params, X, sample_weight, centroids, inertia, n_iter);
}

template <typename DataT, typename IndexT>
void kmeans_predict(raft::resources const& handle,
                    const cuvs::cluster::kmeans::params& pams,
                    raft::device_matrix_view<const DataT, IndexT> X,
                    std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weight,
                    raft::device_matrix_view<const DataT, IndexT> centroids,
                    raft::device_vector_view<IndexT, IndexT> labels,
                    bool normalize_weight,
                    raft::host_scalar_view<DataT> inertia)
{
  RAFT_EXPECTS(pams.metric == cuvs::distance::DistanceType::L2Expanded ||
                 pams.metric == cuvs::distance::DistanceType::L2SqrtExpanded,
               "kmeans only supports L2Expanded or L2SqrtExpanded distance metrics.");
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("kmeans_predict");
  auto n_samples      = X.extent(0);
  auto n_features     = X.extent(1);
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  // Check that parameters are valid
  if (sample_weight.has_value())
    RAFT_EXPECTS(sample_weight.value().extent(0) == n_samples,
                 "invalid parameter (sample_weight!=n_samples)");
  RAFT_EXPECTS(pams.n_clusters > 0, "invalid parameter (n_clusters<=0)");
  RAFT_EXPECTS(pams.tol > 0, "invalid parameter (tol<=0)");
  RAFT_EXPECTS(pams.oversampling_factor >= 0, "invalid parameter (oversampling_factor<0)");
  RAFT_EXPECTS((int)centroids.extent(0) == pams.n_clusters,
               "invalid parameter (centroids.extent(0) != n_clusters)");
  RAFT_EXPECTS(centroids.extent(1) == n_features,
               "invalid parameter (centroids.extent(1) != n_features)");

  raft::default_logger().set_level(pams.verbosity);
  const IndexT padded =
    kmeans_padded_features(handle, pams, X.data_handle(), n_samples, n_features, true);
  if (padded > 0) {
    auto X_padded         = make_padded_copy(handle, X, padded);
    auto centroids_padded = make_padded_copy(handle, centroids, padded);
    kmeans_predict(handle,
                   pams,
                   raft::make_const_mdspan(X_padded.view()),
                   sample_weight,
                   raft::make_const_mdspan(centroids_padded.view()),
                   labels,
                   normalize_weight,
                   inertia);
    return;
  }

  // Allocate memory
  // Device-accessible allocation of expandable storage used as temporary buffers
  rmm::device_uvector<char> workspace(0, stream);
  const DataT* weight_ptr = sample_weight.has_value() ? sample_weight->data_handle() : nullptr;
  auto normalized_weight =
    raft::make_device_vector<DataT, IndexT>(handle, normalize_weight && weight_ptr ? n_samples : 0);
  if (normalize_weight && weight_ptr != nullptr) {
    auto d_wt_sum = raft::make_device_scalar<DataT>(handle, DataT{0});
    weightSum(handle, sample_weight.value(), d_wt_sum.view(), true);
    const DataT* d_wt_sum_ptr = d_wt_sum.data_handle();
    raft::linalg::map(
      handle,
      normalized_weight.view(),
      [n_samples, d_wt_sum_ptr] __device__(DataT w) {
        return w * static_cast<DataT>(n_samples) / *d_wt_sum_ptr;
      },
      sample_weight.value());
    weight_ptr = normalized_weight.data_handle();
  }

  // Optional CAGRA-based assignment: the `Top1nnBackend::Cagra` backend over an index of the
  // (fixed) centroids. It needs no norms.
  const bool use_ann = use_ann_assignment<DataT>(pams, centroids.extent(0), n_features);
  cuvs::distance::detail::top_1_nn_cagra_index ann_index;
  if (use_ann) {
    build_ann_index<DataT>(
      handle, pams, ann_index, centroids.data_handle(), centroids.extent(0), n_features);
  }

  rmm::device_uvector<char> assignment_output(0, stream);
  rmm::device_uvector<DataT> L2NormBuf_OR_DistBuf(0, stream);

  const auto result = cuvs::cluster::kmeans::detail::minClusterAndDistanceCompute<DataT, IndexT>(
    handle,
    X,
    centroids,
    assignment_output,
    raft::make_device_vector_view<const DataT, IndexT>(nullptr, IndexT{0}),  // norms computed there
    L2NormBuf_OR_DistBuf,
    pams.metric,
    pams.batch_samples,
    pams.batch_centroids,
    workspace,
    std::nullopt,
    use_ann ? cuvs::distance::detail::Top1nnBackend::Cagra
            : cuvs::distance::detail::Top1nnBackend::Auto,
    use_ann ? &ann_index : nullptr);

  cuvs::cluster::kmeans::detail::copyClusterLabels(handle, result, labels.data_handle());

  rmm::device_scalar<DataT> clusterCostD(stream);
  cuvs::cluster::kmeans::detail::weightAndComputeClusterCost(
    handle,
    result,
    raft::make_device_vector_view<const DataT, IndexT>(weight_ptr,
                                                       weight_ptr == nullptr ? 0 : n_samples),
    pams.metric,
    workspace,
    raft::make_device_scalar_view(clusterCostD.data()));
  inertia[0] = clusterCostD.value(stream);
}

template <typename DataT, typename IndexT = int>
void kmeans_predict(raft::resources const& handle,
                    const cuvs::cluster::kmeans::params& pams,
                    const DataT* X,
                    const DataT* sample_weight,
                    const DataT* centroids,
                    IndexT n_samples,
                    IndexT n_features,
                    IndexT* labels,
                    bool normalize_weight,
                    DataT& inertia)
{
  auto XView = raft::make_device_matrix_view<const DataT, IndexT>(X, n_samples, n_features);
  auto centroidsView =
    raft::make_device_matrix_view<const DataT, IndexT>(centroids, pams.n_clusters, n_features);
  std::optional<raft::device_vector_view<const DataT, IndexT>> sample_weightView{std::nullopt};
  if (sample_weight)
    sample_weightView.emplace(
      raft::make_device_vector_view<const DataT, IndexT>(sample_weight, n_samples));
  auto labelsView  = raft::make_device_vector_view<IndexT, IndexT>(labels, n_samples);
  auto inertiaView = raft::make_host_scalar_view(&inertia);

  cuvs::cluster::kmeans::detail::kmeans_predict<DataT, IndexT>(handle,
                                                               pams,
                                                               XView,
                                                               sample_weightView,
                                                               centroidsView,
                                                               labelsView,
                                                               normalize_weight,
                                                               inertiaView);
}

/**
 * @brief Predict with native FP16 input against FP32 centroids.
 *
 * X is processed in batches (`batch_samples` rows, or 32768 when unset).
 */
template <typename IndexT, typename LabelT>
void kmeans_predict_fp16(raft::resources const& handle,
                         const cuvs::cluster::kmeans::params& pams,
                         raft::device_matrix_view<const half, IndexT> X,
                         std::optional<raft::device_vector_view<const float, IndexT>> sample_weight,
                         raft::device_matrix_view<const float, IndexT> centroids,
                         raft::device_vector_view<LabelT, IndexT> labels,
                         bool normalize_weight,
                         raft::host_scalar_view<float> inertia)
{
  RAFT_EXPECTS(pams.metric == cuvs::distance::DistanceType::L2Expanded ||
                 pams.metric == cuvs::distance::DistanceType::L2SqrtExpanded,
               "kmeans only supports L2Expanded or L2SqrtExpanded distance metrics.");
  RAFT_EXPECTS(!pams.use_ann_for_assignment, "FP16 KMeans does not support ANN assignment");
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("kmeans_predict_fp16");
  const IndexT n_samples  = X.extent(0);
  const IndexT n_features = X.extent(1);
  auto stream             = raft::resource::get_cuda_stream(handle);
  if (sample_weight.has_value())
    RAFT_EXPECTS(sample_weight.value().extent(0) == n_samples,
                 "invalid parameter (sample_weight!=n_samples)");
  RAFT_EXPECTS(labels.extent(0) == n_samples, "invalid parameter (labels!=n_samples)");
  RAFT_EXPECTS(pams.n_clusters > 0, "invalid parameter (n_clusters<=0)");
  RAFT_EXPECTS((int)centroids.extent(0) == pams.n_clusters,
               "invalid parameter (centroids.extent(0) != n_clusters)");
  RAFT_EXPECTS(centroids.extent(1) == n_features,
               "invalid parameter (centroids.extent(1) != n_features)");

  raft::default_logger().set_level(pams.verbosity);
  const IndexT padded =
    kmeans_padded_features(handle, pams, X.data_handle(), n_samples, n_features, true);
  if (padded > 0) {
    auto X_padded         = make_padded_copy(handle, X, padded);
    auto centroids_padded = make_padded_copy(handle, centroids, padded);
    kmeans_predict_fp16<IndexT, LabelT>(handle,
                                        pams,
                                        raft::make_const_mdspan(X_padded.view()),
                                        sample_weight,
                                        raft::make_const_mdspan(centroids_padded.view()),
                                        labels,
                                        normalize_weight,
                                        inertia);
    return;
  }

  const float* weight_ptr = sample_weight.has_value() ? sample_weight->data_handle() : nullptr;
  auto normalized_weight =
    raft::make_device_vector<float, IndexT>(handle, normalize_weight && weight_ptr ? n_samples : 0);
  if (normalize_weight && weight_ptr != nullptr) {
    auto d_wt_sum = raft::make_device_scalar<float>(handle, 0.f);
    weightSum(handle, sample_weight.value(), d_wt_sum.view(), true);
    const float* d_wt_sum_ptr = d_wt_sum.data_handle();
    raft::linalg::map(
      handle,
      normalized_weight.view(),
      [n_samples, d_wt_sum_ptr] __device__(float w) {
        return w * static_cast<float>(n_samples) / *d_wt_sum_ptr;
      },
      sample_weight.value());
    weight_ptr = normalized_weight.data_handle();
  }

  // FP16 copy of the centroids, for the native FP16 kernel.
  expect_fp16_range(handle, centroids);
  fp16_kmeans_input<IndexT> fp16_input(handle);
  fp16_input.refresh(handle, centroids);

  // Scratch buffers, reused by every chunk.
  rmm::device_uvector<char> workspace(0, stream);
  rmm::device_uvector<char> assignment_output(0, stream);
  rmm::device_uvector<float> L2NormBuf_OR_DistBuf(0, stream);  // only used by FP32 fallback path

  const IndexT tile =
    getDataBatchSize(pams.batch_samples > 0 ? pams.batch_samples : 32768, n_samples);
  auto chunk_norms_buf = raft::make_device_vector<float, IndexT>(handle, tile);
  auto chunk_cost      = raft::make_device_scalar<float>(handle, 0.f);
  auto total_cost      = raft::make_device_scalar<float>(handle, 0.f);

  for (IndexT offset = 0; offset < n_samples;) {
    const IndexT rows = std::min(tile, n_samples - offset);
    const auto chunk  = raft::make_device_matrix_view<const half, IndexT>(
      X.data_handle() + static_cast<std::size_t>(offset) * n_features, rows, n_features);
    const auto chunk_weights = raft::make_device_vector_view<const float, IndexT>(
      weight_ptr == nullptr ? nullptr : weight_ptr + offset, weight_ptr == nullptr ? 0 : rows);
    const auto chunk_norms =
      raft::make_device_vector_view<float, IndexT>(chunk_norms_buf.data_handle(), rows);
    raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(handle, chunk, chunk_norms);

    // Write this chunk's labels and add its cost to the total.
    auto finish = [&](const auto& result) {
      copyClusterLabels(handle, result, labels.data_handle() + offset);
      weightAndComputeClusterCost(
        handle, result, chunk_weights, pams.metric, workspace, chunk_cost.view());
      raft::linalg::add(total_cost.data_handle(),
                        total_cost.data_handle(),
                        chunk_cost.data_handle(),
                        1,
                        stream.get());
    };

    if (auto native = fp16_input.assign(handle,
                                        chunk,
                                        raft::make_const_mdspan(chunk_norms),
                                        pams.metric,
                                        pams.batch_samples,
                                        pams.batch_centroids,
                                        assignment_output,
                                        workspace)) {
      // Native: FP16 chunk against the FP16 centroid copy.
      finish(*native);
    } else {
      // Fallback: chunk promoted to FP32, against the FP32 centroids.
      finish(minClusterAndDistanceCompute<float, IndexT>(handle,
                                                         fp16_input.promote(handle, chunk),
                                                         centroids,
                                                         assignment_output,
                                                         raft::make_const_mdspan(chunk_norms),
                                                         L2NormBuf_OR_DistBuf,
                                                         pams.metric,
                                                         pams.batch_samples,
                                                         pams.batch_centroids,
                                                         workspace));
    }
    offset += rows;  // Not += tile: offset must not step past n_samples (int overflow).
  }
  raft::copy(inertia.data_handle(), total_cost.data_handle(), 1, stream);
  raft::resource::sync_stream(handle);
}

/**
 * @brief Transform X to a cluster-distance space.
 *
 * @param[in]     handle        The handle to the cuML library context that
 * manages the CUDA resources.
 * @param[in]     pams        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must
 * be in row-major format
 * @param[in]     centroids     Cluster centroids. The data must be in row-major format.
 * @param[out]    X_new         X transformed in the new space..
 */
template <typename DataT, typename IndexT = int>
void kmeans_transform(raft::resources const& handle,
                      const cuvs::cluster::kmeans::params& pams,
                      raft::device_matrix_view<const DataT, IndexT> X,
                      raft::device_matrix_view<const DataT, IndexT> centroids,
                      raft::device_matrix_view<DataT, IndexT> X_new)
{
  RAFT_EXPECTS(pams.metric == cuvs::distance::DistanceType::L2Expanded ||
                 pams.metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                 pams.metric == cuvs::distance::DistanceType::L2Unexpanded ||
                 pams.metric == cuvs::distance::DistanceType::L2SqrtUnexpanded,
               "kmeans transform only supports L2Expanded, L2SqrtExpanded, L2Unexpanded or "
               "L2SqrtUnexpanded distance metrics.");
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("kmeans_transform");
  raft::default_logger().set_level(pams.verbosity);
  auto n_samples  = X.extent(0);
  auto n_features = X.extent(1);
  auto n_clusters = static_cast<IndexT>(pams.n_clusters);
  if (n_samples == 0) { return; }
  ASSERT(n_features == centroids.extent(1),
         "# features in dataset and centroids are different (must be same)");

  auto dataBatchSize = getDataBatchSize(pams.batch_samples, n_samples);

  // tile over the input data and calculate distance matrix [n_samples x
  // n_clusters]
  for (IndexT dIdx = 0; dIdx < (IndexT)n_samples; dIdx += dataBatchSize) {
    // # of samples for the current batch
    auto ns = std::min(static_cast<IndexT>(dataBatchSize), static_cast<IndexT>(n_samples - dIdx));

    // datasetView [ns x n_features] - view representing the current batch of
    // input dataset
    auto datasetView = raft::make_device_matrix_view<const DataT, IndexT>(
      X.data_handle() + static_cast<std::size_t>(n_features) * dIdx, ns, n_features);

    // pairwiseDistanceView [ns x n_clusters]
    auto pairwiseDistanceView = raft::make_device_matrix_view<DataT, IndexT>(
      X_new.data_handle() + static_cast<std::size_t>(n_clusters) * dIdx, ns, n_clusters);

    // calculate pairwise distance between cluster centroids and current batch
    // of input dataset
    cuvs::distance::pairwise_distance(
      handle, datasetView, centroids, pairwiseDistanceView, pams.metric);
  }
}
}  // namespace cuvs::cluster::kmeans::detail
