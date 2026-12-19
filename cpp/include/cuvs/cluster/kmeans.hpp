/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once
#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng_state.hpp>
#include <rapids_logger/logger.hpp>

#include <cuvs/core/export.hpp>
#include <optional>
#include <vector>

namespace CUVS_EXPORT cuvs {
namespace cluster {
namespace kmeans {

/** Base structure for parameters that are common to all k-means algorithms */
struct base_params {
  /**
   * Metric to use for distance computation. The supported metrics can vary per algorithm.
   */
  cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded;
};

/**
 * @defgroup kmeans_params k-means hyperparameters
 * @{
 */

/**
 * CAGRA settings for the optional approximate nearest-centroid assignment of Lloyd's k-means (see
 * `params::use_ann_for_assignment`): the build parameters of the CAGRA index over the centroids
 * and the search parameters used to find each point's nearest centroid.
 *
 * The defaults differ from CAGRA's own: the graph is built with NN-descent
 * (`graph_build_params` holds `nn_descent_params`, which is faster than IVF-PQ for the small
 * centroid sets built here, and is not left to CAGRA's heuristic), and `search_params::itopk_size`
 * is 32 (CAGRA's default is 64), which keeps the centroid quality while making the search faster.
 *
 * The following `index_params` fields are always overridden, since the feature relies on them:
 * `metric` is set to L2Expanded, `attach_dataset_on_build` to true, and `graph_degree` and
 * `intermediate_graph_degree` are clamped to `n_clusters - 1` (an NN-descent `graph_degree` is
 * aligned with the clamped `intermediate_graph_degree`). ACE graph build params (`ace_params`) are
 * not supported for the centroid index: they log a warning and brute force is used.
 */
struct ann_assignment_params {
  /** CAGRA index (build) parameters of the centroid index. */
  cuvs::neighbors::cagra::index_params index_params;
  /** CAGRA search parameters used to find each point's nearest centroid. */
  cuvs::neighbors::cagra::search_params search_params;

  ann_assignment_params()
  {
    index_params.graph_build_params = cuvs::neighbors::cagra::graph_build_params::nn_descent_params(
      index_params.intermediate_graph_degree);
    search_params.itopk_size = 32;
  }
};

/**
 * Simple object to specify hyper-parameters to the kmeans algorithm.
 */
struct params : base_params {
  enum InitMethod {

    /**
     * Sample the centroids using the kmeans++ strategy
     */
    KMeansPlusPlus,

    /**
     * Sample the centroids uniformly at random
     */
    Random,

    /**
     * User provides the array of initial centroids
     */
    Array
  };

  /**
   * The number of clusters to form as well as the number of centroids to generate (default:8).
   */
  int n_clusters = 8;

  /**
   * Method for initialization, defaults to k-means++:
   *  - InitMethod::KMeansPlusPlus (k-means++): Use scalable k-means++ algorithm
   * to select the initial cluster centers.
   *  - InitMethod::Random (random): Choose 'n_clusters' observations (rows) at
   * random from the input data for the initial centroids.
   *  - InitMethod::Array (ndarray): Use 'centroids' as initial cluster centers.
   */
  InitMethod init = KMeansPlusPlus;

  /**
   * Maximum number of iterations of the k-means algorithm for a single run.
   */
  int max_iter = 300;

  /**
   * Relative tolerance with regards to inertia to declare convergence.
   */
  double tol = 1e-4;

  /**
   * verbosity level.
   */
  rapids_logger::level_enum verbosity = rapids_logger::level_enum::info;

  /**
   * Seed to the random number generator.
   */
  raft::random::RngState rng_state{0};

  /**
   * Number of instance k-means algorithm will be run with different seeds.
   */
  int n_init = 1;

  /**
   * Oversampling factor for use in the k-means|| algorithm.
   *
   * In the single-GPU path the value `0` is overloaded as an algorithm switch
   * that selects the classic sequential k-means++ instead of the scalable
   * variant. Any value `> 0` is used as-is.
   *
   * In the multi-GPU path (a `fit` call issued with a multi-GPU `handle` and
   * device-resident inputs) any value `< 1.0` (including `0`) is internally clamped to `1.0`.
   * Values `>= 1.0` are passed through unchanged.
   */
  double oversampling_factor = 2.0;

  /**
   * batch_samples and batch_centroids are used to tile 1NN computation which is
   * useful to optimize/control the memory footprint
   * Default tile is [batch_samples x n_clusters] i.e. when batch_centroids is 0
   * then don't tile the centroids
   *
   * NB: These parameters are unrelated to device_buffer_samples, which specifies the number of
   * training vectors that get buffered on device when the training vectors are passed in on host.
   */
  int batch_samples = 1 << 15;

  /**
   * if 0 then batch_centroids = n_clusters
   */
  int batch_centroids = 0;

  /**
   * Number of samples to randomly draw for the KMeansPlusPlus initialization
   * step. A random subset of this size is used for centroid seeding.
   *
   * Only applies when dataset is on host; for device data the full dataset
   * is always used for seeding and this parameter is ignored.
   *
   * When set to 0 (default) with host data uses `min(3 * n_clusters, n_samples)`
   * as a default.
   *
   * In Batched multi-GPU host-data fits, the effective KMeansPlusPlus initialization
   * sample is materialized on device on every rank. Every rank must have enough
   * GPU memory for this sample, and rank 0 must also have enough GPU memory for
   * the seeding workspace.
   *
   * Default: 0.
   */
  int64_t init_size = 0;

  /**
   * Number of samples to process per GPU batch when fitting with host data.
   * When set to 0, defaults to n_samples (process all at once).
   * Only used by the batched (host-data) code path and ignored by
   * device-data overloads.
   *
   * Default: 0. For a single host input matrix, this creates one full-dataset input
   * buffer on the GPU, even when an auxiliary stream is configured. To stream that
   * matrix in smaller batches, set a positive value less than n_samples.
   *
   * Inputs spanning multiple batches are double-buffered when the handle has an auxiliary
   * stream, and use one buffer otherwise. No auxiliary stream pool is configured by
   * default, so transfers and compute are serialized. Configure a pool with at least
   * one auxiliary stream to enable transfer/compute overlap. Budget about
   * `device_buffer_samples * n_features * sizeof(value_type)` bytes per input buffer,
   * plus algorithm workspaces. Sample weights require the same number of additional buffers
   * with `device_buffer_samples * sizeof(value_type)` bytes each. In these estimates,
   * substitute n_samples for device_buffer_samples when it is 0.
   *
   * In multi-GPU mode this is a per-rank batch size: each rank processes up
   * to this many local samples per batch, clamped to that rank's local sample
   * count. This is ignored by device-data overloads.
   */
  int64_t device_buffer_samples = 0;

  /**
   * Use approximate nearest neighbor search (a CAGRA index built over the centroids) instead of
   * brute force for the nearest-centroid assignment (E-step) of `fit` and `predict`.
   *
   * ANN assignment only pays off when `n_clusters` is very large: for small `n_clusters` it is
   * slower than brute force. There is no automatic threshold, so benchmark on your own data and
   * hardware.
   *
   * In `fit` the ANN index is rebuilt over the current centroids on EVERY Lloyd iteration (the
   * centroids move each iteration, so the index is never reused), and each point is assigned its
   * approximate nearest centroid (top-1) from that fresh index. The CAGRA build and search
   * settings come from `ann_params` (defaults, see `ann_assignment_params`, are used when it is
   * `std::nullopt`); a larger `itopk_size` is more accurate and slower.
   *
   * Only `float` data is supported; other data types log a warning and use brute force (Lloyd's
   * k-means itself already requires the L2Expanded or L2SqrtExpanded metric). When `n_features` is
   * not a multiple of 4 (CAGRA row alignment), the centroids are copied into a zero-padded buffer
   * for each index build.
   * Ignored by the multi-GPU `fit`. The reported inertia of `fit` is always computed exactly.
   *
   * Default: false.
   */
  bool use_ann_for_assignment = false;

  /**
   * CAGRA settings (index build and search parameters) for the ANN assignment. Only used when
   * `use_ann_for_assignment` is true. When `std::nullopt`, a default-constructed
   * `ann_assignment_params` is used (NN-descent graph build, `itopk_size = 32`).
   *
   * Held in a `std::optional`: the CAGRA params contain nested variants that are not worth
   * constructing unless the feature is used.
   */
  std::optional<ann_assignment_params> ann_params = std::nullopt;

  /**
   * Allow padding `n_features` with zero columns to the next 16-byte row (a multiple of 4 for
   * `float`, 8 for `half`) when that is expected to make the nearest-centroid assignment faster.
   *
   * Applies to `fit`, `predict` and `fit_predict` with `float` or `half` data in device memory.
   * Host-data (batched) `fit` and `double` data are never padded. The padded copy of X is
   * temporary, so this costs GPU memory and a copy per call.
   *
   * Default: true (prefer performance). Set to `false` to never allocate the padded copy and save
   * GPU memory.
   */
  bool auto_pad_features = true;
};

/**
 * Simple object to specify hyper-parameters to the balanced k-means algorithm.
 *
 * The following metrics are currently supported in k-means balanced:
 *  - CosineExpanded
 *  - InnerProduct
 *  - L2Expanded
 *  - L2SqrtExpanded
 */
/**
 * Donor selection strategy used by balanced k-means rebalancing.
 */
enum class balanced_donor_selection { SizeSorted = 0, Random = 1 };

struct balanced_params : base_params {
  /**
   * Number of training iterations
   */
  uint32_t n_iters = 20;

  /**
   * Lower balance tolerance used during hierarchical training. Clusters smaller than
   * `average_cluster_size * balance_lower_tolerance` are underfull. The default value of `0.333`
   * targets clusters smaller than roughly one third of the average size.
   *
   * Valid range: (0, 1).
   */
  float balance_lower_tolerance = 0.333f;

  /**
   * Upper balance tolerance used during hierarchical training. Clusters larger than
   * `average_cluster_size * balance_upper_tolerance` are overfull donors. The default value of
   * `3.0` targets clusters larger than roughly three times the average size. Very strict upper
   * values around `1.4` or lower can be difficult for this heuristic rebalancing method to satisfy.
   *
   * Valid range: (1, infinity).
   */
  float balance_upper_tolerance = 3.0f;

  /**
   * Offset used when reinitializing an underfull cluster near an overfull cluster. The new center
   * is placed at `donor_center + centroid_offset * (donor_point - donor_center)`.
   *
   * Valid range: (0, 1].
   */
  float centroid_offset = 0.01f;

  /**
   * Donor cluster selection strategy used when reinitializing underfull clusters. `SizeSorted`
   * pairs the smallest clusters with the largest clusters and uses `balance_upper_tolerance` to
   * identify overfull donors. `Random` selects donor points from clusters at least as large as the
   * average cluster size; in that mode, `balance_upper_tolerance` does not control donor selection.
   */
  balanced_donor_selection donor_selection = balanced_donor_selection::SizeSorted;

  /**
   * If true, treats uint8_t input data as bit-packed binary data where each byte contains 8 bits.
   * Bits are expanded on-the-fly, least-significant bit first, to {-1, +1} floats
   * during training and prediction. Other input types are rejected when this flag is set.
   * When enabled:
   *   - Input data dimension represents packed dimension (actual_dim / 8)
   *   - Output centroids dimension is expanded (packed_dim * 8)
   *   - The metric operates on the expanded floating-point vectors (for example L2Expanded),
   *     not on the packed bytes; BitwiseHamming is not a balanced k-means training metric.
   *   - CosineExpanded is not supported.
   */
  bool is_packed_binary = false;
};

/**
 * @}
 */

/**
 * @defgroup kmeans k-means clustering APIs
 * @{
 */

/**
 * @brief Fit single-GPU KMeans to native FP16 device input.
 *
 * Centroids, sample weights, centroid accumulation, norms and inertia are FP32.
 * Assignment uses AUTO with a reusable FP16 centroid shadow, refreshed after each
 * centroid update. If native FP16 assignment is unavailable, bounded input chunks
 * use the existing FP32 AUTO path. Final inertia uses the authoritative FP32 centroids.
 * Array and Random initialization do not promote the full dataset; KMeans++ uses
 * an initialization-only FP32 copy. ANN assignment and multi-GPU handles are unsupported.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::device_matrix_view<const half, int> X,
         std::optional<raft::device_vector_view<const float, int>> sample_weight,
         raft::device_matrix_view<float, int> centroids,
         raft::host_scalar_view<float> inertia,
         raft::host_scalar_view<int> n_iter);

/** @brief Native FP16 single-GPU fit with int64 extents and FP32 centroid arithmetic.
 * @see fit(raft::resources const&, const cuvs::cluster::kmeans::params&,
 * raft::device_matrix_view<const half, int>,
 * std::optional<raft::device_vector_view<const float, int>>,
 * raft::device_matrix_view<float, int>, raft::host_scalar_view<float>,
 * raft::host_scalar_view<int>)
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::device_matrix_view<const half, int64_t> X,
         std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
         raft::device_matrix_view<float, int64_t> centroids,
         raft::host_scalar_view<float> inertia,
         raft::host_scalar_view<int64_t> n_iter);

/**
 * @brief Find clusters with k-means algorithm using batched processing of host data.
 *
 * Runs on multiple GPUs when `handle` carries an SNMG clique
 * (`raft::resource::is_multi_gpu(handle)`) or initialized RAFT comms
 * (`raft::resource::comms_initialized(handle)`), and on a single GPU otherwise.
 *
 * TODO: Evaluate replacing the extent type with int64_t. Reference issue:
 * https://github.com/NVIDIA/cuvs/issues/1961
 *
 * This overload supports out-of-core computation where the dataset resides
 * on the host. Data is processed in batches, streaming from host to
 * device. The batch size is controlled by `params.device_buffer_samples`.
 * Multiple batches are double-buffered when an auxiliary stream is available.
 * Without a stream pool, the fit uses one input buffer and remains correct but
 * serialized. One auxiliary stream is sufficient to overlap transfer and compute.
 * Pageable and unregistered `mmap`-backed input is read through
 * one batch-sized pinned host staging buffer per device buffer. The complete input is
 * never registered or copied into pinned memory. Already pinned input is transferred directly.
 * Overlap depends on the host reader supplying batches fast enough for the GPU.
 *
 * A pool memory resource is optional but recommended, especially for repeated
 * fits. Configure both pools before `fit` and before first using the handle's
 * workspace resources.
 *
 * Multi-GPU dispatch is selected automatically based on the handle state:
 *   - If `raft::resource::is_multi_gpu(handle)` (cuVS SNMG): the full dataset X
 *     is split across GPUs internally with an OpenMP parallel region and NCCL.
 *   - If `raft::resource::comms_initialized(handle)` (Dask/Ray/MPI): X is treated as
 *     this worker's partition, and RAFT communicators are used for collectives.
 *   - Otherwise: single-GPU batched k-means.
 *
 * With `params.init == InitMethod::KMeansPlusPlus` in multi-GPU mode, the
 * effective initialization sample must fit in GPU memory on every rank because
 * it is materialized on every device. Rank 0 must also have enough GPU memory
 * for the seeding workspace before centroids are broadcast.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <raft/core/resource/cuda_stream_pool.hpp>
 *   #include <raft/core/pinned_mdarray.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   #include <rmm/cuda_device.hpp>
 *   #include <rmm/cuda_stream_pool.hpp>
 *   #include <rmm/mr/per_device_resource.hpp>
 *   #include <rmm/mr/pool_memory_resource.hpp>
 *   #include <memory>
 *   using namespace cuvs::cluster;
 *   ...
 *   // Recommended for OOC fits: pool allocations and use one auxiliary copy stream.
 *   rmm::mr::pool_memory_resource pool_mr(
 *     rmm::mr::get_current_device_resource_ref(),
 *     rmm::percent_of_free_device_memory(80));
 *   rmm::mr::set_current_device_resource(pool_mr);
 *   raft::resources handle;
 *   raft::resource::set_cuda_stream_pool(
 *     handle, std::make_shared<rmm::cuda_stream_pool>(1));
 *
 *   cuvs::cluster::kmeans::params params;
 *   params.n_clusters = 100;
 *   params.device_buffer_samples = 100000;
 *   float inertia;
 *   int64_t n_iter;
 *
 *   // Pinned host input is important for OOC throughput.
 *   auto h_X = raft::make_pinned_matrix<float, int64_t>(handle, n_samples, n_features);
 *   auto X =
 *     raft::make_host_matrix_view<const float, int64_t>(h_X.data_handle(), n_samples, n_features);
 *
 *   // Centroids on device
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, params.n_clusters,
 * n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               std::nullopt,
 *               centroids.view(),
 *               raft::make_host_scalar_view(&inertia),
 *               raft::make_host_scalar_view(&n_iter));
 * @endcode
 *
 * @param[in]     handle        The raft handle. When a multi-GPU resource is
 *                              attached, multi-GPU dispatch is used automatically.
 * @param[in]     params        Parameters for KMeans model. Batch size is read from
 *                              params.device_buffer_samples.
 * @param[in]     X             Training instances on HOST memory. The data must
 *                              be in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[in]     sample_weight Optional weights for each observation in X (on host).
 *                              [len = n_samples]
 * @param[inout]  centroids     [in] When init is InitMethod::Array, use
 *                              centroids as the initial cluster centers.
 *                              [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 * @param[out]    n_iter        Number of iterations run.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::host_matrix_view<const float, int64_t> X,
         std::optional<raft::host_vector_view<const float, int64_t>> sample_weight,
         raft::device_matrix_view<float, int64_t> centroids,
         raft::host_scalar_view<float> inertia,
         raft::host_scalar_view<int64_t> n_iter);

/**
 * @brief Find clusters with k-means algorithm using batched processing of host data.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::host_matrix_view<const double, int64_t> X,
         std::optional<raft::host_vector_view<const double, int64_t>> sample_weight,
         raft::device_matrix_view<double, int64_t> centroids,
         raft::host_scalar_view<double> inertia,
         raft::host_scalar_view<int64_t> n_iter);

/**
 * @brief Find clusters with k-means algorithm.
 *   Initial centroids are chosen with k-means++ algorithm. Empty
 *   clusters are reinitialized by choosing new centroids with
 *   k-means++ algorithm.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<float, int>(handle, params.n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               std::nullopt,
 *               centroids,
 *               raft::make_scalar_view(&inertia),
 *               raft::make_scalar_view(&n_iter));
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[in]     sample_weight Optional weights for each observation in X.
 *                              [len = n_samples]
 * @param[inout]  centroids     [in] When init is InitMethod::Array, use
 *                              centroids as the initial cluster centers.
 *                              [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 * @param[out]    n_iter        Number of iterations run.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::device_matrix_view<const float, int> X,
         std::optional<raft::device_vector_view<const float, int>> sample_weight,
         raft::device_matrix_view<float, int> centroids,
         raft::host_scalar_view<float> inertia,
         raft::host_scalar_view<int> n_iter);

/**
 * @brief Find clusters with k-means algorithm.
 *   Initial centroids are chosen with k-means++ algorithm. Empty
 *   clusters are reinitialized by choosing new centroids with
 *   k-means++ algorithm.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int64_t n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, params.n_clusters,
 * n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               std::nullopt,
 *               centroids,
 *               raft::make_scalar_view(&inertia),
 *               raft::make_scalar_view(&n_iter));
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[in]     sample_weight Optional weights for each observation in X.
 *                              [len = n_samples]
 * @param[inout]  centroids     [in] When init is InitMethod::Array, use
 *                              centroids as the initial cluster centers.
 *                              [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 * @param[out]    n_iter        Number of iterations run.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::device_matrix_view<const float, int64_t> X,
         std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
         raft::device_matrix_view<float, int64_t> centroids,
         raft::host_scalar_view<float> inertia,
         raft::host_scalar_view<int64_t> n_iter);

/**
 * @brief Find clusters with k-means algorithm.
 *   Initial centroids are chosen with k-means++ algorithm. Empty
 *   clusters are reinitialized by choosing new centroids with
 *   k-means++ algorithm.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<double, int>(handle, params.n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               std::nullopt,
 *               centroids,
 *               raft::make_scalar_view(&inertia),
 *               raft::make_scalar_view(&n_iter));
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[in]     sample_weight Optional weights for each observation in X.
 *                              [len = n_samples]
 * @param[inout]  centroids     [in] When init is InitMethod::Array, use
 *                              centroids as the initial cluster centers.
 *                              [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 * @param[out]    n_iter        Number of iterations run.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::device_matrix_view<const double, int> X,
         std::optional<raft::device_vector_view<const double, int>> sample_weight,
         raft::device_matrix_view<double, int> centroids,
         raft::host_scalar_view<double> inertia,
         raft::host_scalar_view<int> n_iter);

/**
 * @brief Find clusters with k-means algorithm.
 *   Initial centroids are chosen with k-means++ algorithm. Empty
 *   clusters are reinitialized by choosing new centroids with
 *   k-means++ algorithm.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int64_t n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<double, int64_t>(handle, params.n_clusters,
 * n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               std::nullopt,
 *               centroids,
 *               raft::make_scalar_view(&inertia),
 *               raft::make_scalar_view(&n_iter));
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[in]     sample_weight Optional weights for each observation in X.
 *                              [len = n_samples]
 * @param[inout]  centroids     [in] When init is InitMethod::Array, use
 *                              centroids as the initial cluster centers.
 *                              [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 * @param[out]    n_iter        Number of iterations run.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::device_matrix_view<const double, int64_t> X,
         std::optional<raft::device_vector_view<const double, int64_t>> sample_weight,
         raft::device_matrix_view<double, int64_t> centroids,
         raft::host_scalar_view<double> inertia,
         raft::host_scalar_view<int64_t> n_iter);

/**
 * @brief Find clusters with k-means algorithm.
 *   Initial centroids are chosen with k-means++ algorithm. Empty
 *   clusters are reinitialized by choosing new centroids with
 *   k-means++ algorithm.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<float, int>(handle, params.n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               std::nullopt,
 *               centroids,
 *               raft::make_scalar_view(&inertia),
 *               raft::make_scalar_view(&n_iter));
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[in]     sample_weight Optional weights for each observation in X.
 *                              [len = n_samples]
 * @param[inout]  centroids     [in] When init is InitMethod::Array, use
 *                              centroids as the initial cluster centers.
 *                              [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 * @param[out]    n_iter        Number of iterations run.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         raft::device_matrix_view<const int8_t, int> X,
         std::optional<raft::device_vector_view<const int8_t, int>> sample_weight,
         raft::device_matrix_view<int8_t, int> centroids,
         raft::host_scalar_view<int8_t> inertia,
         raft::host_scalar_view<int> n_iter);

/**
 * @brief Find balanced clusters with k-means algorithm.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::balanced_params params;
 *   int64_t n_features = 15;
 *   int64_t n_clusters = 8;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               centroids);
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[out]  centroids       [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 */
void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::balanced_params const& params,
         raft::device_matrix_view<const float, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);

/**
 * @brief Find balanced clusters with k-means algorithm.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::balanced_params params;
 *   int64_t n_features = 15, n_clusters = 8;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               centroids);
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[inout]  centroids     [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 */
void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::balanced_params const& params,
         raft::device_matrix_view<const int8_t, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);

/**
 * @brief Find balanced clusters with k-means algorithm.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::balanced_params params;
 *   int64_t n_features = 15, n_clusters = 8;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               centroids);
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[inout]  centroids     [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 */
void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::balanced_params const& params,
         raft::device_matrix_view<const half, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);

/**
 * @brief Find balanced clusters with k-means algorithm.
 *
 * @note When `params.is_packed_binary` is true, `X.extent(1)` counts packed bytes,
 * and centroids must have `8 * X.extent(1)` floating-point coordinates. Bits are
 * expanded least-significant bit first to {-1, +1}; the selected metric operates
 * on those expanded vectors. CosineExpanded is not supported in packed binary mode.
 * With the flag disabled, uint8_t values are numeric.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::balanced_params params;
 *   int64_t n_features = 15, n_clusters = 8;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               centroids);
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[inout]  centroids     [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 */
void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::balanced_params const& params,
         raft::device_matrix_view<const uint8_t, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);

/**
 * @brief Predict the closest cluster each sample in X belongs to.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<float, int>(handle, params.n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               std::nullopt,
 *               centroids.view(),
 *               raft::make_scalar_view(&inertia),
 *               raft::make_scalar_view(&n_iter));
 *   ...
 *   auto labels = raft::make_device_vector<int, int>(handle, X.extent(0));
 *
 *   kmeans::predict(handle,
 *                   params,
 *                   X,
 *                   std::nullopt,
 *                   centroids.view(),
 *                   false,
 *                   labels.view(),
 *                   raft::make_scalar_view(&inertia));
 * @endcode
 *
 * @param[in]     handle           The raft handle.
 * @param[in]     params           Parameters for KMeans model.
 * @param[in]     X                New data to predict.
 *                                 [dim = n_samples x n_features]
 * @param[in]     sample_weight    Optional weights for each observation in X.
 *                                 [len = n_samples]
 * @param[in]     centroids        Cluster centroids. The data must be in
 *                                 row-major format.
 *                                 [dim = n_clusters x n_features]
 * @param[in]     normalize_weight True if the weights should be normalized
 * @param[out]    labels           Index of the cluster each sample in X
 *                                 belongs to.
 *                                 [len = n_samples]
 * @param[out]    inertia          Sum of squared distances of samples to
 *                                 their closest cluster center.
 */
void predict(raft::resources const& handle,
             const kmeans::params& params,
             raft::device_matrix_view<const float, int> X,
             std::optional<raft::device_vector_view<const float, int>> sample_weight,
             raft::device_matrix_view<const float, int> centroids,
             raft::device_vector_view<int, int> labels,
             bool normalize_weight,
             raft::host_scalar_view<float> inertia);

void predict(raft::resources const& handle,
             const kmeans::params& params,
             raft::device_matrix_view<const float, int64_t> X,
             std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<int64_t, int64_t> labels,
             bool normalize_weight,
             raft::host_scalar_view<float> inertia);

/**
 * @brief Predict the closest cluster each sample in X belongs to.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<float, int>(handle, params.n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               std::nullopt,
 *               centroids.view(),
 *               raft::make_scalar_view(&inertia),
 *               raft::make_scalar_view(&n_iter));
 *   ...
 *   auto labels = raft::make_device_vector<int64_t, int>(handle, X.extent(0));
 *
 *   kmeans::predict(handle,
 *                   params,
 *                   X,
 *                   std::nullopt,
 *                   centroids.view(),
 *                   false,
 *                   labels.view(),
 *                   raft::make_scalar_view(&inertia));
 * @endcode
 *
 * @param[in]     handle           The raft handle.
 * @param[in]     params           Parameters for KMeans model.
 * @param[in]     X                New data to predict.
 *                                 [dim = n_samples x n_features]
 * @param[in]     sample_weight    Optional weights for each observation in X.
 *                                 [len = n_samples]
 * @param[in]     centroids        Cluster centroids. The data must be in
 *                                 row-major format.
 *                                 [dim = n_clusters x n_features]
 * @param[in]     normalize_weight True if the weights should be normalized
 * @param[out]    labels           Index of the cluster each sample in X
 *                                 belongs to.
 *                                 [len = n_samples]
 * @param[out]    inertia          Sum of squared distances of samples to
 *                                 their closest cluster center.
 */
void predict(raft::resources const& handle,
             const kmeans::params& params,
             raft::device_matrix_view<const float, int64_t> X,
             std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<int64_t, int64_t> labels,
             bool normalize_weight,
             raft::host_scalar_view<float> inertia);

/**
 * @brief Predict the closest cluster each sample in X belongs to.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<double, int>(handle, params.n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               std::nullopt,
 *               centroids.view(),
 *               raft::make_scalar_view(&inertia),
 *               raft::make_scalar_view(&n_iter));
 *   ...
 *   auto labels = raft::make_device_vector<int, int>(handle, X.extent(0));
 *
 *   kmeans::predict(handle,
 *                   params,
 *                   X,
 *                   std::nullopt,
 *                   centroids.view(),
 *                   false,
 *                   labels.view(),
 *                   raft::make_scalar_view(&inertia));
 * @endcode
 *
 * @param[in]     handle           The raft handle.
 * @param[in]     params           Parameters for KMeans model.
 * @param[in]     X                New data to predict.
 *                                 [dim = n_samples x n_features]
 * @param[in]     sample_weight    Optional weights for each observation in X.
 *                                 [len = n_samples]
 * @param[in]     centroids        Cluster centroids. The data must be in
 *                                 row-major format.
 *                                 [dim = n_clusters x n_features]
 * @param[in]     normalize_weight True if the weights should be normalized
 * @param[out]    labels           Index of the cluster each sample in X
 *                                 belongs to.
 *                                 [len = n_samples]
 * @param[out]    inertia          Sum of squared distances of samples to
 *                                 their closest cluster center.
 */
void predict(raft::resources const& handle,
             const kmeans::params& params,
             raft::device_matrix_view<const double, int> X,
             std::optional<raft::device_vector_view<const double, int>> sample_weight,
             raft::device_matrix_view<const double, int> centroids,
             raft::device_vector_view<int, int> labels,
             bool normalize_weight,
             raft::host_scalar_view<double> inertia);

/**
 * @brief Predict the closest cluster each sample in X belongs to.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<double, int>(handle, params.n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               std::nullopt,
 *               centroids.view(),
 *               raft::make_scalar_view(&inertia),
 *               raft::make_scalar_view(&n_iter));
 *   ...
 *   auto labels = raft::make_device_vector<int64_t, int>(handle, X.extent(0));
 *
 *   kmeans::predict(handle,
 *                   params,
 *                   X,
 *                   std::nullopt,
 *                   centroids.view(),
 *                   false,
 *                   labels.view(),
 *                   raft::make_scalar_view(&inertia));
 * @endcode
 *
 * @param[in]     handle           The raft handle.
 * @param[in]     params           Parameters for KMeans model.
 * @param[in]     X                New data to predict.
 *                                 [dim = n_samples x n_features]
 * @param[in]     sample_weight    Optional weights for each observation in X.
 *                                 [len = n_samples]
 * @param[in]     centroids        Cluster centroids. The data must be in
 *                                 row-major format.
 *                                 [dim = n_clusters x n_features]
 * @param[in]     normalize_weight True if the weights should be normalized
 * @param[out]    labels           Index of the cluster each sample in X
 *                                 belongs to.
 *                                 [len = n_samples]
 * @param[out]    inertia          Sum of squared distances of samples to
 *                                 their closest cluster center.
 */
void predict(raft::resources const& handle,
             const kmeans::params& params,
             raft::device_matrix_view<const double, int64_t> X,
             std::optional<raft::device_vector_view<const double, int64_t>> sample_weight,
             raft::device_matrix_view<const double, int64_t> centroids,
             raft::device_vector_view<int64_t, int64_t> labels,
             bool normalize_weight,
             raft::host_scalar_view<double> inertia);

/**
 * @brief Predict the closest cluster each sample in X belongs to.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int n_samples = 10000, n_features = 15;
 *   auto X = raft::make_device_matrix<half, int>(handle, n_samples, n_features);
 *   ...
 *   float inertia;
 *   int n_iter;
 *   auto centroids =
 *     raft::make_device_matrix<float, int>(handle, params.n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               raft::make_const_mdspan(X.view()),
 *               std::nullopt,
 *               centroids.view(),
 *               raft::make_host_scalar_view(&inertia),
 *               raft::make_host_scalar_view(&n_iter));
 *   ...
 *   auto labels = raft::make_device_vector<int, int>(handle, n_samples);
 *
 *   kmeans::predict(handle,
 *                   params,
 *                   raft::make_const_mdspan(X.view()),
 *                   std::nullopt,
 *                   raft::make_const_mdspan(centroids.view()),
 *                   labels.view(),
 *                   false,
 *                   raft::make_host_scalar_view(&inertia));
 * @endcode
 *
 * @param[in]     handle           The raft handle.
 * @param[in]     params           Parameters for KMeans model.
 * @param[in]     X                New FP16 data to predict.
 *                                 [dim = n_samples x n_features]
 * @param[in]     sample_weight    Optional FP32 weights for each observation in X.
 *                                 [len = n_samples]
 * @param[in]     centroids        FP32 cluster centroids. The data must be in
 *                                 row-major format.
 *                                 [dim = n_clusters x n_features]
 * @param[out]    labels           Index of the cluster each sample in X
 *                                 belongs to.
 *                                 [len = n_samples]
 * @param[in]     normalize_weight True if the weights should be normalized
 * @param[out]    inertia          Sum of squared distances of samples to
 *                                 their closest cluster center.
 */
void predict(raft::resources const& handle,
             const kmeans::params& params,
             raft::device_matrix_view<const half, int> X,
             std::optional<raft::device_vector_view<const float, int>> sample_weight,
             raft::device_matrix_view<const float, int> centroids,
             raft::device_vector_view<int, int> labels,
             bool normalize_weight,
             raft::host_scalar_view<float> inertia);

/**
 * @brief Predict the closest cluster each sample in X belongs to.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int64_t n_samples = 10000, n_features = 15;
 *   auto X = raft::make_device_matrix<half, int64_t>(handle, n_samples, n_features);
 *   ...
 *   float inertia;
 *   int64_t n_iter;
 *   auto centroids =
 *     raft::make_device_matrix<float, int64_t>(handle, params.n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               raft::make_const_mdspan(X.view()),
 *               std::nullopt,
 *               centroids.view(),
 *               raft::make_host_scalar_view(&inertia),
 *               raft::make_host_scalar_view(&n_iter));
 *   ...
 *   auto labels = raft::make_device_vector<int, int64_t>(handle, n_samples);
 *
 *   kmeans::predict(handle,
 *                   params,
 *                   raft::make_const_mdspan(X.view()),
 *                   std::nullopt,
 *                   raft::make_const_mdspan(centroids.view()),
 *                   labels.view(),
 *                   false,
 *                   raft::make_host_scalar_view(&inertia));
 * @endcode
 *
 * @param[in]     handle           The raft handle.
 * @param[in]     params           Parameters for KMeans model.
 * @param[in]     X                New FP16 data to predict.
 *                                 [dim = n_samples x n_features]
 * @param[in]     sample_weight    Optional FP32 weights for each observation in X.
 *                                 [len = n_samples]
 * @param[in]     centroids        FP32 cluster centroids. The data must be in
 *                                 row-major format.
 *                                 [dim = n_clusters x n_features]
 * @param[out]    labels           Index of the cluster each sample in X
 *                                 belongs to. Cluster ids fit `int`, since
 *                                 `params.n_clusters` is an `int`.
 *                                 [len = n_samples]
 * @param[in]     normalize_weight True if the weights should be normalized
 * @param[out]    inertia          Sum of squared distances of samples to
 *                                 their closest cluster center.
 */
void predict(raft::resources const& handle,
             const kmeans::params& params,
             raft::device_matrix_view<const half, int64_t> X,
             std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<int, int64_t> labels,
             bool normalize_weight,
             raft::host_scalar_view<float> inertia);

/**
 * @brief Predict the closest cluster each sample in X belongs to.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::balanced_params params;
 *   int64_t n_features = 15, n_clusters = 8;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               centroids.view());
 *   ...
 *   auto labels = raft::make_device_vector<uint32_t, int64_t>(handle, X.extent(0));
 *
 *   kmeans::predict(handle,
 *                   params,
 *                   X,
 *                   centroids.view(),
 *                   labels.view());
 * @endcode
 *
 * @param[in]     handle           The raft handle.
 * @param[in]     params           Parameters for KMeans model.
 * @param[in]     X                New data to predict.
 *                                 [dim = n_samples x n_features]
 * @param[in]     centroids        Cluster centroids. The data must be in
 *                                 row-major format.
 *                                 [dim = n_clusters x n_features]
 * @param[out]    labels           Index of the cluster each sample in X
 *                                 belongs to.
 *                                 [len = n_samples]
 */
void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const int8_t, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels);

/**
 * @brief Predict the closest cluster each sample in X belongs to.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::balanced_params params;
 *   int64_t n_features = 15, n_clusters = 8;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               centroids.view());
 *   ...
 *   auto labels = raft::make_device_vector<int, int64_t>(handle, X.extent(0));
 *
 *   kmeans::predict(handle,
 *                   params,
 *                   X,
 *                   centroids.view(),
 *                   labels.view());
 * @endcode
 *
 * @param[in]     handle           The raft handle.
 * @param[in]     params           Parameters for KMeans model.
 * @param[in]     X                New data to predict.
 *                                 [dim = n_samples x n_features]
 * @param[in]     centroids        Cluster centroids. The data must be in
 *                                 row-major format.
 *                                 [dim = n_clusters x n_features]
 * @param[out]    labels           Index of the cluster each sample in X
 *                                 belongs to.
 *                                 [len = n_samples]
 */
void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const int8_t, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<int, int64_t> labels);

/**
 * @brief Predict the closest cluster each sample in X belongs to.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::balanced_params params;
 *   int64_t n_features = 15, n_clusters = 8;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               centroids.view());
 *   ...
 *   auto labels = raft::make_device_vector<int, int64_t>(handle, X.extent(0));
 *
 *   kmeans::predict(handle,
 *                   params,
 *                   X,
 *                   centroids.view(),
 *                   labels.view());
 * @endcode
 *
 * @param[in]     handle           The raft handle.
 * @param[in]     params           Parameters for KMeans model.
 * @param[in]     X                New data to predict.
 *                                 [dim = n_samples x n_features]
 * @param[in]     centroids        Cluster centroids. The data must be in
 *                                 row-major format.
 *                                 [dim = n_clusters x n_features]
 * @param[out]    labels           Index of the cluster each sample in X
 *                                 belongs to.
 *                                 [len = n_samples]
 */
void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const float, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<int, int64_t> labels);

/**
 * @brief Predict the closest cluster each sample in X belongs to.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::balanced_params params;
 *   int64_t n_features = 15, n_clusters = 8;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               centroids.view());
 *   ...
 *   auto labels = raft::make_device_vector<uint32_t, int64_t>(handle, X.extent(0));
 *
 *   kmeans::predict(handle,
 *                   params,
 *                   X,
 *                   centroids.view(),
 *                   labels.view());
 * @endcode
 *
 * @param[in]     handle           The raft handle.
 * @param[in]     params           Parameters for KMeans model.
 * @param[in]     X                New data to predict.
 *                                 [dim = n_samples x n_features]
 * @param[in]     centroids        Cluster centroids. The data must be in
 *                                 row-major format.
 *                                 [dim = n_clusters x n_features]
 * @param[out]    labels           Index of the cluster each sample in X
 *                                 belongs to.
 *                                 [len = n_samples]
 */
void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const float, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels);

/**
 * @brief Predict the closest cluster each sample in X belongs to.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::balanced_params params;
 *   int64_t n_features = 15, n_clusters = 8;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               centroids.view());
 *   ...
 *   auto labels = raft::make_device_vector<uint32_t, int64_t>(handle, X.extent(0));
 *
 *   kmeans::predict(handle,
 *                   params,
 *                   X,
 *                   centroids.view(),
 *                   labels.view());
 * @endcode
 *
 * @param[in]     handle           The raft handle.
 * @param[in]     params           Parameters for KMeans model.
 * @param[in]     X                New data to predict.
 *                                 [dim = n_samples x n_features]
 * @param[in]     centroids        Cluster centroids. The data must be in
 *                                 row-major format.
 *                                 [dim = n_clusters x n_features]
 * @param[out]    labels           Index of the cluster each sample in X
 *                                 belongs to.
 *                                 [len = n_samples]
 */
void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const half, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels);

/**
 * @brief Predict the closest cluster each sample in X belongs to.
 *
 * @note When `params.is_packed_binary` is true, `X.extent(1)` counts packed bytes,
 * and centroids must have `8 * X.extent(1)` floating-point coordinates. Bits are
 * expanded least-significant bit first to {-1, +1}; the selected metric operates
 * on those expanded vectors. CosineExpanded is not supported in packed binary mode.
 * With the flag disabled, uint8_t values are numeric.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::balanced_params params;
 *   int64_t n_features = 15, n_clusters = 8;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, n_features);
 *
 *   kmeans::fit(handle,
 *               params,
 *               X,
 *               centroids.view());
 *   ...
 *   auto labels = raft::make_device_vector<uint32_t, int64_t>(handle, X.extent(0));
 *
 *   kmeans::predict(handle,
 *                   params,
 *                   X,
 *                   centroids.view(),
 *                   labels.view());
 * @endcode
 *
 * @param[in]     handle           The raft handle.
 * @param[in]     params           Parameters for KMeans model.
 * @param[in]     X                New data to predict.
 *                                 [dim = n_samples x n_features]
 * @param[in]     centroids        Cluster centroids. The data must be in
 *                                 row-major format.
 *                                 [dim = n_clusters x n_features]
 * @param[out]    labels           Index of the cluster each sample in X
 *                                 belongs to.
 *                                 [len = n_samples]
 */
void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::balanced_params const& params,
             raft::device_matrix_view<const uint8_t, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels);

/**
 * @brief Compute k-means clustering and predicts cluster index for each sample
 * in the input.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<float, int>(handle, params.n_clusters, n_features);
 *   auto labels = raft::make_device_vector<int, int>(handle, X.extent(0));
 *
 *   kmeans::fit_predict(handle,
 *                       params,
 *                       X,
 *                       std::nullopt,
 *                       centroids.view(),
 *                       labels.view(),
 *                       raft::make_scalar_view(&inertia),
 *                       raft::make_scalar_view(&n_iter));
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must be
 *                              in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[in]     sample_weight Optional weights for each observation in X.
 *                              [len = n_samples]
 * @param[inout]  centroids     Optional
 *                              [in] When init is InitMethod::Array, use
 *                              centroids  as the initial cluster centers
 *                              [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    labels        Index of the cluster each sample in X belongs
 *                              to.
 *                              [len = n_samples]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 * @param[out]    n_iter        Number of iterations run.
 */
void fit_predict(raft::resources const& handle,
                 const kmeans::params& params,
                 raft::device_matrix_view<const float, int> X,
                 std::optional<raft::device_vector_view<const float, int>> sample_weight,
                 std::optional<raft::device_matrix_view<float, int>> centroids,
                 raft::device_vector_view<int, int> labels,
                 raft::host_scalar_view<float> inertia,
                 raft::host_scalar_view<int> n_iter);

/**
 * @brief Compute k-means clustering and predicts cluster index for each sample
 * in the input.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int64_t n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, params.n_clusters,
 * n_features); auto labels = raft::make_device_vector<int64_t, int64_t>(handle, X.extent(0));
 *
 *   kmeans::fit_predict(handle,
 *                       params,
 *                       X,
 *                       std::nullopt,
 *                       centroids.view(),
 *                       labels.view(),
 *                       raft::make_scalar_view(&inertia),
 *                       raft::make_scalar_view(&n_iter));
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must be
 *                              in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[in]     sample_weight Optional weights for each observation in X.
 *                              [len = n_samples]
 * @param[inout]  centroids     Optional
 *                              [in] When init is InitMethod::Array, use
 *                              centroids  as the initial cluster centers
 *                              [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    labels        Index of the cluster each sample in X belongs
 *                              to.
 *                              [len = n_samples]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 * @param[out]    n_iter        Number of iterations run.
 */
void fit_predict(raft::resources const& handle,
                 const kmeans::params& params,
                 raft::device_matrix_view<const float, int64_t> X,
                 std::optional<raft::device_vector_view<const float, int64_t>> sample_weight,
                 std::optional<raft::device_matrix_view<float, int64_t>> centroids,
                 raft::device_vector_view<int64_t, int64_t> labels,
                 raft::host_scalar_view<float> inertia,
                 raft::host_scalar_view<int64_t> n_iter);

/**
 * @brief Compute k-means clustering and predicts cluster index for each sample
 * in the input.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<double, int>(handle, params.n_clusters, n_features);
 *   auto labels = raft::make_device_vector<int, int>(handle, X.extent(0));
 *
 *   kmeans::fit_predict(handle,
 *                       params,
 *                       X,
 *                       std::nullopt,
 *                       centroids.view(),
 *                       labels.view(),
 *                       raft::make_scalar_view(&inertia),
 *                       raft::make_scalar_view(&n_iter));
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must be
 *                              in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[in]     sample_weight Optional weights for each observation in X.
 *                              [len = n_samples]
 * @param[inout]  centroids     Optional
 *                              [in] When init is InitMethod::Array, use
 *                              centroids  as the initial cluster centers
 *                              [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    labels        Index of the cluster each sample in X belongs
 *                              to.
 *                              [len = n_samples]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 * @param[out]    n_iter        Number of iterations run.
 */
void fit_predict(raft::resources const& handle,
                 const kmeans::params& params,
                 raft::device_matrix_view<const double, int> X,
                 std::optional<raft::device_vector_view<const double, int>> sample_weight,
                 std::optional<raft::device_matrix_view<double, int>> centroids,
                 raft::device_vector_view<int, int> labels,
                 raft::host_scalar_view<double> inertia,
                 raft::host_scalar_view<int> n_iter);

/**
 * @brief Compute k-means clustering and predicts cluster index for each sample
 * in the input.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::params params;
 *   int64_t n_features = 15, inertia, n_iter;
 *   auto centroids = raft::make_device_matrix<double, int64_t>(handle, params.n_clusters,
 * n_features); auto labels = raft::make_device_vector<int64_t, int64_t>(handle, X.extent(0));
 *
 *   kmeans::fit_predict(handle,
 *                       params,
 *                       X,
 *                       std::nullopt,
 *                       centroids.view(),
 *                       labels.view(),
 *                       raft::make_scalar_view(&inertia),
 *                       raft::make_scalar_view(&n_iter));
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must be
 *                              in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[in]     sample_weight Optional weights for each observation in X.
 *                              [len = n_samples]
 * @param[inout]  centroids     Optional
 *                              [in] When init is InitMethod::Array, use
 *                              centroids  as the initial cluster centers
 *                              [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    labels        Index of the cluster each sample in X belongs
 *                              to.
 *                              [len = n_samples]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 * @param[out]    n_iter        Number of iterations run.
 */
void fit_predict(raft::resources const& handle,
                 const kmeans::params& params,
                 raft::device_matrix_view<const double, int64_t> X,
                 std::optional<raft::device_vector_view<const double, int64_t>> sample_weight,
                 std::optional<raft::device_matrix_view<double, int64_t>> centroids,
                 raft::device_vector_view<int64_t, int64_t> labels,
                 raft::host_scalar_view<double> inertia,
                 raft::host_scalar_view<int64_t> n_iter);

/**
 * @brief Compute balanced k-means clustering and predicts cluster index for each sample
 * in the input.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::balanced_params params;
 *   int64_t n_features = 15, n_clusters = 8;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, n_features);
 *   auto labels = raft::make_device_vector<int, int64_t>(handle, X.extent(0));
 *
 *   kmeans::fit_predict(handle,
 *                       params,
 *                       X,
 *                       centroids.view(),
 *                       labels.view());
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must be
 *                              in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[inout]  centroids     Optional
 *                              [in] When init is InitMethod::Array, use
 *                              centroids  as the initial cluster centers
 *                              [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    labels        Index of the cluster each sample in X belongs
 *                              to.
 *                              [len = n_samples]
 */
void fit_predict(const raft::resources& handle,
                 cuvs::cluster::kmeans::balanced_params const& params,
                 raft::device_matrix_view<const float, int64_t> X,
                 raft::device_matrix_view<float, int64_t> centroids,
                 raft::device_vector_view<uint32_t, int64_t> labels);

/**
 * @brief Compute balanced k-means clustering and predicts cluster index for each sample
 * in the input.
 *
 * @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *   using namespace  cuvs::cluster;
 *   ...
 *   raft::resources handle;
 *   cuvs::cluster::kmeans::balanced_params params;
 *   int64_t n_features = 15, n_clusters = 8;
 *   auto centroids = raft::make_device_matrix<float, int64_t>(handle, n_clusters, n_features);
 *   auto labels = raft::make_device_vector<int, int64_t>(handle, X.extent(0));
 *
 *   kmeans::fit_predict(handle,
 *                       params,
 *                       X,
 *                       centroids.view(),
 *                       labels.view());
 * @endcode
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must be
 *                              in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[inout]  centroids     Optional
 *                              [in] When init is InitMethod::Array, use
 *                              centroids  as the initial cluster centers
 *                              [out] The generated centroids from the
 *                              kmeans algorithm are stored at the address
 *                              pointed by 'centroids'.
 *                              [dim = n_clusters x n_features]
 * @param[out]    labels        Index of the cluster each sample in X belongs
 *                              to.
 *                              [len = n_samples]
 */
void fit_predict(const raft::resources& handle,
                 cuvs::cluster::kmeans::balanced_params const& params,
                 raft::device_matrix_view<const int8_t, int64_t> X,
                 raft::device_matrix_view<float, int64_t> centroids,
                 raft::device_vector_view<uint32_t, int64_t> labels);

/**
 * @brief Transform X to a cluster-distance space.
 *
 * Supports L2Expanded, L2SqrtExpanded, L2Unexpanded and L2SqrtUnexpanded through
 * `params.metric`. The unexpanded metrics compute distances directly from
 * coordinate differences, avoiding cancellation for points close to centroids.
 * Input rows are processed in batches controlled by `params.batch_samples`.
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format
 *                              [dim = n_samples x n_features]
 * @param[in]     centroids     Cluster centroids. The data must be in row-major format.
 *                              [dim = n_clusters x n_features]
 * @param[out]    X_new         X transformed in the new space.
 *                              [dim = n_samples x n_clusters]
 */
void transform(raft::resources const& handle,
               const kmeans::params& params,
               raft::device_matrix_view<const float, int> X,
               raft::device_matrix_view<const float, int> centroids,
               raft::device_matrix_view<float, int> X_new);

/**
 * @brief Transform X to a cluster-distance space.
 *
 * Supports L2Expanded, L2SqrtExpanded, L2Unexpanded and L2SqrtUnexpanded through
 * `params.metric`. The unexpanded metrics compute distances directly from
 * coordinate differences, avoiding cancellation for points close to centroids.
 * Input rows are processed in batches controlled by `params.batch_samples`.
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for KMeans model.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format
 *                              [dim = n_samples x n_features]
 * @param[in]     centroids     Cluster centroids. The data must be in row-major format.
 *                              [dim = n_clusters x n_features]
 * @param[out]    X_new         X transformed in the new space.
 *                              [dim = n_samples x n_clusters]
 */
void transform(raft::resources const& handle,
               const kmeans::params& params,
               raft::device_matrix_view<const double, int> X,
               raft::device_matrix_view<const double, int> centroids,
               raft::device_matrix_view<double, int> X_new);

/**
 * @brief Compute (optionally weighted) cluster cost
 *
 * @param[in]  handle         The raft handle
 * @param[in]  X              Training instances to cluster. The data must
 *                            be in row-major format.
 *                            [dim = n_samples x n_features]
 * @param[in]  centroids      Cluster centroids. The data must be in
 *                            row-major format.
 *                            [dim = n_clusters x n_features]
 * @param[out] cost           Resulting cluster cost
 * @param[in]  sample_weight  Optional per-sample weights.
 *                            [len = n_samples]
 *
 */
void cluster_cost(
  const raft::resources& handle,
  raft::device_matrix_view<const float, int> X,
  raft::device_matrix_view<const float, int> centroids,
  raft::host_scalar_view<float> cost,
  std::optional<raft::device_vector_view<const float, int>> sample_weight = std::nullopt);

/**
 * @brief Compute cluster cost
 *
 * @param[in]  handle         The raft handle
 * @param[in]  X              Training instances to cluster. The data must
 *                            be in row-major format.
 *                            [dim = n_samples x n_features]
 * @param[in]  centroids      Cluster centroids. The data must be in
 *                            row-major format.
 *                            [dim = n_clusters x n_features]
 * @param[out] cost           Resulting cluster cost
 * @param[in]  sample_weight  Optional per-sample weights.
 *                            [len = n_samples]
 */
void cluster_cost(
  const raft::resources& handle,
  raft::device_matrix_view<const double, int> X,
  raft::device_matrix_view<const double, int> centroids,
  raft::host_scalar_view<double> cost,
  std::optional<raft::device_vector_view<const double, int>> sample_weight = std::nullopt);

/**
 * @brief Compute (optionally weighted) cluster cost
 *
 * @param[in]  handle         The raft handle
 * @param[in]  X              Training instances to cluster. The data must
 *                            be in row-major format.
 *                            [dim = n_samples x n_features]
 * @param[in]  centroids      FP32 cluster centroids. The data must be in
 *                            row-major format.
 *                            [dim = n_clusters x n_features]
 * @param[out] cost           Resulting cluster cost
 * @param[in]  sample_weight  Optional per-sample FP32 weights.
 *                            [len = n_samples]
 */
void cluster_cost(
  const raft::resources& handle,
  raft::device_matrix_view<const half, int> X,
  raft::device_matrix_view<const float, int> centroids,
  raft::host_scalar_view<float> cost,
  std::optional<raft::device_vector_view<const float, int>> sample_weight = std::nullopt);

/**
 * @brief Compute (optionally weighted) cluster cost
 *
 * @param[in]  handle         The raft handle
 * @param[in]  X              Training instances to cluster. The data must
 *                            be in row-major format.
 *                            [dim = n_samples x n_features]
 * @param[in]  centroids      Cluster centroids. The data must be in
 *                            row-major format.
 *                            [dim = n_clusters x n_features]
 * @param[out] cost           Resulting cluster cost
 * @param[in]  sample_weight  Optional per-sample weights.
 *                            [len = n_samples]
 */
void cluster_cost(
  const raft::resources& handle,
  raft::device_matrix_view<const float, int64_t> X,
  raft::device_matrix_view<const float, int64_t> centroids,
  raft::host_scalar_view<float> cost,
  std::optional<raft::device_vector_view<const float, int64_t>> sample_weight = std::nullopt);

/**
 * @brief Compute (optionally weighted) cluster cost
 *
 * @param[in]  handle         The raft handle
 * @param[in]  X              Training instances to cluster. The data must
 *                            be in row-major format.
 *                            [dim = n_samples x n_features]
 * @param[in]  centroids      Cluster centroids. The data must be in
 *                            row-major format.
 *                            [dim = n_clusters x n_features]
 * @param[out] cost           Resulting cluster cost
 * @param[in]  sample_weight  Optional per-sample weights.
 *                            [len = n_samples]
 */
void cluster_cost(
  const raft::resources& handle,
  raft::device_matrix_view<const double, int64_t> X,
  raft::device_matrix_view<const double, int64_t> centroids,
  raft::host_scalar_view<double> cost,
  std::optional<raft::device_vector_view<const double, int64_t>> sample_weight = std::nullopt);

/**
 * @brief Compute (optionally weighted) cluster cost
 *
 * @param[in]  handle         The raft handle
 * @param[in]  X              Training instances to cluster. The data must
 *                            be in row-major format.
 *                            [dim = n_samples x n_features]
 * @param[in]  centroids      FP32 cluster centroids. The data must be in
 *                            row-major format.
 *                            [dim = n_clusters x n_features]
 * @param[out] cost           Resulting cluster cost
 * @param[in]  sample_weight  Optional per-sample FP32 weights.
 *                            [len = n_samples]
 */
void cluster_cost(
  const raft::resources& handle,
  raft::device_matrix_view<const half, int64_t> X,
  raft::device_matrix_view<const float, int64_t> centroids,
  raft::host_scalar_view<float> cost,
  std::optional<raft::device_vector_view<const float, int64_t>> sample_weight = std::nullopt);
/**
 * @}
 */

#ifdef CUVS_BUILD_MG_ALGOS
/**
 * @defgroup kmeans_mg Multi-GPU / out-of-core k-means fit (multiple partitions per rank)
 * @{
 *
 * @brief k-means `fit` overloads where each rank passes a `std::vector` of local
 * data partitions.
 *
 * Runs on multiple GPUs when `handle` carries an SNMG clique
 * (`raft::resource::is_multi_gpu(handle)`) or initialized RAFT comms
 * (`raft::resource::comms_initialized(handle)`).
 * @code{.cpp}
 *   raft::resources handle; // NCCL comms or SNMG clique attached
 *   // One partition per rank:
 *   cuvs::cluster::kmeans::fit(handle, params, local_X, std::nullopt,
 *                              centroids, inertia, n_iter);
 *   // Multiple partitions per rank:
 *   cuvs::cluster::kmeans::fit(handle, params, local_X_parts, std::nullopt,
 *                              centroids, inertia, n_iter);
 * @endcode
 */

/**
 * @brief Multi-GPU k-means fit with one or more local data
 *        partitions per rank.
 *
 * Each rank supplies its local training data as a vector of partitions. For
 * host-resident partitions the implementation streams each partition using
 * `params.device_buffer_samples` (per rank). For device-resident partitions
 * `device_buffer_samples` is ignored and each local partition is processed in full.
 * Host partitions spanning multiple batches are double-buffered when an auxiliary stream
 * is available. Each rank needs one auxiliary stream for transfer/compute overlap;
 * otherwise execution uses one input buffer and is correct but serialized. Pageable and
 * unregistered `mmap`-backed partitions use bounded pinned host staging buffers;
 * already pinned partitions are transferred directly. Overlap depends on the
 * host reader supplying batches fast enough for the GPU. A per-device memory pool is also
 * recommended.
 * With `raft::device_resources_snmg`, configure these before `fit` with
 * `handle.set_stream_pool(1)` and `handle.set_memory_pool(percent)`; both calls
 * apply the setting to every device managed by the handle. With independently
 * managed per-rank resources, configure the stream pool and current RMM memory
 * resource in each process.
 *
 * The active backend is selected by the resources attached to
 * `handle`:
 *   - When `raft::resource::is_multi_gpu(handle)` is true (SNMG clique), the
 *     call must be issued from inside an OpenMP region with one thread per
 *     rank in the clique.
 *   - Otherwise, multi-process NCCL comms must be initialized on the handle
 *     (`raft::resource::comms_initialized(handle)`); each process supplies its
 *     own local partitions.
 *
 * @param[in]     handle              The raft handle. Must have NCCL comms or
 *                                    a SNMG clique initialized.
 * @param[in]     params              K-means parameters. For host-resident
 *                                    partitions the per-rank streaming batch
 *                                    size is read from
 *                                    `params.device_buffer_samples`; it is
 *                                    ignored for device-resident partitions.
 * @param[in]     X_parts             Per-partition local data on this rank.
 *                                    Each entry is [n_rows_i x n_features].
 * @param[in]     sample_weight_parts Optional per-partition row weights with
 *                                    one vector per data partition.
 * @param[inout]  centroids           Device matrix [n_clusters x n_features].
 *                                    On entry, used as the initial centers
 *                                    when `params.init == InitMethod::Array`.
 *                                    On return, holds the converged
 *                                    centroids.
 * @param[out]    inertia             Host scalar receiving the final
 *                                    clustering cost.
 * @param[out]    n_iter              Host scalar receiving the iteration
 *                                    count at which the run terminated.
 */
void fit(
  raft::resources const& handle,
  const cuvs::cluster::kmeans::params& params,
  const std::vector<raft::device_matrix_view<const float, int>>& X_parts,
  const std::optional<std::vector<raft::device_vector_view<const float, int>>>& sample_weight_parts,
  raft::device_matrix_view<float, int> centroids,
  raft::host_scalar_view<float> inertia,
  raft::host_scalar_view<int> n_iter);

/**
 * @brief Multi-GPU k-means fit.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         const std::vector<raft::device_matrix_view<const float, int64_t>>& X_parts,
         const std::optional<std::vector<raft::device_vector_view<const float, int64_t>>>&
           sample_weight_parts,
         raft::device_matrix_view<float, int64_t> centroids,
         raft::host_scalar_view<float> inertia,
         raft::host_scalar_view<int64_t> n_iter);

/**
 * @brief Multi-GPU k-means fit.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         const std::vector<raft::device_matrix_view<const double, int>>& X_parts,
         const std::optional<std::vector<raft::device_vector_view<const double, int>>>&
           sample_weight_parts,
         raft::device_matrix_view<double, int> centroids,
         raft::host_scalar_view<double> inertia,
         raft::host_scalar_view<int> n_iter);

/**
 * @brief Multi-GPU k-means fit.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         const std::vector<raft::device_matrix_view<const double, int64_t>>& X_parts,
         const std::optional<std::vector<raft::device_vector_view<const double, int64_t>>>&
           sample_weight_parts,
         raft::device_matrix_view<double, int64_t> centroids,
         raft::host_scalar_view<double> inertia,
         raft::host_scalar_view<int64_t> n_iter);

/**
 * @brief Multi-GPU / out-of-core k-means fit.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         const std::vector<raft::host_matrix_view<const float, int64_t>>& X_parts,
         const std::optional<std::vector<raft::host_vector_view<const float, int64_t>>>&
           sample_weight_parts,
         raft::device_matrix_view<float, int64_t> centroids,
         raft::host_scalar_view<float> inertia,
         raft::host_scalar_view<int64_t> n_iter);

/**
 * @brief Multi-GPU / out-of-core k-means fit.
 */
void fit(raft::resources const& handle,
         const cuvs::cluster::kmeans::params& params,
         const std::vector<raft::host_matrix_view<const double, int64_t>>& X_parts,
         const std::optional<std::vector<raft::host_vector_view<const double, int64_t>>>&
           sample_weight_parts,
         raft::device_matrix_view<double, int64_t> centroids,
         raft::host_scalar_view<double> inertia,
         raft::host_scalar_view<int64_t> n_iter);

/**
 * @}
 */
#endif

namespace helpers {
/**
 * @defgroup kmeans_helpers k-means API helpers
 * @{
 */

/**
 * @brief Automatically find the optimal value of k using a binary search.
 * This method maximizes the Calinski-Harabasz Index while minimizing the per-cluster inertia.
 *
 *  @code{.cpp}
 *   #include <raft/core/resources.hpp>
 *   #include <cuvs/cluster/kmeans.hpp>
 *
 *   #include <raft/random/make_blobs.cuh>
 *
 *   using namespace  cuvs::cluster;
 *
 *   raft::handle_t handle;
 *   int n_samples = 100, n_features = 15, n_clusters = 10;
 *   auto X = raft::make_device_matrix<float, int>(handle, n_samples, n_features);
 *   auto labels = raft::make_device_vector<float, int>(handle, n_samples);
 *
 *   raft::random::make_blobs(handle, X, labels, n_clusters);
 *
 *   auto best_k = raft::make_host_scalar<int>(0);
 *   auto n_iter = raft::make_host_scalar<int>(0);
 *   auto inertia = raft::make_host_scalar<int>(0);
 *
 *   kmeans::find_k(handle, X, best_k.view(), inertia.view(), n_iter.view(), n_clusters+1);
 *
 * @endcode
 *
 * @param handle raft handle
 * @param X input observations (shape n_samples, n_dims)
 * @param best_k best k found from binary search
 * @param inertia inertia of best k found
 * @param n_iter number of iterations used to find best k
 * @param kmax maximum k to try in search
 * @param kmin minimum k to try in search (should be >= 1)
 * @param maxiter maximum number of iterations to run
 * @param tol tolerance for early stopping convergence
 */
void find_k(raft::resources const& handle,
            raft::device_matrix_view<const float, int> X,
            raft::host_scalar_view<int> best_k,
            raft::host_scalar_view<float> inertia,
            raft::host_scalar_view<int> n_iter,
            int kmax,
            int kmin    = 1,
            int maxiter = 100,
            float tol   = 1e-3);
/**
 * @}
 */
}  // namespace helpers

namespace experimental {

/**
 * @defgroup superkmeans Experimental SuperKMeans APIs
 * @{
 */

/**
 * Simple object to specify hyper-parameters to the SuperKMeans algorithm.
 *
 * SuperKMeans is Lloyd's k-means with a pruned assignment step: the first iteration assigns every
 * row with the fused 1-NN over all dimensions; later iterations compute partial distances over the
 * first 256 dimensions, discard centroids that are unlikely to beat a row's current one (the
 * ADSampling bound, without its random rotation), and finish the remaining dimensions only for the
 * survivors.
 *
 * `fit` and `fit_predict` raise an error for inputs with 256 or fewer clusters or 1024 or fewer
 * dimensions. They also require row strides divisible by 16 bytes, 16-byte-aligned dataset and
 * centroid pointers, and a build and device that provide the pruning kernel. For inputs that
 * cannot use pruning, call Lloyd's k-means explicitly through `cuvs::cluster::kmeans::fit` with
 * `cuvs::cluster::kmeans::params`.
 *
 * The number of clusters is taken from the `centroids` argument. The start centroids are rows
 * sampled at random, as with kmeans::params::InitMethod::Random; all `n_iters` iterations run
 * (there is no convergence test), and an empty cluster keeps its previous centroid.
 *
 * Pruning is approximate and can discard the true nearest centroid. The first filter uses FP16
 * tensor cores for both float and half input; surviving candidates are refined in FP32 over
 * subsequent tiles of up to 256 dimensions, with further pruning between tiles.
 *
 * Prediction uses full nearest-centroid assignment without pruning. Returned labels and optional
 * inertia are computed with a full assignment against the final centroids.
 *
 * The following metrics are currently supported:
 *  - L2Expanded
 */
struct superkmeans_params : base_params {
  /**
   * Number of training iterations (default 10).
   */
  uint32_t n_iters = 10;

  /**
   * Seed to the random number generator (the start rows); default seed 0.
   */
  raft::random::RngState rng_state{0};
};

/**
 * @brief Find clusters with the SuperKMeans algorithm.
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for SuperKMeans.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[out]    centroids     The generated centroids.
 *                              [dim = n_clusters x n_features]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 *                              Synchronize the handle's stream before reading or releasing
 *                              the host scalar.
 */
void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
         raft::device_matrix_view<const float, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);

/**
 * @brief Find clusters with the SuperKMeans algorithm.
 *
 * With half input the distance GEMMs run on FP16 tensor cores against an FP16 copy of the
 * centroids, which are accumulated and returned in FP32.
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for SuperKMeans.
 * @param[in]     X             Training instances to cluster. The data must
 *                              be in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[out]    centroids     The generated centroids.
 *                              [dim = n_clusters x n_features]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 *                              Synchronize the handle's stream before reading or releasing
 *                              the host scalar.
 */
void fit(const raft::resources& handle,
         cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
         raft::device_matrix_view<const half, int64_t> X,
         raft::device_matrix_view<float, int64_t> centroids,
         std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);

/**
 * @brief Predict the closest cluster each sample in X belongs to, for SuperKMeans centroids.
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for SuperKMeans.
 * @param[in]     X             New data to predict.
 *                              [dim = n_samples x n_features]
 * @param[in]     centroids     Cluster centroids. The data must be in row-major format.
 *                              [dim = n_clusters x n_features]
 * @param[out]    labels        Index of the closest centroid for each sample.
 *                              [len = n_samples]
 */
void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
             raft::device_matrix_view<const float, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels);

/**
 * @brief Predict the closest cluster each sample in X belongs to, for SuperKMeans centroids.
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for SuperKMeans.
 * @param[in]     X             New data to predict.
 *                              [dim = n_samples x n_features]
 * @param[in]     centroids     Cluster centroids. The data must be in row-major format.
 *                              [dim = n_clusters x n_features]
 * @param[out]    labels        Index of the closest centroid for each sample.
 *                              [len = n_samples]
 */
void predict(const raft::resources& handle,
             cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
             raft::device_matrix_view<const half, int64_t> X,
             raft::device_matrix_view<const float, int64_t> centroids,
             raft::device_vector_view<uint32_t, int64_t> labels);

/**
 * @brief Compute SuperKMeans clusters and predict the cluster index of each sample.
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for SuperKMeans.
 * @param[in]     X             Training instances to cluster. The data must be
 *                              in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[out]    centroids     The generated centroids.
 *                              [dim = n_clusters x n_features]
 * @param[out]    labels        Index of the closest centroid for each sample.
 *                              [len = n_samples]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 *                              Synchronize the handle's stream before reading or releasing
 *                              the host scalar.
 */
void fit_predict(const raft::resources& handle,
                 cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
                 raft::device_matrix_view<const float, int64_t> X,
                 raft::device_matrix_view<float, int64_t> centroids,
                 raft::device_vector_view<uint32_t, int64_t> labels,
                 std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);

/**
 * @brief Compute SuperKMeans clusters and predict the cluster index of each sample.
 *
 * @param[in]     handle        The raft handle.
 * @param[in]     params        Parameters for SuperKMeans.
 * @param[in]     X             Training instances to cluster. The data must be
 *                              in row-major format.
 *                              [dim = n_samples x n_features]
 * @param[out]    centroids     The generated centroids.
 *                              [dim = n_clusters x n_features]
 * @param[out]    labels        Index of the closest centroid for each sample.
 *                              [len = n_samples]
 * @param[out]    inertia       Sum of squared distances of samples to their
 *                              closest cluster center.
 *                              Synchronize the handle's stream before reading or releasing
 *                              the host scalar.
 */
void fit_predict(const raft::resources& handle,
                 cuvs::cluster::kmeans::experimental::superkmeans_params const& params,
                 raft::device_matrix_view<const half, int64_t> X,
                 raft::device_matrix_view<float, int64_t> centroids,
                 raft::device_vector_view<uint32_t, int64_t> labels,
                 std::optional<raft::host_scalar_view<float>> inertia = std::nullopt);

/**
 * @}
 */

}  // namespace experimental

}  // namespace kmeans
}  // namespace cluster
}  // namespace CUVS_EXPORT cuvs
