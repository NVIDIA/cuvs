// Experiment harness, part 2: OLD / reference versions.
// Not part of the library. Included by pq_exp_ivf_pq_build.cuh (and pq_exp_main.cu).
#pragma once

#include "ivf_pq_build.cuh"

#include <raft/linalg/map_then_reduce.cuh>

#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

namespace cuvs::neighbors::ivf_pq::detail {

// The squared distance of every row to the center of its cluster (one thread per row).
template <typename IdxT, typename LabelT>
__global__ void row_cost_kernel(
  const float* dataset, const float* centers, const LabelT* labels, IdxT n_rows, IdxT dim, float* cost)
{
  const IdxT row = IdxT(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n_rows) { return; }
  const float* x = dataset + row * dim;
  const float* c = centers + IdxT(labels[row]) * dim;
  float sum      = 0;
  for (IdxT i = 0; i < dim; i++) { sum += (x[i] - c[i]) * (x[i] - c[i]); }
  cost[row] = sum;
}

// The k-means cost: the sum over the rows of the squared distance to the center of the row's cluster.
template <typename IdxT, typename LabelT>
double kmeans_cost(const raft::resources& handle,
                   const float* dataset,
                   const float* centers,
                   const LabelT* labels,
                   IdxT n_rows,
                   IdxT dim)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<float> row_cost(n_rows, stream);
  const int block = 256;
  row_cost_kernel<<<(n_rows + block - 1) / block, block, 0, stream.get()>>>(
    dataset, centers, labels, n_rows, dim, row_cost.data());
  return thrust::reduce(
    thrust::cuda::par.on(stream.get()), row_cost.begin(), row_cost.end(), 0.0, thrust::plus<double>());
}

// The k-means cost is recorded every kCostEvery iterations (for the convergence curve).
constexpr uint32_t kCostEvery = 5;

// The number of EM iterations every call of balancing_em_iters_old (one per subspace) and of
// balancing_em_iters_batched (one per build) has run, in call order. The test clears it before a build.
inline std::vector<uint32_t> em_iteration_counts;

// ---------------------------------------------------------------------------------------------
// balancing_em_iters_old: COPY of cuvs::cluster::kmeans::detail::balancing_em_iters
// (kmeans_balanced.cuh, approx. lines 1139-1235; re-check against the tree). Body unchanged except
// for two additions, so that the rebalancing can be switched off completely:
//   - adjust_enabled: if false, adjust_centers is never called (the "off" mode);
//   - n_adjust_iters: if not null, it is increased by one for every iteration in which
//     adjust_centers moved at least one center (so we can see whether re-seeding happens at all).
// ---------------------------------------------------------------------------------------------
template <typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
void balancing_em_iters_old(const raft::resources& handle,
                            const cuvs::cluster::kmeans::balanced_params& params,
                            uint32_t n_iters,
                            IdxT dim,
                            const T* dataset,
                            const MathT* dataset_norm,
                            IdxT n_rows,
                            IdxT n_clusters,
                            MathT* cluster_centers,
                            LabelT* cluster_labels,
                            CounterT* cluster_sizes,
                            uint32_t balancing_pullback,
                            MathT balance_lower_tolerance,
                            MathT balance_upper_tolerance,
                            MappingOpT mapping_op,
                            rmm::device_async_resource_ref device_memory,
                            bool adjust_enabled        = true,
                            uint32_t* n_adjust_iters = nullptr,
                            std::vector<double>* cost_curve = nullptr)
{
  namespace kd = cuvs::cluster::kmeans::detail;
  RAFT_EXPECTS(balance_lower_tolerance > MathT{0} && balance_lower_tolerance < MathT{1},
               "Balanced k-means lower balance tolerance must be in the range (0, 1)");
  RAFT_EXPECTS(balance_upper_tolerance > MathT{1},
               "Balanced k-means upper balance tolerance must be greater than 1");
  RAFT_EXPECTS(params.centroid_offset > 0.0f && params.centroid_offset <= 1.0f,
               "Balanced k-means centroid offset must be in the range (0, 1]");

  uint32_t balancing_counter = balancing_pullback;
  IdxT transformed_dim       = kd::centers_dim<T>(dim, params.is_packed_binary);
  for (uint32_t iter = 0; iter < n_iters; iter++) {
    // Balancing step - move the centers around to equalize cluster sizes
    // (but not on the first iteration)
    bool did_adjust = false;
    if (iter > 0 && adjust_enabled) {
      auto adjust = [&](auto data, auto data_mapping) {
        return kd::adjust_centers(handle,
                                  cluster_centers,
                                  n_clusters,
                                  transformed_dim,
                                  data,
                                  n_rows,
                                  cluster_labels,
                                  cluster_sizes,
                                  balance_lower_tolerance,
                                  balance_upper_tolerance,
                                  static_cast<MathT>(params.centroid_offset),
                                  params.donor_selection,
                                  iter,
                                  data_mapping,
                                  device_memory);
      };
      if (params.is_packed_binary) {
        if constexpr (std::is_same_v<T, uint8_t>) {
          did_adjust =
            adjust(kd::make_bitwise_expanded_iterator<MathT, IdxT>(dataset), raft::identity_op{});
        }
      } else {
        did_adjust = adjust(dataset, mapping_op);
      }
    }
    if (did_adjust) {
      if (n_adjust_iters != nullptr) { ++(*n_adjust_iters); }
      if (balancing_counter++ >= balancing_pullback) {
        balancing_counter -= balancing_pullback;
        n_iters++;
      }
    }
    switch (params.metric) {
      // For some metrics, cluster calculation and adjustment tends to favor zero center vectors.
      // To avoid converging to zero, we normalize the center vectors on every iteration.
      case cuvs::distance::DistanceType::InnerProduct:
      case cuvs::distance::DistanceType::CosineExpanded:
      case cuvs::distance::DistanceType::CorrelationExpanded: {
        auto clusters_in_view = raft::make_device_matrix_view<const MathT, IdxT, raft::row_major>(
          cluster_centers, n_clusters, transformed_dim);
        auto clusters_out_view = raft::make_device_matrix_view<MathT, IdxT, raft::row_major>(
          cluster_centers, n_clusters, transformed_dim);
        raft::linalg::row_normalize<raft::linalg::L2Norm>(
          handle, clusters_in_view, clusters_out_view);
        break;
      }
      default: break;
    }
    // E: Expectation step - predict labels
    kd::predict(handle,
                params,
                cluster_centers,
                n_clusters,
                dim,
                dataset,
                n_rows,
                cluster_labels,
                mapping_op,
                device_memory,
                dataset_norm);
    // M: Maximization step - calculate optimal cluster centers. (An NVTX range is added here, so that
    // the step shows up in nsys like predict and adjust_centers do; the library has none.)
    {
      raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> update_scope(
        "calc_centers_and_sizes(%zu, %u)", static_cast<size_t>(n_rows), static_cast<uint32_t>(n_clusters));
      kd::calc_centers_and_sizes(handle,
                                 cluster_centers,
                                 cluster_sizes,
                                 n_clusters,
                                 dim,
                                 dataset,
                                 n_rows,
                                 cluster_labels,
                                 true,
                                 params.is_packed_binary,
                                 mapping_op,
                                 device_memory);
    }
    // The k-means cost of the labels and the new centers, every kCostEvery iterations (the curve of
    // this one subspace: one number per recorded iteration).
    if (cost_curve != nullptr && iter % kCostEvery == 0) {
      cost_curve->push_back(kmeans_cost(handle, dataset, cluster_centers, cluster_labels, n_rows, dim));
    }
  }
  em_iteration_counts.push_back(n_iters);  // n_iters includes the extensions
}

// ---------------------------------------------------------------------------------------------
// build_clusters_old: COPY of the k-means entry point that train_per_subset() calls,
// cuvs::cluster::kmeans_balanced::helpers::build_clusters (kmeans_balanced_build_clusters_impl.cuh,
// approx. lines 44-82), with the body of cuvs::cluster::kmeans::detail::build_clusters
// (kmeans_balanced.cuh, approx. lines 1247-1298) inlined. Re-check line numbers against the tree.
// Same signature as the helpers:: version, so it can replace it in train_per_subset_old.
// The steps below call the library functions directly (calc_centers_and_sizes, predict,
// balancing_em_iters), so the reference is the library's own code.
//
// STEPS 0, 1, 2 AND 2b ARE ENABLED. STEP 3 RUNS ONLY WITH PQ_EXP_RUN_EM=1, so by default the old and
// the batched version can be compared step by step (the batched version has no EM loop yet).
// Each step needs the ones before it.
//   STEP 0: unpack the views and check shapes
//   STEP 1: initialize the labels ("randomly": i % n_clusters)
//   STEP 2: calc_centers_and_sizes (centers and sizes matching those labels)
//   STEP 2b: predict (relabel every row with its nearest center; the first half of an EM iteration)
//   STEP 3: balancing_em_iters (the EM loop: predict, adjust_centers, calc_centers_and_sizes)
// Nothing here is compiled while a step is disabled, so check that a step builds when enabling it.
// ---------------------------------------------------------------------------------------------
template <typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
void build_clusters_old(const raft::resources& handle,
                        const cuvs::cluster::kmeans::balanced_params& params,
                        raft::device_matrix_view<const T, IdxT> X,
                        raft::device_matrix_view<MathT, IdxT> centroids,
                        raft::device_vector_view<LabelT, IdxT> labels,
                        raft::device_vector_view<CounterT, IdxT> cluster_sizes,
                        MappingOpT mapping_op,
                        std::optional<raft::device_vector_view<const MathT>> X_norm = std::nullopt,
                        uint32_t* n_adjust_iters                                    = nullptr,
                        std::vector<double>* cost_curve                             = nullptr)
{
  // STEP 0: unpack the views and check shapes (from the helpers:: wrapper)
  IdxT n_rows     = X.extent(0);
  IdxT dim        = X.extent(1);
  IdxT n_clusters = centroids.extent(0);
  RAFT_EXPECTS(n_clusters > IdxT{0} && n_clusters <= n_rows,
               "The number of centroids must be strictly positive and cannot exceed the number of "
               "training samples");
  RAFT_EXPECTS(n_rows == labels.extent(0), "Number of rows in dataset and labels are different");
  RAFT_EXPECTS(dim == centroids.extent(1),
               "Number of features in dataset and centroids are different");
  RAFT_EXPECTS(!X_norm.has_value() || X_norm->extent(0) == n_rows,
               "Number of rows in dataset and norms are different");
  RAFT_EXPECTS(n_clusters == cluster_sizes.extent(0),
               "Number of rows in centroids and cluster_sizes are different");

  // STEP 1: "randomly" initialize labels (detail::build_clusters)
  auto labels_view = raft::make_device_vector_view<LabelT, IdxT>(labels.data_handle(), n_rows);
  raft::linalg::map_offset(
    handle,
    labels_view,
    raft::compose_op(raft::cast_op<LabelT>(), raft::mod_const_op<IdxT>(n_clusters)));

  // STEP 2: update centers to match the initialized labels (detail::build_clusters)
  rmm::device_async_resource_ref device_memory = raft::resource::get_workspace_resource_ref(handle);
  cuvs::cluster::kmeans::detail::calc_centers_and_sizes(handle,
                                                        centroids.data_handle(),
                                                        cluster_sizes.data_handle(),
                                                        n_clusters,
                                                        dim,
                                                        X.data_handle(),
                                                        n_rows,
                                                        labels.data_handle(),
                                                        true,
                                                        params.is_packed_binary,
                                                        mapping_op,
                                                        device_memory);

  // PQ_EXP_RUN_EM=1 runs the EM loop (STEP 3). By default it is off: the batched version has no EM loop
  // yet, so the step-by-step comparison against it (the BuildClusters test) needs it off.
  const char* run_em = std::getenv("PQ_EXP_RUN_EM");
  const bool em_on   = run_em != nullptr && std::string(run_em) == "1";

  // STEP 2b: predict (the first half of an EM iteration): relabel every row with its nearest center.
  // It overwrites `labels`; the centers and sizes are not touched. Only for the step-by-step
  // comparison: the library does not have it, and the first iteration of the EM loop (STEP 3) starts
  // with the same predict, so it is skipped when the EM loop runs.
  if (!em_on) {
    cuvs::cluster::kmeans::detail::predict(
      handle,
      params,
      centroids.data_handle(),
      n_clusters,
      dim,
      X.data_handle(),
      n_rows,
      labels.data_handle(),
      mapping_op,
      device_memory,
      X_norm.has_value() ? X_norm.value().data_handle() : nullptr);
  }

  // STEP 3: run EM (detail::build_clusters), through our copy of balancing_em_iters. With
  // PQ_EXP_BALANCE=off the rebalancing step (adjust_centers) is skipped completely.
  if (em_on) {
    const char* balance_env = std::getenv("PQ_EXP_BALANCE");
    const bool adjust_enabled = !(balance_env != nullptr && std::string(balance_env) == "off");
    balancing_em_iters_old(handle,
                           params,
                           params.n_iters,
                           dim,
                           X.data_handle(),
                           X_norm.has_value() ? X_norm.value().data_handle() : nullptr,
                           n_rows,
                           n_clusters,
                           centroids.data_handle(),
                           labels.data_handle(),
                           cluster_sizes.data_handle(),
                           2,
                           static_cast<MathT>(params.balance_lower_tolerance),
                           static_cast<MathT>(params.balance_upper_tolerance),
                           mapping_op,
                           device_memory,
                           adjust_enabled,
                           n_adjust_iters,
                           cost_curve);
  }
}

// ---------------------------------------------------------------------------------------------
// COPY of train_per_subset() from ivf_pq_build.cuh (approx. lines 319-408; re-check line numbers
// against the current tree). Body is unchanged except for the name. This is the looped baseline
// that train_per_subset_batched is compared against.
//
// Later: truncate after the stage under test and add lines that save the intermediates (e.g. the
// per-subspace residuals) into caller-provided buffers.
// ---------------------------------------------------------------------------------------------
template <typename IdxT>
void train_per_subset_old(raft::resources const& handle,
                          owning_impl<IdxT>* impl,
                          size_t n_rows,
                          const float* trainset,   // [n_rows, dim]
                          const uint32_t* labels,  // [n_rows]
                          uint32_t kmeans_n_iters,
                          uint32_t max_train_points_per_pq_code,
                          std::vector<double>* total_cost_curve = nullptr)
{
  auto stream        = raft::resource::get_cuda_stream(handle);
  auto device_memory = raft::resource::get_workspace_resource_ref(handle);

  rmm::device_uvector<float> pq_centers_tmp(impl->pq_centers().size(), stream, device_memory);
  // Subsampling the train set for codebook generation based on max_train_points_per_pq_code.
  size_t big_enough = max_train_points_per_pq_code * size_t(impl->pq_book_size());
  auto pq_n_rows    = uint32_t(std::min(big_enough, n_rows));
  rmm::device_uvector<float> sub_trainset(
    pq_n_rows * size_t(impl->pq_len()), stream, device_memory);
  rmm::device_uvector<uint32_t> sub_labels(pq_n_rows, stream, device_memory);

  rmm::device_uvector<uint32_t> pq_cluster_sizes(impl->pq_book_size(), stream, device_memory);

  // PQ_EXP_BALANCE=on (default): the library's tolerances (0.25, 4.0). PQ_EXP_BALANCE=empty_only: only
  // empty clusters are re-seeded: lower = 1e-6 (the library requires lower > 0, so a cluster of size
  // 0 is still below it), upper = n_clusters + 1 (a cluster cannot be larger than n_clusters times
  // the average, so no cluster is "too large"). PQ_EXP_BALANCE=off: adjust_centers is never called
  // (see balancing_em_iters_old; the tolerances are then not used). All need PQ_EXP_RUN_EM=1.
  const char* balance_env       = std::getenv("PQ_EXP_BALANCE");
  const std::string balance_mode = balance_env != nullptr && *balance_env != '\0' ? balance_env : "on";
  RAFT_EXPECTS(balance_mode == "on" || balance_mode == "empty_only" || balance_mode == "off",
               "PQ_EXP_BALANCE must be on, empty_only or off (got '%s')",
               balance_mode.c_str());
  const bool empty_only = balance_mode == "empty_only";
  const float lower_tolerance = empty_only ? 1e-6f : 0.25f;
  const float upper_tolerance = empty_only ? float(impl->pq_book_size() + 1) : 4.0f;

  // Statistics of the final cluster sizes over all the subspaces.
  size_t n_empty_clusters   = 0;
  uint32_t min_cluster_size = std::numeric_limits<uint32_t>::max();
  uint32_t max_cluster_size = 0;
  // Number of k-means iterations (over all the subspaces) in which adjust_centers moved a center.
  uint32_t adjust_iters_total = 0;

  // Reconstruction error: for every training vector, the squared distance to its nearest final center,
  // summed over the subspaces (then averaged over the vectors after the loop).
  rmm::device_uvector<float> reconstruction(
    pq_n_rows * size_t(impl->pq_len()), stream, device_memory);
  rmm::device_uvector<float> subspace_error(1, stream, device_memory);
  double total_error = 0.0;

  // The same error on held-out vectors: the trainset rows that come after the pq_n_rows rows the
  // codebooks are trained on (at most pq_n_rows of them, so the buffers above are big enough). Zero
  // if the trainset has no more rows.
  const uint32_t heldout_rows =
    n_rows > pq_n_rows ? uint32_t(std::min<size_t>(pq_n_rows, n_rows - pq_n_rows)) : 0;
  double heldout_total = 0.0;

  // The k-means cost curve of every subspace (only if the caller asked for the total curve).
  std::vector<std::vector<double>> cost_curves(impl->pq_dim());

  for (uint32_t j = 0; j < impl->pq_dim(); j++) {
    raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> pq_per_subspace_scope(
      "ivf_pq::build::per_subspace[%u]", j);

    // Get the rotated cluster centers for each training vector.
    // This will be subtracted from the input vectors afterwards.
    utils::copy_selected<float, float, size_t, uint32_t>(
      pq_n_rows,
      impl->pq_len(),
      impl->centers_rot().data_handle() + impl->pq_len() * j,
      labels,
      impl->rot_dim(),
      sub_trainset.data(),
      impl->pq_len(),
      stream);

    // sub_trainset is the slice of: rotate(trainset) - centers_rot
    float alpha = 1.0;
    float beta  = -1.0;
    raft::linalg::gemm(handle,
                       true,
                       false,
                       impl->pq_len(),
                       pq_n_rows,
                       impl->dim(),
                       &alpha,
                       impl->rotation_matrix().data_handle() + impl->dim() * impl->pq_len() * j,
                       impl->dim(),
                       trainset,
                       impl->dim(),
                       &beta,
                       sub_trainset.data(),
                       impl->pq_len(),
                       stream.get());

    // train PQ codebook for this subspace
    auto sub_trainset_view = raft::make_device_matrix_view<const float, internal_extents_t>(
      sub_trainset.data(), pq_n_rows, impl->pq_len());
    auto centers_tmp_view = raft::make_device_matrix_view<float, internal_extents_t>(
      pq_centers_tmp.data() + impl->pq_book_size() * impl->pq_len() * j,
      impl->pq_book_size(),
      impl->pq_len());
    auto sub_labels_view =
      raft::make_device_vector_view<uint32_t, internal_extents_t>(sub_labels.data(), pq_n_rows);
    auto cluster_sizes_view = raft::make_device_vector_view<uint32_t, internal_extents_t>(
      pq_cluster_sizes.data(), impl->pq_book_size());
    cuvs::cluster::kmeans::balanced_params kmeans_params;
    kmeans_params.n_iters = kmeans_n_iters;
    kmeans_params.metric  = cuvs::distance::DistanceType::L2Expanded;
    // Preserve the historical donor selection behavior for IVF-PQ recall stability.
    kmeans_params.donor_selection         = cuvs::cluster::kmeans::balanced_donor_selection::Random;
    kmeans_params.balance_lower_tolerance = lower_tolerance;
    kmeans_params.balance_upper_tolerance = upper_tolerance;
    kmeans_params.centroid_offset         = 0.05f;
    RAFT_LOG_DEBUG("tolerance: %f, %f, centroid_offset: %f",
                   kmeans_params.balance_lower_tolerance,
                   kmeans_params.balance_upper_tolerance,
                   kmeans_params.centroid_offset);
    build_clusters_old(handle,
                       kmeans_params,
                       sub_trainset_view,
                       centers_tmp_view,
                       sub_labels_view,
                       cluster_sizes_view,
                       utils::mapping<float>{},
                       std::optional<raft::device_vector_view<const float>>{},  // no norms
                       &adjust_iters_total,
                       total_cost_curve != nullptr ? &cost_curves[j] : nullptr);

    // The final cluster sizes of this subspace.
    std::vector<uint32_t> host_sizes(impl->pq_book_size());
    raft::update_host(host_sizes.data(), pq_cluster_sizes.data(), host_sizes.size(), stream);
    raft::resource::sync_stream(handle, stream);
    for (uint32_t size : host_sizes) {
      n_empty_clusters += (size == 0);
      min_cluster_size = std::min(min_cluster_size, size);
      max_cluster_size = std::max(max_cluster_size, size);
    }

    // The reconstruction error of this subspace. First relabel every vector with its nearest FINAL
    // center (the labels left by the EM loop belong to the centers before its last update), then
    // build the reconstruction (row i = the center of label i) and sum the squared differences.
    const float* final_centers = pq_centers_tmp.data() + impl->pq_book_size() * impl->pq_len() * j;
    cuvs::cluster::kmeans::detail::predict(handle,
                                           kmeans_params,
                                           final_centers,
                                           int64_t(impl->pq_book_size()),
                                           int64_t(impl->pq_len()),
                                           sub_trainset.data(),
                                           int64_t(pq_n_rows),
                                           sub_labels.data(),
                                           utils::mapping<float>{},
                                           device_memory);
    utils::copy_selected<float, float, size_t, uint32_t>(pq_n_rows,
                                                         impl->pq_len(),
                                                         final_centers,
                                                         sub_labels.data(),
                                                         impl->pq_len(),
                                                         reconstruction.data(),
                                                         impl->pq_len(),
                                                         stream);
    raft::linalg::mapThenSumReduce(subspace_error.data(),
                                   size_t(pq_n_rows) * size_t(impl->pq_len()),
                                   raft::compose_op(raft::sq_op{}, raft::sub_op{}),
                                   stream.get(),
                                   sub_trainset.data(),
                                   reconstruction.data());
    float host_error = 0.0f;
    raft::update_host(&host_error, subspace_error.data(), 1, stream);
    raft::resource::sync_stream(handle, stream);
    total_error += host_error;

    // The same for the held-out vectors. The buffers of the training vectors are free again (their
    // error is already counted), so they are reused: residuals of the held-out rows (the same two
    // calls as at the top of the loop, with the rows shifted by pq_n_rows), then relabel, gather and sum.
    if (heldout_rows > 0) {
      utils::copy_selected<float, float, size_t, uint32_t>(
        heldout_rows,
        impl->pq_len(),
        impl->centers_rot().data_handle() + impl->pq_len() * j,
        labels + pq_n_rows,
        impl->rot_dim(),
        sub_trainset.data(),
        impl->pq_len(),
        stream);
      raft::linalg::gemm(handle,
                         true,
                         false,
                         impl->pq_len(),
                         heldout_rows,
                         impl->dim(),
                         &alpha,
                         impl->rotation_matrix().data_handle() + impl->dim() * impl->pq_len() * j,
                         impl->dim(),
                         trainset + size_t(pq_n_rows) * impl->dim(),
                         impl->dim(),
                         &beta,
                         sub_trainset.data(),
                         impl->pq_len(),
                         stream.get());
      cuvs::cluster::kmeans::detail::predict(handle,
                                             kmeans_params,
                                             final_centers,
                                             int64_t(impl->pq_book_size()),
                                             int64_t(impl->pq_len()),
                                             sub_trainset.data(),
                                             int64_t(heldout_rows),
                                             sub_labels.data(),
                                             utils::mapping<float>{},
                                             device_memory);
      utils::copy_selected<float, float, size_t, uint32_t>(heldout_rows,
                                                           impl->pq_len(),
                                                           final_centers,
                                                           sub_labels.data(),
                                                           impl->pq_len(),
                                                           reconstruction.data(),
                                                           impl->pq_len(),
                                                           stream);
      raft::linalg::mapThenSumReduce(subspace_error.data(),
                                     size_t(heldout_rows) * size_t(impl->pq_len()),
                                     raft::compose_op(raft::sq_op{}, raft::sub_op{}),
                                     stream.get(),
                                     sub_trainset.data(),
                                     reconstruction.data());
      raft::update_host(&host_error, subspace_error.data(), 1, stream);
      raft::resource::sync_stream(handle, stream);
      heldout_total += host_error;
    }
  }
  // The total cost curve: point k is the sum over the subspaces of their k-th recorded cost. A subspace
  // whose loop ended earlier contributes its last recorded cost.
  if (total_cost_curve != nullptr) {
    size_t n_points = 0;
    for (const auto& curve : cost_curves) { n_points = std::max(n_points, curve.size()); }
    total_cost_curve->assign(n_points, 0.0);
    for (const auto& curve : cost_curves) {
      for (size_t k = 0; k < n_points; k++) { (*total_cost_curve)[k] += curve[std::min(k, curve.size() - 1)]; }
    }
  }
  const double mean_error = total_error / double(pq_n_rows);
  const double heldout_mean_error =
    heldout_rows > 0 ? heldout_total / double(heldout_rows) : std::numeric_limits<double>::quiet_NaN();
  std::printf(
    "[balance] mode=%s lower=%g upper=%g EM=%s: %zu empty clusters of %zu, sizes min=%u max=%u "
    "(average %zu); adjust_centers moved a center in %u k-means iterations (over %u subspaces)\n",
    balance_mode.c_str(),
    lower_tolerance,
    upper_tolerance,
    std::getenv("PQ_EXP_RUN_EM") != nullptr ? std::getenv("PQ_EXP_RUN_EM") : "0",
    n_empty_clusters,
    size_t(impl->pq_dim()) * size_t(impl->pq_book_size()),
    min_cluster_size,
    max_cluster_size,
    size_t(pq_n_rows) / size_t(impl->pq_book_size()),
    adjust_iters_total,
    uint32_t(impl->pq_dim()));
  std::printf("[recon] mean reconstruction error (squared, summed over the subspaces, averaged over %u "
              "training vectors) = %.9g\n",
              pq_n_rows,
              mean_error);
  std::printf("[recon] held-out reconstruction error (the same, over %u vectors not used to train the "
              "codebooks) = %.9g\n",
              heldout_rows,
              heldout_mean_error);

  // PQ_EXP_CSV=path: append one row for this run (the header is written only when the file is new;
  // nothing is ever overwritten or deleted).
  const char* csv_path = std::getenv("PQ_EXP_CSV");
  if (csv_path != nullptr && *csv_path != '\0') {
    std::FILE* probe = std::fopen(csv_path, "r");
    const bool is_new = (probe == nullptr);
    if (probe != nullptr) { std::fclose(probe); }
    std::FILE* csv = std::fopen(csv_path, "a");
    RAFT_EXPECTS(csv != nullptr, "cannot open %s", csv_path);
    if (is_new) {
      std::fprintf(csv,
                   "dataset,trainset_rows,pq_n_rows,dim,pq_dim,pq_bits,n_lists,mode,lower,upper,em,"
                   "kmeans_n_iters,mean_recon_error,heldout_rows,heldout_recon_error,"
                   "empty_clusters,min_size,max_size,adjust_iters\n");
    }
    const char* data_env = std::getenv("PQ_EXP_DATA");
    std::fprintf(csv,
                 "%s,%zu,%u,%u,%u,%d,%u,%s,%g,%g,%s,%u,%.9g,%u,%.9g,%zu,%u,%u,%u\n",
                 (data_env != nullptr && *data_env != '\0') ? data_env : "random",
                 n_rows,
                 pq_n_rows,
                 uint32_t(impl->dim()),
                 uint32_t(impl->pq_dim()),
                 __builtin_ctz(impl->pq_book_size()),
                 uint32_t(impl->n_lists()),
                 balance_mode.c_str(),
                 lower_tolerance,
                 upper_tolerance,
                 std::getenv("PQ_EXP_RUN_EM") != nullptr ? std::getenv("PQ_EXP_RUN_EM") : "0",
                 kmeans_n_iters,
                 mean_error,
                 heldout_rows,
                 heldout_mean_error,
                 n_empty_clusters,
                 min_cluster_size,
                 max_cluster_size,
                 adjust_iters_total);
    std::fclose(csv);
  }
  // Hand the trained codebooks to the index (the same last step as the library's train_per_subset),
  // so that the index can be searched.
  transpose_pq_centers(handle, impl, pq_centers_tmp.data());
}

}  // namespace cuvs::neighbors::ivf_pq::detail
