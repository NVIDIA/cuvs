/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../kmeans.cuh"
#include "kmeans.cuh"
#include "kmeans_batch_loader.cuh"
#include "kmeans_common.cuh"
#include "kmeans_mg_batched_init.cuh"
#include "kmeans_mg_distributed_init.cuh"

#include "../../core/mnmg_comms.cuh"
#include "../../core/omp_wrapper.hpp"
#include "../../neighbors/detail/ann_utils.cuh"
#include "kmeans_ann_assignment_core.cuh"

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/distance/distance.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/pinned_mdspan.hpp>
#include <raft/core/resource/comms.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/multi_gpu.hpp>
#include <raft/core/resource/nccl_comm.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/add.cuh>
#include <raft/linalg/map.cuh>
#include <raft/linalg/norm.cuh>
#include <raft/matrix/init.cuh>
#include <raft/matrix/sample_rows.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <random>
#include <vector>

namespace cuvs::cluster::kmeans::mg::detail {

using cuvs::core::detail::mnmg_comms;

/**
 * @brief Shared multi-GPU k-means fit core, called per rank.
 *
 * Backs both Path 1 (OMP threads sharing a clique with NCCL comms) and Path 2
 * (one rank per process with RAFT comms). The active backend is selected via
 * `raft::resource::is_multi_gpu(handle)`. Each rank owns one or more local
 * partitions, supplied as a vector of mdspans with the same accessor type.
 * Individual partitions may be empty, and an entire rank may have zero local
 * rows; only the global aggregate across all ranks must satisfy
 * `global_n >= n_clusters` for non-Array initialization. The implementation
 * streams every non-empty local partition through Lloyd iterations using
 * batched device-side reductions, allreducing partial centroid sums, weights,
 * convergence state, and clustering cost at the end of each iteration.
 * Best-of-`n_init` is tracked per rank. RAFT comms ranks each write their own caller-provided
 * outputs; SNMG OMP threads share caller-provided outputs, so only rank 0 writes them.
 *
 * @tparam DataT    Data / weight type (float or double)
 * @tparam IndexT   Index type (int or int64_t)
 * @tparam Accessor RAFT mdspan accessor type for the input data and optional
 *                  weights.
 *
 * @param[in]  handle        RAFT resources. For Path 1 this is the shared
 *                           clique; for Path 2 this is the per-process handle.
 * @param[in]  params        K-means parameters (n_clusters, init, max_iter,
 *                           n_init, tol, metric, batch_*, etc.).
 * @param[in]  X_parts       Local dataset partitions for this rank. Each
 *                           partition is [n_rows_i x n_features]. Individual
 *                           partitions may be empty, and a rank may have zero
 *                           local rows in aggregate (it then contributes only
 *                           to collective operations). Only the global row
 *                           count across all ranks needs to satisfy the
 *                           algorithmic precondition for the chosen init
 *                           method (e.g. `global_n >= n_clusters`).
 * @param[in]  sample_weight_parts
 *                           Optional per-partition row weights. When set, it
 *                           must contain one weight vector per data partition,
 *                           with each vector length equal to the corresponding
 *                           partition row count. When unset, all samples are
 *                           weighted equally.
 * @param[in,out] centroids  Device matrix [n_clusters x n_features]. On entry,
 *                           used as the initial centers when
 *                           `params.init == InitMethod::Array`. On return, all
 *                           RAFT comms ranks write the converged centroids;
 *                           SNMG writes them from rank 0 only.
 * @param[out] inertia       Host scalar receiving the final clustering cost on
 *                           all RAFT comms ranks, or rank 0 for SNMG.
 * @param[out] n_iter        Host scalar receiving the iteration count at which
 *                           the run terminated on all RAFT comms ranks, or
 *                           rank 0 for SNMG.
 */
template <typename DataT, typename IndexT, typename Accessor>
void mnmg_fit(
  const raft::resources& handle,
  const cuvs::cluster::kmeans::params& params,
  const std::vector<
    raft::mdspan<const DataT, raft::matrix_extent<IndexT>, raft::row_major, Accessor>>& X_parts,
  const std::optional<
    std::vector<raft::mdspan<const DataT, raft::vector_extent<IndexT>, raft::row_major, Accessor>>>&
    sample_weight_parts,
  raft::device_matrix_view<DataT, IndexT> centroids,
  raft::host_scalar_view<DataT> inertia,
  raft::host_scalar_view<IndexT> n_iter)
{
  using data_part_view_t =
    raft::mdspan<const DataT, raft::matrix_extent<IndexT>, raft::row_major, Accessor>;
  constexpr bool data_on_device = raft::is_device_mdspan_v<data_part_view_t>;
  using data_batch_loader_t =
    cuvs::cluster::kmeans::detail::kmeans_batch_loader<DataT, IndexT, data_on_device>;
  using host_batch_loader_t =
    cuvs::cluster::kmeans::detail::kmeans_batch_loader<DataT, IndexT, false>;
  using batch_t = cuvs::cluster::kmeans::detail::kmeans_batch<DataT>;

  bool use_nccl = raft::resource::is_multi_gpu(handle);
  int rank, num_ranks;
  ncclComm_t nccl_comm{};

  if (use_nccl) {
    rank      = cuvs::core::omp::get_thread_num();
    num_ranks = raft::resource::get_num_ranks(handle);
    nccl_comm = raft::resource::get_nccl_comm_for_rank(handle, rank);
  } else {
    const auto& comm = raft::resource::get_comms(handle);
    rank             = comm.get_rank();
    num_ranks        = comm.get_size();
  }

  const raft::resources& dev_res =
    use_nccl ? raft::resource::set_current_device_to_rank(handle, rank) : handle;
  mnmg_comms comms{dev_res, use_nccl, nccl_comm};

  auto stream     = comms.stream();
  auto n_features = centroids.extent(1);
  auto n_clusters = static_cast<IndexT>(params.n_clusters);
  auto metric     = params.metric;
  // Optional CAGRA-based nearest-centroid assignment (float + L2 only). All ranks take the same
  // decision from the same params.
  const bool use_ann = cuvs::cluster::kmeans::detail::use_ann_assignment<DataT>(
    params, static_cast<int64_t>(n_clusters), static_cast<int64_t>(n_features));

  // Ranks are threads of one process in the SNMG path and share the CUDA driver. Creating a cuBLAS
  // handle takes a process-wide driver lock. The exact assignment is what creates it, so with ANN
  // assignment the first creation would fall in the final exact cost pass, right before a
  // collective: a rank that is already blocked on that collective (the host waits on its result)
  // can hold the lock the lagging rank needs, and neither can proceed. Create it before any
  // collective is issued instead.
  if (use_ann) { (void)raft::resource::get_cublas_handle(dev_res); }

  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Expanded ||
                 metric == cuvs::distance::DistanceType::L2SqrtExpanded,
               "kmeans only supports L2Expanded or L2SqrtExpanded distance metrics.");
  RAFT_EXPECTS(n_clusters > 0, "n_clusters must be positive");
  RAFT_EXPECTS(static_cast<IndexT>(centroids.extent(0)) == n_clusters,
               "centroids.extent(0) must equal n_clusters");
  RAFT_EXPECTS(centroids.extent(1) == n_features, "centroids.extent(1) must equal n_features");
  RAFT_EXPECTS(num_ranks > 0, "num_ranks must be positive");

  IndexT n_local       = 0;
  IndexT max_part_rows = 0;
  std::vector<IndexT> part_offsets;
  part_offsets.reserve(X_parts.size() + 1);
  part_offsets.push_back(IndexT{0});
  const bool sample_weights = sample_weight_parts.has_value();
  if (sample_weights) {
    RAFT_EXPECTS(sample_weight_parts->size() == X_parts.size(),
                 "sample_weight_parts must have one entry per data partition");
  }
  for (size_t i = 0; i < X_parts.size(); ++i) {
    auto const& X_part = X_parts[i];
    RAFT_EXPECTS(static_cast<IndexT>(X_part.extent(1)) == n_features,
                 "all partitions must have the same feature count as centroids");
    auto part_rows = static_cast<IndexT>(X_part.extent(0));
    n_local += part_rows;
    max_part_rows = std::max(max_part_rows, part_rows);
    part_offsets.push_back(n_local);

    if (sample_weights) {
      RAFT_EXPECTS(static_cast<IndexT>((*sample_weight_parts)[i].extent(0)) == part_rows,
                   "each sample_weight partition must match its X partition rows");
    }
  }

  IndexT global_n{0};

  RAFT_LOG_DEBUG("MNMG KMeans fit: rank=%d/%d, n_local=%zu, n_features=%zu, n_clusters=%d",
                 rank,
                 num_ranks,
                 static_cast<size_t>(n_local),
                 static_cast<size_t>(n_features),
                 static_cast<int>(n_clusters));

  IndexT device_buffer_samples = static_cast<IndexT>(params.device_buffer_samples);
  if (device_buffer_samples <= 0 || device_buffer_samples > max_part_rows) {
    device_buffer_samples = std::max(max_part_rows, IndexT{1});
  }

  if (data_on_device && device_buffer_samples < max_part_rows) {
    RAFT_LOG_WARN(
      "MNMG KMeans: device_buffer_samples (%zu) ignored when partitions reside on device; using "
      "max partition size (%zu)",
      static_cast<size_t>(device_buffer_samples),
      static_cast<size_t>(max_part_rows));
    device_buffer_samples = max_part_rows;
  }

  auto rank_centroids_arr =
    use_nccl ? raft::make_device_matrix<DataT, IndexT>(dev_res, n_clusters, n_features)
             : raft::make_device_matrix<DataT, IndexT>(dev_res, 0, 0);
  auto rank_centroids = use_nccl ? rank_centroids_arr.view() : centroids;
  auto new_centroids  = raft::make_device_matrix<DataT, IndexT>(dev_res, n_clusters, n_features);
  auto centroid_sums  = raft::make_device_matrix<DataT, IndexT>(dev_res, n_clusters, n_features);
  auto weight_per_cluster  = raft::make_device_vector<DataT, IndexT>(dev_res, n_clusters);
  auto clustering_cost     = raft::make_device_vector<DataT, IndexT>(dev_res, 1);
  auto batch_cost          = raft::make_device_scalar<DataT>(dev_res, DataT{0});
  auto sqrd_norm_error_dev = raft::make_device_scalar<DataT>(dev_res, DataT{0});
  IndexT alloc_batch_size  = device_buffer_samples;
  auto batch_weights       = raft::make_device_vector<DataT, IndexT>(dev_res, alloc_batch_size);
  rmm::device_uvector<char> assignment_output(0, stream);
  auto minClusterDistance = raft::make_device_vector<DataT, IndexT>(dev_res, alloc_batch_size);
  auto L2NormBatch        = raft::make_device_vector<DataT, IndexT>(dev_res, alloc_batch_size);
  auto Tf32NormBatch      = raft::make_device_vector<DataT, IndexT>(
    dev_res,
    cuvs::cluster::kmeans::detail::kmeans_may_require_tf32_norms_v<DataT> ? alloc_batch_size
                                                                               : IndexT{0});
  rmm::device_uvector<DataT> L2NormBuf_OR_DistBuf(0, stream);
  rmm::device_uvector<char> workspace(0, stream);
  rmm::device_uvector<char> batch_workspace(0, stream);
  auto d_weight_scale = raft::make_device_scalar<DataT>(dev_res, DataT{1});
  if (sample_weights) {
    auto d_global_n = raft::make_device_scalar<IndexT>(dev_res, n_local);
    comms.allreduce(d_global_n.data_handle(), d_global_n.data_handle(), 1);

    auto d_wt = raft::make_device_scalar<DataT>(dev_res, DataT{0});
    for (auto const& weights : sample_weight_parts.value()) {
      auto n_weights = static_cast<IndexT>(weights.extent(0));
      if (n_weights == 0) { continue; }

      auto d_part_wt = raft::make_device_scalar<DataT>(dev_res, DataT{0});
      cuvs::cluster::kmeans::detail::weightSum(dev_res, weights, d_part_wt.view(), false);
      raft::linalg::add(d_wt.data_handle(), d_wt.data_handle(), d_part_wt.data_handle(), 1, stream);
    }

    comms.allreduce(d_wt.data_handle(), d_wt.data_handle(), 1);

    DataT h_global_wt = DataT{0};
    raft::copy(&h_global_wt, d_wt.data_handle(), 1, stream);
    raft::resource::sync_stream(dev_res);
    RAFT_EXPECTS(h_global_wt > DataT{0},
                 "invalid parameter (global sum of sample weights must be positive); "
                 "rank %d observed global sum = %g",
                 rank,
                 static_cast<double>(h_global_wt));

    const IndexT* d_global_n_ptr = d_global_n.data_handle();
    const DataT* d_wt_ptr        = d_wt.data_handle();
    raft::linalg::map(
      dev_res,
      d_weight_scale.view(),
      [d_global_n_ptr, d_wt_ptr] __device__(DataT) {
        return static_cast<DataT>(*d_global_n_ptr) / *d_wt_ptr;
      },
      raft::make_const_mdspan(d_weight_scale.view()));
  }

  // The graph is built once per iteration on the root rank and broadcast, so every rank searches
  // an identical index over the (replicated) centroids.
  cuvs::distance::detail::top_1_nn_cagra_index ann_index;
  const auto assignment_backend = use_ann ? cuvs::distance::detail::Top1nnBackend::Cagra
                                          : cuvs::distance::detail::Top1nnBackend::Auto;
  // With `seed_from_previous_assignment`, each local row's ANN label is kept across iterations;
  // from the second iteration of a fit on, the row's CAGRA search starts from it.
  const bool ann_seed =
    use_ann &&
    params.ann_params.value_or(cuvs::cluster::kmeans::ann_assignment_params{})
      .seed_from_previous_assignment;
  auto ann_labels = raft::make_device_vector<uint32_t, IndexT>(dev_res, ann_seed ? n_local : 0);

  auto n_init = params.n_init;
  if (params.init == cuvs::cluster::kmeans::params::InitMethod::Array && n_init != 1) {
    RAFT_LOG_DEBUG(
      "Explicit initial center position passed: performing only one init in "
      "k-means instead of n_init=%d",
      n_init);
    n_init = 1;
  }

  std::vector<IndexT> rank_counts;
  if (params.init != cuvs::cluster::kmeans::params::InitMethod::Array) {
    rank_counts = get_rank_sample_counts<IndexT>(dev_res, n_local, num_ranks, comms);
    global_n    = std::accumulate(rank_counts.begin(), rank_counts.end(), IndexT{0});
    RAFT_EXPECTS(global_n >= n_clusters,
                 "global initialization requires global row count (%zu) >= n_clusters (%zu); "
                 "rank %d has %zu local rows",
                 static_cast<size_t>(global_n),
                 static_cast<size_t>(n_clusters),
                 rank,
                 static_cast<size_t>(n_local));
  }

  auto best_centroids = n_init > 1
                          ? raft::make_device_matrix<DataT, IndexT>(dev_res, n_clusters, n_features)
                          : raft::make_device_matrix<DataT, IndexT>(dev_res, 0, 0);
  DataT best_inertia  = std::numeric_limits<DataT>::max();
  IndexT best_n_iter  = 0;

  DataT local_inertia = DataT{0};
  IndexT local_n_iter = 0;

  if (use_nccl && params.init == cuvs::cluster::kmeans::params::InitMethod::Array) {
    comms.bcast(centroids.data_handle(),
                rank_centroids.data_handle(),
                static_cast<size_t>(n_clusters) * n_features,
                CUVS_KMEANS_COMM_ROOT);
  }

  std::mt19937 gen(params.rng_state.seed);

  auto d_prior_cost = raft::make_device_scalar<DataT>(dev_res, DataT{0});
  auto d_done_flag  = raft::make_device_scalar<int>(dev_res, 0);
  auto h_done_flag  = raft::make_pinned_scalar<int>(dev_res, 0);
  bool norms_cached = false;

  auto d_scaled_weights = raft::make_device_vector<DataT, IndexT>(
    dev_res, (data_on_device && sample_weights) ? n_local : IndexT{0});

  const DataT* d_weight_scale_ptr = d_weight_scale.data_handle();

  if constexpr (data_on_device) {
    if (sample_weights) {
      for (size_t p = 0; p < X_parts.size(); ++p) {
        auto part_rows = static_cast<IndexT>(X_parts[p].extent(0));
        if (part_rows == 0) { continue; }
        auto src = raft::make_device_vector_view<const DataT, IndexT>(
          (*sample_weight_parts)[p].data_handle(), part_rows);
        auto dst = raft::make_device_vector_view<DataT, IndexT>(
          d_scaled_weights.data_handle() + part_offsets[p], part_rows);
        raft::linalg::map(
          dev_res,
          dst,
          [d_weight_scale_ptr] __device__(DataT w) { return w * (*d_weight_scale_ptr); },
          src);
      }
    }
  }

  std::vector<raft::host_matrix_view<const DataT, IndexT>> weight_inputs;
  if constexpr (!data_on_device) {
    if (sample_weights) {
      weight_inputs.reserve(sample_weight_parts->size());
      for (auto const& weights : *sample_weight_parts) {
        weight_inputs.push_back(raft::make_host_matrix_view<const DataT, IndexT>(
          weights.data_handle(), weights.extent(0), IndexT{1}));
      }
    }
  }

  auto batch_mr = raft::resource::get_large_workspace_resource_ref(dev_res);
  auto [batch_copy_stream, enable_prefetch] =
    cuvs::spatial::knn::detail::utils::get_prefetch_stream(dev_res);
  const std::size_t recycle_offset = enable_prefetch ? 2 : 1;

  data_batch_loader_t data_batches(
    dev_res, X_parts, device_buffer_samples, batch_copy_stream, batch_mr, enable_prefetch);
  constexpr std::size_t norm_alignment = 16;
  const auto tf32_norm_stride          = static_cast<IndexT>(
    raft::alignTo(static_cast<std::size_t>(device_buffer_samples), norm_alignment / sizeof(DataT)));
  const auto tf32_norm_cache_size =
    data_on_device ? static_cast<IndexT>(tf32_norm_stride * data_batches.num_batches()) : IndexT{0};
  auto d_norms =
    raft::make_device_vector<DataT, IndexT>(dev_res, data_on_device ? n_local : IndexT{0});
  auto d_tf32_norms = raft::make_device_vector<DataT, IndexT>(
    dev_res,
    cuvs::cluster::kmeans::detail::kmeans_may_require_tf32_norms_v<DataT> ? tf32_norm_cache_size
                                                                          : IndexT{0});
  std::vector<bool> batch_uses_tf32(data_batches.num_batches(), false);
  std::optional<host_batch_loader_t> weight_batches;
  if constexpr (!data_on_device) {
    if (sample_weights) {
      weight_batches.emplace(dev_res,
                             weight_inputs,
                             device_buffer_samples,
                             batch_copy_stream,
                             batch_mr,
                             enable_prefetch);
      RAFT_EXPECTS(weight_batches->num_batches() == data_batches.num_batches(),
                   "KMeans data and weight batches do not align");
    }
  }

  auto prefetch_batch = [&](std::size_t batch_pos) {
    data_batches.prefetch(batch_pos);
    if (weight_batches.has_value()) { weight_batches->prefetch(batch_pos); }
  };

  auto compute_batch_norms = [&](DataT const* batch_data,
                                 IndexT batch_size,
                                 DataT* exact_norms,
                                 DataT* tf32_norms,
                                 bool use_tf32_norms) {
    auto batch_view =
      raft::make_device_matrix_view<const DataT, IndexT>(batch_data, batch_size, n_features);
    auto norm_view = raft::make_device_vector_view<DataT, IndexT>(exact_norms, batch_size);
    if constexpr (cuvs::cluster::kmeans::detail::kmeans_may_require_tf32_norms_v<DataT>) {
      if (use_tf32_norms) {
        auto tf32_norm_view = raft::make_device_vector_view<float, IndexT>(tf32_norms, batch_size);
        cuvs::cluster::kmeans::detail::compute_fp32_tf32_norms(
          dev_res, batch_view, norm_view, tf32_norm_view);
      } else {
        raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
          dev_res, batch_view, norm_view);
      }
    } else {
      raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
        dev_res, batch_view, norm_view);
    }
  };

  auto assignment_uses_tf32 = [&](DataT const* batch_data, IndexT batch_size) {
    if constexpr (cuvs::cluster::kmeans::detail::kmeans_may_require_tf32_norms_v<DataT>) {
      const auto plan = cuvs::cluster::kmeans::detail::probe_kmeans_top_1_nn(
        dev_res,
        batch_data,
        rank_centroids.data_handle(),
        batch_size,
        n_clusters,
        n_features,
        metric,
        params.batch_samples,
        params.batch_centroids,
        cuvs::distance::detail::Top1nnBackend::Auto);
      return plan.available && plan.norm_policy == cuvs::distance::detail::Top1nnNormPolicy::Tf32;
    } else {
      return false;
    }
  };

  auto prepare_batch_weights =
    [&](size_t part_idx,
        IndexT batch_offset,
        DataT const* staged_weights,
        IndexT cur_batch_size) -> raft::device_vector_view<const DataT, IndexT> {
    if (sample_weights) {
      if constexpr (data_on_device) {
        return raft::make_device_vector_view<const DataT, IndexT>(
          d_scaled_weights.data_handle() + part_offsets[part_idx] + batch_offset, cur_batch_size);
      } else {
        RAFT_EXPECTS(staged_weights != nullptr, "host KMeans weights were not staged");
        raft::copy(batch_weights.data_handle(), staged_weights, cur_batch_size, stream);
        auto batch_weights_mut =
          raft::make_device_vector_view<DataT, IndexT>(batch_weights.data_handle(), cur_batch_size);
        raft::linalg::map(
          dev_res,
          batch_weights_mut,
          [d_weight_scale_ptr] __device__(DataT w) { return w * (*d_weight_scale_ptr); },
          raft::make_const_mdspan(batch_weights_mut));
      }
    }

    return raft::make_device_vector_view<const DataT, IndexT>(batch_weights.data_handle(),
                                                              cur_batch_size);
  };
  auto rank_centroids_const = raft::make_const_mdspan(rank_centroids);

  for (int seed_iter = 0; seed_iter < n_init; ++seed_iter) {
    cuvs::cluster::kmeans::params iter_params = params;
    iter_params.rng_state.seed                = gen();

    auto input_centroids_const = raft::make_device_matrix_view<const DataT, IndexT>(
      centroids.data_handle(), n_clusters, n_features);

    init_centroids_for_mg_batched<DataT, IndexT, Accessor>(dev_res,
                                                           iter_params,
                                                           device_buffer_samples,
                                                           X_parts,
                                                           n_features,
                                                           input_centroids_const,
                                                           rank_centroids,
                                                           workspace,
                                                           rank_counts,
                                                           global_n,
                                                           rank,
                                                           comms);

    if (!sample_weights) { raft::matrix::fill(dev_res, batch_weights.view(), DataT{1}); }

    raft::matrix::fill(dev_res, d_prior_cost.view(), DataT{0});
    *h_done_flag.data_handle() = 0;

    for (local_n_iter = 1; local_n_iter <= iter_params.max_iter; ++local_n_iter) {
      if (local_n_iter > 1) {
        raft::resource::sync_stream(dev_res);
        if (*h_done_flag.data_handle()) {
          --local_n_iter;
          RAFT_LOG_DEBUG("MNMG KMeans: threshold triggered after %d iterations on rank %d",
                         static_cast<int>(local_n_iter),
                         rank);
          break;
        }
      }

      RAFT_LOG_DEBUG("MNMG KMeans: iteration %d on rank %d", local_n_iter, rank);

      raft::matrix::fill(dev_res, centroid_sums.view(), DataT{0});
      raft::matrix::fill(dev_res, weight_per_cluster.view(), DataT{0});
      raft::matrix::fill(dev_res, clustering_cost.view(), DataT{0});

      // The centroids change every iteration, so the index is rebuilt every iteration. Every rank
      // takes part (even one without data): the graph is built on the root and broadcast.
      if (use_ann) {
        cuvs::cluster::kmeans::detail::build_ann_index<DataT>(dev_res,
                                                              iter_params,
                                                              comms,
                                                              rank,
                                                              ann_index,
                                                              rank_centroids.data_handle(),
                                                              static_cast<int64_t>(n_clusters),
                                                              static_cast<int64_t>(n_features));
      }

      data_batches.start();
      if (weight_batches.has_value()) { weight_batches->start(); }
      for (std::size_t batch_pos = 0; batch_pos < data_batches.num_batches(); ++batch_pos) {
        const auto data_batch = data_batches.acquire(batch_pos);
        std::optional<batch_t> weight_batch;
        if (weight_batches.has_value()) {
          weight_batch.emplace(weight_batches->acquire(batch_pos));
        }

        const auto part_idx           = data_batch.partition();
        const auto current_batch_size = static_cast<IndexT>(data_batch.size());
        const auto batch_offset       = static_cast<IndexT>(data_batch.offset());
        const auto* staged_weights    = weight_batch.has_value() ? weight_batch->data() : nullptr;

        auto batch_data_view = raft::make_device_matrix_view<const DataT, IndexT>(
          data_batch.data(), current_batch_size, n_features);
        auto batch_weights_view =
          prepare_batch_weights(part_idx, batch_offset, staged_weights, current_batch_size);

        const auto exact_norm_offset =
          data_on_device ? part_offsets[part_idx] + batch_offset : IndexT{0};
        const auto tf32_norm_offset =
          data_on_device ? static_cast<IndexT>(batch_pos) * tf32_norm_stride : IndexT{0};
        auto* exact_norm_data =
          data_on_device ? d_norms.data_handle() + exact_norm_offset : L2NormBatch.data_handle();
        DataT* tf32_norm_data = nullptr;
        if constexpr (cuvs::cluster::kmeans::detail::kmeans_may_require_tf32_norms_v<DataT>) {
          tf32_norm_data = data_on_device ? d_tf32_norms.data_handle() + tf32_norm_offset
                                          : Tf32NormBatch.data_handle();
        }
        bool use_tf32_norms = false;
        if constexpr (data_on_device) {
          if (!norms_cached) {
            batch_uses_tf32[batch_pos] =
              assignment_uses_tf32(data_batch.data(), current_batch_size);
            compute_batch_norms(data_batch.data(),
                                current_batch_size,
                                exact_norm_data,
                                tf32_norm_data,
                                batch_uses_tf32[batch_pos]);
          }
          use_tf32_norms = batch_uses_tf32[batch_pos];
        } else {
          use_tf32_norms = assignment_uses_tf32(data_batch.data(), current_batch_size);
          compute_batch_norms(
            data_batch.data(), current_batch_size, exact_norm_data, tf32_norm_data, use_tf32_norms);
        }
        auto L2NormBatch_const =
          raft::make_device_vector_view<const DataT, IndexT>(exact_norm_data, current_batch_size);
        std::optional<raft::device_vector_view<const DataT, IndexT>> Tf32NormBatch_const =
          std::nullopt;
        if constexpr (cuvs::cluster::kmeans::detail::kmeans_may_require_tf32_norms_v<DataT>) {
          if (use_tf32_norms) {
            Tf32NormBatch_const = raft::make_device_vector_view<const DataT, IndexT>(
              tf32_norm_data, current_batch_size);
          }
        }

        // During two-buffer cold fill, enqueue the first real consumer before the second H2D. Once
        // both slots are active, or in single-buffer mode, this is a no-op; recycle() advances the
        // copy stream thereafter.
        prefetch_batch((batch_pos + 1) % data_batches.num_batches());

        if (ann_seed) {
          ann_index.set_labels(ann_labels.data_handle() + part_offsets[part_idx] + batch_offset,
                               local_n_iter > 1);
        }
        cuvs::cluster::kmeans::detail::process_batch<DataT, IndexT>(
          dev_res,
          batch_data_view,
          batch_weights_view,
          rank_centroids_const,
          metric,
          iter_params.batch_samples,
          iter_params.batch_centroids,
          assignment_output,
          L2NormBatch_const,
          Tf32NormBatch_const,
          L2NormBuf_OR_DistBuf,
          workspace,
          centroid_sums.view(),
          weight_per_cluster.view(),
          raft::make_device_scalar_view(clustering_cost.data_handle()),
          batch_workspace,
          batch_cost.view(),
          assignment_backend,
          use_ann ? &ann_index : nullptr);
        if (ann_seed) { ann_index.set_labels(nullptr, false); }

        const auto next_batch_pos = (batch_pos + recycle_offset) % data_batches.num_batches();
        data_batches.recycle(data_batch, next_batch_pos);
        if (weight_batch.has_value()) { weight_batches->recycle(*weight_batch, next_batch_pos); }
      }
      if constexpr (data_on_device) { norms_cached = true; }

      // The CAGRA search work is enqueued before this allreduce. No barrier waits for the other
      // ranks to finish their search first.
      comms.group_start();
      comms.allreduce(
        centroid_sums.data_handle(), centroid_sums.data_handle(), n_clusters * n_features);
      comms.allreduce(
        weight_per_cluster.data_handle(), weight_per_cluster.data_handle(), n_clusters);
      comms.allreduce(clustering_cost.data_handle(), clustering_cost.data_handle(), 1);
      comms.group_end();

      auto centroid_sums_const = raft::make_device_matrix_view<const DataT, IndexT>(
        centroid_sums.data_handle(), n_clusters, n_features);
      auto weight_per_cluster_const = raft::make_device_vector_view<const DataT, IndexT>(
        weight_per_cluster.data_handle(), n_clusters);

      cuvs::cluster::kmeans::detail::finalize_centroids<DataT, IndexT>(dev_res,
                                                                       centroid_sums_const,
                                                                       weight_per_cluster_const,
                                                                       rank_centroids_const,
                                                                       new_centroids.view());

      cuvs::cluster::kmeans::detail::compute_centroid_shift<DataT, IndexT>(
        dev_res,
        rank_centroids_const,
        raft::make_const_mdspan(new_centroids.view()),
        sqrd_norm_error_dev.view());

      raft::copy(
        rank_centroids.data_handle(), new_centroids.data_handle(), n_clusters * n_features, stream);

      auto d_cost_view  = raft::make_device_scalar_view<const DataT>(clustering_cost.data_handle());
      auto d_prior_view = d_prior_cost.view();
      auto d_norm_view =
        raft::make_device_scalar_view<const DataT>(sqrd_norm_error_dev.data_handle());
      auto d_done_view = d_done_flag.view();
      DataT tol        = static_cast<DataT>(params.tol);
      int iter         = static_cast<int>(local_n_iter);

      raft::linalg::map_offset(
        dev_res,
        raft::make_device_vector_view<int, int>(d_done_flag.data_handle(), 1),
        [=] __device__(int) {
          cuvs::cluster::kmeans::detail::check_convergence(
            d_cost_view, d_prior_view, d_norm_view, tol, iter, d_done_view);
          return *d_done_view.data_handle();
        });

      raft::copy(dev_res,
                 raft::make_pinned_scalar_view(h_done_flag.data_handle()),
                 raft::make_device_scalar_view<const int>(d_done_flag.data_handle()));
    }
    local_n_iter = std::min(local_n_iter, static_cast<IndexT>(iter_params.max_iter));

    raft::matrix::fill(dev_res, clustering_cost.view(), DataT{0});

    data_batches.start();
    if (weight_batches.has_value()) { weight_batches->start(); }
    for (std::size_t batch_pos = 0; batch_pos < data_batches.num_batches(); ++batch_pos) {
      const auto data_batch = data_batches.acquire(batch_pos);
      std::optional<batch_t> weight_batch;
      if (weight_batches.has_value()) { weight_batch.emplace(weight_batches->acquire(batch_pos)); }

      const auto part_idx           = data_batch.partition();
      const auto current_batch_size = static_cast<IndexT>(data_batch.size());
      const auto batch_offset       = static_cast<IndexT>(data_batch.offset());
      const auto* staged_weights    = weight_batch.has_value() ? weight_batch->data() : nullptr;
      auto batch_data_view          = raft::make_device_matrix_view<const DataT, IndexT>(
        data_batch.data(), current_batch_size, n_features);

      const auto exact_norm_offset =
        data_on_device ? part_offsets[part_idx] + batch_offset : IndexT{0};
      const auto tf32_norm_offset =
        data_on_device ? static_cast<IndexT>(batch_pos) * tf32_norm_stride : IndexT{0};
      auto* exact_norm_data =
        data_on_device ? d_norms.data_handle() + exact_norm_offset : L2NormBatch.data_handle();
      DataT* tf32_norm_data = nullptr;
      if constexpr (cuvs::cluster::kmeans::detail::kmeans_may_require_tf32_norms_v<DataT>) {
        tf32_norm_data = data_on_device ? d_tf32_norms.data_handle() + tf32_norm_offset
                                        : Tf32NormBatch.data_handle();
      }
      if constexpr (data_on_device) {
        if (!norms_cached) {
          compute_batch_norms(
            data_batch.data(), current_batch_size, exact_norm_data, tf32_norm_data, false);
        }
      } else {
        compute_batch_norms(
          data_batch.data(), current_batch_size, exact_norm_data, tf32_norm_data, false);
      }
      auto exact_norms =
        raft::make_device_vector_view<const DataT, IndexT>(exact_norm_data, current_batch_size);

      std::optional<raft::device_vector_view<const DataT, IndexT>> batch_sw = std::nullopt;
      if (sample_weights) {
        batch_sw =
          prepare_batch_weights(part_idx, batch_offset, staged_weights, current_batch_size);
      }

      if (batch_pos + 1 < data_batches.num_batches() || seed_iter + 1 < n_init) {
        prefetch_batch((batch_pos + 1) % data_batches.num_batches());
      }

      cuvs::cluster::kmeans::detail::cluster_cost(dev_res,
                                                  batch_data_view,
                                                  rank_centroids_const,
                                                  batch_cost.view(),
                                                  exact_norms,
                                                  minClusterDistance.view(),
                                                  L2NormBuf_OR_DistBuf,
                                                  workspace,
                                                  iter_params.batch_samples,
                                                  iter_params.batch_centroids,
                                                  batch_sw);
      raft::linalg::add(clustering_cost.data_handle(),
                        clustering_cost.data_handle(),
                        batch_cost.data_handle(),
                        1,
                        stream);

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
    // The exact cost pass is the first brute-force pass of an ANN fit. Its work is enqueued before
    // this allreduce. No barrier waits for the other ranks to finish it first.
    comms.allreduce(clustering_cost.data_handle(), clustering_cost.data_handle(), 1);
    raft::copy(&local_inertia, clustering_cost.data_handle(), 1, stream);
    raft::resource::sync_stream(dev_res);

    RAFT_LOG_DEBUG("MNMG KMeans: n_init %d/%d completed, inertia=%f, n_iter=%d on rank %d",
                   seed_iter + 1,
                   n_init,
                   static_cast<double>(local_inertia),
                   local_n_iter,
                   rank);

    if (n_init > 1 && local_inertia < best_inertia) {
      best_inertia = local_inertia;
      best_n_iter  = local_n_iter;
      raft::copy(best_centroids.data_handle(),
                 rank_centroids.data_handle(),
                 n_clusters * n_features,
                 stream);
    }
  }

  if (n_init > 1) {
    raft::copy(
      rank_centroids.data_handle(), best_centroids.data_handle(), n_clusters * n_features, stream);
    local_inertia = best_inertia;
    local_n_iter  = best_n_iter;
  }

  bool write_outputs = !use_nccl || rank == 0;
  if (write_outputs) {
    raft::copy(
      centroids.data_handle(), rank_centroids.data_handle(), n_clusters * n_features, stream);
    inertia[0] = local_inertia;
    n_iter[0]  = local_n_iter;
    raft::resource::sync_stream(dev_res);
  }
}

template <typename DataT, typename IndexT>
void batched_fit_omp(const raft::resources& clique,
                     const cuvs::cluster::kmeans::params& params,
                     raft::host_matrix_view<const DataT, IndexT> X,
                     std::optional<raft::host_vector_view<const DataT, IndexT>> sample_weight,
                     raft::device_matrix_view<DataT, IndexT> centroids,
                     raft::host_scalar_view<DataT> inertia,
                     raft::host_scalar_view<IndexT> n_iter)
{
  RAFT_EXPECTS(params.metric == cuvs::distance::DistanceType::L2Expanded ||
                 params.metric == cuvs::distance::DistanceType::L2SqrtExpanded,
               "kmeans only supports L2Expanded or L2SqrtExpanded distance metrics.");

  IndexT n_samples  = X.extent(0);
  IndexT n_features = X.extent(1);
  if (sample_weight.has_value()) {
    RAFT_EXPECTS(sample_weight->extent(0) == n_samples,
                 "invalid parameter (sample_weight extent must equal n_samples)");
  }

  raft::resource::get_nccl_comms(clique);
  int num_ranks = raft::resource::get_num_ranks(clique);

  IndexT base = n_samples / num_ranks;
  IndexT rem  = n_samples % num_ranks;

  cuvs::core::omp::check_threads(num_ranks);
  int actual_threads = 0;
#pragma omp parallel num_threads(num_ranks)
  {
#pragma omp single nowait
    {
      actual_threads = cuvs::core::omp::get_num_threads();
    }

#pragma omp barrier
    if (actual_threads == num_ranks) {
      int r          = cuvs::core::omp::get_thread_num();
      IndexT offset  = r * base + std::min<IndexT>(r, rem);
      IndexT n_local = base + (r < rem ? 1 : 0);

      std::vector<raft::host_matrix_view<const DataT, IndexT>> X_parts{
        raft::make_host_matrix_view<const DataT, IndexT>(
          X.data_handle() + offset * n_features, n_local, n_features)};

      std::optional<std::vector<raft::host_vector_view<const DataT, IndexT>>> sw_parts;
      if (sample_weight.has_value()) {
        sw_parts = std::vector<raft::host_vector_view<const DataT, IndexT>>{
          raft::make_host_vector_view<const DataT, IndexT>(sample_weight->data_handle() + offset,
                                                           n_local)};
      }

      mnmg_fit(clique, params, X_parts, sw_parts, centroids, inertia, n_iter);
    }
  }

  RAFT_EXPECTS(
    actual_threads == num_ranks,
    "OpenMP created %d threads but k-means MG requires exactly %d threads, one per rank.",
    actual_threads,
    num_ranks);
}

}  // namespace cuvs::cluster::kmeans::mg::detail
