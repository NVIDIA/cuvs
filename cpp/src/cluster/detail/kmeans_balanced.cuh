/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "kmeans_common.cuh"
#include "kmeans_small_kernels.hpp"
#include <cuvs/cluster/kmeans.hpp>

#include "../../core/nvtx.hpp"
#include "kmeans_balanced_kernels.hpp"
#include "kmeans_reduce_rows.cuh"

#include <cuvs/distance/distance.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <cuda/memory_resource>
#include <rmm/device_scalar.hpp>

#include "../../neighbors/detail/ann_utils.cuh"
#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuvs::cluster::kmeans::detail {

/** Validate the input type and calculate the width used by the floating-point centers. */
template <typename T, typename IdxT>
IdxT centers_dim(IdxT dim, bool is_packed_binary)
{
  RAFT_EXPECTS(dim > 0, "The number of features must be strictly positive");
  if (!is_packed_binary) { return dim; }
  if constexpr (std::is_same_v<T, uint8_t>) {
    RAFT_EXPECTS(dim <= std::numeric_limits<IdxT>::max() / 8,
                 "The chosen index type cannot represent the expanded binary dimension");
    return dim * 8;
  } else {
    RAFT_FAIL("Packed binary mode is only supported for uint8_t data type");
  }
}

inline void validate_packed_binary_metric(const cuvs::cluster::kmeans::balanced_params& params)
{
  RAFT_EXPECTS(
    !params.is_packed_binary || params.metric != cuvs::distance::DistanceType::CosineExpanded,
    "CosineExpanded is not supported for packed binary input");
}

/**
 * @brief Create a transform iterator for on-the-fly bit expansion
 *
 * This helper function creates a thrust transform iterator that expands packed
 * uint8_t data into float values on-the-fly (bit 1 → +1.0f, bit 0 → -1.0f),
 *
 * @tparam IdxT index type
 *
 * @param packed_data Pointer to row-major packed uint8_t data
 * @return A transform iterator that yields float values for each bit
 */

/** Buffers for predict_core, reused across calls so each minibatch does not reallocate them. */
template <typename MathT>
struct predict_core_workspace {
  predict_core_workspace(cuda::stream_ref stream, cuda::mr::device_resource_ref mr)
    : norms_or_distances(0, stream, mr), workspace(0, stream, mr), output(0, stream, mr)
  {
  }

  rmm::device_uvector<MathT> norms_or_distances;
  rmm::device_uvector<char> workspace;
  rmm::device_uvector<char> output;
};

/**
 * @brief Predict labels for the dataset; floating-point types only.
 *
 * NB: no minibatch splitting is done here, it may require large amount of temporary memory (n_rows
 * * n_cluster * sizeof(MathT)).
 *
 * @tparam MathT  type of the centroids and mapped data
 * @tparam IdxT   index type
 * @tparam LabelT label type
 *
 * @param[in] handle The raft handle.
 * @param[in] params Structure containing the hyper-parameters
 * @param[in] centers Pointer to the row-major matrix of cluster centers [n_clusters, dim]
 * @param[in] n_clusters Number of clusters/centers
 * @param[in] dim Dimensionality of the data
 * @param[in] dataset Pointer to the data [n_rows, dim]
 * @param[in] dataset_norm Pointer to the precomputed norm (for L2 metrics only) [n_rows]
 * @param[in] n_rows Number samples in the `dataset`
 * @param[out] labels Output predictions [n_rows]
 * @param[inout] scratch Buffers reused across calls
 */
template <typename MathT, typename IdxT, typename LabelT>
std::enable_if_t<std::is_floating_point_v<MathT>> predict_core(
  const raft::resources& handle,
  const cuvs::cluster::kmeans::balanced_params& params,
  const MathT* centers,
  IdxT n_clusters,
  IdxT dim,
  const MathT* dataset,
  const MathT* dataset_norm,
  IdxT n_rows,
  LabelT* labels,
  predict_core_workspace<MathT>& scratch)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  switch (params.metric) {
    case cuvs::distance::DistanceType::L2Expanded:
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::CosineExpanded: {
      auto X_view = raft::make_device_matrix_view<const MathT, IdxT>(dataset, n_rows, dim);
      auto centroids_view =
        raft::make_device_matrix_view<const MathT, IdxT>(centers, n_clusters, dim);
      auto X_norm_view = raft::make_device_vector_view<const MathT, IdxT>(
        dataset_norm, dataset_norm == nullptr ? IdxT{0} : n_rows);

      const auto result = cuvs::cluster::kmeans::detail::minClusterAndDistanceCompute<MathT, IdxT>(
        handle,
        X_view,
        centroids_view,
        scratch.output,
        X_norm_view,
        scratch.norms_or_distances,
        params.metric,
        0,  // default top_1_nn row tuning
        0,  // default top_1_nn candidate tuning
        scratch.workspace,
        std::nullopt,
        cuvs::distance::detail::Top1nnBackend::Auto,
        nullptr,
        /*need_compute_distance=*/false);

      cuvs::cluster::kmeans::detail::copyClusterLabels(handle, result, labels);
      break;
    }
    case cuvs::distance::DistanceType::InnerProduct: {
      auto& distances = scratch.norms_or_distances;
      distances.resize(static_cast<std::size_t>(n_rows) * static_cast<std::size_t>(n_clusters),
                       stream);

      MathT alpha = -1.0;
      MathT beta  = 0.0;

      raft::linalg::gemm(handle,
                         true,
                         false,
                         n_clusters,
                         n_rows,
                         dim,
                         &alpha,
                         centers,
                         dim,
                         dataset,
                         dim,
                         &beta,
                         distances.data(),
                         n_clusters,
                         stream.get());

      if constexpr (std::is_same_v<MathT, float> && std::is_same_v<LabelT, uint32_t>) {
        if (!raft::resource::get_dry_run_flag(handle)) {
          launch_rowwise_argmin_f32_u32(distances.data(),
                                        static_cast<int64_t>(n_rows),
                                        static_cast<int64_t>(n_clusters),
                                        labels,
                                        stream.get());
          RAFT_CUDA_TRY(cudaPeekAtLastError());
        }
      } else {
        static_assert(std::is_same_v<MathT, float> && std::is_same_v<LabelT, uint32_t>,
                      "Host-only argmin requires float + uint32_t");
      }
      break;
    }
    default: {
      RAFT_FAIL("The chosen distance metric is not supported (%d)", int(params.metric));
    }
  }
}

/**
 * @brief Suggest a minibatch size for kmeans prediction.
 *
 * This function is used as a heuristic to split the work over a large dataset
 * to reduce the size of temporary memory allocations.
 *
 * @tparam MathT type of the centroids and mapped data
 * @tparam IdxT  index type
 *
 * @param[in] n_clusters number of clusters in kmeans clustering
 * @param[in] n_rows Number of samples in the dataset
 * @param[in] dim Number of features in the dataset
 * @param[in] metric Distance metric
 * @param[in] needs_conversion Whether the data needs to be converted to MathT
 * @return A suggested minibatch size and the expected memory cost per-row (in bytes)
 */
template <typename MathT, typename IdxT>
auto calc_minibatch_size(const raft::resources& handle,
                         IdxT n_clusters,
                         IdxT n_rows,
                         IdxT dim,
                         cuvs::distance::DistanceType metric,
                         bool needs_conversion) -> std::tuple<IdxT, size_t>
{
  n_clusters = std::max<IdxT>(1, n_clusters);

  // Estimate memory needs per row (i.e element of the batch).
  size_t mem_per_row = 0;
  switch (metric) {
    case distance::DistanceType::L2Expanded:
    case distance::DistanceType::L2SqrtExpanded:
    case distance::DistanceType::CosineExpanded: {
      const cuvs::distance::detail::Top1nnTuning tuning{};
      const auto candidates =
        std::min<std::size_t>(tuning.unfused.candidate_tile, static_cast<std::size_t>(n_clusters));
      mem_per_row += sizeof(MathT) * candidates;
      mem_per_row += sizeof(raft::KeyValuePair<IdxT, MathT>);
    } break;
    // Other metrics require storing a distance matrix.
    default: {
      mem_per_row += sizeof(MathT) * n_clusters;
    }
  }

  // If we need to convert to MathT, space required for the converted batch.
  if (needs_conversion) { mem_per_row += sizeof(MathT) * size_t(dim); }

  // Include row norms in the workspace estimate. Cap large contiguous allocations at
  // 80% of free workspace or 512 MiB, preserving upstream's pool-friendly allocation policy.
  mem_per_row += sizeof(MathT);
  const auto free_ws_size = raft::resource::get_workspace_free_bytes(handle);
  const auto available_ws_size =
    std::min<size_t>((free_ws_size / size_t{10}) * size_t{8}, size_t{1} << 29);
  size_t minibatch_size = std::max<size_t>(1, available_ws_size / mem_per_row);
  // Always make progress, including when fewer than 64 rows fit the budget.
  if (minibatch_size >= 64) { minibatch_size = (minibatch_size / 64) * 64; }
  IdxT batch_size = static_cast<IdxT>(std::min<size_t>(minibatch_size, size_t(n_rows)));
  return std::make_tuple(batch_size, mem_per_row);
}

/**
 * @brief Given the data and labels, calculate cluster centers and sizes in one sweep.
 *
 * This function supports two modes:
 * 1. Regular mode: Works with any data type T with optional type conversion via mapping_op
 * 2. Packed binary mode: When T=uint8_t and is_packed_binary=true, treats data as bit-packed
 *    and expands bits on-the-fly (bit 1 → +1, bit 0 → -1) into float centers.
 *    In this mode, dim represents the packed dimension (dim_expanded / 8).
 *
 * @note all pointers must be accessible on the device.
 *
 * @tparam T          element type
 * @tparam MathT      type of the centroids and mapped data
 * @tparam IdxT       index type
 * @tparam LabelT     label type
 * @tparam CounterT   counter type supported by CUDA's native atomicAdd
 * @tparam MappingOpT type of the mapping operation
 *
 * @param[in] handle The raft handle.
 * @param[inout] centers Pointer to the output [n_clusters, dim] or [n_clusters, dim*8] if packed
 * @param[inout] cluster_sizes Number of rows in each cluster [n_clusters]
 * @param[in] n_clusters Number of clusters/centers
 * @param[in] dim Dimensionality of the data (or packed dim if is_packed_binary=true)
 * @param[in] dataset Pointer to the data [n_rows, dim]
 * @param[in] n_rows Number of samples in the `dataset`
 * @param[in] labels Output predictions [n_rows]
 * @param[in] reset_counters Whether to clear the output arrays before calculating.
 *    When set to `false`, this function may be used to update existing centers and sizes using
 *    the weighted average principle.
 * @param[in] mapping_op Mapping operation from T to MathT
 * @param[inout] mr (optional) Memory resource to use for temporary allocations on the device
 * @param[inout] workspace Scratch buffer for the label histogram; resized as needed, so passing
 *   the same buffer to repeated calls avoids reallocating it
 * @param[in] is_packed_binary If true and T=uint8_t, treats data as bit-packed and expands
 * on-the-fly
 */
template <typename MathT, typename IdxT, typename LabelT>
void reduce_rows_by_key_direct(const raft::resources& handle,
                               const MathT* dataset,
                               const LabelT* labels,
                               MathT* centers,
                               IdxT n_rows,
                               IdxT dim,
                               IdxT n_clusters,
                               bool reset_counters)
{
  auto stream        = raft::resource::get_cuda_stream(handle).get();
  const bool dry_run = raft::resource::get_dry_run_flag(handle);
  if constexpr (std::is_same_v<MathT, float> && std::is_same_v<LabelT, uint32_t>) {
    reduce_rows_by_key_pure_cuda<0, float>(dataset,
                                           static_cast<int64_t>(dim),
                                           labels,
                                           sizeof(uint32_t),
                                           false,
                                           static_cast<const float*>(nullptr),
                                           static_cast<int64_t>(n_rows),
                                           static_cast<int64_t>(dim),
                                           static_cast<int64_t>(n_clusters),
                                           centers,
                                           stream,
                                           reset_counters,
                                           dry_run);
  } else {
    static_assert(std::is_same_v<MathT, float> && std::is_same_v<LabelT, uint32_t>,
                  "Host-only reduce_rows_by_key_direct requires float + uint32_t");
  }
}

template <typename T, typename MathT, typename IdxT, typename LabelT, typename MappingOpT>
void reduce_rows_by_key_mapped(const raft::resources& handle,
                               const T* dataset,
                               const LabelT* labels,
                               MathT* centers,
                               IdxT n_rows,
                               IdxT dim,
                               IdxT n_clusters,
                               bool reset_counters,
                               MappingOpT mapping_op)
{
  auto stream        = raft::resource::get_cuda_stream(handle).get();
  const bool dry_run = raft::resource::get_dry_run_flag(handle);
  if constexpr (std::is_same_v<MathT, float> && std::is_same_v<LabelT, uint32_t> &&
                std::is_same_v<MappingOpT, cuvs::spatial::knn::detail::utils::mapping<float>> &&
                (std::is_same_v<T, half> || std::is_same_v<T, int8_t> ||
                 std::is_same_v<T, uint8_t>)) {
    constexpr int kKind = std::is_same_v<T, half> ? 2 : (std::is_same_v<T, int8_t> ? 3 : 4);
    reduce_rows_by_key_pure_cuda<kKind, float>(dataset,
                                               static_cast<int64_t>(dim),
                                               labels,
                                               sizeof(uint32_t),
                                               false,
                                               static_cast<const float*>(nullptr),
                                               static_cast<int64_t>(n_rows),
                                               static_cast<int64_t>(dim),
                                               static_cast<int64_t>(n_clusters),
                                               centers,
                                               stream,
                                               reset_counters,
                                               dry_run);
  } else {
    (void)mapping_op;
    static_assert(std::is_same_v<MathT, float>,
                  "Host-only reduce_rows_by_key_mapped requires float");
  }
}

template <typename MathT, typename IdxT, typename LabelT>
void reduce_rows_by_key_packed_binary(const raft::resources& handle,
                                      const uint8_t* dataset,
                                      const LabelT* labels,
                                      MathT* centers,
                                      IdxT n_rows,
                                      IdxT centers_dim,
                                      IdxT n_clusters,
                                      bool reset_counters)
{
  auto stream        = raft::resource::get_cuda_stream(handle).get();
  const bool dry_run = raft::resource::get_dry_run_flag(handle);
  if constexpr (std::is_same_v<MathT, float> && std::is_same_v<LabelT, uint32_t>) {
    reduce_rows_by_key_pure_cuda<5, float>(dataset,
                                           static_cast<int64_t>(centers_dim),
                                           labels,
                                           sizeof(uint32_t),
                                           false,
                                           static_cast<const float*>(nullptr),
                                           static_cast<int64_t>(n_rows),
                                           static_cast<int64_t>(centers_dim),
                                           static_cast<int64_t>(n_clusters),
                                           centers,
                                           stream,
                                           reset_counters,
                                           dry_run);
  } else {
    static_assert(std::is_same_v<MathT, float> && std::is_same_v<LabelT, uint32_t>,
                  "Host-only reduce_rows_by_key_packed_binary requires float + uint32_t");
  }
}

template <typename MathT, typename IdxT, typename CounterT>
void scale_centers_by_sizes(const raft::resources& handle,
                            MathT* centers,
                            const CounterT* cluster_sizes,
                            IdxT n_clusters,
                            IdxT centers_dim)
{
  if constexpr (std::is_same_v<MathT, float> &&
                (std::is_same_v<CounterT, uint32_t> ||
                 std::is_same_v<CounterT, unsigned long long int>)) {
    if (raft::resource::get_dry_run_flag(handle)) { return; }
    auto stream = raft::resource::get_cuda_stream(handle).get();
    if constexpr (std::is_same_v<CounterT, uint32_t>) {
      scale_rows_mul_f32_u32(centers,
                             cluster_sizes,
                             static_cast<int64_t>(n_clusters),
                             static_cast<int64_t>(centers_dim),
                             stream);
    } else {
      scale_rows_mul_f32_u64(centers,
                             cluster_sizes,
                             static_cast<int64_t>(n_clusters),
                             static_cast<int64_t>(centers_dim),
                             stream);
    }
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  } else {
  }
}

template <typename MathT, typename IdxT, typename LabelT, typename CounterT>
void finalize_centers_and_sizes(const raft::resources& handle,
                                MathT* centers,
                                CounterT* cluster_sizes,
                                IdxT n_clusters,
                                IdxT centers_dim,
                                const LabelT* labels,
                                IdxT n_rows,
                                bool reset_counters,
                                cuda::mr::device_resource_ref mr,
                                rmm::device_uvector<char>& workspace)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  // If we reset the counters, we can compute directly the new sizes in cluster_sizes.
  // If we don't reset, we compute in a temporary buffer and add in a separate step.
  rmm::device_uvector<CounterT> temp_cluster_sizes(0, stream, mr);
  CounterT* temp_sizes = cluster_sizes;
  if (!reset_counters) {
    temp_cluster_sizes.resize(n_clusters, stream);
    temp_sizes = temp_cluster_sizes.data();
  }

  // Compute weight of each cluster
  cuvs::cluster::kmeans::detail::countLabels(
    handle, labels, temp_sizes, n_rows, n_clusters, workspace);

  // Add previous sizes if necessary
  if (!reset_counters) {
    if constexpr (std::is_same_v<CounterT, uint32_t>) {
      if (!raft::resource::get_dry_run_flag(handle)) {
        add_arrays_u32(cluster_sizes,
                       cluster_sizes,
                       temp_sizes,
                       static_cast<std::size_t>(n_clusters),
                       stream.get());
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      }
    } else if constexpr (std::is_same_v<CounterT, unsigned long long int>) {
      if (!raft::resource::get_dry_run_flag(handle)) {
        add_arrays_u64(cluster_sizes,
                       cluster_sizes,
                       temp_sizes,
                       static_cast<std::size_t>(n_clusters),
                       stream.get());
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      }
    } else {
    }
  }

  if constexpr (std::is_same_v<MathT, float> &&
                (std::is_same_v<CounterT, uint32_t> ||
                 std::is_same_v<CounterT, unsigned long long int>)) {
    if (!raft::resource::get_dry_run_flag(handle)) {
      if constexpr (std::is_same_v<CounterT, uint32_t>) {
        scale_rows_div_checkzero_f32_u32(centers,
                                         cluster_sizes,
                                         static_cast<int64_t>(n_clusters),
                                         static_cast<int64_t>(centers_dim),
                                         stream.get());
      } else {
        scale_rows_div_checkzero_f32_u64(centers,
                                         cluster_sizes,
                                         static_cast<int64_t>(n_clusters),
                                         static_cast<int64_t>(centers_dim),
                                         stream.get());
      }
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  } else {
  }
}

template <typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
void calc_centers_and_sizes(const raft::resources& handle,
                            MathT* centers,
                            CounterT* cluster_sizes,
                            IdxT n_clusters,
                            IdxT dim,
                            const T* dataset,
                            IdxT n_rows,
                            const LabelT* labels,
                            bool reset_counters,
                            bool is_packed_binary,
                            MappingOpT mapping_op,
                            cuda::mr::device_resource_ref mr,
                            rmm::device_uvector<char>& workspace)
{
  // For packed binary, dim is packed dimension, centers are in expanded dimension (dim * 8)
  IdxT centers_dim = detail::centers_dim<T>(dim, is_packed_binary);

  if (!reset_counters) {
    scale_centers_by_sizes<MathT, IdxT, CounterT>(
      handle, centers, cluster_sizes, n_clusters, centers_dim);
  }

  // Handle packed binary data with on-the-fly bit expansion
  if (is_packed_binary) {
    if constexpr (std::is_same_v<T, uint8_t>) {
      reduce_rows_by_key_packed_binary<MathT, IdxT, LabelT>(
        handle, dataset, labels, centers, n_rows, centers_dim, n_clusters, reset_counters);
    } else {
      RAFT_FAIL("Packed binary mode is only supported for uint8_t data type");
    }
  }
  // Apply mapping only when the data and math types are different.
  else if constexpr (std::is_same_v<T, MathT>) {
    reduce_rows_by_key_direct<MathT, IdxT, LabelT>(
      handle, dataset, labels, centers, n_rows, dim, n_clusters, reset_counters);
  } else {
    reduce_rows_by_key_mapped<T, MathT, IdxT, LabelT, MappingOpT>(
      handle, dataset, labels, centers, n_rows, dim, n_clusters, reset_counters, mapping_op);
  }

  finalize_centers_and_sizes<MathT, IdxT, LabelT, CounterT>(handle,
                                                            centers,
                                                            cluster_sizes,
                                                            n_clusters,
                                                            centers_dim,
                                                            labels,
                                                            n_rows,
                                                            reset_counters,
                                                            mr,
                                                            workspace);
}

template <typename MathT, typename IdxT, typename FinOpT>
void compute_row_l2_norm(const raft::resources& handle,
                         const MathT* dataset_ptr,
                         MathT* dataset_norm,
                         IdxT n_rows,
                         IdxT dim,
                         FinOpT norm_fin_op)
{
  if constexpr (cuvs::core::detail::is_precompiled_row_l2_norm_v<MathT, MathT> &&
                (std::is_same_v<FinOpT, raft::identity_op> ||
                 std::is_same_v<FinOpT, raft::sqrt_op>)) {
    cuvs::core::detail::row_l2_norm(handle,
                                    dataset_ptr,
                                    dataset_norm,
                                    static_cast<int64_t>(n_rows),
                                    static_cast<int64_t>(dim),
                                    std::is_same_v<FinOpT, raft::sqrt_op>);
  } else {
  }
}

template <typename IdxT, typename FinOpT>
void compute_row_l2_norm_half(const raft::resources& handle,
                              const half* dataset,
                              float* dataset_norm,
                              IdxT n_rows,
                              IdxT dim,
                              FinOpT norm_fin_op)
{
  if constexpr (std::is_same_v<FinOpT, raft::identity_op> ||
                std::is_same_v<FinOpT, raft::sqrt_op>) {
    cuvs::core::detail::row_l2_norm(handle,
                                    dataset,
                                    dataset_norm,
                                    static_cast<int64_t>(n_rows),
                                    static_cast<int64_t>(dim),
                                    std::is_same_v<FinOpT, raft::sqrt_op>);
  } else {
    cuvs::core::detail::row_l2_norm(handle,
                                    dataset,
                                    dataset_norm,
                                    static_cast<int64_t>(n_rows),
                                    static_cast<int64_t>(dim),
                                    false);
  }
}

template <typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
void calc_centers_and_sizes(const raft::resources& handle,
                            MathT* centers,
                            CounterT* cluster_sizes,
                            IdxT n_clusters,
                            IdxT dim,
                            const T* dataset,
                            IdxT n_rows,
                            const LabelT* labels,
                            bool reset_counters,
                            bool is_packed_binary,
                            MappingOpT mapping_op,
                            cuda::mr::device_resource_ref mr)
{
  rmm::device_uvector<char> workspace(0, raft::resource::get_cuda_stream(handle), mr);
  calc_centers_and_sizes(handle,
                         centers,
                         cluster_sizes,
                         n_clusters,
                         dim,
                         dataset,
                         n_rows,
                         labels,
                         reset_counters,
                         is_packed_binary,
                         mapping_op,
                         mr,
                         workspace);
}

/** Computes the L2 norm of the dataset, converting to MathT if necessary */
template <typename T, typename MathT, typename IdxT, typename MappingOpT, typename FinOpT>
void compute_norm(const raft::resources& handle,
                  MathT* dataset_norm,
                  const T* dataset,
                  IdxT dim,
                  IdxT n_rows,
                  MappingOpT mapping_op,
                  FinOpT norm_fin_op,
                  std::optional<cuda::mr::device_resource_ref> mr = std::nullopt)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("compute_norm");
  auto stream = raft::resource::get_cuda_stream(handle);
  rmm::device_uvector<MathT> mapped_dataset(
    0, stream, mr.value_or(raft::resource::get_workspace_resource_ref(handle)));

  if constexpr (std::is_same_v<T, half> && std::is_same_v<MathT, float>) {
    compute_row_l2_norm_half<IdxT, FinOpT>(handle, dataset, dataset_norm, n_rows, dim, norm_fin_op);
    return;
  }

  const MathT* dataset_ptr = nullptr;

  if constexpr (std::is_same_v<MathT, T>) {
    dataset_ptr = reinterpret_cast<const MathT*>(dataset);
  } else {
    mapped_dataset.resize(n_rows * dim, stream);

    if constexpr (std::is_same_v<MathT, float> &&
                  std::is_same_v<MappingOpT, cuvs::spatial::knn::detail::utils::mapping<float>> &&
                  (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>)) {
      if (!raft::resource::get_dry_run_flag(handle)) {
        if constexpr (std::is_same_v<T, int8_t>) {
          launch_cast_i8_to_f32(
            dataset, mapped_dataset.data(), static_cast<int64_t>(n_rows * dim), stream.get());
        } else {
          launch_cast_u8_to_f32(
            dataset, mapped_dataset.data(), static_cast<int64_t>(n_rows * dim), stream.get());
        }
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      }
    } else {
    }

    dataset_ptr = static_cast<const MathT*>(mapped_dataset.data());
  }

  compute_row_l2_norm<MathT, IdxT, FinOpT>(
    handle, dataset_ptr, dataset_norm, n_rows, dim, norm_fin_op);
}

struct predict_core_half_workspace {
  predict_core_half_workspace(std::size_t centers_size,
                              std::size_t n_clusters,
                              std::size_t max_minibatch_size,
                              cuda::stream_ref stream,
                              cuda::mr::device_resource_ref mr)
    : centers(centers_size, stream, mr),
      centers_norm(n_clusters, stream, mr),
      distances(max_minibatch_size, stream, mr),
      indices(max_minibatch_size, stream, mr),
      workspace(0, stream, mr)
  {
  }

  rmm::device_uvector<half> centers;
  rmm::device_uvector<float> centers_norm;
  rmm::device_uvector<float> distances;
  rmm::device_uvector<int> indices;
  rmm::device_uvector<char> workspace;
  bool centers_ready{};
};

template <typename IdxT, typename LabelT>
bool predict_core_half(const raft::resources& handle,
                       const cuvs::cluster::kmeans::balanced_params& params,
                       const float* centers,
                       IdxT n_clusters,
                       IdxT dim,
                       const half* dataset,
                       IdxT n_rows,
                       LabelT* labels,
                       float* dataset_norm,
                       predict_core_half_workspace& scratch)
{
  const bool native_metric = params.metric == cuvs::distance::DistanceType::L2Expanded ||
                             params.metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                             params.metric == cuvs::distance::DistanceType::CosineExpanded;
  const bool dimensions_fit = n_rows <= static_cast<IdxT>(std::numeric_limits<int>::max()) &&
                              n_clusters <= static_cast<IdxT>(std::numeric_limits<int>::max()) &&
                              dim <= static_cast<IdxT>(std::numeric_limits<int>::max());
  if (!native_metric || !dimensions_fit) { return false; }

  using NativeIdxT           = int;
  const auto native_rows     = static_cast<NativeIdxT>(n_rows);
  const auto native_clusters = static_cast<NativeIdxT>(n_clusters);
  const auto native_dim      = static_cast<NativeIdxT>(dim);
  cuvs::distance::detail::Top1nnTuning tuning{};
  const auto plan = cuvs::distance::probe_top_1_nn(handle,
                                                   dataset,
                                                   scratch.centers.data(),
                                                   native_rows,
                                                   native_clusters,
                                                   native_dim,
                                                   tuning,
                                                   params.metric);
  if (!plan.available) { return false; }

  auto stream = raft::resource::get_cuda_stream(handle);
  if (!scratch.centers_ready) {
    if (!raft::resource::get_dry_run_flag(handle)) {
      launch_cast_f32_to_f16(centers,
                             scratch.centers.data(),
                             static_cast<int64_t>(scratch.centers.size()),
                             stream.get());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    cuvs::core::detail::row_l2_norm(handle,
                                    scratch.centers.data(),
                                    scratch.centers_norm.data(),
                                    static_cast<int64_t>(native_clusters),
                                    static_cast<int64_t>(native_dim),
                                    params.metric == cuvs::distance::DistanceType::CosineExpanded);
    scratch.centers_ready = true;
  }

  if (params.metric == cuvs::distance::DistanceType::CosineExpanded) {
    compute_row_l2_norm_half<IdxT, raft::sqrt_op>(
      handle, dataset, dataset_norm, n_rows, dim, raft::sqrt_op{});
  } else {
    compute_row_l2_norm_half<IdxT, raft::identity_op>(
      handle, dataset, dataset_norm, n_rows, dim, raft::identity_op{});
  }
  if (scratch.workspace.size() < plan.workspace_bytes) {
    scratch.workspace.resize(plan.workspace_bytes, stream);
  }
  constexpr bool labels_are_native =
    std::is_same_v<LabelT, int> || std::is_same_v<LabelT, uint32_t>;
  auto* native_labels = labels_are_native ? reinterpret_cast<int*>(labels) : scratch.indices.data();
  cuvs::distance::top_1_nn<half, NativeIdxT>(
    handle,
    cuvs::distance::Top1nnOutput<NativeIdxT, float>{native_labels, scratch.distances.data()},
    dataset,
    scratch.centers.data(),
    dataset_norm,
    scratch.centers_norm.data(),
    native_rows,
    native_clusters,
    native_dim,
    tuning,
    scratch.workspace.data(),
    scratch.workspace.size(),
    params.metric != cuvs::distance::DistanceType::L2Expanded,
    true,
    true,
    params.metric,
    0.0f,
    plan);
  if constexpr (!labels_are_native) {}
  return true;
}

/** Whether `predict` uses the row norms of the dataset for the given metric. */
inline bool metric_uses_dataset_norm(cuvs::distance::DistanceType metric)
{
  return metric == cuvs::distance::DistanceType::L2Expanded ||
         metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
         metric == cuvs::distance::DistanceType::CosineExpanded;
}

template <typename MathT, typename IdxT, typename LabelT, typename CounterT>
void finalize_centers_and_sizes(const raft::resources& handle,
                                MathT* centers,
                                CounterT* cluster_sizes,
                                IdxT n_clusters,
                                IdxT centers_dim,
                                const LabelT* labels,
                                IdxT n_rows,
                                bool reset_counters,
                                cuda::mr::device_resource_ref mr)
{
  rmm::device_uvector<char> workspace(0, raft::resource::get_cuda_stream(handle), mr);
  finalize_centers_and_sizes<MathT, IdxT, LabelT, CounterT>(handle,
                                                            centers,
                                                            cluster_sizes,
                                                            n_clusters,
                                                            centers_dim,
                                                            labels,
                                                            n_rows,
                                                            reset_counters,
                                                            mr,
                                                            workspace);
}

/**
 * @brief Scratch buffers of `predict`, reused across EM iterations of `balancing_em_iters`.
 */
template <typename MathT>
struct predict_workspace {
  predict_workspace(cuda::stream_ref stream, cuda::mr::device_resource_ref mr)
    : mr(mr), cur_dataset(0, stream, mr), cur_dataset_norm(0, stream, mr), core(stream, mr)
  {
  }

  cuda::mr::device_resource_ref mr;
  rmm::device_uvector<MathT> cur_dataset;
  rmm::device_uvector<MathT> cur_dataset_norm;
  bool packed_norms_ready{false};
  predict_core_workspace<MathT> core;
  std::optional<predict_core_half_workspace> native_half;
};

/**
 * @brief Get the rows [offset, offset + minibatch_size) of the dataset as MathT.
 *
 * @return `dataset + offset * dim` if T == MathT; otherwise `buf`, into which the rows are mapped.
 */
template <typename T, typename MathT, typename IdxT, typename MappingOpT>
auto map_minibatch(const raft::resources& handle,
                   const T* dataset,
                   IdxT offset,
                   IdxT minibatch_size,
                   IdxT dim,
                   MappingOpT mapping_op,
                   MathT* buf) -> const MathT*
{
  if constexpr (std::is_same_v<T, MathT>) {
    return dataset + offset * dim;
  } else if constexpr (std::is_same_v<MathT, float> &&
                       std::is_same_v<MappingOpT,
                                      cuvs::spatial::knn::detail::utils::mapping<float>> &&
                       (std::is_same_v<T, half> || std::is_same_v<T, int8_t> ||
                        std::is_same_v<T, uint8_t>)) {
    if (!raft::resource::get_dry_run_flag(handle)) {
      auto stream        = raft::resource::get_cuda_stream(handle);
      const int64_t n_el = static_cast<int64_t>(minibatch_size) * static_cast<int64_t>(dim);
      if constexpr (std::is_same_v<T, half>) {
        launch_cast_f16_to_f32(dataset + offset * dim, buf, n_el, stream.get());
      } else if constexpr (std::is_same_v<T, int8_t>) {
        launch_cast_i8_to_f32(dataset + offset * dim, buf, n_el, stream.get());
      } else {
        launch_cast_u8_to_f32(dataset + offset * dim, buf, n_el, stream.get());
      }
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    return buf;
  } else {
    return buf;
  }
}

/** Computes the row norms of a minibatch (already in MathT) as needed by `predict_core`. */
template <typename MathT, typename IdxT, typename MappingOpT>
void compute_minibatch_norm(const raft::resources& handle,
                            cuvs::distance::DistanceType metric,
                            MathT* minibatch_norm,
                            const MathT* minibatch,
                            IdxT dim,
                            IdxT minibatch_size,
                            MappingOpT mapping_op,
                            cuda::mr::device_resource_ref mr)
{
  if (metric == cuvs::distance::DistanceType::CosineExpanded) {
    compute_norm(
      handle, minibatch_norm, minibatch, dim, minibatch_size, mapping_op, raft::sqrt_op{}, mr);
  } else {
    compute_norm(
      handle, minibatch_norm, minibatch, dim, minibatch_size, mapping_op, raft::identity_op{}, mr);
  }
}

/**
 * @brief Predict labels for the dataset, reusing caller-provided scratch buffers across calls.
 */
template <typename T, typename MathT, typename IdxT, typename LabelT, typename MappingOpT>
void predict_with_workspace(const raft::resources& handle,
                            const cuvs::cluster::kmeans::balanced_params& params,
                            const MathT* centers,
                            IdxT n_clusters,
                            IdxT dim,
                            const T* dataset,
                            IdxT n_rows,
                            LabelT* labels,
                            MappingOpT mapping_op,
                            const MathT* dataset_norm,
                            IdxT max_minibatch_size,
                            predict_workspace<MathT>& ws)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "predict(%zu, %u)", static_cast<size_t>(n_rows), n_clusters);
  IdxT transformed_dim = centers_dim<T>(dim, params.is_packed_binary);
  if (n_rows == 0) { return; }
  if constexpr (!std::is_same_v<T, MathT>) {
    ws.cur_dataset.resize(
      static_cast<std::size_t>(max_minibatch_size) * static_cast<std::size_t>(transformed_dim),
      stream);
  }
  constexpr bool native_half = std::is_same_v<T, half> && std::is_same_v<MathT, float>;
  // Packed binary rows decode to +/-1, so every row norm is the decoded dimension: filled once.
  const bool packed_norms =
    dataset_norm == nullptr && params.is_packed_binary && metric_uses_dataset_norm(params.metric);
  if (packed_norms || native_half) {
    if (ws.cur_dataset_norm.size() < static_cast<std::size_t>(max_minibatch_size)) {
      ws.cur_dataset_norm.resize(max_minibatch_size, stream);
      ws.packed_norms_ready = false;
    }
  }
  if (packed_norms && !ws.packed_norms_ready) {
    if constexpr (std::is_same_v<MathT, float>) {
      if (!raft::resource::get_dry_run_flag(handle)) {
        fill_value_f32(ws.cur_dataset_norm.data(),
                       static_cast<float>(transformed_dim),
                       static_cast<std::size_t>(max_minibatch_size),
                       stream.get());
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      }
    } else {
    }
    ws.packed_norms_ready = true;
  }
  if constexpr (native_half) {
    const auto native_centers_size =
      static_cast<std::size_t>(n_clusters) * static_cast<std::size_t>(dim);
    if (!ws.native_half.has_value() || ws.native_half->centers.size() != native_centers_size ||
        ws.native_half->centers_norm.size() != static_cast<std::size_t>(n_clusters) ||
        ws.native_half->distances.size() < static_cast<std::size_t>(max_minibatch_size)) {
      ws.native_half.emplace(native_centers_size, n_clusters, max_minibatch_size, stream, ws.mr);
    }
    // The converted centers are only valid for the minibatches of this call.
    ws.native_half->centers_ready = false;
  }
  auto cur_dataset_ptr = ws.cur_dataset.data();

  for (IdxT offset = 0; offset < n_rows; offset += max_minibatch_size) {
    IdxT minibatch_size = std::min<IdxT>(max_minibatch_size, n_rows - offset);

    if constexpr (native_half) {
      if (predict_core_half<IdxT, LabelT>(handle,
                                          params,
                                          centers,
                                          n_clusters,
                                          dim,
                                          dataset + static_cast<std::size_t>(offset) * dim,
                                          minibatch_size,
                                          labels + offset,
                                          ws.cur_dataset_norm.data(),
                                          *ws.native_half)) {
        continue;
      }
    }
    if constexpr (std::is_same_v<T, MathT>) {
      cur_dataset_ptr = const_cast<MathT*>(dataset + offset * dim);
    } else if (params.is_packed_binary) {
      if constexpr (std::is_same_v<T, uint8_t>) {
        if constexpr (std::is_same_v<MathT, float>) {
          if (!raft::resource::get_dry_run_flag(handle)) {
            launch_bitwise_decode_u8_to_f32(
              dataset + offset * dim,
              cur_dataset_ptr,
              static_cast<int64_t>(minibatch_size) * static_cast<int64_t>(transformed_dim),
              stream.get());
            RAFT_CUDA_TRY(cudaPeekAtLastError());
          }
        } else {
        }
      }
    } else {
      map_minibatch(handle, dataset, offset, minibatch_size, dim, mapping_op, cur_dataset_ptr);
    }

    const MathT* dataset_norm_ptr = dataset_norm != nullptr ? dataset_norm + offset
                                    : packed_norms          ? ws.cur_dataset_norm.data()
                                                            : nullptr;
    predict_core(handle,
                 params,
                 centers,
                 n_clusters,
                 transformed_dim,
                 cur_dataset_ptr,
                 dataset_norm_ptr,
                 minibatch_size,
                 labels + offset,
                 ws.core);
  }
}

/**
 * @brief Predict labels for the dataset.
 *
 * @tparam T element type
 * @tparam MathT type of the centroids and mapped data
 * @tparam IdxT index type
 * @tparam LabelT label type
 * @tparam MappingOpT type of the mapping operation
 *
 * @param[in] handle The raft handle
 * @param[in] params Structure containing the hyper-parameters
 * @param[in] centers Pointer to the row-major matrix of cluster centers [n_clusters, dim]
 * @param[in] n_clusters Number of clusters/centers
 * @param[in] dim Dimensionality of the data
 * @param[in] dataset Pointer to the data [n_rows, dim]
 * @param[in] n_rows Number samples in the `dataset`
 * @param[out] labels Output predictions [n_rows]
 * @param[in] mapping_op Mapping operation from T to MathT
 * @param[inout] mr (optional) memory resource to use for temporary allocations
 * @param[in] dataset_norm (optional) Pre-computed norms of each row in the dataset [n_rows]
 */
template <typename T, typename MathT, typename IdxT, typename LabelT, typename MappingOpT>
void predict(const raft::resources& handle,
             const cuvs::cluster::kmeans::balanced_params& params,
             const MathT* centers,
             IdxT n_clusters,
             IdxT dim,
             const T* dataset,
             IdxT n_rows,
             LabelT* labels,
             MappingOpT mapping_op,
             std::optional<cuda::mr::device_resource_ref> mr = std::nullopt,
             const MathT* dataset_norm                       = nullptr)
{
  if (n_rows == 0) { return; }
  auto mem_res                  = mr.value_or(raft::resource::get_workspace_resource_ref(handle));
  IdxT transformed_dim          = centers_dim<T>(dim, params.is_packed_binary);
  const IdxT max_minibatch_size = std::get<0>(calc_minibatch_size<MathT>(
    handle, n_clusters, n_rows, transformed_dim, params.metric, !std::is_same_v<T, MathT>));
  predict_workspace<MathT> ws(raft::resource::get_cuda_stream(handle), mem_res);
  predict_with_workspace(handle,
                         params,
                         centers,
                         n_clusters,
                         dim,
                         dataset,
                         n_rows,
                         labels,
                         mapping_op,
                         dataset_norm,
                         max_minibatch_size,
                         ws);
}

/**
 * @brief Returns the pseudo-random prime offset for `balancing_step`, skipping primes that divide
 * `n_rows`.
 */
template <typename IdxT>
auto donor_seed(uint32_t balancing_step, IdxT n_rows) -> IdxT
{
  constexpr static std::array kPrimes{29,   71,   113,  173,  229,  281,  349,  409,  463,  541,
                                      601,  659,  733,  809,  863,  941,  1013, 1069, 1151, 1223,
                                      1291, 1373, 1451, 1511, 1583, 1657, 1733, 1811, 1889, 1987,
                                      2053, 2129, 2213, 2287, 2357, 2423, 2531, 2617, 2687, 2741};
  IdxT ofst;
  size_t i_primes = balancing_step;
  do {
    ofst = kPrimes[i_primes++ % kPrimes.size()];
  } while (n_rows % ofst == 0);
  return ofst;
}

/**
 * @brief Smallest stride >= max(n_clusters, 1) coprime with `n_rows` for Random donor selection.
 */
template <typename IdxT>
auto adjust_centers_stride(IdxT n_clusters, IdxT n_rows) -> IdxT
{
  auto stride = std::max<IdxT>(n_clusters, 1);
  while (std::gcd(static_cast<uint64_t>(stride), static_cast<uint64_t>(n_rows)) != 1) {
    ++stride;
  }
  return stride;
}

template <typename CounterT>
auto adjust_centers_pure_cuda_size_sorted(int data_kind,
                                          const raft::resources& handle,
                                          float* centers,
                                          int64_t n_clusters,
                                          int64_t dim,
                                          const void* dataset,
                                          int64_t n_rows,
                                          const uint32_t* labels,
                                          const CounterT* cluster_sizes,
                                          float balance_lower_tolerance,
                                          float balance_upper_tolerance,
                                          float centroid_offset,
                                          uint32_t balancing_step,
                                          rmm::device_uvector<int64_t>& workspace) -> bool
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "adjust_centers(%zu, %u)", static_cast<size_t>(n_rows), static_cast<unsigned>(n_clusters));
  if (n_clusters == 0) { return false; }
  auto stream = raft::resource::get_cuda_stream(handle);

  const float average         = static_cast<float>(n_rows) / static_cast<float>(n_clusters);
  const float lower_threshold = average * balance_lower_tolerance;
  const float upper_threshold = average * balance_upper_tolerance;
  std::vector<CounterT> host_cluster_sizes(n_clusters);
  raft::update_host(host_cluster_sizes.data(), cluster_sizes, n_clusters, stream);
  raft::resource::sync_stream(handle, stream);

  std::vector<std::pair<CounterT, int64_t>> sorted_clusters;
  sorted_clusters.reserve(n_clusters);
  for (int64_t cluster = 0; cluster < n_clusters; ++cluster) {
    sorted_clusters.emplace_back(host_cluster_sizes[cluster], cluster);
  }
  std::sort(sorted_clusters.begin(), sorted_clusters.end());

  std::vector<int64_t> host_receiver_clusters;
  std::vector<int64_t> host_donor_clusters;
  host_receiver_clusters.reserve(n_clusters / 2);
  host_donor_clusters.reserve(n_clusters / 2);
  for (int64_t pair_id = 0; pair_id < n_clusters / 2; ++pair_id) {
    auto const& [small_size, small_cluster] = sorted_clusters[pair_id];
    auto const& [large_size, large_cluster] = sorted_clusters[n_clusters - 1 - pair_id];
    if (small_cluster == large_cluster) { break; }
    if (large_size == 0) { break; }
    if (static_cast<float>(small_size) >= lower_threshold &&
        static_cast<float>(large_size) <= upper_threshold) {
      break;
    }
    host_receiver_clusters.push_back(small_cluster);
    host_donor_clusters.push_back(large_cluster);
  }
  const int64_t n_pairs = static_cast<int64_t>(host_receiver_clusters.size());
  if (n_pairs == 0) { return false; }

  const int64_t ofst = donor_seed(balancing_step, n_rows);

  // [update_count, receiver_clusters[n_pairs], donor_clusters[n_pairs]]
  const auto workspace_size = 1 + 2 * static_cast<std::size_t>(n_pairs);
  if (workspace.size() < workspace_size) { workspace.resize(workspace_size, stream); }
  int64_t* update_count      = workspace.data();
  int64_t* receiver_clusters = update_count + 1;
  int64_t* donor_clusters    = receiver_clusters + n_pairs;
  RAFT_CUDA_TRY(cudaMemsetAsync(update_count, 0, sizeof(int64_t), stream.get()));
  raft::update_device(receiver_clusters, host_receiver_clusters.data(), n_pairs, stream);
  raft::update_device(donor_clusters, host_donor_clusters.data(), n_pairs, stream);
  launch_adjust_centers_paired_f32(data_kind,
                                   centers,
                                   n_pairs,
                                   dim,
                                   dataset,
                                   n_rows,
                                   labels,
                                   receiver_clusters,
                                   donor_clusters,
                                   centroid_offset,
                                   ofst,
                                   update_count,
                                   stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  int64_t n_updates = 0;
  raft::update_host(&n_updates, update_count, 1, stream);
  raft::resource::sync_stream(handle, stream);
  RAFT_EXPECTS(n_updates == n_pairs, "Balanced k-means failed to update all adjusted centers");
  return n_updates > 0;
}

template <typename CounterT>
void adjust_centers_pure_cuda_random(int data_kind,
                                     const raft::resources& handle,
                                     float* centers,
                                     int64_t n_clusters,
                                     int64_t dim,
                                     const void* dataset,
                                     int64_t n_rows,
                                     const uint32_t* labels,
                                     const CounterT* cluster_sizes,
                                     float balance_lower_tolerance,
                                     float centroid_offset,
                                     uint32_t balancing_step,
                                     int64_t stride,
                                     int64_t* update_count)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "adjust_centers_random(%zu, %u)",
    static_cast<size_t>(n_rows),
    static_cast<unsigned>(n_clusters));
  if (n_clusters < 2 || n_rows == 0) { return; }
  auto stream                 = raft::resource::get_cuda_stream(handle);
  const float average         = static_cast<float>(n_rows) / static_cast<float>(n_clusters);
  const float lower_threshold = average * balance_lower_tolerance;
  const int64_t ofst          = donor_seed(balancing_step, n_rows);
  launch_adjust_centers_random_donor_f32(data_kind,
                                         centers,
                                         n_clusters,
                                         dim,
                                         dataset,
                                         n_rows,
                                         labels,
                                         cluster_sizes,
                                         sizeof(CounterT) == 8,
                                         lower_threshold,
                                         n_rows / n_clusters,
                                         centroid_offset,
                                         ofst,
                                         stride,
                                         update_count,
                                         stream.get());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <int DataKind, typename CounterT>
bool adjust_centers_pure_cuda(const raft::resources& handle,
                              float* centers,
                              int64_t n_clusters,
                              int64_t dim,
                              const void* dataset,
                              int64_t n_rows,
                              const uint32_t* labels,
                              const CounterT* cluster_sizes,
                              float balance_lower_tolerance,
                              float balance_upper_tolerance,
                              float centroid_offset,
                              cuvs::cluster::kmeans::balanced_donor_selection donor,
                              uint32_t balancing_step,
                              cuda::mr::device_resource_ref mr)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  if (donor == cuvs::cluster::kmeans::balanced_donor_selection::SizeSorted) {
    rmm::device_uvector<int64_t> ws(0, stream, mr);
    return adjust_centers_pure_cuda_size_sorted(DataKind,
                                                handle,
                                                centers,
                                                n_clusters,
                                                dim,
                                                dataset,
                                                n_rows,
                                                labels,
                                                cluster_sizes,
                                                balance_lower_tolerance,
                                                balance_upper_tolerance,
                                                centroid_offset,
                                                balancing_step,
                                                ws);
  }
  int64_t zero = 0;
  rmm::device_scalar<int64_t> update_count(zero, stream, mr);
  adjust_centers_pure_cuda_random(DataKind,
                                  handle,
                                  centers,
                                  n_clusters,
                                  dim,
                                  dataset,
                                  n_rows,
                                  labels,
                                  cluster_sizes,
                                  balance_lower_tolerance,
                                  centroid_offset,
                                  balancing_step,
                                  adjust_centers_stride(n_clusters, n_rows),
                                  update_count.data());
  int64_t h_updates = 0;
  raft::update_host(&h_updates, update_count.data(), 1, stream);
  raft::resource::sync_stream(handle, stream);
  return h_updates > 0;
}

/**
 * @brief Expectation-maximization-balancing combined in an iterative process.
 *
 * Note, the `cluster_centers` is assumed to be already initialized here.
 * Thus, this function can be used for fine-tuning existing clusters;
 * to train from scratch, use `build_clusters` function below.
 *
 * @tparam T      element type
 * @tparam MathT  type of the centroids and mapped data
 * @tparam IdxT   index type
 * @tparam LabelT label type
 * @tparam CounterT counter type supported by CUDA's native atomicAdd
 * @tparam MappingOpT type of the mapping operation
 *
 * @param[in] handle The raft handle
 * @param[in] params Structure containing the hyper-parameters
 * @param[in] n_iters Requested number of iterations (can differ from params.n_iter!)
 * @param[in] dim Dimensionality of the dataset
 * @param[in] dataset Pointer to a managed row-major array [n_rows, dim]
 * @param[in] dataset_norm Pointer to the precomputed norm (for L2 metrics only) [n_rows]
 * @param[in] n_rows Number of rows in the dataset
 * @param[in] n_cluster Requested number of clusters
 * @param[inout] cluster_centers Pointer to a managed row-major array [n_clusters, dim]
 * @param[out] cluster_labels Pointer to a managed row-major array [n_rows]
 * @param[out] cluster_sizes Pointer to a managed row-major array [n_clusters]
 * @param[in] balancing_pullback
 *   if the cluster centers are rebalanced on this number of iterations,
 *   one extra iteration is performed (this could happen several times) (default should be `2`).
 *   In other words, the first and then every `ballancing_pullback`-th rebalancing operation adds
 *   one more iteration to the main cycle.
 * @param[in] balance_lower_tolerance
 *   Small clusters are rebalanced when their paired small cluster is smaller than
 *   `avg_size * balance_lower_tolerance`.
 * @param[in] balance_upper_tolerance
 *   If the paired large cluster is larger than `avg_size * balance_upper_tolerance`, the small
 *   cluster is rebalanced towards it.
 * @param[in] mapping_op Mapping operation from T to MathT
 * @param[inout] device_memory
 *   A memory resource for device allocations (makes sense to provide a memory pool here)
 */
template <typename MathT, typename IdxT>
void normalize_centers(const raft::resources& handle,
                       MathT* cluster_centers,
                       IdxT n_clusters,
                       IdxT transformed_dim)
{
  if constexpr (std::is_same_v<MathT, float>) {
    if (raft::resource::get_dry_run_flag(handle)) { return; }
    row_l2_normalize_f32(cluster_centers,
                         static_cast<int64_t>(n_clusters),
                         static_cast<int64_t>(transformed_dim),
                         1e-8f,
                         raft::resource::get_cuda_stream(handle).get());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  } else {
  }
}

template <typename LabelT, typename IdxT>
void init_modulo_labels(const raft::resources& handle,
                        LabelT* cluster_labels,
                        IdxT n_rows,
                        IdxT n_clusters)
{
  if constexpr (std::is_same_v<LabelT, uint32_t>) {
    if (!raft::resource::get_dry_run_flag(handle)) {
      launch_init_modulo_labels_u32(cluster_labels,
                                    static_cast<int64_t>(n_rows),
                                    static_cast<int64_t>(n_clusters),
                                    raft::resource::get_cuda_stream(handle).get());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  } else {
  }
}

template <typename IdxT, typename LabelT>
void group_row_ids_by_label(const raft::resources& handle,
                            const LabelT* labels,
                            IdxT* grouped_ids,
                            IdxT n_rows,
                            IdxT n_mesoclusters,
                            cuda::mr::device_resource_ref device_memory)
{
  auto stream   = raft::resource::get_cuda_stream(handle);
  auto large_ws = raft::resource::get_large_workspace_resource_ref(handle);
  rmm::device_uvector<IdxT> row_ids(n_rows, stream, large_ws);
  rmm::device_uvector<LabelT> sorted_labels(n_rows, stream, large_ws);
  const int end_bit =
    std::max(1, static_cast<int>(std::bit_width(static_cast<uint64_t>(n_mesoclusters - 1))));
  if constexpr (std::is_same_v<IdxT, int64_t> && std::is_same_v<LabelT, uint32_t>) {
    if (!raft::resource::get_dry_run_flag(handle)) {
      launch_fill_iota_i64(row_ids.data(), n_rows, stream.get());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    const size_t sort_bytes =
      radix_sort_pairs_u32_i64_workspace_bytes(n_rows, end_bit, stream.get());
    rmm::device_uvector<char> sort_ws(sort_bytes, stream, device_memory);
    if (!raft::resource::get_dry_run_flag(handle)) {
      launch_radix_sort_pairs_u32_i64(sort_ws.data(),
                                      sort_bytes,
                                      labels,
                                      sorted_labels.data(),
                                      row_ids.data(),
                                      grouped_ids,
                                      n_rows,
                                      end_bit,
                                      stream.get());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  } else {
  }
}

template <typename MathT, typename IdxT>
void gather_or_fill_norms(const raft::resources& handle,
                          const MathT* dataset_norm_mptr,
                          const IdxT* mc_trainset_ids,
                          MathT* mc_trainset_norm,
                          IdxT k,
                          IdxT transformed_dim,
                          bool is_packed_binary)
{
  if constexpr (std::is_same_v<MathT, float> && std::is_same_v<IdxT, int64_t>) {
    if (raft::resource::get_dry_run_flag(handle)) { return; }
    auto stream = raft::resource::get_cuda_stream(handle).get();
    if (is_packed_binary) {
      fill_value_f32(
        mc_trainset_norm, static_cast<float>(transformed_dim), static_cast<std::size_t>(k), stream);
    } else {
      gather_1d_f32_i64(mc_trainset_norm, dataset_norm_mptr, mc_trainset_ids, k, stream);
    }
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  } else {
  }
}

template <typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
void balancing_em_iters(const raft::resources& handle,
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
                        cuda::mr::device_resource_ref device_memory)
{
  RAFT_EXPECTS(balance_lower_tolerance > MathT{0} && balance_lower_tolerance < MathT{1},
               "Balanced k-means lower balance tolerance must be in the range (0, 1)");
  RAFT_EXPECTS(balance_upper_tolerance > MathT{1},
               "Balanced k-means upper balance tolerance must be greater than 1");
  RAFT_EXPECTS(params.centroid_offset > 0.0f && params.centroid_offset <= 1.0f,
               "Balanced k-means centroid offset must be in the range (0, 1]");

  auto stream          = raft::resource::get_cuda_stream(handle);
  IdxT transformed_dim = centers_dim<T>(dim, params.is_packed_binary);
  // Compute the minibatch size before allocating scratch so it matches what `predict` would pick.
  const IdxT max_minibatch_size =
    n_rows > 0
      ? std::get<0>(calc_minibatch_size<MathT>(
          handle, n_clusters, n_rows, transformed_dim, params.metric, !std::is_same_v<T, MathT>))
      : IdxT{0};
  predict_workspace<MathT> predict_ws(stream, device_memory);
  rmm::device_uvector<char> centers_ws(0, stream, device_memory);
  const bool random_donor =
    params.donor_selection == cuvs::cluster::kmeans::balanced_donor_selection::Random;
  rmm::device_uvector<IdxT> adjust_ws(
    random_donor ? 0 : 1 + 2 * static_cast<std::size_t>(n_clusters / 2), stream, device_memory);

  // With Random donor selection, each balancing step records its update count on the device without
  // synchronizing the stream; outcomes are read back and accounted for only when the loop is about
  // to end, which is the only point where extra iterations can extend `n_iters`.
  const bool random_donor_active = random_donor && n_clusters >= 2 && n_rows > 0;
  const IdxT random_stride =
    random_donor_active ? adjust_centers_stride(n_clusters, n_rows) : IdxT{1};
  rmm::device_uvector<IdxT> update_counts(0, stream, device_memory);
  auto reserve_update_counts = [&](uint32_t n) {
    if (update_counts.size() < static_cast<std::size_t>(n)) {
      const auto old_size = update_counts.size();
      update_counts.resize(n, stream);
      RAFT_CUDA_TRY(cudaMemsetAsync(
        update_counts.data() + old_size, 0, (n - old_size) * sizeof(IdxT), stream.get()));
    }
  };
  if (random_donor_active) { reserve_update_counts(n_iters); }

  // The dataset does not change across iterations. When no norms were supplied and the 1-NN
  // backend requires native FP32 dataset norms (and the dataset fits in one minibatch), compute
  // them once here instead of recomputing them on every EM iteration.
  rmm::device_uvector<MathT> dataset_norm_buf(0, stream, device_memory);
  if constexpr (!(std::is_same_v<T, half> && std::is_same_v<MathT, float>)) {
    if (dataset_norm == nullptr && !params.is_packed_binary &&
        metric_uses_dataset_norm(params.metric) && n_rows > 0 && n_rows <= max_minibatch_size) {
      if constexpr (!std::is_same_v<T, MathT>) {
        predict_ws.cur_dataset.resize(
          static_cast<std::size_t>(max_minibatch_size) * static_cast<std::size_t>(transformed_dim),
          stream);
      }
      const MathT* probe_x = [&]() -> const MathT* {
        if constexpr (std::is_same_v<T, MathT>) {
          return dataset;
        } else {
          return predict_ws.cur_dataset.data();
        }
      }();
      const auto plan = probe_kmeans_top_1_nn(handle,
                                              probe_x,
                                              cluster_centers,
                                              n_rows,
                                              n_clusters,
                                              transformed_dim,
                                              params.metric,
                                              0,
                                              0,
                                              cuvs::distance::detail::Top1nnBackend::Auto);
      if (plan.available && plan.norm_policy == cuvs::distance::detail::Top1nnNormPolicy::Native) {
        const MathT* mapped_dataset = map_minibatch(
          handle, dataset, IdxT{0}, n_rows, dim, mapping_op, predict_ws.cur_dataset.data());
        dataset_norm_buf.resize(n_rows, stream);
        compute_minibatch_norm(handle,
                               params.metric,
                               dataset_norm_buf.data(),
                               mapped_dataset,
                               dim,
                               n_rows,
                               mapping_op,
                               device_memory);
        dataset_norm = dataset_norm_buf.data();
      }
    }
  }

  uint32_t balancing_counter = balancing_pullback;
  uint32_t n_accounted_iters = 1;  // Random donor: iterations whose balancing step is accounted for
  for (uint32_t iter = 0; iter < n_iters; iter++) {
    // Balancing step - move the centers around to equalize cluster sizes
    // (but not on the first iteration)
    bool did_adjust = false;
    if (iter > 0) {
      if constexpr (std::is_same_v<MathT, float> && std::is_same_v<IdxT, int64_t> &&
                    std::is_same_v<LabelT, uint32_t> &&
                    std::is_same_v<MappingOpT, cuvs::spatial::knn::detail::utils::mapping<float>> &&
                    (std::is_same_v<T, float> || std::is_same_v<T, half> ||
                     std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>)) {
        constexpr int kDenseKind = std::is_same_v<T, float>    ? 0
                                   : std::is_same_v<T, half>   ? 2
                                   : std::is_same_v<T, int8_t> ? 3
                                                               : 4;
        const int data_kind      = params.is_packed_binary ? 5 : kDenseKind;
        if (random_donor) {
          if (random_donor_active) {
            adjust_centers_pure_cuda_random(data_kind,
                                            handle,
                                            cluster_centers,
                                            n_clusters,
                                            transformed_dim,
                                            dataset,
                                            n_rows,
                                            cluster_labels,
                                            cluster_sizes,
                                            balance_lower_tolerance,
                                            static_cast<float>(params.centroid_offset),
                                            iter,
                                            random_stride,
                                            update_counts.data() + iter);
          }
        } else {
          did_adjust =
            adjust_centers_pure_cuda_size_sorted(data_kind,
                                                 handle,
                                                 cluster_centers,
                                                 n_clusters,
                                                 transformed_dim,
                                                 dataset,
                                                 n_rows,
                                                 cluster_labels,
                                                 cluster_sizes,
                                                 balance_lower_tolerance,
                                                 balance_upper_tolerance,
                                                 static_cast<float>(params.centroid_offset),
                                                 iter,
                                                 adjust_ws);
        }
      } else {
      }
    }
    if (did_adjust) {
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
        normalize_centers<MathT, IdxT>(handle, cluster_centers, n_clusters, transformed_dim);
        break;
      }
      default: break;
    }
    // E: Expectation step - predict labels
    predict_with_workspace(handle,
                           params,
                           cluster_centers,
                           n_clusters,
                           dim,
                           dataset,
                           n_rows,
                           cluster_labels,
                           mapping_op,
                           dataset_norm,
                           max_minibatch_size,
                           predict_ws);
    // M: Maximization step - calculate optimal cluster centers
    calc_centers_and_sizes(handle,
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
                           device_memory,
                           centers_ws);

    // Random donor: before the loop ends, account for the pending balancing steps in order.
    if (random_donor_active && iter + 1 == n_iters && n_accounted_iters < n_iters) {
      const uint32_t n_pending = n_iters - n_accounted_iters;
      std::vector<IdxT> host_counts(n_pending);
      raft::update_host(
        host_counts.data(), update_counts.data() + n_accounted_iters, n_pending, stream);
      raft::resource::sync_stream(handle, stream);
      n_accounted_iters = n_iters;
      for (uint32_t k = 0; k < n_pending; k++) {
        if (host_counts[k] > 0 && balancing_counter++ >= balancing_pullback) {
          balancing_counter -= balancing_pullback;
          n_iters++;
        }
      }
      if (n_iters > n_accounted_iters) { reserve_update_counts(n_iters); }
    }
  }
}

/** Randomly initialize cluster centers and then call `balancing_em_iters`. */
template <typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
void build_clusters(const raft::resources& handle,
                    const cuvs::cluster::kmeans::balanced_params& params,
                    IdxT dim,
                    const T* dataset,
                    IdxT n_rows,
                    IdxT n_clusters,
                    MathT* cluster_centers,
                    LabelT* cluster_labels,
                    CounterT* cluster_sizes,
                    MappingOpT mapping_op,
                    cuda::mr::device_resource_ref device_memory,
                    const MathT* dataset_norm = nullptr)
{
  // "randomly" initialize labels
  init_modulo_labels<LabelT, IdxT>(handle, cluster_labels, n_rows, n_clusters);

  // update centers to match the initialized labels.
  calc_centers_and_sizes(handle,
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

  // run EM
  balancing_em_iters(handle,
                     params,
                     params.n_iters,
                     dim,
                     dataset,
                     dataset_norm,
                     n_rows,
                     n_clusters,
                     cluster_centers,
                     cluster_labels,
                     cluster_sizes,
                     2,
                     static_cast<MathT>(params.balance_lower_tolerance),
                     static_cast<MathT>(params.balance_upper_tolerance),
                     mapping_op,
                     device_memory);
}

/** Calculate how many fine clusters should belong to each mesocluster. */
template <typename IdxT, typename CounterT>
inline auto arrange_fine_clusters(IdxT n_clusters,
                                  IdxT n_mesoclusters,
                                  IdxT n_rows,
                                  const CounterT* mesocluster_sizes)
{
  std::vector<IdxT> fine_clusters_nums(n_mesoclusters);
  std::vector<IdxT> fine_clusters_csum(n_mesoclusters + 1);
  fine_clusters_csum[0] = 0;

  IdxT n_lists_rem       = n_clusters;
  IdxT n_nonempty_ms_rem = 0;
  for (IdxT i = 0; i < n_mesoclusters; i++) {
    n_nonempty_ms_rem += mesocluster_sizes[i] > CounterT{0} ? 1 : 0;
  }
  IdxT n_rows_rem               = n_rows;
  CounterT mesocluster_size_sum = 0;
  CounterT mesocluster_size_max = 0;
  IdxT fine_clusters_nums_max   = 0;
  for (IdxT i = 0; i < n_mesoclusters; i++) {
    if (i < n_mesoclusters - 1) {
      // Although the algorithm is meant to produce balanced clusters, when something
      // goes wrong, we may get empty clusters (e.g. during development/debugging).
      // The code below ensures a proportional arrangement of fine cluster numbers
      // per mesocluster, even if some clusters are empty.
      if (mesocluster_sizes[i] == 0) {
        fine_clusters_nums[i] = 0;
      } else {
        n_nonempty_ms_rem--;
        auto s = static_cast<IdxT>(
          static_cast<double>(n_lists_rem * mesocluster_sizes[i]) / n_rows_rem + .5);
        s                     = std::min<IdxT>(s, n_lists_rem - n_nonempty_ms_rem);
        fine_clusters_nums[i] = std::max(s, IdxT{1});
      }
    } else {
      fine_clusters_nums[i] = n_lists_rem;
    }
    n_lists_rem -= fine_clusters_nums[i];
    n_rows_rem -= mesocluster_sizes[i];
    mesocluster_size_max = std::max(mesocluster_size_max, mesocluster_sizes[i]);
    mesocluster_size_sum += mesocluster_sizes[i];
    fine_clusters_nums_max    = std::max(fine_clusters_nums_max, fine_clusters_nums[i]);
    fine_clusters_csum[i + 1] = fine_clusters_csum[i] + fine_clusters_nums[i];
  }

  RAFT_EXPECTS(static_cast<IdxT>(mesocluster_size_sum) == n_rows,
               "mesocluster sizes do not add up (%zu) to the total trainset size (%zu)",
               static_cast<size_t>(mesocluster_size_sum),
               static_cast<size_t>(n_rows));
  RAFT_EXPECTS(fine_clusters_csum[n_mesoclusters] == n_clusters,
               "fine cluster numbers do not add up (%zu) to the total number of clusters (%zu)",
               static_cast<size_t>(fine_clusters_csum[n_mesoclusters]),
               static_cast<size_t>(n_clusters));

  return std::make_tuple(static_cast<IdxT>(mesocluster_size_max),
                         fine_clusters_nums_max,
                         std::move(fine_clusters_nums),
                         std::move(fine_clusters_csum));
}

/**
 *  Given the (coarse) mesoclusters and the distribution of fine clusters within them,
 *  build the fine clusters.
 *
 *  The row ids are first grouped by mesocluster on the device (a stable sort by label), so that
 *  each mesocluster's rows are a contiguous range in row order. Then, one mesocluster at a time:
 *   1. Copy mesocluster data into a separate buffer
 *   2. Predict fine cluster
 *   3. Refine the fine cluster centers
 *
 *  As a result, the fine clusters are what is returned by `build_hierarchical`;
 *  this function returns the total number of fine clusters, which can be checked to be
 *  the same as the requested number of clusters.
 *
 *  Note: this function uses at most `mesocluster_size_max` points per mesocluster for training;
 *  if one of the clusters is larger than that (as given by `mesocluster_sizes`), the extra data
 *  is ignored.
 *
 *  `labels` is a device pointer [n_rows]; `mesocluster_sizes`, `fine_clusters_nums` and
 *  `fine_clusters_csum` are host pointers [n_mesoclusters] (the sizes must count `labels`).
 */
template <typename T,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
auto build_fine_clusters(const raft::resources& handle,
                         const cuvs::cluster::kmeans::balanced_params& params,
                         IdxT dim,
                         const T* dataset_mptr,
                         const MathT* dataset_norm_mptr,
                         const LabelT* labels,
                         IdxT n_rows,
                         const IdxT* fine_clusters_nums,
                         const IdxT* fine_clusters_csum,
                         const CounterT* mesocluster_sizes,
                         IdxT n_mesoclusters,
                         IdxT mesocluster_size_max,
                         IdxT fine_clusters_nums_max,
                         MathT* cluster_centers,
                         MappingOpT mapping_op,
                         cuda::mr::device_resource_ref device_memory) -> IdxT
{
  auto stream          = raft::resource::get_cuda_stream(handle);
  IdxT transformed_dim = centers_dim<T>(dim, params.is_packed_binary);
  // for small cluster counts the maximum mesocluster size is proportional to the number of rows, so
  // we use large workspace
  auto large_ws = raft::resource::get_large_workspace_resource_ref(handle);

  // Row ids grouped by mesocluster, in row order within each, so that each mesocluster's training
  // rows are a contiguous range (the first `mesocluster_size_max` of them, as before)
  rmm::device_uvector<IdxT> grouped_ids(n_rows, stream, large_ws);
  group_row_ids_by_label<IdxT, LabelT>(
    handle, labels, grouped_ids.data(), n_rows, n_mesoclusters, device_memory);

  rmm::device_uvector<T> mc_trainset_buf(mesocluster_size_max * dim, stream, large_ws);
  rmm::device_uvector<MathT> mc_trainset_norm_buf(mesocluster_size_max, stream, device_memory);
  auto mc_trainset      = mc_trainset_buf.data();
  auto mc_trainset_norm = mc_trainset_norm_buf.data();

  // label (cluster ID) of each vector
  rmm::device_uvector<LabelT> mc_trainset_labels(mesocluster_size_max, stream, device_memory);

  rmm::device_uvector<MathT> mc_trainset_ccenters(
    fine_clusters_nums_max * transformed_dim, stream, device_memory);
  // number of vectors in each cluster
  rmm::device_uvector<CounterT> mc_trainset_csizes_tmp(
    fine_clusters_nums_max, stream, device_memory);

  // Training clusters in each meso-cluster
  IdxT n_clusters_done = 0;
  IdxT mc_offset       = 0;
  for (IdxT i = 0; i < n_mesoclusters; i++) {
    const auto mc_size          = static_cast<IdxT>(mesocluster_sizes[i]);
    const IdxT k                = std::min(mc_size, mesocluster_size_max);
    const IdxT* mc_trainset_ids = grouped_ids.data() + mc_offset;
    mc_offset += mc_size;
    if (k == 0) {
      RAFT_LOG_DEBUG("Empty cluster %d", i);
      RAFT_EXPECTS(fine_clusters_nums[i] == 0,
                   "Number of fine clusters must be zero for the empty mesocluster (got %d)",
                   static_cast<int>(fine_clusters_nums[i]));
      continue;
    } else {
      RAFT_EXPECTS(fine_clusters_nums[i] > 0,
                   "Number of fine clusters must be non-zero for a non-empty mesocluster");
    }

    if constexpr (cuvs::core::detail::is_precompiled_row_copy_type_v<T> &&
                  std::is_same_v<IdxT, int64_t>) {
      cuvs::core::detail::gather_rows_device(
        handle,
        raft::make_device_matrix_view<const T, int64_t>(dataset_mptr, n_rows, dim),
        raft::make_device_vector_view<const int64_t, int64_t>(mc_trainset_ids, k),
        raft::make_device_matrix_view<T, int64_t>(mc_trainset, k, dim));
    } else {
    }
    if (params.metric == cuvs::distance::DistanceType::L2Expanded ||
        params.metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
        params.metric == cuvs::distance::DistanceType::CosineExpanded) {
      gather_or_fill_norms<MathT, IdxT>(handle,
                                        dataset_norm_mptr,
                                        mc_trainset_ids,
                                        mc_trainset_norm,
                                        k,
                                        transformed_dim,
                                        params.is_packed_binary);
    }

    build_clusters(handle,
                   params,
                   dim,
                   mc_trainset,
                   k,
                   fine_clusters_nums[i],
                   mc_trainset_ccenters.data(),
                   mc_trainset_labels.data(),
                   mc_trainset_csizes_tmp.data(),
                   mapping_op,
                   device_memory,
                   mc_trainset_norm);
    raft::copy(
      handle,
      raft::make_device_vector_view(cluster_centers + (transformed_dim * fine_clusters_csum[i]),
                                    fine_clusters_nums[i] * transformed_dim),
      raft::make_device_vector_view<const MathT>(mc_trainset_ccenters.data(),
                                                 fine_clusters_nums[i] * transformed_dim));
    n_clusters_done += fine_clusters_nums[i];
  }
  return n_clusters_done;
}

/**
 * @brief Hierarchical balanced k-means
 *
 * @tparam T          element type
 * @tparam MathT      type of the centroids and mapped data
 * @tparam IdxT       index type
 * @tparam MappingOpT type of the mapping operation
 *
 * @param[in]  handle          The raft handle.
 * @param[in]  params          Structure containing the hyper-parameters
 * @param[in]  dim             Number of columns in `cluster_centers` and `dataset`
 * @param[in]  dataset         A device pointer to the source dataset [n_rows, dim]
 * @param[in]  n_rows          Number of rows in the input
 * @param[out] cluster_centers A device pointer to the found cluster centers [n_clusters, dim]
 * @param[in]  n_clusters      Requested number of clusters
 * @param[in]  mapping_op      Mapping operation from T to MathT
 * @param[out] inertia         (optional) If non-null, the sum of squared distances of samples to
 *                             their closest cluster center is written here.
 *                             Only supported when T == MathT (float/double).
 */
template <typename T, typename MathT, typename IdxT, typename MappingOpT>
void build_hierarchical(const raft::resources& handle,
                        const cuvs::cluster::kmeans::balanced_params& params,
                        IdxT dim,
                        const T* dataset,
                        IdxT n_rows,
                        MathT* cluster_centers,
                        IdxT n_clusters,
                        MappingOpT mapping_op,
                        MathT* inertia = nullptr)
{
  auto stream          = raft::resource::get_cuda_stream(handle);
  using LabelT         = uint32_t;
  IdxT transformed_dim = centers_dim<T>(dim, params.is_packed_binary);

  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "build_hierarchical(%zu, %u)", static_cast<size_t>(n_rows), n_clusters);

  IdxT n_mesoclusters = std::min(n_clusters, static_cast<IdxT>(std::sqrt(n_clusters) + 0.5));
  RAFT_LOG_DEBUG("build_hierarchical: n_mesoclusters: %u", n_mesoclusters);

  cuda::mr::device_resource_ref device_memory = raft::resource::get_workspace_resource_ref(handle);
  auto [max_minibatch_size, mem_per_row]      = calc_minibatch_size<MathT>(
    handle, n_clusters, n_rows, transformed_dim, params.metric, !std::is_same_v<T, MathT>);

  // Precompute the L2 norm of the dataset if relevant and not yet computed.
  rmm::device_uvector<MathT> dataset_norm_buf(0, stream, device_memory);
  const MathT* dataset_norm = nullptr;
  if ((params.metric == cuvs::distance::DistanceType::L2Expanded ||
       params.metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
       params.metric == cuvs::distance::DistanceType::CosineExpanded) &&
      !params.is_packed_binary) {
    dataset_norm_buf.resize(n_rows, stream);
    for (IdxT offset = 0; offset < n_rows; offset += max_minibatch_size) {
      IdxT minibatch_size = std::min<IdxT>(max_minibatch_size, n_rows - offset);
      if (params.metric == cuvs::distance::DistanceType::CosineExpanded)
        compute_norm(handle,
                     dataset_norm_buf.data() + offset,
                     dataset + offset * dim,
                     dim,
                     minibatch_size,
                     mapping_op,
                     raft::sqrt_op{},
                     device_memory);
      else
        compute_norm(handle,
                     dataset_norm_buf.data() + offset,
                     dataset + offset * dim,
                     dim,
                     minibatch_size,
                     mapping_op,
                     raft::identity_op{},
                     device_memory);
    }
    dataset_norm = dataset_norm_buf.data();
  } else if (params.is_packed_binary &&
             (params.metric == cuvs::distance::DistanceType::L2Expanded ||
              params.metric == cuvs::distance::DistanceType::L2SqrtExpanded)) {
    dataset_norm_buf.resize(n_rows, stream);
    if constexpr (std::is_same_v<MathT, float>) {
      if (!raft::resource::get_dry_run_flag(handle)) {
        fill_value_f32(dataset_norm_buf.data(),
                       static_cast<float>(transformed_dim),
                       static_cast<std::size_t>(n_rows),
                       stream.get());
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      }
    } else {
    }
    dataset_norm = dataset_norm_buf.data();
  }

  /* Temporary workaround to cub::DeviceHistogram not supporting any type that isn't natively
   * supported by atomicAdd: find a supported CounterT based on the IdxT. */
  typedef typename std::conditional_t<sizeof(IdxT) == 8, unsigned long long int, unsigned int>
    CounterT;

  // build coarse clusters (mesoclusters)
  rmm::device_uvector<LabelT> mesocluster_labels_buf(
    n_rows, stream, raft::resource::get_large_workspace_resource_ref(handle));
  rmm::device_uvector<CounterT> mesocluster_sizes_buf(n_mesoclusters, stream, device_memory);
  {
    rmm::device_uvector<MathT> mesocluster_centers_buf(
      n_mesoclusters * transformed_dim, stream, device_memory);
    build_clusters(handle,
                   params,
                   dim,
                   dataset,
                   n_rows,
                   n_mesoclusters,
                   mesocluster_centers_buf.data(),
                   mesocluster_labels_buf.data(),
                   mesocluster_sizes_buf.data(),
                   mapping_op,
                   device_memory,
                   dataset_norm);
  }

  std::vector<CounterT> mesocluster_sizes_host(n_mesoclusters);
  raft::update_host(
    mesocluster_sizes_host.data(), mesocluster_sizes_buf.data(), n_mesoclusters, stream);
  raft::resource::sync_stream(handle, stream);
  auto mesocluster_sizes  = mesocluster_sizes_host.data();
  auto mesocluster_labels = mesocluster_labels_buf.data();

  // build fine clusters
  auto [mesocluster_size_max, fine_clusters_nums_max, fine_clusters_nums, fine_clusters_csum] =
    arrange_fine_clusters(n_clusters, n_mesoclusters, n_rows, mesocluster_sizes);

  const IdxT mesocluster_size_max_balanced = raft::div_rounding_up_safe<size_t>(
    2lu * size_t(n_rows), std::max<size_t>(size_t(n_mesoclusters), 1lu));
  if (mesocluster_size_max > mesocluster_size_max_balanced) {
    RAFT_LOG_DEBUG(
      "build_hierarchical: built unbalanced mesoclusters (max_mesocluster_size == %u > %u). "
      "At most %u points will be used for training within each mesocluster. "
      "Consider increasing the number of training iterations `n_iters`.",
      mesocluster_size_max,
      mesocluster_size_max_balanced,
      mesocluster_size_max_balanced);
    RAFT_LOG_TRACE_VEC(mesocluster_sizes, n_mesoclusters);
    RAFT_LOG_TRACE_VEC(fine_clusters_nums.data(), n_mesoclusters);
    mesocluster_size_max = mesocluster_size_max_balanced;
  }

  auto n_clusters_done = build_fine_clusters(handle,
                                             params,
                                             dim,
                                             dataset,
                                             dataset_norm,
                                             mesocluster_labels,
                                             n_rows,
                                             fine_clusters_nums.data(),
                                             fine_clusters_csum.data(),
                                             mesocluster_sizes,
                                             n_mesoclusters,
                                             mesocluster_size_max,
                                             fine_clusters_nums_max,
                                             cluster_centers,
                                             mapping_op,
                                             device_memory);
  RAFT_EXPECTS(n_clusters_done == n_clusters, "Didn't process all clusters.");

  rmm::device_uvector<CounterT> cluster_sizes(n_clusters, stream, device_memory);
  rmm::device_uvector<LabelT> labels(n_rows, stream, device_memory);

  // Fine-tuning k-means for all clusters
  //
  // (*) Since the likely cluster centroids have been calculated hierarchically already, the number
  // of iterations for fine-tuning kmeans for whole clusters should be reduced. However, there is a
  // possibility that the clusters could be unbalanced here, in which case the actual number of
  // iterations would be increased.
  //
  uint32_t n_iters            = std::max<uint32_t>(params.n_iters / 10, 2);
  const float relaxing_factor = 1.0f;
  MathT balance_lower_tolerance =
    static_cast<MathT>(params.balance_lower_tolerance * relaxing_factor);
  MathT balance_upper_tolerance =
    static_cast<MathT>(params.balance_upper_tolerance / relaxing_factor);
  RAFT_LOG_DEBUG(
    "n_iters: %u, tolerance: %f, %f\n", n_iters, balance_lower_tolerance, balance_upper_tolerance);
  balancing_em_iters(handle,
                     params,
                     n_iters,
                     dim,
                     dataset,
                     dataset_norm,
                     n_rows,
                     n_clusters,
                     cluster_centers,
                     labels.data(),
                     cluster_sizes.data(),
                     5,
                     balance_lower_tolerance,
                     balance_upper_tolerance,
                     mapping_op,
                     device_memory);

  // Compute inertia if requested (only supported when T == MathT)
  if (inertia != nullptr) {
    if constexpr (std::is_same_v<T, MathT>) {
      auto X_view = raft::make_device_matrix_view<const MathT, IdxT>(
        reinterpret_cast<const MathT*>(dataset), n_rows, dim);
      auto centroids_view =
        raft::make_device_matrix_view<const MathT, IdxT>(cluster_centers, n_clusters, dim);
      cuvs::cluster::kmeans::cluster_cost(
        handle, X_view, centroids_view, raft::make_host_scalar_view<MathT>(inertia));
    } else {
      RAFT_LOG_WARN("Inertia is not computed for non float/double types");
    }
  }
}

#ifndef CUVS_KMEANS_BALANCED_COMMON_INST
extern template CUVS_EXPORT std::enable_if_t<std::is_floating_point_v<float>>
predict_core<float, int64_t, uint32_t>(const raft::resources&,
                                       const cuvs::cluster::kmeans::balanced_params&,
                                       const float*,
                                       int64_t,
                                       int64_t,
                                       const float*,
                                       const float*,
                                       int64_t,
                                       uint32_t*,
                                       predict_core_workspace<float>&);
extern template CUVS_EXPORT void reduce_rows_by_key_direct<float, int64_t, uint32_t>(
  const raft::resources&, const float*, const uint32_t*, float*, int64_t, int64_t, int64_t, bool);
extern template CUVS_EXPORT void scale_centers_by_sizes<float, int64_t, unsigned long long int>(
  const raft::resources&, float*, const unsigned long long int*, int64_t, int64_t);
extern template CUVS_EXPORT void scale_centers_by_sizes<float, int64_t, uint32_t>(
  const raft::resources&, float*, const uint32_t*, int64_t, int64_t);
extern template CUVS_EXPORT void
finalize_centers_and_sizes<float, int64_t, uint32_t, unsigned long long int>(
  const raft::resources&,
  float*,
  unsigned long long int*,
  int64_t,
  int64_t,
  const uint32_t*,
  int64_t,
  bool,
  cuda::mr::device_resource_ref,
  rmm::device_uvector<char>&);
extern template CUVS_EXPORT void finalize_centers_and_sizes<float, int64_t, uint32_t, uint32_t>(
  const raft::resources&,
  float*,
  uint32_t*,
  int64_t,
  int64_t,
  const uint32_t*,
  int64_t,
  bool,
  cuda::mr::device_resource_ref,
  rmm::device_uvector<char>&);
extern template CUVS_EXPORT void finalize_centers_and_sizes<float, int64_t, uint32_t, uint32_t>(
  const raft::resources&,
  float*,
  uint32_t*,
  int64_t,
  int64_t,
  const uint32_t*,
  int64_t,
  bool,
  cuda::mr::device_resource_ref);
extern template CUVS_EXPORT void compute_row_l2_norm<float, int64_t, raft::identity_op>(
  const raft::resources&, const float*, float*, int64_t, int64_t, raft::identity_op);
extern template CUVS_EXPORT void compute_row_l2_norm<float, int64_t, raft::sqrt_op>(
  const raft::resources&, const float*, float*, int64_t, int64_t, raft::sqrt_op);
extern template CUVS_EXPORT void normalize_centers<float, int64_t>(const raft::resources&,
                                                                   float*,
                                                                   int64_t,
                                                                   int64_t);
extern template CUVS_EXPORT void init_modulo_labels<uint32_t, int64_t>(const raft::resources&,
                                                                       uint32_t*,
                                                                       int64_t,
                                                                       int64_t);
extern template CUVS_EXPORT void group_row_ids_by_label<int64_t, uint32_t>(
  const raft::resources&,
  const uint32_t*,
  int64_t*,
  int64_t,
  int64_t,
  cuda::mr::device_resource_ref);
extern template CUVS_EXPORT void gather_or_fill_norms<float, int64_t>(
  const raft::resources&, const float*, const int64_t*, float*, int64_t, int64_t, bool);
#endif

#ifndef CUVS_KMEANS_BALANCED_PREDICT_FLOAT_INST
extern template CUVS_EXPORT std::enable_if_t<std::is_floating_point_v<float>>
predict_core<float, int64_t, int>(const raft::resources&,
                                  const cuvs::cluster::kmeans::balanced_params&,
                                  const float*,
                                  int64_t,
                                  int64_t,
                                  const float*,
                                  const float*,
                                  int64_t,
                                  int*,
                                  predict_core_workspace<float>&);
#endif

#ifndef CUVS_KMEANS_BALANCED_PREDICT_HALF_INST
extern template CUVS_EXPORT void compute_row_l2_norm_half<int64_t, raft::identity_op>(
  const raft::resources&, const half*, float*, int64_t, int64_t, raft::identity_op);
extern template CUVS_EXPORT void compute_row_l2_norm_half<int64_t, raft::sqrt_op>(
  const raft::resources&, const half*, float*, int64_t, int64_t, raft::sqrt_op);
extern template CUVS_EXPORT bool predict_core_half<int64_t, uint32_t>(
  const raft::resources&,
  const cuvs::cluster::kmeans::balanced_params&,
  const float*,
  int64_t,
  int64_t,
  const half*,
  int64_t,
  uint32_t*,
  float*,
  predict_core_half_workspace&);
#endif

#ifndef CUVS_KMEANS_BALANCED_FIT_HALF_INST
extern template CUVS_EXPORT void
reduce_rows_by_key_mapped<half,
                          float,
                          int64_t,
                          uint32_t,
                          cuvs::spatial::knn::detail::utils::mapping<float>>(
  const raft::resources&,
  const half*,
  const uint32_t*,
  float*,
  int64_t,
  int64_t,
  int64_t,
  bool,
  cuvs::spatial::knn::detail::utils::mapping<float>);
#endif

#ifndef CUVS_KMEANS_BALANCED_FIT_INT8_INST
extern template CUVS_EXPORT void
reduce_rows_by_key_mapped<int8_t,
                          float,
                          int64_t,
                          uint32_t,
                          cuvs::spatial::knn::detail::utils::mapping<float>>(
  const raft::resources&,
  const int8_t*,
  const uint32_t*,
  float*,
  int64_t,
  int64_t,
  int64_t,
  bool,
  cuvs::spatial::knn::detail::utils::mapping<float>);
#endif

#ifndef CUVS_KMEANS_BALANCED_FIT_UINT8_INST
extern template CUVS_EXPORT void
reduce_rows_by_key_mapped<uint8_t,
                          float,
                          int64_t,
                          uint32_t,
                          cuvs::spatial::knn::detail::utils::mapping<float>>(
  const raft::resources&,
  const uint8_t*,
  const uint32_t*,
  float*,
  int64_t,
  int64_t,
  int64_t,
  bool,
  cuvs::spatial::knn::detail::utils::mapping<float>);
extern template CUVS_EXPORT void reduce_rows_by_key_packed_binary<float, int64_t, uint32_t>(
  const raft::resources&, const uint8_t*, const uint32_t*, float*, int64_t, int64_t, int64_t, bool);
#endif

}  // namespace  cuvs::cluster::kmeans::detail
