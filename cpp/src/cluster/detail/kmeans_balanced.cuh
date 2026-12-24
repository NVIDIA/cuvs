/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "kmeans_common.cuh"
#include <cuvs/cluster/kmeans.hpp>

#include "../../core/nvtx.hpp"
#include "../../distance/distance.cuh"
#include "../../distance/fused_distance_nn.cuh"

#include <cuvs/distance/distance.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/linalg/add.cuh>
#include <raft/linalg/gemm.cuh>
#include <raft/linalg/map.cuh>
#include <raft/linalg/matrix_vector.cuh>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/normalize.cuh>
#include <raft/matrix/argmin.cuh>
#include <raft/matrix/gather.cuh>
#include <raft/matrix/init.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/device_atomics.cuh>
#include <raft/util/integer_utils.hpp>

#include <cuda/memory_resource>
#include <rmm/device_scalar.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/transform.h>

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
template <typename MathT, typename IdxT>
auto make_bitwise_expanded_iterator(const uint8_t* packed_data)
{
  auto counting_iter = thrust::make_counting_iterator<IdxT>(0);
  auto decoder = cuvs::spatial::knn::detail::utils::bitwise_decode_op<MathT, IdxT>(packed_data);
  return thrust::make_transform_iterator(counting_iter, decoder);
}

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
inline std::enable_if_t<std::is_floating_point_v<MathT>> predict_core(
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

      auto distances_const_view = raft::make_device_matrix_view<const MathT, IdxT, raft::row_major>(
        distances.data(), n_rows, n_clusters);
      auto labels_view = raft::make_device_vector_view<LabelT, IdxT>(labels, n_rows);
      raft::matrix::argmin(handle, distances_const_view, labels_view);
      break;
    }
    default: {
      RAFT_FAIL("The chosen distance metric is not supported (%d)", int(params.metric));
    }
  }
}

/**
 * @brief Predict labels for the dataset; uint8_t only (specialization for BitwiseHamming).
 */
template <typename IdxT, typename LabelT>
inline void predict_bitwise_hamming(const raft::resources& handle,
                                    const cuvs::cluster::kmeans::balanced_params& params,
                                    const uint8_t* centers,
                                    IdxT n_clusters,
                                    IdxT dim,
                                    const uint8_t* dataset,
                                    const uint8_t* dataset_norm,
                                    IdxT n_rows,
                                    LabelT* labels,
                                    cuda::mr::device_resource_ref mr)
{
  RAFT_EXPECTS(params.metric == cuvs::distance::DistanceType::BitwiseHamming,
               "uint8_t data only supports BitwiseHamming distance");

  RAFT_EXPECTS(n_clusters > 0 && dim > 0, "Centers must have nonzero dimensions");
  if (n_rows == 0) { return; }

  auto workspace = raft::make_device_mdarray<char, IdxT>(
    handle, mr, raft::make_extents<IdxT>((sizeof(int)) * n_rows));

  auto minClusterAndDistance = raft::make_device_mdarray<raft::KeyValuePair<IdxT, uint32_t>, IdxT>(
    handle, mr, raft::make_extents<IdxT>(n_rows));
  raft::KeyValuePair<IdxT, uint32_t> initial_value(0, std::numeric_limits<uint32_t>::max());
  raft::matrix::fill(handle, minClusterAndDistance.view(), initial_value);

  cuvs::distance::fusedDistanceNNMinReduce<uint8_t, raft::KeyValuePair<IdxT, uint32_t>, IdxT>(
    handle,
    minClusterAndDistance.data_handle(),
    dataset,
    centers,
    nullptr,
    nullptr,
    n_rows,
    n_clusters,
    dim,
    (void*)workspace.data_handle(),
    false,
    false,
    true,
    params.metric,
    0.0f);

  raft::linalg::map(handle,
                    raft::make_const_mdspan(minClusterAndDistance.view()),
                    raft::make_device_vector_view<LabelT, IdxT>(labels, n_rows),
                    raft::compose_op<raft::cast_op<LabelT>, raft::key_op>());
}

template <typename IdxT, typename LabelT>
inline void predict_bitwise_hamming(const raft::resources& handle,
                                    raft::device_matrix_view<const uint8_t, IdxT> dataset,
                                    raft::device_matrix_view<const uint8_t, IdxT> centers,
                                    raft::device_vector_view<LabelT, IdxT> labels)
{
  RAFT_EXPECTS(dataset.extent(1) == centers.extent(1),
               "Number of features in dataset and centroids are different");
  RAFT_EXPECTS(dataset.extent(0) == labels.extent(0),
               "Number of rows in dataset and labels are different");
  RAFT_EXPECTS(static_cast<uint64_t>(centers.extent(0)) <=
                 static_cast<uint64_t>(std::numeric_limits<LabelT>::max()),
               "The chosen label type cannot represent all cluster labels");
  cuvs::cluster::kmeans::balanced_params params;
  params.metric = cuvs::distance::DistanceType::BitwiseHamming;

  predict_bitwise_hamming(handle,
                          params,
                          centers.data_handle(),
                          centers.extent(0),
                          centers.extent(1),
                          dataset.data_handle(),
                          nullptr,
                          dataset.extent(0),
                          labels.data_handle(),
                          raft::resource::get_workspace_resource_ref(handle));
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
  auto stream = raft::resource::get_cuda_stream(handle);

  // For packed binary, dim is packed dimension, centers are in expanded dimension (dim * 8)
  IdxT centers_dim = detail::centers_dim<T>(dim, is_packed_binary);

  auto centersView      = raft::make_device_matrix_view<MathT>(centers, n_clusters, centers_dim);
  auto clusterSizesView = raft::make_device_vector_view<const CounterT>(cluster_sizes, n_clusters);

  if (!reset_counters) {
    raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(
      handle, raft::make_const_mdspan(centersView), clusterSizesView, centersView, raft::mul_op{});
  }

  // If we reset the counters, we can compute directly the new sizes in cluster_sizes.
  // If we don't reset, we compute in a temporary buffer and add in a separate step.
  rmm::device_uvector<CounterT> temp_cluster_sizes(0, stream, mr);
  CounterT* temp_sizes = cluster_sizes;
  if (!reset_counters) {
    temp_cluster_sizes.resize(n_clusters, stream);
    temp_sizes = temp_cluster_sizes.data();
  }

  // Handle packed binary data with on-the-fly bit expansion
  if (is_packed_binary) {
    if constexpr (std::is_same_v<T, uint8_t>) {
      auto decoded_dataset_iter = make_bitwise_expanded_iterator<MathT, IdxT>(dataset);
      raft::linalg::reduce_rows_by_key(decoded_dataset_iter,
                                       centers_dim,
                                       labels,
                                       nullptr,
                                       n_rows,
                                       centers_dim,
                                       n_clusters,
                                       centers,
                                       stream.get(),
                                       reset_counters);
    } else {
      RAFT_FAIL("Packed binary mode is only supported for uint8_t data type");
    }
  }
  // Apply mapping only when the data and math types are different.
  else if constexpr (std::is_same_v<T, MathT>) {
    raft::linalg::reduce_rows_by_key(dataset,
                                     dim,
                                     labels,
                                     nullptr,
                                     n_rows,
                                     dim,
                                     n_clusters,
                                     centers,
                                     stream.get(),
                                     reset_counters);
  } else {
    // todo(lsugy): use iterator from KV output of fusedL2NN
    thrust::transform_iterator<MappingOpT, const T*> mapping_itr(dataset, mapping_op);
    raft::linalg::reduce_rows_by_key(mapping_itr,
                                     dim,
                                     labels,
                                     nullptr,
                                     n_rows,
                                     dim,
                                     n_clusters,
                                     centers,
                                     stream.get(),
                                     reset_counters);
  }

  // Compute weight of each cluster
  cuvs::cluster::kmeans::detail::countLabels(
    handle, labels, temp_sizes, n_rows, n_clusters, workspace);

  // Add previous sizes if necessary
  if (!reset_counters) {
    raft::linalg::add(
      handle,
      raft::make_device_vector_view<const CounterT, IdxT>(cluster_sizes, n_clusters),
      raft::make_device_vector_view<const CounterT, IdxT>(temp_sizes, n_clusters),
      raft::make_device_vector_view<CounterT, IdxT>(cluster_sizes, n_clusters));
  }

  raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(handle,
                                                             raft::make_const_mdspan(centersView),
                                                             clusterSizesView,
                                                             centersView,
                                                             raft::div_checkzero_op{});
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
    raft::linalg::rowNorm<raft::linalg::L2Norm, true>(
      dataset_norm, dataset, dim, n_rows, stream.get());
    auto norms = raft::make_device_vector_view<MathT, IdxT>(dataset_norm, n_rows);
    raft::linalg::map(handle,
                      norms,
                      norm_fin_op,
                      raft::make_device_vector_view<const MathT, IdxT>(dataset_norm, n_rows));
    return;
  }

  const MathT* dataset_ptr = nullptr;

  if constexpr (std::is_same_v<MathT, T>) {
    dataset_ptr = reinterpret_cast<const MathT*>(dataset);
  } else {
    mapped_dataset.resize(n_rows * dim, stream);

    raft::linalg::map(
      handle,
      raft::make_device_vector_view<const T, IdxT>(dataset, n_rows * dim),
      raft::make_device_vector_view<MathT, IdxT>(mapped_dataset.data(), n_rows * dim),
      mapping_op);

    dataset_ptr = static_cast<const MathT*>(mapped_dataset.data());
  }

  raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
    handle,
    raft::make_device_matrix_view<const MathT, IdxT, raft::row_major>(dataset_ptr, n_rows, dim),
    raft::make_device_vector_view<MathT, IdxT>(dataset_norm, n_rows),
    norm_fin_op);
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

template <typename IdxT, typename LabelT, typename MappingOpT>
bool predict_core_half(const raft::resources& handle,
                       const cuvs::cluster::kmeans::balanced_params& params,
                       const float* centers,
                       IdxT n_clusters,
                       IdxT dim,
                       const half* dataset,
                       IdxT n_rows,
                       LabelT* labels,
                       MappingOpT mapping_op,
                       float* dataset_norm,
                       predict_core_half_workspace& scratch,
                       std::optional<cuda::mr::device_resource_ref> mr)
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
    raft::linalg::map(handle,
                      raft::make_device_vector_view<const float, IdxT>(
                        centers, static_cast<IdxT>(scratch.centers.size())),
                      raft::make_device_vector_view<half, IdxT>(
                        scratch.centers.data(), static_cast<IdxT>(scratch.centers.size())),
                      raft::cast_op<half>{});
    raft::linalg::rowNorm<raft::linalg::L2Norm, true>(scratch.centers_norm.data(),
                                                      scratch.centers.data(),
                                                      native_dim,
                                                      native_clusters,
                                                      stream.get());
    if (params.metric == cuvs::distance::DistanceType::CosineExpanded) {
      raft::linalg::map(handle,
                        raft::make_device_vector_view<float, NativeIdxT>(
                          scratch.centers_norm.data(), native_clusters),
                        raft::sqrt_op{},
                        raft::make_device_vector_view<const float, NativeIdxT>(
                          scratch.centers_norm.data(), native_clusters));
    }
    scratch.centers_ready = true;
  }

  if (params.metric == cuvs::distance::DistanceType::CosineExpanded) {
    compute_norm(handle, dataset_norm, dataset, dim, n_rows, mapping_op, raft::sqrt_op{}, mr);
  } else {
    compute_norm(handle, dataset_norm, dataset, dim, n_rows, mapping_op, raft::identity_op{}, mr);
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
  if constexpr (!labels_are_native) {
    raft::linalg::map(
      handle,
      raft::make_device_vector_view<const int, NativeIdxT>(scratch.indices.data(), native_rows),
      raft::make_device_vector_view<LabelT, NativeIdxT>(labels, native_rows),
      raft::cast_op<LabelT>{});
  }
  return true;
}

/** Whether `predict` uses the row norms of the dataset for the given metric. */
inline bool metric_uses_dataset_norm(cuvs::distance::DistanceType metric)
{
  return metric == cuvs::distance::DistanceType::L2Expanded ||
         metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
         metric == cuvs::distance::DistanceType::CosineExpanded;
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
  } else {
    raft::linalg::map(
      handle,
      raft::make_device_vector_view<const T, IdxT>(dataset + offset * dim, minibatch_size * dim),
      raft::make_device_vector_view<MathT, IdxT>(buf, minibatch_size * dim),
      mapping_op);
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
    raft::matrix::fill(
      handle,
      raft::make_device_matrix_view<MathT, IdxT>(ws.cur_dataset_norm.data(), max_minibatch_size, 1),
      static_cast<MathT>(transformed_dim));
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
      if (predict_core_half(handle,
                            params,
                            centers,
                            n_clusters,
                            dim,
                            dataset + static_cast<std::size_t>(offset) * dim,
                            minibatch_size,
                            labels + offset,
                            mapping_op,
                            ws.cur_dataset_norm.data(),
                            *ws.native_half,
                            ws.mr)) {
        continue;
      }
    }
    if constexpr (std::is_same_v<T, MathT>) {
      cur_dataset_ptr = const_cast<MathT*>(dataset + offset * dim);
    } else if (params.is_packed_binary) {
      if constexpr (std::is_same_v<T, uint8_t>) {
        raft::linalg::map_offset(handle,
                                 raft::make_device_matrix_view<MathT, IdxT>(
                                   cur_dataset_ptr, minibatch_size, transformed_dim),
                                 cuvs::spatial::knn::detail::utils::bitwise_decode_op<MathT, IdxT>(
                                   dataset + offset * dim));
      }
    } else {
      raft::linalg::map(
        handle,
        raft::make_device_vector_view<const T, IdxT>(dataset + offset * dim, minibatch_size * dim),
        raft::make_device_vector_view<MathT, IdxT>(cur_dataset_ptr, minibatch_size * dim),
        mapping_op);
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

template <uint32_t BlockDimY,
          typename DatasetIterator,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
__launch_bounds__((raft::WarpSize * BlockDimY)) RAFT_KERNEL
  adjust_centers_random_donor_kernel(MathT* centers,  // [n_clusters, dim]
                                     IdxT n_clusters,
                                     IdxT dim,
                                     DatasetIterator dataset,  // [n_rows, dim]
                                     IdxT n_rows,
                                     const LabelT* labels,           // [n_rows]
                                     const CounterT* cluster_sizes,  // [n_clusters]
                                     MathT lower_threshold,
                                     IdxT average,
                                     MathT centroid_offset,
                                     IdxT seed,
                                     IdxT stride,
                                     IdxT* update_count,
                                     MappingOpT mapping_op)
{
  IdxT receiver_cluster = threadIdx.y + BlockDimY * static_cast<IdxT>(blockIdx.x);
  if (receiver_cluster >= n_clusters) return;
  auto receiver_size = static_cast<IdxT>(cluster_sizes[receiver_cluster]);
  if (static_cast<MathT>(receiver_size) >= lower_threshold) return;

  IdxT i = n_rows;
  IdxT j = raft::laneId();
  if (j == 0) {
    // The candidate sequence of each receiver is derived from its index (not from a shared atomic
    // counter), so the donor points do not depend on the order in which the warps run.
    // `stride >= n_clusters`, so different receivers use different counters (and thus, before
    // wrapping around, different candidates); `stride` is coprime with `n_rows`, so each receiver
    // visits every row within `n_rows` attempts and finds a donor whenever one exists.
    IdxT attempt = 0;
    do {
      auto counter = static_cast<int64_t>(attempt) * static_cast<int64_t>(stride) +
                     static_cast<int64_t>(receiver_cluster);
      auto candidate = static_cast<IdxT>((static_cast<int64_t>(seed) * (counter + 1)) %
                                         static_cast<int64_t>(n_rows));
      // `average` is rounded down, so a cluster can reach it and still be below `lower_threshold`.
      // Such a cluster is a receiver whose center another warp is overwriting; never read it.
      auto donor_size = cluster_sizes[labels[candidate]];
      if (static_cast<IdxT>(donor_size) >= average &&
          static_cast<MathT>(donor_size) >= lower_threshold) {
        i = candidate;
      }
      ++attempt;
    } while (i >= n_rows && attempt < n_rows);
  }
  i = raft::shfl(i, 0);
  if (i >= n_rows) return;

  auto donor_cluster = static_cast<IdxT>(labels[i]);
  if (j == 0) { atomicAdd(update_count, IdxT{1}); }

  for (; j < dim; j += raft::WarpSize) {
    auto donor_center = centers[j + dim * donor_cluster];
    auto donor_point  = mapping_op(dataset[j + dim * i]);
    auto val          = donor_center + centroid_offset * (donor_point - donor_center);
    centers[j + dim * receiver_cluster] = val;
  }
}

template <uint32_t BlockDimY,
          typename DatasetIterator,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename MappingOpT>
__launch_bounds__((raft::WarpSize * BlockDimY)) RAFT_KERNEL
  adjust_centers_kernel(MathT* centers,  // [n_clusters, dim]
                        IdxT n_pairs,
                        IdxT dim,
                        DatasetIterator dataset,  // random-access iterator to [n_rows, dim]
                        IdxT n_rows,
                        const LabelT* labels,  // [n_rows]
                        const IdxT* receiver_clusters,
                        const IdxT* donor_clusters,
                        MathT centroid_offset,
                        IdxT seed,
                        IdxT* update_count,
                        MappingOpT mapping_op)
{
  IdxT pair_id = threadIdx.y + BlockDimY * static_cast<IdxT>(blockIdx.x);
  if (pair_id >= n_pairs) return;

  auto receiver_cluster = receiver_clusters[pair_id];
  auto donor_cluster    = donor_clusters[pair_id];
  IdxT i                = n_rows;
  IdxT j                = raft::laneId();
  for (IdxT attempt = 0; attempt < n_rows; attempt += raft::WarpSize) {
    auto candidate =
      static_cast<IdxT>((static_cast<int64_t>(seed) * static_cast<int64_t>(attempt + j + 1) +
                         static_cast<int64_t>(pair_id)) %
                        static_cast<int64_t>(n_rows));
    auto found = static_cast<IdxT>(labels[candidate]) == donor_cluster;
    auto mask  = __ballot_sync(raft::warp_full_mask(), found);
    if (mask != 0) {
      auto source_lane = __ffs(mask) - 1;
      i                = raft::shfl(found ? candidate : n_rows, source_lane);
      if (j == source_lane) { atomicAdd(update_count, IdxT{1}); }
      break;
    }
  }
  if (i >= n_rows) return;

  // Reinitialize the small cluster close to the large cluster centroid, with a small offset towards
  // a random donor point so it can split the large partition in the next prediction step.
  for (; j < dim; j += raft::WarpSize) {
    auto donor_center = centers[j + dim * donor_cluster];
    auto donor_point  = mapping_op(dataset[j + dim * i]);
    auto val          = donor_center + centroid_offset * (donor_point - donor_center);
    centers[j + dim * receiver_cluster] = val;
  }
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

/**
 * @brief SizeSorted donor selection reusing a caller-provided device scratch buffer.
 */
template <typename DatasetIterator,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
auto adjust_centers_size_sorted(const raft::resources& handle,
                                MathT* centers,
                                IdxT n_clusters,
                                IdxT dim,
                                DatasetIterator dataset,
                                IdxT n_rows,
                                const LabelT* labels,
                                const CounterT* cluster_sizes,
                                MathT balance_lower_tolerance,
                                MathT balance_upper_tolerance,
                                MathT centroid_offset,
                                uint32_t balancing_step,
                                MappingOpT mapping_op,
                                rmm::device_uvector<IdxT>& workspace) -> bool
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "adjust_centers(%zu, %u)", static_cast<size_t>(n_rows), n_clusters);
  if (n_clusters == 0) { return false; }
  auto stream = raft::resource::get_cuda_stream(handle);

  auto average         = static_cast<MathT>(n_rows) / static_cast<MathT>(n_clusters);
  auto lower_threshold = average * balance_lower_tolerance;
  auto upper_threshold = average * balance_upper_tolerance;
  std::vector<CounterT> host_cluster_sizes(n_clusters);
  raft::update_host(host_cluster_sizes.data(), cluster_sizes, n_clusters, stream);
  raft::resource::sync_stream(handle, stream);

  std::vector<std::pair<CounterT, IdxT>> sorted_clusters;
  sorted_clusters.reserve(n_clusters);
  for (IdxT cluster = 0; cluster < n_clusters; ++cluster) {
    sorted_clusters.emplace_back(host_cluster_sizes[cluster], cluster);
  }
  std::sort(sorted_clusters.begin(), sorted_clusters.end());

  std::vector<IdxT> host_receiver_clusters;
  std::vector<IdxT> host_donor_clusters;
  host_receiver_clusters.reserve(n_clusters / 2);
  host_donor_clusters.reserve(n_clusters / 2);
  for (IdxT pair_id = 0; pair_id < n_clusters / 2; ++pair_id) {
    auto const& [small_size, small_cluster] = sorted_clusters[pair_id];
    auto const& [large_size, large_cluster] = sorted_clusters[n_clusters - 1 - pair_id];
    if (small_cluster == large_cluster) { break; }
    if (large_size == 0) { break; }
    if (static_cast<MathT>(small_size) >= lower_threshold &&
        static_cast<MathT>(large_size) <= upper_threshold) {
      break;
    }
    host_receiver_clusters.push_back(small_cluster);
    host_donor_clusters.push_back(large_cluster);
  }
  auto n_pairs = static_cast<IdxT>(host_receiver_clusters.size());
  if (n_pairs == 0) { return false; }

  const IdxT ofst = donor_seed(balancing_step, n_rows);

  // [update_count, receiver_clusters[n_pairs], donor_clusters[n_pairs]]
  const auto workspace_size = 1 + 2 * static_cast<std::size_t>(n_pairs);
  if (workspace.size() < workspace_size) { workspace.resize(workspace_size, stream); }
  IdxT* update_count      = workspace.data();
  IdxT* receiver_clusters = update_count + 1;
  IdxT* donor_clusters    = receiver_clusters + n_pairs;
  RAFT_CUDA_TRY(cudaMemsetAsync(update_count, 0, sizeof(IdxT), stream.get()));
  raft::update_device(receiver_clusters, host_receiver_clusters.data(), n_pairs, stream);
  raft::update_device(donor_clusters, host_donor_clusters.data(), n_pairs, stream);
  constexpr uint32_t kBlockDimY = 4;
  const dim3 block_dim(raft::WarpSize, kBlockDimY, 1);
  const dim3 grid_dim(raft::ceildiv(n_pairs, static_cast<IdxT>(kBlockDimY)), 1, 1);
  adjust_centers_kernel<kBlockDimY><<<grid_dim, block_dim, 0, stream.get()>>>(centers,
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
                                                                              mapping_op);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  IdxT n_updates = 0;
  raft::update_host(&n_updates, update_count, 1, stream);
  raft::resource::sync_stream(handle, stream);
  RAFT_EXPECTS(n_updates == n_pairs, "Balanced k-means failed to update all adjusted centers");
  return n_updates > 0;
}

/**
 * @brief Random donor selection without host synchronization.
 *
 * Writes the number of updated centers to `*update_count` (must be zero-initialized) so the caller
 * can defer reading it back until the EM loop needs to decide whether to add iterations.
 */
template <typename DatasetIterator,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
void adjust_centers_random(const raft::resources& handle,
                           MathT* centers,
                           IdxT n_clusters,
                           IdxT dim,
                           DatasetIterator dataset,
                           IdxT n_rows,
                           const LabelT* labels,
                           const CounterT* cluster_sizes,
                           MathT balance_lower_tolerance,
                           MathT centroid_offset,
                           uint32_t balancing_step,
                           IdxT stride,
                           IdxT* update_count,
                           MappingOpT mapping_op)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "adjust_centers_random(%zu, %u)", static_cast<size_t>(n_rows), n_clusters);
  // With fewer than two clusters or no rows, the size-sorted pairing finds no pair.
  if (n_clusters < 2 || n_rows == 0) { return; }
  auto stream = raft::resource::get_cuda_stream(handle);

  auto average         = static_cast<MathT>(n_rows) / static_cast<MathT>(n_clusters);
  auto lower_threshold = average * balance_lower_tolerance;
  const IdxT ofst      = donor_seed(balancing_step, n_rows);

  constexpr uint32_t kBlockDimY = 4;
  const dim3 block_dim(raft::WarpSize, kBlockDimY, 1);
  const dim3 grid_dim(raft::ceildiv(n_clusters, static_cast<IdxT>(kBlockDimY)), 1, 1);
  adjust_centers_random_donor_kernel<kBlockDimY>
    <<<grid_dim, block_dim, 0, stream.get()>>>(centers,
                                               n_clusters,
                                               dim,
                                               dataset,
                                               n_rows,
                                               labels,
                                               cluster_sizes,
                                               lower_threshold,
                                               static_cast<IdxT>(n_rows / n_clusters),
                                               centroid_offset,
                                               ofst,
                                               stride,
                                               update_count,
                                               mapping_op);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/**
 * @brief Adjust centers for clusters that have small number of entries.
 *
 * With SizeSorted donor selection, cluster sizes are sorted, then the smallest clusters are paired
 * with the largest clusters. For each pair where the small cluster is underfull or the large
 * cluster is overfull, the small cluster center is moved towards a data point from the large
 * cluster.
 *
 * With Random donor selection, underfull clusters are reinitialized from random data points whose
 * current cluster size is at least the average cluster size. This matches the historical
 * rebalancing behavior used by IVF-PQ, but the upper balance threshold does not control donor
 * selection in this mode.
 *
 * NB: if this function returns `true`, you should update the labels.
 *
 * NB: all pointers must be on the device side.
 *
 * @tparam DatasetIterator Random-access iterator to the input data
 * @tparam MathT type of the centroids and mapped data
 * @tparam IdxT index type
 * @tparam LabelT label type
 * @tparam CounterT counter type supported by CUDA's native atomicAdd
 * @tparam MappingOpT type of the mapping operation
 *
 * @param[in] handle The raft handle
 * @param[inout] centers cluster centers [n_clusters, dim]
 * @param[in] n_clusters number of rows in `centers`
 * @param[in] dim number of columns in `centers` and `dataset`
 * @param[in] dataset Random-access iterator to device-accessible row-major data [n_rows, dim]
 * @param[in] n_rows number of rows in `dataset`
 * @param[in] labels a host pointer to the cluster indices [n_rows]
 * @param[in] cluster_sizes number of rows in each cluster [n_clusters]
 * @param[in] balance_lower_tolerance defines the underfull cluster criterion:
 *                   min_cluster_size < average_size * balance_lower_tolerance
 *                   0 < balance_lower_tolerance < 1
 * @param[in] balance_upper_tolerance defines the overfull donor cluster criterion:
 *                   max_cluster_size > average_size * balance_upper_tolerance
 *                   balance_upper_tolerance > 1
 * @param[in] centroid_offset offset from the donor cluster centroid towards a donor point
 * @param[in] donor_selection how the donor points are chosen (see above)
 * @param[in] balancing_step index of the current EM iteration; selects the pseudo-random offset
 * @param[in] mapping_op Mapping operation from dataset values to MathT
 * @param[inout] device_memory  memory resource to use for temporary allocations
 *
 * @return whether any of the centers has been updated (and thus, `labels` need to be recalculated).
 */
template <typename DatasetIterator,
          typename MathT,
          typename IdxT,
          typename LabelT,
          typename CounterT,
          typename MappingOpT>
auto adjust_centers(const raft::resources& handle,
                    MathT* centers,
                    IdxT n_clusters,
                    IdxT dim,
                    DatasetIterator dataset,
                    IdxT n_rows,
                    const LabelT* labels,
                    const CounterT* cluster_sizes,
                    MathT balance_lower_tolerance,
                    MathT balance_upper_tolerance,
                    MathT centroid_offset,
                    cuvs::cluster::kmeans::balanced_donor_selection donor_selection,
                    uint32_t balancing_step,
                    MappingOpT mapping_op,
                    cuda::mr::device_resource_ref device_memory) -> bool
{
  auto stream = raft::resource::get_cuda_stream(handle);
  if (donor_selection == cuvs::cluster::kmeans::balanced_donor_selection::Random) {
    if (n_clusters < 2 || n_rows == 0) { return false; }
    rmm::device_scalar<IdxT> update_count(stream, device_memory);
    update_count.set_value_to_zero_async(stream);
    adjust_centers_random(handle,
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
                          update_count.data(),
                          mapping_op);
    return update_count.value(stream) > 0;  // NB: rmm scalar performs the sync
  }
  rmm::device_uvector<IdxT> workspace(0, stream, device_memory);
  return adjust_centers_size_sorted(handle,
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
                                    mapping_op,
                                    workspace);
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
      auto adjust = [&](auto data, auto data_mapping) {
        if (random_donor) {
          if (!random_donor_active) { return false; }
          adjust_centers_random(handle,
                                cluster_centers,
                                n_clusters,
                                transformed_dim,
                                data,
                                n_rows,
                                cluster_labels,
                                cluster_sizes,
                                balance_lower_tolerance,
                                static_cast<MathT>(params.centroid_offset),
                                iter,
                                random_stride,
                                update_counts.data() + iter,
                                data_mapping);
          return false;
        }
        return adjust_centers_size_sorted(handle,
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
                                          iter,
                                          data_mapping,
                                          adjust_ws);
      };
      if (params.is_packed_binary) {
        if constexpr (std::is_same_v<T, uint8_t>) {
          did_adjust =
            adjust(make_bitwise_expanded_iterator<MathT, IdxT>(dataset), raft::identity_op{});
        }
      } else {
        did_adjust = adjust(dataset, mapping_op);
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
  auto labels_view = raft::make_device_vector_view<LabelT, IdxT>(cluster_labels, n_rows);
  raft::linalg::map_offset(
    handle,
    labels_view,
    raft::compose_op(raft::cast_op<LabelT>(), raft::mod_const_op<IdxT>(n_clusters)));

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
    mesocluster_size_max = max(mesocluster_size_max, mesocluster_sizes[i]);
    mesocluster_size_sum += mesocluster_sizes[i];
    fine_clusters_nums_max    = max(fine_clusters_nums_max, fine_clusters_nums[i]);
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
  {
    rmm::device_uvector<IdxT> row_ids(n_rows, stream, large_ws);
    rmm::device_uvector<LabelT> sorted_labels(n_rows, stream, large_ws);
    raft::linalg::map_offset(handle,
                             raft::make_device_vector_view<IdxT, IdxT>(row_ids.data(), n_rows),
                             raft::identity_op{});
    const int end_bit =
      std::max(1, static_cast<int>(std::bit_width(static_cast<uint64_t>(n_mesoclusters - 1))));
    size_t sort_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                  sort_bytes,
                                                  labels,
                                                  sorted_labels.data(),
                                                  row_ids.data(),
                                                  grouped_ids.data(),
                                                  n_rows,
                                                  0,
                                                  end_bit,
                                                  stream.get()));
    rmm::device_uvector<char> sort_ws(sort_bytes, stream, device_memory);
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(sort_ws.data(),
                                                  sort_bytes,
                                                  labels,
                                                  sorted_labels.data(),
                                                  row_ids.data(),
                                                  grouped_ids.data(),
                                                  n_rows,
                                                  0,
                                                  end_bit,
                                                  stream.get()));
  }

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

    raft::matrix::gather(dataset_mptr, dim, n_rows, mc_trainset_ids, k, mc_trainset, stream.get());
    if (params.metric == cuvs::distance::DistanceType::L2Expanded ||
        params.metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
        params.metric == cuvs::distance::DistanceType::CosineExpanded) {
      if (params.is_packed_binary) {
        // Expanded bits have a constant squared row norm.
        raft::matrix::fill(handle,
                           raft::make_device_matrix_view<MathT, IdxT>(mc_trainset_norm, k, 1),
                           static_cast<MathT>(transformed_dim));
      } else {
        thrust::gather(raft::resource::get_thrust_policy(handle),
                       mc_trainset_ids,
                       mc_trainset_ids + k,
                       dataset_norm_mptr,
                       mc_trainset_norm);
      }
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
    raft::matrix::fill(
      handle,
      raft::make_device_matrix_view<MathT, IdxT>(dataset_norm_buf.data(), n_rows, 1),
      static_cast<MathT>(transformed_dim));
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

}  // namespace  cuvs::cluster::kmeans::detail
