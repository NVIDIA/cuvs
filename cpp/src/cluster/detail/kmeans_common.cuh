/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../distance/top_1_nn.cuh"
#include "kmeans_balanced_kernels.hpp"
#include "kmeans_common_kernels.hpp"
#include "kmeans_reduce_rows.cuh"
#include "kmeans_small_kernels.hpp"
#include <cstdint>
#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/distance/distance.hpp>

#include "../../core/detail/histogram_helpers.hpp"
#include "../../core/detail/shared_primitives.hpp"
#include <raft/core/copy.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/mdarray.hpp>
#include <raft/core/memory_type.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng_state.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuda_runtime_api.h>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <ctime>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <type_traits>
#include <variant>

namespace cuvs::cluster::kmeans::detail {

#if defined(CUVS_CUTILE_ENABLED) && CUVS_CUTILE_ENABLED && CUDA_VERSION >= 13000
template <typename DataT>
inline constexpr bool kmeans_may_require_tf32_norms_v = std::is_same_v<DataT, float>;
#else
template <typename DataT>
inline constexpr bool kmeans_may_require_tf32_norms_v = false;
#endif

template <typename DataT, typename IndexT>
void compute_row_l2_norms(raft::resources const& handle,
                          raft::device_matrix_view<const DataT, IndexT> X,
                          raft::device_vector_view<DataT, IndexT> norms)
{
  cuvs::core::detail::row_l2_norm(handle,
                                  X.data_handle(),
                                  norms.data_handle(),
                                  static_cast<int64_t>(X.extent(0)),
                                  static_cast<int64_t>(X.extent(1)),
                                  false);
}

template <typename IndexT>
void compute_fp32_tf32_norms(raft::resources const& handle,
                             raft::device_matrix_view<const float, IndexT> input,
                             raft::device_vector_view<float, IndexT> fp32_norms,
                             raft::device_vector_view<float, IndexT> tf32_norms,
                             bool take_sqrt = false);

template <typename DataT, typename IndexT>
struct SamplingOp {
  DataT* rnd;
  uint8_t* flag;
  DataT cluster_cost;
  double oversampling_factor;
  IndexT n_clusters;

  SamplingOp(DataT c, double l, IndexT k, DataT* rand, uint8_t* ptr)
    : cluster_cost(c), oversampling_factor(l), n_clusters(k), rnd(rand), flag(ptr)
  {
  }
};

template <typename DataT, typename IndexT>
using MinClusterAndDistanceResult = cuvs::distance::Top1nnResultView<DataT, IndexT>;

template <typename DataT>
inline void fill_device_value(DataT* dst, DataT val, std::size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  if (val == DataT{0}) {
    RAFT_CUDA_TRY(cudaMemsetAsync(dst, 0, n * sizeof(DataT), stream));
    return;
  }
  if constexpr (std::is_same_v<DataT, float>) {
    fill_value_f32(dst, val, n, stream);
  } else {
    fill_value_f64(dst, val, n, stream);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT>
inline void add_device_arrays(
  DataT* out, const DataT* a, const DataT* b, std::size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  if constexpr (std::is_same_v<DataT, float>) {
    add_arrays_f32(out, a, b, n, stream);
  } else {
    add_arrays_f64(out, a, b, n, stream);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT>
inline void normalize_weights_device(DataT* out,
                                     const DataT* in,
                                     std::int64_t n_samples,
                                     const DataT* d_wt_sum,
                                     std::size_t n,
                                     cudaStream_t stream)
{
  if (n == 0) { return; }
  if constexpr (std::is_same_v<DataT, float>) {
    normalize_weights_f32(out, in, n_samples, d_wt_sum, n, stream);
  } else {
    normalize_weights_f64(out, in, n_samples, d_wt_sum, n, stream);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT, typename IndexT>
inline void compute_weight_scale_device(DataT* out,
                                        const IndexT* d_global_n,
                                        const DataT* d_wt,
                                        cudaStream_t stream)
{
  if constexpr (std::is_same_v<DataT, float> && std::is_same_v<IndexT, int>) {
    compute_weight_scale_f32_i32(out, d_global_n, d_wt, stream);
  } else if constexpr (std::is_same_v<DataT, float> && std::is_same_v<IndexT, int64_t>) {
    compute_weight_scale_f32_i64(out, d_global_n, d_wt, stream);
  } else if constexpr (std::is_same_v<DataT, double> && std::is_same_v<IndexT, int>) {
    compute_weight_scale_f64_i32(out, d_global_n, d_wt, stream);
  } else {
    compute_weight_scale_f64_i64(out, d_global_n, d_wt, stream);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT>
inline void scale_by_device_scalar(
  DataT* out, const DataT* in, const DataT* d_scale, std::size_t n, cudaStream_t stream)
{
  if (n == 0) { return; }
  if constexpr (std::is_same_v<DataT, float>) {
    scale_by_device_scalar_f32(out, in, d_scale, n, stream);
  } else {
    scale_by_device_scalar_f64(out, in, d_scale, n, stream);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT>
inline void check_convergence_device(const DataT* clustering_cost,
                                     DataT* prior_clustering_cost,
                                     const DataT* sqrd_norm_error,
                                     DataT tol,
                                     int n_iter,
                                     int* done_flag,
                                     cudaStream_t stream)
{
  if constexpr (std::is_same_v<DataT, float>) {
    check_convergence_f32(
      clustering_cost, prior_clustering_cost, sqrd_norm_error, tol, n_iter, done_flag, stream);
  } else {
    check_convergence_f64(
      clustering_cost, prior_clustering_cost, sqrd_norm_error, tol, n_iter, done_flag, stream);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT>
bool use_ann_assignment_host(cuvs::cluster::kmeans::params const& params,
                             int64_t n_clusters,
                             int64_t n_features)
{
  if (!params.use_ann_for_assignment) { return false; }
  if constexpr (!std::is_same_v<DataT, float>) {
    RAFT_LOG_WARN("kmeans: use_ann_for_assignment requires float data; using brute force.");
    return false;
  } else {
    if (n_clusters < 2) {
      RAFT_LOG_WARN("kmeans: use_ann_for_assignment requires n_clusters >= 2; using brute force.");
      return false;
    }
    if (params.ann_params.has_value() &&
        std::holds_alternative<cuvs::neighbors::cagra::graph_build_params::ace_params>(
          params.ann_params->index_params.graph_build_params)) {
      RAFT_LOG_WARN(
        "kmeans: use_ann_for_assignment does not support ACE graph build params; using brute "
        "force.");
      return false;
    }
    return true;
  }
}

struct AnnCagraIndexHolder {
  std::unique_ptr<cuvs::distance::detail::top_1_nn_cagra_index> impl;
  AnnCagraIndexHolder();
  ~AnnCagraIndexHolder();
  AnnCagraIndexHolder(AnnCagraIndexHolder&&) noexcept;
  AnnCagraIndexHolder& operator=(AnnCagraIndexHolder&&) noexcept;
  void build(raft::resources const& handle,
             cuvs::cluster::kmeans::params const& params,
             const float* centroids,
             int64_t n_clusters,
             int64_t n_features);
  const cuvs::distance::detail::top_1_nn_cagra_index* get() const;
};

template <typename DataT>
void kmeans_uniform_random(raft::resources const& handle,
                           raft::random::RngState& rng,
                           DataT* out,
                           int64_t n,
                           DataT start,
                           DataT end);

extern template void kmeans_uniform_random<float>(
  raft::resources const&, raft::random::RngState&, float*, int64_t, float, float);
extern template void kmeans_uniform_random<double>(
  raft::resources const&, raft::random::RngState&, double*, int64_t, double, double);

template <typename LabelT, typename DataT, typename IndexT>
void copyClusterLabels(raft::resources const& handle,
                       const MinClusterAndDistanceResult<DataT, IndexT>& result,
                       LabelT* labels)
{
  auto stream         = raft::resource::get_cuda_stream(handle).get();
  const std::size_t n = static_cast<std::size_t>(result.size());
  if (n == 0) { return; }
  result.visit_native(
    [&](const IndexT* indices, const DataT*) {
      if constexpr (std::is_same_v<LabelT, IndexT>) {
        RAFT_CUDA_TRY(
          cudaMemcpyAsync(labels, indices, n * sizeof(LabelT), cudaMemcpyDeviceToDevice, stream));
      } else if constexpr (std::is_same_v<LabelT, uint32_t> && std::is_same_v<IndexT, int64_t>) {
        copy_labels_from_i64_to_u32(labels, indices, n, stream);
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      } else {
        static_assert(std::is_same_v<LabelT, IndexT>, "Unsupported copyClusterLabels types");
      }
    },
    [&](const raft::KeyValuePair<IndexT, DataT>* kvp) {
      if constexpr (std::is_same_v<LabelT, int> && std::is_same_v<DataT, float> &&
                    std::is_same_v<IndexT, int>) {
        copy_labels_from_kvp_f32_i32(labels, kvp, n, stream);
      } else if constexpr (std::is_same_v<LabelT, int64_t> && std::is_same_v<DataT, float> &&
                           std::is_same_v<IndexT, int64_t>) {
        copy_labels_from_kvp_f32_i64(labels, kvp, n, stream);
      } else if constexpr (std::is_same_v<LabelT, int> && std::is_same_v<DataT, double> &&
                           std::is_same_v<IndexT, int>) {
        copy_labels_from_kvp_f64_i32(labels, kvp, n, stream);
      } else if constexpr (std::is_same_v<LabelT, int64_t> && std::is_same_v<DataT, double> &&
                           std::is_same_v<IndexT, int64_t>) {
        copy_labels_from_kvp_f64_i64(labels, kvp, n, stream);
      } else if constexpr (std::is_same_v<LabelT, uint32_t> && std::is_same_v<DataT, float> &&
                           std::is_same_v<IndexT, int64_t>) {
        copy_labels_from_kvp_f32_i64_to_u32(labels, kvp, n, stream);
      } else {
        static_assert(std::is_same_v<LabelT, IndexT>, "Unsupported copyClusterLabels KVP types");
      }
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    });
}

// Computes the intensity histogram from a sequence of labels
template <typename SampleIteratorT, typename CounterT, typename IndexT>
void countLabels(raft::resources const& handle,
                 SampleIteratorT labels,
                 CounterT* count,
                 IndexT n_samples,
                 IndexT n_clusters,
                 rmm::device_uvector<char>& workspace)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  auto mr             = raft::resource::get_workspace_resource_ref(handle);
  cuvs::core::detail::histogram_even(stream,
                                     mr,
                                     labels,
                                     count,
                                     static_cast<int>(n_clusters),
                                     static_cast<int64_t>(n_samples),
                                     &workspace);
}

/**
 * @brief Compute the sum of sample weights into a device scalar.
 *
 * Device-accessible mdspans are reduced on device. Host mdspans are summed on the host.
 * When `check_positive` is true, the resulting sum is brought to host and asserted to be > 0.
 */
template <typename DataT, typename IndexT, typename Accessor>
void weightSum(
  raft::resources const& handle,
  raft::mdspan<const DataT, raft::vector_extent<IndexT>, raft::layout_right, Accessor> weight,
  raft::device_scalar_view<DataT> d_wt_sum,
  bool check_positive = true)
{
  if constexpr (std::is_same_v<IndexT, int> && raft::is_device_mdspan_v<decltype(weight)>) {
    weightSum<DataT, int64_t, Accessor>(
      handle,
      raft::make_device_vector_view<const DataT, int64_t>(weight.data_handle(),
                                                          static_cast<int64_t>(weight.extent(0))),
      d_wt_sum,
      check_positive);
  } else {
    auto n_samples = weight.extent(0);
    auto stream    = raft::resource::get_cuda_stream(handle);
    DataT wt_sum_h = DataT{0};

    if constexpr (raft::is_device_mdspan_v<decltype(weight)>) {
      cuvs::core::detail::row_sum(
        handle, weight.data_handle(), d_wt_sum.data_handle(), 1, static_cast<int64_t>(n_samples));
      if (check_positive) {
        raft::copy(&wt_sum_h, d_wt_sum.data_handle(), 1, stream);
        raft::resource::sync_stream(handle);
      }
    } else {
      for (IndexT i = 0; i < n_samples; ++i) {
        wt_sum_h += weight(i);
      }
      raft::copy(d_wt_sum.data_handle(), &wt_sum_h, 1, stream);
    }
    if (check_positive) {
      RAFT_EXPECTS(wt_sum_h > DataT{0},
                   "invalid parameter (sum of sample weights must be positive)");
    }
  }
}

template <typename IndexT>
IndexT getDataBatchSize(int batch_samples, IndexT n_samples)
{
  auto minVal = std::min(static_cast<IndexT>(batch_samples), n_samples);
  return (minVal == 0) ? n_samples : minVal;
}

template <typename IndexT>
IndexT getCentroidsBatchSize(int batch_centroids, IndexT n_local_clusters)
{
  auto minVal = std::min(static_cast<IndexT>(batch_centroids), n_local_clusters);
  return (minVal == 0) ? n_local_clusters : minVal;
}

template <typename DataT, typename IndexT>
cuvs::distance::detail::Top1nnPlan<IndexT> probe_kmeans_top_1_nn(
  raft::resources const& handle,
  const DataT* X,
  const DataT* centroids,
  IndexT n_samples,
  IndexT n_clusters,
  IndexT n_features,
  cuvs::distance::DistanceType metric,
  int batch_samples,
  int batch_centroids,
  cuvs::distance::detail::Top1nnBackend backend,
  bool store_indices = true)
{
  cuvs::distance::detail::Top1nnTuning tuning{};
  tuning.unfused.row_tile = static_cast<std::size_t>(std::min(
    getDataBatchSize(batch_samples, n_samples), static_cast<IndexT>(tuning.unfused.row_tile)));
  tuning.unfused.candidate_tile =
    static_cast<std::size_t>(std::min(getCentroidsBatchSize(batch_centroids, n_clusters),
                                      static_cast<IndexT>(tuning.unfused.candidate_tile)));
  return cuvs::distance::probe_top_1_nn(handle,
                                        X,
                                        centroids,
                                        n_samples,
                                        n_clusters,
                                        n_features,
                                        tuning,
                                        metric,
                                        backend,
                                        store_indices);
}

struct StridedKeyIterator {
  using difference_type   = std::ptrdiff_t;
  using value_type        = int64_t;
  using pointer           = const int64_t*;
  using reference         = int64_t;
  using iterator_category = std::random_access_iterator_tag;

  const char* base;
  std::ptrdiff_t stride_bytes;
  bool is_64bit;

  StridedKeyIterator operator+(std::ptrdiff_t n) const
  {
    return {base + n * stride_bytes, stride_bytes, is_64bit};
  }
};

template <typename DataT>
void reduce_strided_weighted_distances(raft::resources const& handle,
                                       const char* dist_base,
                                       std::ptrdiff_t dist_stride_bytes,
                                       const DataT* weights,
                                       bool square_distance,
                                       int64_t size,
                                       rmm::device_uvector<char>& workspace,
                                       raft::device_scalar_view<DataT> cluster_cost)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  (void)workspace;
  if constexpr (std::is_same_v<DataT, float>) {
    launch_reduce_weighted_dist_f32(dist_base,
                                    dist_stride_bytes,
                                    weights,
                                    square_distance,
                                    size,
                                    cluster_cost.data_handle(),
                                    stream);
  } else {
    launch_reduce_weighted_dist_f64(dist_base,
                                    dist_stride_bytes,
                                    weights,
                                    square_distance,
                                    size,
                                    cluster_cost.data_handle(),
                                    stream);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename InputIterator,
          typename OutputT,
          typename UnaryOp,
          typename ReductionOp,
          typename IndexT = int>
void computeClusterCost(raft::resources const& handle,
                        InputIterator minClusterDistance,
                        IndexT n_samples,
                        rmm::device_uvector<char>& workspace,
                        raft::device_scalar_view<OutputT> clusterCost,
                        UnaryOp /*op*/,
                        ReductionOp /*reduction_op*/)
{
  static_assert(
    std::is_same_v<UnaryOp, raft::identity_op> && std::is_same_v<ReductionOp, raft::add_op>,
    "computeClusterCost expects identity_op + add_op");
  reduce_strided_weighted_distances<OutputT>(handle,
                                             reinterpret_cast<const char*>(minClusterDistance),
                                             static_cast<std::ptrdiff_t>(sizeof(OutputT)),
                                             nullptr,
                                             false,
                                             static_cast<int64_t>(n_samples),
                                             workspace,
                                             clusterCost);
}

template <typename InputT,
          typename OutputT,
          typename UnaryOp,
          typename ReductionOp,
          typename IndexT = int>
void computeClusterCost(raft::resources const& handle,
                        raft::device_vector_view<InputT, IndexT> minClusterDistance,
                        rmm::device_uvector<char>& workspace,
                        raft::device_scalar_view<OutputT> clusterCost,
                        UnaryOp op,
                        ReductionOp reduction_op)
{
  computeClusterCost(handle,
                     minClusterDistance.data_handle(),
                     minClusterDistance.extent(0),
                     workspace,
                     clusterCost,
                     op,
                     reduction_op);
}

template <typename DataT, typename IndexT>
void weightAndComputeClusterCost(
  raft::resources const& handle,
  const MinClusterAndDistanceResult<DataT, IndexT>& minClusterAndDistance,
  raft::device_vector_view<const DataT, IndexT> weights,
  cuvs::distance::DistanceType metric,
  rmm::device_uvector<char>& workspace,
  raft::device_scalar_view<DataT> clusterCost)
{
  const bool square_distance = (metric == cuvs::distance::DistanceType::L2SqrtExpanded);
  const auto n_samples       = static_cast<int64_t>(minClusterAndDistance.size());
  minClusterAndDistance.visit_native(
    [&](const auto*, const DataT* distances) {
      reduce_strided_weighted_distances<DataT>(handle,
                                               reinterpret_cast<const char*>(distances),
                                               static_cast<std::ptrdiff_t>(sizeof(DataT)),
                                               weights.data_handle(),
                                               square_distance,
                                               n_samples,
                                               workspace,
                                               clusterCost);
    },
    [&](const raft::KeyValuePair<IndexT, DataT>* kvp) {
      using KvpT = raft::KeyValuePair<IndexT, DataT>;
      reduce_strided_weighted_distances<DataT>(
        handle,
        reinterpret_cast<const char*>(kvp) + offsetof(KvpT, value),
        static_cast<std::ptrdiff_t>(sizeof(KvpT)),
        weights.data_handle(),
        square_distance,
        n_samples,
        workspace,
        clusterCost);
    });
}

template <typename DataT, typename IndexT>
void sampleCentroids(raft::resources const& handle,
                     raft::device_matrix_view<const DataT, IndexT> X,
                     raft::device_vector_view<DataT, IndexT> minClusterDistance,
                     raft::device_vector_view<uint8_t, IndexT> isSampleCentroid,
                     SamplingOp<DataT, IndexT>& select_op,
                     rmm::device_uvector<DataT>& inRankCp,
                     rmm::device_uvector<char>& workspace)
{
  if constexpr (std::is_same_v<IndexT, int>) {
    SamplingOp<DataT, int64_t> op64(select_op.cluster_cost,
                                    select_op.oversampling_factor,
                                    static_cast<int64_t>(select_op.n_clusters),
                                    select_op.rnd,
                                    select_op.flag);
    sampleCentroids<DataT, int64_t>(
      handle,
      raft::make_device_matrix_view<const DataT, int64_t>(
        X.data_handle(), static_cast<int64_t>(X.extent(0)), static_cast<int64_t>(X.extent(1))),
      raft::make_device_vector_view<DataT, int64_t>(
        minClusterDistance.data_handle(), static_cast<int64_t>(minClusterDistance.extent(0))),
      raft::make_device_vector_view<uint8_t, int64_t>(
        isSampleCentroid.data_handle(), static_cast<int64_t>(isSampleCentroid.extent(0))),
      op64,
      inRankCp,
      workspace);
    return;
  } else {
    cudaStream_t stream           = raft::resource::get_cuda_stream(handle).get();
    const int64_t n_local_samples = static_cast<int64_t>(X.extent(0));
    const int64_t n_features      = static_cast<int64_t>(X.extent(1));
    rmm::device_uvector<int64_t> selected_keys(n_local_samples, stream);
    rmm::device_scalar<int64_t> nPtsSampled(stream);

    if constexpr (std::is_same_v<DataT, float>) {
      launch_select_sampled_f32(minClusterDistance.data_handle(),
                                select_op.rnd,
                                select_op.flag,
                                select_op.cluster_cost,
                                select_op.oversampling_factor,
                                static_cast<int64_t>(select_op.n_clusters),
                                n_local_samples,
                                selected_keys.data(),
                                nPtsSampled.data(),
                                stream);
    } else {
      launch_select_sampled_f64(minClusterDistance.data_handle(),
                                select_op.rnd,
                                select_op.flag,
                                select_op.cluster_cost,
                                select_op.oversampling_factor,
                                static_cast<int64_t>(select_op.n_clusters),
                                n_local_samples,
                                selected_keys.data(),
                                nPtsSampled.data(),
                                stream);
    }
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    const int64_t nPtsSampled_h = nPtsSampled.value(stream);
    inRankCp.resize(static_cast<std::size_t>(nPtsSampled_h * n_features), stream);
    if (nPtsSampled_h > 0) {
      cuvs::core::detail::gather_rows_device(
        handle,
        X,
        raft::make_device_vector_view<const int64_t, int64_t>(selected_keys.data(), nPtsSampled_h),
        raft::make_device_matrix_view<DataT, int64_t>(inRankCp.data(), nPtsSampled_h, n_features));
    }
  }
}

template <typename DataT, typename IndexT>
void pairwise_distance_kmeans(raft::resources const& handle,
                              raft::device_matrix_view<const DataT, IndexT> X,
                              raft::device_matrix_view<const DataT, IndexT> centroids,
                              raft::device_matrix_view<DataT, IndexT> pairwiseDistance,
                              cuvs::distance::DistanceType metric)
{
  auto n_samples  = X.extent(0);
  auto n_features = X.extent(1);
  auto n_clusters = centroids.extent(0);

  ASSERT(X.extent(1) == centroids.extent(1),
         "# features in dataset and centroids are different (must be same)");

  if (metric != cuvs::distance::DistanceType::L2Expanded &&
      metric != cuvs::distance::DistanceType::L2SqrtExpanded) {
    RAFT_FAIL("kmeans requires L2Expanded or L2SqrtExpanded distance, have %i",
              static_cast<int>(metric));
  }
  auto x_i64 = raft::make_device_matrix_view<const DataT, int64_t, raft::layout_c_contiguous>(
    X.data_handle(), static_cast<int64_t>(n_samples), static_cast<int64_t>(n_features));
  auto c_i64 = raft::make_device_matrix_view<const DataT, int64_t, raft::layout_c_contiguous>(
    centroids.data_handle(), static_cast<int64_t>(n_clusters), static_cast<int64_t>(n_features));
  auto d_i64 = raft::make_device_matrix_view<DataT, int64_t, raft::layout_c_contiguous>(
    pairwiseDistance.data_handle(),
    static_cast<int64_t>(n_samples),
    static_cast<int64_t>(n_clusters));
  cuvs::distance::pairwise_distance(handle, x_i64, c_i64, d_i64, metric);
}

// shuffle and randomly select 'n_samples_to_gather' from input 'in' and stores
// in 'out' does not modify the input
template <typename DataT, typename IndexT>
void shuffleAndGather(raft::resources const& handle,
                      raft::device_matrix_view<const DataT, IndexT> in,
                      raft::device_matrix_view<DataT, IndexT> out,
                      uint32_t n_samples_to_gather,
                      uint64_t seed)
{
  if constexpr (std::is_same_v<IndexT, int>) {
    shuffleAndGather<DataT, int64_t>(
      handle,
      raft::make_device_matrix_view<const DataT, int64_t>(
        in.data_handle(), static_cast<int64_t>(in.extent(0)), static_cast<int64_t>(in.extent(1))),
      raft::make_device_matrix_view<DataT, int64_t>(out.data_handle(),
                                                    static_cast<int64_t>(out.extent(0)),
                                                    static_cast<int64_t>(out.extent(1))),
      n_samples_to_gather,
      seed);
  } else {
    if (n_samples_to_gather == 0) { return; }
    raft::random::RngState rng_state(seed);
    auto out_slice =
      raft::make_device_matrix_view<DataT, int64_t>(out.data_handle(),
                                                    static_cast<int64_t>(n_samples_to_gather),
                                                    static_cast<int64_t>(out.extent(1)));
    cuvs::core::detail::sample_rows(handle, rng_state, in, out_slice);
  }
}

// Calculates the nearest centroid and distance for every sample in X. The result owns no storage;
// its pointers refer to backend-native data in output_storage.
template <typename DataT, typename IndexT>
MinClusterAndDistanceResult<DataT, IndexT> minClusterAndDistanceCompute(
  raft::resources const& handle,
  raft::device_matrix_view<const DataT, IndexT> X,
  raft::device_matrix_view<const DataT, IndexT> centroids,
  rmm::device_uvector<char>& output_storage,
  raft::device_vector_view<const DataT, IndexT> L2NormX,  // if empty, compute here
  rmm::device_uvector<DataT>& L2NormBuf_OR_DistBuf,
  cuvs::distance::DistanceType metric,
  int batch_samples,
  int batch_centroids,
  rmm::device_uvector<char>& workspace,
  std::optional<raft::device_vector_view<const DataT, IndexT>> Tf32NormX = std::nullopt,
  cuvs::distance::detail::Top1nnBackend backend = cuvs::distance::detail::Top1nnBackend::Auto,
  // Required (and only used) with Top1nnBackend::Cagra: index built over `centroids`.
  const cuvs::distance::detail::top_1_nn_cagra_index* ann_index = nullptr,
  bool need_compute_distance                                    = true);

#define EXTERN_TEMPLATE_MIN_CLUSTER_AND_DISTANCE(DataT, IndexT)   \
  extern template MinClusterAndDistanceResult<DataT, IndexT>      \
  minClusterAndDistanceCompute<DataT, IndexT>(                    \
    raft::resources const&,                                       \
    raft::device_matrix_view<const DataT, IndexT>,                \
    raft::device_matrix_view<const DataT, IndexT>,                \
    rmm::device_uvector<char>&,                                   \
    raft::device_vector_view<const DataT, IndexT>,                \
    rmm::device_uvector<DataT>&,                                  \
    cuvs::distance::DistanceType,                                 \
    int,                                                          \
    int,                                                          \
    rmm::device_uvector<char>&,                                   \
    std::optional<raft::device_vector_view<const DataT, IndexT>>, \
    cuvs::distance::detail::Top1nnBackend,                        \
    const cuvs::distance::detail::top_1_nn_cagra_index*,          \
    bool);

EXTERN_TEMPLATE_MIN_CLUSTER_AND_DISTANCE(float, int64_t)
EXTERN_TEMPLATE_MIN_CLUSTER_AND_DISTANCE(float, int)
EXTERN_TEMPLATE_MIN_CLUSTER_AND_DISTANCE(double, int64_t)
EXTERN_TEMPLATE_MIN_CLUSTER_AND_DISTANCE(double, int)

#undef EXTERN_TEMPLATE_MIN_CLUSTER_AND_DISTANCE

template <typename DataT, typename IndexT>
void minClusterDistanceCompute(
  raft::resources const& handle,
  raft::device_matrix_view<const DataT, IndexT> X,
  raft::device_matrix_view<DataT, IndexT> centroids,
  raft::device_vector_view<DataT, IndexT> minClusterDistance,
  raft::device_vector_view<const DataT, IndexT> L2NormX,
  rmm::device_uvector<DataT>& L2NormBuf_OR_DistBuf,
  cuvs::distance::DistanceType metric,
  int batch_samples,
  int batch_centroids,
  rmm::device_uvector<char>& workspace,
  std::optional<raft::device_vector_view<const DataT, IndexT>> Tf32NormX = std::nullopt,
  bool accurate_distances                                                = false);

#define EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE(DataT, IndexT)       \
  extern template void minClusterDistanceCompute<DataT, IndexT>(  \
    raft::resources const& handle,                                \
    raft::device_matrix_view<const DataT, IndexT> X,              \
    raft::device_matrix_view<DataT, IndexT> centroids,            \
    raft::device_vector_view<DataT, IndexT> minClusterDistance,   \
    raft::device_vector_view<const DataT, IndexT> L2NormX,        \
    rmm::device_uvector<DataT>& L2NormBuf_OR_DistBuf,             \
    cuvs::distance::DistanceType metric,                          \
    int batch_samples,                                            \
    int batch_centroids,                                          \
    rmm::device_uvector<char>& workspace,                         \
    std::optional<raft::device_vector_view<const DataT, IndexT>>, \
    bool accurate_distances);

EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE(float, int64_t)
EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE(double, int64_t)
EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE(float, int)
EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE(double, int)

#undef EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE

template <typename DataT, typename IndexT>
void countSamplesInCluster(raft::resources const& handle,
                           const cuvs::cluster::kmeans::params& params,
                           raft::device_matrix_view<const DataT, IndexT> X,
                           raft::device_vector_view<const DataT, IndexT> L2NormX,
                           raft::device_matrix_view<DataT, IndexT> centroids,
                           rmm::device_uvector<char>& workspace,
                           raft::device_vector_view<DataT, IndexT> sampleCountInCluster)
{
  if constexpr (std::is_same_v<IndexT, int>) {
    countSamplesInCluster<DataT, int64_t>(
      handle,
      params,
      raft::make_device_matrix_view<const DataT, int64_t>(
        X.data_handle(), static_cast<int64_t>(X.extent(0)), static_cast<int64_t>(X.extent(1))),
      raft::make_device_vector_view<const DataT, int64_t>(L2NormX.data_handle(),
                                                          static_cast<int64_t>(L2NormX.extent(0))),
      raft::make_device_matrix_view<DataT, int64_t>(centroids.data_handle(),
                                                    static_cast<int64_t>(centroids.extent(0)),
                                                    static_cast<int64_t>(centroids.extent(1))),
      workspace,
      raft::make_device_vector_view<DataT, int64_t>(
        sampleCountInCluster.data_handle(), static_cast<int64_t>(sampleCountInCluster.extent(0))));
  } else {
    cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
    auto n_samples      = X.extent(0);
    auto n_clusters     = centroids.extent(0);

    rmm::device_uvector<char> output_storage(0, stream);
    rmm::device_uvector<DataT> L2NormBuf_OR_DistBuf(0, stream);

    const auto result = cuvs::cluster::kmeans::detail::minClusterAndDistanceCompute(
      handle,
      X,
      (raft::device_matrix_view<const DataT, IndexT>)centroids,
      output_storage,
      L2NormX,
      L2NormBuf_OR_DistBuf,
      params.metric,
      params.batch_samples,
      params.batch_centroids,
      workspace);

    auto mr = raft::resource::get_workspace_resource_ref(handle);
    result.visit_native(
      [&](const IndexT* labels, const auto*) {
        cuvs::core::detail::histogram_even(stream,
                                           mr,
                                           labels,
                                           sampleCountInCluster.data_handle(),
                                           static_cast<int>(n_clusters),
                                           static_cast<int64_t>(n_samples),
                                           &workspace);
      },
      [&](const raft::KeyValuePair<IndexT, DataT>* kvp) {
        using KvpT = raft::KeyValuePair<IndexT, DataT>;
        static_assert(offsetof(KvpT, key) == 0);
        cuvs::core::detail::histogram_even_strided<IndexT>(
          stream,
          mr,
          kvp,
          sizeof(raft::KeyValuePair<IndexT, DataT>),
          sampleCountInCluster.data_handle(),
          static_cast<int>(n_clusters),
          static_cast<int64_t>(n_samples),
          &workspace);
      });
  }
}

template <typename DataT, typename IndexT>
void compute_centroid_adjustments(
  raft::resources const& handle,
  raft::device_matrix_view<const DataT, IndexT, raft::row_major> X,
  raft::device_vector_view<const DataT, IndexT> sample_weights,
  StridedKeyIterator cluster_labels,
  IndexT n_clusters,
  raft::device_matrix_view<DataT, IndexT, raft::row_major> centroid_sums,
  raft::device_vector_view<DataT, IndexT> weight_per_cluster,
  rmm::device_uvector<char>& /*workspace*/,
  bool reset_sums = true)
{
  cudaStream_t stream      = raft::resource::get_cuda_stream(handle).get();
  const int64_t n_samples  = static_cast<int64_t>(X.extent(0));
  const int64_t n_features = static_cast<int64_t>(X.extent(1));
  const int64_t n_k        = static_cast<int64_t>(n_clusters);

  constexpr int kDataKind = std::is_same_v<DataT, float> ? 0 : 1;
  reduce_rows_by_key_pure_cuda<kDataKind, DataT>(X.data_handle(),
                                                 n_features,
                                                 cluster_labels.base,
                                                 cluster_labels.stride_bytes,
                                                 cluster_labels.is_64bit,
                                                 sample_weights.data_handle(),
                                                 n_samples,
                                                 n_features,
                                                 n_k,
                                                 centroid_sums.data_handle(),
                                                 stream,
                                                 reset_sums,
                                                 false);

  if constexpr (std::is_same_v<DataT, float>) {
    launch_reduce_cols_by_key_f32(sample_weights.data_handle(),
                                  cluster_labels.base,
                                  cluster_labels.stride_bytes,
                                  cluster_labels.is_64bit,
                                  n_samples,
                                  n_k,
                                  weight_per_cluster.data_handle(),
                                  reset_sums,
                                  stream);
  } else {
    launch_reduce_cols_by_key_f64(sample_weights.data_handle(),
                                  cluster_labels.base,
                                  cluster_labels.stride_bytes,
                                  cluster_labels.is_64bit,
                                  n_samples,
                                  n_k,
                                  weight_per_cluster.data_handle(),
                                  reset_sums,
                                  stream);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataT, typename IndexT>
void finalize_centroids(raft::resources const& handle,
                        raft::device_matrix_view<const DataT, IndexT> centroid_sums,
                        raft::device_vector_view<const DataT, IndexT> weight_per_cluster,
                        raft::device_matrix_view<const DataT, IndexT> old_centroids,
                        raft::device_matrix_view<DataT, IndexT> new_centroids)
{
  if constexpr (std::is_same_v<IndexT, int>) {
    finalize_centroids<DataT, int64_t>(
      handle,
      raft::make_device_matrix_view<const DataT, int64_t>(
        centroid_sums.data_handle(),
        static_cast<int64_t>(centroid_sums.extent(0)),
        static_cast<int64_t>(centroid_sums.extent(1))),
      raft::make_device_vector_view<const DataT, int64_t>(
        weight_per_cluster.data_handle(), static_cast<int64_t>(weight_per_cluster.extent(0))),
      raft::make_device_matrix_view<const DataT, int64_t>(
        old_centroids.data_handle(),
        static_cast<int64_t>(old_centroids.extent(0)),
        static_cast<int64_t>(old_centroids.extent(1))),
      raft::make_device_matrix_view<DataT, int64_t>(new_centroids.data_handle(),
                                                    static_cast<int64_t>(new_centroids.extent(0)),
                                                    static_cast<int64_t>(new_centroids.extent(1))));
  } else {
    cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
    if constexpr (std::is_same_v<DataT, float>) {
      launch_finalize_centroids_f32(centroid_sums.data_handle(),
                                    weight_per_cluster.data_handle(),
                                    old_centroids.data_handle(),
                                    new_centroids.data_handle(),
                                    static_cast<int64_t>(centroid_sums.extent(0)),
                                    static_cast<int64_t>(centroid_sums.extent(1)),
                                    stream);
    } else {
      launch_finalize_centroids_f64(centroid_sums.data_handle(),
                                    weight_per_cluster.data_handle(),
                                    old_centroids.data_handle(),
                                    new_centroids.data_handle(),
                                    static_cast<int64_t>(centroid_sums.extent(0)),
                                    static_cast<int64_t>(centroid_sums.extent(1)),
                                    stream);
    }
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

template <typename DataT, typename IndexT>
void compute_centroid_shift(raft::resources const& handle,
                            raft::device_matrix_view<const DataT, IndexT> old_centroids,
                            raft::device_matrix_view<const DataT, IndexT> new_centroids,
                            raft::device_scalar_view<DataT> sqrd_norm_out)
{
  if constexpr (std::is_same_v<IndexT, int>) {
    compute_centroid_shift<DataT, int64_t>(handle,
                                           raft::make_device_matrix_view<const DataT, int64_t>(
                                             old_centroids.data_handle(),
                                             static_cast<int64_t>(old_centroids.extent(0)),
                                             static_cast<int64_t>(old_centroids.extent(1))),
                                           raft::make_device_matrix_view<const DataT, int64_t>(
                                             new_centroids.data_handle(),
                                             static_cast<int64_t>(new_centroids.extent(0)),
                                             static_cast<int64_t>(new_centroids.extent(1))),
                                           sqrd_norm_out);
  } else {
    cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
    if constexpr (std::is_same_v<DataT, float>) {
      launch_sqdiff_sum_f32(old_centroids.data_handle(),
                            new_centroids.data_handle(),
                            static_cast<int64_t>(old_centroids.size()),
                            sqrd_norm_out.data_handle(),
                            stream);
    } else {
      launch_sqdiff_sum_f64(old_centroids.data_handle(),
                            new_centroids.data_handle(),
                            static_cast<int64_t>(old_centroids.size()),
                            sqrd_norm_out.data_handle(),
                            stream);
    }
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

template <typename DataT, typename IndexT>
void process_batch(
  raft::resources const& handle,
  raft::device_matrix_view<const DataT, IndexT> batch_data,
  raft::device_vector_view<const DataT, IndexT> batch_weights,
  raft::device_matrix_view<const DataT, IndexT> centroids,
  cuvs::distance::DistanceType metric,
  int batch_samples_param,
  int batch_centroids_param,
  rmm::device_uvector<char>& output_storage,
  raft::device_vector_view<const DataT, IndexT> L2NormBatch,
  std::optional<raft::device_vector_view<const DataT, IndexT>> Tf32NormBatch,
  rmm::device_uvector<DataT>& L2NormBuf_OR_DistBuf,
  rmm::device_uvector<char>& workspace,
  raft::device_matrix_view<DataT, IndexT> centroid_sums,
  raft::device_vector_view<DataT, IndexT> weight_per_cluster,
  raft::device_scalar_view<DataT> clustering_cost,
  rmm::device_uvector<char>& batch_workspace,
  raft::device_scalar_view<DataT> batch_cost,
  cuvs::distance::detail::Top1nnBackend backend = cuvs::distance::detail::Top1nnBackend::Auto,
  const cuvs::distance::detail::top_1_nn_cagra_index* ann_index = nullptr)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();

  const auto result = minClusterAndDistanceCompute<DataT, IndexT>(handle,
                                                                  batch_data,
                                                                  centroids,
                                                                  output_storage,
                                                                  L2NormBatch,
                                                                  L2NormBuf_OR_DistBuf,
                                                                  metric,
                                                                  batch_samples_param,
                                                                  batch_centroids_param,
                                                                  workspace,
                                                                  Tf32NormBatch,
                                                                  backend,
                                                                  ann_index);

  auto run_adjustments = [&](StridedKeyIterator labels) {
    compute_centroid_adjustments<DataT, int64_t>(
      handle,
      raft::make_device_matrix_view<const DataT, int64_t>(
        batch_data.data_handle(),
        static_cast<int64_t>(batch_data.extent(0)),
        static_cast<int64_t>(batch_data.extent(1))),
      raft::make_device_vector_view<const DataT, int64_t>(
        batch_weights.data_handle(), static_cast<int64_t>(batch_weights.extent(0))),
      labels,
      static_cast<int64_t>(centroid_sums.extent(0)),
      raft::make_device_matrix_view<DataT, int64_t>(centroid_sums.data_handle(),
                                                    static_cast<int64_t>(centroid_sums.extent(0)),
                                                    static_cast<int64_t>(centroid_sums.extent(1))),
      raft::make_device_vector_view<DataT, int64_t>(
        weight_per_cluster.data_handle(), static_cast<int64_t>(weight_per_cluster.extent(0))),
      batch_workspace,
      /*reset_sums=*/false);
  };
  result.visit_native(
    [&](const IndexT* labels, const auto*) {
      run_adjustments(StridedKeyIterator{reinterpret_cast<const char*>(labels),
                                         static_cast<std::ptrdiff_t>(sizeof(IndexT)),
                                         sizeof(IndexT) == 8});
    },
    [&](const raft::KeyValuePair<IndexT, DataT>* kvp) {
      using KvpT = raft::KeyValuePair<IndexT, DataT>;
      static_assert(offsetof(KvpT, key) == 0);
      run_adjustments(StridedKeyIterator{reinterpret_cast<const char*>(kvp),
                                         static_cast<std::ptrdiff_t>(sizeof(KvpT)),
                                         sizeof(IndexT) == 8});
    });
  weightAndComputeClusterCost(handle, result, batch_weights, metric, workspace, batch_cost);
  add_device_arrays<DataT>(clustering_cost.data_handle(),
                           clustering_cost.data_handle(),
                           batch_cost.data_handle(),
                           1,
                           stream);
}

#define EXTERN_TEMPLATE_KMEANS_COMMON(DataT, IndexT)                                               \
  extern template CUVS_EXPORT void compute_row_l2_norms<DataT, IndexT>(                            \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<DataT, IndexT>);                                                      \
  extern template CUVS_EXPORT void                                                                 \
  weightSum<DataT, IndexT, typename raft::device_vector_view<const DataT, IndexT>::accessor_type>( \
    raft::resources const&,                                                                        \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_scalar_view<DataT>,                                                               \
    bool);                                                                                         \
  extern template CUVS_EXPORT void                                                                 \
  computeClusterCost<DataT*, DataT, raft::identity_op, raft::add_op, IndexT>(                      \
    raft::resources const&,                                                                        \
    DataT*,                                                                                        \
    IndexT,                                                                                        \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>,                                                               \
    raft::identity_op,                                                                             \
    raft::add_op);                                                                                 \
  extern template CUVS_EXPORT void                                                                 \
  computeClusterCost<DataT, DataT, raft::identity_op, raft::add_op, IndexT>(                       \
    raft::resources const&,                                                                        \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>,                                                               \
    raft::identity_op,                                                                             \
    raft::add_op);                                                                                 \
  extern template CUVS_EXPORT void weightAndComputeClusterCost<DataT, IndexT>(                     \
    raft::resources const&,                                                                        \
    const MinClusterAndDistanceResult<DataT, IndexT>&,                                             \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    cuvs::distance::DistanceType,                                                                  \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>);                                                              \
  extern template CUVS_EXPORT void sampleCentroids<DataT, IndexT>(                                 \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    raft::device_vector_view<uint8_t, IndexT>,                                                     \
    SamplingOp<DataT, IndexT>&,                                                                    \
    rmm::device_uvector<DataT>&,                                                                   \
    rmm::device_uvector<char>&);                                                                   \
  extern template CUVS_EXPORT void shuffleAndGather<DataT, IndexT>(                                \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    uint32_t,                                                                                      \
    uint64_t);                                                                                     \
  extern template CUVS_EXPORT void countSamplesInCluster<DataT, IndexT>(                           \
    raft::resources const&,                                                                        \
    const cuvs::cluster::kmeans::params&,                                                          \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_vector_view<DataT, IndexT>);                                                      \
  extern template CUVS_EXPORT void finalize_centroids<DataT, IndexT>(                              \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<DataT, IndexT>);                                                      \
  extern template CUVS_EXPORT void compute_centroid_shift<DataT, IndexT>(                          \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_scalar_view<DataT>);                                                              \
  extern template CUVS_EXPORT void process_batch<DataT, IndexT>(                                   \
    raft::resources const&,                                                                        \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    raft::device_matrix_view<const DataT, IndexT>,                                                 \
    cuvs::distance::DistanceType,                                                                  \
    int,                                                                                           \
    int,                                                                                           \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_vector_view<const DataT, IndexT>,                                                 \
    std::optional<raft::device_vector_view<const DataT, IndexT>>,                                  \
    rmm::device_uvector<DataT>&,                                                                   \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_matrix_view<DataT, IndexT>,                                                       \
    raft::device_vector_view<DataT, IndexT>,                                                       \
    raft::device_scalar_view<DataT>,                                                               \
    rmm::device_uvector<char>&,                                                                    \
    raft::device_scalar_view<DataT>,                                                               \
    cuvs::distance::detail::Top1nnBackend,                                                         \
    const cuvs::distance::detail::top_1_nn_cagra_index*);

#ifndef CUVS_KMEANS_COMMON_INST_FLOAT
EXTERN_TEMPLATE_KMEANS_COMMON(float, int)
EXTERN_TEMPLATE_KMEANS_COMMON(float, int64_t)
#endif

#ifndef CUVS_KMEANS_COMMON_INST_DOUBLE
EXTERN_TEMPLATE_KMEANS_COMMON(double, int)
EXTERN_TEMPLATE_KMEANS_COMMON(double, int64_t)
#endif

#undef EXTERN_TEMPLATE_KMEANS_COMMON

}  // namespace cuvs::cluster::kmeans::detail
