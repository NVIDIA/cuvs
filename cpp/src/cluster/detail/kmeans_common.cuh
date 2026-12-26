/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../distance/distance.cuh"
#include "../../distance/top_1_nn.cuh"
#include <cstdint>
#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/distance/distance.hpp>

#include "../../core/detail/shared_primitives.hpp"
#include <raft/core/copy.cuh>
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
#include <raft/linalg/map.cuh>
#include <raft/linalg/map_then_reduce.cuh>
#include <raft/linalg/reduce_cols_by_key.cuh>
#include <raft/linalg/reduce_rows_by_key.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include "../../core/detail/histogram_helpers.hpp"
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cub/iterator/arg_index_input_iterator.cuh>
#include <cuda.h>
#include <cuda/iterator>

#include <raft/linalg/add.cuh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <ctime>
#include <iterator>
#include <optional>
#include <random>
#include <type_traits>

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

  CUB_RUNTIME_FUNCTION __forceinline__
  SamplingOp(DataT c, double l, IndexT k, DataT* rand, uint8_t* ptr)
    : cluster_cost(c), oversampling_factor(l), n_clusters(k), rnd(rand), flag(ptr)
  {
  }

  __host__ __device__ __forceinline__ bool operator()(
    const raft::KeyValuePair<ptrdiff_t, DataT>& a) const
  {
    DataT prob_threshold = (DataT)rnd[a.key];

    DataT prob_x = ((oversampling_factor * n_clusters * a.value) / cluster_cost);

    return !flag[a.key] && (prob_x > prob_threshold);
  }
};

template <typename DataT, typename IndexT>
using MinClusterAndDistanceResult = cuvs::distance::Top1nnResultView<DataT, IndexT>;

template <typename LabelT, typename IndexT, typename IndicesIterator>
struct CopyClusterLabelOp {
  IndicesIterator indices;

  __device__ LabelT operator()(IndexT offset) const { return static_cast<LabelT>(indices[offset]); }
};

template <bool SquareDistance, typename DataT, typename IndexT, typename DistanceIterator>
struct WeightedDistanceOp {
  DistanceIterator distances;
  const DataT* weights;  // nullptr: every weight is effectively 1

  __device__ DataT operator()(IndexT offset) const
  {
    auto distance = static_cast<DataT>(distances[offset]);
    if constexpr (SquareDistance) { distance *= distance; }
    return weights == nullptr ? distance : distance * weights[offset];
  }
};

template <typename LabelT, typename DataT, typename IndexT>
void copyClusterLabels(raft::resources const& handle,
                       const MinClusterAndDistanceResult<DataT, IndexT>& result,
                       LabelT* labels)
{
  auto labels_view = raft::make_device_vector_view<LabelT, IndexT>(labels, result.size());
  result.visit_indices([&](auto indices) {
    using IndicesIterator = decltype(indices);
    raft::linalg::map_offset(
      handle, labels_view, CopyClusterLabelOp<LabelT, IndexT, IndicesIterator>{indices});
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

template <typename DataT>
__device__ const DataT kUnitWeight = DataT{1};

template <typename DataT>
struct StridedWeightedDistanceOp {
  const char* dist_base;
  std::ptrdiff_t dist_stride_bytes;
  const char* weight_base;
  std::ptrdiff_t weight_stride_bytes;
  bool square_distance;

  __device__ __forceinline__ DataT operator()(int64_t offset) const
  {
    DataT d = *reinterpret_cast<const DataT*>(dist_base + offset * dist_stride_bytes);
    d       = square_distance ? (d * d) : d;
    DataT w = *reinterpret_cast<const DataT*>(weight_base + offset * weight_stride_bytes);
    return d * w;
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
  cudaStream_t stream     = raft::resource::get_cuda_stream(handle).get();
  const char* w_base      = reinterpret_cast<const char*>(weights);
  std::ptrdiff_t w_stride = static_cast<std::ptrdiff_t>(sizeof(DataT));
  if (weights == nullptr) {
    void* unit_ptr = nullptr;
    RAFT_CUDA_TRY(cudaGetSymbolAddress(&unit_ptr, kUnitWeight<DataT>));
    w_base   = static_cast<const char*>(unit_ptr);
    w_stride = 0;
  }
  auto itr =
    cuda::transform_iterator(cuda::counting_iterator<int64_t>(0),
                             StridedWeightedDistanceOp<DataT>{
                               dist_base, dist_stride_bytes, w_base, w_stride, square_distance});

  size_t temp_storage_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceReduce::Reduce(nullptr,
                                          temp_storage_bytes,
                                          itr,
                                          cluster_cost.data_handle(),
                                          size,
                                          raft::add_op{},
                                          DataT{},
                                          stream));

  workspace.resize(temp_storage_bytes, stream);

  RAFT_CUDA_TRY(cub::DeviceReduce::Reduce(workspace.data(),
                                          temp_storage_bytes,
                                          itr,
                                          cluster_cost.data_handle(),
                                          size,
                                          raft::add_op{},
                                          DataT{},
                                          stream));
}

template <typename InputIterator,
          typename OutputT,
          typename MainOpT,
          typename ReductionOpT,
          typename IndexT = int>
void computeClusterCost(raft::resources const& handle,
                        InputIterator input,
                        IndexT size,
                        rmm::device_uvector<char>& workspace,
                        raft::device_scalar_view<OutputT> clusterCost,
                        MainOpT main_op,
                        ReductionOpT reduction_op)
{
  if constexpr (std::is_same_v<IndexT, int>) {
    computeClusterCost<InputIterator, OutputT, MainOpT, ReductionOpT, int64_t>(
      handle, input, static_cast<int64_t>(size), workspace, clusterCost, main_op, reduction_op);
  } else if constexpr ((std::is_same_v<InputIterator, OutputT*> ||
                        std::is_same_v<InputIterator, const OutputT*>) &&
                       std::is_same_v<MainOpT, raft::identity_op> &&
                       std::is_same_v<ReductionOpT, raft::add_op>) {
    reduce_strided_weighted_distances<OutputT>(handle,
                                               reinterpret_cast<const char*>(input),
                                               static_cast<std::ptrdiff_t>(sizeof(OutputT)),
                                               nullptr,
                                               false,
                                               static_cast<int64_t>(size),
                                               workspace,
                                               clusterCost);
  } else {
    cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
    cuda::transform_iterator itr(input, main_op);

    size_t temp_storage_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceReduce::Reduce(nullptr,
                                            temp_storage_bytes,
                                            itr,
                                            clusterCost.data_handle(),
                                            size,
                                            reduction_op,
                                            OutputT(),
                                            stream));

    workspace.resize(temp_storage_bytes, stream);

    RAFT_CUDA_TRY(cub::DeviceReduce::Reduce(workspace.data(),
                                            temp_storage_bytes,
                                            itr,
                                            clusterCost.data_handle(),
                                            size,
                                            reduction_op,
                                            OutputT(),
                                            stream));
  }
}

template <typename InputT,
          typename OutputT,
          typename MainOpT,
          typename ReductionOpT,
          typename IndexT = int>
void computeClusterCost(raft::resources const& handle,
                        raft::device_vector_view<InputT, IndexT> minClusterDistance,
                        rmm::device_uvector<char>& workspace,
                        raft::device_scalar_view<OutputT> clusterCost,
                        MainOpT main_op,
                        ReductionOpT reduction_op)
{
  computeClusterCost(handle,
                     minClusterDistance.data_handle(),
                     minClusterDistance.size(),
                     workspace,
                     clusterCost,
                     main_op,
                     reduction_op);
}

template <typename DataT, typename IndexT>
void weightAndComputeClusterCost(raft::resources const& handle,
                                 const MinClusterAndDistanceResult<DataT, IndexT>& result,
                                 raft::device_vector_view<const DataT, IndexT> weights,
                                 cuvs::distance::DistanceType metric,
                                 rmm::device_uvector<char>& workspace,
                                 raft::device_scalar_view<DataT> cluster_cost)
{
  const bool square_distance = (metric == cuvs::distance::DistanceType::L2SqrtExpanded);
  result.visit_native(
    [&](const IndexT*, const auto* distances) {
      using DistT = std::remove_cv_t<std::remove_pointer_t<decltype(distances)>>;
      static_assert(std::is_same_v<DistT, DataT>,
                    "kmeans weightAndComputeClusterCost expects native DataT distances");
      reduce_strided_weighted_distances<DataT>(handle,
                                               reinterpret_cast<const char*>(distances),
                                               static_cast<std::ptrdiff_t>(sizeof(DataT)),
                                               weights.data_handle(),
                                               square_distance,
                                               static_cast<int64_t>(result.size()),
                                               workspace,
                                               cluster_cost);
    },
    [&](const raft::KeyValuePair<IndexT, DataT>* kvp) {
      using KvpT = raft::KeyValuePair<IndexT, DataT>;
      reduce_strided_weighted_distances<DataT>(
        handle,
        reinterpret_cast<const char*>(kvp) + offsetof(KvpT, value),
        static_cast<std::ptrdiff_t>(sizeof(KvpT)),
        weights.data_handle(),
        square_distance,
        static_cast<int64_t>(result.size()),
        workspace,
        cluster_cost);
    });
}

template <typename DataT>
__global__ void extract_sampled_keys_and_flag_kernel(
  const raft::KeyValuePair<ptrdiff_t, DataT>* __restrict__ sampled,
  uint8_t* __restrict__ is_sample_centroid,
  int64_t* __restrict__ keys_out,
  int64_t n)
{
  int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    int64_t key             = static_cast<int64_t>(sampled[idx].key);
    is_sample_centroid[key] = 1;
    keys_out[idx]           = key;
  }
}

template <typename DataT>
__global__ void finalize_centroids_kernel(const DataT* __restrict__ centroid_sums,
                                          const DataT* __restrict__ weight_per_cluster,
                                          const DataT* __restrict__ old_centroids,
                                          DataT* __restrict__ new_centroids,
                                          int64_t n_clusters,
                                          int64_t n_features)
{
  int64_t total = n_clusters * n_features;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    int64_t k          = idx / n_features;
    DataT w            = weight_per_cluster[k];
    new_centroids[idx] = (w == DataT{0}) ? old_centroids[idx] : (centroid_sums[idx] / w);
  }
}

struct StridedKeyIterator {
  using iterator_category = std::random_access_iterator_tag;
  using value_type        = int64_t;
  using difference_type   = std::ptrdiff_t;
  using pointer           = void;
  using reference         = int64_t;

  const char* base;
  std::ptrdiff_t stride_bytes;
  bool is_64bit;

  __host__ __device__ __forceinline__ int64_t operator[](int64_t idx) const
  {
    const char* p = base + idx * stride_bytes;
    return is_64bit ? *reinterpret_cast<const int64_t*>(p)
                    : static_cast<int64_t>(*reinterpret_cast<const int*>(p));
  }

  __host__ __device__ __forceinline__ StridedKeyIterator operator+(std::ptrdiff_t n) const
  {
    return StridedKeyIterator{base + n * stride_bytes, stride_bytes, is_64bit};
  }
};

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
    SamplingOp<DataT, int64_t> select_op_i64(select_op.cluster_cost,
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
      select_op_i64,
      inRankCp,
      workspace);
  } else {
    cudaStream_t stream  = raft::resource::get_cuda_stream(handle).get();
    auto n_local_samples = X.extent(0);
    auto n_features      = X.extent(1);

    auto nSelected = raft::make_device_scalar<IndexT>(handle, 0);
    cub::ArgIndexInputIterator<DataT*> ip_itr(minClusterDistance.data_handle());
    auto sampledMinClusterDistance =
      raft::make_device_vector<raft::KeyValuePair<ptrdiff_t, DataT>, IndexT>(handle,
                                                                             n_local_samples);
    size_t temp_storage_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceSelect::If(nullptr,
                                        temp_storage_bytes,
                                        ip_itr,
                                        sampledMinClusterDistance.data_handle(),
                                        nSelected.data_handle(),
                                        n_local_samples,
                                        select_op,
                                        stream));

    workspace.resize(temp_storage_bytes, stream);

    RAFT_CUDA_TRY(cub::DeviceSelect::If(workspace.data(),
                                        temp_storage_bytes,
                                        ip_itr,
                                        sampledMinClusterDistance.data_handle(),
                                        nSelected.data_handle(),
                                        n_local_samples,
                                        select_op,
                                        stream));

    IndexT nPtsSampledInRank = 0;
    raft::copy(handle,
               raft::make_host_scalar_view(&nPtsSampledInRank),
               raft::make_device_scalar_view(nSelected.data_handle()));
    raft::resource::sync_stream(handle);

    inRankCp.resize(nPtsSampledInRank * n_features, stream);
    if (nPtsSampledInRank > 0) {
      rmm::device_uvector<int64_t> sampled_keys(nPtsSampledInRank, stream);
      constexpr int tpb = 256;
      auto blocks       = static_cast<unsigned int>((nPtsSampledInRank + tpb - 1) / tpb);
      extract_sampled_keys_and_flag_kernel<DataT>
        <<<blocks, tpb, 0, stream>>>(sampledMinClusterDistance.data_handle(),
                                     isSampleCentroid.data_handle(),
                                     sampled_keys.data(),
                                     static_cast<int64_t>(nPtsSampledInRank));
      RAFT_CUDA_TRY(cudaPeekAtLastError());

      cuvs::core::detail::gather_rows_device(
        handle,
        X,
        raft::make_device_vector_view<const int64_t, int64_t>(
          sampled_keys.data(), static_cast<int64_t>(nPtsSampledInRank)),
        raft::make_device_matrix_view<DataT, int64_t>(inRankCp.data(),
                                                      static_cast<int64_t>(nPtsSampledInRank),
                                                      static_cast<int64_t>(n_features)));
    }
  }
}

// calculate pairwise distance between 'dataset[n x d]' and 'centroids[k x d]',
// result will be stored in 'pairwiseDistance[n x k]'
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

  if (metric == cuvs::distance::DistanceType::L2Expanded) {
    cuvs::distance::distance<cuvs::distance::DistanceType::L2Expanded,
                             DataT,
                             DataT,
                             DataT,
                             raft::layout_c_contiguous,
                             IndexT>(handle, X, centroids, pairwiseDistance);
  } else if (metric == cuvs::distance::DistanceType::L2SqrtExpanded) {
    cuvs::distance::distance<cuvs::distance::DistanceType::L2SqrtExpanded,
                             DataT,
                             DataT,
                             DataT,
                             raft::layout_c_contiguous,
                             IndexT>(handle, X, centroids, pairwiseDistance);
  } else {
    RAFT_FAIL("kmeans requires L2Expanded or L2SqrtExpanded distance, have %i",
              static_cast<int>(metric));
  }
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
    auto n_features     = X.extent(1);
    auto n_clusters     = centroids.extent(0);

    rmm::device_uvector<char> output_storage(0, stream);

    // temporary buffer to store distance matrix, destructor releases the resource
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

/**
 * @brief Compute centroid adjustments (weighted sums and counts per cluster)
 *
 * This helper function computes:
 * 1. Weighted sum of samples per cluster using reduce_rows_by_key
 * 2. Sum of weights per cluster using reduce_cols_by_key
 *
 * @tparam DataT Data type for samples and weights
 * @tparam IndexT Index type
 * @tparam LabelsIterator Iterator type for cluster labels
 *
 * @param[in]    handle             RAFT resources handle
 * @param[in]    X                  Input samples [n_samples x n_features]
 * @param[in]    sample_weights     Weights for each sample [n_samples]
 * @param[in]    cluster_labels     Cluster assignment for each sample (iterator)
 * @param[in]    n_clusters         Number of clusters
 * @param[inout] centroid_sums      Weighted sum per cluster [n_clusters x n_features]
 * @param[inout] weight_per_cluster Sum of weights per cluster [n_clusters]. Follows the same
 *                                  overwrite-vs-accumulate semantics as `centroid_sums`
 * @param[inout] workspace          Workspace buffer for intermediate operations
 * @param[in]    reset_sums         If true (default), outputs are reset to zero before reducing;
 *                                  if false, this call's contribution is accumulated into the
 *                                  existing `centroid_sums`
 */
template <typename DataT, typename IndexT, typename LabelsIterator>
void compute_centroid_adjustments(
  raft::resources const& handle,
  raft::device_matrix_view<const DataT, IndexT, raft::row_major> X,
  raft::device_vector_view<const DataT, IndexT> sample_weights,
  LabelsIterator cluster_labels,
  IndexT n_clusters,
  raft::device_matrix_view<DataT, IndexT, raft::row_major> centroid_sums,
  raft::device_vector_view<DataT, IndexT> weight_per_cluster,
  rmm::device_uvector<char>& workspace,
  bool reset_sums = true)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  auto n_samples      = X.extent(0);

  workspace.resize(n_samples, stream);

  raft::linalg::reduce_rows_by_key(X.data_handle(),
                                   X.extent(1),
                                   cluster_labels,
                                   sample_weights.data_handle(),
                                   workspace.data(),
                                   X.extent(0),
                                   X.extent(1),
                                   n_clusters,
                                   centroid_sums.data_handle(),
                                   stream,
                                   reset_sums);

  raft::linalg::reduce_cols_by_key(sample_weights.data_handle(),
                                   cluster_labels,
                                   weight_per_cluster.data_handle(),
                                   static_cast<IndexT>(1),
                                   static_cast<IndexT>(n_samples),
                                   n_clusters,
                                   stream,
                                   reset_sums);
}
/**
 * @brief Finalize centroids by dividing accumulated sums by counts.
 *
 * For clusters with zero count, the old centroid is preserved.
 *
 * @tparam DataT  Data type
 * @tparam IndexT Index type
 *
 * @param[in]  handle          RAFT resources handle
 * @param[in]  centroid_sums   Accumulated weighted sums per cluster [n_clusters x n_features]
 * @param[in]  weight_per_cluster  Sum of weights per cluster [n_clusters]
 * @param[in]  old_centroids   Previous centroids (used for empty clusters) [n_clusters x
 * n_features]
 * @param[out] new_centroids   Output centroids [n_clusters x n_features]
 */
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
    int64_t n_clusters  = static_cast<int64_t>(centroid_sums.extent(0));
    int64_t n_features  = static_cast<int64_t>(centroid_sums.extent(1));
    int64_t total       = n_clusters * n_features;
    if (total > 0) {
      constexpr int tpb = 256;
      unsigned int blocks =
        static_cast<unsigned int>(std::min<int64_t>((total + tpb - 1) / tpb, 65535));
      finalize_centroids_kernel<DataT><<<blocks, tpb, 0, stream>>>(centroid_sums.data_handle(),
                                                                   weight_per_cluster.data_handle(),
                                                                   old_centroids.data_handle(),
                                                                   new_centroids.data_handle(),
                                                                   n_clusters,
                                                                   n_features);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  }
}

/**
 * @brief Compute the squared norm difference between two centroid sets.
 *
 * Writes sum((old_centroids - new_centroids)^2) into @p sqrd_norm_out.
 * Used for convergence checking. Fully asynchronous — no stream sync.
 */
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
    raft::linalg::mapThenSumReduce(sqrd_norm_out.data_handle(),
                                   old_centroids.size(),
                                   raft::sqdiff_op{},
                                   stream,
                                   old_centroids.data_handle(),
                                   new_centroids.data_handle());
  }
}

/**
 * @brief Evaluate convergence criteria entirely on device.
 *
 * Checks the cost-ratio and centroid-shift stopping conditions and writes
 * 0 or 1 into @p done_flag, and advances @p prior_clustering_cost.
 * @p FlagT is deduced from @p done_flag (default `int`).
 */
template <typename DataT, typename FlagT = int>
__device__ void check_convergence(raft::device_scalar_view<const DataT> clustering_cost,
                                  raft::device_scalar_view<DataT> prior_clustering_cost,
                                  raft::device_scalar_view<const DataT> sqrd_norm_error,
                                  DataT tol,
                                  int n_iter,
                                  raft::device_scalar_view<FlagT> done_flag)
{
  DataT cur_cost = *clustering_cost.data_handle();
  DataT norm_err = *sqrd_norm_error.data_handle();
  FlagT done     = FlagT{0};

  if (cur_cost != DataT{0} && n_iter > 1) {
    DataT delta = cur_cost / *prior_clustering_cost.data_handle();
    if (delta > DataT{1} - tol) done = FlagT{1};
  }
  if (norm_err < tol) done = FlagT{1};

  *prior_clustering_cost.data_handle() = cur_cost;
  *done_flag.data_handle()             = done;
}

/**
 * @brief Process a single batch of data in the Lloyd iteration.
 *
 * Given one batch of data + precomputed norms + weights + current centroids it
 *   1. finds the nearest centroid for every sample,
 *   2. accumulates weighted centroid sums and counts into the running accumulators,
 *   3. accumulates the weighted clustering cost (inertia).
 *
 * Data norms must be precomputed by the caller and passed in via L2NormBatch.
 *
 * @tparam DataT  Data / weight type (float, double)
 * @tparam IndexT Index type (int, int64_t)
 *
 * @param[in]     handle               RAFT resources handle
 * @param[in]     batch_data           Device batch data [batch_size x n_features]
 * @param[in]     batch_weights        Device batch weights [batch_size]
 * @param[in]     centroids            Current centroids [n_clusters x n_features]
 * @param[in]     metric               Distance metric
 * @param[in]     batch_samples_param  Batch-samples param forwarded to minClusterAndDistanceCompute
 * @param[in]     batch_centroids_param Batch-centroids param forwarded to
 *                                      minClusterAndDistanceCompute
 * @param[inout]  output_storage       Reusable backend-native assignment output storage
 * @param[in]     L2NormBatch          Precomputed data norms [batch_size]
 * @param[inout]  L2NormBuf_OR_DistBuf Resizable scratch
 * @param[inout]  workspace            Resizable scratch
 * @param[inout]  centroid_sums        Running weighted sums [n_clusters x n_features] (added into)
 * @param[inout]  weight_per_cluster   Running weight counts [n_clusters] (added into)
 * @param[inout]  clustering_cost      Running cost scalar (device) (added into)
 * @param[out]    batch_cost           Reusable scratch scalar for this batch's cost
 */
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
    compute_centroid_adjustments<DataT, int64_t, StridedKeyIterator>(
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
  raft::linalg::add(clustering_cost.data_handle(),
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
