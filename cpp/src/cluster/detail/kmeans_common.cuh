/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../distance/detail/fused_distance_nn/cutile/fused_1nn_tile.hpp"
#include "../../distance/distance.cuh"
#include "../../distance/top_1_nn.cuh"
#include <cstdint>
#include <cuda_fp16.h>
#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/distance/distance.hpp>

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
#include <raft/core/resource/device_properties.hpp>
#include <raft/core/resource/thrust_policy.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/map_then_reduce.cuh>
#include <raft/linalg/matrix_vector_op.cuh>
#include <raft/linalg/norm.cuh>
#include <raft/linalg/reduce_cols_by_key.cuh>
#include <raft/linalg/reduce_rows_by_key.cuh>
#include <raft/matrix/gather.cuh>
#include <raft/random/permute.cuh>
#include <raft/util/cuda_utils.cuh>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <cub/device/device_histogram.cuh>
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_select.cuh>
#include <cub/iterator/arg_index_input_iterator.cuh>
#include <cuda.h>
#include <cuda/iterator>
#include <thrust/for_each.h>
#include <thrust/iterator/transform_iterator.h>

#include <raft/linalg/add.cuh>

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

#if defined(CUVS_CUTILE_ENABLED) && CUVS_CUTILE_ENABLED && CUDA_VERSION >= 13000
template <typename DataT>
inline constexpr bool kmeans_may_require_tf32_norms_v = std::is_same_v<DataT, float>;
#else
template <typename DataT>
inline constexpr bool kmeans_may_require_tf32_norms_v = false;
#endif

template <typename DataT>
using math_t = std::conditional_t<std::is_same_v<DataT, half>, float, DataT>;

template <typename T>
void resize_scratch(rmm::device_uvector<T>& buf, std::size_t n, cuda::stream_ref stream)
{
  if (n > buf.capacity()) {
    // Free old allocation first and copy nothing, keeping the peak memory lower
    buf.resize(0, stream);
    buf.shrink_to_fit(stream);
  }
  buf.resize(n, stream);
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

  // CUB::DeviceHistogram requires a signed index type
  typedef typename std::make_signed_t<IndexT> CubIndexT;

  CubIndexT num_levels  = n_clusters + 1;
  CubIndexT lower_level = 0;
  CubIndexT upper_level = n_clusters;

  size_t temp_storage_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceHistogram::HistogramEven(nullptr,
                                                    temp_storage_bytes,
                                                    labels,
                                                    count,
                                                    num_levels,
                                                    lower_level,
                                                    upper_level,
                                                    static_cast<CubIndexT>(n_samples),
                                                    stream));

  workspace.resize(temp_storage_bytes, stream);

  RAFT_CUDA_TRY(cub::DeviceHistogram::HistogramEven(workspace.data(),
                                                    temp_storage_bytes,
                                                    labels,
                                                    count,
                                                    num_levels,
                                                    lower_level,
                                                    upper_level,
                                                    static_cast<CubIndexT>(n_samples),
                                                    stream));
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
  auto n_samples = weight.extent(0);
  auto stream    = raft::resource::get_cuda_stream(handle);
  DataT wt_sum_h = DataT{0};

  if constexpr (raft::is_device_mdspan_v<decltype(weight)>) {
    raft::linalg::mapThenSumReduce(
      d_wt_sum.data_handle(), n_samples, raft::identity_op{}, stream.get(), weight.data_handle());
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
    RAFT_EXPECTS(wt_sum_h > DataT{0}, "invalid parameter (sum of sample weights must be positive)");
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

/**
 * @name Rows per k-means batch
 *
 * Every k-means path that splits device-resident rows into batches sizes them with batch_rows():
 *  1. A user-set size (> 0) is used as is.
 *  2. Otherwise a batch occupies at most kmeans_batch_memory_cap bytes: a row costs its input
 *     (s * d bytes), or its converted copy when a path converts it. The 1-NN workspace does not
 *     grow with the batch (the unfused backend's distance tile holds at most 8192 rows), so it is
 *     not counted. FP32 copies of FP16 rows are made in smaller chunks (promoted_batch_rows).
 *  3. The largest batch is rounded down to whole waves of the fused 1-NN kernel, 512 rows per SM.
 *     When not even one wave fits the cap, it uses a 64-row step (or whatever fits, below 64).
 *  4. The rows are split into the fewest batches of at most that size, as equal as the step
 *     allows: each batch but the last is a whole number of steps.
 * @{
 */

/** GPU memory one k-means batch may occupy. */
inline constexpr std::size_t kmeans_batch_memory_cap = std::size_t{4} << 30;

/** Row step when not even one wave-aligned step fits the memory cap. */
inline constexpr std::int64_t kmeans_min_batch_row_step = 64;

/**
 * Rows per batch for `n_rows` rows of `n_cols` elements each, by the rule above.
 *
 * @param n_rows        rows to split into batches
 * @param n_cols        elements per row; a batch holds at most INT_MAX elements, so 32-bit
 *                      indexing within a batch is safe
 * @param bytes_per_row GPU bytes one row of the batch costs
 * @param row_step      whole-wave step: 512 rows per SM
 * @param user_rows     user-set rows per batch, or <= 0 to size automatically
 * @param memory_cap    GPU memory one batch may occupy
 * @return rows per batch, in [1, n_rows] (0 when there are no rows)
 */
inline std::int64_t batch_rows(std::int64_t n_rows,
                               std::int64_t n_cols,
                               std::size_t bytes_per_row,
                               std::int64_t row_step,
                               std::int64_t user_rows = 0,
                               std::size_t memory_cap = kmeans_batch_memory_cap)
{
  if (n_rows <= 0) { return 0; }
  const std::int64_t max_rows =
    std::max<std::int64_t>(1, std::numeric_limits<int>::max() / std::max<std::int64_t>(n_cols, 1));
  if (user_rows > 0) { return std::min({user_rows, n_rows, max_rows}); }

  const auto fitting_rows = std::min<std::int64_t>(
    static_cast<std::int64_t>(memory_cap / std::max<std::size_t>(bytes_per_row, 1)), max_rows);
  // Round down to whole steps; with less than one row step, use a finer one, but always progress.
  std::int64_t step = row_step;
  if (fitting_rows < step) {
    step = std::clamp<std::int64_t>(fitting_rows, 1, kmeans_min_batch_row_step);
  }
  const auto max_batch = std::max<std::int64_t>(fitting_rows / step, 1) * step;
  if (n_rows <= max_batch) { return n_rows; }

  // Equal batches: rounding up to a step never exceeds max_batch, a multiple of the step.
  const auto n_batches = raft::div_rounding_up_safe(n_rows, max_batch);
  return raft::round_up_safe(raft::div_rounding_up_safe(n_rows, n_batches), step);
}

/** batch_rows() on this device: row steps of 512 rows per SM. */
template <typename IndexT>
IndexT batch_rows(raft::resources const& handle,
                  IndexT n_rows,
                  IndexT n_cols,
                  std::size_t bytes_per_row,
                  std::int64_t user_rows = 0,
                  std::size_t memory_cap = kmeans_batch_memory_cap)
{
  const std::int64_t row_step = cuvs::distance::detail::fused_1nn_cutile_wave_rows_per_sm *
                                raft::resource::get_device_properties(handle).multiProcessorCount;
  return static_cast<IndexT>(
    batch_rows(n_rows, n_cols, bytes_per_row, row_step, user_rows, memory_cap));
}

/** Rows per converted copy when not even one row step of it fits in L2. */
inline constexpr std::int64_t kmeans_promoted_fallback_rows = 32768;

/**
 * Rows per chunk of a converted copy of the input rows (FP16 or 8-bit rows to FP32, or 8-bit rows
 * to FP16). The copy is read straight back, so it should stay in L2: the most whole row steps whose
 * copy fits in half of `l2_bytes` (the 1-NN kernel's centroids and outputs share L2; on B200 half
 * beat full L2 by up to 11%), else one step if it fits in all of `l2_bytes`, else
 * kmeans_promoted_fallback_rows. A chunk holds at most INT_MAX elements.
 *
 * @param n_rows     rows to convert
 * @param n_cols     elements per row
 * @param row_step   whole-wave step: 512 rows per SM
 * @param l2_bytes   L2 cache size
 * @param elem_bytes bytes per element of the copy
 * @return rows per chunk, in [1, n_rows] (0 when there are no rows)
 */
inline std::int64_t promoted_batch_rows(std::int64_t n_rows,
                                        std::int64_t n_cols,
                                        std::int64_t row_step,
                                        std::size_t l2_bytes,
                                        std::size_t elem_bytes = sizeof(float))
{
  if (n_rows <= 0) { return 0; }
  n_cols                        = std::max<std::int64_t>(n_cols, 1);
  const auto fitting_rows       = static_cast<std::int64_t>(l2_bytes / (elem_bytes * n_cols));
  const std::int64_t half_steps = fitting_rows / 2 / row_step;
  const std::int64_t chunk_rows = half_steps > 0             ? half_steps * row_step
                                  : fitting_rows >= row_step ? row_step
                                                             : kmeans_promoted_fallback_rows;
  const std::int64_t max_rows = std::max<std::int64_t>(1, std::numeric_limits<int>::max() / n_cols);
  return std::min({chunk_rows, max_rows, n_rows});
}

/**
 * Whether IndexT can index every element of a rows x cols buffer. k-means initialization indexes
 * whole buffers of the input's size, so callers whose indices are narrower run it with int64
 * extents (with_int64_extents()) when this fails.
 */
template <typename IndexT>
bool fits_index(std::int64_t rows, std::int64_t cols)
{
  return rows <= static_cast<std::int64_t>(std::numeric_limits<IndexT>::max()) /
                   std::max<std::int64_t>(cols, 1);
}

/** The same matrix with int64 extents. */
template <typename T, typename IndexT>
auto with_int64_extents(raft::device_matrix_view<T, IndexT> m)
{
  return raft::make_device_matrix_view<T, std::int64_t>(m.data_handle(), m.extent(0), m.extent(1));
}

/** promoted_batch_rows() on this device. */
template <typename IndexT>
IndexT promoted_batch_rows(raft::resources const& handle,
                           IndexT n_rows,
                           IndexT n_cols,
                           std::size_t elem_bytes = sizeof(float))
{
  const auto& props = raft::resource::get_device_properties(handle);
  const std::int64_t row_step =
    cuvs::distance::detail::fused_1nn_cutile_wave_rows_per_sm * props.multiProcessorCount;
  return static_cast<IndexT>(promoted_batch_rows(
    n_rows, n_cols, row_step, static_cast<std::size_t>(props.l2CacheSize), elem_bytes));
}

/**
 * Whether top_1_nn assigns rows of this type and shape with its default backends, for FP16 rows
 * without promoting them to FP32. The probe reads no data, only addresses: `x` also stands for the
 * centroids, and a null `x` (rows still to be converted into an aligned buffer) for any 16-byte
 * aligned address.
 */
template <typename DataT, typename IndexT>
bool top_1_nn_available(raft::resources const& handle,
                        const DataT* x,
                        IndexT n_rows,
                        IndexT n_clusters,
                        IndexT n_features,
                        cuvs::distance::DistanceType metric)
{
  alignas(16) static constexpr std::byte aligned_address[16]{};
  if (x == nullptr) { x = reinterpret_cast<const DataT*>(aligned_address); }
  return cuvs::distance::probe_top_1_nn(handle,
                                        x,
                                        x,
                                        n_rows,
                                        n_clusters,
                                        n_features,
                                        cuvs::distance::detail::Top1nnTuning{},
                                        metric)
    .available;
}
/** @} */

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

template <typename DataT, typename IndexT, typename InputT>
void weightAndComputeClusterCost(raft::resources const& handle,
                                 const MinClusterAndDistanceResult<InputT, IndexT>& result,
                                 raft::device_vector_view<const DataT, IndexT> weights,
                                 cuvs::distance::DistanceType metric,
                                 rmm::device_uvector<char>& workspace,
                                 raft::device_scalar_view<DataT> cluster_cost)
{
  result.visit_distances([&](auto distances) {
    auto compute_weighted_cost = [&](auto square_distance) {
      constexpr bool kSquareDistance = decltype(square_distance)::value;
      using DistanceIterator         = decltype(distances);
      auto weighted_distances        = cuda::transform_iterator(
        cuda::counting_iterator<IndexT>(0),
        WeightedDistanceOp<kSquareDistance, DataT, IndexT, DistanceIterator>{
          distances, weights.data_handle()});
      computeClusterCost(handle,
                         weighted_distances,
                         result.size(),
                         workspace,
                         cluster_cost,
                         raft::identity_op{},
                         raft::add_op{});
    };

    if (metric == cuvs::distance::DistanceType::L2SqrtExpanded) {
      compute_weighted_cost(std::true_type{});
    } else {
      compute_weighted_cost(std::false_type{});
    }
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
  cudaStream_t stream  = raft::resource::get_cuda_stream(handle).get();
  auto n_local_samples = X.extent(0);
  auto n_features      = X.extent(1);

  auto nSelected = raft::make_device_scalar<IndexT>(handle, 0);
  cub::ArgIndexInputIterator<DataT*> ip_itr(minClusterDistance.data_handle());
  auto sampledMinClusterDistance =
    raft::make_device_vector<raft::KeyValuePair<ptrdiff_t, DataT>, IndexT>(handle, n_local_samples);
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

  uint8_t* rawPtr_isSampleCentroid = isSampleCentroid.data_handle();
  thrust::for_each_n(raft::resource::get_thrust_policy(handle),
                     sampledMinClusterDistance.data_handle(),
                     nPtsSampledInRank,
                     [=] __device__(raft::KeyValuePair<ptrdiff_t, DataT> val) {
                       rawPtr_isSampleCentroid[val.key] = 1;
                     });

  inRankCp.resize(nPtsSampledInRank * n_features, stream);

  raft::matrix::gather((DataT*)X.data_handle(),
                       X.extent(1),
                       X.extent(0),
                       sampledMinClusterDistance.data_handle(),
                       nPtsSampledInRank,
                       inRankCp.data(),
                       raft::key_op{},
                       stream);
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
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  auto n_samples      = in.extent(0);
  auto n_features     = in.extent(1);

  auto indices = raft::make_device_vector<IndexT, IndexT>(handle, n_samples);

  // shuffle indices on device
  raft::random::permute<DataT, IndexT, IndexT>(indices.data_handle(),
                                               nullptr,
                                               nullptr,
                                               (IndexT)in.extent(1),
                                               (IndexT)in.extent(0),
                                               true,
                                               stream);

  raft::matrix::gather((DataT*)in.data_handle(),
                       in.extent(1),
                       in.extent(0),
                       indices.data_handle(),
                       static_cast<IndexT>(n_samples_to_gather),
                       out.data_handle(),
                       stream);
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
  raft::device_matrix_view<math_t<DataT>, IndexT> centroids,
  raft::device_vector_view<math_t<DataT>, IndexT> minClusterDistance,
  raft::device_vector_view<const math_t<DataT>, IndexT> L2NormX,
  rmm::device_uvector<math_t<DataT>>& L2NormBuf_OR_DistBuf,
  cuvs::distance::DistanceType metric,
  int batch_samples,
  int batch_centroids,
  rmm::device_uvector<char>& workspace,
  std::optional<raft::device_vector_view<const math_t<DataT>, IndexT>> Tf32NormX = std::nullopt,
  bool accurate_distances                                                        = false);

#define EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE(DataT, IndexT)               \
  extern template void minClusterDistanceCompute<DataT, IndexT>(          \
    raft::resources const& handle,                                        \
    raft::device_matrix_view<const DataT, IndexT> X,                      \
    raft::device_matrix_view<math_t<DataT>, IndexT> centroids,            \
    raft::device_vector_view<math_t<DataT>, IndexT> minClusterDistance,   \
    raft::device_vector_view<const math_t<DataT>, IndexT> L2NormX,        \
    rmm::device_uvector<math_t<DataT>>& L2NormBuf_OR_DistBuf,             \
    cuvs::distance::DistanceType metric,                                  \
    int batch_samples,                                                    \
    int batch_centroids,                                                  \
    rmm::device_uvector<char>& workspace,                                 \
    std::optional<raft::device_vector_view<const math_t<DataT>, IndexT>>, \
    bool accurate_distances);

EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE(float, int64_t)
EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE(double, int64_t)
EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE(half, int64_t)
EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE(float, int)
EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE(double, int)
EXTERN_TEMPLATE_MIN_CLUSTER_DISTANCE(half, int)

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
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  auto n_samples      = X.extent(0);
  auto n_features     = X.extent(1);
  auto n_clusters     = centroids.extent(0);

  rmm::device_uvector<char> output_storage(0, stream);

  const auto result = cuvs::cluster::kmeans::detail::minClusterAndDistanceCompute(
    handle,
    X,
    (raft::device_matrix_view<const DataT, IndexT>)centroids,
    output_storage,
    L2NormX,
    params.metric,
    params.batch_samples,
    params.batch_centroids,
    workspace);

  result.visit_indices([&](auto labels) {
    countLabels(
      handle, labels, sampleCountInCluster.data_handle(), n_samples, n_clusters, workspace);
  });
}

/**
 * @brief Compute centroid adjustments (weighted sums and counts per cluster)
 *
 * This helper function computes:
 * 1. Weighted sum of samples per cluster using reduce_rows_by_key
 * 2. Sum of weights per cluster using reduce_cols_by_key
 *
 * @tparam DataT          Type of the samples; weights and sums are math_t<DataT>
 * @tparam IndexT         Index type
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
  raft::device_vector_view<const math_t<DataT>, IndexT> sample_weights,
  LabelsIterator cluster_labels,
  IndexT n_clusters,
  raft::device_matrix_view<math_t<DataT>, IndexT, raft::row_major> centroid_sums,
  raft::device_vector_view<math_t<DataT>, IndexT> weight_per_cluster,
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
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();

  raft::linalg::matrix_vector_op<raft::Apply::ALONG_COLUMNS>(handle,
                                                             raft::make_const_mdspan(centroid_sums),
                                                             weight_per_cluster,
                                                             new_centroids,
                                                             raft::div_checkzero_op{});

  // For empty clusters (count == 0), copy old centroid back
  cub::ArgIndexInputIterator<const DataT*> itr_wt(weight_per_cluster.data_handle());
  raft::matrix::gather_if(
    old_centroids.data_handle(),
    static_cast<int>(old_centroids.extent(1)),
    static_cast<int>(old_centroids.extent(0)),
    itr_wt,
    itr_wt,
    static_cast<int>(weight_per_cluster.size()),
    new_centroids.data_handle(),
    [=] __device__(raft::KeyValuePair<ptrdiff_t, DataT> map) { return map.value == DataT{0}; },
    raft::key_op{},
    stream);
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
  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();
  raft::linalg::mapThenSumReduce(sqrd_norm_out.data_handle(),
                                 old_centroids.size(),
                                 raft::sqdiff_op{},
                                 stream,
                                 old_centroids.data_handle(),
                                 new_centroids.data_handle());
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
                                                                  metric,
                                                                  batch_samples_param,
                                                                  batch_centroids_param,
                                                                  workspace,
                                                                  Tf32NormBatch,
                                                                  backend,
                                                                  ann_index);

  auto update_centroids = [&](auto labels) {
    compute_centroid_adjustments(handle,
                                 batch_data,
                                 batch_weights,
                                 labels,
                                 static_cast<IndexT>(centroid_sums.extent(0)),
                                 centroid_sums,
                                 weight_per_cluster,
                                 batch_workspace,
                                 /*reset_sums=*/false);
  };
  result.visit_indices(update_centroids);
  weightAndComputeClusterCost(handle, result, batch_weights, metric, workspace, batch_cost);
  raft::linalg::add(clustering_cost.data_handle(),
                    clustering_cost.data_handle(),
                    batch_cost.data_handle(),
                    1,
                    stream);
}

}  // namespace cuvs::cluster::kmeans::detail
