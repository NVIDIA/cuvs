/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../cluster/detail/kmeans_reduce_rows.cuh"
#include "../core/nvtx.hpp"
#include "detail/ann_utils.cuh"
#include "ivf_common.cuh"
#include "ivf_pq/ivf_pq_compute_similarity.cuh"
#include "ivf_pq/ivf_pq_fp_8bit.cuh"
#include "ivf_pq/ivf_pq_search.cuh"

#include <cuda/memory_resource>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <cuvs/selection/select_k.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/custom_resource.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/util/cache.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <type_traits>
#include <variant>

namespace cuvs::neighbors::ivf_pq::detail {

// Internal zero-RAFT kernel launchers (ivf_pq_common_kernels.cu).
template <typename T>
cudaError_t launch_convert_queries_to_float_raw(cudaStream_t stream,
                                                float* out,
                                                const T* queries,
                                                uint32_t dim,
                                                uint32_t dim_ext,
                                                uint32_t total,
                                                float norm_factor);
template <typename T>
cudaError_t launch_convert_queries_to_int8_raw(cudaStream_t stream,
                                               int8_t* out,
                                               const T* queries,
                                               uint32_t dim,
                                               uint32_t dim_ext,
                                               uint32_t total,
                                               int8_t norm_factor);
template <typename T>
cudaError_t launch_convert_queries_to_half_raw(cudaStream_t stream,
                                               half* out,
                                               const T* queries,
                                               uint32_t dim,
                                               uint32_t dim_ext,
                                               uint32_t total,
                                               half norm_factor);
cudaError_t launch_fill_iota_u32_raw(cudaStream_t stream, uint32_t* out, size_t n);
cudaError_t launch_fill_float_raw(cudaStream_t stream, float* out, size_t n, float val);
cudaError_t launch_postprocess_neighbors_i64_raw(cudaStream_t stream,
                                                 int64_t* neighbors_out,
                                                 const uint32_t* neighbors_in,
                                                 const int64_t* const* db_indices,
                                                 const uint32_t* clusters_to_probe,
                                                 const uint32_t* chunk_indices,
                                                 uint32_t n_queries,
                                                 uint32_t n_probes,
                                                 uint32_t topk);
template <typename ScoreInT>
cudaError_t launch_postprocess_distances_raw(
  cudaStream_t stream, float* out, const ScoreInT* in, size_t n, float scale, bool do_sqrt);

template <typename T>
void convert_queries_to_float(raft::resources const& handle,
                              float* float_queries,
                              const void* queries_ptr,
                              uint32_t n_queries,
                              uint32_t dim,
                              uint32_t dim_ext,
                              cuvs::distance::DistanceType metric)
{
  float norm_factor;
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded: norm_factor = 1.0f / -2.0f; break;
    case cuvs::distance::DistanceType::CosineExpanded:
    case cuvs::distance::DistanceType::InnerProduct: norm_factor = 0.0f; break;
    default: RAFT_FAIL("Unsupported distance type %d.", int(metric));
  }
  const uint32_t total = dim_ext * n_queries;
  RAFT_CUDA_TRY(
    launch_convert_queries_to_float_raw<T>(raft::resource::get_cuda_stream(handle).get(),
                                           float_queries,
                                           static_cast<const T*>(queries_ptr),
                                           dim,
                                           dim_ext,
                                           total,
                                           norm_factor));
}

template <typename T>
void convert_queries_to_int8(raft::resources const& handle,
                             int8_t* float_queries,
                             const void* queries_ptr,
                             uint32_t n_queries,
                             uint32_t dim,
                             uint32_t dim_ext,
                             cuvs::distance::DistanceType metric)
{
  int8_t norm_factor;
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded: norm_factor = -128; break;
    case cuvs::distance::DistanceType::CosineExpanded:
    case cuvs::distance::DistanceType::InnerProduct: norm_factor = 0; break;
    default: RAFT_FAIL("Unsupported distance type %d.", int(metric));
  }
  const uint32_t total = dim_ext * n_queries;
  RAFT_CUDA_TRY(launch_convert_queries_to_int8_raw<T>(raft::resource::get_cuda_stream(handle).get(),
                                                      float_queries,
                                                      static_cast<const T*>(queries_ptr),
                                                      dim,
                                                      dim_ext,
                                                      total,
                                                      norm_factor));
}

template <typename T>
void convert_queries_to_half(raft::resources const& handle,
                             half* float_queries,
                             const void* queries_ptr,
                             uint32_t n_queries,
                             uint32_t dim,
                             uint32_t dim_ext,
                             cuvs::distance::DistanceType metric)
{
  half norm_factor;
  switch (metric) {
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded: norm_factor = __float2half(1.0f / -2.0f); break;
    case cuvs::distance::DistanceType::CosineExpanded:
    case cuvs::distance::DistanceType::InnerProduct: norm_factor = __float2half(0.0f); break;
    default: RAFT_FAIL("Unsupported distance type %d.", int(metric));
  }
  const uint32_t total = dim_ext * n_queries;
  RAFT_CUDA_TRY(launch_convert_queries_to_half_raw<T>(raft::resource::get_cuda_stream(handle).get(),
                                                      float_queries,
                                                      static_cast<const T*>(queries_ptr),
                                                      dim,
                                                      dim_ext,
                                                      total,
                                                      norm_factor));
}

void launch_fill_iota_u32(cuda::stream_ref stream, uint32_t* out, size_t n)
{
  RAFT_CUDA_TRY(launch_fill_iota_u32_raw(stream.get(), out, n));
}

void launch_fill_float(cuda::stream_ref stream, float* out, size_t n, float val)
{
  RAFT_CUDA_TRY(launch_fill_float_raw(stream.get(), out, n, val));
}

void sort_query_probe_pairs_u32(cuda::stream_ref stream,
                                cuda::mr::device_resource_ref mr,
                                const uint32_t* keys_in,
                                uint32_t* keys_out,
                                const uint32_t* vals_in,
                                uint32_t* vals_out,
                                size_t n)
{
  if (n == 0) { return; }
  RAFT_EXPECTS(n <= static_cast<size_t>(std::numeric_limits<int>::max()),
               "sort_query_probe_pairs_u32 n (%zu) exceeds INT_MAX",
               n);
  cudaStream_t cs = stream.get();
  // Reuse the precompiled CUB DeviceRadixSort(u32, u32) helper from cluster::kmeans.
  // Copy inputs into outputs and pair with alt buffers; 32-bit radix sort runs an even number of
  // passes so the final result typically lands directly in keys_out/vals_out with no trailing copy.
  rmm::device_uvector<uint32_t> keys_alt(n, stream, mr);
  rmm::device_uvector<uint32_t> vals_alt(n, stream, mr);
  RAFT_CUDA_TRY(
    cudaMemcpyAsync(keys_out, keys_in, sizeof(uint32_t) * n, cudaMemcpyDeviceToDevice, cs));
  RAFT_CUDA_TRY(
    cudaMemcpyAsync(vals_out, vals_in, sizeof(uint32_t) * n, cudaMemcpyDeviceToDevice, cs));

  cub::DoubleBuffer<uint32_t> d_keys(keys_out, keys_alt.data());
  cub::DoubleBuffer<uint32_t> d_vals(vals_out, vals_alt.data());
  constexpr int kEndBit     = static_cast<int>(sizeof(uint32_t) * 8);
  size_t cub_workspace_size = 0;
  cuvs::cluster::kmeans::detail::radix_sort_pairs_u32(
    nullptr, cub_workspace_size, d_keys, d_vals, static_cast<int>(n), kEndBit, cs);
  rmm::device_buffer cub_workspace(cub_workspace_size, stream, mr);
  cuvs::cluster::kmeans::detail::radix_sort_pairs_u32(
    cub_workspace.data(), cub_workspace_size, d_keys, d_vals, static_cast<int>(n), kEndBit, cs);
  if (d_keys.Current() != keys_out) {
    RAFT_CUDA_TRY(cudaMemcpyAsync(
      keys_out, d_keys.Current(), sizeof(uint32_t) * n, cudaMemcpyDeviceToDevice, cs));
  }
  if (d_vals.Current() != vals_out) {
    RAFT_CUDA_TRY(cudaMemcpyAsync(
      vals_out, d_vals.Current(), sizeof(uint32_t) * n, cudaMemcpyDeviceToDevice, cs));
  }
}

void launch_postprocess_neighbors_i64(int64_t* neighbors_out,
                                      const uint32_t* neighbors_in,
                                      const int64_t* const* db_indices,
                                      const uint32_t* clusters_to_probe,
                                      const uint32_t* chunk_indices,
                                      uint32_t n_queries,
                                      uint32_t n_probes,
                                      uint32_t topk,
                                      cuda::stream_ref stream)
{
  RAFT_CUDA_TRY(launch_postprocess_neighbors_i64_raw(stream.get(),
                                                     neighbors_out,
                                                     neighbors_in,
                                                     db_indices,
                                                     clusters_to_probe,
                                                     chunk_indices,
                                                     n_queries,
                                                     n_probes,
                                                     topk));
}

template <typename ScoreInT>
void launch_postprocess_distances(cuda::stream_ref stream,
                                  float* out,
                                  const ScoreInT* in,
                                  distance::DistanceType metric,
                                  uint32_t n_queries,
                                  uint32_t topk,
                                  float scaling_factor,
                                  bool account_for_max_close)
{
  constexpr bool needs_cast = !std::is_same_v<ScoreInT, float>;
  const bool needs_copy     = (static_cast<const void*>(in) != static_cast<const void*>(out));
  const size_t len          = static_cast<size_t>(n_queries) * static_cast<size_t>(topk);
  if (len == 0) { return; }

  float scale  = 1.0f;
  bool do_sqrt = false;
  switch (metric) {
    case distance::DistanceType::L2Unexpanded:
    case distance::DistanceType::L2Expanded: {
      scale = scaling_factor * scaling_factor;
      if (scale == 1.0f && !needs_cast && !needs_copy) { return; }
    } break;
    case distance::DistanceType::L2SqrtUnexpanded:
    case distance::DistanceType::L2SqrtExpanded: {
      scale   = scaling_factor;
      do_sqrt = true;
    } break;
    case distance::DistanceType::CosineExpanded:
    case distance::DistanceType::InnerProduct: {
      scale = (account_for_max_close ? -1.0f : 1.0f) * scaling_factor * scaling_factor;
      if (scale == 1.0f && !needs_cast && !needs_copy) { return; }
    } break;
    case distance::DistanceType::BitwiseJaccard:
    case distance::DistanceType::BitwiseHamming: return;
    case distance::DistanceType::L1: {
      scale = scaling_factor;
      if (scale == 1.0f && !needs_cast && !needs_copy) { return; }
    } break;
    default: RAFT_FAIL("Unexpected metric.");
  }

  RAFT_CUDA_TRY(
    launch_postprocess_distances_raw<ScoreInT>(stream.get(), out, in, len, scale, do_sqrt));
}

template <typename ScoreT>
auto get_dummy_kth() -> float
{
  return std::numeric_limits<float>::infinity();
}

#define CUVS_INST_CONVERT_QUERIES(T)                                             \
  template CUVS_EXPORT void convert_queries_to_float<T>(raft::resources const&,  \
                                                        float*,                  \
                                                        const void*,             \
                                                        uint32_t,                \
                                                        uint32_t,                \
                                                        uint32_t,                \
                                                        distance::DistanceType); \
  template CUVS_EXPORT void convert_queries_to_int8<T>(raft::resources const&,   \
                                                       int8_t*,                  \
                                                       const void*,              \
                                                       uint32_t,                 \
                                                       uint32_t,                 \
                                                       uint32_t,                 \
                                                       distance::DistanceType);  \
  template CUVS_EXPORT void convert_queries_to_half<T>(raft::resources const&,   \
                                                       half*,                    \
                                                       const void*,              \
                                                       uint32_t,                 \
                                                       uint32_t,                 \
                                                       uint32_t,                 \
                                                       distance::DistanceType);

CUVS_INST_CONVERT_QUERIES(float)
CUVS_INST_CONVERT_QUERIES(half)
CUVS_INST_CONVERT_QUERIES(int8_t)
CUVS_INST_CONVERT_QUERIES(uint8_t)
#undef CUVS_INST_CONVERT_QUERIES

template CUVS_EXPORT void launch_postprocess_distances<float>(
  cuda::stream_ref, float*, const float*, distance::DistanceType, uint32_t, uint32_t, float, bool);
template CUVS_EXPORT void launch_postprocess_distances<half>(
  cuda::stream_ref, float*, const half*, distance::DistanceType, uint32_t, uint32_t, float, bool);

template CUVS_EXPORT auto get_dummy_kth<float>() -> float;
template CUVS_EXPORT auto get_dummy_kth<half>() -> float;

}  // namespace cuvs::neighbors::ivf_pq::detail

namespace cuvs::neighbors::ivf_pq::detail {

void row_normalize_l2(raft::resources const& handle, float* data, int64_t n_rows, int64_t n_cols);

void select_clusters(raft::resources const& handle,
                     uint32_t* clusters_to_probe,
                     float* float_queries,
                     uint32_t n_queries,
                     uint32_t n_probes,
                     uint32_t n_lists,
                     uint32_t dim,
                     uint32_t dim_ext,
                     cuvs::distance::DistanceType metric,
                     const void* queries,
                     const float* cluster_centers,
                     cuda::mr::device_resource_ref mr,
                     const query_converter& converter);

void select_clusters(raft::resources const& handle,
                     uint32_t* clusters_to_probe,
                     int8_t* float_queries,
                     uint32_t n_queries,
                     uint32_t n_probes,
                     uint32_t n_lists,
                     uint32_t dim,
                     uint32_t dim_ext,
                     cuvs::distance::DistanceType metric,
                     const void* queries,
                     const int8_t* cluster_centers,
                     cuda::mr::device_resource_ref mr,
                     const query_converter& converter);

void select_clusters(raft::resources const& handle,
                     uint32_t* clusters_to_probe,
                     half* float_queries,
                     uint32_t n_queries,
                     uint32_t n_probes,
                     uint32_t n_lists,
                     uint32_t dim,
                     uint32_t dim_ext,
                     cuvs::distance::DistanceType metric,
                     const void* queries,
                     const half* cluster_centers,
                     cuda::mr::device_resource_ref mr,
                     const query_converter& converter);

/**
 * An approximation to the number of times each cluster appears in a batched sample.
 *
 * If the pairs (probe_ix, query_ix) are sorted by the probe_ix, there is a good chance that
 * the same probe_ix (cluster) is processed by several blocks on a single SM. This greatly
 * increases the L1 cache hit rate (i.e. increases the data locality).
 *
 * This function gives an estimate of how many times a specific cluster may appear in the
 * batch. Thus, it gives a practical limit to how many blocks should be active on the same SM
 * to improve the L1 cache hit rate.
 */
constexpr inline auto expected_probe_coresidency(uint32_t n_clusters,
                                                 uint32_t n_probes,
                                                 uint32_t n_queries) -> uint32_t
{
  /*
    Let say:
      n = n_clusters
      k = n_probes
      m = n_queries
      r = # of times a specific block appears in the batched sample.

    Then, r has the Binomial distribution (p = k / n):
      P(r) = C(m,r) * k^r * (n - k)^(m - r) / n^m
      E[r] = m * k / n
      E[r | r > 0] = m * k / n / (1 - (1 - k/n)^m)

    The latter can be approximated by a much simpler formula, assuming (k / n) -> 0:
      E[r | r > 0] = 1 + (m - 1) * k / (2 * n) + O( (k/n)^2 )
   */
  return 1 + (n_queries - 1) * n_probes / (2 * n_clusters);
}

struct search_kernel_key {
  bool manage_local_topk;
  uint32_t locality_hint;
  double preferred_shmem_carveout;
  uint32_t pq_bits;
  uint32_t pq_dim;
  uint32_t precomp_data_count;
  uint32_t n_queries;
  uint32_t n_probes;
  uint32_t topk;
};

inline auto operator==(const search_kernel_key& a, const search_kernel_key& b) -> bool
{
  return a.manage_local_topk == b.manage_local_topk && a.locality_hint == b.locality_hint &&
         a.preferred_shmem_carveout == b.preferred_shmem_carveout && a.pq_bits == b.pq_bits &&
         a.pq_dim == b.pq_dim && a.precomp_data_count == b.precomp_data_count &&
         a.n_queries == b.n_queries && a.n_probes == b.n_probes && a.topk == b.topk;
}

struct search_kernel_key_hash {
  inline auto operator()(const search_kernel_key& x) const noexcept -> std::size_t
  {
    return (size_t{x.manage_local_topk} << 63) +
           size_t{x.topk} * size_t{x.n_probes} * size_t{x.n_queries} +
           size_t{x.precomp_data_count} * size_t{x.pq_dim} * size_t{x.pq_bits};
  }
};

template <typename OutT, typename LutT, typename IvfSampleFilterT>
struct search_kernel_cache {
  /** Number of matmul invocations to cache. */
  static constexpr size_t kDefaultSize = 100;
  raft::cache::lru<search_kernel_key, search_kernel_key_hash, std::equal_to<>, selected<OutT, LutT>>
    value{kDefaultSize};
};

/**
 * The "main part" of the search, which assumes that outer-level `search` has already:
 *
 *   1. computed the closest clusters to probe (`clusters_to_probe`);
 *   2. transformed input queries into the rotated space (rot_dim);
 *   3. split the query batch into smaller chunks, so that the device workspace
 *      is guaranteed to fit into GPU memory.
 */
template <typename ScoreT, typename LutT, typename IvfSampleFilterT, typename IdxT>
void ivfpq_search_worker(raft::resources const& handle,
                         const index<IdxT>& index,
                         uint32_t max_samples,
                         uint32_t n_probes,
                         uint32_t topK,
                         uint32_t n_queries,
                         uint32_t queries_offset,            // needed for filtering
                         const uint32_t* clusters_to_probe,  // [n_queries, n_probes]
                         const float* query,                 // [n_queries, rot_dim]
                         IdxT* neighbors,                    // [n_queries, topK]
                         float* distances,                   // [n_queries, topK]
                         float scaling_factor,
                         double preferred_shmem_carveout,
                         IvfSampleFilterT sample_filter)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::search-worker(n_queries = %u, n_probes = %u, k = %u, dim = %zu)",
    n_queries,
    n_probes,
    topK,
    index.dim());
  auto stream = raft::resource::get_cuda_stream(handle);
  auto mr     = raft::resource::get_workspace_resource_ref(handle);

  bool manage_local_topk         = is_local_topk_feasible(topK, n_probes, n_queries);
  auto topk_len                  = manage_local_topk ? n_probes * topK : max_samples;
  std::size_t n_queries_probes   = std::size_t(n_queries) * std::size_t(n_probes);
  std::size_t n_queries_topk_len = std::size_t(n_queries) * std::size_t(topk_len);
  if (manage_local_topk) {
    RAFT_LOG_DEBUG("Fused version of the search kernel is selected (manage_local_topk == true)");
  } else {
    RAFT_LOG_DEBUG(
      "Non-fused version of the search kernel is selected (manage_local_topk == false)");
  }

  rmm::device_uvector<uint32_t> index_list_sorted_buf(0, stream, mr);
  uint32_t* index_list_sorted = nullptr;
  rmm::device_uvector<uint32_t> num_samples(n_queries, stream, mr);
  rmm::device_uvector<uint32_t> chunk_index(n_queries_probes, stream, mr);
  // [maxBatchSize, max_samples] or  [maxBatchSize, n_probes, topk]
  rmm::device_uvector<ScoreT> distances_buf(n_queries_topk_len, stream, mr);
  rmm::device_uvector<uint32_t> neighbors_buf(0, stream, mr);
  uint32_t* neighbors_ptr = nullptr;
  if (manage_local_topk) {
    neighbors_buf.resize(n_queries_topk_len, stream);
    neighbors_ptr = neighbors_buf.data();
  }
  rmm::device_uvector<uint32_t> neighbors_uint32_buf(0, stream, mr);
  uint32_t* neighbors_uint32 = nullptr;
  if constexpr (sizeof(IdxT) == sizeof(uint32_t)) {
    neighbors_uint32 = reinterpret_cast<uint32_t*>(neighbors);
  } else {
    neighbors_uint32_buf.resize(n_queries * topK, stream);
    neighbors_uint32 = neighbors_uint32_buf.data();
  }

  ivf::detail::calc_chunk_indices::configure(n_probes, n_queries)(index.list_sizes().data_handle(),
                                                                  clusters_to_probe,
                                                                  chunk_index.data(),
                                                                  num_samples.data(),
                                                                  stream);

  auto coresidency = expected_probe_coresidency(index.n_lists(), n_probes, n_queries);

  if (coresidency > 1) {
    // Sorting index by cluster number (label).
    // The goal is to increase the L2 cache hit rate to read the vectors
    // of a cluster by processing the cluster at the same time as much as
    // possible.
    index_list_sorted_buf.resize(n_queries_probes, stream);
    auto index_list_buf = raft::make_device_mdarray<uint32_t>(
      handle, mr, raft::make_extents<uint32_t>(n_queries_probes));
    rmm::device_uvector<uint32_t> cluster_labels_out(n_queries_probes, stream, mr);
    auto index_list   = index_list_buf.data_handle();
    index_list_sorted = index_list_sorted_buf.data();

    launch_fill_iota_u32(stream, index_list, n_queries_probes);
    sort_query_probe_pairs_u32(stream,
                               mr,
                               clusters_to_probe,
                               cluster_labels_out.data(),
                               index_list,
                               index_list_sorted,
                               n_queries_probes);
  }

  // select and run the main search kernel
  selected<ScoreT, LutT> (*compute_similarity_select_func)(const cudaDeviceProp& dev_props,
                                                           bool manage_local_topk,
                                                           int locality_hint,
                                                           double preferred_shmem_carveout,
                                                           uint32_t pq_bits,
                                                           uint32_t pq_dim,
                                                           uint32_t precomp_data_count,
                                                           uint32_t n_queries,
                                                           uint32_t n_probes,
                                                           uint32_t topk) = nullptr;
  uint32_t precomp_data_count                                             = 0;
  switch (index.metric()) {
    case distance::DistanceType::L2SqrtExpanded:
    case distance::DistanceType::L2Expanded: {
      if constexpr (std::is_same_v<LutT, fp_8bit<5u, true>>) {
        RAFT_FAIL("Signed fp_8bit LUT is only used with signed metrics");
      } else {
        // stores basediff (query[i] - center[i])
        precomp_data_count = index.rot_dim();
        compute_similarity_select_func =
          compute_similarity_select<ScoreT, LutT, IvfSampleFilterT, tag_metric_euclidean, false>;
      }
    } break;
    case distance::DistanceType::CosineExpanded: {
      if constexpr (std::is_same_v<LutT, fp_8bit<5u, false>>) {
        RAFT_FAIL("Unsigned fp_8bit LUT is only used with non-negative metrics");
      } else {
        // stores two components (query[i], query[i] * center[i])
        precomp_data_count = index.rot_dim() * 2;
        compute_similarity_select_func =
          compute_similarity_select<ScoreT, LutT, IvfSampleFilterT, tag_metric_inner_product, true>;
      }
    } break;
    case distance::DistanceType::InnerProduct: {
      if constexpr (std::is_same_v<LutT, fp_8bit<5u, false>>) {
        RAFT_FAIL("Unsigned fp_8bit LUT is only used with non-negative metrics");
      } else {
        // stores two components (query[i], query[i] * center[i])
        precomp_data_count             = index.rot_dim() * 2;
        compute_similarity_select_func = compute_similarity_select<ScoreT,
                                                                   LutT,
                                                                   IvfSampleFilterT,
                                                                   tag_metric_inner_product,
                                                                   false>;
      }
    } break;
    default: {
      RAFT_FAIL("Unsupported metric");
    } break;
  }

  selected<ScoreT, LutT> search_instance;
  search_kernel_key search_key{manage_local_topk,
                               coresidency,
                               preferred_shmem_carveout,
                               index.pq_bits(),
                               index.pq_dim(),
                               precomp_data_count,
                               n_queries,
                               n_probes,
                               topK};
  auto& cache =
    raft::resource::get_custom_resource<search_kernel_cache<ScoreT, LutT, IvfSampleFilterT>>(handle)
      ->value;
  if (!cache.get(search_key, &search_instance)) {
    search_instance = compute_similarity_select_func(raft::resource::get_device_properties(handle),
                                                     manage_local_topk,
                                                     coresidency,
                                                     preferred_shmem_carveout,
                                                     index.pq_bits(),
                                                     index.pq_dim(),
                                                     precomp_data_count,
                                                     n_queries,
                                                     n_probes,
                                                     topK);
    cache.set(search_key, search_instance);
  }

  uint32_t* bitset_ptr   = nullptr;
  int64_t bitset_len     = 0;
  int64_t original_nbits = 0;
  if constexpr (std::is_same_v<IvfSampleFilterT,
                               cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>>) {
    bitset_ptr     = sample_filter.view().data();
    bitset_len     = sample_filter.view().size();
    original_nbits = sample_filter.view().get_original_nbits();
  }

  rmm::device_uvector<LutT> device_lut(search_instance.device_lut_size, stream, mr);
  std::optional<raft::device_vector<float>> query_kths_buf{std::nullopt};
  float* query_kths = nullptr;
  if (manage_local_topk) {
    query_kths_buf.emplace(
      raft::make_device_mdarray<float>(handle, mr, raft::make_extents<uint32_t>(n_queries)));
    launch_fill_float(stream, query_kths_buf->data_handle(), n_queries, get_dummy_kth<ScoreT>());
    query_kths = query_kths_buf->data_handle();
  }
  compute_similarity_run(search_instance,
                         stream,
                         index.rot_dim(),
                         n_probes,
                         index.pq_dim(),
                         n_queries,
                         queries_offset,
                         index.codebook_kind(),
                         topK,
                         max_samples,
                         index.centers_rot().data_handle(),
                         index.pq_centers().data_handle(),
                         index.data_ptrs().data_handle(),
                         clusters_to_probe,
                         chunk_index.data(),
                         query,
                         index_list_sorted,
                         query_kths,
                         index.inds_ptrs().data_handle(),
                         bitset_ptr,
                         bitset_len,
                         original_nbits,
                         device_lut.data(),
                         distances_buf.data(),
                         neighbors_ptr);

  // Select topk vectors for each query
  rmm::device_uvector<ScoreT> topk_dists(n_queries * topK, stream, mr);

  std::optional<raft::device_vector_view<const uint32_t>> num_samples_vector;
  if (!manage_local_topk) {
    num_samples_vector =
      raft::make_device_vector_view<const uint32_t>(num_samples.data(), n_queries);
  }

  cuvs::selection::select_k(
    handle,
    raft::make_device_matrix_view<const ScoreT, int64_t>(distances_buf.data(), n_queries, topk_len),
    raft::make_device_matrix_view<const uint32_t, int64_t>(neighbors_ptr, n_queries, topk_len),
    raft::make_device_matrix_view<ScoreT, int64_t>(topk_dists.data(), n_queries, topK),
    raft::make_device_matrix_view<uint32_t, int64_t>(neighbors_uint32, n_queries, topK),
    true,
    false,
    cuvs::selection::SelectAlgo::kAuto,
    num_samples_vector);

  // Postprocessing
  launch_postprocess_distances<ScoreT>(stream,
                                       distances,
                                       topk_dists.data(),
                                       index.metric(),
                                       n_queries,
                                       topK,
                                       scaling_factor,
                                       index.metric() != distance::DistanceType::CosineExpanded);
  static_assert(std::is_same_v<IdxT, int64_t>);
  launch_postprocess_neighbors_i64(neighbors,
                                   neighbors_uint32,
                                   index.inds_ptrs().data_handle(),
                                   clusters_to_probe,
                                   chunk_index.data(),
                                   n_queries,
                                   n_probes,
                                   topK,
                                   stream);
}

/**
 * This structure helps selecting a proper instance of the worker search function,
 * which contains a few template parameters.
 */
template <typename IdxT, typename IvfSampleFilterT>
struct ivfpq_search {
 public:
  using fun_t = decltype(&ivfpq_search_worker<float, float, IvfSampleFilterT, IdxT>);

  /**
   * Select an instance of the ivf-pq search function based on search tuning parameters,
   * such as the look-up data type or the internal score type.
   */
  static auto fun(const search_params& params, distance::DistanceType metric) -> fun_t
  {
    return fun_try_score_t(params, metric);
  }

 private:
  template <typename ScoreT, typename LutT>
  static auto filter_reasonable_instances(const search_params& params) -> fun_t
  {
    if constexpr (sizeof(ScoreT) >= sizeof(LutT)) {
      return ivfpq_search_worker<ScoreT, LutT, IvfSampleFilterT, IdxT>;
    } else {
      RAFT_FAIL(
        "Unexpected lut_dtype / internal_distance_dtype combination (%d, %d). "
        "Size of the internal_distance_dtype should be not smaller than the size of the lut_dtype.",
        int(params.lut_dtype),
        int(params.internal_distance_dtype));
    }
  }

  template <typename ScoreT>
  static auto fun_try_lut_t(const search_params& params, distance::DistanceType metric) -> fun_t
  {
    bool signed_metric = false;
    switch (metric) {
      case cuvs::distance::DistanceType::CosineExpanded: signed_metric = true; break;
      case cuvs::distance::DistanceType::InnerProduct: signed_metric = true; break;
      default: break;
    }

    switch (params.lut_dtype) {
      case CUDA_R_32F: return filter_reasonable_instances<ScoreT, float>(params);
      case CUDA_R_16F: return filter_reasonable_instances<ScoreT, half>(params);
      case CUDA_R_8U:
      case CUDA_R_8I:
        if (signed_metric) {
          return filter_reasonable_instances<ScoreT, fp_8bit<5, true>>(params);
        } else {
          return filter_reasonable_instances<ScoreT, fp_8bit<5, false>>(params);
        }
      default: RAFT_FAIL("Unexpected lut_dtype (%d)", int(params.lut_dtype));
    }
  }

  static auto fun_try_score_t(const search_params& params, distance::DistanceType metric) -> fun_t
  {
    switch (params.internal_distance_dtype) {
      case CUDA_R_32F: return fun_try_lut_t<float>(params, metric);
      case CUDA_R_16F: return fun_try_lut_t<half>(params, metric);
      default:
        RAFT_FAIL("Unexpected internal_distance_dtype (%d)", int(params.internal_distance_dtype));
    }
  }
};

/**
 * A heuristic for bounding the number of queries in compute similarity kernel batch, to improve GPU
 * utilization. (based on the number of SMs and the work size). A major restriction here is the
 * max_samples - how many intermediate results may be kept in memory.
 */
inline auto get_max_fine_batch_size(raft::resources const& res,
                                    uint32_t k,
                                    uint32_t n_probes,
                                    uint32_t n_queries,
                                    uint32_t max_samples) -> uint32_t
{
  uint32_t max_batch_size = n_queries;
  uint32_t n_ctas_total   = raft::resource::get_device_properties(res).multiProcessorCount * 2;
  uint32_t n_ctas_total_per_batch = n_ctas_total / max_batch_size;
  float utilization               = float(n_ctas_total_per_batch * max_batch_size) / n_ctas_total;
  if (n_ctas_total_per_batch > 1 || (n_ctas_total_per_batch == 1 && utilization < 0.6)) {
    uint32_t n_ctas_total_per_batch_1 = n_ctas_total_per_batch + 1;
    uint32_t max_batch_size_1         = n_ctas_total / n_ctas_total_per_batch_1;
    float utilization_1 = float(n_ctas_total_per_batch_1 * max_batch_size_1) / n_ctas_total;
    if (utilization < utilization_1) { max_batch_size = max_batch_size_1; }
  }
  // Check in the tmp distance buffer is not too big
  auto ws_size = [k, n_probes, max_samples](uint32_t bs) -> uint64_t {
    const uint64_t buffers_fused     = 12ull * k * n_probes;
    const uint64_t buffers_non_fused = 4ull * max_samples;
    const uint64_t other             = 32ull * n_probes;
    return static_cast<uint64_t>(bs) *
           (other + (is_local_topk_feasible(k, n_probes, bs) ? buffers_fused : buffers_non_fused));
  };

  // Use only 40% of the available workspace memory as the coarse batch allocations have not been
  // allocated yet. Also limit the maximum to 1GB to avoid conflicts in case the workspace is shared
  // with the large workspace.
  const auto free_ws_size = raft::resource::get_workspace_free_bytes(res);
  const auto max_ws_size =
    std::min<size_t>((free_ws_size * size_t{40}) / size_t{100}, size_t{1} << 30);
  if (ws_size(max_batch_size) > max_ws_size) {
    uint32_t smaller_batch_size = raft::bound_by_power_of_two(max_batch_size);
    // gradually reduce the batch size until we fit into the max size limit.
    while (smaller_batch_size > 1 && ws_size(smaller_batch_size) > max_ws_size) {
      smaller_batch_size >>= 1;
    }
    return smaller_batch_size;
  }
  return max_batch_size;
}

/**
 * A heuristic for bounding the number of queries per batch for the outer loop of the search,
 * to improve GPU utilization and memory usage.
 */
inline auto get_max_coarse_batch_size(raft::resources const& res,
                                      const search_params& params,
                                      uint32_t n_probes,
                                      uint32_t n_lists,
                                      uint32_t n_queries,
                                      uint32_t dim_ext,
                                      uint32_t rot_dim) -> uint32_t
{
  size_t gemm_elem_size;
  size_t qc_elem_size;
  switch (params.coarse_search_dtype) {
    case CUDA_R_32F:
      gemm_elem_size = 4;
      qc_elem_size   = 4;
      break;
    case CUDA_R_16F:
      gemm_elem_size = 2;
      qc_elem_size   = 2;
      break;
    case CUDA_R_8I:
      gemm_elem_size = 1;
      qc_elem_size   = 4;
      break;
    default: RAFT_FAIL("Unexpected coarse_search_dtype (%d)", int(params.coarse_search_dtype));
  }
  // Persistent allocations that live for the entire search call.
  auto persistent_per_query = static_cast<size_t>(dim_ext) * gemm_elem_size +
                              static_cast<size_t>(rot_dim) * sizeof(float) +
                              static_cast<size_t>(n_probes) * sizeof(uint32_t);
  // Transient allocations during coarse search (select_clusters): qc_distances + cluster_dists.
  auto transient_per_query = static_cast<size_t>(n_lists + n_probes) * qc_elem_size;
  auto total_per_query     = persistent_per_query + transient_per_query;

  // Use only 40% of the available workspace memory as the coarse batch allocations have not been
  // allocated yet. Also limit the maximum to 1GB to avoid conflicts in case the workspace is shared
  // with the large workspace.
  const auto free_ws_size = raft::resource::get_workspace_free_bytes(res);
  const auto available_ws_size =
    std::min<size_t>((free_ws_size * size_t{40}) / size_t{100}, size_t{1} << 30);
  auto max_per_ws = available_ws_size / total_per_query;
  return std::max<uint32_t>(
    1,
    std::min<uint32_t>(max_per_ws, std::min<uint32_t>(params.max_internal_batch_size, n_queries)));
}

template <typename T, typename IdxT>
inline auto get_rotation_matrix(const raft::resources& res, const index<IdxT>& index)
  -> raft::device_matrix_view<const T, uint32_t, raft::row_major>
{
  if constexpr (std::is_same_v<T, float>) { return index.rotation_matrix(); }
  if constexpr (std::is_same_v<T, half>) { return index.rotation_matrix_half(res); }
  if constexpr (std::is_same_v<T, int8_t>) { return index.rotation_matrix_int8(res); }
}

template <typename T, typename IdxT>
inline auto get_centers(const raft::resources& res, const index<IdxT>& index)
  -> raft::device_matrix_view<const T, uint32_t, raft::row_major>
{
  if constexpr (std::is_same_v<T, float>) { return index.centers(); }
  if constexpr (std::is_same_v<T, half>) { return index.centers_half(res); }
  if constexpr (std::is_same_v<T, int8_t>) { return index.centers_int8(res); }
}

template <typename IdxT, typename IvfSampleFilterT>
void search_with_filter_impl(raft::resources const& handle,
                             const search_params& params,
                             const index<IdxT>& index,
                             const void* queries,
                             uint32_t n_queries,
                             uint32_t k,
                             IdxT* neighbors,
                             float* distances,
                             IvfSampleFilterT sample_filter,
                             const query_converter& converter)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_pq::search(n_queries = %u, n_probes = %u, k = %u, dim = %zu)",
    n_queries,
    params.n_probes,
    k,
    index.dim());

  RAFT_EXPECTS(
    params.internal_distance_dtype == CUDA_R_16F || params.internal_distance_dtype == CUDA_R_32F,
    "internal_distance_dtype must be either CUDA_R_16F or CUDA_R_32F");
  RAFT_EXPECTS(params.lut_dtype == CUDA_R_16F || params.lut_dtype == CUDA_R_32F ||
                 params.lut_dtype == CUDA_R_8U,
               "lut_dtype must be CUDA_R_16F, CUDA_R_32F or CUDA_R_8U");
  RAFT_EXPECTS(k > 0, "parameter `k` in top-k must be positive.");
  RAFT_EXPECTS(
    k <= index.size(),
    "parameter `k` (%u) in top-k must not be larger that the total size of the index (%zu)",
    k,
    static_cast<uint64_t>(index.size()));
  RAFT_EXPECTS(params.n_probes > 0,
               "n_probes (number of clusters to probe in the search) must be positive.");
  RAFT_EXPECTS(index.codes_layout() == list_layout::INTERLEAVED,
               "IVF-PQ search requires INTERLEAVED codes layout. FLAT layout is not supported for "
               "GPU search.");

  switch (utils::check_pointer_residency(queries, neighbors, distances)) {
    case utils::pointer_residency::device_only:
    case utils::pointer_residency::host_and_device: break;
    default: RAFT_FAIL("all pointers must be accessible from the device.");
  }

  auto stream = raft::resource::get_cuda_stream(handle);

  auto dim = index.dim();
  // int8_t coarse search uses more padding than others.
  auto dim_ext  = params.coarse_search_dtype == CUDA_R_8I
                    ? get_centers<int8_t, IdxT>(handle, index).extent(1)
                    : index.dim_ext();
  auto n_probes = std::min<uint32_t>(params.n_probes, index.n_lists());

  uint32_t max_samples = 0;
  {
    IdxT ms = raft::round_up_safe<IdxT>(index.accum_sorted_sizes()(n_probes), IdxT{128});
    RAFT_EXPECTS(ms <= IdxT(std::numeric_limits<uint32_t>::max()),
                 "The maximum sample size is too big.");
    max_samples = ms;
  }

  auto mr = raft::resource::get_workspace_resource_ref(handle);

  // Maximum number of query vectors to search at the same time.
  // Number of queries in the outer loop, which includes query transform and coarse search.
  const auto max_bs_outer = get_max_coarse_batch_size(
    handle, params, n_probes, index.n_lists(), n_queries, dim_ext, index.rot_dim());
  // Number of queries in the inner loop, which includes the fine search;
  // This is usually smaller than the outer loop when the non-fused kernel has to keep intermediate
  // results in the device memory.
  auto max_bs_inner = get_max_fine_batch_size(handle, k, n_probes, max_bs_outer, max_samples);

  using some_query_t = std::
    variant<rmm::device_uvector<float>, rmm::device_uvector<half>, rmm::device_uvector<int8_t>>;
  some_query_t gemm_queries(
    params.coarse_search_dtype == CUDA_R_32F
      ? std::move(some_query_t{
          std::in_place_type_t<rmm::device_uvector<float>>{}, max_bs_outer * dim_ext, stream, mr})
    : params.coarse_search_dtype == CUDA_R_16F
      ? std::move(some_query_t{
          std::in_place_type_t<rmm::device_uvector<half>>{}, max_bs_outer * dim_ext, stream, mr})
    : params.coarse_search_dtype == CUDA_R_8I
      ? std::move(some_query_t{
          std::in_place_type_t<rmm::device_uvector<int8_t>>{}, max_bs_outer * dim_ext, stream, mr})
      : throw raft::logic_error("Unsupported coarse_search_dtype (only CUDA_R_32F, "
                                "CUDA_R_16F, and CUDA_R_8I are supported)"));
  rmm::device_uvector<float> rot_queries(max_bs_outer * index.rot_dim(), stream, mr);
  rmm::device_uvector<uint32_t> clusters_to_probe(max_bs_outer * n_probes, stream, mr);

  auto search_instance = ivfpq_search<IdxT, IvfSampleFilterT>::fun(params, index.metric());

  for (uint32_t offset_q = 0; offset_q < n_queries; offset_q += max_bs_outer) {
    uint32_t queries_batch = std::min<uint32_t>(max_bs_outer, n_queries - offset_q);
    raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> batch_scope(
      "ivf_pq::search-batch(queries: %u - %u)", offset_q, offset_q + queries_batch);

    const void* batch_queries = static_cast<const std::byte*>(queries) +
                                static_cast<size_t>(dim) * offset_q * converter.elem_size;

    std::visit(
      [&](auto&& gemm_qs) {
        using gemm_type  = std::remove_reference_t<decltype(gemm_qs)>;
        using value_type = std::remove_cv_t<typename gemm_type::value_type>;
        return select_clusters(handle,
                               clusters_to_probe.data(),
                               gemm_qs.data(),
                               queries_batch,
                               n_probes,
                               index.n_lists(),
                               dim,
                               dim_ext,
                               index.metric(),
                               batch_queries,
                               get_centers<value_type, IdxT>(handle, index).data_handle(),
                               mr,
                               converter);
      },
      gemm_queries);

    // Rotate queries
    std::visit(
      [&](auto&& gemm_qs) {
        using gemm_type  = std::remove_reference_t<decltype(gemm_qs)>;
        using value_type = std::remove_cv_t<typename gemm_type::value_type>;
        float alpha      = std::is_same_v<value_type, int8_t> ? 1.0 / 128.0 / 128.0 : 1.0;
        float beta       = 0.0;
        raft::linalg::gemm(handle,
                           true,
                           false,
                           index.rot_dim(),
                           queries_batch,
                           dim,
                           &alpha,
                           get_rotation_matrix<value_type, IdxT>(handle, index).data_handle(),
                           dim,
                           gemm_qs.data(),
                           dim_ext,
                           &beta,
                           rot_queries.data(),
                           index.rot_dim(),
                           stream.get());
      },
      gemm_queries);
    if (index.metric() == distance::DistanceType::CosineExpanded) {
      row_normalize_l2(
        handle, rot_queries.data(), static_cast<int64_t>(max_bs_outer), index.rot_dim());
    }
    for (uint32_t offset_b = 0; offset_b < queries_batch; offset_b += max_bs_inner) {
      uint32_t batch_size = std::min<uint32_t>(max_bs_inner, queries_batch - offset_b);
      /* The distance calculation is done in the rotated/transformed space;
         as long as `index.rotation_matrix()` is orthogonal, the distances and thus results are
         preserved.
       */
      search_instance(handle,
                      index,
                      max_samples,
                      n_probes,
                      k,
                      batch_size,
                      offset_q + offset_b,
                      clusters_to_probe.data() + uint64_t(n_probes) * offset_b,
                      rot_queries.data() + uint64_t(index.rot_dim()) * offset_b,
                      neighbors + uint64_t(k) * (offset_q + offset_b),
                      distances + uint64_t(k) * (offset_q + offset_b),
                      converter.scaling_factor,
                      params.preferred_shmem_carveout,
                      sample_filter);
    }
  }
}

template <typename IdxT>
void search_common(raft::resources const& handle,
                   const search_params& params,
                   const index<IdxT>& idx,
                   const void* queries,
                   uint32_t n_queries,
                   uint32_t k,
                   IdxT* neighbors,
                   float* distances,
                   const cuvs::neighbors::filtering::base_filter& sample_filter_ref,
                   const query_converter& converter)
{
  try {
    auto& sample_filter =
      dynamic_cast<const cuvs::neighbors::filtering::none_sample_filter&>(sample_filter_ref);
    return search_with_filter_impl(
      handle, params, idx, queries, n_queries, k, neighbors, distances, sample_filter, converter);
  } catch (const std::bad_cast&) {
  }

  try {
    auto& sample_filter =
      dynamic_cast<const cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>&>(
        sample_filter_ref);
    return search_with_filter_impl(
      handle, params, idx, queries, n_queries, k, neighbors, distances, sample_filter, converter);
  } catch (const std::bad_cast&) {
    RAFT_FAIL("Unsupported sample filter type");
  }
}

template void search_common<int64_t>(
  raft::resources const& handle,
  const search_params& params,
  const index<int64_t>& idx,
  const void* queries,
  uint32_t n_queries,
  uint32_t k,
  int64_t* neighbors,
  float* distances,
  const cuvs::neighbors::filtering::base_filter& sample_filter_ref,
  const query_converter& converter);

#define CUVS_INST_IVF_PQ_SEARCH_DETAIL(T)                                                       \
  template void search<T, int64_t>(raft::resources const&,                                      \
                                   const search_params&,                                        \
                                   const index<int64_t>&,                                       \
                                   raft::device_matrix_view<const T, int64_t, raft::row_major>, \
                                   raft::device_matrix_view<int64_t, int64_t, raft::row_major>, \
                                   raft::device_matrix_view<float, int64_t, raft::row_major>,   \
                                   const cuvs::neighbors::filtering::base_filter&);

CUVS_INST_IVF_PQ_SEARCH_DETAIL(float);
CUVS_INST_IVF_PQ_SEARCH_DETAIL(half);
CUVS_INST_IVF_PQ_SEARCH_DETAIL(int8_t);
CUVS_INST_IVF_PQ_SEARCH_DETAIL(uint8_t);
#undef CUVS_INST_IVF_PQ_SEARCH_DETAIL

}  // namespace cuvs::neighbors::ivf_pq::detail

#include "detail/knn_merge_parts.hpp"
#include "ivf_common.cuh"
#include "ivf_common_kernels.hpp"
#include "ivf_sq/ivf_sq_serialize.cuh"
#include "scann/detail/scann_serialize.cuh"
#include <cstring>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_binary.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <cuvs/neighbors/ivf_sq.hpp>
#include <cuvs/neighbors/knn_merge_parts.hpp>
#include <cuvs/neighbors/scann.hpp>
#include <limits>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <rmm/device_buffer.hpp>

namespace cuvs::neighbors::ivf::detail {

void calc_chunk_indices::configured::operator()(const uint32_t* cluster_sizes,
                                                const uint32_t* clusters_to_probe,
                                                uint32_t* chunk_indices,
                                                uint32_t* n_samples,
                                                cuda::stream_ref stream)
{
  RAFT_CUDA_TRY(launch_chunk_indices(grid_dim,
                                     block_dim,
                                     n_probes,
                                     cluster_sizes,
                                     clusters_to_probe,
                                     chunk_indices,
                                     n_samples,
                                     stream.get()));
}

// Helper function to sort cluster sizes using CUB, extracted from template to avoid
// including cub/device/* in the header file
void sort_cluster_sizes_descending(uint32_t* input,
                                   uint32_t* output,
                                   uint32_t n_lists,
                                   cuda::stream_ref stream,
                                   cuda::mr::device_resource_ref tmp_res)
{
  size_t bytes = 0;
  RAFT_CUDA_TRY(sort_cluster_sizes(nullptr, bytes, input, output, n_lists, stream.get()));
  rmm::device_buffer workspace(bytes, stream, tmp_res);
  RAFT_CUDA_TRY(sort_cluster_sizes(workspace.data(), bytes, input, output, n_lists, stream.get()));
}

void fill_invalid_record_unsigned(cuda::stream_ref stream, uint32_t* dst, size_t n)
{
  launch_fill_invalid_record(stream.get(), dst, n, cuvs::neighbors::ivf::kInvalidRecord<uint32_t>);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void fill_invalid_record_unsigned(cuda::stream_ref stream, uint64_t* dst, size_t n)
{
  launch_fill_invalid_record(stream.get(), dst, n, cuvs::neighbors::ivf::kInvalidRecord<uint64_t>);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::neighbors::ivf::detail

namespace cuvs::neighbors::ivf_flat {

template <typename T, typename IdxT>
index<T, IdxT>::index(raft::resources const& res)
  : index(res, cuvs::distance::DistanceType::L2Expanded, 0, false, false, 0)
{
}

template <typename T, typename IdxT>
index<T, IdxT>::index(raft::resources const& res, const index_params& params, uint32_t dim)
  : index(res,
          params.metric,
          params.n_lists,
          params.adaptive_centers,
          params.conservative_memory_allocation,
          dim)
{
}

template <typename T, typename IdxT>
index<T, IdxT>::index(raft::resources const& res,
                      cuvs::distance::DistanceType metric,
                      uint32_t n_lists,
                      bool adaptive_centers,
                      bool conservative_memory_allocation,
                      uint32_t dim)
  : cuvs::neighbors::index(),
    veclen_(calculate_veclen(dim)),
    metric_(metric),
    adaptive_centers_(adaptive_centers),
    conservative_memory_allocation_{conservative_memory_allocation},
    lists_{n_lists},
    list_sizes_{raft::make_device_vector<uint32_t, uint32_t>(res, n_lists)},
    centers_(raft::make_device_matrix<float, uint32_t>(res, n_lists, dim)),
    center_norms_(std::nullopt),
    data_ptrs_{raft::make_device_vector<T*, uint32_t>(res, n_lists)},
    inds_ptrs_{raft::make_device_vector<IdxT*, uint32_t>(res, n_lists)},
    accum_sorted_sizes_{raft::make_host_vector<IdxT, uint32_t>(n_lists + 1)}
{
  check_consistency();
  accum_sorted_sizes_(n_lists) = 0;
}

template <typename T, typename IdxT>
uint32_t index<T, IdxT>::veclen() const noexcept
{
  return veclen_;
}

template <typename T, typename IdxT>
cuvs::distance::DistanceType index<T, IdxT>::metric() const noexcept
{
  return metric_;
}

template <typename T, typename IdxT>
bool index<T, IdxT>::adaptive_centers() const noexcept
{
  return adaptive_centers_;
}

template <typename T, typename IdxT>
raft::device_vector_view<uint32_t, uint32_t> index<T, IdxT>::list_sizes() noexcept
{
  return list_sizes_.view();
}

template <typename T, typename IdxT>
raft::device_vector_view<const uint32_t, uint32_t> index<T, IdxT>::list_sizes() const noexcept
{
  return list_sizes_.view();
}

template <typename T, typename IdxT>
raft::device_matrix_view<float, uint32_t, raft::row_major> index<T, IdxT>::centers() noexcept
{
  return centers_.view();
}

template <typename T, typename IdxT>
raft::device_matrix_view<const float, uint32_t, raft::row_major> index<T, IdxT>::centers()
  const noexcept
{
  return centers_.view();
}

template <typename T, typename IdxT>
std::optional<raft::device_vector_view<float, uint32_t>> index<T, IdxT>::center_norms() noexcept
{
  if (center_norms_.has_value()) {
    return std::make_optional<raft::device_vector_view<float, uint32_t>>(center_norms_->view());
  } else {
    return std::nullopt;
  }
}

template <typename T, typename IdxT>
std::optional<raft::device_vector_view<const float, uint32_t>> index<T, IdxT>::center_norms()
  const noexcept
{
  if (center_norms_.has_value()) {
    return std::make_optional<raft::device_vector_view<const float, uint32_t>>(
      center_norms_->view());
  } else {
    return std::nullopt;
  }
}

template <typename T, typename IdxT>
auto index<T, IdxT>::accum_sorted_sizes() noexcept -> raft::host_vector_view<IdxT, uint32_t>
{
  return accum_sorted_sizes_.view();
}

template <typename T, typename IdxT>
[[nodiscard]] auto index<T, IdxT>::accum_sorted_sizes() const noexcept
  -> raft::host_vector_view<const IdxT, uint32_t>
{
  return accum_sorted_sizes_.view();
}

template <typename T, typename IdxT>
IdxT index<T, IdxT>::size() const noexcept
{
  return accum_sorted_sizes()(n_lists());
}

template <typename T, typename IdxT>
uint32_t index<T, IdxT>::dim() const noexcept
{
  return centers_.extent(1);
}

template <typename T, typename IdxT>
uint32_t index<T, IdxT>::n_lists() const noexcept
{
  return lists_.size();
}

template <typename T, typename IdxT>
raft::device_vector_view<T*, uint32_t> index<T, IdxT>::data_ptrs() noexcept
{
  return data_ptrs_.view();
}

template <typename T, typename IdxT>
raft::device_vector_view<T* const, uint32_t> index<T, IdxT>::data_ptrs() const noexcept
{
  return data_ptrs_.view();
}

template <typename T, typename IdxT>
raft::device_vector_view<IdxT*, uint32_t> index<T, IdxT>::inds_ptrs() noexcept
{
  return inds_ptrs_.view();
}

template <typename T, typename IdxT>
raft::device_vector_view<IdxT* const, uint32_t> index<T, IdxT>::inds_ptrs() const noexcept
{
  return inds_ptrs_.view();
}

template <typename T, typename IdxT>
bool index<T, IdxT>::conservative_memory_allocation() const noexcept
{
  return conservative_memory_allocation_;
}

template <typename T, typename IdxT>
void index<T, IdxT>::allocate_center_norms(raft::resources const& res)
{
  switch (metric_) {
    case cuvs::distance::DistanceType::L2Expanded:
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Unexpanded:
    case cuvs::distance::DistanceType::L2SqrtUnexpanded:
    case cuvs::distance::DistanceType::CosineExpanded:
      center_norms_ = raft::make_device_vector<float, uint32_t>(res, n_lists());
      break;
    default: center_norms_ = std::nullopt;
  }
}

template <typename T, typename IdxT>
std::vector<std::shared_ptr<list_data<T, IdxT>>>& index<T, IdxT>::lists() noexcept
{
  return lists_;
}

template <typename T, typename IdxT>
const std::vector<std::shared_ptr<list_data<T, IdxT>>>& index<T, IdxT>::lists() const noexcept
{
  return lists_;
}

template <typename T, typename IdxT>
void index<T, IdxT>::check_consistency()
{
  auto n_lists = lists_.size();
  RAFT_EXPECTS(dim() % veclen_ == 0, "dimensionality is not a multiple of the veclen");
  RAFT_EXPECTS(list_sizes_.extent(0) == n_lists, "inconsistent list size");
  RAFT_EXPECTS(data_ptrs_.extent(0) == n_lists, "inconsistent list size");
  RAFT_EXPECTS(inds_ptrs_.extent(0) == n_lists, "inconsistent list size");
  RAFT_EXPECTS(                                       //
    (centers_.extent(0) == list_sizes_.extent(0)) &&  //
      (!center_norms_.has_value() || centers_.extent(0) == center_norms_->extent(0)),
    "inconsistent number of lists (clusters)");
}

template struct CUVS_EXPORT index<float, uint32_t>;  // Used for refine function
template struct CUVS_EXPORT index<float, int64_t>;
template struct CUVS_EXPORT index<half, int64_t>;
template struct CUVS_EXPORT index<int8_t, int64_t>;
template struct CUVS_EXPORT index<uint8_t, int64_t>;

}  // namespace cuvs::neighbors::ivf_flat

namespace cuvs::neighbors::ivf_sq {

template <typename CodeT>
index<CodeT>::index(raft::resources const& res)
  : index(res, cuvs::distance::DistanceType::L2Expanded, 0, 0, false)
{
}

template <typename CodeT>
index<CodeT>::index(raft::resources const& res, const index_params& params, uint32_t dim)
  : index(res, params.metric, params.n_lists, dim, params.conservative_memory_allocation)
{
}

template <typename CodeT>
index<CodeT>::index(raft::resources const& res,
                    cuvs::distance::DistanceType metric,
                    uint32_t n_lists,
                    uint32_t dim,
                    bool conservative_memory_allocation)
  : cuvs::neighbors::index(),
    metric_(metric),
    conservative_memory_allocation_(conservative_memory_allocation),
    lists_{n_lists},
    list_sizes_{raft::make_device_vector<uint32_t, uint32_t>(res, n_lists)},
    centers_(raft::make_device_matrix<float, uint32_t>(res, n_lists, dim)),
    center_norms_(std::nullopt),
    sq_vmin_{raft::make_device_vector<float, uint32_t>(res, dim)},
    sq_delta_{raft::make_device_vector<float, uint32_t>(res, dim)},
    data_ptrs_{raft::make_device_vector<CodeT*, uint32_t>(res, n_lists)},
    inds_ptrs_{raft::make_device_vector<int64_t*, uint32_t>(res, n_lists)},
    accum_sorted_sizes_{raft::make_host_vector<int64_t, uint32_t>(n_lists + 1)}
{
  check_consistency();
  auto stream = raft::resource::get_cuda_stream(res);
  std::memset(accum_sorted_sizes_.data_handle(), 0, accum_sorted_sizes_.size() * sizeof(int64_t));
  RAFT_CUDA_TRY(cudaMemsetAsync(
    list_sizes_.data_handle(), 0, list_sizes_.size() * sizeof(uint32_t), stream.get()));
  RAFT_CUDA_TRY(
    cudaMemsetAsync(data_ptrs_.data_handle(), 0, data_ptrs_.size() * sizeof(CodeT*), stream.get()));
  RAFT_CUDA_TRY(cudaMemsetAsync(
    inds_ptrs_.data_handle(), 0, inds_ptrs_.size() * sizeof(int64_t*), stream.get()));
}

template <typename CodeT>
cuvs::distance::DistanceType index<CodeT>::metric() const noexcept
{
  return metric_;
}

template <typename CodeT>
int64_t index<CodeT>::size() const noexcept
{
  return accum_sorted_sizes()(n_lists());
}

template <typename CodeT>
uint32_t index<CodeT>::dim() const noexcept
{
  return centers_.extent(1);
}

template <typename CodeT>
uint32_t index<CodeT>::n_lists() const noexcept
{
  return lists_.size();
}

template <typename CodeT>
bool index<CodeT>::conservative_memory_allocation() const noexcept
{
  return conservative_memory_allocation_;
}

template <typename CodeT>
raft::device_vector_view<uint32_t, uint32_t> index<CodeT>::list_sizes() noexcept
{
  return list_sizes_.view();
}

template <typename CodeT>
raft::device_vector_view<const uint32_t, uint32_t> index<CodeT>::list_sizes() const noexcept
{
  return list_sizes_.view();
}

template <typename CodeT>
raft::device_matrix_view<float, uint32_t, raft::row_major> index<CodeT>::centers() noexcept
{
  return centers_.view();
}

template <typename CodeT>
raft::device_matrix_view<const float, uint32_t, raft::row_major> index<CodeT>::centers()
  const noexcept
{
  return centers_.view();
}

template <typename CodeT>
std::optional<raft::device_vector_view<float, uint32_t>> index<CodeT>::center_norms() noexcept
{
  if (center_norms_.has_value()) {
    return std::make_optional<raft::device_vector_view<float, uint32_t>>(center_norms_->view());
  } else {
    return std::nullopt;
  }
}

template <typename CodeT>
std::optional<raft::device_vector_view<const float, uint32_t>> index<CodeT>::center_norms()
  const noexcept
{
  if (center_norms_.has_value()) {
    return std::make_optional<raft::device_vector_view<const float, uint32_t>>(
      center_norms_->view());
  } else {
    return std::nullopt;
  }
}

template <typename CodeT>
void index<CodeT>::allocate_center_norms(raft::resources const& res)
{
  switch (metric_) {
    case cuvs::distance::DistanceType::L2Expanded:
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Unexpanded:
    case cuvs::distance::DistanceType::L2SqrtUnexpanded:
    case cuvs::distance::DistanceType::CosineExpanded:
      center_norms_ = raft::make_device_vector<float, uint32_t>(res, n_lists());
      break;
    default: center_norms_ = std::nullopt;
  }
}

template <typename CodeT>
raft::device_vector_view<float, uint32_t> index<CodeT>::sq_vmin() noexcept
{
  return sq_vmin_.view();
}

template <typename CodeT>
raft::device_vector_view<const float, uint32_t> index<CodeT>::sq_vmin() const noexcept
{
  return sq_vmin_.view();
}

template <typename CodeT>
raft::device_vector_view<float, uint32_t> index<CodeT>::sq_delta() noexcept
{
  return sq_delta_.view();
}

template <typename CodeT>
raft::device_vector_view<const float, uint32_t> index<CodeT>::sq_delta() const noexcept
{
  return sq_delta_.view();
}

template <typename CodeT>
raft::host_vector_view<int64_t, uint32_t> index<CodeT>::accum_sorted_sizes() noexcept
{
  return accum_sorted_sizes_.view();
}

template <typename CodeT>
raft::host_vector_view<const int64_t, uint32_t> index<CodeT>::accum_sorted_sizes() const noexcept
{
  return accum_sorted_sizes_.view();
}

template <typename CodeT>
raft::device_vector_view<CodeT*, uint32_t> index<CodeT>::data_ptrs() noexcept
{
  return data_ptrs_.view();
}

template <typename CodeT>
raft::device_vector_view<CodeT* const, uint32_t> index<CodeT>::data_ptrs() const noexcept
{
  return data_ptrs_.view();
}

template <typename CodeT>
raft::device_vector_view<int64_t*, uint32_t> index<CodeT>::inds_ptrs() noexcept
{
  return inds_ptrs_.view();
}

template <typename CodeT>
raft::device_vector_view<int64_t* const, uint32_t> index<CodeT>::inds_ptrs() const noexcept
{
  return inds_ptrs_.view();
}

template <typename CodeT>
std::vector<std::shared_ptr<list_data<CodeT, int64_t>>>& index<CodeT>::lists() noexcept
{
  return lists_;
}

template <typename CodeT>
const std::vector<std::shared_ptr<list_data<CodeT, int64_t>>>& index<CodeT>::lists() const noexcept
{
  return lists_;
}

template <typename CodeT>
void index<CodeT>::check_consistency()
{
  auto n_lists = lists_.size();
  RAFT_EXPECTS(list_sizes_.extent(0) == n_lists, "inconsistent list size");
  RAFT_EXPECTS(data_ptrs_.extent(0) == n_lists, "inconsistent list size");
  RAFT_EXPECTS(inds_ptrs_.extent(0) == n_lists, "inconsistent list size");
  RAFT_EXPECTS((centers_.extent(0) == list_sizes_.extent(0)) &&
                 (!center_norms_.has_value() || centers_.extent(0) == center_norms_->extent(0)),
               "inconsistent number of lists (clusters)");
  RAFT_EXPECTS(sq_vmin_.extent(0) == centers_.extent(1),
               "sq_vmin size (%u) does not match dim (%u)",
               static_cast<uint32_t>(sq_vmin_.extent(0)),
               static_cast<uint32_t>(centers_.extent(1)));
  RAFT_EXPECTS(sq_delta_.extent(0) == centers_.extent(1),
               "sq_delta size (%u) does not match dim (%u)",
               static_cast<uint32_t>(sq_delta_.extent(0)),
               static_cast<uint32_t>(centers_.extent(1)));
}

template struct CUVS_EXPORT index<uint8_t>;

}  // namespace cuvs::neighbors::ivf_sq

namespace cuvs::neighbors::ivf_binary {
namespace {

uint32_t encoded_length(uint32_t dim)
{
  RAFT_EXPECTS(dim > 0, "The dimension of a binary index must be positive");
  RAFT_EXPECTS(dim <= std::numeric_limits<uint32_t>::max() / 8,
               "The binary dimension is too large for the per-bit center statistics");
  return raft::div_rounding_up_safe<uint32_t>(dim, 8);
}

template <typename T>
void zero_fill(raft::resources const& res, T* ptr, size_t n)
{
  if (n != 0) {
    RAFT_CUDA_TRY(
      cudaMemsetAsync(ptr, 0, n * sizeof(T), raft::resource::get_cuda_stream(res).get()));
  }
}

}  // namespace

template <typename IdxT>
index<IdxT>::index(raft::resources const& res)
  : adaptive_centers_{false},
    quantizer_{},
    centers_{raft::make_device_matrix<uint8_t, int64_t>(res, 0, 0)},
    center_counts_{raft::make_device_matrix<uint32_t, int64_t>(res, 0, 0)},
    lists_{res}
{
}

template <typename IdxT>
index<IdxT>::index(raft::resources const& res, const index_params& params, uint32_t dim)
  : adaptive_centers_{params.adaptive_centers},
    quantizer_{dim},
    centers_{raft::make_device_matrix<uint8_t, int64_t>(res, params.n_lists, encoded_length(dim))},
    center_counts_{raft::make_device_matrix<uint32_t, int64_t>(
      res,
      params.adaptive_centers ? params.n_lists : 0,
      params.adaptive_centers ? int64_t{8} * encoded_length(dim) : 0)},
    lists_{res,
           cuvs::distance::DistanceType::BitwiseHamming,
           params.n_lists,
           false,
           params.conservative_memory_allocation,
           encoded_length(dim)}
{
  zero_fill(res, center_counts_.data_handle(), center_counts_.size());
  // The lists reserve floating-point centers that are not used by the binary index.
  zero_fill(res, lists_.centers().data_handle(), lists_.centers().size());
}

template <typename IdxT>
uint32_t index<IdxT>::dim() const noexcept
{
  return quantizer_.dim();
}

template <typename IdxT>
uint32_t index<IdxT>::storage_dim() const noexcept
{
  return static_cast<uint32_t>(centers_.extent(1));
}

template <typename IdxT>
uint32_t index<IdxT>::n_lists() const noexcept
{
  return lists_.n_lists();
}

template <typename IdxT>
IdxT index<IdxT>::size() const noexcept
{
  return lists_.size();
}

template <typename IdxT>
bool index<IdxT>::adaptive_centers() const noexcept
{
  return adaptive_centers_;
}

template <typename IdxT>
bool index<IdxT>::conservative_memory_allocation() const noexcept
{
  return lists_.conservative_memory_allocation();
}

template <typename IdxT>
raft::device_vector_view<const uint32_t, uint32_t> index<IdxT>::list_sizes() const noexcept
{
  return lists_.list_sizes();
}

template <typename IdxT>
raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> index<IdxT>::centers()
  const noexcept
{
  return centers_.view();
}

template <typename IdxT>
raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> index<IdxT>::center_counts()
  const noexcept
{
  return center_counts_.view();
}

template <typename IdxT>
const preprocessing::quantize::binary::quantizer<float>& index<IdxT>::quantizer() const noexcept
{
  return quantizer_;
}

template struct CUVS_EXPORT index<int64_t>;

}  // namespace cuvs::neighbors::ivf_binary

namespace cuvs::neighbors::ivf_sq {

CUVS_INST_IVF_SQ_SERIALIZE(uint8_t);

#undef CUVS_INST_IVF_SQ_SERIALIZE

}  // namespace cuvs::neighbors::ivf_sq

namespace cuvs::neighbors::experimental::scann {

/**
 * @defgroup ScaNN graph serialize/derserialize
 * @{
 */

#define CUVS_INST_SCANN_SERIALIZE(DTYPE, IdxT)                                           \
  void serialize(raft::resources const& handle,                                          \
                 const std::string& file_prefix,                                         \
                 const cuvs::neighbors::experimental::scann::index<DTYPE, IdxT>& index_) \
  {                                                                                      \
    cuvs::neighbors::experimental::scann::detail::serialize<DTYPE, IdxT>(                \
      handle, file_prefix, index_);                                                      \
  };

CUVS_INST_SCANN_SERIALIZE(float, int64_t);

/** @} */  // end group scann

}  // namespace cuvs::neighbors::experimental::scann

#undef CUVS_INST_SCANN_SERIALIZE

namespace cuvs::neighbors {
namespace {
template <typename T, typename IdxT>
void _knn_merge_parts(raft::resources const& res,
                      raft::device_matrix_view<const T, int64_t> inK,
                      raft::device_matrix_view<const IdxT, int64_t> inV,
                      raft::device_matrix_view<T, int64_t> outK,
                      raft::device_matrix_view<IdxT, int64_t> outV,
                      raft::device_vector_view<IdxT, int64_t> translations)
{
  auto parts = translations.extent(0);
  auto rows  = outK.extent(0);
  auto k     = outK.extent(1);

  detail::knn_merge_parts(inK.data_handle(),
                          inV.data_handle(),
                          outK.data_handle(),
                          outV.data_handle(),
                          rows,
                          parts,
                          k,
                          raft::resource::get_cuda_stream(res).get(),
                          translations.data_handle());
}
}  // namespace

void knn_merge_parts(raft::resources const& res,
                     raft::device_matrix_view<const float, int64_t> inK,
                     raft::device_matrix_view<const int64_t, int64_t> inV,
                     raft::device_matrix_view<float, int64_t> outK,
                     raft::device_matrix_view<int64_t, int64_t> outV,
                     raft::device_vector_view<int64_t, int64_t> translations)
{
  _knn_merge_parts(res, inK, inV, outK, outV, translations);
}
void knn_merge_parts(raft::resources const& res,
                     raft::device_matrix_view<const float, int64_t> inK,
                     raft::device_matrix_view<const uint32_t, int64_t> inV,
                     raft::device_matrix_view<float, int64_t> outK,
                     raft::device_matrix_view<uint32_t, int64_t> outV,
                     raft::device_vector_view<uint32_t, int64_t> translations)
{
  _knn_merge_parts(res, inK, inV, outK, outV, translations);
}
void knn_merge_parts(raft::resources const& res,
                     raft::device_matrix_view<const float, int64_t> inK,
                     raft::device_matrix_view<const int32_t, int64_t> inV,
                     raft::device_matrix_view<float, int64_t> outK,
                     raft::device_matrix_view<int32_t, int64_t> outV,
                     raft::device_vector_view<int32_t, int64_t> translations)
{
  // Two's-complement 32-bit addition is bit-identical and BlockSelect compares float keys only.
  _knn_merge_parts<float, uint32_t>(
    res,
    inK,
    raft::make_device_matrix_view<const uint32_t, int64_t>(
      reinterpret_cast<const uint32_t*>(inV.data_handle()), inV.extent(0), inV.extent(1)),
    outK,
    raft::make_device_matrix_view<uint32_t, int64_t>(
      reinterpret_cast<uint32_t*>(outV.data_handle()), outV.extent(0), outV.extent(1)),
    raft::make_device_vector_view<uint32_t, int64_t>(
      reinterpret_cast<uint32_t*>(translations.data_handle()), translations.extent(0)));
}
}  // namespace cuvs::neighbors

#include <neighbors/ivf_flat/ivf_flat_interleaved_scan_explicit_inst.cuh>

namespace cuvs::neighbors::ivf_flat::detail {

using none_filter_t   = cuvs::neighbors::filtering::none_sample_filter;
using bitset_filter_t = cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>;

CUVS_INST_IVF_FLAT_INTERLEAVED_SCAN(float, int64_t, none_filter_t);
CUVS_INST_IVF_FLAT_INTERLEAVED_SCAN(half, int64_t, none_filter_t);
CUVS_INST_IVF_FLAT_INTERLEAVED_SCAN(int8_t, int64_t, none_filter_t);
CUVS_INST_IVF_FLAT_INTERLEAVED_SCAN(uint8_t, int64_t, none_filter_t);

CUVS_INST_IVF_FLAT_INTERLEAVED_SCAN(float, int64_t, bitset_filter_t);
CUVS_INST_IVF_FLAT_INTERLEAVED_SCAN(half, int64_t, bitset_filter_t);
CUVS_INST_IVF_FLAT_INTERLEAVED_SCAN(int8_t, int64_t, bitset_filter_t);
CUVS_INST_IVF_FLAT_INTERLEAVED_SCAN(uint8_t, int64_t, bitset_filter_t);

}  // namespace cuvs::neighbors::ivf_flat::detail

#pragma GCC visibility push(default)
#include <cuda_fp16.h>
#pragma GCC visibility pop

#include <cuvs/neighbors/ivf_sq.hpp>

#include "ivf_sq/ivf_sq_build.cuh"
#include "ivf_sq/ivf_sq_search.cuh"

namespace cuvs::neighbors::ivf_sq {

#define CUVS_INST_IVF_SQ_BUILD_EXTEND(T, CodeT)                                               \
  auto build(raft::resources const& handle,                                                   \
             const cuvs::neighbors::ivf_sq::index_params& params,                             \
             raft::device_matrix_view<const T, int64_t, raft::row_major> dataset)             \
    -> cuvs::neighbors::ivf_sq::index<CodeT>                                                  \
  {                                                                                           \
    return cuvs::neighbors::ivf_sq::index<CodeT>(                                             \
      std::move(cuvs::neighbors::ivf_sq::detail::build<T, CodeT>(handle, params, dataset)));  \
  }                                                                                           \
                                                                                              \
  auto build(raft::resources const& handle,                                                   \
             const cuvs::neighbors::ivf_sq::index_params& params,                             \
             raft::host_matrix_view<const T, int64_t, raft::row_major> dataset)               \
    -> cuvs::neighbors::ivf_sq::index<CodeT>                                                  \
  {                                                                                           \
    return cuvs::neighbors::ivf_sq::index<CodeT>(                                             \
      std::move(cuvs::neighbors::ivf_sq::detail::build<T, CodeT>(handle, params, dataset)));  \
  }                                                                                           \
                                                                                              \
  void extend(raft::resources const& handle,                                                  \
              raft::device_matrix_view<const T, int64_t, raft::row_major> new_vectors,        \
              std::optional<raft::device_vector_view<const int64_t, int64_t>> new_indices,    \
              cuvs::neighbors::ivf_sq::index<CodeT>* idx)                                     \
  {                                                                                           \
    cuvs::neighbors::ivf_sq::detail::extend<T, CodeT>(handle, new_vectors, new_indices, idx); \
  }                                                                                           \
                                                                                              \
  void extend(raft::resources const& handle,                                                  \
              raft::host_matrix_view<const T, int64_t, raft::row_major> new_vectors,          \
              std::optional<raft::host_vector_view<const int64_t, int64_t>> new_indices,      \
              cuvs::neighbors::ivf_sq::index<CodeT>* idx)                                     \
  {                                                                                           \
    cuvs::neighbors::ivf_sq::detail::extend<T, CodeT>(handle, new_vectors, new_indices, idx); \
  }

CUVS_INST_IVF_SQ_BUILD_EXTEND(float, uint8_t);
CUVS_INST_IVF_SQ_BUILD_EXTEND(half, uint8_t);

#undef CUVS_INST_IVF_SQ_BUILD_EXTEND

#define CUVS_INST_IVF_SQ_SEARCH(T, CodeT)                                            \
  void search(raft::resources const& handle,                                         \
              const cuvs::neighbors::ivf_sq::search_params& params,                  \
              const cuvs::neighbors::ivf_sq::index<CodeT>& index,                    \
              raft::device_matrix_view<const T, int64_t, raft::row_major> queries,   \
              raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors, \
              raft::device_matrix_view<float, int64_t, raft::row_major> distances,   \
              const cuvs::neighbors::filtering::base_filter& sample_filter)          \
  {                                                                                  \
    cuvs::neighbors::ivf_sq::detail::search(                                         \
      handle, params, index, queries, neighbors, distances, sample_filter);          \
  }

CUVS_INST_IVF_SQ_SEARCH(float, uint8_t);
CUVS_INST_IVF_SQ_SEARCH(half, uint8_t);

#undef CUVS_INST_IVF_SQ_SEARCH

}  // namespace cuvs::neighbors::ivf_sq

#include <cuvs/detail/jit_lto/ivf_pq/compute_similarity_fragments.hpp>
#include <cuvs/neighbors/common.hpp>
#include <neighbors/ivf_pq/detail/jit_lto_kernels/compute_similarity_planner.hpp>
#include <neighbors/ivf_pq/ivf_pq_compute_similarity.cuh>
#include <neighbors/ivf_pq/ivf_pq_fp_8bit.cuh>
#include <raft/core/error.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>

namespace cuvs::neighbors::ivf_pq::detail {

namespace {

using none_filter_t   = cuvs::neighbors::filtering::none_sample_filter;
using bitset_filter_t = cuvs::neighbors::filtering::bitset_filter<uint32_t, int64_t>;
using fp8_unsigned_t  = cuvs::neighbors::ivf_pq::detail::fp_8bit<5u, false>;
using fp8_signed_t    = cuvs::neighbors::ivf_pq::detail::fp_8bit<5u, true>;

constexpr int kMaxCapacity = 128;

enum class out_kind_t : uint8_t { f32, f16 };
enum class lut_kind_t : uint8_t { f32, f16, fp8_unsigned, fp8_signed };
enum class filter_kind_t : uint8_t { none, bitset };
enum class metric_kind_t : uint8_t { euclidean, inner_product };

template <typename OutT>
constexpr auto to_out_kind() -> out_kind_t
{
  if constexpr (std::is_same_v<OutT, float>) {
    return out_kind_t::f32;
  } else if constexpr (std::is_same_v<OutT, half>) {
    return out_kind_t::f16;
  } else {
    static_assert(sizeof(OutT) == 0, "Unsupported OutT type");
  }
}

template <typename LutT>
constexpr auto to_lut_kind() -> lut_kind_t
{
  if constexpr (std::is_same_v<LutT, float>) {
    return lut_kind_t::f32;
  } else if constexpr (std::is_same_v<LutT, half>) {
    return lut_kind_t::f16;
  } else if constexpr (std::is_same_v<LutT, fp8_unsigned_t>) {
    return lut_kind_t::fp8_unsigned;
  } else if constexpr (std::is_same_v<LutT, fp8_signed_t>) {
    return lut_kind_t::fp8_signed;
  } else {
    static_assert(sizeof(LutT) == 0, "Unsupported LutT type");
  }
}

template <typename FilterT>
constexpr auto to_filter_kind() -> filter_kind_t
{
  if constexpr (std::is_same_v<FilterT, none_filter_t>) {
    return filter_kind_t::none;
  } else if constexpr (std::is_same_v<FilterT, bitset_filter_t>) {
    return filter_kind_t::bitset;
  } else {
    static_assert(sizeof(FilterT) == 0, "Unsupported FilterT type");
  }
}

template <typename MetricTag>
constexpr auto to_metric_kind() -> metric_kind_t
{
  if constexpr (std::is_same_v<MetricTag, tag_metric_euclidean>) {
    return metric_kind_t::euclidean;
  } else if constexpr (std::is_same_v<MetricTag, tag_metric_inner_product>) {
    return metric_kind_t::inner_product;
  } else {
    static_assert(sizeof(MetricTag) == 0, "Unsupported MetricTag type");
  }
}

template <typename Fn>
void dispatch_pq_bits(uint32_t pq_bits, Fn&& fn)
{
  switch (pq_bits) {
    case 4: fn(std::integral_constant<uint32_t, 4>{}); break;
    case 5: fn(std::integral_constant<uint32_t, 5>{}); break;
    case 6: fn(std::integral_constant<uint32_t, 6>{}); break;
    case 7: fn(std::integral_constant<uint32_t, 7>{}); break;
    case 8: fn(std::integral_constant<uint32_t, 8>{}); break;
    default: RAFT_FAIL("Invalid pq_bits (%u), the value must be within [4, 8]", pq_bits);
  }
}

template <typename Fn>
void dispatch_capacity(int capacity, Fn&& fn)
{
  switch (capacity) {
    case 0: fn(std::integral_constant<int, 0>{}); break;
    case 1: fn(std::integral_constant<int, 1>{}); break;
    case 2: fn(std::integral_constant<int, 2>{}); break;
    case 4: fn(std::integral_constant<int, 4>{}); break;
    case 8: fn(std::integral_constant<int, 8>{}); break;
    case 16: fn(std::integral_constant<int, 16>{}); break;
    case 32: fn(std::integral_constant<int, 32>{}); break;
    case 64: fn(std::integral_constant<int, 64>{}); break;
    case 128: fn(std::integral_constant<int, 128>{}); break;
    default: RAFT_FAIL("Invalid IVF-PQ local top-k capacity (%d)", capacity);
  }
}

template <typename Fn>
void dispatch_out_lut(out_kind_t out_kind, lut_kind_t lut_kind, Fn&& fn)
{
  if (out_kind == out_kind_t::f32) {
    switch (lut_kind) {
      case lut_kind_t::f32: fn(tag_out_f{}, tag_lut_f{}); return;
      case lut_kind_t::f16: fn(tag_out_f{}, tag_lut_h{}); return;
      case lut_kind_t::fp8_unsigned: fn(tag_out_f{}, tag_lut_fp8_unsigned{}); return;
      case lut_kind_t::fp8_signed: fn(tag_out_f{}, tag_lut_fp8_signed{}); return;
    }
  } else {
    switch (lut_kind) {
      case lut_kind_t::f16: fn(tag_out_h{}, tag_lut_h{}); return;
      case lut_kind_t::fp8_unsigned: fn(tag_out_h{}, tag_lut_fp8_unsigned{}); return;
      case lut_kind_t::fp8_signed: fn(tag_out_h{}, tag_lut_fp8_signed{}); return;
      case lut_kind_t::f32: break;
    }
  }
  RAFT_FAIL("Unsupported (OutT, LutT) combination for IVF-PQ compute_similarity");
}

template <typename Fn>
void dispatch_lut(lut_kind_t lut_kind, Fn&& fn)
{
  switch (lut_kind) {
    case lut_kind_t::f32: fn(tag_lut_f{}); return;
    case lut_kind_t::f16: fn(tag_lut_h{}); return;
    case lut_kind_t::fp8_unsigned: fn(tag_lut_fp8_unsigned{}); return;
    case lut_kind_t::fp8_signed: fn(tag_lut_fp8_signed{}); return;
  }
  RAFT_FAIL("Unsupported LutT for IVF-PQ compute_similarity");
}

template <typename Fn>
void dispatch_out(out_kind_t out_kind, Fn&& fn)
{
  if (out_kind == out_kind_t::f32) {
    fn(tag_out_f{});
  } else {
    fn(tag_out_h{});
  }
}

auto get_compute_similarity_launcher_runtime(out_kind_t out_kind,
                                             lut_kind_t lut_kind,
                                             bool precomp_base_diff,
                                             bool enable_smem_lut,
                                             uint32_t pq_bits,
                                             uint32_t k_max,
                                             filter_kind_t filter_kind,
                                             metric_kind_t metric_kind,
                                             bool increment_score)
  -> std::shared_ptr<rtcx::algorithm_launcher>
{
  int capacity = 0;
  if (k_max > 0 && k_max <= static_cast<uint32_t>(kMaxCapacity)) {
    capacity = kMaxCapacity;
    while (capacity > 1 && k_max * 2 <= static_cast<uint32_t>(capacity)) {
      capacity /= 2;
    }
  }
  const bool manage_local_topk = capacity > 0;

  ComputeSimilarityPlanner planner;

  dispatch_out_lut(out_kind, lut_kind, [&](auto out_tag, auto lut_tag) {
    planner.add_entrypoint<decltype(out_tag), decltype(lut_tag)>();
  });

  dispatch_lut(lut_kind, [&](auto lut_tag) {
    dispatch_pq_bits(pq_bits, [&](auto pq_bits_c) {
      if (enable_smem_lut) {
        planner.add_prepare_lut_function<decltype(lut_tag), true, pq_bits_c.value>();
      } else {
        planner.add_prepare_lut_function<decltype(lut_tag), false, pq_bits_c.value>();
      }
    });
  });

  dispatch_out(out_kind, [&](auto out_tag) {
    if (manage_local_topk) {
      planner.add_store_calculated_distances_function<decltype(out_tag), true>();
    } else {
      planner.add_store_calculated_distances_function<decltype(out_tag), false>();
    }
  });

  if (!precomp_base_diff) {
    planner.add_precompute_base_diff_function<tag_metric_none>();
  } else if (metric_kind == metric_kind_t::euclidean) {
    planner.add_precompute_base_diff_function<tag_metric_euclidean>();
  } else {
    planner.add_precompute_base_diff_function<tag_metric_inner_product>();
  }

  auto add_create_lut = [&](auto lut_tag, auto metric_tag) {
    dispatch_pq_bits(pq_bits, [&](auto pq_bits_c) {
      if (precomp_base_diff) {
        planner.add_create_lut_function<decltype(lut_tag),
                                        decltype(metric_tag),
                                        true,
                                        pq_bits_c.value>();
      } else {
        planner.add_create_lut_function<decltype(lut_tag),
                                        decltype(metric_tag),
                                        false,
                                        pq_bits_c.value>();
      }
    });
  };
  if (metric_kind == metric_kind_t::euclidean) {
    switch (lut_kind) {
      case lut_kind_t::f32: add_create_lut(tag_lut_f{}, tag_metric_euclidean{}); break;
      case lut_kind_t::f16: add_create_lut(tag_lut_h{}, tag_metric_euclidean{}); break;
      case lut_kind_t::fp8_unsigned:
        add_create_lut(tag_lut_fp8_unsigned{}, tag_metric_euclidean{});
        break;
      case lut_kind_t::fp8_signed:
        RAFT_FAIL("Unsupported (fp8_signed, euclidean) combination for IVF-PQ create_lut");
    }
  } else {
    switch (lut_kind) {
      case lut_kind_t::f32: add_create_lut(tag_lut_f{}, tag_metric_inner_product{}); break;
      case lut_kind_t::f16: add_create_lut(tag_lut_h{}, tag_metric_inner_product{}); break;
      case lut_kind_t::fp8_signed:
        add_create_lut(tag_lut_fp8_signed{}, tag_metric_inner_product{});
        break;
      case lut_kind_t::fp8_unsigned:
        RAFT_FAIL("Unsupported (fp8_unsigned, inner_product) combination for IVF-PQ create_lut");
    }
  }

  dispatch_out_lut(out_kind, lut_kind, [&](auto out_tag, auto lut_tag) {
    dispatch_capacity(capacity, [&](auto cap_c) {
      planner.add_compute_distances_function<decltype(out_tag), decltype(lut_tag), cap_c.value>();
    });
  });

  dispatch_out(out_kind, [&](auto out_tag) {
    if (metric_kind == metric_kind_t::euclidean) {
      planner.add_get_early_stop_limit_function<decltype(out_tag), tag_metric_euclidean>();
    } else {
      planner.add_get_early_stop_limit_function<decltype(out_tag), tag_metric_inner_product>();
    }
  });

  if (filter_kind == filter_kind_t::none) {
    planner.add_sample_filter_function<cuvs::neighbors::detail::tag_filter_none>();
  } else {
    planner.add_sample_filter_function<cuvs::neighbors::detail::tag_filter_bitset>();
  }

  dispatch_pq_bits(pq_bits,
                   [&](auto pq_bits_c) { planner.add_get_line_width_function<pq_bits_c.value>(); });

  dispatch_out_lut(out_kind, lut_kind, [&](auto out_tag, auto lut_tag) {
    dispatch_pq_bits(pq_bits, [&](auto pq_bits_c) {
      planner.add_compute_score_function<decltype(out_tag), decltype(lut_tag), pq_bits_c.value>();
    });
  });

  dispatch_out(out_kind, [&](auto out_tag) {
    if (increment_score) {
      planner.add_increment_score_function<decltype(out_tag), true>();
    } else {
      planner.add_increment_score_function<decltype(out_tag), false>();
    }
  });

  return planner.get_launcher();
}

constexpr inline auto estimate_carveout_runtime(double shmem_fraction,
                                                size_t shmem_per_block,
                                                const cudaDeviceProp& dev_props) -> int
{
  size_t m = raft::round_up_safe<size_t>(shmem_per_block, 128);
  size_t r = dev_props.reservedSharedMemPerBlock;
  size_t s = dev_props.sharedMemPerMultiprocessor;
  return (size_t(100 * s * m * shmem_fraction) - (m - 1) * r) / (s * (m + r));
}

struct occupancy_runtime_t {
  int blocks_per_sm = 0;
  double occupancy  = 0.0;
  double shmem_use  = 1.0;

  inline occupancy_runtime_t() = default;
  inline occupancy_runtime_t(size_t smem,
                             uint32_t n_threads,
                             cudaKernel_t kernel,
                             const cudaDeviceProp& dev_props)
  {
    RAFT_CUDA_TRY(
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, n_threads, smem));
    occupancy = double(blocks_per_sm * n_threads) / double(dev_props.maxThreadsPerMultiProcessor);
    shmem_use = double(raft::round_up_safe<size_t>(smem, 128) * blocks_per_sm) /
                double(dev_props.sharedMemPerMultiprocessor);
  }
};

struct selected_runtime_t {
  std::shared_ptr<rtcx::algorithm_launcher> launcher;
  dim3 grid_dim;
  dim3 block_dim;
  size_t smem_size{0};
  size_t device_lut_size{0};
};

auto compute_similarity_select_runtime(out_kind_t out_kind,
                                       lut_kind_t lut_kind,
                                       size_t out_size,
                                       size_t lut_size,
                                       filter_kind_t filter_kind,
                                       metric_kind_t metric_kind,
                                       bool increment_score,
                                       const cudaDeviceProp& dev_props,
                                       bool manage_local_topk,
                                       int locality_hint,
                                       double preferred_shmem_carveout,
                                       uint32_t pq_bits,
                                       uint32_t pq_dim,
                                       uint32_t precomp_data_count,
                                       uint32_t n_queries,
                                       uint32_t n_probes,
                                       uint32_t topk) -> selected_runtime_t
{
  size_t lut_mem = lut_size * (pq_dim << pq_bits);
  size_t bdf_mem = sizeof(float) * precomp_data_count;

  constexpr uint32_t kWarpSize = 32u;

  struct ltk_add_mem_t {
    bool active;
    size_t out_size;

    ltk_add_mem_t(bool manage_local_topk, uint32_t topk, size_t out_size)
      : active(manage_local_topk && topk > 0 && topk <= static_cast<uint32_t>(kMaxCapacity)),
        out_size(out_size)
    {
    }

    [[nodiscard]] auto operator()(uint32_t n_threads) const -> size_t
    {
      return active ? (out_size + sizeof(uint32_t)) * n_threads : 0;
    }
  } ltk_add_mem{manage_local_topk, topk, out_size};

  struct ltk_reduce_mem_t {
    uint32_t subwarp_size;
    uint32_t topk;
    bool manage_local_topk;
    size_t out_size;

    ltk_reduce_mem_t(bool manage_local_topk, uint32_t topk, size_t out_size)
      : topk(topk), manage_local_topk(manage_local_topk), out_size(out_size)
    {
      subwarp_size = kWarpSize;
      while (topk * 2 <= subwarp_size) {
        subwarp_size /= 2;
      }
    }

    [[nodiscard]] auto operator()(uint32_t n_threads) const -> size_t
    {
      if (!manage_local_topk) { return 0; }
      const size_t half_warps = raft::div_rounding_up_safe<size_t>(n_threads / subwarp_size, 2);
      return raft::round_up_safe<size_t>(half_warps * out_size * topk, 256) +
             half_warps * sizeof(uint32_t) * topk;
    }
  } ltk_reduce_mem{manage_local_topk, topk, out_size};

  struct total_shared_mem_t {
    ltk_add_mem_t& ltk_add_mem;
    ltk_reduce_mem_t& ltk_reduce_mem;
    size_t lut_mem;
    size_t bdf_mem;
    [[nodiscard]] auto operator()(uint32_t n_threads) const -> size_t
    {
      return std::max(ltk_reduce_mem(n_threads),
                      lut_mem + std::max(bdf_mem, ltk_add_mem(n_threads)));
    }
  };

  uint32_t n_blocks = n_queries * n_probes;

  uint32_t n_threads_min = kWarpSize;
  while (dev_props.maxBlocksPerMultiProcessor * int(n_threads_min) <
         dev_props.maxThreadsPerMultiProcessor) {
    n_threads_min *= 2;
  }
  while (int(n_blocks * n_threads_min) <
           dev_props.multiProcessorCount * dev_props.maxThreadsPerMultiProcessor &&
         int(n_threads_min) < dev_props.maxThreadsPerBlock) {
    n_threads_min *= 2;
  }
  while (int(n_queries * n_threads_min) < dev_props.maxThreadsPerMultiProcessor &&
         int(n_threads_min) < dev_props.maxThreadsPerBlock) {
    n_threads_min *= 2;
  }

  uint32_t n_threads_gty = raft::round_up_safe<uint32_t>(1u << pq_bits, kWarpSize);

  auto topk_or_zero     = manage_local_topk ? topk : 0u;
  auto conf_fast        = get_compute_similarity_launcher_runtime(out_kind,
                                                           lut_kind,
                                                           true,
                                                           true,
                                                           pq_bits,
                                                           topk_or_zero,
                                                           filter_kind,
                                                           metric_kind,
                                                           increment_score);
  auto conf_no_basediff = get_compute_similarity_launcher_runtime(out_kind,
                                                                  lut_kind,
                                                                  false,
                                                                  true,
                                                                  pq_bits,
                                                                  topk_or_zero,
                                                                  filter_kind,
                                                                  metric_kind,
                                                                  increment_score);
  auto conf_no_smem_lut = get_compute_similarity_launcher_runtime(out_kind,
                                                                  lut_kind,
                                                                  true,
                                                                  false,
                                                                  pq_bits,
                                                                  topk_or_zero,
                                                                  filter_kind,
                                                                  metric_kind,
                                                                  increment_score);
  std::array candidates{
    std::make_tuple(
      conf_fast, total_shared_mem_t{ltk_add_mem, ltk_reduce_mem, lut_mem, bdf_mem}, true),
    std::make_tuple(
      conf_no_basediff, total_shared_mem_t{ltk_add_mem, ltk_reduce_mem, lut_mem, 0}, true),
    std::make_tuple(
      conf_no_smem_lut, total_shared_mem_t{ltk_add_mem, ltk_reduce_mem, 0, bdf_mem}, false)};

  constexpr double kTargetOccupancy = 0.75;
  occupancy_runtime_t selected_perf{};
  selected_runtime_t selected_config;
  for (auto [launcher, smem_size_f, lut_is_in_shmem] : candidates) {
    if (smem_size_f(kWarpSize) > dev_props.sharedMemPerBlockOptin) { continue; }

    auto kernel = launcher->get_kernel();

    const int max_carveout =
      estimate_carveout_runtime(preferred_shmem_carveout, smem_size_f(kWarpSize), dev_props);
    RAFT_CUDA_TRY(
      cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, max_carveout));

    cudaFuncAttributes kernel_attrs;
    RAFT_CUDA_TRY(cudaFuncGetAttributes(&kernel_attrs, kernel));
    uint32_t n_threads =
      raft::round_down_safe<uint32_t>(kernel_attrs.maxThreadsPerBlock, n_threads_gty);

    size_t smem_size = smem_size_f(n_threads);

    cudaError_t cuda_status =
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size);
    if (cuda_status != cudaSuccess) {
      RAFT_EXPECTS(
        cuda_status == cudaGetLastError(),
        "Tried to reset the expected cuda error code, but it didn't match the expectation");
      continue;
    }

    occupancy_runtime_t cur(smem_size, n_threads, kernel, dev_props);
    if (cur.blocks_per_sm <= 0) { continue; }

    {
      auto n_threads_tmp = n_threads_min;
      while (n_threads_tmp * 2 < n_threads) {
        n_threads_tmp *= 2;
      }
      if (n_threads_tmp < n_threads) {
        while (n_threads_tmp >= n_threads_min) {
          auto smem_size_tmp = smem_size_f(n_threads_tmp);
          occupancy_runtime_t tmp(smem_size_tmp, n_threads_tmp, kernel, dev_props);
          bool select_it = false;
          if (lut_is_in_shmem && locality_hint >= tmp.blocks_per_sm) {
            select_it = tmp.occupancy >= std::min(kTargetOccupancy, cur.occupancy);
          } else if (lut_is_in_shmem) {
            bool improves_occupancy = tmp.occupancy > cur.occupancy;
            bool improves_parallelism =
              tmp.occupancy == cur.occupancy &&
              7u * tmp.blocks_per_sm * dev_props.multiProcessorCount <= n_blocks;
            select_it = improves_occupancy || improves_parallelism;
          } else {
            select_it = tmp.occupancy >= std::min(1.0, cur.occupancy / kTargetOccupancy);
          }
          if (select_it) {
            n_threads = n_threads_tmp;
            smem_size = smem_size_tmp;
            cur       = tmp;
          }
          n_threads_tmp /= 2;
        }
      }
    }

    {
      if (selected_perf.occupancy <= 0.0 ||
          (selected_perf.occupancy < cur.occupancy * kTargetOccupancy &&
           selected_perf.shmem_use >= cur.shmem_use)) {
        selected_perf = cur;
        if (lut_is_in_shmem) {
          selected_config = selected_runtime_t{
            std::move(launcher), dim3(n_blocks, 1, 1), dim3(n_threads, 1, 1), smem_size, size_t(0)};
        } else {
          auto n_blocks_min =
            std::min<uint32_t>(n_blocks, cur.blocks_per_sm * dev_props.multiProcessorCount);
          selected_config = selected_runtime_t{std::move(launcher),
                                               dim3(n_blocks_min, 1, 1),
                                               dim3(n_threads, 1, 1),
                                               smem_size,
                                               size_t(n_blocks_min) * size_t(pq_dim << pq_bits)};
        }
        auto carveout = std::min<int>(max_carveout, std::ceil(100.0 * cur.shmem_use));
        RAFT_CUDA_TRY(
          cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, carveout));
        if (cur.occupancy >= kTargetOccupancy) { break; }
      } else if (selected_perf.occupancy > 0.0) {
        break;
      }
    }
  }

  RAFT_EXPECTS(selected_perf.occupancy > 0.0,
               "Couldn't determine a working kernel launch configuration.");

  return selected_config;
}

}  // namespace

template <typename OutT, typename LutT, typename FilterT, typename MetricTag, bool IncrementScore>
auto compute_similarity_select(const cudaDeviceProp& dev_props,
                               bool manage_local_topk,
                               int locality_hint,
                               double preferred_shmem_carveout,
                               uint32_t pq_bits,
                               uint32_t pq_dim,
                               uint32_t precomp_data_count,
                               uint32_t n_queries,
                               uint32_t n_probes,
                               uint32_t topk) -> selected<OutT, LutT>
{
  auto res = compute_similarity_select_runtime(to_out_kind<OutT>(),
                                               to_lut_kind<LutT>(),
                                               sizeof(OutT),
                                               sizeof(LutT),
                                               to_filter_kind<FilterT>(),
                                               to_metric_kind<MetricTag>(),
                                               IncrementScore,
                                               dev_props,
                                               manage_local_topk,
                                               locality_hint,
                                               preferred_shmem_carveout,
                                               pq_bits,
                                               pq_dim,
                                               precomp_data_count,
                                               n_queries,
                                               n_probes,
                                               topk);
  return selected<OutT, LutT>(
    std::move(res.launcher), res.grid_dim, res.block_dim, res.smem_size, res.device_lut_size);
}

#define CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_SELECT(OutT, LutT, FilterT, MetricTag, IncScore) \
  template auto compute_similarity_select<OutT, LutT, FilterT, MetricTag, IncScore>(         \
    const cudaDeviceProp& dev_props,                                                         \
    bool manage_local_topk,                                                                  \
    int locality_hint,                                                                       \
    double preferred_shmem_carveout,                                                         \
    uint32_t pq_bits,                                                                        \
    uint32_t pq_dim,                                                                         \
    uint32_t precomp_data_count,                                                             \
    uint32_t n_queries,                                                                      \
    uint32_t n_probes,                                                                       \
    uint32_t topk) -> selected<OutT, LutT>

#define CUVS_INST_IVF_PQ_SIM_SELECT_EUCLIDEAN(OutT, LutT)    \
  CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_SELECT(                \
    OutT, LutT, none_filter_t, tag_metric_euclidean, false); \
  CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_SELECT(                \
    OutT, LutT, bitset_filter_t, tag_metric_euclidean, false)

#define CUVS_INST_IVF_PQ_SIM_SELECT_INNER_PRODUCT(OutT, LutT)     \
  CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_SELECT(                     \
    OutT, LutT, none_filter_t, tag_metric_inner_product, true);   \
  CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_SELECT(                     \
    OutT, LutT, none_filter_t, tag_metric_inner_product, false);  \
  CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_SELECT(                     \
    OutT, LutT, bitset_filter_t, tag_metric_inner_product, true); \
  CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_SELECT(                     \
    OutT, LutT, bitset_filter_t, tag_metric_inner_product, false)

CUVS_INST_IVF_PQ_SIM_SELECT_EUCLIDEAN(float, float);
CUVS_INST_IVF_PQ_SIM_SELECT_INNER_PRODUCT(float, float);
CUVS_INST_IVF_PQ_SIM_SELECT_EUCLIDEAN(float, half);
CUVS_INST_IVF_PQ_SIM_SELECT_INNER_PRODUCT(float, half);
CUVS_INST_IVF_PQ_SIM_SELECT_EUCLIDEAN(half, half);
CUVS_INST_IVF_PQ_SIM_SELECT_INNER_PRODUCT(half, half);
CUVS_INST_IVF_PQ_SIM_SELECT_EUCLIDEAN(float, fp8_unsigned_t);
CUVS_INST_IVF_PQ_SIM_SELECT_INNER_PRODUCT(float, fp8_signed_t);
CUVS_INST_IVF_PQ_SIM_SELECT_EUCLIDEAN(half, fp8_unsigned_t);
CUVS_INST_IVF_PQ_SIM_SELECT_INNER_PRODUCT(half, fp8_signed_t);

#undef CUVS_INST_IVF_PQ_SIM_SELECT_INNER_PRODUCT
#undef CUVS_INST_IVF_PQ_SIM_SELECT_EUCLIDEAN
#undef CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_SELECT

}  // namespace cuvs::neighbors::ivf_pq::detail
