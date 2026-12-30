/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../detail/ann_mapping.cuh"
#include "detail/jit_lto_kernels/interleaved_scan_planner.hpp"
#include "detail/jit_lto_kernels/kernel_def.hpp"

#include <atomic>
#include <cuvs/detail/jit_lto/common_fragments.hpp>
#include <cuvs/detail/jit_lto/ivf_flat/interleaved_scan_fragments.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>

#include <raft/core/logger.hpp>
#include <raft/util/cuda_rt_essentials.hpp>  // RAFT_CUDA_TRY
#include <raft/util/integer_utils.hpp>

#include <cuda/stream>
#include <rtcx/nvrtc_lto_fragment_compiler.hpp>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <type_traits>

namespace cuvs::neighbors::ivf_flat::detail {
static constexpr int kThreadsPerBlock = 128;

using namespace cuvs::spatial::knn::detail;  // NOLINT

// Constexpr mapping functions from actual types to tags
template <typename T>
constexpr auto get_data_type_tag()
{
  if constexpr (std::is_same_v<T, float>) { return cuvs::neighbors::detail::tag_f{}; }
  if constexpr (std::is_same_v<T, __half>) { return cuvs::neighbors::detail::tag_h{}; }
  if constexpr (std::is_same_v<T, int8_t>) { return cuvs::neighbors::detail::tag_i8{}; }
  if constexpr (std::is_same_v<T, uint8_t>) { return cuvs::neighbors::detail::tag_u8{}; }
}

template <typename AccT>
constexpr auto get_acc_type_tag()
{
  if constexpr (std::is_same_v<AccT, float>) { return tag_acc_f{}; }
  if constexpr (std::is_same_v<AccT, __half>) { return tag_acc_h{}; }
  if constexpr (std::is_same_v<AccT, int32_t>) { return tag_acc_i32{}; }
  if constexpr (std::is_same_v<AccT, uint32_t>) { return tag_acc_u32{}; }
}

template <typename IdxT>
constexpr auto get_idx_type_tag()
{
  if constexpr (std::is_same_v<IdxT, int64_t>) { return cuvs::neighbors::detail::tag_index_i64{}; }
}

// Convert type to string for JIT code generation (strip cv/ref so const/volatile T still matches).
template <typename>
inline constexpr bool type_name_always_false_v = false;

template <typename T>
constexpr const char* type_name()
{
  using U = std::remove_cv_t<std::remove_reference_t<T>>;

  if constexpr (std::is_same_v<U, float>) {
    return "float";
  } else if constexpr (std::is_same_v<U, __half>) {
    return "__half";
  } else if constexpr (std::is_same_v<U, half>) {
    return "__half";
  } else if constexpr (std::is_same_v<U, int8_t> || std::is_same_v<U, signed char>) {
    return "int8_t";
  } else if constexpr (std::is_same_v<U, uint8_t> || std::is_same_v<U, unsigned char>) {
    return "uint8_t";
  } else if constexpr (std::is_same_v<U, int32_t> ||
                       (std::is_same_v<U, long> && sizeof(long) == sizeof(int32_t))) {
    return "int32_t";
  } else if constexpr (std::is_same_v<U, uint32_t> || std::is_same_v<U, unsigned int> ||
                       (std::is_same_v<U, unsigned long> && sizeof(unsigned long) == 4)) {
    return "uint32_t";
  } else if constexpr (std::is_same_v<U, int64_t>) {
    return "int64_t";
  } else {
    static_assert(type_name_always_false_v<U>, "Unsupported type to create UDF");
    return "";
  }
}

/**
 *  Configure the gridDim.x to maximize GPU occupancy, but reduce the output size
 */
inline uint32_t configure_launch_x(uint32_t numQueries,
                                   uint32_t n_probes,
                                   int32_t sMemSize,
                                   cudaKernel_t func)
{
  int dev_id;
  RAFT_CUDA_TRY(cudaGetDevice(&dev_id));
  static std::atomic<int> cached_num_sms[64]{};
  int num_sms = 0;
  if (dev_id >= 0 && dev_id < 64) {
    num_sms = cached_num_sms[dev_id].load(std::memory_order_relaxed);
    if (num_sms == 0) {
      RAFT_CUDA_TRY(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev_id));
      cached_num_sms[dev_id].store(num_sms, std::memory_order_relaxed);
    }
  } else {
    RAFT_CUDA_TRY(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev_id));
  }
  int num_blocks_per_sm = 0;
  RAFT_CUDA_TRY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
    &num_blocks_per_sm, func, kThreadsPerBlock, sMemSize));

  size_t min_grid_size = num_sms * num_blocks_per_sm;
  size_t min_grid_x    = raft::div_rounding_up_safe<size_t>(min_grid_size, numQueries);
  return min_grid_x > n_probes ? n_probes : static_cast<uint32_t>(min_grid_x);
}

template <typename DataTag, typename AccTag, typename IdxTag, int Capacity>
inline void add_interleaved_scan_entrypoint_dir(InterleavedScanPlanner& planner, bool ascending)
{
  if (ascending) {
    planner.add_entrypoint<DataTag, AccTag, IdxTag, Capacity, true>();
  } else {
    planner.add_entrypoint<DataTag, AccTag, IdxTag, Capacity, false>();
  }
}

template <typename T, typename AccT, typename IdxT>
std::shared_ptr<rtcx::algorithm_launcher> build_interleaved_scan_launcher(
  int capacity,
  int veclen,
  bool select_min,
  bool use_bitset_filter,
  cuvs::distance::DistanceType metric,
  const std::optional<std::string>& metric_udf)
{
  using DataTag            = decltype(get_data_type_tag<T>());
  using AccTag             = decltype(get_acc_type_tag<AccT>());
  using IdxTag             = decltype(get_idx_type_tag<IdxT>());
  constexpr int kMaxVeclen = std::max<int>(1, static_cast<int>(16 / sizeof(T)));

  // NB: "Ascending" is reversed for CosineExpanded because the post-processing step runs after
  // sort.
  const bool compute_norm = (metric == cuvs::distance::DistanceType::CosineExpanded);
  const bool ascending    = compute_norm ? !select_min : select_min;

  InterleavedScanPlanner kernel_planner;

  switch (capacity) {
    case 0:
      add_interleaved_scan_entrypoint_dir<DataTag, AccTag, IdxTag, 0>(kernel_planner, ascending);
      break;
    case 1:
      add_interleaved_scan_entrypoint_dir<DataTag, AccTag, IdxTag, 1>(kernel_planner, ascending);
      break;
    case 2:
      add_interleaved_scan_entrypoint_dir<DataTag, AccTag, IdxTag, 2>(kernel_planner, ascending);
      break;
    case 4:
      add_interleaved_scan_entrypoint_dir<DataTag, AccTag, IdxTag, 4>(kernel_planner, ascending);
      break;
    case 8:
      add_interleaved_scan_entrypoint_dir<DataTag, AccTag, IdxTag, 8>(kernel_planner, ascending);
      break;
    case 16:
      add_interleaved_scan_entrypoint_dir<DataTag, AccTag, IdxTag, 16>(kernel_planner, ascending);
      break;
    case 32:
      add_interleaved_scan_entrypoint_dir<DataTag, AccTag, IdxTag, 32>(kernel_planner, ascending);
      break;
    case 64:
      add_interleaved_scan_entrypoint_dir<DataTag, AccTag, IdxTag, 64>(kernel_planner, ascending);
      break;
    case 128:
      add_interleaved_scan_entrypoint_dir<DataTag, AccTag, IdxTag, 128>(kernel_planner, ascending);
      break;
    case 256:
      add_interleaved_scan_entrypoint_dir<DataTag, AccTag, IdxTag, 256>(kernel_planner, ascending);
      break;
    default:
      RAFT_FAIL(
        "Capacity must be either 0 or a power-of-two not bigger than the maximum "
        "allowed size matrix::detail::select::warpsort::kMaxCapacity (%d).",
        256);
  }

  auto add_metric_and_load = [&]<int Veclen>() {
    switch (metric) {
      case cuvs::distance::DistanceType::L2Expanded:
      case cuvs::distance::DistanceType::L2Unexpanded:
        kernel_planner.add_metric_device_function<DataTag, AccTag, tag_metric_euclidean, Veclen>();
        kernel_planner.add_load_and_compute_dist_function<DataTag, AccTag, false, Veclen>();
        kernel_planner.add_post_lambda_device_function<tag_post_process_identity>();
        break;
      case cuvs::distance::DistanceType::L2SqrtExpanded:
      case cuvs::distance::DistanceType::L2SqrtUnexpanded:
        kernel_planner.add_metric_device_function<DataTag, AccTag, tag_metric_euclidean, Veclen>();
        kernel_planner.add_load_and_compute_dist_function<DataTag, AccTag, false, Veclen>();
        kernel_planner.add_post_lambda_device_function<tag_post_process_sqrt>();
        break;
      case cuvs::distance::DistanceType::InnerProduct:
        kernel_planner
          .add_metric_device_function<DataTag, AccTag, tag_metric_inner_product, Veclen>();
        kernel_planner.add_load_and_compute_dist_function<DataTag, AccTag, false, Veclen>();
        kernel_planner.add_post_lambda_device_function<tag_post_process_identity>();
        break;
      case cuvs::distance::DistanceType::CosineExpanded:
        kernel_planner
          .add_metric_device_function<DataTag, AccTag, tag_metric_inner_product, Veclen>();
        kernel_planner.add_load_and_compute_dist_function<DataTag, AccTag, true, Veclen>();
        kernel_planner.add_post_lambda_device_function<tag_post_process_compose>();
        break;
      case cuvs::distance::DistanceType::BitwiseHamming:
        if constexpr (std::is_same_v<T, uint8_t>) {
          kernel_planner
            .add_metric_device_function<DataTag, AccTag, tag_metric_bitwise_hamming, Veclen>();
          kernel_planner.add_load_and_compute_dist_function<DataTag, AccTag, false, Veclen>();
          kernel_planner.add_post_lambda_device_function<tag_post_process_identity>();
        } else {
          RAFT_FAIL("BitwiseHamming distance is only supported with uint8_t data type");
        }
        break;
      case cuvs::distance::DistanceType::CustomUDF: {
        RAFT_EXPECTS(metric_udf.has_value(), "CustomUDF search requires metric_udf");
        std::string metric_udf_code = metric_udf.value();
        metric_udf_code +=
          experimental::udf::instantiate_udf(type_name<T>(), type_name<AccT>(), Veclen);
        auto udf_fragment = rtcx::nvrtc_compiler().compile(metric_udf_code, metric_udf_code);
        kernel_planner.add_metric_udf_fragment(std::move(udf_fragment));
        kernel_planner.add_load_and_compute_dist_function<DataTag, AccTag, false, Veclen>();
        kernel_planner.add_post_lambda_device_function<tag_post_process_identity>();
        break;
      }
      default: RAFT_FAIL("The chosen distance metric is not supported (%d)", int(metric));
    }
  };

  if (veclen == 1) {
    add_metric_and_load.template operator()<1>();
  } else if (veclen == kMaxVeclen) {
    add_metric_and_load.template operator()<kMaxVeclen>();
  } else {
    RAFT_FAIL(
      "Veclen must be power-of-two not bigger than the maximum allowed size for this data type.");
  }

  if (use_bitset_filter) {
    kernel_planner.add_filter_device_function<IdxTag, cuvs::neighbors::detail::tag_filter_bitset>();
  } else {
    kernel_planner.add_filter_device_function<IdxTag, cuvs::neighbors::detail::tag_filter_none>();
  }

  return kernel_planner.get_launcher();
}

template <typename T, typename AccT, typename IdxT>
void ivfflat_interleaved_scan_impl(const index<T, IdxT>& index,
                                   const T* queries,
                                   const uint32_t* coarse_index,
                                   const uint32_t num_queries,
                                   const uint32_t queries_offset,
                                   cuvs::distance::DistanceType metric,
                                   const uint32_t n_probes,
                                   const uint32_t k,
                                   const uint32_t max_samples,
                                   const uint32_t* chunk_indices,
                                   bool select_min,
                                   bool use_bitset_filter,
                                   cuda::std::optional<uint32_t*> bitset_ptr,
                                   cuda::std::optional<IdxT> bitset_len,
                                   cuda::std::optional<IdxT> original_nbits,
                                   uint32_t* neighbors,
                                   float* distances,
                                   uint32_t& grid_dim_x,
                                   cuda::stream_ref stream,
                                   const std::optional<std::string>& metric_udf)
{
  if (metric == cuvs::distance::DistanceType::BitwiseHamming && !std::is_same_v<T, uint8_t>) {
    RAFT_FAIL("BitwiseHamming distance is only supported with uint8_t data type, got %s",
              typeid(T).name());
  }

  const uint32_t n_probes_clamped = std::min(n_probes, index.n_lists());
  const int k_max                 = raft::bound_by_power_of_two(k);
  const int capacity              = (k_max == 0 || k_max > 256) ? 0 : k_max;
  RAFT_EXPECTS(capacity == 0 || (k_max == capacity && raft::is_a_power_of_two(capacity)),
               "Capacity must be either 0 or a power-of-two not bigger than the maximum "
               "allowed size matrix::detail::select::warpsort::kMaxCapacity (%d).",
               256);

  constexpr int kMaxVeclen = std::max<int>(1, static_cast<int>(16 / sizeof(T)));
  const int index_veclen   = static_cast<int>(index.veclen());
  const int veclen         = (kMaxVeclen > 1 && (index_veclen % kMaxVeclen != 0)) ? 1 : kMaxVeclen;
  RAFT_EXPECTS(
    veclen == 1 || index_veclen == veclen,
    "Veclen must be power-of-two not bigger than the maximum allowed size for this data type.");
  RAFT_EXPECTS(veclen == index_veclen,
               "Configured Veclen does not match the index interleaving pattern.");

  std::shared_ptr<rtcx::algorithm_launcher> kernel_launcher =
    build_interleaved_scan_launcher<T, AccT, IdxT>(
      capacity, veclen, select_min, use_bitset_filter, metric, metric_udf);

  const int max_query_smem  = 16384;
  uint32_t query_smem_elems = std::min<int>(
    max_query_smem / sizeof(T), raft::round_up_safe<uint32_t>(index.dim(), veclen * 32u));
  size_t smem_size = query_smem_elems * sizeof(T);

  if (capacity > 0) {
    const int subwarp_size = std::min<int>(capacity, 32);
    const size_t half_warps =
      raft::div_rounding_up_safe<size_t>(kThreadsPerBlock / subwarp_size, 2);
    const int block_merge_mem =
      static_cast<int>(raft::round_up_safe<size_t>(half_warps * sizeof(float) * k, 256) +
                       half_warps * sizeof(IdxT) * k);
    smem_size += std::max<int>(smem_size, block_merge_mem);
  }

  // power-of-two less than cuda limit (for better addr alignment)
  constexpr uint32_t kMaxGridY = 32768;

  if (grid_dim_x == 0) {
    grid_dim_x = configure_launch_x(
      std::min(kMaxGridY, num_queries), n_probes_clamped, smem_size, kernel_launcher->get_kernel());
    return;
  }

  IdxT* const* const inds_ptrs = index.inds_ptrs().data_handle();

  for (uint32_t query_offset = 0; query_offset < num_queries; query_offset += kMaxGridY) {
    uint32_t grid_dim_y = std::min<uint32_t>(kMaxGridY, num_queries - query_offset);
    dim3 grid_dim(grid_dim_x, grid_dim_y, 1);
    dim3 block_dim(kThreadsPerBlock);
    RAFT_LOG_TRACE(
      "Launching the ivf-flat interleaved_scan_kernel (%d, %d, 1) x (%d, 1, 1), n_probes = %d, "
      "smem_size = %d",
      grid_dim.x,
      grid_dim.y,
      block_dim.x,
      n_probes_clamped,
      smem_size);
    kernel_launcher->dispatch<interleaved_scan_func_t<T, IdxT>>(
      stream.get(),
      grid_dim,
      block_dim,
      smem_size,
      query_smem_elems,
      queries,
      coarse_index,
      const_cast<const T* const*>(index.data_ptrs().data_handle()),
      index.list_sizes().data_handle(),
      static_cast<uint32_t>(queries_offset + query_offset),
      n_probes_clamped,
      k,
      max_samples,
      chunk_indices,
      index.dim(),
      inds_ptrs,
      bitset_ptr.value_or(nullptr),
      bitset_len.value_or(0),
      original_nbits.value_or(0),
      neighbors,
      distances);
    queries += grid_dim_y * index.dim();
    if (capacity > 0) {
      neighbors += grid_dim_y * grid_dim_x * k;
      distances += grid_dim_y * grid_dim_x * k;
    } else {
      distances += grid_dim_y * max_samples;
    }
    chunk_indices += grid_dim_y * n_probes_clamped;
    coarse_index += grid_dim_y * n_probes_clamped;
  }
}

template <typename T, typename AccT, typename IdxT, typename IvfSampleFilterT>
void ivfflat_interleaved_scan(const index<T, IdxT>& index,
                              const T* queries,
                              const uint32_t* coarse_query_results,
                              const uint32_t n_queries,
                              const uint32_t queries_offset,
                              cuvs::distance::DistanceType metric,
                              const uint32_t n_probes,
                              const uint32_t k,
                              const uint32_t max_samples,
                              const uint32_t* chunk_indices,
                              bool select_min,
                              IvfSampleFilterT sample_filter,
                              uint32_t* neighbors,
                              float* distances,
                              uint32_t& grid_dim_x,
                              cuda::stream_ref stream,
                              const std::optional<std::string>& metric_udf)
{
  cuda::std::optional<uint32_t*> bitset_ptr;
  cuda::std::optional<IdxT> bitset_len;
  cuda::std::optional<IdxT> original_nbits;
  constexpr bool kUseBitsetFilter =
    std::is_same_v<IvfSampleFilterT, cuvs::neighbors::filtering::bitset_filter<uint32_t, IdxT>>;

  if constexpr (kUseBitsetFilter) {
    bitset_ptr     = sample_filter.view().data();
    bitset_len     = sample_filter.view().size();
    original_nbits = sample_filter.view().get_original_nbits();
  }

  ivfflat_interleaved_scan_impl<T, AccT, IdxT>(index,
                                               queries,
                                               coarse_query_results,
                                               n_queries,
                                               queries_offset,
                                               metric,
                                               n_probes,
                                               k,
                                               max_samples,
                                               chunk_indices,
                                               select_min,
                                               kUseBitsetFilter,
                                               bitset_ptr,
                                               bitset_len,
                                               original_nbits,
                                               neighbors,
                                               distances,
                                               grid_dim_x,
                                               stream,
                                               metric_udf);
}

}  // namespace cuvs::neighbors::ivf_flat::detail
