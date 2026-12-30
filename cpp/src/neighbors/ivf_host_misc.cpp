/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/knn_merge_parts.hpp"
#include "ivf_common.cuh"
#include "ivf_common_kernels.hpp"
#include <cstring>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <cuvs/neighbors/knn_merge_parts.hpp>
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
