/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/cuda_fp16.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resources.hpp>
// Enable RAFT's half numpy dtype overload in host C++ serialization TUs.
#if !defined(_RAFT_HAS_CUDA)
#define _RAFT_HAS_CUDA           1
#define CUVS_UNDEF_RAFT_HAS_CUDA 1
#endif
#include <raft/core/numpy_serializer.hpp>
#if defined(CUVS_UNDEF_RAFT_HAS_CUDA)
#undef _RAFT_HAS_CUDA
#undef CUVS_UNDEF_RAFT_HAS_CUDA
#endif

#include <cstdint>

#include "../detail/ann_utils.cuh"
#include "../ivf_common.cuh"
#include "../ivf_list.cuh"
#include "ivf_flat_helpers.cuh"
#include "ivf_flat_helpers_kernels.hpp"
#include <cuda/memory_resource>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <neighbors/ivf_flat/ivf_flat_build.cuh>
#include <neighbors/ivf_flat/ivf_flat_search.cuh>
#include <neighbors/ivf_flat/ivf_flat_serialize.cuh>
#include <raft/linalg/gemm.cuh>

namespace cuvs::neighbors::ivf_flat::helpers {

namespace codepacker {

namespace {

static_assert(kIndexGroupSize == 32);

template <typename T>
void pack_1_host(const T* flat_code, T* block, uint32_t dim, uint32_t veclen, uint32_t offset)
{
  constexpr uint32_t kMask = kIndexGroupSize - 1;
  const auto group_offset  = offset & ~kMask;
  const auto ingroup_id    = (offset & kMask) * veclen;
  for (uint32_t l = 0; l < dim; l += veclen) {
    for (uint32_t j = 0; j < veclen; ++j) {
      block[group_offset * dim + l * kIndexGroupSize + ingroup_id + j] = flat_code[l + j];
    }
  }
}

template <typename T>
void unpack_1_host(const T* block, T* flat_code, uint32_t dim, uint32_t veclen, uint32_t offset)
{
  constexpr uint32_t kMask = kIndexGroupSize - 1;
  const auto group_offset  = offset & ~kMask;
  const auto ingroup_id    = (offset & kMask) * veclen;
  for (uint32_t l = 0; l < dim; l += veclen) {
    for (uint32_t j = 0; j < veclen; ++j) {
      flat_code[l + j] = block[group_offset * dim + l * kIndexGroupSize + ingroup_id + j];
    }
  }
}

template <typename T>
void pack_impl(
  raft::resources const& res,
  raft::device_matrix_view<const T, uint32_t, raft::row_major> codes,
  uint32_t veclen,
  uint32_t offset,
  raft::device_mdspan<T, typename list_spec<uint32_t, T, int64_t>::list_extents, raft::row_major>
    list_data)
{
  const uint32_t n_rows = codes.extent(0);
  const uint32_t dim    = codes.extent(1);
  if (n_rows == 0 || dim == 0) { return; }
  RAFT_EXPECTS(veclen > 0 && dim % veclen == 0,
               "ivf_flat codepacker: veclen (%u) must be positive and divide dim (%u)",
               veclen,
               dim);
  RAFT_CUDA_TRY(
    ivf_flat::detail::launch_pack_interleaved_bytes(codes.data_handle(),
                                                    list_data.data_handle(),
                                                    n_rows,
                                                    dim,
                                                    veclen,
                                                    offset,
                                                    nullptr,
                                                    static_cast<int>(sizeof(T)),
                                                    raft::resource::get_cuda_stream(res).get()));
}

template <typename T>
void unpack_impl(raft::resources const& res,
                 raft::device_mdspan<const T,
                                     typename list_spec<uint32_t, T, int64_t>::list_extents,
                                     raft::row_major> list_data,
                 uint32_t veclen,
                 uint32_t offset,
                 raft::device_matrix_view<T, uint32_t, raft::row_major> codes)
{
  const uint32_t n_rows = codes.extent(0);
  const uint32_t dim    = codes.extent(1);
  if (n_rows == 0 || dim == 0) { return; }
  RAFT_EXPECTS(veclen > 0 && dim % veclen == 0,
               "ivf_flat codepacker: veclen (%u) must be positive and divide dim (%u)",
               veclen,
               dim);
  RAFT_CUDA_TRY(
    ivf_flat::detail::launch_unpack_interleaved_bytes(list_data.data_handle(),
                                                      codes.data_handle(),
                                                      n_rows,
                                                      dim,
                                                      veclen,
                                                      offset,
                                                      nullptr,
                                                      static_cast<int>(sizeof(T)),
                                                      raft::resource::get_cuda_stream(res).get()));
}

}  // namespace

void pack(raft::resources const& res,
          raft::device_matrix_view<const float, uint32_t, raft::row_major> codes,
          uint32_t veclen,
          uint32_t offset,
          raft::device_mdspan<float,
                              typename list_spec<uint32_t, float, int64_t>::list_extents,
                              raft::row_major> list_data)
{
  pack_impl<float>(res, codes, veclen, offset, list_data);
}

void pack(raft::resources const& res,
          raft::device_matrix_view<const half, uint32_t, raft::row_major> codes,
          uint32_t veclen,
          uint32_t offset,
          raft::device_mdspan<half,
                              typename list_spec<uint32_t, half, int64_t>::list_extents,
                              raft::row_major> list_data)
{
  pack_impl<half>(res, codes, veclen, offset, list_data);
}

void pack(raft::resources const& res,
          raft::device_matrix_view<const int8_t, uint32_t, raft::row_major> codes,
          uint32_t veclen,
          uint32_t offset,
          raft::device_mdspan<int8_t,
                              typename list_spec<uint32_t, int8_t, int64_t>::list_extents,
                              raft::row_major> list_data)
{
  pack_impl<int8_t>(res, codes, veclen, offset, list_data);
}

void pack(raft::resources const& res,
          raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> codes,
          uint32_t veclen,
          uint32_t offset,
          raft::device_mdspan<uint8_t,
                              typename list_spec<uint32_t, uint8_t, int64_t>::list_extents,
                              raft::row_major> list_data)
{
  pack_impl<uint8_t>(res, codes, veclen, offset, list_data);
}

void unpack(raft::resources const& res,
            raft::device_mdspan<const float,
                                typename list_spec<uint32_t, float, int64_t>::list_extents,
                                raft::row_major> list_data,
            uint32_t veclen,
            uint32_t offset,
            raft::device_matrix_view<float, uint32_t, raft::row_major> codes)
{
  unpack_impl<float>(res, list_data, veclen, offset, codes);
}

void unpack(raft::resources const& res,
            raft::device_mdspan<const half,
                                typename list_spec<uint32_t, half, int64_t>::list_extents,
                                raft::row_major> list_data,
            uint32_t veclen,
            uint32_t offset,
            raft::device_matrix_view<half, uint32_t, raft::row_major> codes)
{
  unpack_impl<half>(res, list_data, veclen, offset, codes);
}

void unpack(raft::resources const& res,
            raft::device_mdspan<const int8_t,
                                typename list_spec<uint32_t, int8_t, int64_t>::list_extents,
                                raft::row_major> list_data,
            uint32_t veclen,
            uint32_t offset,
            raft::device_matrix_view<int8_t, uint32_t, raft::row_major> codes)
{
  unpack_impl<int8_t>(res, list_data, veclen, offset, codes);
}

void unpack(raft::resources const& res,
            raft::device_mdspan<const uint8_t,
                                typename list_spec<uint32_t, uint8_t, int64_t>::list_extents,
                                raft::row_major> list_data,
            uint32_t veclen,
            uint32_t offset,
            raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> codes)
{
  unpack_impl<uint8_t>(res, list_data, veclen, offset, codes);
}

void pack_1(const float* flat_code, float* block, uint32_t dim, uint32_t veclen, uint32_t offset)
{
  pack_1_host<float>(flat_code, block, dim, veclen, offset);
}

void pack_1(const half* flat_code, half* block, uint32_t dim, uint32_t veclen, uint32_t offset)
{
  pack_1_host<half>(flat_code, block, dim, veclen, offset);
}

void pack_1(const int8_t* flat_code, int8_t* block, uint32_t dim, uint32_t veclen, uint32_t offset)
{
  pack_1_host<int8_t>(flat_code, block, dim, veclen, offset);
}

void pack_1(
  const uint8_t* flat_code, uint8_t* block, uint32_t dim, uint32_t veclen, uint32_t offset)
{
  pack_1_host<uint8_t>(flat_code, block, dim, veclen, offset);
}

void unpack_1(const float* block, float* flat_code, uint32_t dim, uint32_t veclen, uint32_t offset)
{
  unpack_1_host<float>(block, flat_code, dim, veclen, offset);
}

void unpack_1(const half* block, half* flat_code, uint32_t dim, uint32_t veclen, uint32_t offset)
{
  unpack_1_host<half>(block, flat_code, dim, veclen, offset);
}

void unpack_1(
  const int8_t* block, int8_t* flat_code, uint32_t dim, uint32_t veclen, uint32_t offset)
{
  unpack_1_host<int8_t>(block, flat_code, dim, veclen, offset);
}

void unpack_1(
  const uint8_t* block, uint8_t* flat_code, uint32_t dim, uint32_t veclen, uint32_t offset)
{
  unpack_1_host<uint8_t>(block, flat_code, dim, veclen, offset);
}

}  // namespace codepacker

namespace detail {

template <typename T, typename IdxT>
void reset_index(const raft::resources& res, index<T, IdxT>* idx)
{
  auto stream = raft::resource::get_cuda_stream(res);

  cuvs::spatial::knn::detail::utils::memzero(
    idx->accum_sorted_sizes().data_handle(), idx->accum_sorted_sizes().size(), stream);
  cuvs::spatial::knn::detail::utils::memzero(
    idx->list_sizes().data_handle(), idx->list_sizes().size(), stream);
  cuvs::spatial::knn::detail::utils::memzero(
    idx->data_ptrs().data_handle(), idx->data_ptrs().size(), stream);
  cuvs::spatial::knn::detail::utils::memzero(
    idx->inds_ptrs().data_handle(), idx->inds_ptrs().size(), stream);
}

}  // namespace detail

void reset_index(const raft::resources& res, index<float, int64_t>* index)
{
  detail::reset_index<float, int64_t>(res, index);
}

void reset_index(const raft::resources& res, index<half, int64_t>* index)
{
  detail::reset_index<half, int64_t>(res, index);
}

void reset_index(const raft::resources& res, index<int8_t, int64_t>* index)
{
  detail::reset_index<int8_t, int64_t>(res, index);
}

void reset_index(const raft::resources& res, index<uint8_t, int64_t>* index)
{
  detail::reset_index<uint8_t, int64_t>(res, index);
}

void recompute_internal_state(const raft::resources& res, index<float, int64_t>* index)
{
  ivf::detail::recompute_internal_state(res, *index);
}

void recompute_internal_state(const raft::resources& res, index<half, int64_t>* index)
{
  ivf::detail::recompute_internal_state(res, *index);
}

void recompute_internal_state(const raft::resources& res, index<int8_t, int64_t>* index)
{
  ivf::detail::recompute_internal_state(res, *index);
}

void recompute_internal_state(const raft::resources& res, index<uint8_t, int64_t>* index)
{
  ivf::detail::recompute_internal_state(res, *index);
}

}  // namespace cuvs::neighbors::ivf_flat::helpers

namespace cuvs::neighbors::ivf {

template CUVS_EXPORT void
resize_list<list<cuvs::neighbors::ivf_flat::list_spec, uint32_t, half, int64_t>>(
  raft::resources const&,
  std::shared_ptr<list<cuvs::neighbors::ivf_flat::list_spec, uint32_t, half, int64_t>>&,
  const list<cuvs::neighbors::ivf_flat::list_spec, uint32_t, half, int64_t>::spec_type&,
  list<cuvs::neighbors::ivf_flat::list_spec, uint32_t, half, int64_t>::size_type,
  list<cuvs::neighbors::ivf_flat::list_spec, uint32_t, half, int64_t>::size_type);

}  // namespace cuvs::neighbors::ivf

namespace cuvs::neighbors::ivf_flat::detail {

template <typename T>
void resize_ivf_flat_list(raft::resources const& res,
                          std::shared_ptr<list_data<T, int64_t>>& list_ptr,
                          const typename list_data<T, int64_t>::spec_type& spec,
                          uint32_t new_used_size,
                          uint32_t old_used_size)
{
  cuvs::neighbors::ivf::resize_list(res, list_ptr, spec, new_used_size, old_used_size);
}

template <typename T>
void serialize_ivf_flat_list(raft::resources const& handle,
                             std::ostream& os,
                             const std::shared_ptr<list_data<T, int64_t>>& list_ptr,
                             const typename list_data<T, int64_t>::spec_type& store_spec,
                             uint32_t size)
{
  cuvs::neighbors::ivf::serialize_list(handle, os, list_ptr, store_spec, size);
}

template <typename T>
void serialize_ivf_flat_list(raft::resources const& handle,
                             cuvs::util::kvikio_ofstream& os,
                             const std::shared_ptr<list_data<T, int64_t>>& list_ptr,
                             const typename list_data<T, int64_t>::spec_type& store_spec,
                             uint32_t size)
{
  cuvs::neighbors::ivf::serialize_list(handle, os, list_ptr, store_spec, size);
}

template <typename T>
void deserialize_ivf_flat_list(raft::resources const& handle,
                               std::istream& is,
                               std::shared_ptr<list_data<T, int64_t>>& list_ptr,
                               const typename list_data<T, int64_t>::spec_type& store_spec,
                               const typename list_data<T, int64_t>::spec_type& device_spec)
{
  cuvs::neighbors::ivf::deserialize_list(handle, is, list_ptr, store_spec, device_spec);
}

template <typename T>
void deserialize_ivf_flat_list(raft::resources const& handle,
                               cuvs::util::kvikio_file_reader& reader,
                               std::shared_ptr<list_data<T, int64_t>>& list_ptr,
                               const typename list_data<T, int64_t>::spec_type& store_spec,
                               const typename list_data<T, int64_t>::spec_type& device_spec)
{
  cuvs::neighbors::ivf::deserialize_list(handle, reader, list_ptr, store_spec, device_spec);
}

namespace {
// Precompiled in cluster/kmeans_balanced_fit_{float,half,int8,uint8}.cu.
}  // namespace
}  // namespace cuvs::neighbors::ivf_flat::detail

namespace cuvs::cluster::kmeans::detail {

template <typename MathT, typename IdxT, typename CounterT>
void scale_centers_by_sizes(const raft::resources& handle,
                            MathT* centers,
                            const CounterT* cluster_sizes,
                            IdxT n_clusters,
                            IdxT dim);

template <typename MathT, typename IdxT, typename LabelT>
void reduce_rows_by_key_direct(const raft::resources& handle,
                               const MathT* dataset,
                               const LabelT* labels,
                               MathT* centers,
                               IdxT n_rows,
                               IdxT dim,
                               IdxT n_clusters,
                               bool reset_counters);

template <typename T, typename MathT, typename IdxT, typename LabelT, typename MappingOpT>
void reduce_rows_by_key_mapped(const raft::resources& handle,
                               const T* dataset,
                               const LabelT* labels,
                               MathT* centers,
                               IdxT n_rows,
                               IdxT dim,
                               IdxT n_clusters,
                               bool reset_counters,
                               MappingOpT mapping_op);

template <typename MathT, typename IdxT, typename LabelT, typename CounterT>
void finalize_centers_and_sizes(const raft::resources& handle,
                                MathT* centers,
                                CounterT* cluster_sizes,
                                IdxT n_clusters,
                                IdxT dim,
                                const LabelT* labels,
                                IdxT n_rows,
                                bool reset_counters,
                                cuda::mr::device_resource_ref mr);

}  // namespace cuvs::cluster::kmeans::detail

namespace cuvs::neighbors::ivf_flat::detail {

template <typename T>
void calc_adaptive_centers_and_sizes(raft::resources const& handle,
                                     raft::device_matrix_view<const T, int64_t> batch_data,
                                     raft::device_vector_view<const uint32_t, int64_t> batch_labels,
                                     raft::device_matrix_view<float, int64_t> centroids,
                                     raft::device_vector_view<uint32_t, int64_t> list_sizes)
{
  const int64_t n_rows     = batch_data.extent(0);
  const int64_t dim        = batch_data.extent(1);
  const int64_t n_clusters = centroids.extent(0);
  RAFT_EXPECTS(n_rows == batch_labels.extent(0),
               "Number of rows in dataset and labels are different");
  RAFT_EXPECTS(dim == centroids.extent(1),
               "Number of features in dataset and centroids are different");
  RAFT_EXPECTS(n_rows <= std::numeric_limits<int64_t>::max() / dim &&
                 n_clusters <= std::numeric_limits<int64_t>::max() / dim,
               "The chosen index type cannot represent all indices for the given dataset");
  RAFT_EXPECTS(n_clusters == list_sizes.extent(0),
               "Number of rows in centroids and cluster_sizes are different");

  cuvs::cluster::kmeans::detail::scale_centers_by_sizes<float, int64_t, uint32_t>(
    handle, centroids.data_handle(), list_sizes.data_handle(), n_clusters, dim);
  if constexpr (std::is_same_v<T, float>) {
    cuvs::cluster::kmeans::detail::reduce_rows_by_key_direct<float, int64_t, uint32_t>(
      handle,
      batch_data.data_handle(),
      batch_labels.data_handle(),
      centroids.data_handle(),
      n_rows,
      dim,
      n_clusters,
      false);
  } else {
    cuvs::cluster::kmeans::detail::reduce_rows_by_key_mapped<
      T,
      float,
      int64_t,
      uint32_t,
      cuvs::spatial::knn::detail::utils::mapping<float>>(
      handle,
      batch_data.data_handle(),
      batch_labels.data_handle(),
      centroids.data_handle(),
      n_rows,
      dim,
      n_clusters,
      false,
      cuvs::spatial::knn::detail::utils::mapping<float>{});
  }
  cuvs::cluster::kmeans::detail::finalize_centers_and_sizes<float, int64_t, uint32_t, uint32_t>(
    handle,
    centroids.data_handle(),
    list_sizes.data_handle(),
    n_clusters,
    dim,
    batch_labels.data_handle(),
    n_rows,
    false,
    raft::resource::get_workspace_resource_ref(handle));
}

void add_u32_inplace(raft::resources const& handle, uint32_t* dst, const uint32_t* src, int64_t n)
{
  RAFT_CUDA_TRY(launch_add_u32_inplace(dst, src, n, raft::resource::get_cuda_stream(handle).get()));
}

template <typename T, typename IdxT, typename SourceIdxT, bool gather_src>
void launch_build_index(raft::resources const& handle,
                        const uint32_t* labels,
                        const T* source_vecs,
                        const SourceIdxT* source_ixs,
                        T** list_data_ptrs,
                        IdxT** list_index_ptrs,
                        uint32_t* list_sizes_ptr,
                        IdxT n_rows,
                        uint32_t dim,
                        uint32_t veclen,
                        IdxT batch_offset)
{
  if constexpr (std::is_same_v<SourceIdxT, int64_t>) {
    RAFT_CUDA_TRY(launch_build_index_bytes_i64(labels,
                                               source_vecs,
                                               source_ixs,
                                               reinterpret_cast<void* const*>(list_data_ptrs),
                                               list_index_ptrs,
                                               list_sizes_ptr,
                                               n_rows,
                                               dim,
                                               veclen,
                                               batch_offset,
                                               gather_src,
                                               static_cast<int>(sizeof(T)),
                                               raft::resource::get_cuda_stream(handle).get()));
  } else {
    static_assert(std::is_same_v<T, float> && std::is_same_v<SourceIdxT, uint32_t> && gather_src);
    RAFT_CUDA_TRY(launch_build_index_f32_u32(labels,
                                             source_vecs,
                                             source_ixs,
                                             list_data_ptrs,
                                             list_index_ptrs,
                                             list_sizes_ptr,
                                             n_rows,
                                             dim,
                                             veclen,
                                             batch_offset,
                                             raft::resource::get_cuda_stream(handle).get()));
  }
}

void fill_refinement_labels(raft::resources const& handle,
                            uint32_t* labels,
                            int64_t n_queries,
                            uint32_t n_candidates)
{
  RAFT_CUDA_TRY(launch_fill_refinement_labels(
    labels, n_queries, n_candidates, raft::resource::get_cuda_stream(handle).get()));
}

void fill_iota_u32(raft::resources const& handle, uint32_t* out, int64_t n)
{
  RAFT_CUDA_TRY(launch_fill_iota_u32(out, n, raft::resource::get_cuda_stream(handle).get()));
}

void fill_u32(raft::resources const& handle, uint32_t* out, int64_t n, uint32_t val)
{
  RAFT_CUDA_TRY(launch_fill_u32(out, n, val, raft::resource::get_cuda_stream(handle).get()));
}

template <typename T>
void convert_queries_to_float(raft::resources const& handle, float* dst, const T* src, size_t count)
{
  auto stream = raft::resource::get_cuda_stream(handle).get();
  if constexpr (std::is_same_v<T, half>) {
    RAFT_CUDA_TRY(launch_convert_queries_to_float_half(dst, src, count, stream));
  } else if constexpr (std::is_same_v<T, int8_t>) {
    RAFT_CUDA_TRY(launch_convert_queries_to_float_i8(dst, src, count, stream));
  } else if constexpr (std::is_same_v<T, uint8_t>) {
    RAFT_CUDA_TRY(launch_convert_queries_to_float_u8(dst, src, count, stream));
  }
}

void outer_add_float(
  const float* a, int64_t len_a, const float* b, int64_t len_b, float* c, cuda::stream_ref stream)
{
  RAFT_CUDA_TRY(launch_outer_add_float(a, len_a, b, len_b, c, stream.get()));
}

void gemm_coarse_distances(raft::resources const& handle,
                           uint32_t n_lists,
                           uint32_t n_queries,
                           uint32_t dim,
                           float alpha,
                           const float* centers,
                           const float* queries,
                           float beta,
                           float* distance_buffer,
                           cuda::stream_ref stream)
{
  raft::linalg::gemm(handle,
                     true,
                     false,
                     n_lists,
                     n_queries,
                     dim,
                     &alpha,
                     centers,
                     dim,
                     queries,
                     dim,
                     &beta,
                     distance_buffer,
                     n_lists,
                     stream.get());
}

void normalize_cosine_coarse_distances(raft::resources const& handle,
                                       float* distance_buffer,
                                       const float* query_norms,
                                       const float* center_norms,
                                       uint32_t n_queries,
                                       uint32_t n_lists)
{
  RAFT_CUDA_TRY(
    launch_normalize_cosine_coarse_distances(distance_buffer,
                                             query_norms,
                                             center_norms,
                                             n_queries,
                                             n_lists,
                                             raft::resource::get_cuda_stream(handle).get()));
}

void calc_chunk_indices_ivf(uint32_t n_probes,
                            uint32_t n_queries,
                            const uint32_t* list_sizes,
                            const uint32_t* coarse_indices,
                            uint32_t* chunk_index,
                            uint32_t* num_samples,
                            cuda::stream_ref stream)
{
  cuvs::neighbors::ivf::detail::calc_chunk_indices::configure(n_probes, n_queries)(
    list_sizes, coarse_indices, chunk_index, num_samples, stream);
}

void convert_cosine_sim_to_dist(raft::resources const& handle, float* distances, size_t count)
{
  RAFT_CUDA_TRY(launch_convert_cosine_sim_to_dist(
    distances, count, raft::resource::get_cuda_stream(handle).get()));
}

void postprocess_distances_float(raft::resources const& handle,
                                 float* out,
                                 const float* in,
                                 cuvs::distance::DistanceType metric,
                                 uint32_t n_queries,
                                 uint32_t topk,
                                 float scaling_factor,
                                 bool account_for_max_close)
{
  const size_t len = static_cast<size_t>(n_queries) * static_cast<size_t>(topk);
  auto stream      = raft::resource::get_cuda_stream(handle).get();
  bool take_sqrt   = false;
  float scale      = 1.0f;
  switch (metric) {
    case distance::DistanceType::L2Unexpanded:
    case distance::DistanceType::L2Expanded: scale = scaling_factor * scaling_factor; break;
    case distance::DistanceType::L2SqrtUnexpanded:
    case distance::DistanceType::L2SqrtExpanded:
      take_sqrt = true;
      scale     = scaling_factor;
      break;
    case distance::DistanceType::CosineExpanded:
    case distance::DistanceType::InnerProduct:
      scale = (account_for_max_close ? -1.0f : 1.0f) * scaling_factor * scaling_factor;
      break;
    case distance::DistanceType::BitwiseJaccard:
    case distance::DistanceType::BitwiseHamming: return;
    case distance::DistanceType::L1: scale = scaling_factor; break;
    default: RAFT_FAIL("Unexpected metric.");
  }
  if (!take_sqrt && scale == 1.0f) {
    if (out != in && len > 0) {
      RAFT_CUDA_TRY(
        cudaMemcpyAsync(out, in, len * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    }
    return;
  }
  RAFT_CUDA_TRY(launch_postprocess_distances_float(out, in, len, take_sqrt, scale, stream));
}

void postprocess_neighbors_i64(int64_t* neighbors_out,
                               const uint32_t* neighbors_in,
                               const int64_t* const* db_indices,
                               const uint32_t* clusters_to_probe,
                               const uint32_t* chunk_indices,
                               uint32_t n_queries,
                               uint32_t n_probes,
                               uint32_t topk,
                               cuda::stream_ref stream)
{
  RAFT_CUDA_TRY(launch_postprocess_neighbors_i64(neighbors_out,
                                                 neighbors_in,
                                                 db_indices,
                                                 clusters_to_probe,
                                                 chunk_indices,
                                                 n_queries,
                                                 n_probes,
                                                 topk,
                                                 stream.get()));
}

void postprocess_neighbors_u32(uint32_t* neighbors_out,
                               const uint32_t* neighbors_in,
                               const int64_t* const* db_indices,
                               const uint32_t* clusters_to_probe,
                               const uint32_t* chunk_indices,
                               uint32_t n_queries,
                               uint32_t n_probes,
                               uint32_t topk,
                               cuda::stream_ref stream)
{
  RAFT_CUDA_TRY(launch_postprocess_neighbors_u32(neighbors_out,
                                                 neighbors_in,
                                                 db_indices,
                                                 clusters_to_probe,
                                                 chunk_indices,
                                                 n_queries,
                                                 n_probes,
                                                 topk,
                                                 stream.get()));
}

#define CUVS_INST_IVF_FLAT_HELPERS(T)                                                           \
  template void resize_ivf_flat_list<T>(raft::resources const&,                                 \
                                        std::shared_ptr<list_data<T, int64_t>>&,                \
                                        const typename list_data<T, int64_t>::spec_type&,       \
                                        uint32_t,                                               \
                                        uint32_t);                                              \
  template void serialize_ivf_flat_list<T>(raft::resources const&,                              \
                                           std::ostream&,                                       \
                                           const std::shared_ptr<list_data<T, int64_t>>&,       \
                                           const typename list_data<T, int64_t>::spec_type&,    \
                                           uint32_t);                                           \
  template void serialize_ivf_flat_list<T>(raft::resources const&,                              \
                                           cuvs::util::kvikio_ofstream&,                        \
                                           const std::shared_ptr<list_data<T, int64_t>>&,       \
                                           const typename list_data<T, int64_t>::spec_type&,    \
                                           uint32_t);                                           \
  template void deserialize_ivf_flat_list<T>(raft::resources const&,                            \
                                             std::istream&,                                     \
                                             std::shared_ptr<list_data<T, int64_t>>&,           \
                                             const typename list_data<T, int64_t>::spec_type&,  \
                                             const typename list_data<T, int64_t>::spec_type&); \
  template void deserialize_ivf_flat_list<T>(raft::resources const&,                            \
                                             cuvs::util::kvikio_file_reader&,                   \
                                             std::shared_ptr<list_data<T, int64_t>>&,           \
                                             const typename list_data<T, int64_t>::spec_type&,  \
                                             const typename list_data<T, int64_t>::spec_type&); \
  template void calc_adaptive_centers_and_sizes<T>(                                             \
    raft::resources const&,                                                                     \
    raft::device_matrix_view<const T, int64_t>,                                                 \
    raft::device_vector_view<const uint32_t, int64_t>,                                          \
    raft::device_matrix_view<float, int64_t>,                                                   \
    raft::device_vector_view<uint32_t, int64_t>);                                               \
  template void launch_build_index<T, int64_t, int64_t, false>(raft::resources const&,          \
                                                               const uint32_t*,                 \
                                                               const T*,                        \
                                                               const int64_t*,                  \
                                                               T**,                             \
                                                               int64_t**,                       \
                                                               uint32_t*,                       \
                                                               int64_t,                         \
                                                               uint32_t,                        \
                                                               uint32_t,                        \
                                                               int64_t);                        \
  template void launch_build_index<T, int64_t, int64_t, true>(raft::resources const&,           \
                                                              const uint32_t*,                  \
                                                              const T*,                         \
                                                              const int64_t*,                   \
                                                              T**,                              \
                                                              int64_t**,                        \
                                                              uint32_t*,                        \
                                                              int64_t,                          \
                                                              uint32_t,                         \
                                                              uint32_t,                         \
                                                              int64_t);

CUVS_INST_IVF_FLAT_HELPERS(float);
CUVS_INST_IVF_FLAT_HELPERS(half);
CUVS_INST_IVF_FLAT_HELPERS(int8_t);
CUVS_INST_IVF_FLAT_HELPERS(uint8_t);
#undef CUVS_INST_IVF_FLAT_HELPERS

template void launch_build_index<float, int64_t, uint32_t, true>(raft::resources const&,
                                                                 const uint32_t*,
                                                                 const float*,
                                                                 const uint32_t*,
                                                                 float**,
                                                                 int64_t**,
                                                                 uint32_t*,
                                                                 int64_t,
                                                                 uint32_t,
                                                                 uint32_t,
                                                                 int64_t);

template void convert_queries_to_float<half>(raft::resources const&, float*, const half*, size_t);
template void convert_queries_to_float<int8_t>(raft::resources const&,
                                               float*,
                                               const int8_t*,
                                               size_t);
template void convert_queries_to_float<uint8_t>(raft::resources const&,
                                                float*,
                                                const uint8_t*,
                                                size_t);

}  // namespace cuvs::neighbors::ivf_flat::detail

namespace cuvs::neighbors::ivf {

#define CUVS_INST_IVF_FLAT_RESIZE(T)                                                           \
  template void resize_list<list<cuvs::neighbors::ivf_flat::list_spec, uint32_t, T, int64_t>>( \
    raft::resources const&,                                                                    \
    std::shared_ptr<list<cuvs::neighbors::ivf_flat::list_spec, uint32_t, T, int64_t>>&,        \
    const list<cuvs::neighbors::ivf_flat::list_spec, uint32_t, T, int64_t>::spec_type&,        \
    list<cuvs::neighbors::ivf_flat::list_spec, uint32_t, T, int64_t>::size_type,               \
    list<cuvs::neighbors::ivf_flat::list_spec, uint32_t, T, int64_t>::size_type);

CUVS_INST_IVF_FLAT_RESIZE(float);
CUVS_INST_IVF_FLAT_RESIZE(int8_t);
CUVS_INST_IVF_FLAT_RESIZE(uint8_t);
#undef CUVS_INST_IVF_FLAT_RESIZE

}  // namespace cuvs::neighbors::ivf

namespace cuvs::neighbors::ivf_flat {

#define CUVS_INST_IVF_FLAT_BUILD_EXTEND(DataT, IdxT)                                             \
  auto build(raft::resources const& handle,                                                      \
             const cuvs::neighbors::ivf_flat::index_params& params,                              \
             raft::device_matrix_view<const DataT, IdxT, raft::row_major> dataset)               \
    -> cuvs::neighbors::ivf_flat::index<DataT, IdxT>                                             \
  {                                                                                              \
    return cuvs::neighbors::ivf_flat::index<DataT, IdxT>(                                        \
      std::move(cuvs::neighbors::ivf_flat::detail::build(handle, params, dataset)));             \
  }                                                                                              \
                                                                                                 \
  void build(raft::resources const& handle,                                                      \
             const cuvs::neighbors::ivf_flat::index_params& params,                              \
             raft::device_matrix_view<const DataT, IdxT, raft::row_major> dataset,               \
             cuvs::neighbors::ivf_flat::index<DataT, IdxT>& idx)                                 \
  {                                                                                              \
    cuvs::neighbors::ivf_flat::detail::build(handle, params, dataset, idx);                      \
  }                                                                                              \
                                                                                                 \
  auto build(raft::resources const& handle,                                                      \
             const cuvs::neighbors::ivf_flat::index_params& params,                              \
             raft::host_matrix_view<const DataT, IdxT, raft::row_major> dataset)                 \
    -> cuvs::neighbors::ivf_flat::index<DataT, IdxT>                                             \
  {                                                                                              \
    return cuvs::neighbors::ivf_flat::index<DataT, IdxT>(                                        \
      std::move(cuvs::neighbors::ivf_flat::detail::build(handle, params, dataset)));             \
  }                                                                                              \
                                                                                                 \
  void build(raft::resources const& handle,                                                      \
             const cuvs::neighbors::ivf_flat::index_params& params,                              \
             raft::host_matrix_view<const DataT, IdxT, raft::row_major> dataset,                 \
             cuvs::neighbors::ivf_flat::index<DataT, IdxT>& idx)                                 \
  {                                                                                              \
    cuvs::neighbors::ivf_flat::detail::build(handle, params, dataset, idx);                      \
  }                                                                                              \
                                                                                                 \
  auto extend(raft::resources const& handle,                                                     \
              raft::device_matrix_view<const DataT, IdxT, raft::row_major> new_vectors,          \
              std::optional<raft::device_vector_view<const IdxT, IdxT>> new_indices,             \
              const cuvs::neighbors::ivf_flat::index<DataT, IdxT>& orig_index)                   \
    -> cuvs::neighbors::ivf_flat::index<DataT, IdxT>                                             \
  {                                                                                              \
    return cuvs::neighbors::ivf_flat::index<DataT, IdxT>(std::move(                              \
      cuvs::neighbors::ivf_flat::detail::extend(handle, new_vectors, new_indices, orig_index))); \
  }                                                                                              \
                                                                                                 \
  void extend(raft::resources const& handle,                                                     \
              raft::device_matrix_view<const DataT, IdxT, raft::row_major> new_vectors,          \
              std::optional<raft::device_vector_view<const IdxT, IdxT>> new_indices,             \
              cuvs::neighbors::ivf_flat::index<DataT, IdxT>* idx)                                \
  {                                                                                              \
    cuvs::neighbors::ivf_flat::detail::extend(handle, new_vectors, new_indices, idx);            \
  }                                                                                              \
                                                                                                 \
  auto extend(raft::resources const& handle,                                                     \
              raft::host_matrix_view<const DataT, IdxT, raft::row_major> new_vectors,            \
              std::optional<raft::host_vector_view<const IdxT, IdxT>> new_indices,               \
              const cuvs::neighbors::ivf_flat::index<DataT, IdxT>& orig_index)                   \
    -> cuvs::neighbors::ivf_flat::index<DataT, IdxT>                                             \
  {                                                                                              \
    return cuvs::neighbors::ivf_flat::index<DataT, IdxT>(std::move(                              \
      cuvs::neighbors::ivf_flat::detail::extend(handle, new_vectors, new_indices, orig_index))); \
  }                                                                                              \
                                                                                                 \
  void extend(raft::resources const& handle,                                                     \
              raft::host_matrix_view<const DataT, IdxT, raft::row_major> new_vectors,            \
              std::optional<raft::host_vector_view<const IdxT, IdxT>> new_indices,               \
              cuvs::neighbors::ivf_flat::index<DataT, IdxT>* idx)                                \
  {                                                                                              \
    cuvs::neighbors::ivf_flat::detail::extend(handle, new_vectors, new_indices, idx);            \
  }

CUVS_INST_IVF_FLAT_BUILD_EXTEND(float, int64_t);
CUVS_INST_IVF_FLAT_BUILD_EXTEND(half, int64_t);
CUVS_INST_IVF_FLAT_BUILD_EXTEND(int8_t, int64_t);
CUVS_INST_IVF_FLAT_BUILD_EXTEND(uint8_t, int64_t);

#undef CUVS_INST_IVF_FLAT_BUILD_EXTEND

}  // namespace cuvs::neighbors::ivf_flat

namespace cuvs::neighbors::ivf_flat {

#define CUVS_INST_IVF_FLAT_SEARCH(DataT, IdxT)                                      \
  void search(raft::resources const& handle,                                        \
              const cuvs::neighbors::ivf_flat::search_params& params,               \
              const cuvs::neighbors::ivf_flat::index<DataT, IdxT>& index,           \
              raft::device_matrix_view<const DataT, IdxT, raft::row_major> queries, \
              raft::device_matrix_view<IdxT, IdxT, raft::row_major> neighbors,      \
              raft::device_matrix_view<float, IdxT, raft::row_major> distances,     \
              const cuvs::neighbors::filtering::base_filter& sample_filter)         \
  {                                                                                 \
    cuvs::neighbors::ivf_flat::detail::search(                                      \
      handle, params, index, queries, neighbors, distances, sample_filter);         \
  }

CUVS_INST_IVF_FLAT_SEARCH(float, int64_t);
CUVS_INST_IVF_FLAT_SEARCH(half, int64_t);
CUVS_INST_IVF_FLAT_SEARCH(int8_t, int64_t);
CUVS_INST_IVF_FLAT_SEARCH(uint8_t, int64_t);

#undef CUVS_INST_IVF_FLAT_SEARCH

}  // namespace cuvs::neighbors::ivf_flat

namespace cuvs::neighbors::ivf_flat {

CUVS_INST_IVF_FLAT_SERIALIZE(float, int64_t);
CUVS_INST_IVF_FLAT_SERIALIZE(half, int64_t);
CUVS_INST_IVF_FLAT_SERIALIZE(int8_t, int64_t);
CUVS_INST_IVF_FLAT_SERIALIZE(uint8_t, int64_t);

}  // namespace cuvs::neighbors::ivf_flat
