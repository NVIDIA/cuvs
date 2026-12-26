/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define CUVS_IVF_PQ_TRANSFORM_CODES_INST
#include "ivf_pq_build.cuh"
#include "ivf_pq_transform.cuh"
#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/mdspan_types.hpp>

namespace cuvs::neighbors::ivf_pq::helpers {

namespace codepacker {

void unpack(raft::resources const& res,
            raft::device_mdspan<const uint8_t,
                                list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                                raft::row_major> list_data,
            uint32_t pq_bits,
            uint32_t offset,
            raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> codes)
{
  detail::unpack_list_data(codes, list_data, offset, pq_bits, raft::resource::get_cuda_stream(res));
}

void unpack_contiguous(raft::resources const& res,
                       raft::device_mdspan<const uint8_t,
                                           list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                                           raft::row_major> list_data,
                       uint32_t pq_bits,
                       uint32_t offset,
                       uint32_t n_rows,
                       uint32_t pq_dim,
                       uint8_t* codes)
{
  detail::unpack_contiguous_list_data(
    codes, list_data, n_rows, pq_dim, offset, pq_bits, raft::resource::get_cuda_stream(res));
}
void pack(raft::resources const& res,
          raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> codes,
          uint32_t pq_bits,
          uint32_t offset,
          raft::device_mdspan<uint8_t,
                              list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                              raft::row_major> list_data)
{
  detail::pack_list_data(list_data, codes, offset, pq_bits, raft::resource::get_cuda_stream(res));
}

void pack_contiguous(raft::resources const& res,
                     const uint8_t* codes,
                     uint32_t n_rows,
                     uint32_t pq_dim,
                     uint32_t pq_bits,
                     uint32_t offset,
                     raft::device_mdspan<uint8_t,
                                         list_spec_interleaved<uint32_t, uint32_t>::list_extents,
                                         raft::row_major> list_data)
{
  detail::pack_contiguous_list_data(
    list_data, codes, n_rows, pq_dim, offset, pq_bits, raft::resource::get_cuda_stream(res));
}

void pack_list_data(raft::resources const& res,
                    index<int64_t>* index,
                    raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> codes,
                    uint32_t label,
                    uint32_t offset)
{
  detail::pack_list_data(res, index, codes, label, offset);
}

void pack_contiguous_list_data(raft::resources const& res,
                               index<int64_t>* index,
                               uint8_t* codes,
                               uint32_t n_rows,
                               uint32_t label,
                               uint32_t offset)
{
  detail::pack_contiguous_list_data(res, index, codes, n_rows, label, offset);
}

void unpack_list_data(raft::resources const& res,
                      const index<int64_t>& index,
                      raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_codes,
                      uint32_t label,
                      uint32_t offset)
{
  detail::unpack_list_data(res, index, out_codes, label, offset);
}

void unpack_list_data(raft::resources const& res,
                      const index<int64_t>& index,
                      raft::device_vector_view<const uint32_t> in_cluster_indices,
                      raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_codes,
                      uint32_t label)
{
  detail::unpack_list_data<int64_t>(res, index, out_codes, label, in_cluster_indices.data_handle());
}

void unpack_contiguous_list_data(raft::resources const& res,
                                 const index<int64_t>& index,
                                 uint8_t* out_codes,
                                 uint32_t n_rows,
                                 uint32_t label,
                                 uint32_t offset)
{
  detail::unpack_contiguous_list_data(res, index, out_codes, n_rows, label, offset);
}

void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_matrix_view<float, uint32_t, raft::row_major> out_vectors,
                           uint32_t label,
                           uint32_t offset)
{
  detail::reconstruct_list_data<float, int64_t>(res, index, out_vectors, label, offset);
}

void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_matrix_view<int8_t, uint32_t, raft::row_major> out_vectors,
                           uint32_t label,
                           uint32_t offset)
{
  detail::reconstruct_list_data<int8_t, int64_t>(res, index, out_vectors, label, offset);
}
void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_vectors,
                           uint32_t label,
                           uint32_t offset)
{
  detail::reconstruct_list_data<uint8_t, int64_t>(res, index, out_vectors, label, offset);
}

void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_vector_view<const uint32_t> in_cluster_indices,
                           raft::device_matrix_view<float, uint32_t, raft::row_major> out_vectors,
                           uint32_t label)
{
  detail::reconstruct_list_data<float, int64_t>(
    res, index, out_vectors, label, in_cluster_indices.data_handle());
}
void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_vector_view<const uint32_t> in_cluster_indices,
                           raft::device_matrix_view<int8_t, uint32_t, raft::row_major> out_vectors,
                           uint32_t label)
{
  detail::reconstruct_list_data<int8_t, int64_t>(
    res, index, out_vectors, label, in_cluster_indices.data_handle());
}
void reconstruct_list_data(raft::resources const& res,
                           const index<int64_t>& index,
                           raft::device_vector_view<const uint32_t> in_cluster_indices,
                           raft::device_matrix_view<uint8_t, uint32_t, raft::row_major> out_vectors,
                           uint32_t label)
{
  detail::reconstruct_list_data<uint8_t, int64_t>(
    res, index, out_vectors, label, in_cluster_indices.data_handle());
}

void extend_list_with_codes(
  raft::resources const& res,
  index<int64_t>* index,
  raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> new_codes,
  raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
  uint32_t label)
{
  detail::extend_list_with_codes<int64_t>(res, index, new_codes, new_indices, label);
}

void extend_list_with_contiguous_codes(
  raft::resources const& res,
  index<int64_t>* index,
  raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> new_codes,
  raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
  uint32_t label)
{
  detail::extend_list_with_contiguous_codes<int64_t>(res, index, new_codes, new_indices, label);
}

void extend_list(raft::resources const& res,
                 index<int64_t>* index,
                 raft::device_matrix_view<const float, uint32_t, raft::row_major> new_vectors,
                 raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
                 uint32_t label)
{
  detail::extend_list<float, int64_t>(res, index, new_vectors, new_indices, label);
}
void extend_list(raft::resources const& res,
                 index<int64_t>* index,
                 raft::device_matrix_view<const int8_t, uint32_t, raft::row_major> new_vectors,
                 raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
                 uint32_t label)
{
  detail::extend_list<int8_t, int64_t>(res, index, new_vectors, new_indices, label);
}
void extend_list(raft::resources const& res,
                 index<int64_t>* index,
                 raft::device_matrix_view<const uint8_t, uint32_t, raft::row_major> new_vectors,
                 raft::device_vector_view<const int64_t, uint32_t, raft::row_major> new_indices,
                 uint32_t label)
{
  detail::extend_list<uint8_t, int64_t>(res, index, new_vectors, new_indices, label);
}

};  // namespace codepacker

}  // namespace cuvs::neighbors::ivf_pq::helpers

namespace cuvs::neighbors::ivf_pq::detail {

template CUVS_EXPORT void launch_transform_codes_kernel<int64_t>(
  raft::resources const&,
  uint32_t,
  uint32_t,
  raft::device_matrix_view<float, int64_t>,
  raft::device_vector_view<uint32_t, int64_t>,
  raft::device_matrix_view<uint8_t, int64_t, raft::row_major>,
  raft::device_mdspan<const float, raft::extent_3d<uint32_t>, raft::row_major>,
  codebook_gen);

}  // namespace cuvs::neighbors::ivf_pq::detail
