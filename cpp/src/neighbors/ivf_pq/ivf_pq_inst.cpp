/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/ivf_pq_build_precomputed_inst.cuh"
#include "ivf_pq_serialize.cuh"
#include <cuda/stream>
#include <cuvs/core/cuda_fp16.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <neighbors/ivf_pq/ivf_pq_compute_similarity_impl.cuh>
#include <neighbors/ivf_pq/ivf_pq_fp_8bit.cuh>
#include <neighbors/ivf_pq/ivf_pq_transform.cuh>
#include <optional>
#include <raft/core/error.hpp>
#include <sstream>

namespace cuvs::neighbors::ivf_pq::detail {

template <typename T, typename IdxT, typename accessor>
auto build(raft::resources const& handle,
           const index_params& params,
           raft::mdspan<const T, raft::matrix_extent<IdxT>, raft::row_major, accessor> dataset)
  -> index<IdxT>;

template <typename T, typename IdxT>
auto extend(raft::resources const& handle,
            const index<IdxT>& orig_index,
            const T* new_vectors,
            const IdxT* new_indices,
            IdxT n_rows) -> index<IdxT>;

template <typename T, typename IdxT>
void extend(raft::resources const& handle,
            index<IdxT>* index,
            const T* new_vectors,
            const IdxT* new_indices,
            IdxT n_rows);

}  // namespace cuvs::neighbors::ivf_pq::detail

namespace cuvs::neighbors::ivf_pq {

#define CUVS_INST_IVF_PQ_BUILD_EXTEND(DataT, IdxT)                                             \
  auto build(raft::resources const& handle,                                                    \
             const cuvs::neighbors::ivf_pq::index_params& params,                              \
             raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset)          \
    -> cuvs::neighbors::ivf_pq::index<IdxT>                                                    \
  {                                                                                            \
    return cuvs::neighbors::ivf_pq::detail::build(handle, params, dataset);                    \
  }                                                                                            \
                                                                                               \
  void build(raft::resources const& handle,                                                    \
             const cuvs::neighbors::ivf_pq::index_params& params,                              \
             raft::device_matrix_view<const DataT, int64_t, raft::row_major> dataset,          \
             cuvs::neighbors::ivf_pq::index<IdxT>* idx)                                        \
  {                                                                                            \
    *idx = cuvs::neighbors::ivf_pq::detail::build(handle, params, dataset);                    \
  }                                                                                            \
                                                                                               \
  auto build(raft::resources const& handle,                                                    \
             const cuvs::neighbors::ivf_pq::index_params& params,                              \
             raft::host_matrix_view<const DataT, int64_t, raft::row_major> dataset)            \
    -> cuvs::neighbors::ivf_pq::index<IdxT>                                                    \
  {                                                                                            \
    return cuvs::neighbors::ivf_pq::detail::build(handle, params, dataset);                    \
  }                                                                                            \
                                                                                               \
  void build(raft::resources const& handle,                                                    \
             const cuvs::neighbors::ivf_pq::index_params& params,                              \
             raft::host_matrix_view<const DataT, int64_t, raft::row_major> dataset,            \
             cuvs::neighbors::ivf_pq::index<IdxT>* idx)                                        \
  {                                                                                            \
    *idx = cuvs::neighbors::ivf_pq::detail::build(handle, params, dataset);                    \
  }                                                                                            \
                                                                                               \
  auto extend(                                                                                 \
    raft::resources const& handle,                                                             \
    raft::device_matrix_view<const DataT, int64_t, raft::row_major> new_vectors,               \
    std::optional<raft::device_vector_view<const IdxT, int64_t, raft::row_major>> new_indices, \
    const cuvs::neighbors::ivf_pq::index<IdxT>& orig_index)                                    \
    -> cuvs::neighbors::ivf_pq::index<IdxT>                                                    \
  {                                                                                            \
    ASSERT(new_vectors.extent(1) == orig_index.dim(),                                          \
           "new_vectors should have the same dimension as the index");                         \
    IdxT n_rows = new_vectors.extent(0);                                                       \
    if (new_indices.has_value()) {                                                             \
      ASSERT(n_rows == new_indices.value().extent(0),                                          \
             "new_vectors and new_indices have different number of rows");                     \
    }                                                                                          \
    return cuvs::neighbors::ivf_pq::detail::extend<DataT, IdxT>(                               \
      handle,                                                                                  \
      orig_index,                                                                              \
      new_vectors.data_handle(),                                                               \
      new_indices.has_value() ? new_indices.value().data_handle() : nullptr,                   \
      n_rows);                                                                                 \
  }                                                                                            \
                                                                                               \
  void extend(raft::resources const& handle,                                                   \
              raft::device_matrix_view<const DataT, int64_t, raft::row_major> new_vectors,     \
              std::optional<raft::device_vector_view<const IdxT, int64_t>> new_indices,        \
              cuvs::neighbors::ivf_pq::index<IdxT>* idx)                                       \
  {                                                                                            \
    ASSERT(new_vectors.extent(1) == idx->dim(),                                                \
           "new_vectors should have the same dimension as the index");                         \
    IdxT n_rows = new_vectors.extent(0);                                                       \
    if (new_indices.has_value()) {                                                             \
      ASSERT(n_rows == new_indices.value().extent(0),                                          \
             "new_vectors and new_indices have different number of rows");                     \
    }                                                                                          \
    cuvs::neighbors::ivf_pq::detail::extend<DataT, IdxT>(                                      \
      handle,                                                                                  \
      idx,                                                                                     \
      new_vectors.data_handle(),                                                               \
      new_indices.has_value() ? new_indices.value().data_handle() : nullptr,                   \
      n_rows);                                                                                 \
  }                                                                                            \
                                                                                               \
  auto extend(raft::resources const& handle,                                                   \
              raft::host_matrix_view<const DataT, int64_t, raft::row_major> new_vectors,       \
              std::optional<raft::host_vector_view<const IdxT, int64_t>> new_indices,          \
              const cuvs::neighbors::ivf_pq::index<IdxT>& orig_index)                          \
    -> cuvs::neighbors::ivf_pq::index<IdxT>                                                    \
  {                                                                                            \
    ASSERT(new_vectors.extent(1) == orig_index.dim(),                                          \
           "new_vectors should have the same dimension as the index");                         \
    IdxT n_rows = new_vectors.extent(0);                                                       \
    if (new_indices.has_value()) {                                                             \
      ASSERT(n_rows == new_indices.value().extent(0),                                          \
             "new_vectors and new_indices have different number of rows");                     \
    }                                                                                          \
    return cuvs::neighbors::ivf_pq::detail::extend<DataT, IdxT>(                               \
      handle,                                                                                  \
      orig_index,                                                                              \
      new_vectors.data_handle(),                                                               \
      new_indices.has_value() ? new_indices.value().data_handle() : nullptr,                   \
      n_rows);                                                                                 \
  }                                                                                            \
                                                                                               \
  void extend(raft::resources const& handle,                                                   \
              raft::host_matrix_view<const DataT, int64_t, raft::row_major> new_vectors,       \
              std::optional<raft::host_vector_view<const IdxT, int64_t>> new_indices,          \
              cuvs::neighbors::ivf_pq::index<IdxT>* idx)                                       \
  {                                                                                            \
    ASSERT(new_vectors.extent(1) == idx->dim(),                                                \
           "new_vectors should have the same dimension as the index");                         \
    IdxT n_rows = new_vectors.extent(0);                                                       \
    if (new_indices.has_value()) {                                                             \
      ASSERT(n_rows == new_indices.value().extent(0),                                          \
             "new_vectors and new_indices have different number of rows");                     \
    }                                                                                          \
    cuvs::neighbors::ivf_pq::detail::extend<DataT, IdxT>(                                      \
      handle,                                                                                  \
      idx,                                                                                     \
      new_vectors.data_handle(),                                                               \
      new_indices.has_value() ? new_indices.value().data_handle() : nullptr,                   \
      n_rows);                                                                                 \
  }

CUVS_INST_IVF_PQ_BUILD_EXTEND(float, int64_t);
CUVS_INST_IVF_PQ_BUILD_EXTEND(half, int64_t);
CUVS_INST_IVF_PQ_BUILD_EXTEND(int8_t, int64_t);
CUVS_INST_IVF_PQ_BUILD_EXTEND(uint8_t, int64_t);

#undef CUVS_INST_IVF_PQ_BUILD_EXTEND

}  // namespace cuvs::neighbors::ivf_pq

namespace cuvs::neighbors::ivf_pq::detail {

template <typename T, typename IdxT>
void search(raft::resources const& handle,
            const search_params& params,
            const index<IdxT>& idx,
            raft::device_matrix_view<const T, IdxT, raft::row_major> queries,
            raft::device_matrix_view<IdxT, IdxT, raft::row_major> neighbors,
            raft::device_matrix_view<float, IdxT, raft::row_major> distances,
            const cuvs::neighbors::filtering::base_filter& sample_filter_ref);

}  // namespace cuvs::neighbors::ivf_pq::detail

namespace cuvs::neighbors::ivf_pq {

#define CUVS_INST_IVF_PQ_SEARCH(DataT, IdxT)                                        \
  void search(raft::resources const& handle,                                        \
              const cuvs::neighbors::ivf_pq::search_params& params,                 \
              const cuvs::neighbors::ivf_pq::index<IdxT>& index,                    \
              raft::device_matrix_view<const DataT, IdxT, raft::row_major> queries, \
              raft::device_matrix_view<IdxT, IdxT, raft::row_major> neighbors,      \
              raft::device_matrix_view<float, IdxT, raft::row_major> distances,     \
              const cuvs::neighbors::filtering::base_filter& sample_filter_ref)     \
  {                                                                                 \
    cuvs::neighbors::ivf_pq::detail::search(                                        \
      handle, params, index, queries, neighbors, distances, sample_filter_ref);     \
  }

CUVS_INST_IVF_PQ_SEARCH(float, int64_t);
CUVS_INST_IVF_PQ_SEARCH(half, int64_t);
CUVS_INST_IVF_PQ_SEARCH(int8_t, int64_t);
CUVS_INST_IVF_PQ_SEARCH(uint8_t, int64_t);

#undef CUVS_INST_IVF_PQ_SEARCH

}  // namespace cuvs::neighbors::ivf_pq

namespace cuvs::neighbors::ivf_pq {

#define CUVS_INST_IVF_PQ_TRANSFORM(DataT, IdxT)                                           \
  void transform(raft::resources const& handle,                                           \
                 const cuvs::neighbors::ivf_pq::index<IdxT>& index,                       \
                 raft::device_matrix_view<const DataT, IdxT, raft::row_major> dataset,    \
                 raft::device_vector_view<uint32_t, IdxT> output_labels,                  \
                 raft::device_matrix_view<uint8_t, IdxT, raft::row_major> output_dataset) \
  {                                                                                       \
    cuvs::neighbors::ivf_pq::detail::transform(                                           \
      handle, index, dataset, output_labels, output_dataset);                             \
  }

CUVS_INST_IVF_PQ_TRANSFORM(float, int64_t);
CUVS_INST_IVF_PQ_TRANSFORM(half, int64_t);
CUVS_INST_IVF_PQ_TRANSFORM(int8_t, int64_t);
CUVS_INST_IVF_PQ_TRANSFORM(uint8_t, int64_t);

#undef CUVS_INST_IVF_PQ_TRANSFORM

}  // namespace cuvs::neighbors::ivf_pq

namespace cuvs::neighbors::ivf_pq::detail {

namespace {

using fp8_unsigned_t = cuvs::neighbors::ivf_pq::detail::fp_8bit<5u, false>;
using fp8_signed_t   = cuvs::neighbors::ivf_pq::detail::fp_8bit<5u, true>;

}  // namespace

#define CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_RUN(OutT, LutT)                          \
  template void cuvs::neighbors::ivf_pq::detail::compute_similarity_run<OutT, LutT>( \
    cuvs::neighbors::ivf_pq::detail::selected<OutT, LutT> s,                         \
    cuda::stream_ref stream,                                                         \
    uint32_t dim,                                                                    \
    uint32_t n_probes,                                                               \
    uint32_t pq_dim,                                                                 \
    uint32_t n_queries,                                                              \
    uint32_t queries_offset,                                                         \
    cuvs::neighbors::ivf_pq::codebook_gen codebook_kind,                             \
    uint32_t topk,                                                                   \
    uint32_t max_samples,                                                            \
    const float* cluster_centers,                                                    \
    const float* pq_centers,                                                         \
    const uint8_t* const* pq_dataset,                                                \
    const uint32_t* cluster_labels,                                                  \
    const uint32_t* _chunk_indices,                                                  \
    const float* queries,                                                            \
    const uint32_t* index_list,                                                      \
    float* query_kths,                                                               \
    const int64_t* const* inds_ptrs,                                                 \
    uint32_t* bitset_ptr,                                                            \
    int64_t bitset_len,                                                              \
    int64_t original_nbits,                                                          \
    LutT* lut_scores,                                                                \
    OutT* _out_scores,                                                               \
    uint32_t* _out_indices)

CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_RUN(float, half);
CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_RUN(half, half);
CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_RUN(float, fp8_unsigned_t);
CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_RUN(half, fp8_unsigned_t);
CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_RUN(float, fp8_signed_t);
CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_RUN(half, fp8_signed_t);
CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_RUN(float, float);

#undef CUVS_INST_IVF_PQ_COMPUTE_SIMILARITY_RUN

}  // namespace cuvs::neighbors::ivf_pq::detail

namespace cuvs::neighbors::ivf_pq {
CUVS_INST_IVF_PQ_BUILD_PRECOMPUTED(int64_t);

#undef CUVS_INST_IVF_PQ_BUILD_PRECOMPUTED

}  // namespace cuvs::neighbors::ivf_pq

namespace cuvs::neighbors::ivf_pq {

void serialize(raft::resources const& handle,
               const std::string& filename,
               const cuvs::neighbors::ivf_pq::index<int64_t>& index)
{
  cuvs::neighbors::ivf_pq::detail::serialize(handle, filename, index);
}

void serialize(raft::resources const& handle,
               std::ostream& os,
               const cuvs::neighbors::ivf_pq::index<int64_t>& index)
{
  cuvs::neighbors::ivf_pq::detail::serialize(handle, os, index);
}
}  // namespace cuvs::neighbors::ivf_pq

namespace cuvs::neighbors::ivf_pq {

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::ivf_pq::index<int64_t>* index)
{
  if (!index) { RAFT_FAIL("Invalid index pointer"); }
  *index = cuvs::neighbors::ivf_pq::detail::deserialize<int64_t>(handle, filename);
}

void deserialize(raft::resources const& handle,
                 std::istream& is,
                 cuvs::neighbors::ivf_pq::index<int64_t>* index)
{
  if (!index) { RAFT_FAIL("Invalid index pointer"); }
  *index = cuvs::neighbors::ivf_pq::detail::deserialize<int64_t>(handle, is);
}
}  // namespace cuvs::neighbors::ivf_pq
