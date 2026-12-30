/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <neighbors/iface/iface.hpp>

namespace cuvs::neighbors {

namespace {

template <typename T>
using dev_const_acc_t =
  raft::host_device_accessor<cuda::std::default_accessor<const T>, raft::memory_type::device>;
template <typename T>
using host_const_acc_t =
  raft::host_device_accessor<cuda::std::default_accessor<const T>, raft::memory_type::host>;

}  // namespace

#define CUVS_INST_IFACE_CAGRA(DataT, IdxT)                                                         \
  template void build(                                                                             \
    const raft::resources& handle,                                                                 \
    cuvs::neighbors::iface<cagra::device_padded_index<DataT, IdxT>, DataT, IdxT>& interface,       \
    const cuvs::neighbors::index_params* index_params,                                             \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, dev_const_acc_t<DataT>>           \
      index_dataset);                                                                              \
  template void build(                                                                             \
    const raft::resources& handle,                                                                 \
    cuvs::neighbors::iface<cagra::device_padded_index<DataT, IdxT>, DataT, IdxT>& interface,       \
    const cuvs::neighbors::index_params* index_params,                                             \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, host_const_acc_t<DataT>>          \
      index_dataset);                                                                              \
  template void build(                                                                             \
    const raft::resources& handle,                                                                 \
    cuvs::neighbors::iface<cagra::device_standard_index<DataT, IdxT>, DataT, IdxT>& interface,     \
    const cuvs::neighbors::index_params* index_params,                                             \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, dev_const_acc_t<DataT>>           \
      index_dataset);                                                                              \
  template void build(                                                                             \
    const raft::resources& handle,                                                                 \
    cuvs::neighbors::iface<cagra::device_standard_index<DataT, IdxT>, DataT, IdxT>& interface,     \
    const cuvs::neighbors::index_params* index_params,                                             \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, host_const_acc_t<DataT>>          \
      index_dataset);                                                                              \
  template void extend(                                                                            \
    const raft::resources& handle,                                                                 \
    cuvs::neighbors::iface<cagra::device_padded_index<DataT, IdxT>, DataT, IdxT>& interface,       \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, dev_const_acc_t<DataT>>           \
      new_vectors,                                                                                 \
    std::optional<                                                                                 \
      raft::                                                                                       \
        mdspan<const IdxT, vector_extent<int64_t>, layout_c_contiguous, dev_const_acc_t<IdxT>>>    \
      new_indices);                                                                                \
  template void extend(                                                                            \
    const raft::resources& handle,                                                                 \
    cuvs::neighbors::iface<cagra::device_padded_index<DataT, IdxT>, DataT, IdxT>& interface,       \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, host_const_acc_t<DataT>>          \
      new_vectors,                                                                                 \
    std::optional<                                                                                 \
      raft::                                                                                       \
        mdspan<const IdxT, vector_extent<int64_t>, layout_c_contiguous, host_const_acc_t<IdxT>>>   \
      new_indices);                                                                                \
  template void extend(                                                                            \
    const raft::resources& handle,                                                                 \
    cuvs::neighbors::iface<cagra::device_standard_index<DataT, IdxT>, DataT, IdxT>& interface,     \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, dev_const_acc_t<DataT>>           \
      new_vectors,                                                                                 \
    std::optional<                                                                                 \
      raft::                                                                                       \
        mdspan<const IdxT, vector_extent<int64_t>, layout_c_contiguous, dev_const_acc_t<IdxT>>>    \
      new_indices);                                                                                \
  template void extend(                                                                            \
    const raft::resources& handle,                                                                 \
    cuvs::neighbors::iface<cagra::device_standard_index<DataT, IdxT>, DataT, IdxT>& interface,     \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, host_const_acc_t<DataT>>          \
      new_vectors,                                                                                 \
    std::optional<                                                                                 \
      raft::                                                                                       \
        mdspan<const IdxT, vector_extent<int64_t>, layout_c_contiguous, host_const_acc_t<IdxT>>>   \
      new_indices);                                                                                \
  template void search(                                                                            \
    const raft::resources& handle,                                                                 \
    const cuvs::neighbors::iface<cagra::device_padded_index<DataT, IdxT>, DataT, IdxT>& interface, \
    const cuvs::neighbors::search_params* search_params,                                           \
    raft::device_matrix_view<const DataT, int64_t, row_major> queries,                             \
    raft::device_matrix_view<int64_t, int64_t, row_major> neighbors,                               \
    raft::device_matrix_view<float, int64_t, row_major> distances);                                \
  template void search(                                                                            \
    const raft::resources& handle,                                                                 \
    const cuvs::neighbors::iface<cagra::device_padded_index<DataT, IdxT>, DataT, IdxT>& interface, \
    const cuvs::neighbors::search_params* search_params,                                           \
    raft::host_matrix_view<const DataT, int64_t, row_major> h_queries,                             \
    raft::device_matrix_view<int64_t, int64_t, row_major> d_neighbors,                             \
    raft::device_matrix_view<float, int64_t, row_major> d_distances);                              \
  template void search(                                                                            \
    const raft::resources& handle,                                                                 \
    const cuvs::neighbors::iface<cagra::device_padded_index<DataT, IdxT>, DataT, IdxT>& interface, \
    const cuvs::neighbors::search_params* search_params,                                           \
    raft::device_matrix_view<const DataT, int64_t, row_major> queries,                             \
    raft::device_matrix_view<uint32_t, int64_t, row_major> neighbors,                              \
    raft::device_matrix_view<float, int64_t, row_major> distances);                                \
  template void search(                                                                            \
    const raft::resources& handle,                                                                 \
    const cuvs::neighbors::iface<cagra::device_padded_index<DataT, IdxT>, DataT, IdxT>& interface, \
    const cuvs::neighbors::search_params* search_params,                                           \
    raft::host_matrix_view<const DataT, int64_t, row_major> h_queries,                             \
    raft::device_matrix_view<uint32_t, int64_t, row_major> d_neighbors,                            \
    raft::device_matrix_view<float, int64_t, row_major> d_distances);                              \
  template void search(                                                                            \
    const raft::resources& handle,                                                                 \
    const cuvs::neighbors::iface<cagra::device_standard_index<DataT, IdxT>, DataT, IdxT>&          \
      interface,                                                                                   \
    const cuvs::neighbors::search_params* search_params,                                           \
    raft::device_matrix_view<const DataT, int64_t, row_major> queries,                             \
    raft::device_matrix_view<int64_t, int64_t, row_major> neighbors,                               \
    raft::device_matrix_view<float, int64_t, row_major> distances);                                \
  template void search(                                                                            \
    const raft::resources& handle,                                                                 \
    const cuvs::neighbors::iface<cagra::device_standard_index<DataT, IdxT>, DataT, IdxT>&          \
      interface,                                                                                   \
    const cuvs::neighbors::search_params* search_params,                                           \
    raft::host_matrix_view<const DataT, int64_t, row_major> h_queries,                             \
    raft::device_matrix_view<int64_t, int64_t, row_major> d_neighbors,                             \
    raft::device_matrix_view<float, int64_t, row_major> d_distances);                              \
  template void search(                                                                            \
    const raft::resources& handle,                                                                 \
    const cuvs::neighbors::iface<cagra::device_standard_index<DataT, IdxT>, DataT, IdxT>&          \
      interface,                                                                                   \
    const cuvs::neighbors::search_params* search_params,                                           \
    raft::device_matrix_view<const DataT, int64_t, row_major> queries,                             \
    raft::device_matrix_view<uint32_t, int64_t, row_major> neighbors,                              \
    raft::device_matrix_view<float, int64_t, row_major> distances);                                \
  template void search(                                                                            \
    const raft::resources& handle,                                                                 \
    const cuvs::neighbors::iface<cagra::device_standard_index<DataT, IdxT>, DataT, IdxT>&          \
      interface,                                                                                   \
    const cuvs::neighbors::search_params* search_params,                                           \
    raft::host_matrix_view<const DataT, int64_t, row_major> h_queries,                             \
    raft::device_matrix_view<uint32_t, int64_t, row_major> d_neighbors,                            \
    raft::device_matrix_view<float, int64_t, row_major> d_distances);                              \
  template void serialize(                                                                         \
    const raft::resources& handle,                                                                 \
    const cuvs::neighbors::iface<cagra::device_padded_index<DataT, IdxT>, DataT, IdxT>& interface, \
    std::ostream& os);                                                                             \
  template void serialize(                                                                         \
    const raft::resources& handle,                                                                 \
    const cuvs::neighbors::iface<cagra::device_standard_index<DataT, IdxT>, DataT, IdxT>&          \
      interface,                                                                                   \
    std::ostream& os);                                                                             \
  template void deserialize(                                                                       \
    const raft::resources& handle,                                                                 \
    cuvs::neighbors::iface<cagra::device_padded_index<DataT, IdxT>, DataT, IdxT>& interface,       \
    std::istream& is);                                                                             \
  template void deserialize(                                                                       \
    const raft::resources& handle,                                                                 \
    cuvs::neighbors::iface<cagra::device_standard_index<DataT, IdxT>, DataT, IdxT>& interface,     \
    std::istream& is);                                                                             \
  template void deserialize(                                                                       \
    const raft::resources& handle,                                                                 \
    cuvs::neighbors::iface<cagra::device_padded_index<DataT, IdxT>, DataT, IdxT>& interface,       \
    const std::string& filename);                                                                  \
  template void deserialize(                                                                       \
    const raft::resources& handle,                                                                 \
    cuvs::neighbors::iface<cagra::device_standard_index<DataT, IdxT>, DataT, IdxT>& interface,     \
    const std::string& filename)

CUVS_INST_IFACE_CAGRA(float, uint32_t);
CUVS_INST_IFACE_CAGRA(half, uint32_t);
CUVS_INST_IFACE_CAGRA(int8_t, uint32_t);
CUVS_INST_IFACE_CAGRA(uint8_t, uint32_t);

#undef CUVS_INST_IFACE_CAGRA

}  // namespace cuvs::neighbors

namespace cuvs::neighbors {

namespace {

template <typename T>
using dev_const_acc_t =
  raft::host_device_accessor<cuda::std::default_accessor<const T>, raft::memory_type::device>;
template <typename T>
using host_const_acc_t =
  raft::host_device_accessor<cuda::std::default_accessor<const T>, raft::memory_type::host>;

}  // namespace

#define CUVS_INST_IFACE_FLAT(DataT, IdxT)                                                        \
  template void build(                                                                           \
    const raft::resources& handle,                                                               \
    cuvs::neighbors::iface<ivf_flat::index<DataT, IdxT>, DataT, IdxT>& interface,                \
    const cuvs::neighbors::index_params* index_params,                                           \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, dev_const_acc_t<DataT>>         \
      index_dataset);                                                                            \
  template void build(                                                                           \
    const raft::resources& handle,                                                               \
    cuvs::neighbors::iface<ivf_flat::index<DataT, IdxT>, DataT, IdxT>& interface,                \
    const cuvs::neighbors::index_params* index_params,                                           \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, host_const_acc_t<DataT>>        \
      index_dataset);                                                                            \
  template void extend(                                                                          \
    const raft::resources& handle,                                                               \
    cuvs::neighbors::iface<ivf_flat::index<DataT, IdxT>, DataT, IdxT>& interface,                \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, dev_const_acc_t<DataT>>         \
      new_vectors,                                                                               \
    std::optional<                                                                               \
      raft::                                                                                     \
        mdspan<const IdxT, vector_extent<int64_t>, layout_c_contiguous, dev_const_acc_t<IdxT>>>  \
      new_indices);                                                                              \
  template void extend(                                                                          \
    const raft::resources& handle,                                                               \
    cuvs::neighbors::iface<ivf_flat::index<DataT, IdxT>, DataT, IdxT>& interface,                \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, host_const_acc_t<DataT>>        \
      new_vectors,                                                                               \
    std::optional<                                                                               \
      raft::                                                                                     \
        mdspan<const IdxT, vector_extent<int64_t>, layout_c_contiguous, host_const_acc_t<IdxT>>> \
      new_indices);                                                                              \
  template void search(                                                                          \
    const raft::resources& handle,                                                               \
    const cuvs::neighbors::iface<ivf_flat::index<DataT, IdxT>, DataT, IdxT>& interface,          \
    const cuvs::neighbors::search_params* search_params,                                         \
    raft::device_matrix_view<const DataT, int64_t, row_major> queries,                           \
    raft::device_matrix_view<IdxT, int64_t, row_major> neighbors,                                \
    raft::device_matrix_view<float, int64_t, row_major> distances);                              \
  template void search(                                                                          \
    const raft::resources& handle,                                                               \
    const cuvs::neighbors::iface<ivf_flat::index<DataT, IdxT>, DataT, IdxT>& interface,          \
    const cuvs::neighbors::search_params* search_params,                                         \
    raft::host_matrix_view<const DataT, int64_t, row_major> h_queries,                           \
    raft::device_matrix_view<IdxT, int64_t, row_major> d_neighbors,                              \
    raft::device_matrix_view<float, int64_t, row_major> d_distances);                            \
  template void serialize(                                                                       \
    const raft::resources& handle,                                                               \
    const cuvs::neighbors::iface<ivf_flat::index<DataT, IdxT>, DataT, IdxT>& interface,          \
    std::ostream& os);                                                                           \
  template void deserialize(                                                                     \
    const raft::resources& handle,                                                               \
    cuvs::neighbors::iface<ivf_flat::index<DataT, IdxT>, DataT, IdxT>& interface,                \
    std::istream& is);                                                                           \
  template void deserialize(                                                                     \
    const raft::resources& handle,                                                               \
    cuvs::neighbors::iface<ivf_flat::index<DataT, IdxT>, DataT, IdxT>& interface,                \
    const std::string& filename)

CUVS_INST_IFACE_FLAT(float, int64_t);
CUVS_INST_IFACE_FLAT(half, int64_t);
CUVS_INST_IFACE_FLAT(int8_t, int64_t);
CUVS_INST_IFACE_FLAT(uint8_t, int64_t);

#undef CUVS_INST_IFACE_FLAT

}  // namespace cuvs::neighbors

namespace cuvs::neighbors {

namespace {

template <typename T>
using dev_const_acc_t =
  raft::host_device_accessor<cuda::std::default_accessor<const T>, raft::memory_type::device>;
template <typename T>
using host_const_acc_t =
  raft::host_device_accessor<cuda::std::default_accessor<const T>, raft::memory_type::host>;

}  // namespace

#define CUVS_INST_IFACE_PQ(DataT, IdxT)                                                           \
  template void build(                                                                            \
    const raft::resources& handle,                                                                \
    cuvs::neighbors::iface<ivf_pq::index<IdxT>, DataT, IdxT>& interface,                          \
    const cuvs::neighbors::index_params* index_params,                                            \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, dev_const_acc_t<DataT>>          \
      index_dataset);                                                                             \
  template void build(                                                                            \
    const raft::resources& handle,                                                                \
    cuvs::neighbors::iface<ivf_pq::index<IdxT>, DataT, IdxT>& interface,                          \
    const cuvs::neighbors::index_params* index_params,                                            \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, host_const_acc_t<DataT>>         \
      index_dataset);                                                                             \
  template void extend(                                                                           \
    const raft::resources& handle,                                                                \
    cuvs::neighbors::iface<ivf_pq::index<IdxT>, DataT, IdxT>& interface,                          \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, dev_const_acc_t<DataT>>          \
      new_vectors,                                                                                \
    std::optional<                                                                                \
      raft::                                                                                      \
        mdspan<const IdxT, vector_extent<int64_t>, layout_c_contiguous, dev_const_acc_t<IdxT>>>   \
      new_indices);                                                                               \
  template void extend(                                                                           \
    const raft::resources& handle,                                                                \
    cuvs::neighbors::iface<ivf_pq::index<IdxT>, DataT, IdxT>& interface,                          \
    raft::mdspan<const DataT, matrix_extent<int64_t>, row_major, host_const_acc_t<DataT>>         \
      new_vectors,                                                                                \
    std::optional<                                                                                \
      raft::                                                                                      \
        mdspan<const IdxT, vector_extent<int64_t>, layout_c_contiguous, host_const_acc_t<IdxT>>>  \
      new_indices);                                                                               \
  template void search(const raft::resources& handle,                                             \
                       const cuvs::neighbors::iface<ivf_pq::index<IdxT>, DataT, IdxT>& interface, \
                       const cuvs::neighbors::search_params* search_params,                       \
                       raft::device_matrix_view<const DataT, int64_t, row_major> queries,         \
                       raft::device_matrix_view<IdxT, int64_t, row_major> neighbors,              \
                       raft::device_matrix_view<float, int64_t, row_major> distances);            \
  template void search(const raft::resources& handle,                                             \
                       const cuvs::neighbors::iface<ivf_pq::index<IdxT>, DataT, IdxT>& interface, \
                       const cuvs::neighbors::search_params* search_params,                       \
                       raft::host_matrix_view<const DataT, int64_t, row_major> h_queries,         \
                       raft::device_matrix_view<IdxT, int64_t, row_major> d_neighbors,            \
                       raft::device_matrix_view<float, int64_t, row_major> d_distances);          \
  template void serialize(                                                                        \
    const raft::resources& handle,                                                                \
    const cuvs::neighbors::iface<ivf_pq::index<IdxT>, DataT, IdxT>& interface,                    \
    std::ostream& os);                                                                            \
  template void deserialize(const raft::resources& handle,                                        \
                            cuvs::neighbors::iface<ivf_pq::index<IdxT>, DataT, IdxT>& interface,  \
                            std::istream& is);                                                    \
  template void deserialize(const raft::resources& handle,                                        \
                            cuvs::neighbors::iface<ivf_pq::index<IdxT>, DataT, IdxT>& interface,  \
                            const std::string& filename)

CUVS_INST_IFACE_PQ(float, int64_t);
CUVS_INST_IFACE_PQ(half, int64_t);
CUVS_INST_IFACE_PQ(int8_t, int64_t);
CUVS_INST_IFACE_PQ(uint8_t, int64_t);

#undef CUVS_INST_IFACE_PQ

}  // namespace cuvs::neighbors
