/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <neighbors/detail/cagra/cagra_search.cuh>

namespace cuvs::neighbors::cagra {

#define CUVS_COMMA ,

#define CUVS_INST_CAGRA_SEARCH(T, IdxT, DatasetViewT, OutputIdxT)                       \
  void search(raft::resources const& handle,                                            \
              cuvs::neighbors::cagra::search_params const& params,                      \
              const cuvs::neighbors::cagra::index<T, IdxT, DatasetViewT>& index,        \
              raft::device_matrix_view<const T, int64_t, raft::row_major> queries,      \
              raft::device_matrix_view<OutputIdxT, int64_t, raft::row_major> neighbors, \
              raft::device_matrix_view<float, int64_t, raft::row_major> distances,      \
              const cuvs::neighbors::filtering::base_filter& sample_filter)             \
  {                                                                                     \
    cuvs::neighbors::cagra::search<T, IdxT, DatasetViewT, OutputIdxT>(                  \
      handle, params, index, queries, neighbors, distances, sample_filter);             \
  }

#define CUVS_INST_CAGRA_SEARCH_MULTI_PARTITION(T, IdxT, OutputIdxT)                              \
  void search(                                                                                   \
    raft::resources const& handle,                                                               \
    cuvs::neighbors::cagra::search_params const& params,                                         \
    const std::vector<const cuvs::neighbors::cagra::index<T, IdxT>*>& indices,                   \
    raft::device_matrix_view<const T, int64_t, raft::row_major> queries,                         \
    raft::device_matrix_view<uint32_t, int64_t, raft::row_major> partition_ids,                  \
    raft::device_matrix_view<OutputIdxT, int64_t, raft::row_major> neighbors,                    \
    raft::device_matrix_view<float, int64_t, raft::row_major> distances,                         \
    const std::vector<cuvs::core::bitset_view<std::uint32_t, int64_t>>& partition_bitsets)       \
  {                                                                                              \
    cuvs::neighbors::cagra::search<T, IdxT, OutputIdxT>(                                         \
      handle, params, indices, queries, partition_ids, neighbors, distances, partition_bitsets); \
  }

#define CUVS_INST_CAGRA_SEARCH_DTYPE(T)                                                            \
  CUVS_INST_CAGRA_SEARCH(                                                                          \
    T, uint32_t, cuvs::neighbors::device_padded_dataset_view<T CUVS_COMMA int64_t>, uint32_t);     \
  CUVS_INST_CAGRA_SEARCH(                                                                          \
    T, uint32_t, cuvs::neighbors::device_standard_dataset_view<T CUVS_COMMA int64_t>, uint32_t);   \
  CUVS_INST_CAGRA_SEARCH(                                                                          \
    T, uint32_t, cuvs::neighbors::device_vpq_dataset_view<half CUVS_COMMA int64_t>, uint32_t);     \
  CUVS_INST_CAGRA_SEARCH(                                                                          \
    T, uint32_t, cuvs::neighbors::device_empty_dataset_view<int64_t>, uint32_t);                   \
  CUVS_INST_CAGRA_SEARCH(                                                                          \
    T, uint32_t, cuvs::neighbors::device_padded_dataset_view<T CUVS_COMMA int64_t>, int64_t);      \
  CUVS_INST_CAGRA_SEARCH(                                                                          \
    T, uint32_t, cuvs::neighbors::device_standard_dataset_view<T CUVS_COMMA int64_t>, int64_t);    \
  CUVS_INST_CAGRA_SEARCH(                                                                          \
    T, uint32_t, cuvs::neighbors::device_vpq_dataset_view<half CUVS_COMMA int64_t>, int64_t);      \
  CUVS_INST_CAGRA_SEARCH(                                                                          \
    T, uint32_t, cuvs::neighbors::device_empty_dataset_view<int64_t>, int64_t);                    \
  template CUVS_EXPORT __attribute__((externally_visible)) void                                    \
  index<T, uint32_t, cuvs::neighbors::device_padded_dataset_view<T, int64_t>>::                    \
    compute_dataset_norms_(raft::resources const& res);                                            \
  template CUVS_EXPORT __attribute__((externally_visible)) void                                    \
  index<T, uint32_t, cuvs::neighbors::device_standard_dataset_view<T, int64_t>>::                  \
    compute_dataset_norms_(raft::resources const& res);                                            \
  template CUVS_EXPORT __attribute__((externally_visible)) void                                    \
  index<T, uint32_t, cuvs::neighbors::device_vpq_dataset_view<half, int64_t>>::                    \
    compute_dataset_norms_(raft::resources const& res);                                            \
  template CUVS_EXPORT __attribute__((externally_visible)) void                                    \
  index<T, uint32_t, cuvs::neighbors::device_bbq_dataset_view<T, int64_t>>::                       \
    compute_dataset_norms_(raft::resources const& res);                                            \
  template CUVS_EXPORT __attribute__((externally_visible)) void                                    \
  index<T, uint32_t, cuvs::neighbors::device_empty_dataset_view<int64_t>>::compute_dataset_norms_( \
    raft::resources const& res);                                                                   \
  CUVS_INST_CAGRA_SEARCH_MULTI_PARTITION(T, uint32_t, uint32_t);                                   \
  CUVS_INST_CAGRA_SEARCH_MULTI_PARTITION(T, uint32_t, int64_t)

CUVS_INST_CAGRA_SEARCH_DTYPE(float);
CUVS_INST_CAGRA_SEARCH_DTYPE(half);
CUVS_INST_CAGRA_SEARCH_DTYPE(int8_t);
CUVS_INST_CAGRA_SEARCH_DTYPE(uint8_t);

#undef CUVS_INST_CAGRA_SEARCH_DTYPE
#undef CUVS_INST_CAGRA_SEARCH_MULTI_PARTITION
#undef CUVS_INST_CAGRA_SEARCH
#undef CUVS_COMMA

namespace detail {

#define CUVS_INST_CAGRA_SEARCH_MAIN(T)                                                  \
  template CUVS_EXPORT __attribute__((externally_visible)) void                         \
  search_main<T,                                                                        \
              uint32_t,                                                                 \
              cuvs::neighbors::filtering::none_sample_filter,                           \
              uint32_t,                                                                 \
              float,                                                                    \
              cuvs::neighbors::device_padded_dataset_view<T, int64_t>>(                 \
    raft::resources const&,                                                             \
    search_params,                                                                      \
    const index<T, uint32_t, cuvs::neighbors::device_padded_dataset_view<T, int64_t>>&, \
    raft::device_matrix_view<const T, int64_t, raft::row_major>,                        \
    raft::device_matrix_view<uint32_t, int64_t, raft::row_major>,                       \
    raft::device_matrix_view<float, int64_t, raft::row_major>,                          \
    cuvs::neighbors::filtering::none_sample_filter);                                    \
  template CUVS_EXPORT __attribute__((externally_visible)) void                         \
  search_main<T,                                                                        \
              uint32_t,                                                                 \
              cuvs::neighbors::filtering::none_sample_filter,                           \
              uint32_t,                                                                 \
              float,                                                                    \
              cuvs::neighbors::device_vpq_dataset_view<half, int64_t>>(                 \
    raft::resources const&,                                                             \
    search_params,                                                                      \
    const index<T, uint32_t, cuvs::neighbors::device_vpq_dataset_view<half, int64_t>>&, \
    raft::device_matrix_view<const T, int64_t, raft::row_major>,                        \
    raft::device_matrix_view<uint32_t, int64_t, raft::row_major>,                       \
    raft::device_matrix_view<float, int64_t, raft::row_major>,                          \
    cuvs::neighbors::filtering::none_sample_filter)

CUVS_INST_CAGRA_SEARCH_MAIN(float);
CUVS_INST_CAGRA_SEARCH_MAIN(half);
CUVS_INST_CAGRA_SEARCH_MAIN(int8_t);
CUVS_INST_CAGRA_SEARCH_MAIN(uint8_t);

#undef CUVS_INST_CAGRA_SEARCH_MAIN

}  // namespace detail

}  // namespace cuvs::neighbors::cagra
