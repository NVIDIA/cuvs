/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/cuda_fp16.hpp>

#include <cuvs/neighbors/cagra.hpp>
#include <neighbors/detail/cagra/cagra_merge.cuh>

namespace {

template <typename T>
using inst_device_padded_view_t = cuvs::neighbors::device_padded_dataset_view<T, int64_t>;
template <typename T>
using inst_device_padded_t = cuvs::neighbors::device_padded_dataset<T, int64_t>;
template <typename T>
using inst_device_standard_view_t = cuvs::neighbors::device_standard_dataset_view<T, int64_t>;
template <typename T>
using inst_device_standard_t = cuvs::neighbors::device_standard_dataset<T, int64_t>;

}  // namespace

namespace cuvs::neighbors::cagra {

#define CUVS_INST_CAGRA_MERGE(DataT, IdxT, DatasetViewT)                     \
  auto merge(raft::resources const& res,                                     \
             const index_params& params,                                     \
             std::vector<index<DataT, IdxT, DatasetViewT>*>& indices,        \
             DatasetViewT merged_dataset,                                    \
             const cuvs::neighbors::cagra::merge_params& merge_params)       \
    -> index<DataT, IdxT, DatasetViewT>                                      \
  {                                                                          \
    return cuvs::neighbors::cagra::detail::merge<DataT, IdxT, DatasetViewT>( \
      res, params, indices, merged_dataset, merge_params);                   \
  }

#define CUVS_INST_CAGRA_MERGE_DTYPE(DataT, IdxT)                                  \
  extern template void                                                            \
  index<DataT, IdxT, inst_device_padded_view_t<DataT>>::compute_dataset_norms_(   \
    raft::resources const&);                                                      \
  extern template void                                                            \
  index<DataT, IdxT, inst_device_standard_view_t<DataT>>::compute_dataset_norms_( \
    raft::resources const&);                                                      \
  CUVS_INST_CAGRA_MERGE(DataT, IdxT, inst_device_padded_view_t<DataT>)            \
  CUVS_INST_CAGRA_MERGE(DataT, IdxT, inst_device_standard_view_t<DataT>)

CUVS_INST_CAGRA_MERGE_DTYPE(float, uint32_t);
CUVS_INST_CAGRA_MERGE_DTYPE(half, uint32_t);
CUVS_INST_CAGRA_MERGE_DTYPE(int8_t, uint32_t);
CUVS_INST_CAGRA_MERGE_DTYPE(uint8_t, uint32_t);

#undef CUVS_INST_CAGRA_MERGE_DTYPE
#undef CUVS_INST_CAGRA_MERGE

}  // namespace cuvs::neighbors::cagra

namespace cuvs::neighbors {

#define CUVS_INST_CONCATENATE_DATASETS(DataT)                                                   \
  template CUVS_EXPORT std::unique_ptr<inst_device_padded_t<DataT>> cuvs::neighbors::           \
    concatenate_datasets<DataT, inst_device_padded_t<DataT>, inst_device_padded_view_t<DataT>>( \
      raft::resources const& handle,                                                            \
      std::vector<inst_device_padded_view_t<DataT>> const& datasets,                            \
      cuvs::neighbors::filtering::base_filter const& row_filter);                               \
  template CUVS_EXPORT std::unique_ptr<inst_device_standard_t<DataT>>                           \
  cuvs::neighbors::concatenate_datasets<DataT,                                                  \
                                        inst_device_standard_t<DataT>,                          \
                                        inst_device_standard_view_t<DataT>>(                    \
    raft::resources const& handle,                                                              \
    std::vector<inst_device_standard_view_t<DataT>> const& datasets,                            \
    cuvs::neighbors::filtering::base_filter const& row_filter)

CUVS_INST_CONCATENATE_DATASETS(float);
CUVS_INST_CONCATENATE_DATASETS(half);
CUVS_INST_CONCATENATE_DATASETS(int8_t);
CUVS_INST_CONCATENATE_DATASETS(uint8_t);

#undef CUVS_INST_CONCATENATE_DATASETS

}  // namespace cuvs::neighbors
