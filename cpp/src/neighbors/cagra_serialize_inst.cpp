/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/cuda_fp16.hpp>

#include <neighbors/cagra_serialize.cuh>

namespace cuvs::neighbors::cagra {

#define CUVS_INST_CAGRA_SERIALIZE_DTYPE(DataT)                                            \
  extern template void                                                                    \
  index<DataT, uint32_t, cuvs::neighbors::device_padded_dataset_view<DataT, int64_t>>::   \
    compute_dataset_norms_(raft::resources const&);                                       \
  extern template void                                                                    \
  index<DataT, uint32_t, cuvs::neighbors::device_standard_dataset_view<DataT, int64_t>>:: \
    compute_dataset_norms_(raft::resources const&);                                       \
  extern template void                                                                    \
  index<DataT, uint32_t, cuvs::neighbors::device_vpq_dataset_view<half, int64_t>>::       \
    compute_dataset_norms_(raft::resources const&);                                       \
  CUVS_INST_CAGRA_SERIALIZE(DataT)

CUVS_INST_CAGRA_SERIALIZE_DTYPE(float);
CUVS_INST_CAGRA_SERIALIZE_DTYPE(half);
CUVS_INST_CAGRA_SERIALIZE_DTYPE(int8_t);
CUVS_INST_CAGRA_SERIALIZE_DTYPE(uint8_t);

#undef CUVS_INST_CAGRA_SERIALIZE_DTYPE

}  // namespace cuvs::neighbors::cagra
