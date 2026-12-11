/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../detail/directional/directional_serialize.cuh"

#include <cuvs/neighbors/directional.hpp>

namespace cuvs::neighbors::experimental::directional {

#define CUVS_INST_DIRECTIONAL_SERIALIZE(T)                                                    \
  void serialize(raft::resources const& res, std::ostream& os, const index<T, uint32_t>& idx) \
  {                                                                                           \
    detail::serialize<T>(res, os, idx);                                                       \
  }                                                                                           \
  void serialize(                                                                             \
    raft::resources const& res, const std::string& filename, const index<T, uint32_t>& idx)   \
  {                                                                                           \
    detail::serialize<T>(res, filename, idx);                                                 \
  }                                                                                           \
  void deserialize(raft::resources const& res,                                                \
                   std::istream& is,                                                          \
                   index<T, uint32_t>* idx,                                                   \
                   raft::memory_type memory_type)                                             \
  {                                                                                           \
    RAFT_EXPECTS(idx != nullptr, "directional::deserialize: idx must not be null");           \
    detail::deserialize<T>(res, is, *idx, memory_type);                                       \
  }                                                                                           \
  void deserialize(raft::resources const& res,                                                \
                   const std::string& filename,                                               \
                   index<T, uint32_t>* idx,                                                   \
                   raft::memory_type memory_type)                                             \
  {                                                                                           \
    RAFT_EXPECTS(idx != nullptr, "directional::deserialize: idx must not be null");           \
    detail::deserialize<T>(res, filename, *idx, memory_type);                                 \
  }

CUVS_INST_DIRECTIONAL_SERIALIZE(float)
CUVS_INST_DIRECTIONAL_SERIALIZE(half)

#undef CUVS_INST_DIRECTIONAL_SERIALIZE

}  // namespace cuvs::neighbors::experimental::directional
