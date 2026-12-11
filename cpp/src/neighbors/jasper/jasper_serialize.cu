/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../detail/jasper/jasper_serialize.cuh"

#include <cuvs/neighbors/jasper.hpp>

namespace cuvs::neighbors::jasper {

void serialize(raft::resources const& res, std::ostream& os, const index<half, uint32_t>& idx)
{
  detail::serialize(res, os, idx);
}

void serialize(raft::resources const& res,
               const std::string& filename,
               const index<half, uint32_t>& idx)
{
  detail::serialize(res, filename, idx);
}

void deserialize(raft::resources const& res, std::istream& is, index<half, uint32_t>* idx)
{
  RAFT_EXPECTS(idx != nullptr, "Jasper deserialize: idx must not be null");
  detail::deserialize(res, is, *idx);
}

void deserialize(raft::resources const& res,
                 const std::string& filename,
                 index<half, uint32_t>* idx)
{
  RAFT_EXPECTS(idx != nullptr, "Jasper deserialize: idx must not be null");
  detail::deserialize(res, filename, *idx);
}

}  // namespace cuvs::neighbors::jasper
