/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "ivf_assign.hpp"

#include <cuvs/cluster/assignment.hpp>

#include <raft/core/error.hpp>

#include <memory>
#include <utility>

namespace cuvs::cluster {

struct ivf_assignment_index::impl {
  impl(kmeans::detail::ivf_assign::index&& i, cuvs::distance::DistanceType m)
    : idx(std::move(i)), metric(m)
  {
  }
  kmeans::detail::ivf_assign::index idx;
  cuvs::distance::DistanceType metric;
};

/** Library-internal access to the opaque index (the public class keeps its hooks private). */
struct ivf_assignment_index_access {
  static auto make(std::unique_ptr<ivf_assignment_index::impl> i) -> ivf_assignment_index
  {
    return ivf_assignment_index(std::move(i));
  }
  static auto get(const ivf_assignment_index& index) -> const ivf_assignment_index::impl&
  {
    return *index.impl_;
  }
};

namespace detail {

/**
 * The index a call should use: the caller's prebuilt one, or null if there is none.
 *
 * A prebuilt index must come from exactly the centroids the call assigns to (same values, same
 * order), because its labels are row numbers of the matrix it was built from. That is the caller's
 * responsibility; only the count, dimension and metric are checked here, on every call. A caller
 * that wants to check the values can compare against `impl.idx.fingerprint` once, out of band.
 */
inline auto prebuilt_ivf_index(const ivf_assignment_params& params,
                               uint32_t n_centroids,
                               uint32_t dim,
                               cuvs::distance::DistanceType metric)
  -> const kmeans::detail::ivf_assign::index*
{
  if (params.index == nullptr) { return nullptr; }
  const auto& impl = ivf_assignment_index_access::get(*params.index);
  RAFT_EXPECTS(impl.idx.n_centroids == n_centroids,
               "The IVF assignment index was built from %u centroids, expected %u",
               impl.idx.n_centroids,
               n_centroids);
  RAFT_EXPECTS(impl.idx.dim == dim,
               "The IVF assignment index has dimension %u, expected %u",
               impl.idx.dim,
               dim);
  RAFT_EXPECTS(impl.metric == metric, "The IVF assignment index was built for another metric");
  return &impl.idx;
}

}  // namespace detail
}  // namespace cuvs::cluster
