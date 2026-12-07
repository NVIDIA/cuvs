/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "ivf_assign.hpp"

#include <cuvs/cluster/assignment.hpp>

#include <raft/core/error.hpp>

#include <atomic>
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
  /**
   * Address of the cluster centers of the ivf-pq index this assignment index is known to match, or
   * null if none is known yet. Set when the index is built from an ivf-pq index, or by the first
   * `transform` that verified the centroids; later calls with the same ivf-pq index skip the check.
   */
  mutable std::atomic<const void*> validated_source{nullptr};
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
 * The index a call should use: the caller's prebuilt one, validated, or null if there is none.
 *
 * The prebuilt index must come from exactly the centroids the call assigns to (same values, same
 * order), because its labels are row numbers of the matrix it was built from. Count, dimension and
 * metric are checked on every call. The values are checked once per `source` (the address of the
 * ivf-pq index's cluster centers): `get_centroids` is called, and the centroids hashed, only the
 * first time this index meets a source it has not already been verified against.
 *
 * @param source identity of the centroids' owner, or null to always verify the values
 * @param get_centroids returns the centroids as a device matrix view; called only when needed
 */
template <typename GetCentroids>
inline auto prebuilt_ivf_index(raft::resources const& res,
                               const ivf_assignment_params& params,
                               const void* source,
                               uint32_t n_centroids,
                               uint32_t dim,
                               cuvs::distance::DistanceType metric,
                               GetCentroids&& get_centroids)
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
  if (source != nullptr && impl.validated_source.load(std::memory_order_acquire) == source) {
    return &impl.idx;
  }
  RAFT_EXPECTS(impl.idx.fingerprint == kmeans::detail::ivf_assign::fingerprint(res, get_centroids()),
               "The IVF assignment index was built from different centroids than the ones being "
               "assigned to (same shape, different values or order)");
  if (source != nullptr) { impl.validated_source.store(source, std::memory_order_release); }
  return &impl.idx;
}

}  // namespace detail
}  // namespace cuvs::cluster
