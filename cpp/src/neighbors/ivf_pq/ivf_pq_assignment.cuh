/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/cluster/assignment.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resources.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cuvs::neighbors::ivf_pq::detail {

/**
 * Builds the regular ivf_flat index the IVF assignment searches: one vector per centroid, whose
 * source id is the centroid's row number. The lists are formed by balanced k-means over the
 * centroids themselves (all of them, not a subsample).
 */
inline auto build_assignment_index(
  raft::resources const& res,
  const cuvs::cluster::ivf_assignment_params& params,
  raft::device_matrix_view<const float, int64_t, raft::row_major> centroids,
  cuvs::distance::DistanceType metric) -> cuvs::neighbors::ivf_flat::index<float, int64_t>
{
  const int64_t n = centroids.extent(0);
  RAFT_EXPECTS(n > 0, "there are no centroids to build the IVF assignment index from");
  RAFT_EXPECTS(centroids.extent(1) % 4 == 0, "the IVF assignment needs a dimension divisible by 4");
  cuvs::neighbors::ivf_flat::index_params ip;
  ip.n_lists                  = params.n_lists != 0
                                  ? params.n_lists
                                  : static_cast<uint32_t>(std::max<int64_t>(
                     1, static_cast<int64_t>(std::llround(std::sqrt(static_cast<double>(n))))));
  ip.n_lists                  = static_cast<uint32_t>(std::min<int64_t>(ip.n_lists, n));
  ip.kmeans_n_iters           = params.kmeans_n_iters;
  ip.kmeans_trainset_fraction = 1.0;
  ip.metric                   = metric;
  ip.add_data_on_build        = true;
  return cuvs::neighbors::ivf_flat::build(res, ip, centroids);
}

/** Checks that a prebuilt assignment index has the shape and metric of the centroids. */
inline void check_assignment_index(const cuvs::neighbors::ivf_flat::index<float, int64_t>& index,
                                   int64_t n_centroids,
                                   int64_t dim,
                                   cuvs::distance::DistanceType metric)
{
  RAFT_EXPECTS(index.size() == n_centroids,
               "The IVF assignment index holds %ld centroids, expected %ld",
               static_cast<long>(index.size()),
               static_cast<long>(n_centroids));
  RAFT_EXPECTS(static_cast<int64_t>(index.dim()) == dim,
               "The IVF assignment index has dimension %ld, expected %ld",
               static_cast<long>(index.dim()),
               static_cast<long>(dim));
  RAFT_EXPECTS(index.metric() == metric, "The IVF assignment index was built for another metric");
}

}  // namespace cuvs::neighbors::ivf_pq::detail
