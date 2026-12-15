/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../ivf_flat/detail/ivf_flat_assign.hpp"

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resources.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <variant>

namespace cuvs::neighbors::ivf_pq::detail {

inline cuvs::distance::DistanceType coarse_clustering_metric(
  cuvs::distance::DistanceType metric) noexcept
{
  return metric == cuvs::distance::DistanceType::InnerProduct
           ? cuvs::distance::DistanceType::L2Expanded
           : metric;
}

/**
 * The approximate-assignment setting of an index and the IVF-Flat index over its cluster centers
 * that the assignment searches. The IVF-Flat index is derived from the centers, so it is built on
 * first use and is not serialized.
 */
struct assignment_state {
  explicit assignment_state(const ivf_assignment_params& params_) : params(params_) {}

  const ivf_assignment_params params;
  std::mutex mutex;
  std::optional<cuvs::neighbors::ivf_flat::index<float, int64_t>> centers_index;
};

/** Access to the private assignment state of an `ivf_pq::index`. */
struct assignment_access {
  template <typename IdxT>
  static auto get(const index<IdxT>& idx) -> const std::shared_ptr<assignment_state>&
  {
    return idx.assignment_;
  }

  /**
   * Gives `target` the assignment state of `source`. The state is shared, which is sound for an
   * index with the same cluster centers, since the index over the centers is never changed.
   */
  template <typename IdxT>
  static void share(index<IdxT>& target, const index<IdxT>& source)
  {
    target.assignment_ = source.assignment_;
  }

  template <typename IdxT>
  static void set(index<IdxT>& idx,
                  const std::optional<std::variant<ivf_assignment_params>>& params)
  {
    idx.assignment_ =
      params
        ? std::visit(
            [](const ivf_assignment_params& p) { return std::make_shared<assignment_state>(p); },
            *params)
        : std::shared_ptr<assignment_state>();
  }
};

/**
 * Throws if the assignment cannot serve an index of this dimension and metric. `metric` is the
 * metric the centers are assigned by (the coarse clustering metric, not the index's own).
 */
inline void check_assignment_supported(uint32_t dim, cuvs::distance::DistanceType metric)
{
  RAFT_EXPECTS(
    dim % 4 == 0, "The approximate assignment needs a dimension divisible by 4, got %u", dim);
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Expanded ||
                 metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                 metric == cuvs::distance::DistanceType::CosineExpanded,
               "The approximate assignment does not support this metric");
}

/**
 * Builds the regular ivf_flat index the assignment searches: one vector per cluster center, whose
 * source id is the center's row number. The lists are formed by balanced k-means over the centers
 * themselves (all of them, not a subsample).
 */
inline auto build_centers_index(
  raft::resources const& res,
  const ivf_assignment_params& params,
  raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
  cuvs::distance::DistanceType metric) -> cuvs::neighbors::ivf_flat::index<float, int64_t>
{
  const int64_t n = centers.extent(0);
  RAFT_EXPECTS(n > 0, "there are no cluster centers to build the assignment index from");
  check_assignment_supported(static_cast<uint32_t>(centers.extent(1)), metric);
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
  return cuvs::neighbors::ivf_flat::build(res, ip, centers);
}

/**
 * The IVF-Flat index the assignment of `idx` searches, or null if `idx` has no assignment setting.
 * The first call builds it from `centers` (the dense [n_lists, dim] cluster centers, which `idx`
 * does not store without padding); concurrent first calls build it once. The index lives as long as
 * `idx` and is not changed afterwards, so the pointer stays valid across calls.
 */
template <typename IdxT>
auto get_centers_index(raft::resources const& res,
                       const index<IdxT>& idx,
                       raft::device_matrix_view<const float, int64_t, raft::row_major> centers,
                       cuvs::distance::DistanceType coarse_metric)
  -> const cuvs::neighbors::ivf_flat::index<float, int64_t>*
{
  const auto& state = assignment_access::get(idx);
  if (!state) { return nullptr; }
  std::lock_guard<std::mutex> lock(state->mutex);
  if (!state->centers_index) {
    state->centers_index.emplace(build_centers_index(res, state->params, centers, coarse_metric));
  }
  return &*state->centers_index;
}

}  // namespace cuvs::neighbors::ivf_pq::detail
