/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "pair_sink.cuh"
#include "range_common.cuh"

#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

/**
 * The owning form of a range search: it sizes the output itself and searches again only the
 * queries that need it.
 *
 * The caller-owned form reports, per query, `complete`, `overflow` (exact count, pairs not
 * written) or `incomplete` (candidates lost, count is a lower bound; the index also reports the
 * per-query capacity of its candidate buffers that keeps them). This driver runs the search once
 * with a capacity hint, then searches again only the queries that need it: `overflow` queries
 * with exactly the output capacity they need, `incomplete` queries with the candidate capacity
 * they reported. A query's candidate capacity grows at every re-run that finds it incomplete, so
 * the loop needs no retry limit: every query completes, or needs more candidate memory than the
 * index can take, which the index reports as an error. The re-runs are grouped by candidate
 * capacity (queries within a factor of 2 share calls, with the largest capacity of the group) and
 * split into calls whose pairs fit in one call's staging (see staging_capacity), so the result can
 * hold more than 2^31 pairs; a single query with more pairs than that is an error. It relies on
 * the search being batch-invariant: a query searched again in a smaller batch gets the same
 * answer. The merged result is deterministic.
 */
namespace cuvs::neighbors::detail::range {

namespace kernels {

/** Copies whole rows between CSR buffers: one block per row. */
RAFT_KERNEL copy_rows(const int64_t* __restrict__ src_offsets,
                      const int64_t* __restrict__ dst_offsets,
                      const int64_t* __restrict__ lengths,
                      int64_t n_rows,
                      const int64_t* __restrict__ src_indices,
                      const float* __restrict__ src_distances,
                      int64_t* __restrict__ dst_indices,
                      float* __restrict__ dst_distances)
{
  const int64_t r = blockIdx.x;
  if (r >= n_rows) { return; }
  const int64_t s = src_offsets[r], d = dst_offsets[r], n = lengths[r];
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    dst_indices[d + i] = src_indices[s + i];
    if (dst_distances != nullptr) { dst_distances[d + i] = src_distances[s + i]; }
  }
}

}  // namespace kernels

/**
 * The caller-owned outputs of one search call, as plain pointers (the search callable of the owning
 * driver receives these; see range_search_owning).
 */
struct range_outputs {
  int64_t n_queries                     = 0;        ///< rows of this call
  int64_t capacity                      = 0;        ///< slots of indices / distances
  int64_t* row_offsets                  = nullptr;  ///< [n_queries + 1]
  int64_t* indices                      = nullptr;  ///< [capacity]
  float* distances                      = nullptr;  ///< [capacity]
  int64_t* n_neighbors                  = nullptr;  ///< [1], 0 on entry
  cuvs::neighbors::range_status* status = nullptr;  ///< [n_queries]
  /** Per-query capacity of the index's candidate buffers for this call (0: the index's default). */
  int64_t band_capacity = 0;
  /**
   * [n_queries], 0 on entry: for every `incomplete` query, the per-query capacity of the index's
   * candidate buffers that keeps all of its candidates. It must exceed the capacity of the call
   * (`band_capacity`, or the index's default when that is 0).
   */
  int64_t* band_need = nullptr;
  /** [n_queries]: the count of every query (see `total_neighbors` in range_search.hpp). */
  int64_t* total_neighbors = nullptr;

  [[nodiscard]] auto row_offsets_view() const
  {
    return raft::make_device_vector_view<int64_t, int64_t>(row_offsets, n_queries + 1);
  }
  [[nodiscard]] auto indices_view() const
  {
    return raft::make_device_vector_view<int64_t, int64_t>(indices, capacity);
  }
  [[nodiscard]] auto distances_view() const
  {
    return raft::make_device_vector_view<float, int64_t>(distances, capacity);
  }
  [[nodiscard]] auto n_neighbors_view() const
  {
    return raft::make_device_scalar_view<int64_t>(n_neighbors);
  }
  [[nodiscard]] auto status_view() const
  {
    return raft::make_device_vector_view<cuvs::neighbors::range_status, int64_t>(status, n_queries);
  }
  [[nodiscard]] auto total_neighbors_view() const
  {
    return raft::make_device_vector_view<int64_t, int64_t>(total_neighbors, n_queries);
  }
};

/**
 * Outputs of one round of the owning driver, for the queries searched in that round.
 */
struct range_round {
  rmm::device_uvector<int64_t> row_offsets;
  rmm::device_uvector<int64_t> indices;
  rmm::device_uvector<float> distances;
  rmm::device_uvector<int64_t> n_neighbors;
  rmm::device_uvector<cuvs::neighbors::range_status> status;
  rmm::device_uvector<int64_t> band_need;
  rmm::device_uvector<int64_t> totals;

  range_round(raft::resources const& res, int64_t n_queries, int64_t capacity)
    : row_offsets(n_queries + 1, raft::resource::get_cuda_stream(res)),
      indices(capacity, raft::resource::get_cuda_stream(res)),
      distances(capacity, raft::resource::get_cuda_stream(res)),
      n_neighbors(1, raft::resource::get_cuda_stream(res)),
      status(n_queries, raft::resource::get_cuda_stream(res)),
      band_need(n_queries, raft::resource::get_cuda_stream(res)),
      totals(n_queries, raft::resource::get_cuda_stream(res))
  {
    auto stream = raft::resource::get_cuda_stream(res).get();
    RAFT_CUDA_TRY(cudaMemsetAsync(n_neighbors.data(), 0, sizeof(int64_t), stream));
    RAFT_CUDA_TRY(cudaMemsetAsync(band_need.data(), 0, sizeof(int64_t) * n_queries, stream));
  }
};

/**
 * Runs a range search into an owning CSR matrix, searching again only the queries that need it.
 *
 * `search` is called as `search(subset, n_subset, outputs)`, where `subset` is null (search every
 * query) or a device array of `n_subset` query indices (ascending), and `outputs` (a
 * range_outputs) are the caller-owned outputs for the searched queries: one row per searched
 * query, in the order of `subset`, with distances and status, and `*n_neighbors == 0` on entry;
 * `outputs.band_capacity` is the candidate capacity to search with (0 in the first call) and
 * `outputs.band_need` receives the candidate capacity of the incomplete queries, and
 * `outputs.total_neighbors` the count of every searched query.
 *
 * With a cap (`max_k > 0`, which the search applies), a row needs at most `max_k` slots: the
 * queries are searched in calls of at most `max_k` slots each that fit one call's staging, so no
 * query is searched again for lack of space (only `incomplete` ones are). With `best` (the search
 * keeps the best pairs, see pair_sink::best), a call stages all of its queries' pairs, not only
 * the rows' (see best_staging_capacity): a query whose pairs did not fit is searched again in a
 * call whose queries' pairs fit, with output slots for its row only.
 *
 * @param[in] res raft resources
 * @param[in] n_queries number of queries
 * @param[in] capacity_hint pairs to reserve in the first call (at least 1 is used; ignored with a
 *            cap)
 * @param[in] search the caller-owned search (see above)
 * @param[out] out CSR result [n_queries, n_cols]: distances as values, dataset indices as columns
 * @param[in] max_k the per-query cap of the search (0: none)
 * @param[out] total_neighbors optional (null: none), [n_queries] on the device: the count of every
 *             query, from the call that completed it
 * @param[out] query_status optional (null: none), [n_queries] on the device: the status of every
 *             query in the call that completed it (`complete` or `truncated`)
 * @param[in] best whether the search keeps the best pairs (it stages all of them)
 */
template <typename SearchFn>
void range_search_owning(raft::resources const& res,
                         int64_t n_queries,
                         int64_t capacity_hint,
                         SearchFn&& search,
                         raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& out,
                         int64_t max_k                               = 0,
                         int64_t* total_neighbors                    = nullptr,
                         cuvs::neighbors::range_status* query_status = nullptr,
                         bool best                                   = false)
{
  RAFT_EXPECTS(out.structure_view().get_n_rows() == n_queries,
               "The output matrix must have one row per query");
  auto stream = raft::resource::get_cuda_stream(res);

  constexpr int kMaxStalledPasses = 2;
  std::vector<int> src_round(n_queries, -1);
  std::vector<int64_t> src_offset(n_queries, 0), length(n_queries, 0), totals(n_queries, 0);
  std::vector<cuvs::neighbors::range_status> final_status(n_queries,
                                                          cuvs::neighbors::range_status::complete);
  std::vector<range_round> rounds;
  // pairs one call can stage: a call whose rows hold more pairs (with `best`, whose queries find
  // more) cannot write all of them
  constexpr auto kAll = std::numeric_limits<int64_t>::max();
  const auto budget   = static_cast<int64_t>(std::min<uint64_t>(
    best ? best_staging_capacity(res, kAll) : staging_capacity(res, kAll), uint64_t(1) << 62));
  // the output slots of a query with `pairs` pairs to stage
  auto slots_of = [&](int64_t pairs) { return best && max_k > 0 ? std::min(pairs, max_k) : pairs; };

  /**
   * A query to search again: the pairs its next call stages for it, its output slots and its
   * candidate capacity.
   */
  struct pending_query {
    int64_t query;
    int64_t pairs;
    int64_t slots;
    int64_t band;
  };
  // one search call over `subset` (null: every query) with `capacity` slots and candidate
  // capacity `band`; appends the queries still to search to `next`, and sets `grew` when one of
  // them needs a larger candidate capacity
  auto run = [&](const int64_t* subset_h,
                 int64_t m,
                 int64_t capacity,
                 int64_t band,
                 std::vector<pending_query>& next,
                 bool& grew) {
    const int round = static_cast<int>(rounds.size());
    rounds.emplace_back(res, m, capacity);
    auto& r = rounds.back();
    rmm::device_uvector<int64_t> subset(
      subset_h == nullptr ? 0 : m, stream, raft::resource::get_workspace_resource_ref(res));
    if (subset_h != nullptr) { raft::update_device(subset.data(), subset_h, m, stream); }
    range_outputs outs;
    outs.n_queries       = m;
    outs.capacity        = capacity;
    outs.row_offsets     = r.row_offsets.data();
    outs.indices         = r.indices.data();
    outs.distances       = r.distances.data();
    outs.n_neighbors     = r.n_neighbors.data();
    outs.status          = r.status.data();
    outs.band_capacity   = band;
    outs.band_need       = r.band_need.data();
    outs.total_neighbors = r.totals.data();
    search(subset_h == nullptr ? static_cast<const int64_t*>(nullptr) : subset.data(), m, outs);
    std::vector<int64_t> offsets(m + 1), need(m), found(m);
    std::vector<cuvs::neighbors::range_status> status(m);
    raft::update_host(offsets.data(), r.row_offsets.data(), m + 1, stream);
    raft::update_host(status.data(), r.status.data(), m, stream);
    raft::update_host(need.data(), r.band_need.data(), m, stream);
    raft::update_host(found.data(), r.totals.data(), m, stream);
    raft::resource::sync_stream(res);
    for (int64_t j = 0; j < m; j++) {
      const int64_t q   = subset_h == nullptr ? j : subset_h[j];
      const int64_t len = offsets[j + 1] - offsets[j];
      switch (status[j]) {
        case cuvs::neighbors::range_status::complete:
        case cuvs::neighbors::range_status::truncated:
          src_round[q]    = round;
          src_offset[q]   = offsets[j];
          length[q]       = len;
          totals[q]       = found[j];
          final_status[q] = status[j];
          break;
        case cuvs::neighbors::range_status::overflow: {
          const int64_t pairs = best ? found[j] : len;  // the count is exact
          next.push_back({q, pairs, slots_of(pairs), band});
          break;
        }
        default:
          RAFT_EXPECTS(need[j] > band,
                       "Range search: query %ld lost candidates, but the index reported a "
                       "candidate capacity of %ld for it (searched with %ld)",
                       static_cast<long>(q),
                       static_cast<long>(need[j]),
                       static_cast<long>(band));
          // the count is a lower bound: reserve twice as much (a row that still overflows is
          // searched once more with its exact count)
          {
            const int64_t c     = best ? found[j] : len;
            const int64_t pairs = std::max(c, std::min(2 * c + 64, budget));
            next.push_back({q, pairs, slots_of(pairs), need[j]});
          }
          grew = true;
      }
    }
  };

  std::vector<pending_query> pending;
  bool grew = false;
  if (max_k <= 0) {
    run(nullptr, n_queries, std::max<int64_t>(capacity_hint, 1), 0, pending, grew);
  } else if (n_queries > 0 && max_k <= budget / n_queries) {
    run(nullptr, n_queries, std::max<int64_t>(n_queries * max_k, 1), 0, pending, grew);
  } else {
    // a row needs at most max_k slots: calls of max_k slots per query, within one call's staging
    for (int64_t q = 0; q < n_queries; q++) {
      pending.push_back({q, std::min(max_k, budget), std::min(max_k, budget), 0});
    }
  }
  int stalled = 0;
  // queries whose candidate capacities are within a factor of 2 share calls
  auto band_class = [](int64_t band) {
    int c = 0;
    while (c < 63 && (int64_t{1} << c) < band) {
      c++;
    }
    return c;
  };
  while (!pending.empty()) {
    std::sort(pending.begin(), pending.end(), [&](const auto& a, const auto& b) {
      const int ca = band_class(a.band), cb = band_class(b.band);
      return ca != cb ? ca < cb : a.query < b.query;
    });
    std::vector<pending_query> next;
    grew = false;
    for (size_t g = 0; g < pending.size();) {
      size_t g_end = g;
      int64_t band = 0;
      while (g_end < pending.size() &&
             band_class(pending[g_end].band) == band_class(pending[g].band)) {
        band = std::max(band, pending[g_end++].band);
      }
      // the group's queries in chunks whose pairs fit in one call's staging
      for (size_t i = g; i < g_end;) {
        RAFT_EXPECTS(pending[i].pairs <= budget,
                     "Range search: query %ld has %ld pairs, more than the %ld pairs one call can "
                     "stage; increase the workspace",
                     static_cast<long>(pending[i].query),
                     static_cast<long>(pending[i].pairs),
                     static_cast<long>(budget));
        size_t j      = i;
        int64_t total = 0, slots = 0;
        std::vector<int64_t> subset;
        while (j < g_end && total + pending[j].pairs <= budget) {
          total += pending[j].pairs;
          slots += pending[j].slots;
          subset.push_back(pending[j++].query);
        }
        run(subset.data(),
            static_cast<int64_t>(subset.size()),
            std::max<int64_t>(slots, 1),
            band,
            next,
            grew);
        i = j;
      }
      g = g_end;
    }
    // a pass without progress (no query completed, no candidate capacity grew) would repeat forever
    stalled = (next.size() == pending.size() && !grew) ? stalled + 1 : 0;
    RAFT_EXPECTS(
      stalled < kMaxStalledPasses, "Range search: %zu queries could not be completed", next.size());
    pending = std::move(next);
  }

  // merge the rows in query order
  std::vector<int64_t> indptr(n_queries + 1, 0);
  for (int64_t q = 0; q < n_queries; q++) {
    indptr[q + 1] = indptr[q] + length[q];
  }
  const int64_t nnz = indptr[n_queries];
  out.initialize_sparsity(nnz);
  auto structure = out.structure_view();
  raft::update_device(structure.get_indptr().data(), indptr.data(), n_queries + 1, stream);
  if (nnz > 0) {
    for (size_t round = 0; round < rounds.size(); round++) {
      std::vector<int64_t> s_off, d_off, len;
      for (int64_t q = 0; q < n_queries; q++) {
        if (src_round[q] == static_cast<int>(round) && length[q] > 0) {
          s_off.push_back(src_offset[q]);
          d_off.push_back(indptr[q]);
          len.push_back(length[q]);
        }
      }
      if (s_off.empty()) { continue; }
      const auto n = static_cast<int64_t>(s_off.size());
      rmm::device_uvector<int64_t> buf(3 * n, stream);
      raft::update_device(buf.data(), s_off.data(), n, stream);
      raft::update_device(buf.data() + n, d_off.data(), n, stream);
      raft::update_device(buf.data() + 2 * n, len.data(), n, stream);
      kernels::copy_rows<<<n, 256, 0, stream.get()>>>(buf.data(),
                                                      buf.data() + n,
                                                      buf.data() + 2 * n,
                                                      n,
                                                      rounds[round].indices.data(),
                                                      rounds[round].distances.data(),
                                                      structure.get_indices().data(),
                                                      out.get_elements().data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      raft::resource::sync_stream(res);  // the host vectors above go out of scope
    }
  }
  if (total_neighbors != nullptr && n_queries > 0) {
    raft::update_device(total_neighbors, totals.data(), n_queries, stream);
  }
  if (query_status != nullptr && n_queries > 0) {
    raft::update_device(query_status, final_status.data(), n_queries, stream);
  }
  raft::resource::sync_stream(res);
}

}  // namespace cuvs::neighbors::detail::range
