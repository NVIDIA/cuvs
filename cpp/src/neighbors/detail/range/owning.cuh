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
#include <rmm/error.hpp>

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
 * split into calls whose pairs fit in one call's staging (see staging_capacity; once a call reports
 * a smaller staging, see range_outputs::staged, or gets fewer output slots, the next calls are
 * packed to those), so the result can hold more than 2^31 pairs; a single query with more pairs
 * than one call can stage is an error (except under a cap with `best`, see range_search_owning).
 * It relies on the search being batch-invariant: a query searched again in a smaller batch gets
 * the same answer. The merged result is deterministic.
 *
 * The driver's buffers come from the workspace resource, and only the result from the current
 * device resource. A call's output slots live until its rows are copied out: into the result once
 * every query's row length is known (it is not for an `incomplete` query, whose count is a lower
 * bound), before that into exact-size buffers, unless the call searched every query (the first
 * call), its completed rows fill at least half of its slots, or those buffers cannot be allocated:
 * then the call's slots are kept as they are, 12 bytes per slot, so that a row is copied once;
 * each copy takes a row list of 24 bytes per row while it runs. The `incomplete` queries are
 * searched again first in a pass, so that the result is sized early. So one call's slots are alive
 * at a time, with the rows of the queries already complete while an `incomplete` query waits, and a
 * call is packed to the free workspace with its slots, per-query buffers and the search's gathered
 * inputs (see owning_staging_capacity).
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
 * Copies the rows `len[i]` long at `src_off[i]` of (`src_indices`, `src_distances`) to `dst_off[i]`
 * of (`dst_indices`, `dst_distances`), and synchronizes. The row list goes through the workspace,
 * in pieces when the workspace cannot hold it at once.
 */
inline void copy_row_list(raft::resources const& res,
                          const std::vector<int64_t>& src_off,
                          const std::vector<int64_t>& dst_off,
                          const std::vector<int64_t>& len,
                          const int64_t* src_indices,
                          const float* src_distances,
                          int64_t* dst_indices,
                          float* dst_distances)
{
  const auto n = static_cast<int64_t>(len.size());
  if (n == 0) { return; }
  auto stream   = raft::resource::get_cuda_stream(res);
  int64_t piece = std::min<int64_t>(n, int64_t{1} << 30);
  std::optional<rmm::device_uvector<int64_t>> buf;
  while (!buf.has_value()) {
    try {
      buf.emplace(3 * piece, stream, raft::resource::get_workspace_resource_ref(res));
    } catch (const rmm::out_of_memory&) {
      if (piece <= 1) { throw; }
      piece = (piece + 1) / 2;
    }
  }
  for (int64_t i = 0; i < n; i += piece) {
    const int64_t k = std::min(piece, n - i);
    raft::update_device(buf->data(), src_off.data() + i, k, stream);
    raft::update_device(buf->data() + k, dst_off.data() + i, k, stream);
    raft::update_device(buf->data() + 2 * k, len.data() + i, k, stream);
    kernels::copy_rows<<<static_cast<unsigned>(k), 256, 0, stream.get()>>>(buf->data(),
                                                                           buf->data() + k,
                                                                           buf->data() + 2 * k,
                                                                           k,
                                                                           src_indices,
                                                                           src_distances,
                                                                           dst_indices,
                                                                           dst_distances);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  raft::resource::sync_stream(res);  // the row list is in host vectors
}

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
  /**
   * Host, optional (null: not reported), 0 on entry: when the call's staging had to be halved for
   * lack of memory (see make_pair_sink), the search sets it to the pairs that staging holds, and
   * the driver packs its next calls to it.
   */
  int64_t* staged = nullptr;
  /**
   * With `best` (see range_search_owning): [n_queries] the bound of every searched query, in and
   * out (see pair_sink::set_bound and finalize_range_output's `best_bounds`); null otherwise.
   */
  unsigned long long* best_bound = nullptr;
  /**
   * With `best`: rank every candidate, none dropped before ranking (an index that prunes the
   * candidates that cannot rank among the best by its code bounds must not prune). Set for the
   * queries an earlier call reported `incomplete` without a candidate capacity (see
   * range_search_owning).
   */
  bool exact_rank = false;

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
 * Outputs of one call of the owning driver, for the queries searched in that call, in the
 * workspace: kOwningSlotBytes per slot and kOwningQueryBytes per query (kOwningBoundBytes more with
 * bounds).
 */
struct range_round {
  rmm::device_uvector<int64_t> row_offsets;
  rmm::device_uvector<int64_t> indices;
  rmm::device_uvector<float> distances;
  rmm::device_uvector<int64_t> n_neighbors;
  rmm::device_uvector<cuvs::neighbors::range_status> status;
  rmm::device_uvector<int64_t> band_need;
  rmm::device_uvector<int64_t> totals;
  rmm::device_uvector<unsigned long long> bounds;

  range_round(raft::resources const& res, int64_t n_queries, int64_t capacity, bool best)
    : row_offsets(n_queries + 1,
                  raft::resource::get_cuda_stream(res),
                  raft::resource::get_workspace_resource_ref(res)),
      indices(capacity,
              raft::resource::get_cuda_stream(res),
              raft::resource::get_workspace_resource_ref(res)),
      distances(capacity,
                raft::resource::get_cuda_stream(res),
                raft::resource::get_workspace_resource_ref(res)),
      n_neighbors(
        1, raft::resource::get_cuda_stream(res), raft::resource::get_workspace_resource_ref(res)),
      status(n_queries,
             raft::resource::get_cuda_stream(res),
             raft::resource::get_workspace_resource_ref(res)),
      band_need(n_queries,
                raft::resource::get_cuda_stream(res),
                raft::resource::get_workspace_resource_ref(res)),
      totals(n_queries,
             raft::resource::get_cuda_stream(res),
             raft::resource::get_workspace_resource_ref(res)),
      bounds(best ? n_queries : 0,
             raft::resource::get_cuda_stream(res),
             raft::resource::get_workspace_resource_ref(res))
  {
    auto stream = raft::resource::get_cuda_stream(res).get();
    RAFT_CUDA_TRY(cudaMemsetAsync(n_neighbors.data(), 0, sizeof(int64_t), stream));
    RAFT_CUDA_TRY(cudaMemsetAsync(band_need.data(), 0, sizeof(int64_t) * n_queries, stream));
  }
};

/** Rows copied out of the outputs of a call of the owning driver (in the workspace). */
struct row_store {
  rmm::device_uvector<int64_t> indices;
  rmm::device_uvector<float> distances;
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
 * keeps the best pairs, see pair_sink::best), a call stages the pairs of its queries that pass
 * their bounds (see pair_sink_view::bound), all of them at first, not only the rows' (see
 * best_staging_capacity): a query whose pairs did not fit is searched again with output slots for
 * its row only, and, under a cap, with the bound the pairs it kept give (the bound_key of the
 * max_k-th best), so that only the pairs that can be among its best are staged. Every such re-run
 * completes the query or lowers its bound strictly (a key among the kept pairs, all at most the
 * bound, of which more than max_k were kept), so a heavy-tailed answer never stops the search. The
 * only errors are: a `max_k` not below the pairs one call can stage; more copies of one pair key
 * (one distance and one index: IVF-Flat after `extend` with duplicate indices) at or past the
 * max_k-th key than one call can stage beyond max_k (a re-run can then keep only copies of the
 * bound key, which does not lower it); or, for dataset indices outside [0, 2^32), which lose the
 * tie-break of the packed key, more such pairs tied at the max_k-th distance than one call can
 * stage. With `best`, an `incomplete` query that reports no candidate capacity (its index dropped
 * one of its best pairs before ranking, see finalize_range_output) is searched again with
 * `outputs.exact_rank`; such a call cannot drop one, so a second report is an error.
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
 * @param[in] subset_query_bytes workspace bytes per query that `search` takes in a call over a
 *            subset before it sizes its staging (the queries, radii and margins it gathers)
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
                         bool best                                   = false,
                         uint64_t subset_query_bytes                 = 0)
{
  RAFT_EXPECTS(out.structure_view().get_n_rows() == n_queries,
               "The output matrix must have one row per query");
  auto stream = raft::resource::get_cuda_stream(res);

  constexpr int kMaxStalledPasses = 2;
  // where a query's row is: not written yet, in the result (or empty), in the buffers of the latest
  // call, or in a row store (>= 0)
  constexpr int kNotYet = -1, kDone = -2, kLive = -3;
  std::vector<int> src(n_queries, kNotYet);
  std::vector<int64_t> src_offset(n_queries, 0), length(n_queries, 0), totals(n_queries, 0);
  std::vector<cuvs::neighbors::range_status> final_status(n_queries,
                                                          cuvs::neighbors::range_status::complete);
  // the row length of every query whose count is exact (-1: not known yet, as for a query that
  // lost candidates): the result is sized once all of them are known
  std::vector<int64_t> known(n_queries, -1);
  int64_t unknown = n_queries;
  std::vector<int64_t> indptr;  // the result's row offsets, once sized
  // the outputs of the latest call while its rows are not copied out, the queries whose rows they
  // hold and whether that call searched every query; the rows kept from earlier calls until the
  // result is sized
  std::optional<range_round> live;
  std::vector<int64_t> live_rows;
  bool live_all = false;
  std::vector<row_store> stores;
  // with `best` and a cap: the bound of every query (none at first)
  const bool bounded = best && max_k > 0;
  // workspace bytes per pair, and per query of the first call (over every query) and of a later
  // call (over a subset: also the subset's index and the search's gathered inputs), before the
  // search sizes its staging (see owning_staging_capacity)
  const uint64_t per_pair     = owning_bytes_per_pair(best);
  const uint64_t first_bytes  = kOwningQueryBytes + (bounded ? kOwningBoundBytes : 0);
  const uint64_t subset_bytes = first_bytes + sizeof(int64_t) + subset_query_bytes;
  // pairs the first call can stage: a call whose rows hold more pairs (with `best`, whose queries
  // find more) cannot write all of them. Later calls are packed to the workspace free before each
  // of them, as the rows kept from earlier calls take workspace.
  constexpr auto kAll   = std::numeric_limits<int64_t>::max();
  const int64_t staging = static_cast<int64_t>(
    owning_staging_capacity(res, best, static_cast<uint64_t>(n_queries), first_bytes));
  // pairs the calls of several queries are packed to: lowered to the staging a call got when it
  // had to be halved (see run); a query alone in a call may take up to one call's staging, since a
  // halving can fall below what the memory holds (by up to a factor of 2)
  int64_t budget = staging;
  // output slots per call: lowered when a call's outputs (range_round) had to be halved (see run)
  int64_t slot_budget = kAll;
  auto check_max_k    = [&](int64_t stage) {
    RAFT_EXPECTS(!best || max_k < stage,
                 "Range search: max_k (%ld) is not below the %ld pairs one call can stage; "
                    "increase the workspace (a call takes %lu bytes per pair)",
                 static_cast<long>(max_k),
                 static_cast<long>(stage),
                 static_cast<unsigned long>(per_pair));
  };
  check_max_k(staging);
  std::vector<unsigned long long> bound(bounded ? n_queries : 0, kNoBound);
  // the output slots of a query with `pairs` pairs to stage
  auto slots_of = [&](int64_t pairs) { return best && max_k > 0 ? std::min(pairs, max_k) : pairs; };

  // sizes the result (every row length is known) and copies the kept rows into it
  auto size_result = [&]() {
    indptr.assign(n_queries + 1, 0);
    for (int64_t q = 0; q < n_queries; q++) {
      indptr[q + 1] = indptr[q] + known[q];
    }
    out.initialize_sparsity(indptr[n_queries]);
    auto structure = out.structure_view();
    raft::update_device(structure.get_indptr().data(), indptr.data(), n_queries + 1, stream);
    std::vector<std::vector<int64_t>> rows_of(stores.size());
    for (int64_t q = 0; q < n_queries; q++) {
      if (src[q] >= 0) { rows_of[src[q]].push_back(q); }
    }
    for (size_t s = 0; s < stores.size(); s++) {
      std::vector<int64_t> s_off, d_off, len;
      for (auto q : rows_of[s]) {
        s_off.push_back(src_offset[q]);
        d_off.push_back(indptr[q]);
        len.push_back(length[q]);
        src[q] = kDone;
      }
      copy_row_list(res,
                    s_off,
                    d_off,
                    len,
                    stores[s].indices.data(),
                    stores[s].distances.data(),
                    structure.get_indices().data(),
                    out.get_elements().data());
    }
    stores.clear();
  };
  // copies the rows of the latest call out of its outputs, which it then releases: into the result
  // once it is sized, else into a row store (or its outputs become the store: for the call over
  // every query, for a later call whose rows fill at least half of its slots, and when that copy
  // cannot be allocated)
  auto release_live = [&]() {
    std::vector<int64_t> s_off, d_off, len;
    int64_t pairs = 0;
    for (auto q : live_rows) {
      s_off.push_back(src_offset[q]);
      d_off.push_back(indptr.empty() ? pairs : indptr[q]);
      len.push_back(length[q]);
      pairs += length[q];
    }
    if (!indptr.empty()) {
      auto structure = out.structure_view();
      copy_row_list(res,
                    s_off,
                    d_off,
                    len,
                    live->indices.data(),
                    live->distances.data(),
                    structure.get_indices().data(),
                    out.get_elements().data());
      for (auto q : live_rows) {
        src[q] = kDone;
      }
    } else if (!live_rows.empty()) {
      // the call over every query keeps its rows where it wrote them (its slots are the first
      // call's, which the memory bounds count whatever their fill), and so does a later call whose
      // rows fill at least half of its slots (they are copied once, into the result); a sparser
      // later call is compacted, so that its store holds at most twice the rows it keeps
      const auto id = static_cast<int>(stores.size());
      bool copied   = false;
      if (!live_all && 2 * static_cast<uint64_t>(pairs) < live->indices.size()) {
        try {
          row_store s{rmm::device_uvector<int64_t>(
                        pairs, stream, raft::resource::get_workspace_resource_ref(res)),
                      rmm::device_uvector<float>(
                        pairs, stream, raft::resource::get_workspace_resource_ref(res))};
          copy_row_list(res,
                        s_off,
                        d_off,
                        len,
                        live->indices.data(),
                        live->distances.data(),
                        s.indices.data(),
                        s.distances.data());
          stores.push_back(std::move(s));
          copied = true;
        } catch (const rmm::out_of_memory&) {
          // no workspace for a copy: the rows stay where the call wrote them
        }
      }
      if (!copied) {
        stores.push_back(row_store{std::move(live->indices), std::move(live->distances)});
      }
      for (size_t k = 0; k < live_rows.size(); k++) {
        src[live_rows[k]] = id;
        if (copied) { src_offset[live_rows[k]] = d_off[k]; }
      }
    }
    live.reset();
    live_rows.clear();
  };

  /**
   * A query to search again: the pairs its next call stages for it, its output slots and its
   * candidate capacity.
   */
  struct pending_query {
    int64_t query;
    int64_t pairs;
    int64_t slots;
    int64_t band;
    bool exact_rank = false;  ///< see range_outputs::exact_rank
  };
  // one search call over `subset` (null: every query) with `capacity` slots and candidate
  // capacity `band`; appends the queries still to search to `next`, and sets `grew` when one of
  // them needs a larger candidate capacity
  auto run = [&](const int64_t* subset_h,
                 int64_t m,
                 int64_t capacity,
                 int64_t band,
                 bool exact_rank,
                 std::vector<pending_query>& next,
                 bool& grew) {
    // the call's output slots, as many as the device can hold: they are sized from the workspace's
    // free bytes (see staging_capacity), which can exceed the memory behind it; a call with fewer
    // slots stays correct (its rows that do not fit are `overflow` and searched again with their
    // exact counts), and the next calls are packed to the slots this one got
    const int64_t wanted = capacity;
    while (true) {
      try {
        live.emplace(res, m, capacity, bounded);
        live_all = subset_h == nullptr;
        break;
      } catch (const rmm::out_of_memory&) {
        if (capacity <= 1) { throw; }
        capacity /= 2;
      }
    }
    if (capacity < wanted && capacity < slot_budget) {
      slot_budget = capacity;
      grew        = true;  // the next pass packs smaller calls: progress
    }
    auto& r = *live;
    rmm::device_uvector<int64_t> subset(
      subset_h == nullptr ? 0 : m, stream, raft::resource::get_workspace_resource_ref(res));
    if (subset_h != nullptr) { raft::update_device(subset.data(), subset_h, m, stream); }
    std::vector<unsigned long long> bound_in(bounded ? m : 0);
    for (int64_t j = 0; j < int64_t(bound_in.size()); j++) {
      bound_in[j] = bound[subset_h == nullptr ? j : subset_h[j]];
    }
    if (bounded && m > 0) { raft::update_device(r.bounds.data(), bound_in.data(), m, stream); }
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
    int64_t staged       = 0;
    outs.staged          = &staged;
    outs.best_bound      = bounded ? r.bounds.data() : nullptr;
    outs.exact_rank      = exact_rank;
    search(subset_h == nullptr ? static_cast<const int64_t*>(nullptr) : subset.data(), m, outs);
    // a call whose staging was halved (the workspace's free bytes exceed the memory behind it):
    // the next calls are packed to the staging it got, so that their rows can complete
    if (staged > 0 && staged < budget) {
      budget = staged;
      grew   = true;
    }
    std::vector<int64_t> offsets(m + 1), need(m), found(m);
    std::vector<cuvs::neighbors::range_status> status(m);
    std::vector<unsigned long long> bound_out(bound_in.size());
    raft::update_host(offsets.data(), r.row_offsets.data(), m + 1, stream);
    raft::update_host(status.data(), r.status.data(), m, stream);
    raft::update_host(need.data(), r.band_need.data(), m, stream);
    raft::update_host(found.data(), r.totals.data(), m, stream);
    if (bounded && m > 0) { raft::update_host(bound_out.data(), r.bounds.data(), m, stream); }
    raft::resource::sync_stream(res);
    for (int64_t j = 0; j < int64_t(bound_out.size()); j++) {
      const int64_t q = subset_h == nullptr ? j : subset_h[j];
      if (bound_out[j] < bound[q]) {
        bound[q] = bound_out[j];
        // a query searched again with a lower bound stages fewer pairs: progress
        if (status[j] == cuvs::neighbors::range_status::overflow) { grew = true; }
      }
    }
    // a row length that is now exact
    auto know = [&](int64_t q, int64_t len) {
      if (known[q] < 0) {
        known[q] = len;
        unknown--;
      }
    };
    for (int64_t j = 0; j < m; j++) {
      const int64_t q   = subset_h == nullptr ? j : subset_h[j];
      const int64_t len = offsets[j + 1] - offsets[j];
      switch (status[j]) {
        case cuvs::neighbors::range_status::complete:
        case cuvs::neighbors::range_status::truncated:
          // the result is laid out from the exact count an earlier call reported
          RAFT_EXPECTS(known[q] < 0 || known[q] == len,
                       "Range search: query %ld got a row of %ld pairs after an exact count of "
                       "%ld; the search is not batch-invariant",
                       static_cast<long>(q),
                       static_cast<long>(len),
                       static_cast<long>(known[q]));
          know(q, len);
          src[q]          = len > 0 ? kLive : kDone;
          src_offset[q]   = offsets[j];
          length[q]       = len;
          totals[q]       = found[j];
          final_status[q] = status[j];
          if (len > 0) { live_rows.push_back(q); }
          break;
        case cuvs::neighbors::range_status::overflow: {
          // the count is exact; under a cap, a query that keeps more than one call can stage is
          // searched alone (its bound then lowers, see above)
          know(q, slots_of(best ? found[j] : len));
          const int64_t pairs = best ? (bounded ? std::min(found[j], budget) : found[j]) : len;
          next.push_back({q, pairs, slots_of(best ? found[j] : len), band, exact_rank});
          break;
        }
        default:
          if (best && need[j] == 0) {
            // no candidate lost, but one of its best pairs was dropped before ranking: the same
            // search again without dropping any
            RAFT_EXPECTS(!exact_rank,
                         "Range search: query %ld could not be ranked without pruning",
                         static_cast<long>(q));
            const int64_t pairs = bounded ? std::min(found[j], budget) : found[j];
            next.push_back({q, pairs, slots_of(found[j]), band, true});
            grew = true;
            break;
          }
          RAFT_EXPECTS(need[j] > band,
                       "Range search: query %ld lost candidates, but the index reported a "
                       "candidate capacity of %ld for it (searched with %ld)",
                       static_cast<long>(q),
                       static_cast<long>(need[j]),
                       static_cast<long>(band));
          // the count is a lower bound: reserve twice as much (a row that still overflows is
          // searched once more with its exact count)
          {
            const int64_t c = best ? found[j] : len;
            int64_t pairs   = std::max(c, std::min(2 * c + 64, budget));
            if (bounded) { pairs = std::min(pairs, budget); }
            next.push_back({q, pairs, slots_of(pairs), need[j], exact_rank});
          }
          grew = true;
      }
    }
    if (indptr.empty() && unknown == 0) { size_result(); }
    // once the result is sized, the call's rows go there and its outputs are released; before,
    // they are kept until the next call (see release_live)
    if (!indptr.empty()) { release_live(); }
  };

  std::vector<pending_query> pending;
  bool grew = false;
  if (max_k <= 0) {
    run(nullptr, n_queries, std::max<int64_t>(capacity_hint, 1), 0, false, pending, grew);
  } else if (n_queries > 0 && max_k <= budget / n_queries) {
    run(nullptr, n_queries, std::max<int64_t>(n_queries * max_k, 1), 0, false, pending, grew);
  } else {
    // a row needs at most max_k slots: calls of max_k slots per query, within one call's staging
    for (int64_t q = 0; q < n_queries; q++) {
      pending.push_back({q, std::min(max_k, budget), std::min(max_k, budget), 0});
    }
  }
  int stalled = 0;
  // queries whose candidate capacities are within a factor of 2 (and with the same exact_rank)
  // share calls
  auto band_class = [](const pending_query& p) {
    int c = 0;
    while (c < 63 && (int64_t{1} << c) < p.band) {
      c++;
    }
    return 2 * c + (p.exact_rank ? 1 : 0);
  };
  // the queries whose row length is not known yet (they lost candidates) are searched first in a
  // pass, so that the result is sized as early as possible and the rows of the later calls go
  // straight into it
  auto group_of = [&](const pending_query& p) {
    return (known[p.query] < 0 ? 0 : 256) + band_class(p);  // band_class < 128
  };
  while (!pending.empty()) {
    std::sort(pending.begin(), pending.end(), [&](const auto& a, const auto& b) {
      const int ca = group_of(a), cb = group_of(b);
      return ca != cb ? ca < cb : a.query < b.query;
    });
    std::vector<pending_query> next;
    grew = false;
    for (size_t g = 0; g < pending.size();) {
      size_t g_end = g;
      int64_t band = 0;
      while (g_end < pending.size() && group_of(pending[g_end]) == group_of(pending[g])) {
        band = std::max(band, pending[g_end++].band);
      }
      // the group's queries in chunks whose pairs fit in one call's staging (and whose rows fit
      // in the output slots one call got); a chunk's first query goes alone if it must
      for (size_t i = g; i < g_end;) {
        // the rows of the previous call leave its outputs before this call takes its own
        if (live.has_value()) { release_live(); }
        // the workspace this call can take for its pairs (per_pair each) and queries (subset_bytes
        // each), and the pairs of a query alone in it
        const uint64_t ws_free = raft::resource::get_workspace_free_bytes(res);
        const uint64_t avail   = ws_free > kOwningCallBytes ? ws_free - kOwningCallBytes : 0;
        const auto stage       = static_cast<int64_t>(
          avail > subset_bytes
            ? std::min<uint64_t>((avail - subset_bytes) / per_pair, uint64_t{1} << 62)
            : 0);
        const int64_t pack = std::min(budget, stage);
        check_max_k(stage);
        // a query searched with a bound needs no more than one call's staging (see above)
        if (bounded) { pending[i].pairs = std::min(pending[i].pairs, pack); }
        RAFT_EXPECTS(
          pending[i].pairs <= stage,
          "Range search: query %ld has %ld pairs, more than the %ld pairs one call can "
          "stage; increase the workspace (a call takes %lu bytes per pair, %lu per query "
          "and %lu more: this query needs %lu bytes free, %lu are)",
          static_cast<long>(pending[i].query),
          static_cast<long>(pending[i].pairs),
          static_cast<long>(stage),
          static_cast<unsigned long>(per_pair),
          static_cast<unsigned long>(subset_bytes),
          static_cast<unsigned long>(kOwningCallBytes),
          static_cast<unsigned long>(static_cast<uint64_t>(pending[i].pairs) * per_pair +
                                     subset_bytes + kOwningCallBytes),
          static_cast<unsigned long>(ws_free));
        auto bytes_of = [&](const pending_query& p) {
          return static_cast<uint64_t>(p.pairs) * per_pair + subset_bytes;
        };
        size_t j      = i;
        int64_t total = 0, slots = 0;
        uint64_t bytes = 0;
        std::vector<int64_t> subset;
        while (j < g_end && (j == i || (total + pending[j].pairs <= pack &&
                                        slots + pending[j].slots <= slot_budget &&
                                        bytes + bytes_of(pending[j]) <= avail))) {
          if (bounded) { pending[j].pairs = std::min(pending[j].pairs, pack); }
          total += pending[j].pairs;
          slots += pending[j].slots;
          bytes += bytes_of(pending[j]);
          subset.push_back(pending[j++].query);
        }
        run(subset.data(),
            static_cast<int64_t>(subset.size()),
            std::max<int64_t>(slots, 1),
            band,
            pending[g].exact_rank,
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
  // every row is complete, so the result is sized, unless no call ran (no query, under a cap)
  if (indptr.empty()) { size_result(); }
  if (total_neighbors != nullptr && n_queries > 0) {
    raft::update_device(total_neighbors, totals.data(), n_queries, stream);
  }
  if (query_status != nullptr && n_queries > 0) {
    raft::update_device(query_status, final_status.data(), n_queries, stream);
  }
  raft::resource::sync_stream(res);
}

}  // namespace cuvs::neighbors::detail::range
