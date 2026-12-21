/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "pair_sink.cuh"

#include "../../../core/nvtx.hpp"

#include <raft/core/detail/macros.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <cub/block/block_merge_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/warp/warp_merge_sort.cuh>

#include <algorithm>
#include <limits>
#include <type_traits>

/*
 * Finalization of a pair sink into the caller's CSR output, in four kernels and no host
 * synchronization (whatever the number of queries):
 *
 *   1. finalize_rows: one pass over the kept pairs (per row: the pairs kept, and the range of
 *      the row's dataset indices); then the last CTA to finish scans the rows (row offsets,
 *      n_neighbors, which rows are written, statuses) and splits every written row into buckets
 *      of about kBucketTarget pairs by the top bits of its indices, relative to the row's own
 *      index range;
 *   2. finalize_buckets: one pass over the pairs counting the pairs of every (row, bucket); then
 *      the last CTA turns the counts into the first output slot of every bucket;
 *   3. finalize_scatter: one pass over the pairs moving every pair of a written row to its bucket,
 *      in the caller's output (the bucket's slots are within the row's slots);
 *   4. finalize_sort: every bucket is sorted in place, by one warp (at most kWarpTile pairs, in
 *      tiles of 64, 128 or 256) or one CTA (at most kBlockTile pairs, else a merge sort of
 *      kBlockTile runs through the sink's buffers); then the rows within the capacity that could
 *      not be written are filled with index -1.
 *
 * Rows come out sorted by dataset index, and copies of one index (an index extended with duplicate
 * indices) by distance, in a total order on the distance bits (numerical order, -0 before +0, NaNs
 * by their bits), so the output does not depend on the order of the pushes. Buckets bound the
 * sorting work per CTA, unlike a segmented sort of whole rows, whose largest rows (a few queries
 * with far more pairs than the others) leave all but a few CTAs idle.
 *
 * Best-first rows (`pair_sink::best`) take the same kernels with another key: a pair's rank (its
 * distance bits in the order above, complemented for a similarity) before its index, as one
 * 96-bit key split over the two fields the index sort orders by (see best_key). A row is split
 * into buckets by its keys over all of the query's pairs, which go to a copy of the pairs at the
 * row's staging offset instead of the output: buckets after the ones that hold the row's first
 * min(count, max_k) pairs are dropped (neither copied nor sorted); the sorted buckets then give
 * the row's first pairs in order, and 5. finalize_best_rows copies them to the output.
 *
 * A call of one query whose sink holds at most kOneQueryPairs pairs (the common case: a single
 * query's row, a few to a few thousand pairs) is finalized by one CTA instead (finalize_one_query:
 * the same per-row rules, the same sorts of a bucket of that size, the same order and the same
 * best-row writer, so the same output bit for bit). The kernels above are still launched (the host
 * does not know the count) and return at once when it did, on the same read-only predicate; they
 * are not launched when the sink cannot hold more pairs (a staging or, without `best`, a cap of at
 * most kOneQueryPairs).
 *
 * Without `best`, a call of at least kRadixMinQueries queries whose key (query << id_bits | index)
 * fits 32 bits, with a sink of at least kRadixMinPairs slots (finalize_range_output's
 * `radix_min_pairs`; its 0, for tests, takes any call of more than one query), is sorted instead by
 * a stable LSD radix sort of the kept pairs, whose count the kernels read on the device (the host
 * chooses from the call's arguments only; the other calls take the buckets: on few rows or pairs,
 * the sort's fixed cost per call is more than it saves):
 *
 *   R. finalize_radix_rows: one pass over the kept pairs in contiguous chunks, one per CTA (the
 *      sort's chunks): the pairs kept per row (only when the sink overflowed), the counts of the
 *      first digit per chunk, the largest and smallest value of every digit, and whether an index
 *      is outside [0, 2^id_bits); then the last CTA scans the rows with the rules of
 *      finalize_rows (row offsets, n_neighbors, statuses, totals, which rows are written or
 *      filled). An index outside the range makes the call take the four kernels above instead
 *      (they run only then), before the sort moves any pair.
 *   P. one pass per 8-bit digit of the key (query << id_bits | index), from the lowest:
 *      finalize_radix_counts (the digit's counts per chunk; the first pass has R's), then
 *      finalize_radix_pass: every CTA places its chunk's pairs in tiles, in order, each pair after
 *      the pairs of smaller digits, of its digit in the chunks before, and of its digit before it
 *      in its chunk (stable). A pass whose digit has one value in every key is skipped (the order
 *      it would give is the order it has). The first pass reads the sink's queries and indices and
 *      writes the second buffer; the later passes alternate between the second buffer and the
 *      sink's query and index arrays (see finalize_ws::keys for why that is safe).
 *   S. finalize_radix_starts: the first sorted position of every row (where the query changes);
 *   O. finalize_radix_out: every sorted pair of a written row to its slot (the row's first slot
 *      plus its position among the row's sorted pairs), the index from the key and the distance
 *      from the sink; the copies of one index in a row (equal keys, consecutive) by distance: in
 *      place for a run of at most kRadixShortRun pairs, else as a bucket of finalize_sort;
 *   4. finalize_sort: those buckets, and the rows to fill with index -1.
 *
 * The rows hold the same pairs in the same order as with the buckets: by index, copies of one
 * index by their distance bits, in the total order above.
 */
namespace cuvs::neighbors::detail::range {

namespace {

constexpr int kRowThreads           = 1024;  // CTA of the two kernels whose last CTA scans
constexpr int kSortThreads          = 256;
constexpr int kSortItems            = 8;
constexpr int kWarpTile             = 32 * kSortItems;            // one warp sorts up to this
constexpr int kBlockTile            = kSortThreads * kSortItems;  // one CTA sorts up to this
constexpr int64_t kBucketTarget     = 128;                        // pairs per bucket (about)
constexpr int kMaxBucketsPerRowLog2 = 12;

// the radix sort (see the file comment)
constexpr int kRadixThreads  = 256;
constexpr int kRadixWarps    = kRadixThreads / 32;
constexpr int kRadixItems    = 8;  // per thread and tile
constexpr int kRadixTile     = kRadixThreads * kRadixItems;
constexpr int kRadixDigits   = 256;  // 8-bit digits
constexpr int kRadixShortRun = 64;   // copies of one index sorted in place by finalize_radix_out
static_assert(kRadixThreads == kRadixDigits, "a thread per digit");

/** Words of finalize_ws::rflags. */
enum radix_word : int {
  kRadixMode      = 0,   ///< 0: the radix path did not run; kModeRadix; kModeFallback
  kRadixMask      = 1,   ///< bit p: the pass of digit p runs
  kRadixBad       = 2,   ///< a kept index is outside [0, 2^id_bits)
  kRadixDigitMax  = 3,   ///< [8] the largest value of every digit
  kRadixDigitNMin = 11,  ///< [8] 255 - the smallest value of every digit
  kRadixFlagWords = 19
};
constexpr unsigned int kModeRadix    = 1;
constexpr unsigned int kModeFallback = 2;

/** A total order on float bits (numerical order, -0 before +0, NaNs by their bits). */
__device__ __forceinline__ uint32_t float_order(float f)
{
  const uint32_t b = __float_as_uint(f);
  return (b & 0x80000000u) != 0 ? ~b : b | 0x80000000u;
}

/** The float with the given float_order. */
__device__ __forceinline__ float float_of_order(uint32_t o)
{
  return __uint_as_float((o & 0x80000000u) != 0 ? o & 0x7fffffffu : ~o);
}

/**
 * A pair of the output as integers: dataset index and the float_order of its distance (so the
 * sort never moves a float value: no NaN or signed-zero handling can change the bits).
 */
struct sort_item {
  int64_t id;
  uint32_t order;
};

/** Order of the output: by index, then by distance bits (pairs equal in both are identical). */
struct item_less {
  __device__ __forceinline__ bool operator()(const sort_item& a, const sort_item& b) const
  {
    return a.id < b.id || (a.id == b.id && a.order < b.order);
  }
  __device__ __forceinline__ bool operator()(int64_t a, int64_t b) const { return a < b; }
};

/** The sort key type: the pair with distances, the index alone without. */
template <bool kDist>
using key_t = std::conditional_t<kDist, sort_item, int64_t>;

template <bool kDist>
__device__ __forceinline__ auto oob_key() -> key_t<kDist>
{
  if constexpr (kDist) {
    return sort_item{std::numeric_limits<int64_t>::max(), 0xffffffffu};
  } else {
    return std::numeric_limits<int64_t>::max();
  }
}

template <bool kDist>
__device__ __forceinline__ auto load_key(const int64_t* ids, const float* dists, int64_t i)
  -> key_t<kDist>
{
  if constexpr (kDist) {
    return sort_item{ids[i], float_order(dists[i])};
  } else {
    return ids[i];
  }
}

template <bool kDist>
__device__ __forceinline__ void store_key(int64_t* ids, float* dists, int64_t i, key_t<kDist> k)
{
  if constexpr (kDist) {
    ids[i]   = k.id;
    dists[i] = float_of_order(k.order);
  } else {
    ids[i] = k;
  }
}

/** An order-preserving map of the signed dataset indices to unsigned keys. */
__device__ __forceinline__ unsigned long long id_key(int64_t id)
{
  return static_cast<unsigned long long>(id) ^ (1ull << 63);
}

/**
 * The upper 64 bits of a pair's best-first key, (rank, id_key) in 96 bits: the rank and the upper
 * half of the id key. The lower half goes to the sort item's distance order (see best_item).
 */
__device__ __forceinline__ unsigned long long best_key(float d, int64_t id, bool sim)
{
  return (static_cast<unsigned long long>(best_rank(d, sim)) << 32) | (id_key(id) >> 32);
}

/**
 * The pair as the (index, distance) of a sort item that the index sort (item_less) orders by its
 * best-first key: the upper 64 bits as the "index", biased so that the signed order is the
 * unsigned one, the lower 32 bits as the "distance" (stored as the float of that order).
 */
__device__ __forceinline__ void best_item(float d, int64_t id, bool sim, int64_t& hi, float& lo)
{
  hi = static_cast<int64_t>(best_key(d, id, sim) ^ (1ull << 63));
  lo = float_of_order(static_cast<uint32_t>(id_key(id)));
}

/** The pair of a best_item (inverse of best_item). */
__device__ __forceinline__ void best_pair(int64_t hi, float lo, bool sim, int64_t& id, float& d)
{
  const unsigned long long k = static_cast<unsigned long long>(hi) ^ (1ull << 63);
  const auto rank            = static_cast<uint32_t>(k >> 32);
  id                         = static_cast<int64_t>(((k << 32) | float_order(lo)) ^ (1ull << 63));
  d                          = float_of_order(sim ? ~rank : rank);
}

/** The cursor of a dropped bucket (best-first rows): no slot is reserved past it. */
constexpr unsigned long long kDroppedBucket = 1ull << 62;

/**
 * Flags of a best-first row's row_shift (above its shift, at most 64): it is ranked only to give
 * its bound (it is not written), and it is then filled (it is within the capacity).
 */
constexpr int32_t kRankOnly = 1 << 8;
constexpr int32_t kRankFill = 1 << 9;

/** Per-call temporaries of the finalization (one workspace allocation). */
struct finalize_ws {
  // zero-initialized (one memset)
  unsigned long long* kept;     ///< [n] pairs the sink kept, per row (only when it overflowed)
  unsigned long long* id_max;   ///< [n] largest id_key of the row
  unsigned long long* id_nmax;  ///< [n] largest complemented id_key of the row (= ~smallest)
  unsigned long long* kept_r;   ///< [n] as `kept`, counted by finalize_radix_rows
  /** [3] finished CTAs of finalize_rows, finalize_buckets and finalize_radix_rows */
  unsigned int* tickets;
  unsigned int* rflags;  ///< [kRadixFlagWords] the radix path's state (radix_word)
  // written by the row scan
  int64_t* row_bucket0;  ///< [n] first bucket of the row
  int32_t* row_shift;    ///< [n] bucket = (id_key - smallest) >> shift; -1: not written; -2: fill
  /**
   * [n + 1] offset of the row among the written pairs (sink scratch, the copy); with `best`, row
   * q's ranked pairs are [row_stage[q], row_stage[q + 1]).
   */
  int64_t* row_stage;
  unsigned long long* bucket_count;   ///< [bucket capacity] pairs per bucket
  unsigned long long* bucket_cursor;  ///< [bucket capacity] next output slot of the bucket
  uint32_t* bucket_row;               ///< [bucket capacity] row of the bucket
  int64_t* n_buckets;                 ///< [1]
  int64_t bucket_capacity;
  // the radix path
  int grid;     ///< CTAs of finalize_radix_rows, _counts and _pass (the sort's chunks, radix_chunk)
  int id_bits;  ///< key = query << id_bits | index
  unsigned int* hist;  ///< [grid * kRadixDigits] a pass's digit counts per chunk (chunk-major)
  int64_t* kstart;     ///< [n] the first sorted position of every row's kept pairs
  /**
   * [sink capacity] keys (uint32_t: the sort's keys have at most 32 bits) and vals (uint32_t, the
   * pairs' sink slots): the second buffer of the sort. The first pass reads the sink's queries and
   * indices and writes this buffer; the second writes its keys into the sink's index array and its
   * slots into the sink's query array; and so on, alternately. That is safe: no kernel reads the
   * sink's queries or indices after the first pass. The later passes, finalize_radix_starts and
   * finalize_radix_out read the buffer the pass before wrote (and the sink's distances, which no
   * pass writes); finalize_sort uses the sink's index and distance arrays only as scratch it writes
   * before it reads (the merge of a large bucket, after finalize_radix_out); and the four kernels
   * of the buckets, which read them, run only when finalize_radix_rows decided so, and then no pass
   * runs. Nothing reads the sink's pairs after the finalization.
   */
  void* keys;
  uint32_t* vals;
};

/** Whether this CTA is the last of the grid to get here (its writes and atomics are then done). */
__device__ __forceinline__ bool last_cta(unsigned int* ticket)
{
  __shared__ bool s_last;
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) { s_last = atomicAdd(ticket, 1u) == gridDim.x - 1; }
  __syncthreads();
  if (s_last) { __threadfence(); }
  return s_last;
}

/** The bucket of a pair of a written row (row_shift >= 0), by its key (id_key or best_key). */
__device__ __forceinline__ int64_t bucket_of(const finalize_ws& ws,
                                             uint32_t q,
                                             unsigned long long key)
{
  const unsigned long long lo = ~__ldg(ws.id_nmax + q);
  return __ldg(ws.row_bucket0 + q) +
         static_cast<int64_t>((key - lo) >> (__ldg(ws.row_shift + q) & 0xff));
}

/** The key that splits the rows into buckets: the index, or the best-first key. */
__device__ __forceinline__ unsigned long long bucket_key(const pair_sink_view& sink,
                                                         uint64_t i,
                                                         bool best,
                                                         bool sim)
{
  return best ? best_key(sink.distances[i], sink.indices[i], sim) : id_key(sink.indices[i]);
}

struct int64_pair {
  int64_t a, b;
};
struct int64_pair_sum {
  __device__ __forceinline__ int64_pair operator()(const int64_pair& x, const int64_pair& y) const
  {
    return {x.a + y.a, x.b + y.b};
  }
};

/** A value of a segmented scan: the sum since the last segment head, and whether there was one. */
struct seg_value {
  int64_t v;
  int head;
};
struct seg_sum {
  __device__ __forceinline__ seg_value operator()(const seg_value& x, const seg_value& y) const
  {
    return {y.head ? y.v : x.v + y.v, x.head | y.head};
  }
};

/** The most pairs of a one-query call that finalize_one_query sorts alone (one CTA tile). */
constexpr int64_t kOneQueryPairs = kBlockTile;

/**
 * Whether finalize_one_query finalized the call (a call of one query whose sink holds at most
 * kOneQueryPairs pairs): the kernels of the general path return at once when it did. A read-only
 * predicate (the sink's total is final once the search is done), the same in every kernel.
 */
__device__ __forceinline__ bool one_query_done(const pair_sink_view& sink, bool one_query)
{
  if (!one_query) { return false; }
  const uint64_t total = *sink.total;
  return (total < sink.capacity ? total : sink.capacity) <= static_cast<uint64_t>(kOneQueryPairs);
}

/**
 * Whether a kernel of the per-row buckets has nothing to do because the radix path finalizes the
 * call: `gate` (finalize_ws::rflags, or null when the call does not take the radix path) does not
 * say kModeFallback. Read-only, the same in every kernel (finalize_radix_rows wrote it before).
 */
__device__ __forceinline__ bool radix_finalizes(const unsigned int* gate)
{
  return gate != nullptr && gate[kRadixMode] != kModeFallback;
}

/** A row's sizes: the query's pairs, those its row holds (at most max_k), those the sink keeps. */
struct row_sizes {
  unsigned long long found;  ///< pairs of the query (a lower bound with lower_bound_totals)
  int64_t cnt;               ///< pairs of the row: min(found, max_k), all of them without a cap
  int64_t need;              ///< pairs the sink must keep: with `best`, every pair that passed
};

__device__ __forceinline__ auto row_sizes_of(
  const pair_sink_view& sink, int64_t q, bool in, unsigned long long max_k, bool best) -> row_sizes
{
  // the row holds the query's pairs, at most max_k (with `best`, ranked from all of them)
  const unsigned long long found = in ? sink.query_counts[q] : 0ull;
  const int64_t cnt              = static_cast<int64_t>(max_k > 0 && found > max_k ? max_k : found);
  // pairs the sink must keep: with `best`, every pair that passed the query's bound
  const int64_t need = best ? (in ? static_cast<int64_t>(sink.passed[q]) : 0) : cnt;
  return {found, cnt, need};
}

/** What the finalization does with a row (see finalize_rows). */
struct row_rule {
  cuvs::neighbors::range_status status;
  bool write;      ///< the row is written
  bool rank_only;  ///< not written, but ranked for its bound (`best`)
  bool rank_fill;  ///< a rank_only row within the capacity: filled with -1 after ranking
  bool fill;       ///< not written, not ranked, within the capacity: filled with -1
  int64_t n_rank;  ///< pairs ranked (a written row with pairs, or a rank_only row)
};

/**
 * The rules of a row (query q) that ends at output slot `end`, of which the sink kept `kept_q`
 * pairs (see finalize_rows' comment). Shared by finalize_rows and finalize_one_query.
 */
__device__ __forceinline__ auto row_rule_of(const pair_sink_view& sink,
                                            int64_t q,
                                            const row_sizes& z,
                                            uint64_t kept_q,
                                            int64_t end,
                                            int64_t capacity,
                                            unsigned long long max_k,
                                            bool best,
                                            bool rank_unwritten) -> row_rule
{
  // an incomplete row (lost candidates) is never written: a written row is complete. Under
  // a cap with lower-bound counts, a query that has max_k pairs needs no more candidates.
  const bool full    = max_k > 0 && z.found >= max_k;
  const bool flagged = sink.incomplete[q] != 0;
  // with `best`, fewer pairs passed than the row holds: the index dropped one of its best
  // pairs before ranking (a code bound of the bit-plane pruning failed). The row is not
  // written and the query is `incomplete`, with no candidate capacity (`incomplete` stays
  // 0): the owning form searches it again without pruning.
  const bool unranked = best && z.need < z.cnt;
  const bool lost     = (flagged && !(sink.lower_bound_totals && full && !best)) || unranked;
  const bool write =
    !lost && (z.cnt == 0 || (end <= capacity && kept_q >= static_cast<uint64_t>(z.need)));
  // truncated: the query has more pairs than its row, or may have (a lower-bound count)
  const bool truncated =
    full && (z.found > max_k || (sink.lower_bound_totals && (flagged || sink.stopped[q] != 0)));
  row_rule r;
  r.status = lost        ? cuvs::neighbors::range_status::incomplete
             : !write    ? cuvs::neighbors::range_status::overflow
             : truncated ? cuvs::neighbors::range_status::truncated
                         : cuvs::neighbors::range_status::complete;
  r.write  = write;
  // with `best`, a row not written whose kept pairs hold max_k is ranked all the same: its
  // max_k-th kept pair bounds the query's best (see finalize_best_rows)
  r.rank_only = rank_unwritten && !write && max_k > 0 && kept_q >= max_k && kept_q > 0;
  r.rank_fill = r.rank_only && end <= capacity;
  r.n_rank    = write ? z.need : (r.rank_only ? static_cast<int64_t>(kept_q) : 0);
  // within the capacity, but some of its pairs were lost: filled with -1
  r.fill = !write && !r.rank_only && end <= capacity;
  return r;
}

}  // namespace

namespace kernels {

/**
 * Pass 1 over the kept pairs (per row: the pairs kept, when the sink overflowed, and the range of
 * the bucket keys), then, in the last CTA, the scan of the rows. A row holds min(count, max_k)
 * pairs (all of them without a cap). It is written iff index code did not flag it, and it is
 * empty or it ends within the capacity and the sink kept its pairs (with `best`, all of the
 * query's pairs, which it ranks: their buckets and offsets are those of the copy). Its status is
 * `incomplete` if index code flagged it (its count is then a lower bound; it is not written; see
 * lower_bound_totals for the exception), else `overflow` if it was not written (its count is
 * exact), else `truncated` if the query has more pairs than its row (or may have, with
 * lower-bound counts), else `complete`.
 */
RAFT_KERNEL __launch_bounds__(kRowThreads)
  finalize_rows(pair_sink_view sink,
                finalize_ws ws,
                int64_t n_queries,
                int64_t capacity,
                int64_t bucket_capacity,
                unsigned long long max_k,
                bool best,
                bool sim,
                bool rank_unwritten,
                bool one_query,
                const unsigned int* __restrict__ gate,
                int64_t* __restrict__ row_offsets,
                int64_t* __restrict__ n_neighbors,
                cuvs::neighbors::range_status* __restrict__ status,
                int64_t* __restrict__ totals)
{
  if (one_query_done(sink, one_query) || radix_finalizes(gate)) { return; }
  const uint64_t total  = *sink.total;
  const uint64_t n_kept = total < sink.capacity ? total : sink.capacity;
  const bool overflowed = total > sink.capacity;
  const uint32_t lane   = threadIdx.x % 32;
  const uint64_t warp   = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const uint64_t warps  = uint64_t(gridDim.x) * blockDim.x / 32;
  for (uint64_t base = warp * 32; base < n_kept; base += warps * 32) {
    const uint64_t i             = base + lane;
    const bool valid             = i < n_kept;
    const uint32_t q             = valid ? sink.queries[i] : 0xffffffffu;
    const unsigned long long key = valid ? bucket_key(sink, i, best, sim) : 0ull;
    // the pairs of a row come in runs of consecutive slots (scan kernels push whole warps of
    // one query): reduce every run of equal rows in the warp, one set of atomics per run
    const uint32_t prev   = __shfl_up_sync(0xffffffffu, q, 1);
    const uint32_t next   = __shfl_down_sync(0xffffffffu, q, 1);
    const uint32_t heads  = __ballot_sync(0xffffffffu, lane == 0 || prev != q);
    const int head        = 31 - __clz(heads & (lane == 31 ? 0xffffffffu : (2u << lane) - 1u));
    unsigned long long mx = key, nmx = valid ? ~key : 0ull;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const unsigned long long omx  = __shfl_up_sync(0xffffffffu, mx, d);
      const unsigned long long onmx = __shfl_up_sync(0xffffffffu, nmx, d);
      if (static_cast<int>(lane) - d >= head) {
        mx  = omx > mx ? omx : mx;
        nmx = onmx > nmx ? onmx : nmx;
      }
    }
    if (valid && (lane == 31 || next != q)) {  // the last lane of the run
      atomicMax(ws.id_max + q, mx);
      atomicMax(ws.id_nmax + q, nmx);
      if (overflowed) {
        atomicAdd(ws.kept + q, static_cast<unsigned long long>(static_cast<int>(lane) - head + 1));
      }
    }
  }
  if (!last_cta(ws.tickets)) { return; }

  // the row scan, by the last CTA
  using scan1_t = cub::BlockScan<int64_t, kRowThreads>;
  using scan2_t = cub::BlockScan<int64_pair, kRowThreads>;
  __shared__ union {
    typename scan1_t::TempStorage s1;
    typename scan2_t::TempStorage s2;
  } tmp;
  __shared__ int64_t s_bucket_end[kRowThreads];
  __shared__ int64_t s_start, s_rows, s_buckets, s_stage;
  if (threadIdx.x == 0) {
    s_start        = *n_neighbors;
    s_rows         = 0;
    s_buckets      = 0;
    s_stage        = 0;
    row_offsets[0] = s_start;
  }
  __syncthreads();
  for (int64_t c0 = 0; c0 < n_queries; c0 += kRowThreads) {
    const int64_t q    = c0 + threadIdx.x;
    const bool in      = q < n_queries;
    const row_sizes z  = row_sizes_of(sink, q, in, max_k, best);
    const int64_t cnt  = z.cnt;
    const int64_t need = z.need;
    int64_t incl;
    scan1_t(tmp.s1).InclusiveSum(cnt, incl);
    const int64_t end = s_start + s_rows + incl;
    int32_t shift     = -1;
    int64_pair own{0, 0};  // buckets, written pairs
    if (in) {
      row_offsets[q + 1]    = end;
      const uint64_t kept_q = overflowed ? __ldcg(ws.kept + q) : static_cast<uint64_t>(need);
      const row_rule r =
        row_rule_of(sink, q, z, kept_q, end, capacity, max_k, best, rank_unwritten);
      if (status != nullptr) { status[q] = r.status; }
      if (totals != nullptr) { totals[q] = static_cast<int64_t>(z.found); }
      if ((r.write && cnt > 0) || r.rank_only) {
        const int64_t n_rank = r.n_rank;
        const int64_t want   = raft::div_rounding_up_safe<int64_t>(n_rank, kBucketTarget);
        int lg               = 0;
        while (lg < kMaxBucketsPerRowLog2 && (int64_t(1) << lg) < want) {
          lg++;
        }
        const unsigned long long range = __ldcg(ws.id_max + q) - ~__ldcg(ws.id_nmax + q);
        const int bits = range == 0 ? 0 : 64 - __clzll(static_cast<long long>(range));
        shift          = bits > lg ? bits - lg : 0;
        own            = {int64_t(1) << lg, n_rank};
        if (r.rank_only) { shift |= kRankOnly | (r.rank_fill ? kRankFill : 0); }
      } else if (r.fill) {
        shift = -2;  // within the capacity, but some of its pairs were lost: filled with -1
      }
    }
    __syncthreads();  // tmp reuse
    int64_pair excl, chunk;
    scan2_t(tmp.s2).ExclusiveScan(own, excl, int64_pair{0, 0}, int64_pair_sum{}, chunk);
    const int64_t bucket0 = s_buckets + excl.a;
    if (in) {
      ws.row_bucket0[q] = bucket0;
      ws.row_shift[q]   = shift;
      ws.row_stage[q]   = s_stage + excl.b;
    }
    s_bucket_end[threadIdx.x] = bucket0 + own.a;
    __syncthreads();
    // the chunk's buckets: their row, and a zero count
    const int64_t first = s_buckets, last = s_buckets + chunk.a;
    for (int64_t k = first + threadIdx.x; k < last && k < bucket_capacity; k += kRowThreads) {
      int lo = 0, hi = kRowThreads - 1;  // first row of the chunk whose buckets end after k
      while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (s_bucket_end[mid] > k) {
          hi = mid;
        } else {
          lo = mid + 1;
        }
      }
      ws.bucket_row[k]   = static_cast<uint32_t>(c0 + lo);
      ws.bucket_count[k] = 0;
    }
    __syncthreads();
    if (threadIdx.x == kRowThreads - 1) {
      s_rows += incl;
      s_buckets += chunk.a;
      s_stage += chunk.b;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *n_neighbors            = s_start + s_rows;
    *ws.n_buckets           = s_buckets < bucket_capacity ? s_buckets : bucket_capacity;
    ws.row_stage[n_queries] = s_stage;
  }
}

/**
 * Pass 2 over the kept pairs: the pairs of every (written row, bucket); then, in the last CTA, the
 * first output slot of every bucket (the row's first slot plus the pairs of its previous buckets).
 * With `best`, the slots are those of the copy (from the row's staging offset), and a bucket that
 * starts at or past the row's length is dropped (no pair, no slot).
 */
RAFT_KERNEL __launch_bounds__(kRowThreads) finalize_buckets(pair_sink_view sink,
                                                            finalize_ws ws,
                                                            const int64_t* __restrict__ row_offsets,
                                                            bool best,
                                                            bool sim,
                                                            bool one_query,
                                                            const unsigned int* __restrict__ gate)
{
  if (one_query_done(sink, one_query) || radix_finalizes(gate)) { return; }
  const uint64_t total  = *sink.total;
  const uint64_t n_kept = total < sink.capacity ? total : sink.capacity;
  const uint32_t lane   = threadIdx.x % 32;
  const uint64_t warp   = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const uint64_t warps  = uint64_t(gridDim.x) * blockDim.x / 32;
  for (uint64_t base = warp * 32; base < n_kept; base += warps * 32) {
    const uint64_t i = base + lane;
    int64_t k        = -1;
    if (i < n_kept) {
      const uint32_t q = sink.queries[i];
      if (__ldg(ws.row_shift + q) >= 0) { k = bucket_of(ws, q, bucket_key(sink, i, best, sim)); }
    }
    const uint32_t peers = __match_any_sync(0xffffffffu, static_cast<unsigned long long>(k));
    if (k >= 0 && lane == __ffs(peers) - 1) {
      atomicAdd(ws.bucket_count + k, static_cast<unsigned long long>(__popc(peers)));
    }
  }
  if (!last_cta(ws.tickets + 1)) { return; }

  // segmented exclusive scan of the bucket counts, a segment per row
  using scan_t = cub::BlockScan<seg_value, kRowThreads>;
  __shared__ typename scan_t::TempStorage tmp;
  __shared__ seg_value s_carry;
  if (threadIdx.x == 0) { s_carry = {0, 0}; }
  __syncthreads();
  const int64_t nb = *ws.n_buckets;
  for (int64_t c0 = 0; c0 < nb; c0 += kRowThreads) {
    const int64_t k = c0 + threadIdx.x;
    seg_value own{0, 0};
    uint32_t row = 0;
    if (k < nb) {
      row = ws.bucket_row[k];
      own = {static_cast<int64_t>(__ldcg(ws.bucket_count + k)), k == ws.row_bucket0[row] ? 1 : 0};
    }
    seg_value incl, chunk;
    scan_t(tmp).InclusiveScan(own, incl, seg_sum{}, chunk);
    const seg_value carry = s_carry;
    if (k < nb) {
      const int64_t before = (incl.head ? incl.v : carry.v + incl.v) - own.v;
      if (!best) {
        ws.bucket_cursor[k] = static_cast<unsigned long long>(row_offsets[row] + before);
      } else if (before < row_offsets[row + 1] - row_offsets[row]) {
        ws.bucket_cursor[k] = static_cast<unsigned long long>(ws.row_stage[row] + before);
      } else {
        ws.bucket_cursor[k] = kDroppedBucket;
        ws.bucket_count[k]  = 0;
      }
    }
    __syncthreads();
    if (threadIdx.x == 0) { s_carry = seg_sum{}(carry, chunk); }
    __syncthreads();
  }
}

/**
 * Pass 3 over the kept pairs: every pair of a written row to the next slot of its bucket, in the
 * output; with `best`, as its best_item, in the copy (`indices`, `distances`), unless its bucket
 * was dropped.
 */
RAFT_KERNEL finalize_scatter(pair_sink_view sink,
                             finalize_ws ws,
                             int64_t* __restrict__ indices,
                             float* __restrict__ distances,
                             bool best,
                             bool sim,
                             bool one_query,
                             const unsigned int* __restrict__ gate)
{
  if (one_query_done(sink, one_query) || radix_finalizes(gate)) { return; }
  const uint64_t total  = *sink.total;
  const uint64_t n_kept = total < sink.capacity ? total : sink.capacity;
  const uint32_t lane   = threadIdx.x % 32;
  const uint64_t warp   = (uint64_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
  const uint64_t warps  = uint64_t(gridDim.x) * blockDim.x / 32;
  for (uint64_t base = warp * 32; base < n_kept; base += warps * 32) {
    const uint64_t i = base + lane;
    int64_t k        = -1;
    int64_t id       = 0;
    if (i < n_kept) {
      const uint32_t q = sink.queries[i];
      if (__ldg(ws.row_shift + q) >= 0) {
        id = sink.indices[i];
        k  = bucket_of(ws, q, bucket_key(sink, i, best, sim));
      }
    }
    const uint32_t peers     = __match_any_sync(0xffffffffu, static_cast<unsigned long long>(k));
    const int leader         = __ffs(peers) - 1;
    unsigned long long slot0 = 0;
    if (k >= 0 && static_cast<int>(lane) == leader) {
      slot0 = atomicAdd(ws.bucket_cursor + k, static_cast<unsigned long long>(__popc(peers)));
    }
    slot0 = __shfl_sync(0xffffffffu, slot0, leader);
    if (k >= 0 && !(best && slot0 >= kDroppedBucket)) {
      const auto slot = static_cast<int64_t>(slot0) + __popc(peers & ((1u << lane) - 1u));
      if (best) {
        best_item(sink.distances[i], id, sim, indices[slot], distances[slot]);
      } else {
        indices[slot] = id;
        if (distances != nullptr) { distances[slot] = sink.distances[i]; }
      }
    }
  }
}

/** Fills output slots [first, end) of a row that could not be written: index -1, NaN distance. */
__device__ __forceinline__ void fill_row(int64_t first,
                                         int64_t end,
                                         int64_t* __restrict__ indices,
                                         float* __restrict__ distances)
{
  for (int64_t i = first + threadIdx.x; i < end; i += blockDim.x) {
    indices[i] = -1;
    if (distances != nullptr) { distances[i] = std::numeric_limits<float>::quiet_NaN(); }
  }
}

/**
 * The output of best-first row q (with `best`, after its ranked pairs were sorted), by the CTA:
 * `shift` is the row's row_shift (-2: filled; >= 0: ranked, with the kRankOnly and kRankFill
 * flags), its slots are [first, end), its sorted pairs (best_item) [stage, stage_end) of the copy.
 * A ranked row of at least max_k pairs lowers its query's bound to the bound_key of its max_k-th
 * pair (see pair_sink_view::bound). Shared by finalize_best_rows and finalize_one_query.
 */
__device__ __forceinline__ void best_row_out(int64_t q,
                                             int32_t shift,
                                             int64_t first,
                                             int64_t end,
                                             int64_t stage,
                                             int64_t stage_end,
                                             const int64_t* __restrict__ ranked_hi,
                                             const float* __restrict__ ranked_lo,
                                             bool sim,
                                             unsigned long long max_k,
                                             unsigned long long* __restrict__ bounds,
                                             int64_t* __restrict__ indices,
                                             float* __restrict__ distances)
{
  const int64_t n    = end - first;
  const bool ranked  = shift >= 0;
  const bool written = ranked && (shift & kRankOnly) == 0;
  // the row's ranked pairs: never more are read (finalize_rows writes a row only when it ranks
  // at least its length; the clamp keeps every row within its own copy all the same)
  const int64_t n_ranked = ranked ? stage_end - stage : 0;
  const int64_t n_read   = n < n_ranked ? n : n_ranked;
  if (ranked && bounds != nullptr && max_k > 0 && n_read == static_cast<int64_t>(max_k) &&
      threadIdx.x == 0) {
    int64_t id;
    float d;
    best_pair(ranked_hi[stage + n_read - 1], ranked_lo[stage + n_read - 1], sim, id, d);
    const unsigned long long b = bound_key(d, id, sim);
    if (b < bounds[q]) { bounds[q] = b; }
  }
  if (!written && !(shift == -2 || (ranked && (shift & kRankFill) != 0))) { return; }
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
    int64_t id = -1;
    float d    = std::numeric_limits<float>::quiet_NaN();
    if (written && i < n_read) {
      best_pair(ranked_hi[stage + i], ranked_lo[stage + i], sim, id, d);
    }
    indices[first + i] = id;
    if (distances != nullptr) { distances[first + i] = d; }
  }
}

template <bool kDist, int kItems>
using warp_sort_t = cub::WarpMergeSort<key_t<kDist>, kItems, 32>;

/** Sorts the `cnt` pairs at `begin` in place with one warp, kItems pairs per lane. */
template <bool kDist, int kItems>
__device__ __forceinline__ void warp_sort_bucket(
  typename warp_sort_t<kDist, kItems>::TempStorage& tmp,
  int64_t* indices,
  float* distances,
  int64_t begin,
  int64_t cnt,
  int lane)
{
  using key     = key_t<kDist>;
  using wsort   = warp_sort_t<kDist, kItems>;
  const key oob = oob_key<kDist>();
  key items[kItems];
#pragma unroll
  for (int j = 0; j < kItems; j++) {
    const int64_t e = lane * kItems + j;
    items[j]        = e < cnt ? load_key<kDist>(indices, distances, begin + e) : oob;
  }
  wsort(tmp).Sort(items, item_less{}, static_cast<int>(cnt), oob);
#pragma unroll
  for (int j = 0; j < kItems; j++) {
    const int64_t e = lane * kItems + j;
    if (e < cnt) { store_key<kDist>(indices, distances, begin + e, items[j]); }
  }
  __syncwarp();
}

/** Shared memory of a CTA's sorts (kSortThreads threads): a warp sort per warp, or a block sort. */
template <bool kDist>
union sort_storage {
  union warp_tmp {
    typename warp_sort_t<kDist, 2>::TempStorage t2;
    typename warp_sort_t<kDist, 4>::TempStorage t4;
    typename warp_sort_t<kDist, kSortItems>::TempStorage t8;
  } w[kSortThreads / 32];
  typename cub::BlockMergeSort<key_t<kDist>, kSortThreads, kSortItems>::TempStorage b;
};

/** Sorts the `n` (at most kBlockTile) pairs at `begin` in place with the whole CTA. */
template <bool kDist>
__device__ __forceinline__ void block_sort_tile(
  sort_storage<kDist>& tmp, int64_t* indices, float* distances, int64_t begin, int64_t n)
{
  using key     = key_t<kDist>;
  using bsort   = cub::BlockMergeSort<key, kSortThreads, kSortItems>;
  const key oob = oob_key<kDist>();
  key items[kSortItems];
#pragma unroll
  for (int j = 0; j < kSortItems; j++) {
    const int64_t e = threadIdx.x * kSortItems + j;
    items[j]        = e < n ? load_key<kDist>(indices, distances, begin + e) : oob;
  }
  bsort(tmp.b).Sort(items, item_less{}, static_cast<int>(n), oob);
#pragma unroll
  for (int j = 0; j < kSortItems; j++) {
    const int64_t e = threadIdx.x * kSortItems + j;
    if (e < n) { store_key<kDist>(indices, distances, begin + e, items[j]); }
  }
  __syncthreads();
}

/**
 * Sorts the `cnt` (at most kWarpTile) pairs at `begin` in place with warp `warp` of the CTA, in the
 * tile finalize_sort takes for a bucket of that size.
 */
template <bool kDist>
__device__ __forceinline__ void warp_sort_any(sort_storage<kDist>& tmp,
                                              int64_t* indices,
                                              float* distances,
                                              int64_t begin,
                                              int64_t cnt,
                                              int warp)
{
  const int lane = threadIdx.x % 32;
  if (cnt <= 64) {
    warp_sort_bucket<kDist, 2>(tmp.w[warp].t2, indices, distances, begin, cnt, lane);
  } else if (cnt <= 128) {
    warp_sort_bucket<kDist, 4>(tmp.w[warp].t4, indices, distances, begin, cnt, lane);
  } else {
    warp_sort_bucket<kDist, kSortItems>(tmp.w[warp].t8, indices, distances, begin, cnt, lane);
  }
}

/**
 * Sorts every bucket in place (see the file comment), then fills the rows within the capacity
 * that could not be written (index -1, NaN distance), so the output never holds a partial row.
 */
template <bool kDist>
RAFT_KERNEL __launch_bounds__(kSortThreads) finalize_sort(pair_sink_view sink,
                                                          finalize_ws ws,
                                                          const int64_t* __restrict__ row_offsets,
                                                          int64_t n_queries,
                                                          int64_t* __restrict__ indices,
                                                          float* __restrict__ distances,
                                                          int64_t* __restrict__ scratch_indices,
                                                          float* __restrict__ scratch_distances,
                                                          bool one_query)
{
  if (one_query_done(sink, one_query)) { return; }
  using key            = key_t<kDist>;
  constexpr int kWarps = kSortThreads / 32;
  __shared__ sort_storage<kDist> tmp;
  const int64_t nb    = *ws.n_buckets;
  const int warp      = threadIdx.x / 32;
  const item_less cmp = {};

  // buckets of at most kWarpTile pairs: one warp each
  for (int64_t k = int64_t(blockIdx.x) * kWarps + warp; k < nb; k += int64_t(gridDim.x) * kWarps) {
    const auto cnt = static_cast<int64_t>(ws.bucket_count[k]);
    if (cnt < 2 || cnt > kWarpTile) { continue; }
    const int64_t begin = static_cast<int64_t>(ws.bucket_cursor[k]) - cnt;
    warp_sort_any<kDist>(tmp, indices, distances, begin, cnt, warp);
  }
  __syncthreads();

  // larger buckets: the whole CTA
  for (int64_t k = blockIdx.x; k < nb; k += gridDim.x) {
    const auto cnt = static_cast<int64_t>(ws.bucket_count[k]);
    if (cnt <= kWarpTile) { continue; }
    const int64_t begin = static_cast<int64_t>(ws.bucket_cursor[k]) - cnt;
    // runs of kBlockTile pairs sorted in shared memory
    for (int64_t r0 = 0; r0 < cnt; r0 += kBlockTile) {
      const int64_t n = cnt - r0 < kBlockTile ? cnt - r0 : kBlockTile;
      block_sort_tile<kDist>(tmp, indices, distances, begin + r0, n);
    }
    if (cnt <= kBlockTile) { continue; }
    // more than one run (only when the indices of a row are very unevenly spread): merge the runs
    // pairwise, between the output and the sink's buffers (free by now) at the row's staging offset
    const uint32_t row  = ws.bucket_row[k];
    const int64_t stage = ws.row_stage[row] + (begin - row_offsets[row]);
    int64_t* src_i      = indices + begin;
    float* src_d        = kDist ? distances + begin : nullptr;
    int64_t* dst_i      = scratch_indices + stage;
    float* dst_d        = kDist ? scratch_distances + stage : nullptr;
    for (int64_t w = kBlockTile; w < cnt; w *= 2) {
      for (int64_t lo = 0; lo < cnt; lo += 2 * w) {
        const int64_t mid = lo + w < cnt ? lo + w : cnt;
        const int64_t hi  = lo + 2 * w < cnt ? lo + 2 * w : cnt;
        const int64_t na = mid - lo, nb2 = hi - mid;
        for (int64_t d0 = threadIdx.x * int64_t(kSortItems); d0 < na + nb2;
             d0 += int64_t(kSortThreads) * kSortItems) {
          // merge path: how many of the first run's pairs are among the first d0 merged pairs
          int64_t l = d0 > nb2 ? d0 - nb2 : 0, h = d0 < na ? d0 : na;
          while (l < h) {
            const int64_t m = (l + h) / 2;
            if (!cmp(load_key<kDist>(src_i, src_d, mid + d0 - 1 - m),
                     load_key<kDist>(src_i, src_d, lo + m))) {
              l = m + 1;
            } else {
              h = m;
            }
          }
          int64_t a = l, b = d0 - l;
          for (int j = 0; j < kSortItems && d0 + j < na + nb2; j++) {
            const bool take_a = a < na && (b >= nb2 || !cmp(load_key<kDist>(src_i, src_d, mid + b),
                                                            load_key<kDist>(src_i, src_d, lo + a)));
            const key v       = take_a ? load_key<kDist>(src_i, src_d, lo + a++)
                                       : load_key<kDist>(src_i, src_d, mid + b++);
            store_key<kDist>(dst_i, dst_d, lo + d0 + j, v);
          }
        }
      }
      __syncthreads();
      int64_t* ti = src_i;
      float* td   = src_d;
      src_i       = dst_i;
      src_d       = dst_d;
      dst_i       = ti;
      dst_d       = td;
    }
    if (src_i != indices + begin) {  // the result is in the scratch buffers
      for (int64_t e = threadIdx.x; e < cnt; e += kSortThreads) {
        indices[begin + e] = src_i[e];
        if constexpr (kDist) { distances[begin + e] = src_d[e]; }
      }
    }
    __syncthreads();
  }

  // rows within the capacity that lost pairs
  for (int64_t q = blockIdx.x; q < n_queries; q += gridDim.x) {
    if (ws.row_shift[q] != -2) { continue; }
    fill_row(row_offsets[q], row_offsets[q + 1], indices, distances);
  }
}

/**
 * With `best`, after finalize_sort over the copy (whose rows start at their staging offsets): the
 * first pairs of every written row of the copy, in order, to the output; the rows within the
 * capacity that could not be written are filled (index -1, NaN distance), as finalize_sort does
 * for the other rows. With `bounds` ([n_queries], in and out), a ranked row of at least max_k
 * pairs (written, or ranked for its bound only) lowers its query's bound to the bound_key of its
 * max_k-th pair (see pair_sink_view::bound).
 */
RAFT_KERNEL finalize_best_rows(pair_sink_view sink,
                               finalize_ws ws,
                               const int64_t* __restrict__ row_offsets,
                               int64_t n_queries,
                               const int64_t* __restrict__ ranked_hi,
                               const float* __restrict__ ranked_lo,
                               bool sim,
                               unsigned long long max_k,
                               unsigned long long* __restrict__ bounds,
                               int64_t* __restrict__ indices,
                               float* __restrict__ distances,
                               bool one_query)
{
  if (one_query_done(sink, one_query)) { return; }
  for (int64_t q = blockIdx.x; q < n_queries; q += gridDim.x) {
    const int32_t shift = ws.row_shift[q];
    if (shift == -1) { continue; }
    const int64_t stage = ws.row_stage[q];
    best_row_out(q,
                 shift,
                 row_offsets[q],
                 row_offsets[q + 1],
                 stage,
                 shift >= 0 ? ws.row_stage[q + 1] : stage,
                 ranked_hi,
                 ranked_lo,
                 sim,
                 max_k,
                 bounds,
                 indices,
                 distances);
  }
}

/**
 * The finalization of a call of one query, by one CTA, when its sink holds at most
 * kOneQueryPairs pairs (one_query_done; the general kernels then return at once): the row's
 * sizes and rules as finalize_rows decides them (with the sink's kept pairs, all of them the
 * query's, as its kept count), its pairs moved to the row's slots (with `best`, to the copy) and
 * sorted there as finalize_sort sorts a bucket of their number (a warp, or the CTA; the same
 * key and comparator), then the row written as the general path writes it (with `best`: by
 * best_row_out). Any correct sort of the same pairs gives the same output: the keys are a total
 * order on distinct pairs, and pairs with equal keys are identical. When the sink holds more
 * pairs, the kernel only zeroes the counters of the general path (the memset that a call of
 * several queries issues).
 */
template <bool kDist>
RAFT_KERNEL __launch_bounds__(kSortThreads)
  finalize_one_query(pair_sink_view sink,
                     finalize_ws ws,
                     int64_t capacity,
                     unsigned long long max_k,
                     bool best,
                     bool sim,
                     bool rank_unwritten,
                     int64_t* __restrict__ row_offsets,
                     int64_t* __restrict__ n_neighbors,
                     cuvs::neighbors::range_status* __restrict__ status,
                     int64_t* __restrict__ totals,
                     int64_t* __restrict__ indices,
                     float* __restrict__ distances,
                     int64_t* __restrict__ ranked_hi,
                     float* __restrict__ ranked_lo,
                     unsigned long long* __restrict__ bounds)
{
  __shared__ sort_storage<kDist> tmp;
  // the radix path's state, zeroed whichever path finalizes the call (its mode word says which ran)
  for (int i = threadIdx.x; i < kRadixFlagWords; i += blockDim.x) {
    ws.rflags[i] = 0;
  }
  if (!one_query_done(sink, true)) {
    if (threadIdx.x == 0) {  // the general path finalizes the call: its zeroed counters
      ws.kept[0]    = 0;
      ws.id_max[0]  = 0;
      ws.id_nmax[0] = 0;
      ws.kept_r[0]  = 0;
      ws.tickets[0] = 0;
      ws.tickets[1] = 0;
      ws.tickets[2] = 0;
    }
    return;
  }
  const uint64_t total  = *sink.total;
  const uint64_t n_kept = total < sink.capacity ? total : sink.capacity;
  const bool overflowed = total > sink.capacity;
  const row_sizes z     = row_sizes_of(sink, 0, true, max_k, best);
  const int64_t start   = *n_neighbors;
  const int64_t end     = start + z.cnt;
  // every kept pair is the query's: its kept count (finalize_rows counts it when the sink
  // overflowed)
  const uint64_t kept_q = overflowed ? n_kept : static_cast<uint64_t>(z.need);
  const row_rule r = row_rule_of(sink, 0, z, kept_q, end, capacity, max_k, best, rank_unwritten);
  __syncthreads();  // every thread read n_neighbors
  if (threadIdx.x == 0) {
    row_offsets[0] = start;
    row_offsets[1] = end;
    *n_neighbors   = end;
    if (status != nullptr) { status[0] = r.status; }
    if (totals != nullptr) { totals[0] = static_cast<int64_t>(z.found); }
  }
  const bool ranked = (r.write && z.cnt > 0) || r.rank_only;
  if (ranked) {
    // the row's pairs to their slots as finalize_scatter moves them, then sorted in place as
    // finalize_sort sorts a bucket of that size. With `best`, all of them, as best_item, to the
    // copy (best_row_out reads at most the row's length of it); else at most the row's slots (a
    // written row's kept pairs are exactly its pairs, see row_rule_of)
    const auto kept       = static_cast<int64_t>(n_kept);
    const int64_t n_store = best || kept < z.cnt ? kept : z.cnt;
    int64_t* out_i        = best ? ranked_hi : indices + start;
    float* out_d          = best ? ranked_lo : distances + (distances != nullptr ? start : 0);
    for (int64_t e = threadIdx.x; e < n_store; e += kSortThreads) {
      if (best) {
        best_item(sink.distances[e], sink.indices[e], sim, out_i[e], out_d[e]);
      } else {
        out_i[e] = sink.indices[e];
        if (out_d != nullptr) { out_d[e] = sink.distances[e]; }
      }
    }
    __syncthreads();
    if (n_store > kWarpTile) {
      block_sort_tile<kDist>(tmp, out_i, out_d, 0, n_store);
    } else if (n_store >= 2) {
      if (threadIdx.x < 32) { warp_sort_any<kDist>(tmp, out_i, out_d, 0, n_store, 0); }
      __syncthreads();
    }
  }
  if (best) {
    __syncthreads();  // the copy is sorted (every thread reads it)
    const int32_t shift =
      ranked ? (r.rank_only ? (kRankOnly | (r.rank_fill ? kRankFill : 0)) : 0) : (r.fill ? -2 : -1);
    if (shift != -1) {
      best_row_out(0,
                   shift,
                   start,
                   end,
                   0,
                   r.n_rank,
                   ranked_hi,
                   ranked_lo,
                   sim,
                   max_k,
                   bounds,
                   indices,
                   distances);
    }
  } else if (r.fill) {
    fill_row(start, end, indices, distances);
  }
}

/** The pairs [begin, end) of the sorted order that CTA `c` of `grid` places (whole tiles). */
struct radix_chunk {
  uint64_t begin, end;
};
__device__ __forceinline__ auto radix_chunk_of(uint64_t n, int grid, int c) -> radix_chunk
{
  const uint64_t tiles = (n + kRadixTile - 1) / kRadixTile;
  const uint64_t per   = (tiles + grid - 1) / grid;
  const uint64_t b     = uint64_t(c) * per * kRadixTile;
  const uint64_t e     = b + per * kRadixTile;
  return {b < n ? b : n, e < n ? e : n};
}

/** A kept pair's key (its index in [0, 2^id_bits)). */
template <typename KeyT>
__device__ __forceinline__ auto radix_key(uint32_t q, int64_t id, int id_bits) -> KeyT
{
  return static_cast<KeyT>((static_cast<uint64_t>(q) << id_bits) | static_cast<uint64_t>(id));
}

template <typename KeyT>
__device__ __forceinline__ auto radix_digit(KeyT key, int pos) -> uint32_t
{
  return static_cast<uint32_t>((static_cast<uint64_t>(key) >> (8 * pos)) & 0xffu);
}

/**
 * The buffers of the e-th pass that runs (see finalize_ws::keys): the first reads the sink's
 * queries and indices; pass e writes the second buffer when e is even, else the sink's arrays.
 */
template <typename KeyT>
struct radix_buffers {
  const KeyT* src_k;
  const uint32_t* src_v;
  KeyT* dst_k;
  uint32_t* dst_v;
};
template <typename KeyT>
__device__ __forceinline__ auto radix_buffers_of(const pair_sink_view& sink,
                                                 const finalize_ws& ws,
                                                 int e) -> radix_buffers<KeyT>
{
  auto* ak = reinterpret_cast<KeyT*>(sink.indices);
  auto* av = sink.queries;
  auto* bk = static_cast<KeyT*>(ws.keys);
  auto* bv = ws.vals;
  return {e % 2 == 1 ? bk : ak, e % 2 == 1 ? bv : av, e % 2 == 0 ? bk : ak, e % 2 == 0 ? bv : av};
}

/** Whether the pass of digit `pos` runs, and how many passes ran before it (`e`). */
__device__ __forceinline__ bool radix_pass_runs(const finalize_ws& ws, int pos, int& e)
{
  if (ws.rflags[kRadixMode] != kModeRadix) { return false; }
  const uint32_t mask = ws.rflags[kRadixMask];
  e                   = __popc(mask & ((1u << pos) - 1u));
  return ((mask >> pos) & 1u) != 0;
}

/**
 * R. The pass over the kept pairs (in the sort's chunks) and, by the last CTA, the scan of the
 * rows (see the file comment). The row rules are finalize_rows' (row_sizes_of, row_rule_of), so
 * the offsets, statuses, totals and the rows written or filled are the same; a row is written
 * (row_shift 0) if it is written with pairs, filled (-2) or neither (-1).
 */
template <typename KeyT>
RAFT_KERNEL __launch_bounds__(kRowThreads)
  finalize_radix_rows(pair_sink_view sink,
                      finalize_ws ws,
                      int64_t n_queries,
                      int64_t capacity,
                      unsigned long long max_k,
                      int positions,
                      bool one_query,
                      int64_t* __restrict__ row_offsets,
                      int64_t* __restrict__ n_neighbors,
                      cuvs::neighbors::range_status* __restrict__ status,
                      int64_t* __restrict__ totals)
{
  if (one_query_done(sink, one_query)) { return; }
  const uint64_t total  = *sink.total;
  const uint64_t n_kept = total < sink.capacity ? total : sink.capacity;
  const bool overflowed = total > sink.capacity;
  __shared__ unsigned int s_hist[kRadixDigits];
  __shared__ unsigned int s_max[8], s_nmax[8];
  for (int t = threadIdx.x; t < kRadixDigits; t += blockDim.x) {
    s_hist[t] = 0;
  }
  if (threadIdx.x < 8) {
    s_max[threadIdx.x]  = 0;
    s_nmax[threadIdx.x] = 0;
  }
  __syncthreads();
  const radix_chunk ch    = radix_chunk_of(n_kept, ws.grid, blockIdx.x);
  const uint64_t id_limit = uint64_t{1} << ws.id_bits;
  const uint32_t lane     = threadIdx.x % 32;
  const uint32_t warp     = threadIdx.x / 32;
  const uint32_t warps    = blockDim.x / 32;
  // byte-wise largest key byte and largest complemented key byte (= 255 - the smallest)
  uint32_t mx_lo = 0, mx_hi = 0, nm_lo = 0, nm_hi = 0;
  bool bad = false;
  for (uint64_t base = ch.begin + uint64_t(warp) * 32; base < ch.end;
       base += uint64_t(warps) * 32) {
    const uint64_t i = base + lane;
    const bool valid = i < ch.end;
    const uint32_t q = valid ? sink.queries[i] : 0xffffffffu;
    if (valid) {
      const int64_t id = sink.indices[i];
      if (id < 0 || static_cast<uint64_t>(id) >= id_limit) {
        bad = true;
      } else {
        const auto key = static_cast<uint64_t>(radix_key<KeyT>(q, id, ws.id_bits));
        atomicAdd(s_hist + (key & 0xffu), 1u);
        const auto lo = static_cast<uint32_t>(key), hi = static_cast<uint32_t>(key >> 32);
        mx_lo = __vmaxu4(mx_lo, lo);
        mx_hi = __vmaxu4(mx_hi, hi);
        nm_lo = __vmaxu4(nm_lo, ~lo);
        nm_hi = __vmaxu4(nm_hi, ~hi);
      }
    }
    if (overflowed) {
      // the pairs kept per row, one atomic per run of a row's consecutive slots (as finalize_rows)
      const uint32_t prev  = __shfl_up_sync(0xffffffffu, q, 1);
      const uint32_t next  = __shfl_down_sync(0xffffffffu, q, 1);
      const uint32_t heads = __ballot_sync(0xffffffffu, lane == 0 || prev != q);
      const int head       = 31 - __clz(heads & (lane == 31 ? 0xffffffffu : (2u << lane) - 1u));
      if (valid && (lane == 31 || next != q)) {
        atomicAdd(ws.kept_r + q,
                  static_cast<unsigned long long>(static_cast<int>(lane) - head + 1));
      }
    }
  }
  // the warp's byte-wise maxima (four bytes per word), then one shared atomic per digit and warp
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    mx_lo = __vmaxu4(mx_lo, __shfl_xor_sync(0xffffffffu, mx_lo, o));
    mx_hi = __vmaxu4(mx_hi, __shfl_xor_sync(0xffffffffu, mx_hi, o));
    nm_lo = __vmaxu4(nm_lo, __shfl_xor_sync(0xffffffffu, nm_lo, o));
    nm_hi = __vmaxu4(nm_hi, __shfl_xor_sync(0xffffffffu, nm_hi, o));
  }
  if (lane < 8) {
    const int sh = 8 * (lane % 4);
    atomicMax(s_max + lane, ((lane < 4 ? mx_lo : mx_hi) >> sh) & 0xffu);
    atomicMax(s_nmax + lane, ((lane < 4 ? nm_lo : nm_hi) >> sh) & 0xffu);
  }
  const int any_bad = __syncthreads_or(bad ? 1 : 0);
  for (int t = threadIdx.x; t < kRadixDigits; t += blockDim.x) {
    ws.hist[int64_t(blockIdx.x) * kRadixDigits + t] = s_hist[t];
  }
  if (threadIdx.x < 8) {
    atomicMax(ws.rflags + kRadixDigitMax + threadIdx.x, s_max[threadIdx.x]);
    atomicMax(ws.rflags + kRadixDigitNMin + threadIdx.x, s_nmax[threadIdx.x]);
  }
  if (threadIdx.x == 0 && any_bad != 0) { atomicOr(ws.rflags + kRadixBad, 1u); }
  if (!last_cta(ws.tickets + 2)) { return; }

  // the last CTA: an index outside the key's range makes the call take the buckets
  if (__ldcg(ws.rflags + kRadixBad) != 0) {
    if (threadIdx.x == 0) { ws.rflags[kRadixMode] = kModeFallback; }
    return;
  }
  using scan_t = cub::BlockScan<int64_t, kRowThreads>;
  __shared__ typename scan_t::TempStorage tmp;
  __shared__ int64_t s_start, s_rows, s_written;
  if (threadIdx.x == 0) {
    s_start        = *n_neighbors;
    s_rows         = 0;
    s_written      = 0;
    row_offsets[0] = s_start;
  }
  __syncthreads();
  for (int64_t c0 = 0; c0 < n_queries; c0 += kRowThreads) {
    const int64_t q   = c0 + threadIdx.x;
    const bool in     = q < n_queries;
    const row_sizes z = row_sizes_of(sink, q, in, max_k, false);
    int64_t incl;
    scan_t(tmp).InclusiveSum(z.cnt, incl);
    const int64_t end = s_start + s_rows + incl;
    int32_t shift     = -1;
    if (in) {
      row_offsets[q + 1]    = end;
      const uint64_t kept_q = overflowed ? __ldcg(ws.kept_r + q) : static_cast<uint64_t>(z.need);
      const row_rule r      = row_rule_of(sink, q, z, kept_q, end, capacity, max_k, false, false);
      if (status != nullptr) { status[q] = r.status; }
      if (totals != nullptr) { totals[q] = static_cast<int64_t>(z.found); }
      shift = r.write && z.cnt > 0 ? 0 : (r.fill ? -2 : -1);
    }
    __syncthreads();  // tmp reuse
    int64_t excl, chunk;
    scan_t(tmp).ExclusiveSum(shift >= 0 ? z.cnt : int64_t{0}, excl, chunk);
    if (in) {
      ws.row_shift[q] = shift;
      ws.row_stage[q] = s_written + excl;  // finalize_sort's merge scratch of the row
    }
    __syncthreads();
    if (threadIdx.x == kRowThreads - 1) {
      s_rows += incl;
      s_written += chunk;
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *n_neighbors            = s_start + s_rows;
    ws.row_stage[n_queries] = s_written;
    *ws.n_buckets           = 0;
    // the passes: the first always (it moves the pairs out of the sink), a later one only if its
    // digit takes more than one value (else the order it gives is the order the pairs have)
    uint32_t mask = 1u;
    for (int p = 1; p < positions; p++) {
      const uint32_t mx = __ldcg(ws.rflags + kRadixDigitMax + p);
      const uint32_t nm = __ldcg(ws.rflags + kRadixDigitNMin + p);
      if (n_kept > 0 && mx + nm != 255u) { mask |= 1u << p; }
    }
    ws.rflags[kRadixMask] = mask;
    ws.rflags[kRadixMode] = kModeRadix;
  }
}

/** P (counts). The counts of digit `pos` per chunk, of the pairs the pass before wrote. */
template <typename KeyT>
RAFT_KERNEL __launch_bounds__(kRadixThreads)
  finalize_radix_counts(pair_sink_view sink, finalize_ws ws, int pos, bool one_query)
{
  if (one_query_done(sink, one_query)) { return; }
  int e = 0;
  if (!radix_pass_runs(ws, pos, e)) { return; }  // (e >= 1: the pass of digit 0 runs first)
  const auto buf        = radix_buffers_of<KeyT>(sink, ws, e);
  const uint64_t total  = *sink.total;
  const uint64_t n_kept = total < sink.capacity ? total : sink.capacity;
  const radix_chunk ch  = radix_chunk_of(n_kept, ws.grid, blockIdx.x);
  __shared__ unsigned int s_hist[kRadixDigits];
  s_hist[threadIdx.x] = 0;
  __syncthreads();
  for (uint64_t i = ch.begin + threadIdx.x; i < ch.end; i += kRadixThreads) {
    atomicAdd(s_hist + radix_digit(buf.src_k[i], pos), 1u);
  }
  __syncthreads();
  ws.hist[int64_t(blockIdx.x) * kRadixDigits + threadIdx.x] = s_hist[threadIdx.x];
}

/**
 * P (placement). The stable pass of digit `pos`: CTA c places the pairs of its chunk, tile by
 * tile in order. A pair goes after the pairs whose digit is smaller, after the pairs of its digit
 * in the chunks before c and in the tiles before its own, and, in its tile, after the pairs of its
 * digit before it (warp by warp, item by item, lane by lane: the tile's order).
 */
template <typename KeyT>
RAFT_KERNEL __launch_bounds__(kRadixThreads)
  finalize_radix_pass(pair_sink_view sink, finalize_ws ws, int pos, bool one_query)
{
  if (one_query_done(sink, one_query)) { return; }
  int e = 0;
  if (!radix_pass_runs(ws, pos, e)) { return; }
  const auto buf        = radix_buffers_of<KeyT>(sink, ws, e);
  const bool from_sink  = e == 0;
  const uint64_t total  = *sink.total;
  const uint64_t n_kept = total < sink.capacity ? total : sink.capacity;
  const radix_chunk ch  = radix_chunk_of(n_kept, ws.grid, blockIdx.x);
  using scan_t          = cub::BlockScan<unsigned int, kRadixThreads>;
  __shared__ typename scan_t::TempStorage s_scan;
  __shared__ unsigned int s_run[kRadixDigits];    // the next position of every digit
  __shared__ unsigned int s_texcl[kRadixDigits];  // the tile's pairs of smaller digits
  __shared__ unsigned int s_tcnt[kRadixDigits];   // the tile's pairs of every digit
  __shared__ unsigned int s_wcnt[kRadixWarps][kRadixDigits];
  __shared__ KeyT s_keys[kRadixTile];
  __shared__ uint32_t s_vals[kRadixTile];
  const int d    = threadIdx.x;  // the digit of this thread in the per-digit steps
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  {
    // the first position of digit d in this chunk: the pairs of smaller digits, and of digit d
    // in the chunks before (counts per chunk, chunk-major)
    unsigned int before = 0, all = 0;
    for (int c = 0; c < ws.grid; c++) {
      const unsigned int h = ws.hist[int64_t(c) * kRadixDigits + d];
      if (c < static_cast<int>(blockIdx.x)) { before += h; }
      all += h;
    }
    unsigned int base;
    scan_t(s_scan).ExclusiveSum(all, base);
    s_run[d] = base + before;
#pragma unroll
    for (int w = 0; w < kRadixWarps; w++) {
      s_wcnt[w][d] = 0;
    }
  }
  __syncthreads();
  for (uint64_t t0 = ch.begin; t0 < ch.end; t0 += kRadixTile) {
    const int n_t = static_cast<int>(ch.end - t0 < kRadixTile ? ch.end - t0 : kRadixTile);
    KeyT k[kRadixItems];
    uint32_t v[kRadixItems];
    uint32_t dg[kRadixItems];
    uint32_t lr[kRadixItems];
#pragma unroll
    for (int j = 0; j < kRadixItems; j++) {
      const int idx    = warp * (kRadixItems * 32) + j * 32 + lane;  // the tile's order
      const bool valid = idx < n_t;
      k[j]             = 0;
      v[j]             = 0;
      lr[j]            = 0;
      if (valid) {
        const uint64_t i = t0 + idx;
        if (from_sink) {
          k[j] = radix_key<KeyT>(sink.queries[i], sink.indices[i], ws.id_bits);
          v[j] = static_cast<uint32_t>(i);
        } else {
          k[j] = buf.src_k[i];
          v[j] = buf.src_v[i];
        }
      }
      dg[j]               = valid ? radix_digit(k[j], pos) : uint32_t(kRadixDigits);
      const uint32_t peer = __match_any_sync(0xffffffffu, dg[j]);
      if (valid) { lr[j] = s_wcnt[warp][dg[j]] + __popc(peer & ((1u << lane) - 1u)); }
      __syncwarp();
      if (valid && lane == __ffs(peer) - 1) { s_wcnt[warp][dg[j]] += __popc(peer); }
      __syncwarp();
    }
    __syncthreads();
    {
      unsigned int acc = 0;
#pragma unroll
      for (int w = 0; w < kRadixWarps; w++) {
        const unsigned int c = s_wcnt[w][d];
        s_wcnt[w][d]         = acc;  // the tile's pairs of digit d in the warps before
        acc += c;
      }
      s_tcnt[d] = acc;
      unsigned int ex;
      scan_t(s_scan).ExclusiveSum(acc, ex);
      s_texcl[d] = ex;
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < kRadixItems; j++) {
      if (dg[j] < kRadixDigits) {
        const uint32_t r = s_texcl[dg[j]] + s_wcnt[warp][dg[j]] + lr[j];
        s_keys[r]        = k[j];
        s_vals[r]        = v[j];
      }
    }
    __syncthreads();
    // the tile in its sorted order to the destination: consecutive slots of a digit go to
    // consecutive positions
    for (int r = threadIdx.x; r < n_t; r += kRadixThreads) {
      const KeyT key    = s_keys[r];
      const uint32_t dk = radix_digit(key, pos);
      const uint32_t at = s_run[dk] + (static_cast<uint32_t>(r) - s_texcl[dk]);
      buf.dst_k[at]     = key;
      buf.dst_v[at]     = s_vals[r];
    }
    __syncthreads();
    s_run[d] += s_tcnt[d];
#pragma unroll
    for (int w = 0; w < kRadixWarps; w++) {
      s_wcnt[w][d] = 0;
    }
    __syncthreads();
  }
}

/**
 * The first sorted position of every row that has kept pairs (finalize_ws::kstart): where the
 * query in the key changes. Counted from the sorted pairs themselves, not from the row sizes, so
 * that a row's pairs are found wherever the counts and the kept pairs disagree (a written row keeps
 * its pairs: they agree, see row_rule_of).
 */
template <typename KeyT>
RAFT_KERNEL finalize_radix_starts(pair_sink_view sink, finalize_ws ws, int passes, bool one_query)
{
  if (one_query_done(sink, one_query)) { return; }
  if (ws.rflags[kRadixMode] != kModeRadix) { return; }
  const int ran         = __popc(ws.rflags[kRadixMask] & ((1u << passes) - 1u));
  const KeyT* keys      = radix_buffers_of<KeyT>(sink, ws, ran).src_k;  // the last pass's output
  const uint64_t total  = *sink.total;
  const uint64_t n_kept = total < sink.capacity ? total : sink.capacity;
  const uint64_t stride = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < n_kept; p += stride) {
    const uint64_t q = static_cast<uint64_t>(keys[p]) >> ws.id_bits;
    if (p == 0 || (static_cast<uint64_t>(keys[p - 1]) >> ws.id_bits) != q) {
      ws.kstart[q] = static_cast<int64_t>(p);
    }
  }
}

/**
 * O. The sorted pairs of the written rows to their slots: the row's first slot plus the pair's
 * position among the row's sorted pairs (finalize_radix_starts; a written row's kept pairs are its
 * pairs, see row_rule_of). With distances, the copies of one index in a row (consecutive, equal
 * keys) are written by the first of them, then ordered by their distance bits: in place for at most
 * kRadixShortRun copies, else by finalize_sort, as one of its buckets. Without distances they are
 * the same output in any order.
 */
template <typename KeyT>
RAFT_KERNEL finalize_radix_out(pair_sink_view sink,
                               finalize_ws ws,
                               int passes,
                               const int64_t* __restrict__ row_offsets,
                               int64_t* __restrict__ indices,
                               float* __restrict__ distances,
                               bool one_query)
{
  if (one_query_done(sink, one_query)) { return; }
  if (ws.rflags[kRadixMode] != kModeRadix) { return; }
  const int ran = __popc(ws.rflags[kRadixMask] & ((1u << passes) - 1u));
  // the last pass that ran wrote the second buffer if it was the e-th with e even
  const auto buf         = radix_buffers_of<KeyT>(sink, ws, ran);  // src_* = the last pass's output
  const KeyT* keys       = buf.src_k;
  const uint32_t* vals   = buf.src_v;
  const uint64_t total   = *sink.total;
  const uint64_t n_kept  = total < sink.capacity ? total : sink.capacity;
  const uint64_t id_mask = (uint64_t{1} << ws.id_bits) - 1u;
  const uint64_t stride  = uint64_t(gridDim.x) * blockDim.x;
  for (uint64_t p = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; p < n_kept; p += stride) {
    const KeyT key = keys[p];
    const auto q   = static_cast<uint32_t>(static_cast<uint64_t>(key) >> ws.id_bits);
    if (ws.row_shift[q] < 0) { continue; }
    if (distances != nullptr && p > 0 && keys[p - 1] == key) { continue; }  // a run's first writes
    uint64_t run = 1;
    if (distances != nullptr) {
      while (p + run < n_kept && keys[p + run] == key) {
        run++;
      }
    }
    const int64_t slot = row_offsets[q] + (static_cast<int64_t>(p) - ws.kstart[q]);
    const auto id      = static_cast<int64_t>(static_cast<uint64_t>(key) & id_mask);
    for (uint64_t j = 0; j < run; j++) {
      indices[slot + j] = id;
      if (distances != nullptr) { distances[slot + j] = sink.distances[vals[p + j]]; }
    }
    if (run <= 1) { continue; }
    if (run <= kRadixShortRun) {
      // insertion sort of the distance bits by their order (equal orders are equal pairs), as
      // integers: no float value is moved
      auto* bits = reinterpret_cast<uint32_t*>(distances + slot);
      for (uint64_t a = 1; a < run; a++) {
        const uint32_t x  = bits[a];
        const uint32_t ox = float_order(__uint_as_float(x));
        uint64_t b        = a;
        while (b > 0 && float_order(__uint_as_float(bits[b - 1])) > ox) {
          bits[b] = bits[b - 1];
          b--;
        }
        bits[b] = x;
      }
    } else {
      // more than kRadixShortRun copies: at most n_kept / (kRadixShortRun + 1) such runs, fewer
      // than the buckets (bucket_capacity > sink capacity / 64)
      const auto k =
        static_cast<int64_t>(atomicAdd(reinterpret_cast<unsigned long long*>(ws.n_buckets), 1ull));
      if (k < ws.bucket_capacity) {
        ws.bucket_count[k]  = run;
        ws.bucket_cursor[k] = static_cast<unsigned long long>(slot) + run;
        ws.bucket_row[k]    = q;
      }
    }
  }
}

}  // namespace kernels

void finalize_range_output(
  raft::resources const& res,
  pair_sink& sink,
  raft::device_vector_view<int64_t, int64_t> row_offsets,
  raft::device_vector_view<int64_t, int64_t> indices,
  std::optional<raft::device_vector_view<float, int64_t>> distances,
  raft::device_scalar_view<int64_t> n_neighbors,
  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>> status,
  int64_t* total_neighbors,
  unsigned long long* best_bounds,
  bool one_query_path,
  int id_bits,
  int64_t radix_min_pairs,
  unsigned int* path)
{
  cuvs::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> stage("range::finalize");
  const int64_t n_queries = sink.n_queries;
  const int64_t capacity  = indices.extent(0);
  RAFT_EXPECTS(row_offsets.extent(0) == n_queries + 1,
               "row_offsets must have n_queries + 1 elements");
  RAFT_EXPECTS(!distances.has_value() || distances->extent(0) == capacity,
               "indices and distances must have the same capacity");
  RAFT_EXPECTS(!distances.has_value() || sink.with_distances,
               "The search did not record distances");
  RAFT_EXPECTS(!status.has_value() || status->extent(0) == n_queries,
               "status must have one element per query");
  RAFT_EXPECTS(!sink.best || sink.with_distances,
               "A search that keeps the best pairs must record distances");
  RAFT_EXPECTS(id_bits >= 1 && id_bits <= 32, "id_bits must be in [1, 32]");
  auto stream     = raft::resource::get_cuda_stream(res);
  auto view       = sink.view();
  const bool best = sink.best, sim = sink.similarity;
  const int sms = raft::resource::get_device_properties(res).multiProcessorCount;

  // one workspace allocation for every temporary
  const auto sink_cap = static_cast<int64_t>(sink.capacity);
  const int64_t n     = n_queries;
  const int64_t bucket_capacity =
    2 * (sink_cap / kBucketTarget + 1) + 2 * std::min<int64_t>(n, sink_cap) + 1;
  // the radix path (see the file comment), chosen from the call's arguments only
  int q_bits = 0;
  while (q_bits < 63 && (int64_t{1} << q_bits) < n_queries) {
    q_bits++;
  }
  const int key_bits = id_bits + q_bits;
  bool radix = !best && n_queries > 1 && (radix_min_pairs == 0 || n_queries >= kRadixMinQueries) &&
               key_bits <= 32 && sink_cap > 0 && sink_cap >= radix_min_pairs &&
               static_cast<uint64_t>(sink_cap) < (uint64_t{1} << 32);
  const int positions     = std::max(1, (key_bits + 7) / 8);
  const int rgrid         = static_cast<int>(std::clamp<int64_t>(
    raft::div_rounding_up_safe<int64_t>(sink_cap, kRadixTile), 1, int64_t(sms) * 2));
  auto align              = [](size_t b) { return raft::round_up_safe<size_t>(b, 16); };
  const size_t zero_bytes = align(4 * n * sizeof(unsigned long long) + 3 * sizeof(unsigned int) +
                                  kRadixFlagWords * sizeof(unsigned int));
  const size_t row_bytes =
    align(n * sizeof(int64_t)) + align((n + 1) * sizeof(int64_t)) + align(n * sizeof(int32_t));
  const size_t bkt_bytes = align(bucket_capacity * sizeof(unsigned long long)) * 2 +
                           align(bucket_capacity * sizeof(uint32_t)) + align(sizeof(int64_t));
  // with `best`: the copy of the pairs that finalize_sort ranks (see best_item)
  const size_t copy_bytes =
    best ? align(sink_cap * sizeof(int64_t)) + align(sink_cap * sizeof(float)) : 0;
  rmm::device_uvector<char> buf(zero_bytes + row_bytes + bkt_bytes + copy_bytes,
                                stream,
                                raft::resource::get_workspace_resource_ref(res));
  // the radix path's own allocation (chunk counts, row starts among the sorted pairs, the second
  // buffer: 8 bytes per sink slot), only from the workspace the staging and the buckets'
  // temporaries left (the staging budget does not count it): else the per-row buckets. A decision
  // from sizes; a device with less memory than the workspace's free bytes also takes the buckets.
  const size_t radix_bytes = align(size_t(rgrid) * kRadixDigits * sizeof(unsigned int)) +
                             align(n * sizeof(int64_t)) + align(sink_cap * sizeof(uint32_t)) +
                             align(sink_cap * sizeof(uint32_t));
  std::optional<rmm::device_uvector<char>> rbuf;
  if (radix && raft::resource::get_workspace_free_bytes(res) >= radix_bytes) {
    try {
      rbuf.emplace(radix_bytes, stream, raft::resource::get_workspace_resource_ref(res));
    } catch (const rmm::bad_alloc&) {  // any allocation failure: the per-row buckets
      rbuf.reset();
    }
  }
  radix              = rbuf.has_value();
  int64_t* ranked_hi = nullptr;
  float* ranked_lo   = nullptr;
  finalize_ws ws;
  {
    char* p    = buf.data();
    ws.kept    = reinterpret_cast<unsigned long long*>(p);
    ws.id_max  = ws.kept + n;
    ws.id_nmax = ws.id_max + n;
    ws.kept_r  = ws.id_nmax + n;
    ws.tickets = reinterpret_cast<unsigned int*>(ws.kept_r + n);
    ws.rflags  = ws.tickets + 3;
    p += zero_bytes;
    ws.row_bucket0 = reinterpret_cast<int64_t*>(p);
    p += align(n * sizeof(int64_t));
    ws.row_stage = reinterpret_cast<int64_t*>(p);
    p += align((n + 1) * sizeof(int64_t));
    ws.row_shift = reinterpret_cast<int32_t*>(p);
    p += align(n * sizeof(int32_t));
    ws.bucket_count = reinterpret_cast<unsigned long long*>(p);
    p += align(bucket_capacity * sizeof(unsigned long long));
    ws.bucket_cursor = reinterpret_cast<unsigned long long*>(p);
    p += align(bucket_capacity * sizeof(unsigned long long));
    ws.bucket_row = reinterpret_cast<uint32_t*>(p);
    p += align(bucket_capacity * sizeof(uint32_t));
    ws.n_buckets = reinterpret_cast<int64_t*>(p);
    p += align(sizeof(int64_t));
    ws.bucket_capacity = bucket_capacity;
    if (best) {
      ranked_hi = reinterpret_cast<int64_t*>(p);
      p += align(sink_cap * sizeof(int64_t));
      ranked_lo = reinterpret_cast<float*>(p);
      p += align(sink_cap * sizeof(float));
    }
    ws.grid    = rgrid;
    ws.id_bits = id_bits;
    ws.hist    = nullptr;
    ws.kstart  = nullptr;
    ws.keys    = nullptr;
    ws.vals    = nullptr;
    if (radix) {
      p       = rbuf->data();
      ws.hist = reinterpret_cast<unsigned int*>(p);
      p += align(size_t(rgrid) * kRadixDigits * sizeof(unsigned int));
      ws.kstart = reinterpret_cast<int64_t*>(p);
      p += align(n * sizeof(int64_t));
      ws.keys = p;
      p += align(sink_cap * sizeof(uint32_t));
      ws.vals = reinterpret_cast<uint32_t*>(p);
    }
  }
  float* out_d         = distances.has_value() ? distances->data_handle() : nullptr;
  const bool one_query = n_queries == 1 && one_query_path;
  if (path != nullptr) {
    RAFT_CUDA_TRY(cudaMemsetAsync(path, 0, 2 * sizeof(unsigned int), stream.get()));
  }
  if (one_query) {
    // one CTA finalizes a call of one query with few pairs; with more, it zeroes the counters of
    // the general path (in place of the memset) and the kernels below finalize it
    auto one = best || out_d != nullptr ? kernels::finalize_one_query<true>
                                        : kernels::finalize_one_query<false>;
    one<<<1, kSortThreads, 0, stream.get()>>>(view,
                                              ws,
                                              capacity,
                                              static_cast<unsigned long long>(sink.max_k),
                                              best,
                                              sim,
                                              best && best_bounds != nullptr,
                                              row_offsets.data_handle(),
                                              n_neighbors.data_handle(),
                                              status.has_value() ? status->data_handle() : nullptr,
                                              total_neighbors,
                                              indices.data_handle(),
                                              out_d,
                                              ranked_hi,
                                              ranked_lo,
                                              best_bounds);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  } else {
    RAFT_CUDA_TRY(cudaMemsetAsync(buf.data(), 0, zero_bytes, stream.get()));
  }

  // the host knows that the one CTA finalizes the call when the sink cannot hold more pairs than
  // it sorts: a staging of at most kOneQueryPairs slots, or (without `best`) a cap of at most
  // kOneQueryPairs, past which a query's pairs are not staged (one_query_done always holds then)
  if (one_query && (sink_cap <= kOneQueryPairs ||
                    (!best && sink.max_k > 0 && sink.max_k <= uint64_t(kOneQueryPairs)))) {
    return;
  }

  auto grid = [sms](int64_t items, int64_t per_cta, int64_t max_per_sm) {
    return static_cast<int>(std::clamp<int64_t>(
      raft::div_rounding_up_safe<int64_t>(items, per_cta), 1, int64_t(sms) * max_per_sm));
  };
  // the kernels of the buckets run only when the radix path hands the call back to them
  const unsigned int* gate = radix ? ws.rflags : nullptr;
  if (radix) {
    // R. rows; P. the passes; O. the sorted pairs to their slots
    auto run = [&](auto key_tag) {
      using KT = decltype(key_tag);
      kernels::finalize_radix_rows<KT><<<rgrid, kRowThreads, 0, stream.get()>>>(
        view,
        ws,
        n_queries,
        capacity,
        static_cast<unsigned long long>(sink.max_k),
        positions,
        one_query,
        row_offsets.data_handle(),
        n_neighbors.data_handle(),
        status.has_value() ? status->data_handle() : nullptr,
        total_neighbors);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      for (int pos = 0; pos < positions; pos++) {
        if (pos > 0) {
          kernels::finalize_radix_counts<KT>
            <<<rgrid, kRadixThreads, 0, stream.get()>>>(view, ws, pos, one_query);
          RAFT_CUDA_TRY(cudaPeekAtLastError());
        }
        kernels::finalize_radix_pass<KT>
          <<<rgrid, kRadixThreads, 0, stream.get()>>>(view, ws, pos, one_query);
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      }
      kernels::finalize_radix_starts<KT>
        <<<grid(sink_cap, 2048, 8), 256, 0, stream.get()>>>(view, ws, positions, one_query);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      kernels::finalize_radix_out<KT><<<grid(sink_cap, 2048, 8), 256, 0, stream.get()>>>(
        view, ws, positions, row_offsets.data_handle(), indices.data_handle(), out_d, one_query);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    };
    run(uint32_t{});
    if (path != nullptr) {  // the mode and the passes' mask (adjacent words)
      static_assert(kRadixMask == kRadixMode + 1, "path words");
      RAFT_CUDA_TRY(cudaMemcpyAsync(path,
                                    ws.rflags + kRadixMode,
                                    2 * sizeof(unsigned int),
                                    cudaMemcpyDeviceToDevice,
                                    stream.get()));
    }
  }
  // 1. row offsets, statuses, buckets
  kernels::finalize_rows<<<grid(sink_cap, 4 * kRowThreads, 2), kRowThreads, 0, stream.get()>>>(
    view,
    ws,
    n_queries,
    capacity,
    bucket_capacity,
    static_cast<unsigned long long>(sink.max_k),
    best,
    sim,
    best && best_bounds != nullptr,
    one_query,
    gate,
    row_offsets.data_handle(),
    n_neighbors.data_handle(),
    status.has_value() ? status->data_handle() : nullptr,
    total_neighbors);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  if (n_queries == 0) { return; }
  if (sink_cap > 0) {
    // 2. bucket slots, 3. scatter to the buckets
    kernels::finalize_buckets<<<grid(sink_cap, 4 * kRowThreads, 2), kRowThreads, 0, stream.get()>>>(
      view, ws, row_offsets.data_handle(), best, sim, one_query, gate);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    kernels::finalize_scatter<<<grid(sink_cap, 1024, 8), 256, 0, stream.get()>>>(
      view,
      ws,
      best ? ranked_hi : indices.data_handle(),
      best ? ranked_lo : out_d,
      best,
      sim,
      one_query,
      gate);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  // 4. sort the buckets (with the radix path: its long runs of copies of one index), fill the
  // rows that lost pairs
  const int sort_grid = grid(std::max(bucket_capacity, n_queries), kSortThreads / 32, 8);
  if (best) {
    // the copy's buckets (its rows start at their staging offsets); 5. its rows to the output
    kernels::finalize_sort<true><<<sort_grid, kSortThreads, 0, stream.get()>>>(
      view, ws, ws.row_stage, 0, ranked_hi, ranked_lo, view.indices, view.distances, one_query);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    kernels::finalize_best_rows<<<grid(n_queries, 1, 8), 256, 0, stream.get()>>>(
      view,
      ws,
      row_offsets.data_handle(),
      n_queries,
      ranked_hi,
      ranked_lo,
      sim,
      static_cast<unsigned long long>(sink.max_k),
      best_bounds,
      indices.data_handle(),
      out_d,
      one_query);
  } else if (out_d != nullptr) {
    kernels::finalize_sort<true>
      <<<sort_grid, kSortThreads, 0, stream.get()>>>(view,
                                                     ws,
                                                     row_offsets.data_handle(),
                                                     n_queries,
                                                     indices.data_handle(),
                                                     out_d,
                                                     view.indices,
                                                     view.distances,
                                                     one_query);
  } else {
    kernels::finalize_sort<false>
      <<<sort_grid, kSortThreads, 0, stream.get()>>>(view,
                                                     ws,
                                                     row_offsets.data_handle(),
                                                     n_queries,
                                                     indices.data_handle(),
                                                     nullptr,
                                                     view.indices,
                                                     nullptr,
                                                     one_query);
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::neighbors::detail::range
