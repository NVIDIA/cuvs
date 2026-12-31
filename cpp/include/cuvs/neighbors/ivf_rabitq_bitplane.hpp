/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_fp16.h>

#include <cuvs/core/export.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/range_search.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>
#include <istream>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <type_traits>
#include <vector>

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace ivf_rabitq {

/**
 * @defgroup ivf_rabitq_cpp_bitplane_index_params IVF-RaBitQ bit-plane index build parameters
 * @{
 */
/** The random rotation applied before quantization. */
enum class rotation_kind : uint8_t {
  /**
   * A Haar-random orthogonal matrix (QR of a Gaussian matrix, with the signs of the diagonal of R
   * folded into Q), stored in the index and applied with a fixed-order kernel. The failure
   * probabilities of `range_search_params` hold for this rotation.
   */
  haar = 0,
  /**
   * The fast Hadamard transform with Kac's walk of `cuvs::preprocessing::quantize::rabitq`
   * (`rotator_kind::fht_kac`): cheaper to apply and to store, but not Haar distributed. The
   * failure probabilities are then the Haar-model values, not guarantees.
   */
  fht_kac = 1,
};

/** Where an array of the index lives. */
enum class memory_placement : uint8_t {
  /** Device memory. */
  device = 0,
  /**
   * Pinned host memory, which the index allocates and owns (not from the resources' pinned memory
   * resource), read by the kernels through unified addressing: no device memory, one PCIe read per
   * element accessed.
   */
  host = 1,
};

/**
 * The padding of the refine-level records (the levels after the first; see `bitplane_index`).
 *
 * It trades the memory the records take against how fast a search reads them.
 */
enum class record_layout : uint8_t {
  /**
   * Records padded to a multiple of 32 bytes, the sector the device reads, so that a record starts
   * one: the fastest reads. With 2-bit levels and 128 padded dimensions (65 to 128 dimensions) a
   * record takes 64 bytes for 48 bytes of codes and factors (+33%).
   */
  aligned = 0,
  /**
   * Records padded to a multiple of 16 bytes: almost no memory over the codes and factors (48 bytes
   * per row with 2-bit levels and 128 padded dimensions, that is 65 to 128 dimensions; 85 records
   * to a 4 KiB block), slightly slower reads than `aligned`.
   */
  packed = 1,
};

/** Storage type of the level-0 correction factors. */
enum class factor_dtype : uint8_t {
  /** 16 bytes per row. */
  float32 = 0,
  /**
   * 8 bytes per row: fp16 values scaled by a per-list fp32 maximum. The decision bound adds the
   * rounding of the stored values (the error factors are rounded up), so decisions stay rigorous;
   * the slightly wider bound leaves a few more pairs to the next level.
   */
  float16 = 1,
};

/**
 * @brief Build parameters of an IVF-RaBitQ bit-plane index (`bitplane_index`).
 *
 * A bit-plane index stores the RaBitQ codes of `cuvs::preprocessing::quantize::rabitq` (a
 * `bits_per_dim`-bit code per padded dimension of each vector's rotated residual to its IVF list
 * centroid) most significant bits first, split into code levels: level `k` holds the next
 * `level_bits[k]` bits of every dimension, as a bit stream per row. Levels `0..k` together are a
 * valid shorter code (a prefix), and every prefix has its own correction factors. A range search
 * scans level 0 of the probed lists, reads further levels only for the pairs a prefix cannot
 * decide, and reads the vector itself only for the pairs no level decides.
 *
 * Supported metrics: `L2Expanded` (squared Euclidean distance), `InnerProduct` and
 * `CosineExpanded` (`1 - cos`; vectors are normalized before clustering and quantization; a
 * zero-norm query or vector has no cosine and is never in range, as `range_search.hpp` defines).
 *
 * An index holds at most 2^31 - 1 rows of at most 4096 dimensions.
 *
 * See `bitplane_memory` for the memory an index takes.
 */
struct bitplane_index_params : cuvs::neighbors::index_params {
  /** The number of inverted lists (clusters), at most `cuvs::util::kMaxIvfNLists`. */
  uint32_t n_lists = 1024;
  /** The number of code bits per dimension, in [1, 8]. */
  uint32_t bits_per_dim = 6;
  /**
   * The bits of every code level, most significant first; they sum to `bits_per_dim`. Level 0 is
   * the level the search scans: 1, 2 or 4 bits. Later levels: 1 to 4 bits each. Empty: 2-bit
   * levels (e.g. {2, 2, 2} for 6 bits; `bits_per_dim` must then be even). A 1-bit level 0 scans
   * the least data per row (for very large indexes); wider first levels decide more pairs at once.
   */
  std::vector<uint32_t> level_bits;
  /** Storage type of the level-0 factors (the ones every scanned row reads). */
  factor_dtype level0_factors = factor_dtype::float32;
  /**
   * The padding of the refine levels' records (see `record_layout`; `bitplane_index` gives the
   * memory each layout takes and the speed it buys with refine levels in pinned host memory).
   */
  record_layout refine_records = record_layout::aligned;
  /** The number of iterations searching for k-means centers. */
  uint32_t kmeans_n_iters = 20;
  /**
   * The k-means that trains the list centers: balanced (`KMeansBalanced`, the default: cuVS's
   * balanced k-means) or Lloyd's (`KMeans`: standard k-means, whose centers follow the data's
   * clusters: random initial centers from the training sample, at most `kmeans_n_iters`
   * iterations, squared L2 distances for every metric, rows normalized for cosine; rows are then
   * assigned to their nearest center in L2).
   *
   * A search scans level 0 of every list it probes, so its work grows with the sizes of those
   * lists: check the list sizes (`list_sizes()`) of a large index.
   */
  cuvs::cluster::kmeans::kmeans_type kmeans_type =
    cuvs::cluster::kmeans::kmeans_type::KMeansBalanced;
  /** The number of data vectors per cluster used to train the k-means centers (at least 1). */
  uint32_t max_train_points_per_cluster = 256;
  /** The random rotation applied before quantization. */
  rotation_kind rotation = rotation_kind::haar;
  /**
   * Quantize every vector with one pre-estimated scaling factor (faster build). When false, each
   * vector's code is found by a rescale search, which gives slightly tighter codes. See
   * `cuvs::preprocessing::quantize::rabitq::params::use_fast`.
   */
  bool fast_quantize = true;
  /**
   * Seed of the random rotation. The rotation is stored in the index, so searches do not depend on
   * the GPU; a rebuild from the same data and seed can differ, though, on another GPU type (the
   * Gaussian draw depends on the launch geometry) and in the last bits of the k-means centers
   * (which accumulate with atomics).
   */
  uint64_t seed = 12345ULL;
  /**
   * The number of leading code levels (and their factors) kept in device memory; 0 keeps every
   * level there. Level 0 is always in device memory. The other levels and their factors go to
   * pinned host memory, which the refine levels read through unified addressing: they read only
   * the rows of the pairs a level leaves undecided, a small share of the scanned rows.
   */
  uint32_t device_levels = 0;
  /**
   * Placement of the position -> dataset index map (4 bytes per row). On the host, a search reads
   * it, one 4-byte PCIe read each, for the pairs it returns, once for every pair that reaches the
   * exact level (to find its row; with a row file, before the rows are gathered), and, with a
   * sample filter, for the pairs level 0 does not reject.
   */
  memory_placement id_map = memory_placement::device;
  /**
   * The number of rows encoded per batch. The dataset is read in order, batch by batch (a host
   * dataset through two pinned staging buffers), and each batch's codes are written to their list
   * positions. A batch needs about `batch_size * (9 * padded_dim + 2 * dim * sizeof(T) + 64)`
   * bytes of device memory (two fp32 rows and one code byte per dimension, the staged rows, per-row
   * scratch), on top of the index and the k-means trainset (`max_train_points_per_cluster *
   * n_lists * dim * 4` bytes, freed before the index is allocated). Nothing else the build keeps
   * in device memory grows with `n_rows`: the labels of the rows (4 bytes per row) are kept in
   * pinned host memory, and the dataset is read two times (three with fp16 level-0 factors).
   */
  int64_t batch_size = int64_t{1} << 16;
  /**
   * When not empty, the build also writes the dataset to this file in the index's order
   * (`row_order::index`): a cuvs-bench binary file (`.fbin` for float rows, `.f16bin` / `.hbin` for
   * half rows) with a header of two `uint32` (rows, dim), whose row `p` is the dataset row at
   * position `p` (so ids and ground truth computed from it are positions, not dataset ids). Attach
   * it with `row_file{path, 8, io_mode, row_order::index}`. A device dataset is gathered on the
   * device; a host dataset is read in order, as `reorder_rows` reads its input, with its default
   * buffer (a quarter of the available host memory, taken before the index's arrays are allocated,
   * so that refine levels in pinned host memory do not shrink it). The file is written before the
   * index's arrays are allocated, so a build that fails after that leaves the complete file. It is
   * written as `path + ".tmp"`, synced and renamed, so `path` is either complete or untouched.
   *
   * Do not name the dataset's own file: the write would replace it. A host build refuses a `path`
   * (or `path + ".tmp"`) that is the file its dataset is mapped from (same device and inode, read
   * from `/proc/self/maps`); a device build cannot tell where its dataset came from.
   */
  std::string row_file_path;
};
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_cpp_range_search_params IVF-RaBitQ range search parameters
 * @{
 */
/** The kernel of the level-0 scan of a range search. */
enum class scan_kernel : uint8_t {
  /**
   * Chosen per list by the number of the batch's queries probing it: dp4a up to 4 queries, 16-query
   * tensor-core groups up to 16, 32-query groups above when the batch has more than 16 queries (the
   * tensor cores on sm_80 and newer, while their query block fits in shared memory).
   */
  automatic = 0,
  /** Integer dot products (dp4a) on CUDA cores, for groups of up to 8 queries. */
  dp4a = 1,
  /** Integer tensor-core MMA (built for sm_80 and newer), for groups of 16 to 64 queries. */
  mma = 2,
};

/**
 * @brief Search parameters of `ivf_rabitq::range_search`.
 *
 * Every (query, row) pair of a probed list is decided in code levels: a scan of level 0, one
 * refine level per further level for the pairs still undecided, then an exact comparison with the
 * row (see `bitplane_index::update_rows`) for the pairs no code level decides. A search uses
 * `L = n_levels` code levels. At each one, a pair whose estimate misses the radius by more than its
 * error bound is out of range, and one whose estimate is within the radius by more than the bound
 * is in range. With a Haar rotation, the bound of a level fails for a given pair with probability
 * at most `failure_probability / L` per decision side (see `helpers::range_failure_probability`;
 * it is an upper bound because the bound drops the factor sqrt(1 - <o, q>^2)). The probability is
 * over the rotation drawn at build time: for a given index, the pairs whose bounds fail are fixed
 * and may be correlated.
 *
 * With `exact = true` (or `select = range_select::best`), every pair accepted by a code level is
 * also compared with its row: every returned pair is then in range by the exact rule (an fp32 pass
 * with a rigorous rounding margin, fp64 near the radius), and only the pairs a code level rejects
 * remain subject to `failure_probability`. The returned distances are fp32 values computed from
 * the stored rows (fp64 ones for the pairs within the fp32 margin of the radius). Without `exact`,
 * the distances of pairs accepted by a code level are the code estimates.
 */
struct range_search_params : cuvs::neighbors::search_params {
  /**
   * Probability, over the rotation, that a code level decides a given pair on the wrong side of
   * the radius, per decision side; split evenly over the `L` code levels of the search.
   */
  double failure_probability = 1e-5;
  /** Compare every pair accepted by a code level with its row (see above). */
  bool exact = false;
  /**
   * Decision band, in the score units of the metric (those of the radius: the inner product, the
   * cosine distance or the squared distance), at least 0 and finite. With the score s of a pair
   * (larger = closer: the inner product, 1 - the cosine distance, minus the squared distance) and
   * the threshold t of the radius, a code level decides a pair in range when its lower bound is at
   * least t - eta and out of range when its upper bound is below t + eta; a pair that meets both
   * (possible only for eta > 0) is decided by the level's estimate against t. So, subject to
   * `failure_probability`, every returned pair has s >= t - eta and every pair of a probed list
   * that is not returned has s < t + eta, and fewer pairs reach the later levels and the rows: the
   * pairs left undecided shrink as eta grows, and with eta more than every pair's half-width of
   * its last code level's bounds (up to the inward rounding of t - eta and t + eta), none needs its
   * row.
   *
   * The lists are probed as with eta = 0 (the probe rule and its calibrated margins are against t),
   * and the exact comparison with the rows (`exact`, `range_select::best`) stays exact: with it,
   * every returned pair has s >= t, and eta moves both code-level decisions, so pairs within eta
   * below t can be accepted by a code level and then read and rejected at their rows, and pairs
   * within eta above t can be rejected by a code level without a read. The default, 0, decides
   * every pair as before.
   */
  float eta = 0;
  /**
   * Capacity, per query and per buffer, of the buffers of undecided pairs between the levels, at
   * most 2^30. Each of the (at most three) buffers takes 8 bytes per pair, i.e.
   * `24 * band_capacity` bytes per query of a batch; only their per-query counters are
   * initialized. 0 (the default) gives each query of a full batch (`max_batch` queries, at most
   * the call's) an equal share of a quarter of the free workspace, between 2^14 and 2^20 pairs:
   * with 8 GiB free (the default workspace of a 32 GiB GPU), 87381 for batches of 1024 queries,
   * 699050 for 128 and 2^20 for 85 or fewer. A full batch then fits; when the free workspace
   * cannot hold one at 2^14 pairs per query, the call is searched in smaller batches. When the
   * buffers cannot be allocated (the device has less memory than the workspace limit allows), the
   * share is halved, down to 2^14 pairs, and then the batches, at the cost of more `incomplete`
   * queries. An explicit `band_capacity` is used as given (the batches are as large as a quarter
   * of the free workspace holds).
   *
   * A query whose pairs overflow one of its buffers is reported `range_status::incomplete` and
   * its row is not written; the counters keep counting past the capacity, and the owning form
   * searches such queries again with the capacity they need.
   */
  int64_t band_capacity = 0;
  /**
   * The most queries planned and scanned at once (0: automatic). A call is split into batches;
   * the answer does not depend on the batch size. Smaller batches take less workspace: the band
   * buffers (`24 * band_capacity` bytes per query, with an explicit `band_capacity`) and the probe
   * plan (about `12 * ceil(batch / group) * (n_rows / 128 + n_lists) + 8 * batch * n_lists` bytes,
   * with `group` the work group of the lists probed by the most queries: 32 for a batch of more
   * than 16 queries with the automatic kernel; see `bitplane_memory`).
   *
   * With `exact_regroup`, rows in device memory, `range_select::any` and no cap (`max_k` 0), a
   * batch of at least 64 queries also sets up a regroup of the pairs of its exact level by row, so
   * that the pairs of one row are decided close together and their row is read from the L2 cache:
   * `8 * band_capacity` bytes per query of the batch when the index has no refine levels (with
   * refine levels the regroup takes a buffer they have consumed), and 16 bytes per 512 rows of the
   * index (see `bitplane_memory`). The device takes it only when the exact level's pairs read
   * enough rows (below that, the regroup costs more than it saves), with no host synchronization.
   * The answer is the same either way; a batch whose regroup cannot be allocated or launched (it is
   * one cooperative kernel launch), and a call on a stream being captured into a CUDA graph, read
   * the exact level's pairs query by query.
   */
  int64_t max_batch = 0;
  /**
   * Pairs to reserve for the first round of the owning form (0: 65536 per query, at most what one
   * call can stage with its output slots: the free workspace, less 25 bytes per query and 3088,
   * over 52 bytes per pair, 76 with `range_select::best`); the rows past it are searched again with
   * their exact counts. The owning form's workspace: see "Owning output" in
   * `cuvs/neighbors/range_search.hpp`.
   */
  int64_t capacity_hint = 0;
  /**
   * The kernel of the level-0 scan (a tuning knob for benchmarks; every choice returns the same
   * answer). An explicit kernel scans every list with it.
   */
  scan_kernel kernel = scan_kernel::automatic;
  /**
   * Queries per work group of the level-0 scan (0: chosen per list with `scan_kernel::automatic`,
   * from the batch size otherwise): 1, 2, 4 or 8 for `scan_kernel::dp4a`; 16, 32 or 64 for
   * `scan_kernel::mma`. An explicit group applies to every list.
   */
  uint32_t scan_group_size = 0;
  /**
   * At most `max_k` pairs per query (0, the default: no cap). See "Result cap" in
   * `cuvs/neighbors/range_search.hpp`: a query with more pairs gets a row of `max_k` of them (see
   * `select`) and the status `range_status::truncated`.
   */
  int64_t max_k = 0;
  /**
   * Which pairs a capped row holds (see `cuvs::neighbors::range_select`): any `max_k` (the
   * default), or the `max_k` best, sorted from the best (every row is then sorted that way, also
   * without a cap). The best are ranked by exact distances: with `best`, the returned pairs are
   * compared with their rows, as with `exact` (they are in range by the exact rule). Under a cap,
   * with refine levels (an index of one code level reads the rows of every accepted pair), the
   * code levels also refine the pairs they accept, and before the exact level a query keeps only
   * the pairs that can rank among its `max_k` best: B is the `max_k`-th largest lower bound
   * of its accepted pairs (in score form, larger is better), and a pair whose upper bound is below
   * B, by more than the exact level's rounding, is pruned. It takes no row read (nor a row from a
   * file) and is not staged. Pruning trusts the code levels' bounds as their in-range decisions do
   * (`failure_probability`), and `exact` does not cover it: a pruned pair is never compared with
   * its row. A failed bound can change which pairs rank among the best: a pair among the `max_k`
   * whose lower bound fails (still in range) can push a pruned pair out, and a pruned pair's own
   * upper bound can fail. So the probability of a wrong best row grows with the pairs a query
   * holds before the exact level (each with its bounds' `failure_probability`), not with `max_k`.
   * A query whose pruning dropped one of its best pairs outright (fewer pairs pass than its row) is
   * reported `range_status::incomplete` (its row is not written), and the owning form searches it
   * again without pruning. Every row is ranked by exact distances only without a cap, or with an
   * index of one code level. A pruned accepted pair is counted as in range; see `exact_totals` for
   * the others. Without a cap every pair is decided at its row, and the counts are exact.
   */
  cuvs::neighbors::range_select select = cuvs::neighbors::range_select::any;
  /**
   * With `max_k > 0` and `range_select::any`: decide every candidate of a query, so that its count
   * (`total_neighbors`) is exact. When false (the default), a query that holds `max_k` decided
   * pairs after a code level stops there: its undecided candidates take no refine-level reads, no
   * exact level and no file rows, its row is still `max_k` in-range pairs, and its count is a
   * lower bound (at least `max_k`), reported `truncated`; it is not `incomplete` either, whatever
   * its candidate buffers lost (a caller-owned row of such a query that does not fit the capacity,
   * e.g. every row of a count-only call, is `overflow` with the same lower-bound count; its row
   * size, `max_k`, is exact). Exact counts cost the reads the cap saves. In exact mode every
   * accepted pair is decided at its row, so only the output is saved.
   *
   * With `range_select::best` under a cap: true prunes only accepted pairs before the exact level
   * (the undecided pairs that cannot rank among the best are still decided at their rows, so the
   * counts are exact). When false (the default), undecided pairs are pruned too: a query that
   * loses one has a lower-bound count (at least `max_k`) and is `truncated`. A query whose
   * candidate buffers lost pairs is `incomplete` either way (they may be among its best).
   */
  bool exact_totals = false;
  /**
   * Regroup the exact level's pairs by row (see `max_batch`), so that the pairs of one row are
   * decided close together and their row is read from the L2 cache. Off (the default): a search
   * takes the plain exact level, with no regroup launch and no regroup workspace (the workspace
   * estimate's `regroup_bytes` is 0). On, it applies where `max_batch` describes (rows in device
   * memory, `range_select::any`, no cap, batches of at least 64 queries, a stream not being
   * captured), as one cooperative kernel launch per batch whose device decides whether the batch's
   * exact level reads enough rows to regroup them. Enable it when one search at a time runs on the
   * device with batches of at least 64 queries: it pays at large radii (1.045-1.18x faster at about
   * 10,000 neighbors per query with batches of 128 and 1,024 queries on deep-10M and wiki_all-10M;
   * not measured with batches of 64). When several searches share the device on other streams, it
   * may cost about 1-2% at small radii (10 neighbors per query, four concurrent searches; within
   * the noise of that measurement), possibly because its cooperative launch needs room for every
   * block on the device at once. The answer is the same either way.
   */
  bool exact_regroup = false;
  /**
   * Optional output (empty, the default: none): the number of in-range pairs of every query
   * [n_queries], on the device (a lower bound for `incomplete` queries, which may vary between
   * runs, and for truncated ones without `exact_totals`). The view must outlive the call; both the
   * caller-owned and the owning forms fill it.
   */
  raft::device_vector_view<int64_t, int64_t> total_neighbors{};
  /**
   * Optional output of the owning form (empty, the default: none): the status of every query
   * [n_queries], on the device: `complete`, or `truncated` under a cap (see "Owning output" in
   * `cuvs/neighbors/range_search.hpp`; without `exact_totals`, a truncated query's count may be
   * exactly `max_k`). The view must outlive the call. The caller-owned form takes its statuses as
   * an argument, and rejects this field.
   */
  raft::device_vector_view<cuvs::neighbors::range_status, int64_t> query_status{};
};
/**
 * @}
 */

static_assert(std::is_aggregate_v<bitplane_index_params>);
static_assert(std::is_aggregate_v<range_search_params>);

/**
 * @defgroup ivf_rabitq_cpp_bitplane_index IVF-RaBitQ bit-plane index
 * @{
 */
namespace detail::bitplane {
struct row_file_source;
struct level_file_source;
}  // namespace detail::bitplane

/**
 * @brief How a search reads data that is not in device memory: the exact level's rows attached
 * from a file (`row_file`), and the refine levels read from a level file (`level_file`, with
 * `buffered` or `direct`; its `host_levels` are read into pinned host memory as `pinned` reads a
 * row file).
 *
 * `pinned`: the data is in pinned host memory owned by the index, which the kernels read through
 * unified addressing (one PCIe read per element accessed). A file is read into it when it is
 * attached, with `O_DIRECT` where the file system supports it (so that it does not fill the page
 * cache); a search reads nothing from the file.
 *
 * `buffered`: a search reads the rows (or records) it needs from the file through the page cache,
 * without readahead (`POSIX_FADV_RANDOM`: a read reads only its pages, the same device bytes as
 * `direct`), on the reader team, into pinned staging buffers.
 *
 * `direct`: as `buffered`, but the reads bypass the page cache (`O_DIRECT`, where the file system
 * supports it; buffered reads otherwise).
 *
 * The modes trade RAM for latency and its predictability. `pinned` holds the whole data in pinned
 * RAM, and a search takes as long cold as warm. `buffered` holds what the page cache keeps
 * (reclaimable, shared with every other process): rows that repeated or overlapping queries need
 * again come from RAM, so a warm cache is much faster than a cold one, and every row read costs
 * one more copy, from the page cache to the staging buffer. `direct` holds nothing: every row
 * comes from the drive, cold or warm. A measurement of `buffered` is cold or warm and should say
 * which (drop the page cache before a cold run); `direct` is the drive's worst case. Every mode
 * gives the same answers. With `buffered`, every reader thread reads through a descriptor of its
 * own: a file is open up to `io_threads` more times while it is attached (fewer when the process
 * is near its limit of open descriptors, `RLIMIT_NOFILE`, and none with one thread; see
 * `cuvs::util::file_record_reader`).
 */
enum class io_mode : uint8_t {
  pinned   = 0,  ///< pinned host memory owned by the index (a file is read into it when attached)
  buffered = 1,  ///< reads through the page cache
  direct   = 2,  ///< reads that bypass the page cache (`O_DIRECT`)
};

/**
 * @brief The order of the rows attached to an index for its exact level.
 *
 * `dataset`: row `i` is the dataset's row `i`, in the order the index was built from.
 *
 * `index`: row `p` is the row at the index's position `p` (`indices()[p]` in the dataset).
 *
 * Both orders give the same answers. The positions go list by list, so in the index's order the
 * rows of a list are contiguous, and the rows a batch takes from a list share pages and coalesce
 * into fewer reads: with rows much smaller than a page on file, this cuts the exact level's reads.
 * `build` writes an index-ordered file (`bitplane_index_params::row_file_path`), and `reorder_rows`
 * writes one from a dataset-order file; `row_positions` finds the rows of dataset ids in it.
 */
enum class row_order : uint8_t {
  dataset = 0,  ///< row i is the dataset's row i
  index   = 1,  ///< row p is the index's position p
};

/**
 * @brief A file holding the rows of a bit-plane index, for its exact level (see
 * `bitplane_index::update_rows`).
 *
 * The file holds the dataset rows the index was built from, raw, row-major, `dim` elements of the
 * index's row type per row, in build order or in the index's order (`order`): `size() * dim()`
 * contiguous elements from byte `offset` on. The file may hold other data before and after them, so
 * an index built from a range of rows of a larger file reads them in place: for rows `[r0, r0 + n)`
 * of a cuvs-bench `.fbin` / `.f16bin` / `.hbin` file, `offset` is
 * `cuvs::util::read_bin_file_header(path, sizeof(T)).data_offset + r0 * dim * sizeof(T)`. The
 * build's row fingerprint catches most wrong offsets (see `bitplane_index::update_rows`).
 */
struct row_file {
  /** The file; opened when attached, and never written into a serialized index. */
  std::string path;
  /** Byte offset of the first row (a multiple of the element size). */
  uint64_t offset = 0;
  /** How the rows are read (see `io_mode`): through the page cache by default. */
  ivf_rabitq::io_mode io_mode = ivf_rabitq::io_mode::buffered;
  /** The order of the rows in the file (see `row_order`). */
  row_order order = row_order::dataset;
  /**
   * The most threads that read the rows of one search call, each with one read in flight (with
   * `io_mode::pinned`: the rows of the attach): the searching thread and `io_threads - 1` threads
   * of the row file's reader, started on its first gather of several reads and kept with it (with
   * `io_mode::pinned`, only during the attach). Concurrent searches share the reader's threads.
   * 0 (the default) picks `cuvs::util::file_record_reader::default_io_threads()`: four times the
   * hardware threads, between 16 and 64 (an NVMe drive reaches its rate of small random reads only
   * with many in flight).
   */
  uint32_t io_threads = 0;
};

/**
 * @brief A file holding the refine levels of a bit-plane index (see `write_level_file` and
 * `bitplane_index::update_levels`).
 *
 * The file holds every refine level (levels 1, 2, ...) of one index, byte for byte the records the
 * index keeps in memory (see `bitplane_index_params::refine_records`): a 4 KiB header, then each
 * level's array in level order (whole 4 KiB blocks of records, in position order). No record
 * straddles a block, so a refine level reads one 4 KiB page for each record it needs.
 *
 * The levels are placed in level order: levels [0, `device_levels`) in device memory, the next
 * `host_levels` in pinned host memory (read from the file when it is attached), and the rest read
 * from the file while searching. A level file is a capacity option, not a speed option: use it when
 * the refine levels do not fit in host RAM. Refine-level reads are not pruned, so a search reads
 * far more from the drive. It frees the pinned host memory of the levels it serves. `host_levels`
 * makes it a middle tier: the leading refine levels stay in pinned host memory and only the later
 * ones, which see fewer pairs, are read from the drive.
 *
 * Building and loading: the build keeps every level in memory, the levels past `device_levels` in
 * pinned host memory (`bitplane_memory` estimates them: at a billion rows of 96 dimensions with
 * levels {2,2,2}, the two refine levels take 2 x 64 GB with aligned records, 2 x 48 GB packed), so
 * the build host must be able to pin them. Write the level file there (`write_level_file`) and the
 * index (`serialize`); a search host that cannot pin the levels loads the index with
 * `deserialize(res, path, &index, device_levels, id_map, level_file{...})`, which allocates only
 * its `host_levels`.
 */
struct level_file {
  /** The file; opened when attached, and never written into a serialized index. */
  std::string path;
  /**
   * How the levels on the file are read while searching (see `io_mode`): `buffered` (the default)
   * or `direct`. The levels kept in pinned host memory are given by `host_levels`.
   */
  ivf_rabitq::io_mode io_mode = ivf_rabitq::io_mode::buffered;
  /**
   * The most threads that read the records of one refine level of a search, each with one read in
   * flight: the searching thread and `io_threads - 1` threads of the level file's reader, started
   * on its first gather of several reads and kept with it, and shared by concurrent searches; also
   * the threads that read the `host_levels` when the file is attached. 0 (the default) picks
   * `cuvs::util::file_record_reader::default_io_threads()`.
   */
  uint32_t io_threads = 0;
  /**
   * The number of refine levels after `device_levels` kept in pinned host memory, in
   * [0, n_levels - device_levels]: they are read from the file into it when it is attached (once,
   * in one pass with `O_DIRECT` where the file system supports it, so that they do not fill the
   * page cache), and the levels after them are read from the file while searching, by `io_mode`. 0
   * (the default) reads every refine level from the file while searching; `n_levels -
   * device_levels` keeps every refine level in pinned host memory, and the file is closed once they
   * are read.
   */
  uint32_t host_levels = 0;
};

/**
 * @brief A row of the build dataset that the index checks attached rows (a row file or a view)
 * against (see `bitplane_index::row_fingerprint`).
 */
struct row_sample {
  /** The row's dataset id: its record in a file in `row_order::dataset`. */
  int64_t id = 0;
  /** The row's index position: its record in a file in `row_order::index`. */
  int64_t position = 0;
  /** The 64-bit FNV-1a hash of the row's bytes. */
  uint64_t hash = 0;
};
inline auto operator==(const row_sample& a, const row_sample& b) noexcept -> bool
{
  return a.id == b.id && a.position == b.position && a.hash == b.hash;
}

/**
 * @brief An IVF-RaBitQ index with its codes stored as most-significant-first code levels.
 *
 * Rows are stored list by list ("positions"): the rows of list `l` occupy positions
 * `[list_offsets()[l], list_offsets()[l + 1])`, and `indices()` maps a position to the row's index
 * in the dataset. Code levels and factors are in position order.
 *
 * Level 0, the level every scanned row reads, stores its codes as rows of `level_row_bytes(0)`
 * bytes and its factors apart. Every later level (a refine level, read only for the pairs the
 * levels before it leave undecided) stores one record per row, of `level_record_bytes(k)` bytes:
 * the level's codes (`level_row_bytes(k)` bytes), then its four fp32 factors at the next multiple
 * of 16 bytes, then zero padding to a multiple of 32 bytes (`record_layout::aligned`, the sector
 * the device reads, so that a record starts one) or of 16 bytes (`record_layout::packed`, see
 * `refine_record_layout`). Records are packed whole into 4 KiB blocks (none straddles a block; the
 * tail of a block is zero), so that a refine-level pair reads its record in one request wherever
 * the level is kept (one page of a file); the byte offset of every row is
 * `level_row_offset(k, pos)`.
 *
 * The padding of `aligned` records costs memory: with 2-bit levels and 128 padded dimensions
 * (65 to 128 dimensions) a record takes 64 bytes for 48 bytes of codes and factors (+33%: 10^9
 * rows with two refine levels take 128 GB instead of 96 GB; 96.4 GB with `packed` records). In
 * exchange, with refine levels in pinned host memory, `aligned` records are the fastest to search
 * and `packed` ones slightly slower. See `bitplane_memory` for the memory of an index.
 *
 * The index owns its arrays, in device memory and in pinned host memory (see `memory_placement`):
 * it may outlive the resources it was built or loaded with, and be searched with others. Its
 * device arrays are freed on the stream they were allocated on, so a stream set on those resources
 * must outlive the index.
 *
 * The index does not own the rows its exact level reads: they are attached with `update_rows`
 * (the device-memory build attaches its dataset, as CAGRA keeps its dataset), must outlive every
 * search, and are not serialized; the rows of a row file of `io_mode::pinned` are read into pinned
 * memory the index owns. `update_rows` must not run while the index is searched.
 *
 * @tparam T data type of the rows (`float` or `half`)
 * @tparam IdxT type of the indices in the source dataset
 */
template <typename T, typename IdxT>
struct bitplane_index : cuvs::neighbors::index {
  static_assert(std::is_same_v<IdxT, int64_t>, "IdxT must be int64_t");
  using index_params_type  = ivf_rabitq::bitplane_index_params;
  using search_params_type = ivf_rabitq::range_search_params;
  using index_type         = IdxT;
  using value_type         = T;
  /**
   * The element type of the id map (`indices()`): a dataset index, below 2^31 (an index holds at
   * most 2^31 - 1 rows), in 4 bytes per row. Searches return `IdxT` indices.
   */
  using id_map_type = uint32_t;

  bitplane_index(const bitplane_index&)                    = delete;
  bitplane_index(bitplane_index&&)                         = default;
  auto operator=(const bitplane_index&) -> bitplane_index& = delete;
  auto operator=(bitplane_index&&) -> bitplane_index&      = default;
  ~bitplane_index()                                        = default;

  /** @brief Construct an empty index. */
  explicit bitplane_index(raft::resources const& res);

  /**
   * @brief Construct an index of the given shape, its arrays allocated but not filled.
   *
   * @param[in] res raft resources
   * @param[in] metric distance metric
   * @param[in] n_rows number of rows
   * @param[in] dim dimensionality of the rows
   * @param[in] n_lists number of IVF lists
   * @param[in] level_bits the bits of every code level (see `bitplane_index_params`)
   * @param[in] rotation the random rotation
   * @param[in] level0_factors storage type of the level-0 factors
   * @param[in] device_levels the number of leading levels in device memory (0: every level)
   * @param[in] id_map placement of the position -> dataset index map
   * @param[in] refine_records the padding of the refine levels' records
   * @param[in] allocate_host_levels false: the levels past `device_levels` get no pinned host
   * memory (attach them from a level file with `update_levels` before a search; `deserialize` with
   * a level file does so)
   */
  bitplane_index(raft::resources const& res,
                 cuvs::distance::DistanceType metric,
                 int64_t n_rows,
                 uint32_t dim,
                 uint32_t n_lists,
                 const std::vector<uint32_t>& level_bits,
                 rotation_kind rotation,
                 factor_dtype level0_factors  = factor_dtype::float32,
                 uint32_t device_levels       = 0,
                 memory_placement id_map      = memory_placement::device,
                 record_layout refine_records = record_layout::aligned,
                 bool allocate_host_levels    = true);

  /** Distance metric. */
  [[nodiscard]] auto metric() const noexcept -> cuvs::distance::DistanceType { return metric_; }
  /** Number of indexed rows. */
  [[nodiscard]] auto size() const noexcept -> IdxT { return n_rows_; }
  /** Dimensionality of the rows. */
  [[nodiscard]] auto dim() const noexcept -> uint32_t { return dim_; }
  /** Dimensionality of the codes: `dim` rounded up to a multiple of 64. */
  [[nodiscard]] auto padded_dim() const noexcept -> uint32_t { return padded_dim_; }
  /** Number of IVF lists. */
  [[nodiscard]] auto n_lists() const noexcept -> uint32_t { return n_lists_; }
  /** Code bits per dimension (the sum of `level_bits()`). */
  [[nodiscard]] auto bits_per_dim() const noexcept -> uint32_t { return bits_per_dim_; }
  /** The bits of every code level, most significant first. */
  [[nodiscard]] auto level_bits() const noexcept -> const std::vector<uint32_t>&
  {
    return level_bits_;
  }
  /** Number of code levels. */
  [[nodiscard]] auto n_levels() const noexcept -> uint32_t
  {
    return static_cast<uint32_t>(level_bits_.size());
  }
  /** Bytes of the codes of one row of level `k` (`padded_dim * level_bits()[k] / 8`). */
  [[nodiscard]] auto level_row_bytes(uint32_t k) const noexcept -> uint64_t
  {
    return uint64_t{padded_dim_} * level_bits_[k] / 8;
  }
  /**
   * Bytes between consecutive rows of level `k` within a 4 KiB block.
   *
   * `level_row_bytes(0)` for level 0, the record size for a later level (the level's codes, then
   * 16 bytes of factors at the next multiple of 16 bytes, rounded up to a multiple of 32, or of 16
   * with `record_layout::packed`).
   *
   * @param[in] k the level, below `n_levels()`
   * @return the row stride of the level in bytes
   */
  [[nodiscard]] auto level_record_bytes(uint32_t k) const noexcept -> uint32_t;
  /**
   * Byte offset of position `pos` in the array of level `k` (see `level_data`).
   *
   * @param[in] k the level, below `n_levels()`
   * @param[in] pos the position, below `size()`
   * @return the offset of the row's codes (and, for a refine level, its record) in bytes
   */
  [[nodiscard]] auto level_row_offset(uint32_t k, int64_t pos) const noexcept -> int64_t;
  /**
   * Bytes of the array of level `k`.
   *
   * `size() * level_row_bytes(0)` for level 0, whole 4 KiB blocks of records for a later level.
   *
   * @param[in] k the level, below `n_levels()`
   * @return the size of the level's array in bytes
   */
  [[nodiscard]] auto level_bytes(uint32_t k) const noexcept -> int64_t;
  /** The random rotation. */
  [[nodiscard]] auto rotation() const noexcept -> rotation_kind { return rotation_; }
  /** Storage type of the level-0 factors. */
  [[nodiscard]] auto level0_factor_dtype() const noexcept -> factor_dtype { return f0_dtype_; }
  /**
   * The number of leading levels kept in device memory (the next `host_levels()` are in pinned host
   * memory, and the others on the attached level file).
   */
  [[nodiscard]] auto device_levels() const noexcept -> uint32_t { return device_levels_; }
  /**
   * The number of refine levels after `device_levels()` in pinned host memory: all of them as built
   * or loaded without a level file, the attached level file's `host_levels` with one (the levels
   * after them are read from the file), and 0 before an index loaded without them is attached or
   * after a failed attach.
   */
  [[nodiscard]] auto host_levels() const noexcept -> uint32_t { return host_levels_; }
  /** Placement of the position -> dataset index map. */
  [[nodiscard]] auto id_map_placement() const noexcept -> memory_placement { return id_map_; }
  /** The padding of the refine levels' records. */
  [[nodiscard]] auto refine_record_layout() const noexcept -> record_layout
  {
    return refine_records_;
  }

  /**
   * Device-accessible pointer to the array of level `k` (`level_bytes(k)` bytes).
   *
   * Null for a level read from a level file (`k >= device_levels() + host_levels()` with a level
   * file attached) or not attached yet (`allocate_host_levels = false`, or a failed attach).
   *
   * Level 0's codes [n_rows, level_row_bytes(0)], or a later level's records. The row at position
   * `pos` starts at byte `level_row_offset(k, pos)`; a record holds the level's codes, then its
   * factors. The codes of a row: dimension `d` at bits `[d b, d b + b)` of the row's little-endian
   * bit stream (`b` the level's bits). The level holds bits `[B - P_k, B - P_k + b)` of every
   * `B`-bit code, with `P_k` the bits of levels `0..k`. Level `k`'s code is the prefix of levels
   * `0..k`; its factors are `(f_rescale, f_add, f_error, f_rescale * |y|)` in the score form of the
   * metric (see the developer notes of the implementation).
   */
  [[nodiscard]] auto level_data(uint32_t k) const noexcept -> const uint8_t*
  {
    return level_ptr_[k];
  }
  [[nodiscard]] auto level_data(uint32_t k) noexcept -> uint8_t* { return level_ptr_[k]; }
  /**
   * Device pointer to the fp32 factors of level 0 [n_rows, 4].
   *
   * Null with fp16 level-0 factors. The factors of later levels are in their records (see
   * `level_data`).
   */
  [[nodiscard]] auto level0_factor_data() const noexcept -> const float*
  {
    return f0_dtype_ == factor_dtype::float32 ? factors_.data_handle() : nullptr;
  }
  [[nodiscard]] auto level0_factor_data() noexcept -> float*
  {
    return f0_dtype_ == factor_dtype::float32 ? factors_.data_handle() : nullptr;
  }
  /** fp16 level-0 factors [n_rows, 4] (empty unless `level0_factor_dtype()` is float16). */
  [[nodiscard]] auto level0_factors_half() const noexcept
    -> raft::device_matrix_view<const half, int64_t, raft::row_major>
  {
    return raft::make_const_mdspan(factors0_half_.view());
  }
  [[nodiscard]] auto level0_factors_half() noexcept
    -> raft::device_matrix_view<half, int64_t, raft::row_major>
  {
    return factors0_half_.view();
  }
  /**
   * Per-list scales of the fp16 level-0 factors [n_lists, 4].
   *
   * A stored value times its list's scale is the factor (empty unless `level0_factor_dtype()` is
   * float16).
   */
  [[nodiscard]] auto level0_factor_scales() const noexcept
    -> raft::device_matrix_view<const float, int64_t, raft::row_major>
  {
    return raft::make_const_mdspan(factor0_scales_.view());
  }
  [[nodiscard]] auto level0_factor_scales() noexcept
    -> raft::device_matrix_view<float, int64_t, raft::row_major>
  {
    return factor0_scales_.view();
  }
  /**
   * The arrays of the levels in device memory.
   *
   * The records of the refine levels there in level order (each `level_bytes(k)`, a multiple of
   * 4 KiB), then level 0's codes.
   */
  [[nodiscard]] auto codes() const noexcept -> raft::device_vector_view<const uint8_t, int64_t>
  {
    return raft::make_const_mdspan(codes_.view());
  }
  /** The fp32 factors of level 0 [n_rows * 4] (empty with fp16 level-0 factors). */
  [[nodiscard]] auto factors() const noexcept -> raft::device_vector_view<const float, int64_t>
  {
    return raft::make_const_mdspan(factors_.view());
  }

  /** IVF list centroids [n_lists, dim]. */
  [[nodiscard]] auto centers() noexcept
    -> raft::device_matrix_view<float, int64_t, raft::row_major>;
  [[nodiscard]] auto centers() const noexcept
    -> raft::device_matrix_view<const float, int64_t, raft::row_major>;
  /** Upward-rounded L2 norms of the centroids [n_lists]. */
  [[nodiscard]] auto center_norms() noexcept -> raft::device_vector_view<float, int64_t>;
  [[nodiscard]] auto center_norms() const noexcept
    -> raft::device_vector_view<const float, int64_t>;
  /** Rotated, zero-padded centroids [n_lists, padded_dim]. */
  [[nodiscard]] auto rotated_centers() noexcept
    -> raft::device_matrix_view<float, int64_t, raft::row_major>;
  [[nodiscard]] auto rotated_centers() const noexcept
    -> raft::device_matrix_view<const float, int64_t, raft::row_major>;
  /** First position of every list, and the total [n_lists + 1]. */
  [[nodiscard]] auto list_offsets() noexcept -> raft::device_vector_view<int64_t, int64_t>;
  [[nodiscard]] auto list_offsets() const noexcept
    -> raft::device_vector_view<const int64_t, int64_t>;
  /** Number of rows of every list [n_lists]. */
  [[nodiscard]] auto list_sizes() noexcept -> raft::device_vector_view<uint32_t, int64_t>;
  [[nodiscard]] auto list_sizes() const noexcept
    -> raft::device_vector_view<const uint32_t, int64_t>;
  /** Largest residual norm |x - c_l| of every list, rounded up [n_lists]. */
  [[nodiscard]] auto max_residual_norms() noexcept -> raft::device_vector_view<float, int64_t>;
  [[nodiscard]] auto max_residual_norms() const noexcept
    -> raft::device_vector_view<const float, int64_t>;
  /**
   * Dataset index of the row at every position [n_rows], as `id_map_type` (4 bytes per row).
   *
   * In device memory or (see `id_map_placement`) device-accessible pinned host memory.
   */
  [[nodiscard]] auto indices() noexcept -> raft::device_vector_view<id_map_type, int64_t>;
  [[nodiscard]] auto indices() const noexcept
    -> raft::device_vector_view<const id_map_type, int64_t>;
  /** The Haar rotation matrix [padded_dim, padded_dim] (empty for `rotation_kind::fht_kac`). */
  [[nodiscard]] auto rotation_matrix() noexcept
    -> raft::device_matrix_view<float, int64_t, raft::row_major>;
  [[nodiscard]] auto rotation_matrix() const noexcept
    -> raft::device_matrix_view<const float, int64_t, raft::row_major>;
  /** The `fht_kac` rotator (empty for `rotation_kind::haar`). */
  [[nodiscard]] auto fht_rotator() const noexcept
    -> const cuvs::preprocessing::quantize::rabitq::rotator<float>&;
  [[nodiscard]] auto fht_rotator() noexcept
    -> cuvs::preprocessing::quantize::rabitq::rotator<float>&;
  /** The RaBitQ encoder the codes were made with. */
  [[nodiscard]] auto encoder() const noexcept
    -> const cuvs::preprocessing::quantize::rabitq::encoder&
  {
    return encoder_;
  }
  /**
   * For the build and the deserializer only: the encoder must be the one the codes were made with.
   */
  void set_encoder(const cuvs::preprocessing::quantize::rabitq::encoder& e) { encoder_ = e; }
  /**
   * Bound on the relative floating-point error of the rotation as applied to a vector.
   *
   * The measured orthogonality defect plus rounding, set at build time. It widens every code-level
   * bound slightly, so that floating-point error cannot flip a code decision.
   */
  [[nodiscard]] auto rotation_error() const noexcept -> float { return rotation_error_; }
  /**
   * Set the rotation's error bound (for the build and the deserializer only).
   *
   * A value below the rotation's actual error makes the code-level bounds non-rigorous.
   */
  void set_rotation_error(float e) noexcept { rotation_error_ = e; }

  /**
   * The attached rows [n_rows, dim], if any, in the order `rows_order()`.
   *
   * With a row file of `io_mode::pinned`, the index's own copy of them.
   */
  [[nodiscard]] auto rows() const noexcept
    -> const std::optional<raft::device_matrix_view<const T, int64_t, raft::row_major>>&
  {
    return rows_;
  }
  /**
   * @brief Attach the rows the exact level reads (non-owning; they must outlive every search).
   *
   * The rows are checked as a row file's are (see the `row_file` overload): the rows the build
   * sampled (`row_fingerprint`) must match their hashes at their records in `order`, so rows in the
   * other order fail at a witness. This copies each sampled row to the host (at most 18 copies of
   * one row each, on the stream of `res`, which is synchronized); a search does no checks.
   *
   * @param[in] res raft resources
   * @param[in] rows the dataset rows [n_rows, dim] on device
   * @param[in] order the order of `rows` (see `row_order`)
   */
  void update_rows(raft::resources const& res,
                   raft::device_matrix_view<const T, int64_t, raft::row_major> rows,
                   row_order order = row_order::dataset);
  /**
   * @brief Attach rows in host memory that the device can access (pinned or managed memory).
   *
   * Checked as the device overload checks its rows.
   *
   * @param[in] res raft resources
   * @param[in] rows the dataset rows [n_rows, dim]
   * @param[in] order the order of `rows` (see `row_order`)
   */
  void update_rows(raft::resources const& res,
                   raft::host_matrix_view<const T, int64_t, raft::row_major> rows,
                   row_order order = row_order::dataset);
  /**
   * @brief Read the rows the exact level needs from a file (see `row_file`).
   *
   * The file is opened read-only and checked: it must hold at least
   * `offset + size() * dim() * sizeof(T)` bytes, and the rows the build sampled must match their
   * hashes at their records (`row_fingerprint`: 16 rows and two order witnesses, at their ids in
   * `row_order::dataset`, at their positions in `row_order::index`). This catches most wrong
   * offsets, element types and row permutations (not one that keeps the sampled rows in place), and
   * every file in the wrong order: a dataset-order file attached as `row_order::index` or an
   * index-ordered file attached as `row_order::dataset` fails at a witness.
   *
   * With `io_mode::buffered` or `io_mode::direct` the index keeps its descriptors for its lifetime
   * (with `io_mode::buffered`, one per reader thread; see `io_mode`), and a search gathers the rows
   * of its exact-level pairs from the file (sorted, deduplicated, coalesced into 4 KiB-aligned
   * reads) through pinned staging buffers, once for the whole call (its internal batches share
   * rows); it synchronizes its stream to do so. The index may be searched from several host threads
   * at once (each with its own resources). With `io_mode::pinned` the rows are read into pinned
   * host memory the index owns (`size() * dim() * sizeof(T)` bytes, plus less than 12 KiB), the
   * file is closed, and a search reads them as host rows (`rows()`).
   *
   * Memory (buffered and direct): a call's rows are read in chunks of at most 256 MiB of pinned
   * staging, two at a time (one chunk is read while the previous one is copied and compared), plus
   * 8 bytes per distinct row for the row ids. The pinned buffers come from pinned memory the row
   * file owns; it keeps up to 1 GiB of released buffers for later searches and frees the rest. On
   * the device, the call's exact-level pairs take about 64 bytes each and their queries
   * `4 * padded_dim() + 24` bytes each, together up to a quarter of the free workspace, their
   * buffers' capacities too, except that one internal batch's own pairs may pass it (past the
   * quarter, the pairs so far are decided first, and a row they share with later pairs is read
   * again). While a buffer grows, its old and new allocations coexist for the copy. The queries'
   * buffers grow inside the batch's out-of-memory retry; the pairs' buffers grow after the batch's
   * scan, where an allocation failure fails the call. The two chunks in flight take at most a
   * quarter of the free workspace (each chunk at most 256 MiB).
   *
   * No `update_rows` overload may run while a search of the index runs (a search keeps the row file
   * it started with, but replacing the index's rows races with the search reading them).
   *
   * @param[in] res raft resources
   * @param[in] file the row file
   */
  void update_rows(raft::resources const& res, const row_file& file);
  /** The order of the attached rows (see `row_order`). */
  [[nodiscard]] auto rows_order() const noexcept -> row_order { return rows_order_; }
  /**
   * @brief Attach the refine levels beyond `device_levels()` from a level file (see `level_file`):
   * its `host_levels` into pinned host memory, the levels after them read from the file.
   *
   * The file is opened read-only and checked before the index changes: its header must describe
   * this index (its shape, level schedule and record layout, and the level-0 codes of sampled
   * positions, which tell the build apart), and sampled records of every level past
   * `device_levels()` must match the header's hashes. `io_mode` must be `io_mode::buffered` or
   * `io_mode::direct`, and `host_levels` at most `n_levels() - device_levels()`.
   *
   * The index then drops the levels it held past `device_levels()` (its pinned levels and an
   * attached level file), allocates pinned host memory for exactly the `host_levels` levels and
   * reads them into it, in one pass with `O_DIRECT` where the file system supports it (where it
   * does not, the read goes through the page cache, which counts against a memory cgroup's limit
   * while it runs). If the allocation or the read fails the levels are dropped, and a search fails
   * until a later attach. The peak of pinned memory is the larger of the old and the new levels,
   * not their sum. The levels after the `host_levels` stay on the file, and the index keeps its
   * descriptors (with `io_mode::buffered`, one per reader thread; see `io_mode`): before each
   * refine level that reads a level from the file, a search gathers the records of the level's
   * undecided pairs (their distinct positions, as 4 KiB pages, sorted and coalesced) through pinned
   * staging into device memory, and synchronizes its stream to do so. A later level reuses the
   * records an earlier level gathered for its pairs. Every placement gives the same answers.
   *
   * Memory (buffered and direct), in device memory, per refine level of an internal batch: the
   * records it gathers (one per distinct position of its pairs, for every level it reads from the
   * file), with a position and a slot each, and about 64 bytes per pair for the gather; the records
   * stay until the batch's last refine level, which reuses them. When a level's gather would take
   * more than a quarter of the free workspace, the level runs on ranges of consecutive queries
   * whose pairs fit (each range gathered on its own; later levels then gather their records again).
   * Pinned staging: two buffers of at most 64 MiB, one of pages and one of the records they hold
   * (copied to the device a chunk at a time), from a pool the level file owns.
   *
   * Must not run while a search of the index runs: synchronize the streams of its searches first
   * (the pinned levels are freed at once). Levels in device memory stay there.
   *
   * @param[in] res raft resources
   * @param[in] file the level file
   */
  void update_levels(raft::resources const& res, const level_file& file);
  /**
   * Bytes of pinned host memory the index holds: the `host_levels()` refine levels after
   * `device_levels()` (and 4 KiB for their alignment), a host id map, the rows of an
   * `io_mode::pinned` row file. The staging pools of row and level files are not included.
   */
  [[nodiscard]] auto pinned_bytes() const noexcept -> uint64_t;
  /** The attached level file, if any (used by the search; an implementation detail). */
  [[nodiscard]] auto level_file_data() const noexcept
    -> std::shared_ptr<detail::bitplane::level_file_source>
  {
    return level_file_;
  }
  /**
   * The attached row file, if any (an implementation detail).
   *
   * The search keeps this reference for the whole call.
   */
  [[nodiscard]] auto row_file_data() const noexcept
    -> std::shared_ptr<detail::bitplane::row_file_source>
  {
    return row_file_;
  }
  /**
   * The rows of the build dataset that attached rows (a row file or a view) are checked against.
   *
   * Recorded at build time: 16 evenly spaced dataset rows, then two order witnesses. The witnesses
   * come from the first position `q` whose row in the index's order (dataset row `indices()[q]`)
   * has other bytes than dataset row `q`: they are the row `indices()[q]` (record `q` in the
   * index's order) and the row `q` (record `q` in dataset order). Record `q` of a file in the other
   * order holds the other row, so a file in the wrong order always fails the check (up to a 64-bit
   * hash collision), duplicated rows or not. The build records no witnesses only when no such
   * position exists: then both orders are the same file, byte for byte.
   */
  [[nodiscard]] auto row_fingerprint() const noexcept -> const std::vector<row_sample>&
  {
    return row_fingerprint_;
  }
  /** For the build and the deserializer only: an empty fingerprint disables the check. */
  void set_row_fingerprint(std::vector<row_sample> fingerprint)
  {
    row_fingerprint_ = std::move(fingerprint);
  }

 private:
  /** Device-accessible base pointers of every level's codes and factors and of the id map. */
  void set_pointers();
  /** The pinned host arrays and the pinned memory resource they come from, owned together. */
  struct pinned_arrays;

  cuvs::distance::DistanceType metric_ = cuvs::distance::DistanceType::L2Expanded;
  int64_t n_rows_                      = 0;
  uint32_t dim_                        = 0;
  uint32_t padded_dim_                 = 0;
  uint32_t n_lists_                    = 0;
  uint32_t bits_per_dim_               = 0;
  std::vector<uint32_t> level_bits_;
  std::vector<uint8_t*> level_ptr_;
  id_map_type* ids_ptr_         = nullptr;
  rotation_kind rotation_       = rotation_kind::haar;
  factor_dtype f0_dtype_        = factor_dtype::float32;
  uint32_t device_levels_       = 0;
  uint32_t host_levels_         = 0;
  memory_placement id_map_      = memory_placement::device;
  record_layout refine_records_ = record_layout::aligned;
  float rotation_error_         = 0;
  raft::device_matrix<float, int64_t, raft::row_major> centers_;
  raft::device_vector<float, int64_t> center_norms_;
  raft::device_matrix<float, int64_t, raft::row_major> rotated_centers_;
  raft::device_vector<int64_t, int64_t> list_offsets_;
  raft::device_vector<uint32_t, int64_t> list_sizes_;
  raft::device_vector<float, int64_t> max_residual_norms_;
  raft::device_vector<id_map_type, int64_t> indices_;
  raft::device_vector<uint8_t, int64_t> codes_;
  raft::device_vector<float, int64_t> factors_;
  std::shared_ptr<pinned_arrays> pinned_;
  raft::device_matrix<half, int64_t, raft::row_major> factors0_half_;
  raft::device_matrix<float, int64_t, raft::row_major> factor0_scales_;
  raft::device_matrix<float, int64_t, raft::row_major> rotation_matrix_;
  cuvs::preprocessing::quantize::rabitq::rotator<float> fht_rotator_;
  cuvs::preprocessing::quantize::rabitq::encoder encoder_;
  std::optional<raft::device_matrix_view<const T, int64_t, raft::row_major>> rows_;
  std::shared_ptr<detail::bitplane::row_file_source> row_file_;
  std::shared_ptr<detail::bitplane::level_file_source> level_file_;
  std::shared_ptr<pinned_arrays> pinned_rows_;  ///< the rows of an `io_mode::pinned` row file
  row_order rows_order_ = row_order::dataset;
  std::vector<row_sample> row_fingerprint_;
};
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_cpp_bitplane_memory IVF-RaBitQ bit-plane index memory
 * @{
 */
/** Where a code level of a bit-plane index is while searching (see `bitplane_memory`). */
enum class level_placement : uint8_t {
  device = 0,  ///< device memory
  host   = 1,  ///< pinned host memory, read by the kernels through unified addressing
  file   = 2,  ///< a level file, read while searching (see `level_file`)
};

/** The memory a bit-plane index takes (see `bitplane_memory`). */
struct bitplane_memory_estimate {
  /** One code level. */
  struct level {
    uint32_t bits         = 0;  ///< code bits per dimension
    uint64_t code_bytes   = 0;  ///< n_rows * padded_dim * bits / 8
    uint64_t factor_bytes = 0;  ///< n_rows * 16 (or 8 for fp16 level-0 factors)
    /**
     * Levels after the first: the rest of their records (the padding of every record and the
     * tails of the 4 KiB blocks; see `bitplane_index::level_record_bytes`). 0 for level 0. With
     * 2-bit levels and 128 padded dimensions (65 to 128 dimensions) it is a third of the codes and
     * factors (`n_rows * 16` bytes per level).
     */
    uint64_t padding_bytes = 0;
    /**
     * Bytes per row: `padded_dim * bits / 8` for level 0, the record size for later levels (see
     * `bitplane_index_params::refine_records`).
     */
    uint32_t record_bytes = 0;
    /** Where the level is: device memory, pinned host memory or a level file. */
    level_placement placement = level_placement::device;
  };
  std::vector<level> levels;
  /**
   * Device memory of the index: levels in device memory (codes, factors and record padding),
   * lists, centroids, rotation.
   */
  uint64_t device_bytes = 0;
  /**
   * Pinned host memory of the index: the refine levels in pinned host memory (with their record
   * padding), and the id map there.
   */
  uint64_t host_bytes = 0;
  /**
   * The refine levels read from a level file while searching (their arrays, with record padding):
   * the bytes of the file a search can read. 0 without a level file.
   */
  uint64_t file_bytes = 0;
  /** The rows the exact level reads, wherever they are attached (`n_rows * dim * row_size`). */
  uint64_t row_bytes = 0;
  /** Device workspace of one internal batch of a range search. */
  struct search_workspace {
    int64_t batch       = 0;  ///< queries per internal batch
    uint32_t group      = 0;  ///< queries per scan work group of the densest lists (sizes the plan)
    uint64_t band_bytes = 0;  ///< the undecided-pair buffers between the levels
    uint64_t plan_bytes = 0;  ///< the probe plan (sized for every query probing every list)
    uint64_t query_bytes   = 0;  ///< the batch's prepared queries
    uint64_t regroup_bytes = 0;  ///< the exact level's pairs regrouped by row (see below)
    uint64_t total_bytes   = 0;  ///< band_bytes + plan_bytes + query_bytes + regroup_bytes
    /**
     * The owning form's outputs, not in `total_bytes`: those of its first search over the
     * `n_queries` queries, 12 bytes per slot and 25 bytes per query (33 under a cap with
     * `range_select::best`), and those of one later search of some of them, which can run while
     * the first search's rows wait in its slots (while queries that lost candidates are searched
     * again): at most one call's staging of slots (under a cap, `max_k` per query), 12 bytes
     * each, and per query those 25 (33) bytes, 8 more and the query, radius and margin it gathers
     * (4 `dim` + 8 bytes). The first search's slots: under a cap, `max_k` per query; else
     * `capacity_hint`, by default 65536 per query. Except an explicit `capacity_hint`, at most
     * the pairs one call stages with 4 GiB of free workspace (4 GiB less the first search's
     * per-query bytes and 3088, over 52 bytes per pair, 76 with `best`), which is also one call's
     * staging here. While queries that lost candidates are searched again, the rows of every
     * later search until the result is sized are held too (at most 24 bytes per pair, except a
     * sparse search whose copy cannot be allocated, which keeps its slots), beyond the one later
     * search counted here: size the workspace with headroom for them. Past this estimate, a
     * workspace with a limit (the default: a limiting resource) packs the later searches into what
     * is left, in more and smaller searches, or, when what is left cannot hold one query's pairs,
     * stops with that error ("increase the workspace"; with `best` under a cap a query's pairs are
     * clipped to what is left, so it stops only when that is at most `max_k` pairs), while a
     * workspace on a pool without a limit that grows on demand grows past it. See "Owning output"
     * in `cuvs/neighbors/range_search.hpp`.
     */
    uint64_t owning_bytes = 0;
  };
  /**
   * The search workspace, when estimated for search parameters (the second `bitplane_memory`
   * overload). Not included: the staged pairs, 16 bytes per slot while searching (at most the
   * output capacity and half the free workspace at 20 bytes per pair; with `best`, at most
   * `band_capacity` pairs per query, automatic or given, and half the free workspace at 32 bytes
   * per pair, whatever the capacity) and, with `best`, 12 more per slot while sorting them into
   * rows; the caller-owned form's output arrays are the caller's, and the owning form's outputs are
   * its `owning_bytes`.
   */
  std::optional<search_workspace> search;
};

/**
 * @brief The memory a bit-plane index of `n_rows` rows of `dim` dimensions takes with `params`.
 *
 * Example: 10^9 rows of D = 768 in 2^16 lists, `level_bits = {1, 2, 3}`, fp16 level-0 factors,
 * level 0 in device memory and levels 1 and 2 in host memory (`device_levels = 1`):
 * - level 0: 96 GB of codes + 8 GB of factors (device);
 * - level 1: 192 GB + 16 GB + 19.6 GB of record padding (224-byte records, 18 to a 4 KiB block);
 *   level 2: 288 GB + 16 GB + 37.3 GB (320-byte records, 12 to a block) (host);
 * - lists and centroids: about 0.4 GB (device); the id map: 4 GB (device, or host with
 *   `id_map = memory_placement::host`);
 * - fp16 rows: 1.5 TB (attached with `update_rows`).
 *
 * The same 10^9 rows at D = 96 with `level_bits = {2, 2, 2}`: level 0 takes 32 + 16 GB, and each
 * refine level 32 + 16 GB of codes and factors plus 16 GB of record padding (64-byte records),
 * 128 GB for both instead of 96 GB; with `refine_records = record_layout::packed`, 0.19 GB of
 * padding per level (48-byte records, 85 to a 4 KiB block), 96.4 GB for both.
 *
 * With `host_levels`, the placement of a search with a level file (see `level_file`): the first
 * `host_levels` refine levels after `device_levels` in pinned host memory (`host_bytes`), the
 * others read from the file (`file_bytes`). At 10^9 rows of D = 96, `level_bits = {1, 3, 2}`
 * packed and `device_levels = 1`: `host_levels = 1` keeps 64 GB of level 1 in pinned host memory
 * and reads level 2's 48.2 GB from the file; 0 reads both from it.
 *
 * @param[in] n_rows number of rows (at most 2^31 - 1, as for `build`)
 * @param[in] dim dimensionality
 * @param[in] params build parameters
 * @param[in] row_size bytes per element of the rows (2 for half, 4 for float)
 * @param[in] host_levels optional: the refine levels after `device_levels` in pinned host memory,
 *   in [0, n_levels - device_levels], the rest on a level file; default: all of them in pinned host
 *   memory, as built
 * @return the estimate
 */
auto bitplane_memory(int64_t n_rows,
                     uint32_t dim,
                     const bitplane_index_params& params,
                     size_t row_size                     = sizeof(half),
                     std::optional<uint32_t> host_levels = std::nullopt)
  -> bitplane_memory_estimate;

/**
 * @brief The memory of a bit-plane index (see the other overload) and the device workspace of
 * one internal batch of a range search with `search` over `n_queries` queries (assuming a GPU with
 * the tensor-core scan, i.e. sm_80 or newer).
 *
 * The default band capacity is computed for a workspace with 4 GiB free (a search with less free
 * workspace has smaller default buffers).
 *
 * `search_workspace::regroup_bytes` is the exact level's regroup by row (see
 * `range_search_params::exact_regroup`): with `exact_regroup`, an uncapped `range_select::any` and
 * batches of at least 64 queries, 8 bytes per slot of one undecided-pair buffer when the index has
 * no refine levels (with refine levels the regroup takes a buffer they have consumed) and 16 bytes
 * per 512 rows, rounded up to 256 bytes each; else 0. It assumes rows in device memory and a stream
 * that is not being captured into a CUDA graph (otherwise there is no regroup). The workspace is
 * allocated whenever these hold, also for a batch whose exact level the device then decides query
 * by query.
 *
 * Example: 10^9 rows of D = 128 in 2^16 lists and the default search parameters: batches of
 * 1024 queries (the lists probed by more than 16 of them in groups of 32) take about 1.1 GB of
 * band buffers and 3.6 GB of probe plan; with `max_batch = 128`, 1.1 GB (a larger share of the
 * band budget per query) and 0.45 GB.
 *
 * @param[in] n_rows number of rows
 * @param[in] dim dimensionality
 * @param[in] params build parameters
 * @param[in] search search parameters
 * @param[in] n_queries queries per call
 * @param[in] row_size bytes per element of the rows (2 for half, 4 for float)
 * @param[in] host_levels optional: the refine levels after `device_levels` in pinned host memory
 *   (see the other overload); default: all of them
 * @return the estimate, with `search` set
 */
auto bitplane_memory(int64_t n_rows,
                     uint32_t dim,
                     const bitplane_index_params& params,
                     const range_search_params& search,
                     int64_t n_queries,
                     size_t row_size                     = sizeof(half),
                     std::optional<uint32_t> host_levels = std::nullopt)
  -> bitplane_memory_estimate;
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_cpp_bitplane_index_build IVF-RaBitQ bit-plane index build
 * @{
 */
/**
 * @brief Build a bit-plane index from a dataset in device memory, and attach it as the index's
 * rows.
 *
 * Usage example:
 * @code{.cpp}
 *   using namespace cuvs::neighbors;
 *   ivf_rabitq::bitplane_index_params params;
 *   params.metric       = cuvs::distance::DistanceType::InnerProduct;
 *   params.n_lists      = 4096;
 *   params.bits_per_dim = 6;
 *   params.level_bits   = {2, 2, 2};
 *   auto index = ivf_rabitq::build(res, params, dataset);
 * @endcode
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset a row-major matrix [n_rows, dim] on device; it must outlive the index's
 *   searches (or be replaced with `update_rows`)
 * @return the index; row `i` of `dataset` has index `i`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
           raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
  -> cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>;

/** @brief Build a bit-plane index from half-precision device rows (see the float overload). */
auto build(raft::resources const& res,
           const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
           raft::device_matrix_view<const half, int64_t, raft::row_major> dataset)
  -> cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>;

/**
 * @brief Build a bit-plane index from a dataset in host memory (for example an mmap of a file).
 *
 * The dataset is read once in order for the labels and once for the codes (twice with fp16 level-0
 * factors), in batches of `params.batch_size` rows staged through pinned buffers; only the codes
 * and factors are kept. No rows are attached: call `update_rows` before searching. The levels past
 * `device_levels` are pinned host memory during the build (see `level_file` for that build-host
 * requirement).
 *
 * @param[in] res raft resources
 * @param[in] params build parameters
 * @param[in] dataset a row-major matrix [n_rows, dim] on host
 * @return the index; row `i` of `dataset` has index `i`
 */
auto build(raft::resources const& res,
           const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
           raft::host_matrix_view<const float, int64_t, raft::row_major> dataset)
  -> cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>;

/** @brief Build a bit-plane index from half-precision host rows (see the float overload). */
auto build(raft::resources const& res,
           const cuvs::neighbors::ivf_rabitq::bitplane_index_params& params,
           raft::host_matrix_view<const half, int64_t, raft::row_major> dataset)
  -> cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>;
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_cpp_bitplane_serialize IVF-RaBitQ bit-plane index serialize
 * @{
 */
/**
 * @brief Write a bit-plane index to a stream. The attached rows are not written.
 *
 * An index whose refine levels past `device_levels` are not in memory is refused before anything
 * is written: levels read from a level file (`update_levels` with fewer `host_levels` than the
 * refine levels past `device_levels`), never attached (`allocate_host_levels = false`), or dropped
 * by a failed attach. Attach the level file with `host_levels = n_levels - device_levels` first.
 *
 * @param[in] res raft resources
 * @param[out] os the output stream
 * @param[in] index the index
 */
void serialize(raft::resources const& res,
               std::ostream& os,
               const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index);
/** @brief Write a bit-plane index with half-precision rows to a stream. */
void serialize(raft::resources const& res,
               std::ostream& os,
               const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index);
/**
 * @brief Write a bit-plane index to a file. The attached rows are not written.
 *
 * An index whose refine levels are not in memory is refused before the file is opened, so an
 * existing file is left as it is (see the stream overload).
 *
 * @param[in] res raft resources
 * @param[in] filename the file to write
 * @param[in] index the index
 */
void serialize(raft::resources const& res,
               const std::string& filename,
               const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index);
/** @brief Write a bit-plane index with half-precision rows to a file. */
void serialize(raft::resources const& res,
               const std::string& filename,
               const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index);
/**
 * @brief Read a bit-plane index from a stream written by `serialize`. Attach its rows with
 * `update_rows` before searching.
 *
 * With `levels`, the refine levels past `device_levels` come from that level file (see
 * `level_file`) instead of the stream: their arrays in the stream are skipped (their headers
 * checked, their bytes seeked over, or read and dropped where the stream cannot seek), the index
 * allocates no memory for them, and the file is then attached and checked as
 * `bitplane_index::update_levels(res, *levels)` does (its `host_levels` are read from the level
 * file into pinned host memory, at most `n_levels - device_levels` with the `device_levels` used
 * here). A host that cannot pin the refine levels loads an index this way (`pinned_bytes()` then
 * holds only the `host_levels`).
 *
 * @param[in] res raft resources
 * @param[in] is the input stream
 * @param[out] index the index
 * @param[in] device_levels optional: the number of leading levels to keep in device memory (the
 *   others in pinned host memory, or as `levels` places them); default: as serialized
 * @param[in] id_map optional: placement of the id map; default: as serialized
 * @param[in] levels optional: the level file of the index's refine levels past `device_levels`
 *   (there must be at least one)
 */
void deserialize(raft::resources const& res,
                 std::istream& is,
                 cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>* index,
                 std::optional<uint32_t> device_levels   = std::nullopt,
                 std::optional<memory_placement> id_map  = std::nullopt,
                 const std::optional<level_file>& levels = std::nullopt);
/** @brief Read a bit-plane index with half-precision rows from a stream. */
void deserialize(raft::resources const& res,
                 std::istream& is,
                 cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>* index,
                 std::optional<uint32_t> device_levels   = std::nullopt,
                 std::optional<memory_placement> id_map  = std::nullopt,
                 const std::optional<level_file>& levels = std::nullopt);
/**
 * @brief Read a bit-plane index from a file written by `serialize` (see the stream overload).
 *
 * @param[in] res raft resources
 * @param[in] filename the file to read
 * @param[out] index the index
 * @param[in] device_levels optional: the number of leading levels to keep in device memory (the
 *   others in pinned host memory, or as `levels` places them); default: as serialized
 * @param[in] id_map optional: placement of the id map; default: as serialized
 * @param[in] levels optional: the level file of the index's refine levels past `device_levels`
 *   (there must be at least one)
 */
void deserialize(raft::resources const& res,
                 const std::string& filename,
                 cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>* index,
                 std::optional<uint32_t> device_levels   = std::nullopt,
                 std::optional<memory_placement> id_map  = std::nullopt,
                 const std::optional<level_file>& levels = std::nullopt);
/** @brief Read a bit-plane index with half-precision rows from a file. */
void deserialize(raft::resources const& res,
                 const std::string& filename,
                 cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>* index,
                 std::optional<uint32_t> device_levels   = std::nullopt,
                 std::optional<memory_placement> id_map  = std::nullopt,
                 const std::optional<level_file>& levels = std::nullopt);
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_cpp_bitplane_row_files IVF-RaBitQ bit-plane index row files
 * @{
 */

/**
 * @brief Write the rows of a dataset-order row file in the index's order (`row_order::index`).
 *
 * The rows of `in` (in `row_order::dataset`; checked against the build's fingerprint) go to
 * `out_path` as a cuvs-bench binary file: a header of two `uint32` (rows, dim), then the rows of
 * positions 0, 1, ... (what `bitplane_index_params::row_file_path` writes at build). Attach it with
 * `row_file{out_path, 8, io_mode, row_order::index}`. `out_path` is written as
 * `out_path + ".tmp"`, synced and renamed, so it is either complete or untouched. An `out_path`
 * that would replace or truncate the input (`out_path` or `out_path + ".tmp"` is the file of
 * `in.path`: the same device and inode, also through a link) throws before anything is written.
 *
 * Memory and reads: the output is assembled in a host buffer of `floor(buffer_bytes / row bytes)`
 * rows (at least one, at most all of them), one range of positions at a time, and the input is
 * read in order once per range, 64 MiB at a time (with `O_DIRECT` unless `in.io_mode` is
 * `buffered`). On top of the buffer: the 64 MiB input block and a host copy of the id map's inverse
 * (8 bytes per row). The default buffer is a quarter of the host memory available at the call
 * (`MemAvailable`), at least 256 MiB and at most a quarter of the host's memory; pass
 * `buffer_bytes` to bound it further (each halving doubles the passes over the input). An index
 * with refine levels in pinned host memory leaves that much less for the buffer: to reorder the
 * rows of a large index, pass its serialized file instead (the overload below), which reads only
 * the id map.
 *
 * @param[in] res raft resources
 * @param[in] index the index built from the rows
 * @param[in] in the dataset-order row file
 * @param[in] out_path the file to write
 * @param[in] buffer_bytes bytes of the output buffer; 0: a quarter of the available host memory
 *   (at least 256 MiB, at most a quarter of the host's memory)
 */
void reorder_rows(raft::resources const& res,
                  const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index,
                  const cuvs::neighbors::ivf_rabitq::row_file& in,
                  const std::string& out_path,
                  uint64_t buffer_bytes = 0);
/** @brief Write a half-precision dataset-order row file in the index's order. */
void reorder_rows(raft::resources const& res,
                  const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index,
                  const cuvs::neighbors::ivf_rabitq::row_file& in,
                  const std::string& out_path,
                  uint64_t buffer_bytes = 0);
/**
 * @brief Write a dataset-order row file in the order of a serialized index, without loading it.
 *
 * As `reorder_rows` above, for the index serialized at `index_path` (float or half rows, as its
 * file says): its shape, row fingerprint and id map are read, so no level of the index takes device
 * or host memory, and the default buffer is a quarter of the host memory available without them.
 * With wiki_all's 88M rows of 768 dimensions (1,536-byte half rows) on a host with 64 GB of RAM, an
 * index whose two refine levels take 39 GB of pinned memory leaves a buffer of 5.4 GB (25 passes
 * over the 134.5 GB input); its file leaves 15.8 GB (9 passes). On top of the buffer and the 64 MiB
 * input block, the id map and its inverse take 12 bytes per row of host memory (1.06 GB at 88M
 * rows).
 *
 * The file is read up to the header of the level-0 codes, which follow the id map, so a file cut
 * before them is refused. The other fields before the id map are skipped, not checked, and damage
 * past that header is not detected (`deserialize` refuses such a file). An `out_path` that would
 * replace the index file (as the input file above) is refused too, and so is an id map that is not
 * a permutation of the positions, before anything is written.
 *
 * @param[in] res raft resources
 * @param[in] index_path a file written by `serialize`
 * @param[in] in the dataset-order row file of the rows the index was built from
 * @param[in] out_path the file to write
 * @param[in] buffer_bytes bytes of the output buffer; 0: a quarter of the available host memory
 *   (at least 256 MiB, at most a quarter of the host's memory)
 */
void reorder_rows(raft::resources const& res,
                  const std::string& index_path,
                  const cuvs::neighbors::ivf_rabitq::row_file& in,
                  const std::string& out_path,
                  uint64_t buffer_bytes = 0);

/**
 * @brief Write the refine levels of an index to a level file (see `level_file`).
 *
 * Every refine level is written, so the file serves any `device_levels`. The levels must be in
 * memory (device or pinned host memory, not on a level file). `path` is written as
 * `path + ".tmp"`, synced and renamed, so it is either complete or untouched. Attach it with
 * `bitplane_index::update_levels`.
 *
 * @param[in] res raft resources
 * @param[in] index the index
 * @param[in] path the file to write
 */
void write_level_file(raft::resources const& res,
                      const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index,
                      const std::string& path);
/** @brief Write the refine levels of an index with half-precision rows to a level file. */
void write_level_file(raft::resources const& res,
                      const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index,
                      const std::string& path);

/**
 * @brief The index positions of dataset ids: where their rows are in an index-ordered row file.
 *
 * `positions[i]` is the position `p` with `indices()[p] == ids[i]`, or -1 if `ids[i]` is not in
 * the index. One pass over the id map (after a sort of `ids`), on the stream of `res`.
 *
 * @param[in] res raft resources
 * @param[in] index the index
 * @param[in] ids dataset ids [n] (device-accessible)
 * @param[out] positions [n] (device-accessible)
 */
void row_positions(raft::resources const& res,
                   const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index,
                   raft::device_vector_view<const int64_t, int64_t> ids,
                   raft::device_vector_view<int64_t, int64_t> positions);
/** @brief The index positions of dataset ids (half-precision rows). */
void row_positions(raft::resources const& res,
                   const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index,
                   raft::device_vector_view<const int64_t, int64_t> ids,
                   raft::device_vector_view<int64_t, int64_t> positions);
/**
 * @}
 */

/**
 * @defgroup ivf_rabitq_cpp_range_search IVF-RaBitQ bit-plane range search
 * @{
 */
/**
 * @brief Range search into caller-owned buffers (see `cuvs::neighbors` range search contract in
 * range_search.hpp).
 *
 * Probing: with `probe_margins`, list `L` is probed for a query when its gap is within the
 * query's margin (see `cuvs::neighbors::compute_probe_margins`; +inf probes every list). Without
 * them, the certified rule probes every list that can hold a row within the radius (an upper bound
 * from each list's largest residual norm), so probing loses nothing.
 *
 * Stream-ordered, no host synchronization (when the rows are in device-accessible memory and no
 * refine level is read from a level file with `io_mode::buffered` or `io_mode::direct`). Then it
 * can be captured in a CUDA graph after a first (warm-up) call, if the workspace resource is
 * stream-ordered (for example `rmm::mr::cuda_async_memory_resource`). The allocations made during
 * the capture become graph memory nodes, which take their memory from CUDA's graph memory pool, not
 * from the workspace resource's pool: memory that pool keeps from the warm-up call is not available
 * to the graph (`cuda_async_memory_resource` keeps freed memory by default). Before the capture,
 * synchronize the warm-up call, then trim the pool (`cudaMemPoolTrimTo`). A release threshold of 0
 * also works, but then the pool maps freed memory again on every later call (about 2% slower in a
 * benchmark that searches many queries a second time). `cudaDeviceGraphMemTrim` returns the memory
 * of destroyed graphs.
 *
 * @param[in] res raft resources
 * @param[in] params search parameters
 * @param[in] index the bit-plane index (with rows attached)
 * @param[in] queries a row-major matrix [n_queries, dim] on device
 * @param[in] radii one radius per query, or a single radius [n_queries or 1] on device
 * @param[in] probe_margins optional probe margins [n_queries or 1] on device
 * @param[out] row_offsets [n_queries + 1], absolute offsets into `indices`
 * @param[out] indices [capacity] dataset indices of the neighbors
 * @param[out] distances optional [capacity] distances
 * @param[inout] n_neighbors device scalar: on entry the first free slot, on exit the next one
 * @param[out] status optional per-query status [n_queries]
 * @param[in] sample_filter an optional filter of dataset indices (none or a bitset filter)
 */
void range_search(raft::resources const& res,
                  const cuvs::neighbors::ivf_rabitq::range_search_params& params,
                  const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  raft::device_vector_view<const float, int64_t> radii,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_vector_view<int64_t, int64_t> row_offsets,
                  raft::device_vector_view<int64_t, int64_t> indices,
                  std::optional<raft::device_vector_view<float, int64_t>> distances,
                  raft::device_scalar_view<int64_t> n_neighbors,
                  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>>
                    status = std::nullopt,
                  const cuvs::neighbors::filtering::base_filter& sample_filter =
                    cuvs::neighbors::filtering::none_sample_filter{});

/** @brief Range search into caller-owned buffers, half-precision rows (see the float overload). */
void range_search(raft::resources const& res,
                  const cuvs::neighbors::ivf_rabitq::range_search_params& params,
                  const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  raft::device_vector_view<const float, int64_t> radii,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_vector_view<int64_t, int64_t> row_offsets,
                  raft::device_vector_view<int64_t, int64_t> indices,
                  std::optional<raft::device_vector_view<float, int64_t>> distances,
                  raft::device_scalar_view<int64_t> n_neighbors,
                  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>>
                    status = std::nullopt,
                  const cuvs::neighbors::filtering::base_filter& sample_filter =
                    cuvs::neighbors::filtering::none_sample_filter{});

/** @brief Range search into caller-owned buffers with one radius for every query. */
void range_search(raft::resources const& res,
                  const cuvs::neighbors::ivf_rabitq::range_search_params& params,
                  const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  float radius,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_vector_view<int64_t, int64_t> row_offsets,
                  raft::device_vector_view<int64_t, int64_t> indices,
                  std::optional<raft::device_vector_view<float, int64_t>> distances,
                  raft::device_scalar_view<int64_t> n_neighbors,
                  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>>
                    status = std::nullopt,
                  const cuvs::neighbors::filtering::base_filter& sample_filter =
                    cuvs::neighbors::filtering::none_sample_filter{});

/** @brief Range search into caller-owned buffers with one radius, half-precision rows. */
void range_search(raft::resources const& res,
                  const cuvs::neighbors::ivf_rabitq::range_search_params& params,
                  const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  float radius,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_vector_view<int64_t, int64_t> row_offsets,
                  raft::device_vector_view<int64_t, int64_t> indices,
                  std::optional<raft::device_vector_view<float, int64_t>> distances,
                  raft::device_scalar_view<int64_t> n_neighbors,
                  std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>>
                    status = std::nullopt,
                  const cuvs::neighbors::filtering::base_filter& sample_filter =
                    cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Range search into an owning CSR matrix (resized), with one radius per query or one for
 * all.
 *
 * Sizes the output itself: the queries whose rows overflow the first round's output are searched
 * again with exact sizes, and those whose undecided pairs overflow their buffers again with the
 * capacity they need, as often as that capacity grows (a query whose buffers do not fit in the
 * workspace, or need more than 2^30 pairs, is an error). Values are the distances, column indices
 * the dataset indices.
 *
 * Memory (see "Owning output" in `cuvs/neighbors/range_search.hpp`): the result comes from the
 * current device resource, the rest from the workspace. Besides the workspace of the search it
 * runs, the call holds that search's outputs (12 bytes per slot, 25 per query, 33 under a cap
 * with `range_select::best`, and 8 more per query searched again with the query, radius and margin
 * it gathers) and, while a query whose undecided pairs overflowed waits to be searched again, the
 * rows already complete: those of the search over every query in its slots (12 bytes each), those
 * of a later search in 12 bytes per pair, or 12 per slot of that search when they fill at least
 * half of its slots or that copy cannot be allocated; each copy of rows takes 24 bytes per row
 * while it runs. `bitplane_memory` gives the outputs of the first search and of one later search as
 * `search_workspace::owning_bytes`.
 *
 * @param[in] res raft resources
 * @param[in] params search parameters
 * @param[in] index the bit-plane index
 * @param[in] queries a row-major matrix [n_queries, dim] on device
 * @param[in] radii one radius per query, or a single radius [n_queries or 1] on device
 * @param[in] probe_margins optional probe margins [n_queries or 1] on device
 * @param[out] result [n_queries, index.size()]: the neighbors, one CSR row per query
 * @param[in] sample_filter an optional filter of dataset indices (none or a bitset filter)
 */
void range_search(raft::resources const& res,
                  const cuvs::neighbors::ivf_rabitq::range_search_params& params,
                  const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  raft::device_vector_view<const float, int64_t> radii,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter =
                    cuvs::neighbors::filtering::none_sample_filter{});

/** @brief Range search into an owning CSR matrix, half-precision rows (see the float overload). */
void range_search(raft::resources const& res,
                  const cuvs::neighbors::ivf_rabitq::range_search_params& params,
                  const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  raft::device_vector_view<const float, int64_t> radii,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter =
                    cuvs::neighbors::filtering::none_sample_filter{});

/** @brief Range search into an owning CSR matrix with one radius for every query. */
void range_search(raft::resources const& res,
                  const cuvs::neighbors::ivf_rabitq::range_search_params& params,
                  const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  float radius,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter =
                    cuvs::neighbors::filtering::none_sample_filter{});

/** @brief Range search into an owning CSR matrix with one radius, half-precision rows. */
void range_search(raft::resources const& res,
                  const cuvs::neighbors::ivf_rabitq::range_search_params& params,
                  const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index,
                  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                  float radius,
                  std::optional<raft::device_vector_view<const float, int64_t>> probe_margins,
                  raft::device_csr_matrix<float, int64_t, int64_t, int64_t>& result,
                  const cuvs::neighbors::filtering::base_filter& sample_filter =
                    cuvs::neighbors::filtering::none_sample_filter{});

/**
 * @brief Calibrate the probe margins of a bit-plane index on tuning queries.
 *
 * See `cuvs::neighbors::range_calibration_params` for the rule (a split-conformal margin per
 * calibration radius, for a share-of-queries recall target, not a per-query guarantee). The
 * ground truth holds every tuning query's true neighbors within the least selective calibration
 * radius (or beyond), as CSR rows with distances.
 *
 * Memory: besides 4 B per row of the index (the list of every row) and buffers of the queries
 * (centroid scores of up to 1024 queries at a time), the device workspace
 * (`raft::resource::get_workspace_resource`) the calibration takes does not grow with the number of
 * ground-truth pairs: it walks the tuning queries in chunks whose pairs fit half of the workspace
 * still free, at 20 B per pair (the pair's list, its distance and gaps); a query with more pairs
 * than a chunk holds is processed alone in several chunks. The ground truth itself may stay in
 * device-accessible host memory (pinned or managed, e.g. when it does not fit on the device next to
 * the index): the views below may point to it, and every chunk is read from it in place. The result
 * does not depend on the workspace size. Host memory: 8 B per tuning query, and 4 B per tuning
 * query and calibration point (the per-query margins); none per pair.
 *
 * @param[in] res raft resources
 * @param[in] params calibration parameters
 * @param[in] index the bit-plane index
 * @param[in] queries tuning queries [n_queries, dim] on device
 * @param[in] gt_offsets ground-truth CSR row offsets [n_queries + 1], on the device or in
 *   device-accessible host memory
 * @param[in] gt_indices ground-truth dataset indices [gt_offsets[n_queries]], on the device or in
 *   device-accessible host memory
 * @param[in] gt_distances ground-truth distances [gt_offsets[n_queries]], on the device or in
 *   device-accessible host memory
 * @return the calibration
 */
auto calibrate_range(raft::resources const& res,
                     const cuvs::neighbors::range_calibration_params& params,
                     const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                     raft::device_vector_view<const int64_t, int64_t> gt_offsets,
                     raft::device_vector_view<const int64_t, int64_t> gt_indices,
                     raft::device_vector_view<const float, int64_t> gt_distances)
  -> cuvs::neighbors::range_calibration;

/** @brief Calibrate the probe margins of a bit-plane index with half-precision rows. */
auto calibrate_range(raft::resources const& res,
                     const cuvs::neighbors::range_calibration_params& params,
                     const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index,
                     raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
                     raft::device_vector_view<const int64_t, int64_t> gt_offsets,
                     raft::device_vector_view<const int64_t, int64_t> gt_indices,
                     raft::device_vector_view<const float, int64_t> gt_distances)
  -> cuvs::neighbors::range_calibration;

/**
 * @brief Whether a calibration was computed for this index (same metric, lists, dimension and
 * centroids; a calibration with a zero fingerprint fits any index). Reduces over the centroids and
 * synchronizes the stream.
 *
 * @param[in] res raft resources
 * @param[in] calibration the calibration (see `calibrate_range`)
 * @param[in] index the bit-plane index
 * @return whether `calibration` fits `index`
 */
bool is_calibration_of(raft::resources const& res,
                       const cuvs::neighbors::range_calibration& calibration,
                       const cuvs::neighbors::ivf_rabitq::bitplane_index<float, int64_t>& index);
/** @brief Whether a calibration was computed for this index (half-precision rows). */
bool is_calibration_of(raft::resources const& res,
                       const cuvs::neighbors::range_calibration& calibration,
                       const cuvs::neighbors::ivf_rabitq::bitplane_index<half, int64_t>& index);
/**
 * @}
 */

namespace helpers {
/**
 * @defgroup ivf_rabitq_cpp_bitplane_helpers IVF-RaBitQ bit-plane index helpers
 * @{
 */
namespace bitplane_codepacker {
/**
 * @brief Pack per-dimension RaBitQ codes into most-significant-first code levels.
 *
 * `codes` is the layout `cuvs::preprocessing::quantize::rabitq::transform_residuals` writes: one
 * byte per padded dimension holding a `sum(level_bits)`-bit value. Level `k` holds the next
 * `level_bits[k]` bits below the levels before it, as a little-endian bit stream per row
 * (dimension `d` at bits `[d b, d b + b)`, `b = level_bits[k]`), all levels concatenated in level
 * order.
 *
 * @param[in] res raft resources
 * @param[in] codes per-dimension codes [n_rows, padded_dim] on device (`padded_dim` a multiple of
 *   32, data 4-byte aligned)
 * @param[in] level_bits bits of every level (each in [1, 8], summing to at most 8)
 * @param[out] levels [n_rows * padded_dim * sum(level_bits) / 8] on device
 */
void pack(raft::resources const& res,
          raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> codes,
          const std::vector<uint32_t>& level_bits,
          raft::device_vector_view<uint8_t, int64_t> levels);

/**
 * @brief Unpack the leading `n_levels` levels into per-dimension code prefixes (the inverse of
 * `pack` when `n_levels` is every level).
 *
 * @param[in] res raft resources
 * @param[in] levels packed levels as `pack` writes them, on device
 * @param[in] level_bits bits of every level of `levels`
 * @param[in] n_levels number of leading levels to unpack
 * @param[out] codes [n_rows, padded_dim] on device: the prefix of each code (the top
 *   `sum(level_bits[0..n_levels))` bits, as an integer)
 */
void unpack(raft::resources const& res,
            raft::device_vector_view<const uint8_t, int64_t> levels,
            const std::vector<uint32_t>& level_bits,
            uint32_t n_levels,
            raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes);
}  // namespace bitplane_codepacker

/**
 * @brief One-sided failure probability of a code-level decision at error multiplier `eps0`,
 * under a Haar-random rotation.
 *
 * The estimation error of a pair divided by its bound term is at most `sqrt(D - 1) * z`, where `z`
 * is one coordinate of a uniformly random unit vector in `R^(D - 1)`. This returns
 * `P(sqrt(D - 1) z > eps0) = I_{1 - eps0^2 / (D - 1)}((D - 2) / 2, 1 / 2) / 2` (a regularized
 * incomplete beta function).
 *
 * @param[in] eps0 error multiplier
 * @param[in] padded_dim code dimensionality D
 * @return the probability
 */
auto range_failure_probability(double eps0, int64_t padded_dim) -> double;

/**
 * @brief The smallest error multiplier whose one-sided failure probability is at most
 * `probability` (the inverse of `range_failure_probability`, rounded up to 1e-3).
 *
 * @param[in] probability failure probability per decision side, in (0, 0.5)
 * @param[in] padded_dim code dimensionality D
 * @return eps0
 */
auto range_error_multiplier(double probability, int64_t padded_dim) -> double;

/**
 * @}
 */
}  // namespace helpers

}  // namespace ivf_rabitq
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
