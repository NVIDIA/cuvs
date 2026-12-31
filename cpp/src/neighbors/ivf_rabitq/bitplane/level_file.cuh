/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"
#include "row_file.hpp"
#include "row_order.cuh"

#include <cuvs/core/export.hpp>
#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/util/file_io.hpp>

#include <raft/core/copy.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

constexpr uint32_t kLevelFileMagic       = 0x766c7062u;  // "bplv"
constexpr uint32_t kLevelFileVersion     = 1;
constexpr uint64_t kLevelFileHeaderBytes = kRecordBlockBytes;
constexpr int kLevelFileSamples          = 16;

/**
 * The header of a level file, in its first 4 KiB block (zero-padded): the index's shape, level
 * schedule and record layout; where each refine level's array is (whole 4 KiB blocks, in level
 * order after the header); and hashes of sampled positions: level 0's codes (which tell the build
 * apart, and are in device memory in every index) and every refine level's records.
 */
struct level_file_header {
  uint32_t magic         = kLevelFileMagic;
  uint32_t version       = kLevelFileVersion;
  int64_t n_rows         = 0;
  uint32_t dim           = 0;
  uint32_t padded_dim    = 0;
  uint32_t n_levels      = 0;
  uint32_t record_layout = 0;
  uint32_t level_bits[kMaxLevels]{};
  uint64_t level_offset[kMaxLevels]{};  ///< byte offset of level k's array (k >= 1)
  uint64_t level_bytes[kMaxLevels]{};   ///< bytes of level k's array (k >= 1)
  int64_t sample_positions[kLevelFileSamples]{};
  uint32_t n_samples = 0;
  uint32_t reserved  = 0;
  uint64_t level0_hash[kLevelFileSamples]{};
  uint64_t record_hash[kMaxLevels][kLevelFileSamples]{};
};
static_assert(sizeof(level_file_header) <= kLevelFileHeaderBytes);

/**
 * A level file attached to an index: the file as 4 KiB blocks (record b = bytes
 * [4096 b, 4096 b + 4096)), read through a row-file source (one descriptor, a pinned staging pool),
 * and its header. The index reads levels [first_level, n_levels) from it (the levels before
 * first_level, from device_levels on, are its host_levels, in pinned host memory).
 */
struct level_file_source {
  level_file_source(const std::string& path,
                    uint64_t n_blocks,
                    bool direct_io,
                    unsigned io_threads,
                    const level_file_header& h,
                    uint32_t first)
    : blocks(std::make_shared<row_file_source>(
        path, 0, kRecordBlockBytes, n_blocks, direct_io, io_threads)),
      header(h),
      first_level(first)
  {
  }
  /** The most staging bytes of one read of a gather (64 MiB). */
  static constexpr uint64_t kChunkBytes = uint64_t{64} << 20;

  std::shared_ptr<row_file_source> blocks;
  level_file_header header;
  uint32_t first_level;
  /**
   * Refine levels that ran on ranges of their queries (their gather did not fit the workspace
   * budget, see refine_from_file), and the ranges they ran on; for tests and diagnostics.
   */
  std::atomic<uint64_t> split_levels{0};
  std::atomic<uint64_t> query_ranges{0};
  /** Records of each level read through this source (for tests and diagnostics). */
  std::atomic<uint64_t> records_read[kMaxLevels]{};
  /**
   * The most bytes a refine level's gather may take, on top of the quarter of the free workspace (a
   * test hook, as row_file_source's chunk_bytes_limit: smaller values give more query ranges).
   */
  std::atomic<uint64_t> gather_bytes_limit{std::numeric_limits<uint64_t>::max()};
};

/**
 * Test hook: while positive, an attach with host_levels reads the first half of them, then fails
 * as a read error would (and decrements it). Defined in bitplane_index.cu, exported for the
 * unit tests.
 */
CUVS_EXPORT auto level_read_test_failures() noexcept -> std::atomic<int>&;

/** Read the header block of a level file (buffered: one 4 KiB read). */
inline auto read_level_file_header(const std::string& path) -> level_file_header
{
  cuvs::util::file_record_reader reader(path, 0, kLevelFileHeaderBytes, 1, false, 1);
  std::vector<uint8_t> block(kLevelFileHeaderBytes);
  const int64_t id = 0;
  reader.read_records(&id, 1, block.data());
  level_file_header h;
  std::memcpy(&h, block.data(), sizeof(h));
  RAFT_EXPECTS(h.magic == kLevelFileMagic && h.version == kLevelFileVersion,
               "ivf_rabitq bit-plane index: %s is not a level file of this library version",
               path.c_str());
  return h;
}

/** The header of the levels of `index` (the hashes are computed from its arrays). */
template <typename T>
auto make_level_file_header(raft::resources const& res, const bitplane_index<T, int64_t>& index)
  -> level_file_header
{
  auto stream = raft::resource::get_cuda_stream(res);
  level_file_header h;
  h.n_rows        = index.size();
  h.dim           = index.dim();
  h.padded_dim    = index.padded_dim();
  h.n_levels      = index.n_levels();
  h.record_layout = static_cast<uint32_t>(index.refine_record_layout());
  uint64_t off    = kLevelFileHeaderBytes;
  for (uint32_t k = 0; k < h.n_levels; k++) {
    h.level_bits[k] = index.level_bits()[k];
    if (k == 0) { continue; }
    h.level_offset[k] = off;
    h.level_bytes[k]  = static_cast<uint64_t>(index.level_bytes(k));
    off += h.level_bytes[k];
  }
  const auto positions = fingerprint_row_ids(h.n_rows);
  h.n_samples          = static_cast<uint32_t>(positions.size());
  std::vector<uint8_t> row(std::max<uint64_t>(index.level_row_bytes(0), kRecordBlockBytes));
  for (uint32_t i = 0; i < h.n_samples; i++) {
    const int64_t pos     = positions[i];
    h.sample_positions[i] = pos;
    const uint64_t rb0    = index.level_row_bytes(0);
    raft::copy(row.data(), index.level_data(0) + index.level_row_offset(0, pos), rb0, stream);
    raft::resource::sync_stream(res);
    h.level0_hash[i] = hash_row(row.data(), rb0);
    for (uint32_t k = 1; k < h.n_levels; k++) {
      const uint32_t stride = index.level_record_bytes(k);
      RAFT_EXPECTS(index.level_data(k) != nullptr,
                   "ivf_rabitq bit-plane index: refine level %u is not in memory",
                   k);
      raft::copy(row.data(), index.level_data(k) + index.level_row_offset(k, pos), stride, stream);
      raft::resource::sync_stream(res);
      h.record_hash[k][i] = hash_row(row.data(), stride);
    }
  }
  return h;
}

/** Write every refine level of `index` to a level file at `path` (see `write_level_file`). */
template <typename T>
void write_level_file(raft::resources const& res,
                      const bitplane_index<T, int64_t>& index,
                      const std::string& path)
{
  RAFT_EXPECTS(index.n_levels() >= 2,
               "ivf_rabitq write_level_file: the index has no refine levels");
  RAFT_EXPECTS(index.level_file_data() == nullptr,
               "ivf_rabitq write_level_file: the refine levels are read from a level file");
  auto stream               = raft::resource::get_cuda_stream(res);
  const level_file_header h = make_level_file_header(res, index);
  constexpr uint64_t kChunk = uint64_t{64} << 20;
  auto host                 = raft::make_pinned_vector<uint8_t, int64_t>(res, int64_t(kChunk));
  std::vector<uint8_t> block(kLevelFileHeaderBytes, 0);
  std::memcpy(block.data(), &h, sizeof(h));
  staged_output_file out(path);
  out.write(block.data(), block.size(), 0);
  for (uint32_t k = 1; k < h.n_levels; k++) {
    for (uint64_t o = 0; o < h.level_bytes[k]; o += kChunk) {
      const uint64_t len = std::min(kChunk, h.level_bytes[k] - o);
      raft::copy(host.data_handle(), index.level_data(k) + o, len, stream);
      raft::resource::sync_stream(res);
      out.write(host.data_handle(), len, h.level_offset[k] + o);
    }
  }
  out.commit();
}

/**
 * Check a level file's header against `index`: the same shape, level schedule, record layout and
 * array sizes, and level 0's codes (in device memory) at the sampled positions.
 */
template <typename T>
void check_level_file_header(raft::resources const& res,
                             const bitplane_index<T, int64_t>& index,
                             const level_file_header& h,
                             const std::string& path)
{
  auto stream = raft::resource::get_cuda_stream(res);
  bool ok     = h.n_rows == index.size() && h.dim == index.dim() &&
            h.padded_dim == index.padded_dim() && h.n_levels == index.n_levels() &&
            h.record_layout == static_cast<uint32_t>(index.refine_record_layout()) &&
            h.n_samples == fingerprint_row_ids(index.size()).size();
  uint64_t off = kLevelFileHeaderBytes;
  for (uint32_t k = 0; ok && k < h.n_levels; k++) {
    ok = h.level_bits[k] == index.level_bits()[k];
    if (k > 0) {
      ok = ok && h.level_offset[k] == off &&
           h.level_bytes[k] == static_cast<uint64_t>(index.level_bytes(k));
      off += h.level_bytes[k];
    }
  }
  RAFT_EXPECTS(ok,
               "ivf_rabitq bit-plane index: %s is the level file of an index of another shape, "
               "level schedule or record layout",
               path.c_str());
  const auto positions = fingerprint_row_ids(index.size());
  const uint64_t rb0   = index.level_row_bytes(0);
  std::vector<uint8_t> row(rb0);
  for (uint32_t i = 0; i < h.n_samples; i++) {
    RAFT_EXPECTS(h.sample_positions[i] == positions[i],
                 "ivf_rabitq bit-plane index: invalid level file header in %s",
                 path.c_str());
    raft::copy(
      row.data(), index.level_data(0) + index.level_row_offset(0, positions[i]), rb0, stream);
    raft::resource::sync_stream(res);
    RAFT_EXPECTS(hash_row(row.data(), rb0) == h.level0_hash[i],
                 "ivf_rabitq bit-plane index: %s is the level file of another index (the level-0 "
                 "codes of position %lld differ)",
                 path.c_str(),
                 static_cast<long long>(positions[i]));
  }
}

/**
 * Read the pages of level `k` that hold the records at positions `upos` [U] (sorted, unique; host),
 * in chunks of at most kChunkBytes of distinct 4 KiB blocks, and hand each chunk's records to
 * `emit(t0, t1, record)`: `record(t)` points at the record of `upos[t]` in the staging, for
 * t in [t0, t1). A chunk's records take at most its pages' bytes (no record straddles a block).
 */
template <typename Emit>
void read_level_chunks(
  level_file_source& src, uint32_t k, uint32_t stride, const int64_t* upos, int64_t U, Emit&& emit)
{
  const uint32_t per_block   = records_per_block(stride);
  const uint64_t first_block = src.header.level_offset[k] / kRecordBlockBytes;
  src.records_read[k].fetch_add(static_cast<uint64_t>(U), std::memory_order_relaxed);
  const int64_t max_blocks =
    static_cast<int64_t>(level_file_source::kChunkBytes / kRecordBlockBytes);
  auto& reader = src.blocks->reader;
  std::vector<int64_t> blocks;
  std::vector<uint64_t> where;  // the staging offset of each record of the chunk
  int64_t i = 0;
  while (i < U) {
    blocks.clear();
    int64_t j = i;
    for (; j < U; j++) {
      const auto b = static_cast<int64_t>(first_block + row_offset(upos[j], stride, per_block) /
                                                          kRecordBlockBytes);
      if (blocks.empty() || b != blocks.back()) {
        if (static_cast<int64_t>(blocks.size()) == max_blocks) { break; }
        blocks.push_back(b);
      }
    }
    const auto plan = reader.make_plan(blocks.data(), blocks.size());
    auto staging    = src.blocks->acquire(plan.staging_bytes);
    reader.read(plan, staging.data());
    where.resize(static_cast<size_t>(j - i));
    size_t bi = 0;
    for (int64_t t = i; t < j; t++) {
      const int64_t off = row_offset(upos[t], stride, per_block);
      const auto b      = static_cast<int64_t>(first_block + off / kRecordBlockBytes);
      while (blocks[bi] != b) {
        bi++;
      }
      where[t - i] = plan.record_offsets[bi] + off % kRecordBlockBytes;
    }
    emit(i, j, [&](int64_t t) { return staging.data() + where[t - i]; });
    i = j;
  }
}

/** read_level_chunks into host memory `out` (U x stride bytes), record by record in order. */
inline void read_level_records(
  level_file_source& src, uint32_t k, uint32_t stride, const int64_t* upos, int64_t U, uint8_t* out)
{
  read_level_chunks(src, k, stride, upos, U, [&](int64_t t0, int64_t t1, auto&& record) {
    for (int64_t t = t0; t < t1; t++) {
      std::memcpy(out + uint64_t(t) * stride, record(t), stride);
    }
  });
}

/**
 * read_level_chunks into device memory `out` (U x stride bytes): each chunk's records are compacted
 * into one pinned buffer of at most kChunkBytes (from the source's pool) and copied to their place
 * in `out` on the stream of `res`, which is synchronized before the buffer is reused. So a gather
 * takes two pooled pinned buffers of at most kChunkBytes, however many records it reads.
 */
inline void read_level_records_to_device(raft::resources const& res,
                                         level_file_source& src,
                                         uint32_t k,
                                         uint32_t stride,
                                         const int64_t* upos,
                                         int64_t U,
                                         uint8_t* out)
{
  if (U == 0) { return; }
  auto stream  = raft::resource::get_cuda_stream(res);
  auto compact = src.blocks->acquire(
    std::min<uint64_t>(level_file_source::kChunkBytes, static_cast<uint64_t>(U) * stride));
  read_level_chunks(src, k, stride, upos, U, [&](int64_t t0, int64_t t1, auto&& record) {
    for (int64_t t = t0; t < t1; t++) {
      std::memcpy(compact.data() + uint64_t(t - t0) * stride, record(t), stride);
    }
    raft::copy(out + uint64_t(t0) * stride, compact.data(), uint64_t(t1 - t0) * stride, stream);
    raft::resource::sync_stream(res);  // before the compact buffer is written again
  });
}

/**
 * Check the sampled records of levels [first, n_levels) of a level file against its header's
 * hashes (an attach checks every level past device_levels: those it pins too).
 */
inline void check_level_file_records(level_file_source& src,
                                     const std::vector<uint32_t>& strides,
                                     const std::string& path,
                                     uint32_t first)
{
  const auto& h = src.header;
  std::vector<int64_t> pos(h.sample_positions, h.sample_positions + h.n_samples);
  std::vector<int64_t> upos(pos);
  std::sort(upos.begin(), upos.end());
  upos.erase(std::unique(upos.begin(), upos.end()), upos.end());
  for (uint32_t k = first; k < h.n_levels; k++) {
    std::vector<uint8_t> rec(upos.size() * strides[k]);
    read_level_records(
      src, k, strides[k], upos.data(), static_cast<int64_t>(upos.size()), rec.data());
    for (uint32_t i = 0; i < h.n_samples; i++) {
      const auto u = std::lower_bound(upos.begin(), upos.end(), pos[i]) - upos.begin();
      RAFT_EXPECTS(hash_row(rec.data() + u * strides[k], strides[k]) == h.record_hash[k][i],
                   "ivf_rabitq bit-plane index: %s does not hold the records its header describes "
                   "(level %u, position %lld)",
                   path.c_str(),
                   k,
                   static_cast<long long>(pos[i]));
    }
  }
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
