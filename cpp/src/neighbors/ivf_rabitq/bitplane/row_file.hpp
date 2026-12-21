/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/util/file_io.hpp>

#include <raft/core/error.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resources.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

/** Rows of the build dataset hashed into the index's fingerprint (at most). */
constexpr int64_t kFingerprintRows = 16;

/** The dataset rows the fingerprint samples: evenly spaced, first and last included. */
inline auto fingerprint_row_ids(int64_t n_rows) -> std::vector<int64_t>
{
  const int64_t k = std::min(kFingerprintRows, n_rows);
  std::vector<int64_t> ids;
  for (int64_t i = 0; i < k; i++) {
    const int64_t id = k == 1 ? 0 : i * (n_rows - 1) / (k - 1);
    if (ids.empty() || id != ids.back()) { ids.push_back(id); }
  }
  return ids;
}

/** 64-bit FNV-1a hash of a row's bytes. */
inline auto hash_row(const void* data, size_t bytes) -> uint64_t
{
  const auto* p = static_cast<const unsigned char*>(data);
  uint64_t h    = 0xcbf29ce484222325ULL;
  for (size_t i = 0; i < bytes; i++) {
    h ^= p[i];
    h *= 0x100000001b3ULL;
  }
  return h;
}

/**
 * Rows the exact level reads from a file: one record reader (one persistent descriptor, positional
 * reads, so several host threads can search at once) and a pool of pinned staging buffers.
 */
struct row_file_source {
  row_file_source(const std::string& path,
                  uint64_t offset,
                  uint64_t row_bytes,
                  uint64_t n_rows,
                  bool direct_io,
                  unsigned io_threads)
    : reader(path, offset, row_bytes, n_rows, direct_io, io_threads)
  {
  }

  /** A pinned staging buffer, aligned for O_DIRECT, returned to the pool when released. */
  class lease {
   public:
    lease(row_file_source* owner, std::unique_ptr<raft::pinned_vector<uint8_t, int64_t>> buffer)
      : owner_(owner), buffer_(std::move(buffer))
    {
    }
    lease(const lease&)                    = delete;
    auto operator=(const lease&) -> lease& = delete;
    ~lease()
    {
      if (buffer_) { owner_->release(std::move(buffer_)); }
    }
    [[nodiscard]] auto data() const -> uint8_t* { return align(buffer_->data_handle()); }

   private:
    row_file_source* owner_;
    std::unique_ptr<raft::pinned_vector<uint8_t, int64_t>> buffer_;
  };

  /** A staging buffer of at least `bytes` aligned bytes (from the pool, or newly pinned). */
  auto acquire(raft::resources const& res, uint64_t bytes) -> lease
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      for (auto it = free_.begin(); it != free_.end(); ++it) {
        if (capacity(**it) >= bytes) {
          auto buffer = std::move(*it);
          free_.erase(it);
          return lease(this, std::move(buffer));
        }
      }
    }
    // round up to a power of two (at least 1 MiB) so that a few buffers serve every batch
    uint64_t size = uint64_t{1} << 20;
    while (size < bytes) {
      size *= 2;
    }
    return lease(
      this,
      std::make_unique<raft::pinned_vector<uint8_t, int64_t>>(
        raft::make_pinned_vector<uint8_t, int64_t>(
          res, static_cast<int64_t>(size + cuvs::util::file_record_reader::kAlignment))));
  }

  cuvs::util::file_record_reader reader;

 private:
  static auto align(uint8_t* p) -> uint8_t*
  {
    constexpr uintptr_t a = cuvs::util::file_record_reader::kAlignment;
    return reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(p) + a - 1) / a * a);
  }
  static auto capacity(const raft::pinned_vector<uint8_t, int64_t>& b) -> uint64_t
  {
    auto* p = const_cast<uint8_t*>(b.data_handle());
    return static_cast<uint64_t>(b.size()) - static_cast<uint64_t>(align(p) - p);
  }
  void release(std::unique_ptr<raft::pinned_vector<uint8_t, int64_t>> buffer)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    constexpr size_t kMaxPooled = 4;
    if (free_.size() < kMaxPooled) { free_.push_back(std::move(buffer)); }
  }

  std::mutex mutex_;
  std::vector<std::unique_ptr<raft::pinned_vector<uint8_t, int64_t>>> free_;
};

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
