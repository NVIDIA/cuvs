/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/util/file_io.hpp>

#include <raft/core/error.hpp>

#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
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
 * reads, so several host threads can search at once) and a pool of pinned staging buffers, which
 * the source allocates from its own pinned memory resource.
 *
 * Pinned memory: the exact level reads a batch's rows in chunks of at most `chunk_bytes_limit()`
 * bytes of staging (256 MiB by default), with two chunks in flight (one read while the previous
 * one is copied and compared), and stages the batch's distinct row ids (8 bytes each) in a third
 * buffer. The pool keeps released buffers of at most 256 MiB, up to 1 GiB in all, for later
 * searches; other buffers are freed when released. A search holds a `shared_ptr` to the source,
 * and so does every lease, so a source outlives the searches that use it.
 */
struct row_file_source : std::enable_shared_from_this<row_file_source> {
  /** The largest staging buffer the pool keeps (bytes), and the default chunk limit. */
  static constexpr uint64_t kMaxPooledBuffer = uint64_t{256} << 20;
  /** The most pinned memory the pool keeps for reuse (bytes). */
  static constexpr uint64_t kMaxPooledBytes = uint64_t{1} << 30;

  row_file_source(const std::string& path,
                  uint64_t offset,
                  uint64_t row_bytes,
                  uint64_t n_rows,
                  bool direct_io,
                  unsigned io_threads)
    : reader(path, offset, row_bytes, n_rows, direct_io, io_threads)
  {
  }
  row_file_source(const row_file_source&)                    = delete;
  auto operator=(const row_file_source&) -> row_file_source& = delete;
  ~row_file_source()
  {
    for (const auto& b : free_) {
      mr_.deallocate_sync(b.raw, b.bytes + kAlignment);
    }
  }

  /** A pinned allocation: `bytes` usable bytes at `data`, aligned for O_DIRECT, within `raw`. */
  struct buffer {
    uint8_t* raw   = nullptr;
    uint8_t* data  = nullptr;
    uint64_t bytes = 0;
  };

  /** A pinned staging buffer, aligned for O_DIRECT, returned to the pool when released. */
  class lease {
   public:
    lease() = default;
    lease(std::shared_ptr<row_file_source> owner, buffer b) : owner_(std::move(owner)), b_(b) {}
    lease(lease&& o) noexcept : owner_(std::move(o.owner_)), b_(std::exchange(o.b_, buffer{})) {}
    auto operator=(lease&& o) noexcept -> lease&
    {
      if (this != &o) {
        reset();
        owner_ = std::move(o.owner_);
        b_     = std::exchange(o.b_, buffer{});
      }
      return *this;
    }
    lease(const lease&)                    = delete;
    auto operator=(const lease&) -> lease& = delete;
    ~lease() { reset(); }
    [[nodiscard]] auto data() const -> uint8_t* { return b_.data; }
    [[nodiscard]] auto size() const -> uint64_t { return b_.bytes; }
    /** Return the buffer to the pool (the caller's copies out of it must be complete). */
    void reset()
    {
      if (b_.raw != nullptr) { owner_->release(b_); }
      b_ = buffer{};
      owner_.reset();
    }

   private:
    std::shared_ptr<row_file_source> owner_;
    buffer b_;
  };

  /**
   * A staging buffer of at least `bytes` bytes, aligned for O_DIRECT: the smallest pooled buffer
   * that holds them, or a new one (a power of two of at least 1 MiB). The source must be held by a
   * `shared_ptr`.
   */
  auto acquire(uint64_t bytes) -> lease
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto best = free_.end();
      for (auto it = free_.begin(); it != free_.end(); ++it) {
        if (it->bytes >= bytes && (best == free_.end() || it->bytes < best->bytes)) { best = it; }
      }
      if (best != free_.end()) {
        const buffer b = *best;
        free_.erase(best);
        pooled_bytes_ -= b.bytes;
        return lease(shared_from_this(), b);
      }
    }
    uint64_t size = uint64_t{1} << 20;
    while (size < bytes) {
      size *= 2;
    }
    // the resource aligns to 256 bytes: over-allocate by one alignment unit
    buffer b;
    b.raw   = static_cast<uint8_t*>(mr_.allocate_sync(size + kAlignment));
    b.data  = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(b.raw) + kAlignment - 1) /
                                        kAlignment * kAlignment);
    b.bytes = size;
    return lease(shared_from_this(), b);
  }

  /** The most staging bytes of one chunk of rows (a test hook: smaller values give more chunks). */
  [[nodiscard]] auto chunk_bytes_limit() const noexcept -> uint64_t
  {
    return chunk_bytes_limit_.load(std::memory_order_relaxed);
  }
  void set_chunk_bytes_limit(uint64_t bytes) noexcept
  {
    chunk_bytes_limit_.store(bytes, std::memory_order_relaxed);
  }
  /** Pinned bytes the pool keeps for reuse. */
  [[nodiscard]] auto pooled_bytes() -> uint64_t
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return pooled_bytes_;
  }

  cuvs::util::file_record_reader reader;

 private:
  static constexpr uint64_t kAlignment = cuvs::util::file_record_reader::kAlignment;
  void release(const buffer& b)
  {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (b.bytes <= kMaxPooledBuffer && pooled_bytes_ + b.bytes <= kMaxPooledBytes) {
        free_.push_back(b);
        pooled_bytes_ += b.bytes;
        return;
      }
    }
    mr_.deallocate_sync(b.raw, b.bytes + kAlignment);
  }

  rmm::mr::pinned_host_memory_resource mr_;
  std::mutex mutex_;
  std::vector<buffer> free_;
  uint64_t pooled_bytes_ = 0;
  std::atomic<uint64_t> chunk_bytes_limit_{kMaxPooledBuffer};
};

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
