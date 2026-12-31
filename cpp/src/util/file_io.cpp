/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/util/file_io.hpp>

#include "kvikio_io.hpp"

#include <kvikio/file_handle.hpp>

#include <raft/core/logger.hpp>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <vector>

namespace cuvs::util {
namespace {

constexpr size_t kPosixTransferSize = size_t{1} << 30;

/**
 * Held while a reader counts the process's descriptors and opens its team's (once per reader), so
 * that readers whose first reads overlap (the shards of an index) take their budgets one after
 * another from the descriptors that are really free.
 */
auto reader_descriptor_mutex() -> std::mutex&
{
  static std::mutex m;
  return m;
}

struct file_identity {
  dev_t device;
  ino_t inode;
};

file_identity get_file_identity(int fd, const char* description)
{
  struct stat status{};
  RAFT_EXPECTS(::fstat(fd, &status) == 0,
               "Failed to stat %s file descriptor: %s",
               description,
               std::strerror(errno));
  return {status.st_dev, status.st_ino};
}

void expect_matching_file_identity(file_identity expected,
                                   int actual_fd,
                                   const char* actual_description,
                                   const std::string& path)
{
  RAFT_EXPECTS(actual_fd >= 0, "kvikio did not open %s file descriptor", actual_description);

  const auto actual = get_file_identity(actual_fd, actual_description);
  RAFT_EXPECTS(actual.device == expected.device && actual.inode == expected.inode,
               "File path changed while opening %s for kvikio I/O",
               path.c_str());
}

void validate_kvikio_handle_matches_fd(const file_descriptor& fd,
                                       const kvikio::FileHandle& handle,
                                       const std::string& path)
{
  const auto expected = get_file_identity(fd.get(), "source");

  const int buffered_fd = handle.fd(false);
  expect_matching_file_identity(expected, buffered_fd, "kvikio buffered", path);

  const int direct_fd = handle.fd(true);
  if (direct_fd >= 0 && direct_fd != buffered_fd) {
    expect_matching_file_identity(expected, direct_fd, "kvikio direct", path);
  }
}

void validate_kvikio_handles_match(const kvikio::FileHandle& expected,
                                   const kvikio::FileHandle& actual,
                                   const std::string& path)
{
  const auto expected_identity = get_file_identity(expected.fd(false), "stream");

  const int buffered_fd = actual.fd(false);
  expect_matching_file_identity(expected_identity, buffered_fd, "kvikio buffered", path);

  const int direct_fd = actual.fd(true);
  if (direct_fd >= 0 && direct_fd != buffered_fd) {
    expect_matching_file_identity(expected_identity, direct_fd, "kvikio direct", path);
  }
}

off_t checked_posix_offset(uint64_t file_offset, size_t buffer_offset)
{
  RAFT_EXPECTS(buffer_offset <= std::numeric_limits<uint64_t>::max() - file_offset,
               "File offset overflow");
  const uint64_t position = file_offset + buffer_offset;
  RAFT_EXPECTS(position <= static_cast<uint64_t>(std::numeric_limits<off_t>::max()),
               "File offset exceeds the POSIX offset range");
  return static_cast<off_t>(position);
}

void read_large_file_posix(const file_descriptor& fd,
                           void* dest_ptr,
                           size_t total_bytes,
                           uint64_t file_offset)
{
  auto* destination = static_cast<char*>(dest_ptr);
  size_t bytes_read = 0;

  while (bytes_read < total_bytes) {
    const size_t chunk_size = std::min(kPosixTransferSize, total_bytes - bytes_read);
    const off_t position    = checked_posix_offset(file_offset, bytes_read);
    ssize_t result          = 0;
    do {
      result = ::pread(fd.get(), destination + bytes_read, chunk_size, position);
    } while (result < 0 && errno == EINTR);

    RAFT_EXPECTS(result >= 0,
                 "Failed to read from file descriptor at offset %llu: %s",
                 static_cast<unsigned long long>(position),
                 std::strerror(errno));
    RAFT_EXPECTS(result > 0,
                 "Incomplete read from file descriptor: expected %zu bytes, got %zu",
                 total_bytes,
                 bytes_read);
    bytes_read += static_cast<size_t>(result);
  }
}

void write_large_file_posix(const file_descriptor& fd,
                            const void* data_ptr,
                            size_t total_bytes,
                            uint64_t file_offset)
{
  const auto* source   = static_cast<const char*>(data_ptr);
  size_t bytes_written = 0;

  while (bytes_written < total_bytes) {
    const size_t chunk_size = std::min(kPosixTransferSize, total_bytes - bytes_written);
    const off_t position    = checked_posix_offset(file_offset, bytes_written);
    ssize_t result          = 0;
    do {
      result = ::pwrite(fd.get(), source + bytes_written, chunk_size, position);
    } while (result < 0 && errno == EINTR);

    RAFT_EXPECTS(result >= 0,
                 "Failed to write to file descriptor at offset %llu: %s",
                 static_cast<unsigned long long>(position),
                 std::strerror(errno));
    RAFT_EXPECTS(result > 0,
                 "Incomplete write to file descriptor: expected %zu bytes, wrote %zu",
                 total_bytes,
                 bytes_written);
    bytes_written += static_cast<size_t>(result);
  }
}

}  // namespace

void read_large_file(const file_descriptor& fd,
                     void* dest_ptr,
                     const size_t total_bytes,
                     const uint64_t file_offset)
{
  RAFT_EXPECTS(total_bytes > 0, "Total bytes must be greater than 0");
  RAFT_EXPECTS(dest_ptr != nullptr, "Destination pointer must not be nullptr");
  RAFT_EXPECTS(fd.is_valid(), "File descriptor must be valid");
  const std::string path = fd.get_path();
  if (path.empty()) {
    RAFT_EXPECTS(!detail::is_kvikio_device_memory(dest_ptr),
                 "Pathless POSIX I/O requires host memory");
    read_large_file_posix(fd, dest_ptr, total_bytes, file_offset);
    return;
  }

  // kvikio selects GPUDirect Storage (cuFile) for device destinations on a GDS-capable system, and
  // the POSIX + threadpool backend (with O_DIRECT when available) otherwise. The destination may be
  // host or device memory; kvikio detects which.
  auto handle = detail::open_kvikio_file_for_ace_io(path, "r", dest_ptr);
  validate_kvikio_handle_matches_fd(fd, handle, path);
  const size_t bytes_read = handle.pread(dest_ptr, total_bytes, file_offset).get();
  RAFT_EXPECTS(bytes_read == total_bytes,
               "Incomplete read from %s: expected %zu bytes, got %zu",
               path.c_str(),
               total_bytes,
               bytes_read);
}

void write_large_file(const file_descriptor& fd,
                      const void* data_ptr,
                      const size_t total_bytes,
                      const uint64_t file_offset)
{
  RAFT_EXPECTS(total_bytes > 0, "Total bytes must be greater than 0");
  RAFT_EXPECTS(data_ptr != nullptr, "Data pointer must not be nullptr");
  RAFT_EXPECTS(fd.is_valid(), "File descriptor must be valid");
  const std::string path = fd.get_path();
  if (path.empty()) {
    RAFT_EXPECTS(!detail::is_kvikio_device_memory(data_ptr),
                 "Pathless POSIX I/O requires host memory");
    write_large_file_posix(fd, data_ptr, total_bytes, file_offset);
    return;
  }

  // Open in read+write mode ("r+") so the existing numpy header and preallocation are preserved
  // (kvikio's "w" mode would truncate). The source may be host or device memory.
  auto handle = detail::open_kvikio_file_for_ace_io(path, "r+", data_ptr);
  validate_kvikio_handle_matches_fd(fd, handle, path);
  const size_t bytes_written = handle.pwrite(data_ptr, total_bytes, file_offset).get();
  RAFT_EXPECTS(bytes_written == total_bytes,
               "Incomplete write to %s: expected %zu bytes, wrote %zu",
               path.c_str(),
               total_bytes,
               bytes_written);
}

class kvikio_file_reader::impl {
 public:
  explicit impl(const std::string& path)
    : fd_(path, O_RDONLY),
      stream_(fd_.make_istream()),
      handle_(detail::open_kvikio_file_for_device_io(path, "r"))
  {
    validate_kvikio_handle_matches_fd(fd_, handle_, path);
  }

  std::istream& stream() { return stream_; }

  void read_device(void* data, size_t size)
  {
    RAFT_EXPECTS(data != nullptr || size == 0, "kvikio_file_reader: destination must not be null");
    if (size == 0) { return; }
    RAFT_EXPECTS(size <= static_cast<size_t>(std::numeric_limits<std::streamoff>::max()),
                 "kvikio_file_reader: read size exceeds stream offset range");

    const auto position = stream_.tellg();
    RAFT_EXPECTS(position != std::istream::pos_type(-1),
                 "kvikio_file_reader: failed to determine the current file position");
    const auto offset = static_cast<std::streamoff>(position);
    RAFT_EXPECTS(offset >= 0, "kvikio_file_reader: invalid negative file position");

    const size_t bytes_read = handle_.pread(data, size, static_cast<size_t>(offset)).get();
    RAFT_EXPECTS(bytes_read == size,
                 "kvikio_file_reader: short read (expected %llu, read %llu)",
                 static_cast<unsigned long long>(size),
                 static_cast<unsigned long long>(bytes_read));

    stream_.seekg(static_cast<std::streamoff>(size), std::ios_base::cur);
    RAFT_EXPECTS(stream_.good(), "kvikio_file_reader: failed to advance the file position");
  }

 private:
  file_descriptor fd_;
  fd_istream stream_;
  kvikio::FileHandle handle_;
};

kvikio_file_reader::kvikio_file_reader(const std::string& path)
  : impl_(std::make_unique<impl>(path))
{
}

kvikio_file_reader::~kvikio_file_reader() = default;

std::istream& kvikio_file_reader::stream() { return impl_->stream(); }

void kvikio_file_reader::read_device(void* data, size_t size) { impl_->read_device(data, size); }

namespace {

auto file_size_of(int fd, const std::string& path) -> uint64_t
{
  struct stat status{};
  RAFT_EXPECTS(
    ::fstat(fd, &status) == 0, "Failed to stat %s: %s", path.c_str(), std::strerror(errno));
  return static_cast<uint64_t>(status.st_size);
}

/** pread exactly `bytes` bytes at `offset` (EINTR retried; short reads continued). */
void pread_exact(int fd, void* dst, uint64_t bytes, uint64_t offset, const std::string& path)
{
  auto* out     = static_cast<char*>(dst);
  uint64_t done = 0;
  while (done < bytes) {
    ssize_t r = 0;
    do {
      r = ::pread(fd, out + done, bytes - done, checked_posix_offset(offset, done));
    } while (r < 0 && errno == EINTR);
    RAFT_EXPECTS(r >= 0,
                 "Failed to read %s at offset %llu (%llu bytes): %s",
                 path.c_str(),
                 static_cast<unsigned long long>(offset + done),
                 static_cast<unsigned long long>(bytes - done),
                 std::strerror(errno));
    RAFT_EXPECTS(r > 0,
                 "Unexpected end of file reading %s at offset %llu (%llu bytes)",
                 path.c_str(),
                 static_cast<unsigned long long>(offset + done),
                 static_cast<unsigned long long>(bytes - done));
    done += static_cast<uint64_t>(r);
  }
}

/** a * b + c, or false when it overflows uint64. */
auto mul_add_fits(uint64_t a, uint64_t b, uint64_t c, uint64_t& out) -> bool
{
  if (b != 0 && a > (std::numeric_limits<uint64_t>::max() - c) / b) { return false; }
  out = a * b + c;
  return true;
}

}  // namespace

auto read_bin_file_header(const std::string& path, size_t element_size) -> bin_file_header
{
  RAFT_EXPECTS(element_size > 0, "read_bin_file_header: element_size must be positive");
  file_descriptor fd(path, O_RDONLY | O_CLOEXEC);
  const uint64_t size = file_size_of(fd.get(), path);
  unsigned char head[16]{};
  pread_exact(fd.get(), head, std::min<uint64_t>(sizeof(head), size), 0, path);
  uint64_t total = 0;
  if (size >= 8) {
    uint32_t rows = 0, cols = 0;
    std::memcpy(&rows, head, 4);
    std::memcpy(&cols, head + 4, 4);
    if (mul_add_fits(uint64_t{rows}, uint64_t{cols} * element_size, 8, total) && total == size) {
      return {rows, cols, 8};
    }
  }
  if (size >= 16) {
    uint64_t rows = 0, cols = 0;
    std::memcpy(&rows, head, 8);
    std::memcpy(&cols, head + 8, 8);
    uint64_t row_bytes = 0;
    if (mul_add_fits(cols, element_size, 0, row_bytes) &&
        mul_add_fits(rows, row_bytes, 16, total) && total == size) {
      return {rows, cols, 16};
    }
  }
  RAFT_FAIL(
    "%s is not a binary vector file of %zu-byte elements: neither an 8-byte (uint32) nor a 16-byte "
    "(uint64) header matches its size of %llu bytes",
    path.c_str(),
    element_size,
    static_cast<unsigned long long>(size));
}

namespace {

/**
 * The threads of one file_record_reader: `workers` of them (io_threads - 1), started on the
 * reader's first gather of several reads and joined when the reader is destroyed, so that no gather
 * starts a thread (a team per gather would: an OpenMP team of the caller starts threads whenever a
 * gather has more reads than the one before, as at one query per search). A gather is a job: its
 * reads are claimed one at a time, without a lock, by the calling thread (team thread 0), which
 * always works on its own job, and by the workers (team threads 1 to `workers`), which spread over
 * the jobs of the gathers in progress: a worker takes the job that has the fewest workers, and
 * takes again whenever a job starts or ends, so a small gather never waits behind a large one. No
 * lock is held while a read runs, and the caller blocks (it does not spin) until the last read of
 * its job is done. There is at most one job per calling thread, so the pending jobs are bounded by
 * the callers. The pool does not use OpenMP: a gather from inside an OpenMP region is read the
 * same way.
 */
class read_pool {
 public:
  /** One gather: `n` reads, read `run(i, t)` by team thread `t` (`run` must not throw). */
  struct job {
    int64_t n                                    = 0;
    const std::function<void(int64_t, int)>* run = nullptr;
    /** The next read to claim, and the reads done. */
    std::atomic<int64_t> next{0}, done{0};
    /** The workers working on the job (under the pool's mutex). */
    int attached = 0;
    /** Per team thread, whether it took part (under the pool's mutex; [0]: the caller). */
    std::vector<char> joined;
    /** The threads that took part: the caller and each worker that took the job, once. */
    uint64_t team = 1;
    std::condition_variable finished;
  };

  explicit read_pool(unsigned workers) : want_(workers) {}
  read_pool(const read_pool&)                    = delete;
  auto operator=(const read_pool&) -> read_pool& = delete;
  ~read_pool()
  {
    {
      std::lock_guard<std::mutex> lock(m_);
      stopping_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_) {
      t.join();
    }
  }

  /** Start the workers (once): the number that run, fewer if the system refuses more threads. */
  auto start() -> unsigned
  {
    std::call_once(started_, [this] {
      threads_.reserve(want_);
      for (unsigned w = 1; w <= want_; w++) {
        try {
          threads_.emplace_back([this, w] { work(static_cast<int>(w)); });
        } catch (const std::exception&) {
          break;  // the system refuses more threads: those that started serve, and the caller
        }
      }
    });
    return static_cast<unsigned>(threads_.size());
  }

  /** Read job `j`, the calling thread included, and return when its last read is done. */
  void run(job& j)
  {
    {
      std::lock_guard<std::mutex> lock(m_);
      j.joined.assign(threads_.size() + 1, 0);
      j.joined[0] = 1;
      active_.push_back(&j);
      generation_.fetch_add(1, std::memory_order_release);
    }
    const auto wake = std::min<int64_t>(j.n - 1, static_cast<int64_t>(threads_.size()));
    for (int64_t i = 0; i < wake; i++) {
      cv_.notify_one();
    }
    for (int64_t i = j.next.fetch_add(1); i < j.n; i = j.next.fetch_add(1)) {
      (*j.run)(i, 0);
      j.done.fetch_add(1, std::memory_order_acq_rel);
    }
    std::unique_lock<std::mutex> lock(m_);
    retire(j);
    j.finished.wait(
      lock, [&] { return j.done.load(std::memory_order_acquire) == j.n && j.attached == 0; });
  }

 private:
  /** (Under m_.) Job `j` has no read left to claim: no worker takes it any more. */
  void retire(job& j)
  {
    auto it = std::find(active_.begin(), active_.end(), &j);
    if (it != active_.end()) {
      active_.erase(it);
      generation_.fetch_add(1, std::memory_order_release);
    }
  }

  /** (Under m_.) The job with the fewest workers, the oldest of those. */
  [[nodiscard]] auto pick() const -> job*
  {
    job* best = nullptr;
    for (auto* j : active_) {
      if (best == nullptr || j->attached < best->attached) { best = j; }
    }
    return best;
  }

  void work(int w)
  {
    std::unique_lock<std::mutex> lock(m_);
    while (true) {
      cv_.wait(lock, [&] { return stopping_ || !active_.empty(); });
      if (active_.empty()) { return; }  // stopping, with no job left
      job* j = pick();
      j->attached++;
      if (j->joined[w] == 0) {  // a worker that takes the job again is counted once
        j->joined[w] = 1;
        j->team++;
      }
      const uint64_t gen = generation_.load(std::memory_order_acquire);
      lock.unlock();
      bool exhausted = false;
      while (true) {
        const int64_t i = j->next.fetch_add(1);
        if (i >= j->n) {
          exhausted = true;
          break;
        }
        (*j->run)(i, w);
        j->done.fetch_add(1, std::memory_order_acq_rel);
        // a job started or ended: take again (the fewest-workers rule spreads the workers anew)
        if (generation_.load(std::memory_order_acquire) != gen) { break; }
      }
      lock.lock();
      if (exhausted) { retire(*j); }
      // the caller returns (the job ends) only when no worker is attached and every read is done
      if (--j->attached == 0 && j->done.load(std::memory_order_acquire) == j->n) {
        j->finished.notify_one();
      }
    }
  }

  unsigned want_;
  std::once_flag started_;
  std::vector<std::thread> threads_;
  std::mutex m_;
  std::condition_variable cv_;
  /** The jobs with reads left to claim (at most one per calling thread). */
  std::vector<job*> active_;
  bool stopping_ = false;
  /** Changes whenever a job starts or ends. */
  std::atomic<uint64_t> generation_{0};
};

}  // namespace

class file_record_reader::impl {
 public:
  // reads larger than this are split, so that one large extent still uses several threads
  static constexpr uint64_t kTaskBytes = uint64_t{1} << 20;

  impl(const std::string& path,
       uint64_t offset,
       uint64_t record_bytes,
       uint64_t n_records,
       bool direct_io,
       unsigned io_threads)
    : io_threads_(io_threads > 0 ? io_threads : default_io_threads()),
      path_(path),
      offset_(offset),
      record_bytes_(record_bytes),
      n_records_(n_records),
      fd_(path, O_RDONLY | O_CLOEXEC)
  {
    RAFT_EXPECTS(record_bytes > 0, "file_record_reader: record_bytes must be positive");
    size_             = file_size_of(fd_.get(), path);
    uint64_t expected = 0;
    RAFT_EXPECTS(mul_add_fits(n_records, record_bytes, offset, expected),
                 "file_record_reader: the expected size of %s overflows",
                 path.c_str());
    RAFT_EXPECTS(size_ >= expected,
                 "%s has %llu bytes, fewer than the %llu its records end at (offset %llu + %llu "
                 "records of %llu bytes): a different element type or dimension, a truncated file, "
                 "or a wrong offset",
                 path.c_str(),
                 static_cast<unsigned long long>(size_),
                 static_cast<unsigned long long>(expected),
                 static_cast<unsigned long long>(offset),
                 static_cast<unsigned long long>(n_records),
                 static_cast<unsigned long long>(record_bytes));
    read_fd_ = fd_.get();
#ifdef O_DIRECT
    if (direct_io) {
      const int dfd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
      if (dfd >= 0) {
        direct_fd_      = file_descriptor(dfd);
        const auto want = get_file_identity(fd_.get(), "row file");
        const auto got  = get_file_identity(direct_fd_.get(), "row file O_DIRECT");
        RAFT_EXPECTS(want.device == got.device && want.inode == got.inode,
                     "File path changed while opening %s with O_DIRECT",
                     path.c_str());
        read_fd_ = direct_fd_.get();
        direct_  = true;
      } else {
        RAFT_LOG_WARN("O_DIRECT is not supported for %s (%s); reading through the page cache",
                      path.c_str(),
                      std::strerror(errno));
      }
    }
#endif
    // buffered reads are random: no readahead on this descriptor, so a miss reads only its pages
    if (!direct_) { (void)::posix_fadvise(fd_.get(), 0, 0, POSIX_FADV_RANDOM); }
  }

  [[nodiscard]] auto make_plan(const int64_t* ids, size_t n) const -> plan
  {
    constexpr uint64_t A = kAlignment;
    plan p;
    p.record_offsets.resize(n);
    extent cur{};
    bool open    = false;
    int64_t prev = -1;
    for (size_t i = 0; i < n; i++) {
      const int64_t id = ids[i];
      RAFT_EXPECTS(id > prev && static_cast<uint64_t>(id) < n_records_,
                   "file_record_reader: record ids must be sorted, unique and in [0, %llu)",
                   static_cast<unsigned long long>(n_records_));
      prev                 = id;
      const uint64_t start = offset_ + static_cast<uint64_t>(id) * record_bytes_;
      const uint64_t end   = start + record_bytes_;
      const uint64_t lo    = start / A * A;
      const uint64_t hi    = (end + A - 1) / A * A;
      if (open && lo <= cur.file_offset + cur.bytes) {
        cur.bytes = std::max(cur.bytes, hi - cur.file_offset);
      } else {
        if (open) {
          p.staging_bytes += cur.bytes;
          p.extents.push_back(cur);
        }
        cur  = extent{lo, hi - lo, p.staging_bytes};
        open = true;
      }
      p.record_offsets[i] = cur.staging_offset + (start - cur.file_offset);
    }
    if (open) {
      p.staging_bytes += cur.bytes;
      p.extents.push_back(cur);
    }
    return p;
  }

  void read(const plan& p, void* staging) const
  {
    if (p.extents.empty()) { return; }
    RAFT_EXPECTS(staging != nullptr, "file_record_reader: the staging buffer must not be null");
    RAFT_EXPECTS(reinterpret_cast<uintptr_t>(staging) % kAlignment == 0,
                 "file_record_reader: the staging buffer must be %llu-byte aligned",
                 static_cast<unsigned long long>(kAlignment));
    struct task {
      uint64_t file_offset;
      uint64_t bytes;
      char* dst;
    };
    std::vector<task> tasks;
    auto* base = static_cast<char*>(staging);
    for (const auto& e : p.extents) {
      for (uint64_t done = 0; done < e.bytes; done += kTaskBytes) {
        tasks.push_back(task{e.file_offset + done,
                             std::min(kTaskBytes, e.bytes - done),
                             base + e.staging_offset + done});
      }
    }
    const auto n = static_cast<int64_t>(tasks.size());
    // buffered reads: one descriptor per team thread, opened together on the first buffered read
    if (!direct_) {
      std::call_once(thread_fds_once_, [this] { open_thread_fds(); });
    }
    // the descriptor team thread `t` reads through (they are never written after the call_once)
    auto fd_of = [this](int t) {
      return direct_ ? read_fd_ : thread_fds_[static_cast<size_t>(t) % thread_fds_.size()];
    };
    if (n == 1 || io_threads_ == 1) {
      const int fd = fd_of(0);
      for (const auto& t : tasks) {
        read_task(t.file_offset, t.bytes, t.dst, fd);
      }
      update_max(max_threads_, 1);
    } else {
      // the reader's threads and this one (team thread 0); every read finishes before an error is
      // rethrown
      std::exception_ptr error;
      std::mutex error_mutex;
      const std::function<void(int64_t, int)> run = [&](int64_t i, int t) {
        try {
          read_task(tasks[i].file_offset, tasks[i].bytes, tasks[i].dst, fd_of(t));
        } catch (...) {
          std::lock_guard<std::mutex> lock(error_mutex);
          if (!error) { error = std::current_exception(); }
        }
      };
      const unsigned workers = pool_.start();
      if (workers + 1 < io_threads_ && !small_team_warned_.exchange(true)) {
        RAFT_LOG_WARN(
          "file_record_reader: %s is read by %u threads, fewer than the %u requested (the system "
          "refused "
          "more threads); random reads are slower with fewer in flight",
          path_.c_str(),
          workers + 1,
          io_threads_);
      }
      read_pool::job j;
      j.n   = n;
      j.run = &run;
      pool_.run(j);
      update_max(max_threads_, j.team);  // (written under the pool's mutex, before run returned)
      if (error) { std::rethrow_exception(error); }
    }
    gathers_.fetch_add(1, std::memory_order_relaxed);
    records_.fetch_add(p.record_offsets.size(), std::memory_order_relaxed);
    extents_.fetch_add(p.extents.size(), std::memory_order_relaxed);
    bytes_.fetch_add(p.staging_bytes, std::memory_order_relaxed);
  }

  void read_records(const int64_t* ids, size_t n, void* dst) const
  {
    const auto p = make_plan(ids, n);
    if (p.staging_bytes == 0) { return; }
    std::unique_ptr<char, decltype(&std::free)> buffer(
      static_cast<char*>(std::aligned_alloc(kAlignment, p.staging_bytes)), &std::free);
    RAFT_EXPECTS(buffer != nullptr, "file_record_reader: out of host memory");
    read(p, buffer.get());
    for (size_t i = 0; i < n; i++) {
      std::memcpy(static_cast<char*>(dst) + i * record_bytes_,
                  buffer.get() + p.record_offsets[i],
                  record_bytes_);
    }
  }

  [[nodiscard]] auto stats() const noexcept -> statistics
  {
    return statistics{gathers_.load(),
                      records_.load(),
                      extents_.load(),
                      bytes_.load(),
                      max_threads_.load(),
                      max_in_flight_.load()};
  }

  unsigned io_threads_;
  std::string path_;
  uint64_t offset_;
  uint64_t record_bytes_;
  uint64_t n_records_;
  uint64_t size_ = 0;
  file_descriptor fd_;
  file_descriptor direct_fd_;
  int read_fd_ = -1;
  bool direct_ = false;

 private:
  /**
   * The reader's file opened once more (a new open file on the same inode): through
   * /proc/self/fd, which reaches the file the reader opened even after its path was replaced or
   * unlinked, and by path (which the caller checks to be the same inode) where the /proc open
   * fails for any other reason than O_NOATIME's EPERM: no /proc, or a security module that refuses
   * it (`via_proc` is then cleared). -1 and errno on failure.
   */
  [[nodiscard]] auto reopen(int flags, bool& via_proc) const -> int
  {
    if (via_proc) {
      const std::string self = "/proc/self/fd/" + std::to_string(fd_.get());
      const int fd           = ::open(self.c_str(), flags);
      if (fd >= 0) { return fd; }
#ifdef O_NOATIME
      // not permitted to skip access times: the caller opens again without O_NOATIME
      if (errno == EPERM && (flags & O_NOATIME) != 0) { return -1; }
#endif
      via_proc = false;
    }
    return ::open(path_.c_str(), flags);
  }

  /** The open descriptors of this process (the entries of /proc/self/fd), or -1 without /proc. */
  [[nodiscard]] static auto open_descriptor_count() noexcept -> int64_t
  {
    DIR* dir = ::opendir("/proc/self/fd");
    if (dir == nullptr) { return -1; }
    int64_t n = 0;
    while (const auto* e = ::readdir(dir)) {
      if (e->d_name[0] != '.') { n++; }
    }
    ::closedir(dir);
    return n - 1;  // not the directory's own descriptor
  }

  /**
   * How many descriptors the team may open: io_threads_, but none for a team of one, and never so
   * many that fewer than a reserve of the process's descriptor limit (RLIMIT_NOFILE, soft) stay
   * free: max(256, a quarter of the limit). Many readers (shards, row and level files) at 64
   * threads each would otherwise use up the limit, and unrelated opens, sockets and pipes of the
   * process would fail.
   */
  [[nodiscard]] auto thread_fd_budget() const noexcept -> unsigned
  {
    if (io_threads_ <= 1) { return 0; }
    struct rlimit limit{};
    if (::getrlimit(RLIMIT_NOFILE, &limit) != 0 || limit.rlim_cur == RLIM_INFINITY) {
      return io_threads_;
    }
    const int64_t open = open_descriptor_count();
    if (open < 0) { return io_threads_; }  // the opens' own failures are the only bound then
    const auto soft    = static_cast<int64_t>(limit.rlim_cur);
    const auto reserve = std::max<int64_t>(256, soft / 4);
    return static_cast<unsigned>(std::clamp<int64_t>(soft - open - reserve, 0, io_threads_));
  }

  /**
   * The descriptors of buffered reads, one per team thread (up to io_threads_ of them, see
   * thread_fd_budget), opened together on the first buffered read: each a separate open of the
   * reader's file (`reopen`), so each thread reads through an open file of its own. Threads
   * sharing one open file contend on its reference count (every pread takes and drops a
   * reference) and on its access-time updates; with 64 threads reading a warm page cache that cost
   * about a fifth of the reads' time. O_NOATIME where permitted (the file's owner, or CAP_FOWNER);
   * after the first EPERM the rest open without it. The threads past the budget, and a descriptor
   * that cannot be opened or that is not on the reader's inode (by path, after the path was
   * replaced; it is closed), leave their threads on the shared descriptor: the same reads of the
   * same file, only slower. Runs once per reader (call_once), before any read uses the slots, so
   * the reads need no lock; the budget and the opens run under one process-wide mutex, so that
   * readers opening at once together stay within the process's limit. The slots close with the
   * reader, after its last read.
   */
  void open_thread_fds() const
  {
    own_fds_.clear();
    thread_fds_.assign(io_threads_, fd_.get());
    if (io_threads_ <= 1) { return; }
    std::lock_guard<std::mutex> lock(reader_descriptor_mutex());  // the budget, then the opens
    const unsigned budget = thread_fd_budget();
    if (budget < io_threads_) {
      RAFT_LOG_WARN(
        "file_record_reader: %u of the %u reader threads of %s share one descriptor (the process "
        "is near its limit of open descriptors)",
        io_threads_ - budget,
        io_threads_,
        path_.c_str());
    }
    if (budget == 0) { return; }
    own_fds_.reserve(budget);
    struct stat want{};
    if (::fstat(fd_.get(), &want) != 0) { return; }
    bool via_proc = true;
#ifdef O_NOATIME
    bool noatime = true;
#endif
    for (unsigned t = 0; t < budget; t++) {
      int fd = -1;
#ifdef O_NOATIME
      if (noatime) {
        fd = reopen(O_RDONLY | O_CLOEXEC | O_NOATIME, via_proc);
        if (fd < 0 && errno == EPERM) { noatime = false; }
      }
#endif
      if (fd < 0) { fd = reopen(O_RDONLY | O_CLOEXEC, via_proc); }
      if (fd < 0) {
        RAFT_LOG_WARN(
          "file_record_reader: cannot open %s again for its reader threads (%s); %u of the %u "
          "threads share one descriptor",
          path_.c_str(),
          std::strerror(errno),
          io_threads_ - t,
          io_threads_);
        return;
      }
      file_descriptor owned(fd);
      struct stat got{};
      if (::fstat(fd, &got) != 0 || got.st_dev != want.st_dev || got.st_ino != want.st_ino) {
        RAFT_LOG_WARN(
          "file_record_reader: %s is no longer the file the reader opened (and /proc is not "
          "mounted); its reader threads share one descriptor",
          path_.c_str());
        return;
      }
      // as the reader's descriptor: a miss reads only its pages
      (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
      own_fds_.push_back(std::move(owned));
      thread_fds_[t] = fd;
    }
  }

  static void update_max(std::atomic<uint64_t>& m, uint64_t v) noexcept
  {
    uint64_t cur = m.load(std::memory_order_relaxed);
    while (cur < v && !m.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {}
  }

  /**
   * One positional read through `fd` (the thread's buffered descriptor, or the O_DIRECT one); the
   * part of an aligned extent past the end of the file is not read.
   */
  void read_task(uint64_t file_offset, uint64_t bytes, char* dst, int fd) const
  {
    struct in_flight_scope {
      const impl* self;
      explicit in_flight_scope(const impl* s) : self(s)
      {
        update_max(self->max_in_flight_,
                   self->in_flight_.fetch_add(1, std::memory_order_relaxed) + 1);
      }
      ~in_flight_scope() { self->in_flight_.fetch_sub(1, std::memory_order_relaxed); }
      in_flight_scope(const in_flight_scope&)            = delete;
      in_flight_scope& operator=(const in_flight_scope&) = delete;
    } scope(this);
    uint64_t done = 0;
    while (done < bytes) {
      const uint64_t position = file_offset + done;
      if (position >= size_) { break; }  // the aligned tail of the last extent
      ssize_t r = 0;
      do {
        r = ::pread(fd, dst + done, bytes - done, checked_posix_offset(position, 0));
      } while (r < 0 && errno == EINTR);
      RAFT_EXPECTS(r >= 0,
                   "Failed to read %s at offset %llu (%llu bytes): %s",
                   path_.c_str(),
                   static_cast<unsigned long long>(position),
                   static_cast<unsigned long long>(bytes - done),
                   std::strerror(errno));
      RAFT_EXPECTS(r > 0,
                   "Unexpected end of file reading %s at offset %llu (%llu bytes; the file has "
                   "%llu bytes)",
                   path_.c_str(),
                   static_cast<unsigned long long>(position),
                   static_cast<unsigned long long>(bytes - done),
                   static_cast<unsigned long long>(size_));
      done += static_cast<uint64_t>(r);
      // the rest of a short read is at an unaligned position, which O_DIRECT rejects: read it
      // through the page cache
      if (done < bytes && direct_ && fd == read_fd_) { fd = fd_.get(); }
    }
  }

  mutable std::once_flag thread_fds_once_;
  mutable std::vector<int> thread_fds_;  // per team thread: its own descriptor, or fd_
  mutable std::vector<file_descriptor> own_fds_;
  mutable std::atomic<bool> small_team_warned_{false};
  mutable std::atomic<uint64_t> gathers_{0};
  mutable std::atomic<uint64_t> records_{0};
  mutable std::atomic<uint64_t> extents_{0};
  mutable std::atomic<uint64_t> bytes_{0};
  mutable std::atomic<uint64_t> max_threads_{0};
  mutable std::atomic<uint64_t> in_flight_{0};
  mutable std::atomic<uint64_t> max_in_flight_{0};
  // last, so destroyed first: the threads are joined before the descriptors they read through close
  mutable read_pool pool_{io_threads_ > 1 ? io_threads_ - 1 : 0};
};

file_record_reader::file_record_reader(const std::string& path,
                                       uint64_t offset,
                                       uint64_t record_bytes,
                                       uint64_t n_records,
                                       bool direct_io,
                                       unsigned io_threads)
  : impl_(std::make_unique<impl>(path, offset, record_bytes, n_records, direct_io, io_threads))
{
}

file_record_reader::~file_record_reader() = default;

auto file_record_reader::path() const noexcept -> const std::string& { return impl_->path_; }
auto file_record_reader::direct_io() const noexcept -> bool { return impl_->direct_; }
auto file_record_reader::record_bytes() const noexcept -> uint64_t { return impl_->record_bytes_; }
auto file_record_reader::n_records() const noexcept -> uint64_t { return impl_->n_records_; }
auto file_record_reader::io_threads() const noexcept -> unsigned { return impl_->io_threads_; }
auto file_record_reader::default_io_threads() noexcept -> unsigned
{
  return std::clamp(4 * std::thread::hardware_concurrency(), 16u, 64u);
}
auto file_record_reader::make_plan(const int64_t* ids, size_t n) const -> plan
{
  return impl_->make_plan(ids, n);
}
void file_record_reader::read(const plan& p, void* staging) const { impl_->read(p, staging); }
void file_record_reader::read_records(const int64_t* ids, size_t n, void* dst) const
{
  impl_->read_records(ids, n, dst);
}
auto file_record_reader::stats() const noexcept -> statistics { return impl_->stats(); }

// std::streambuf that stages output into a large buffer and writes full buffers to disk through
// kvikio at an increasing file offset. The trailing partial buffer is written on sync()/close().
class kvikio_ofstream::sbuf : public std::streambuf {
 public:
  sbuf(const std::string& path, size_t cap)
  try
    : path_(path),
      handle_(path, "w"),
      buffer_size_(std::max<size_t>(cap, kNumpyDataAlignment)),
      buffer_(std::make_unique_for_overwrite<char[]>(buffer_size_)) {
    RAFT_EXPECTS(buffer_size_ <= static_cast<size_t>(std::numeric_limits<int>::max()),
                 "kvikio_ofstream buffer size must fit in std::streambuf::pbump");
    setp(buffer_.get(), buffer_.get() + buffer_size_);
  } catch (const std::exception& e) {
    RAFT_FAIL("Cannot open file %s for writing: %s", path.c_str(), e.what());
  }

  ~sbuf() override
  {
    try {
      close();
    } catch (...) {
      // Swallow during destruction.
    }
  }

  void close()
  {
    if (closed_) { return; }
    flush_buffer();
    if (device_handle_) { device_handle_->close(); }
    handle_.close();
    closed_ = true;
  }

  void write_device(const void* data, size_t n)
  {
    RAFT_EXPECTS(!closed_, "kvikio_ofstream: write attempted after close");
    RAFT_EXPECTS(data != nullptr || n == 0, "kvikio_ofstream: device pointer must not be null");
    if (n == 0) { return; }

    flush_buffer();
    if (!detail::is_kvikio_device_memory(data)) {
      write_at_current_offset(handle_, data, n);
      return;
    }

    if (!device_handle_) {
      device_handle_ =
        std::make_unique<kvikio::FileHandle>(detail::open_kvikio_file_for_device_io(path_, "r+"));
      validate_kvikio_handles_match(handle_, *device_handle_, path_);
    }
    write_at_current_offset(*device_handle_, data, n);
  }

  // Total logical bytes accepted = already-written + currently-staged.
  [[nodiscard]] size_t bytes_written() const noexcept
  {
    return offset_ + static_cast<size_t>(pptr() - pbase());
  }

 protected:
  int_type overflow(int_type ch) override
  {
    RAFT_EXPECTS(!closed_, "kvikio_ofstream: write attempted after close");
    flush_buffer();
    if (!traits_type::eq_int_type(ch, traits_type::eof())) {
      *pptr() = traits_type::to_char_type(ch);
      pbump(1);
    }
    return traits_type::not_eof(ch);
  }

  std::streamsize xsputn(const char* input, std::streamsize count) override
  {
    RAFT_EXPECTS(!closed_, "kvikio_ofstream: write attempted after close");
    if (count <= 0) { return 0; }

    const auto requested = count;
    auto* current        = input;
    size_t remaining     = static_cast<size_t>(count);

    while (remaining > 0) {
      // If the caller hands us a large contiguous chunk, flush pending staged bytes and pass the
      // chunk straight to kvikio. This avoids std::streambuf's byte-at-a-time fallback path.
      if (remaining >= buffer_size_) {
        flush_buffer();
        write_at_current_offset(handle_, current, remaining);
        return requested;
      }

      size_t available = static_cast<size_t>(epptr() - pptr());
      if (available == 0) {
        flush_buffer();
        available = static_cast<size_t>(epptr() - pptr());
      }

      const size_t n = std::min(remaining, available);
      std::memcpy(pptr(), current, n);
      pbump(static_cast<int>(n));
      current += n;
      remaining -= n;
    }

    return requested;
  }

  int sync() override
  {
    try {
      flush_buffer();
      return 0;
    } catch (...) {
      return -1;
    }
  }

  // Support tellp(): report the current output position.
  pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override
  {
    if ((which & std::ios_base::out) && dir == std::ios_base::cur && off == 0) {
      return pos_type(static_cast<off_type>(bytes_written()));
    }
    return pos_type(off_type(-1));
  }

 private:
  void flush_buffer()
  {
    const size_t n = static_cast<size_t>(pptr() - pbase());
    if (n > 0) {
      write_at_current_offset(handle_, pbase(), n);
      setp(buffer_.get(), buffer_.get() + buffer_size_);
    }
  }

  void write_at_current_offset(kvikio::FileHandle& handle, const void* data, size_t n)
  {
    RAFT_EXPECTS(!closed_, "kvikio_ofstream: write attempted after close");
    const size_t w = handle.pwrite(data, n, offset_).get();
    RAFT_EXPECTS(w == n, "kvikio_ofstream: short write (expected %zu, wrote %zu)", n, w);
    offset_ += n;
  }

  std::string path_;
  kvikio::FileHandle handle_;
  std::unique_ptr<kvikio::FileHandle> device_handle_;
  // Staging buffer, deliberately left uninitialized: only [pbase(), pptr()) is ever passed to
  // kvikio, and those bytes are always written first. Value-initializing it would fault in and
  // zero every page of the (32 MiB by default) buffer on each open, even for tiny files.
  size_t buffer_size_;
  std::unique_ptr<char[]> buffer_;
  size_t offset_ = 0;
  bool closed_   = false;
};

kvikio_ofstream::kvikio_ofstream(const std::string& path, size_t buffer_size)
  : std::ostream(nullptr), buf_(std::make_unique<sbuf>(path, buffer_size))
{
  rdbuf(buf_.get());
}

kvikio_ofstream::~kvikio_ofstream()
{
  try {
    if (buf_) { buf_->close(); }
  } catch (...) {
    // Swallow during destruction.
  }
}

void kvikio_ofstream::close()
{
  if (buf_) { buf_->close(); }
}

kvikio_ofstream& kvikio_ofstream::write_device(const void* data, size_t size)
{
  buf_->write_device(data, size);
  return *this;
}

size_t kvikio_ofstream::bytes_written() const noexcept { return buf_ ? buf_->bytes_written() : 0; }

}  // namespace cuvs::util
