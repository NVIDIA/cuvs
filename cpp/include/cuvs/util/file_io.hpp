/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <raft/core/error.hpp>
#include <raft/core/numpy_serializer.hpp>
#include <raft/core/serialize.hpp>

#include <cuvs/util/numpy_dtype.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <istream>
#include <limits.h>
#include <limits>
#include <memory>
#include <ostream>
#include <sstream>
#include <streambuf>
#include <string>
#include <utility>
#include <vector>

#include <cuvs/core/export.hpp>
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

namespace CUVS_EXPORT cuvs {
namespace util {

/**
 * @brief Alignment (in bytes) for the numpy data body in on-disk ACE artifacts.
 *
 * The numpy header is space-padded so that the array data begins on this boundary. This keeps the
 * file numpy-compatible (readers use the stored HEADER_LEN) while letting kvikio's O_DIRECT /
 * GPUDirect Storage path transfer the aligned interior directly. 4096 ensures support for most
 * storage devices.
 */
inline constexpr size_t kNumpyDataAlignment = 4096;

/** @brief Round @p x up to the next multiple of @p alignment (must be a power of two). */
inline constexpr size_t numpy_align_up(size_t x, size_t alignment = kNumpyDataAlignment) noexcept
{
  return (x + alignment - 1) & ~(alignment - 1);
}

/**
 * @brief Streambuf that reads from a POSIX file descriptor
 */
class fd_streambuf : public std::streambuf {
  int fd_ = -1;
  std::unique_ptr<char[]> buffer_;
  size_t buffer_size_ = 0;

 protected:
  int_type underflow() override
  {
    if (gptr() < egptr()) { return traits_type::to_int_type(*gptr()); }
    if (fd_ == -1 || !buffer_) { return traits_type::eof(); }

    ssize_t n = 0;
    do {
      n = ::read(fd_, buffer_.get(), buffer_size_);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) return traits_type::eof();
    setg(buffer_.get(), buffer_.get(), buffer_.get() + n);
    return traits_type::to_int_type(*gptr());
  }

  pos_type seekoff(off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which) override
  {
    if (fd_ == -1 || (which & std::ios_base::in) == 0) { return pos_type(off_type(-1)); }

    int whence = SEEK_SET;
    if (dir == std::ios_base::cur) {
      if (off == 0) {
        // Pure tellg(): report position without discarding buffered readahead.
        off_t position = ::lseek(fd_, 0, SEEK_CUR);
        if (position == static_cast<off_t>(-1)) { return pos_type(off_type(-1)); }
        return pos_type(position - static_cast<off_t>(egptr() - gptr()));
      }
      whence = SEEK_CUR;
      // read() advances the descriptor past the buffered bytes. Account for unread bytes so
      // tellg()/seekg() operate on the stream's logical position.
      off -= static_cast<off_type>(egptr() - gptr());
    } else if (dir == std::ios_base::end) {
      whence = SEEK_END;
    } else if (dir != std::ios_base::beg) {
      return pos_type(off_type(-1));
    }

    off_t position = 0;
    do {
      position = ::lseek(fd_, static_cast<off_t>(off), whence);
    } while (position == static_cast<off_t>(-1) && errno == EINTR);
    if (position == static_cast<off_t>(-1)) { return pos_type(off_type(-1)); }

    setg(buffer_.get(), buffer_.get(), buffer_.get());
    return pos_type(position);
  }

  pos_type seekpos(pos_type pos, std::ios_base::openmode which) override
  {
    return seekoff(static_cast<off_type>(pos), std::ios_base::beg, which);
  }

 public:
  explicit fd_streambuf(int fd, size_t buffer_size = 8192)
    : fd_(fd), buffer_(new char[buffer_size]), buffer_size_(buffer_size)
  {
    RAFT_EXPECTS(buffer_size > 0, "fd_streambuf buffer size must be greater than zero");
    setg(buffer_.get(), buffer_.get(), buffer_.get());
  }

  ~fd_streambuf() override { close(); }

  fd_streambuf(const fd_streambuf&)            = delete;
  fd_streambuf& operator=(const fd_streambuf&) = delete;

  /**
   * @brief Move-construct from @p other.
   *
   * Transfers ownership of the file descriptor and buffer state. The moved-from object is left in
   * a valid empty state.
   */
  fd_streambuf(fd_streambuf&& other) noexcept
    : std::streambuf(std::move(other)),
      fd_(std::exchange(other.fd_, -1)),
      buffer_(std::move(other.buffer_)),
      buffer_size_(std::exchange(other.buffer_size_, 0))
  {
    other.setg(nullptr, nullptr, nullptr);
  }

  /**
   * @brief Move-assign from @p other.
   *
   * Transfers ownership of the file descriptor and buffer state. The moved-from object is left in
   * a valid empty state.
   */
  fd_streambuf& operator=(fd_streambuf&& other) noexcept
  {
    if (this != &other) {
      close();
      std::streambuf::operator=(std::move(other));
      fd_          = std::exchange(other.fd_, -1);
      buffer_      = std::move(other.buffer_);
      buffer_size_ = std::exchange(other.buffer_size_, 0);
      other.setg(nullptr, nullptr, nullptr);
    }
    return *this;
  }

 private:
  void close() noexcept
  {
    if (fd_ != -1) {
      ::close(fd_);
      fd_ = -1;
    }
  }
};

/**
 * @brief Istream that reads from a POSIX file descriptor
 */
class fd_istream : public std::istream {
  fd_streambuf buf_;

 public:
  explicit fd_istream(int fd) : std::istream(&buf_), buf_(fd) {}

  fd_istream(const fd_istream&)            = delete;
  fd_istream& operator=(const fd_istream&) = delete;

  fd_istream(fd_istream&& o) noexcept : std::istream(std::move(o)), buf_(std::move(o.buf_))
  {
    rdbuf(&buf_);
  }

  fd_istream& operator=(fd_istream&& o) noexcept
  {
    std::istream::operator=(std::move(o));
    buf_ = std::move(o.buf_);
    rdbuf(&buf_);
    return *this;
  }
};

/**
 * @brief RAII wrapper for POSIX file descriptors
 *
 * Manages file descriptor lifecycle with automatic cleanup. Used to own the lifetime of disk-backed
 * ACE artifacts and to parse their numpy headers; the bulk data transfers go through kvikio (see
 * ::read_large_file / ::write_large_file). Non-copyable, move-only.
 */
class file_descriptor {
 public:
  explicit file_descriptor(int fd = -1) : fd_(fd) {}

  file_descriptor(const std::string& path, int flags, mode_t mode = 0644)
    : fd_(open(path.c_str(), flags, mode)), path_(path)
  {
    if (fd_ == -1) {
      RAFT_FAIL("Failed to open file: %s (errno: %d, %s)", path.c_str(), errno, strerror(errno));
    }
  }

  file_descriptor(const file_descriptor&)            = delete;
  file_descriptor& operator=(const file_descriptor&) = delete;

  file_descriptor(file_descriptor&& other) noexcept
    : fd_{std::exchange(other.fd_, -1)}, path_{std::move(other.path_)}
  {
  }

  file_descriptor& operator=(file_descriptor&& other) noexcept
  {
    std::swap(this->fd_, other.fd_);
    std::swap(this->path_, other.path_);
    return *this;
  }

  ~file_descriptor() noexcept { close(); }

  [[nodiscard]] int get() const noexcept { return fd_; }
  [[nodiscard]] bool is_valid() const noexcept { return fd_ != -1; }

  void close() noexcept
  {
    if (fd_ != -1) {
      ::close(fd_);
      fd_ = -1;
    }
  }

  [[nodiscard]] int release() noexcept
  {
    const int fd = fd_;
    fd_          = -1;
    return fd;
  }

  [[nodiscard]] std::string get_path() const { return path_; }

  /**
   * @brief Create an input stream from this file descriptor
   *
   * Creates an istream that reads directly from the file descriptor using POSIX read().
   * The original descriptor remains valid and unchanged (we duplicate it internally).
   * Returns the stream by value (uses move semantics).
   *
   * @return fd_istream (movable istream)
   */
  [[nodiscard]] fd_istream make_istream() const
  {
    RAFT_EXPECTS(is_valid(), "Invalid file descriptor");

    // Duplicate the fd to avoid consuming the original
    int dup_fd = dup(fd_);
    RAFT_EXPECTS(dup_fd != -1, "Failed to duplicate file descriptor");

    // Create stream that owns the duplicated fd
    // Returned by value, uses move semantics
    return fd_istream(dup_fd);
  }

 private:
  int fd_;
  std::string path_;
};

/** @brief Shape and data offset of a cuvs-bench binary vector file (see read_bin_file_header). */
struct bin_file_header {
  uint64_t n_rows      = 0;
  uint64_t n_cols      = 0;
  uint64_t data_offset = 0;  ///< 8 (uint32 header) or 16 (uint64 header)
};

/**
 * @brief Parse the header of a cuvs-bench binary vector file (`.fbin`, `.f16bin`, `.hbin`, ...).
 *
 * The file is `[n_rows, n_cols]` followed by `n_rows * n_cols` row-major elements. The header is
 * either two uint32 values (8 bytes) or two uint64 values (16 bytes, for files past UINT32_MAX
 * rows); the two are told apart by the file size, `data_offset + n_rows * n_cols * element_size`,
 * as cuvs-bench does. The element type is not stored: the size check catches most mismatches.
 *
 * @param[in] path the file
 * @param[in] element_size bytes per element (4 for `.fbin`, 2 for `.f16bin` / `.hbin`)
 * @return the shape and the byte offset of the first row
 */
auto read_bin_file_header(const std::string& path, size_t element_size) -> bin_file_header;

/**
 * @brief Positional gather of fixed-size records from one file, for many small reads.
 *
 * The file holds `n_records` records of `record_bytes` bytes, contiguous from byte `offset` on (a
 * region of the file: it may hold other data before and after). The reader opens the file once,
 * read-only (`O_CLOEXEC`), checks that it is long enough (at least `offset + n_records *
 * record_bytes` bytes) and keeps the descriptor for its lifetime; with `direct_io` it also opens an
 * `O_DIRECT` descriptor of the same file (checked to be the same inode) so that reads bypass the
 * page cache, and falls back to buffered reads where the file system does not support it. Buffered
 * reads go through descriptors of their own, one per thread of the reader's team (`io_threads` of
 * them, opened together on the first buffered read, with `O_NOATIME` where the file's owner or
 * `CAP_FOWNER` allows it): threads that read through one shared open file contend on its reference
 * count and access time. Each is a new open file on the reader's inode (through `/proc/self/fd`,
 * so a reader keeps reading the file it opened when its path is replaced or unlinked; by path,
 * checked to be the same inode, where `/proc` is not mounted). A team of one opens none, and a
 * reader opens fewer when the process is near its limit of open descriptors (`RLIMIT_NOFILE`): it
 * leaves max(256, a quarter of the limit) free, and the threads past that share its descriptor.
 * Buffered reads go without readahead (`POSIX_FADV_RANDOM` on every descriptor): a read reads only
 * its pages.
 *
 * A gather is planned on the host (`make_plan`: the sorted, unique record ids coalesced into
 * 4 KiB-aligned extents) and executed into a host staging buffer (`read`), typically pinned memory
 * that is then copied to the device. Extents (split into reads of at most 1 MiB) are read in
 * parallel with positional reads by the reader's team: the calling thread and `io_threads - 1`
 * threads of the reader's own, started on its first gather of several reads and kept until it is
 * destroyed (a gather starts no thread; a warning is logged once if the system starts fewer). The
 * caller reads its own gather's extents too, and blocks until its last read is done. Concurrent
 * gathers (several host threads, or a call from inside an OpenMP region at any level) share the
 * reader's threads: each caller reads its own extents, and the reader's threads spread over the
 * gathers in progress, so that a small gather does not wait behind a large one. `EINTR` is retried,
 * a short read at the end of the file (an aligned extent may extend past it) is accepted, the rest
 * of any other short read is read again (through the page cache with `O_DIRECT`, whose positions
 * must stay aligned), and an error or an unexpected end of file fails. All reads of a call finish
 * before an error is rethrown, with the path, offset and length of the failed read.
 *
 * Reads are positional, so one reader may serve several host threads at once. Non-copyable,
 * non-movable.
 */
class file_record_reader {
 public:
  /** Alignment of extents, staging offsets and the staging buffer. */
  static constexpr uint64_t kAlignment = 4096;

  /** A contiguous, aligned range of the file, and where it lands in the staging buffer. */
  struct extent {
    uint64_t file_offset    = 0;
    uint64_t bytes          = 0;
    uint64_t staging_offset = 0;
  };
  /** The extents of a gather, and the staging offset of every requested record. */
  struct plan {
    std::vector<extent> extents;
    std::vector<uint64_t> record_offsets;  ///< one per requested record, in request order
    uint64_t staging_bytes = 0;            ///< staging buffer size the plan needs
  };
  /** Cumulative counters (for benchmarks). */
  struct statistics {
    uint64_t gathers       = 0;  ///< non-empty plans executed (by `read` or `read_records`)
    uint64_t records       = 0;  ///< records of those plans
    uint64_t extents       = 0;  ///< extents of those plans
    uint64_t bytes         = 0;  ///< staging bytes of those plans (the aligned extents' bytes)
    uint64_t max_threads   = 0;  ///< the most threads that read one gather
    uint64_t max_in_flight = 0;  ///< the most reads in flight at once
  };

  /**
   * @param[in] path the file
   * @param[in] offset byte offset of record 0
   * @param[in] record_bytes bytes per record
   * @param[in] n_records number of records; the file must have at least
   *   `offset + n_records * record_bytes` bytes
   * @param[in] direct_io read with `O_DIRECT` where the file system supports it (default: buffered
   *   reads)
   * @param[in] io_threads the most threads that read one gather: the calling thread and
   *   `io_threads - 1` threads of the reader, shared by concurrent gathers (see default_io_threads
   *   when 0)
   */
  file_record_reader(const std::string& path,
                     uint64_t offset,
                     uint64_t record_bytes,
                     uint64_t n_records,
                     bool direct_io      = false,
                     unsigned io_threads = 0);
  ~file_record_reader();

  file_record_reader(const file_record_reader&)            = delete;
  file_record_reader& operator=(const file_record_reader&) = delete;
  file_record_reader(file_record_reader&&)                 = delete;
  file_record_reader& operator=(file_record_reader&&)      = delete;

  /**
   * The default number of threads that read one gather: four times the hardware threads, between
   * 16 and 64. A drive serves small random reads at its rate only with many in flight (one per
   * thread), and bursts above its sustained rate after idle periods need more: on a 16-thread host
   * with an NVMe drive (sustained about 2.6e5 reads of 4 KiB per second, bursts of about 3.8e5),
   * one search of 128 queries with 1.5 KiB rows (20,500 rows) read its rows at 2.3e5 / 3.1e5 /
   * 3.25e5 per second with 32 / 64 / 128 threads.
   */
  [[nodiscard]] static auto default_io_threads() noexcept -> unsigned;

  /** The file's path, as given. */
  [[nodiscard]] auto path() const noexcept -> const std::string&;
  /** Whether reads bypass the page cache (`O_DIRECT`). */
  [[nodiscard]] auto direct_io() const noexcept -> bool;
  /** Bytes per record. */
  [[nodiscard]] auto record_bytes() const noexcept -> uint64_t;
  /** Number of records. */
  [[nodiscard]] auto n_records() const noexcept -> uint64_t;
  /** The most threads that read one gather (the caller and the reader's `io_threads - 1`). */
  [[nodiscard]] auto io_threads() const noexcept -> unsigned;

  /**
   * Plan the gather of records `ids` [n], which must be sorted, unique and in [0, n_records):
   * every record's byte range rounded out to kAlignment, overlapping or adjacent ranges merged.
   */
  [[nodiscard]] auto make_plan(const int64_t* ids, size_t n) const -> plan;
  /**
   * Execute a plan into `staging` (host memory, kAlignment-aligned, at least `p.staging_bytes`).
   * Record `i` of the plan is then at `staging + p.record_offsets[i]`.
   */
  void read(const plan& p, void* staging) const;
  /** Read records `ids` [n] (sorted, unique) into `dst` [n * record_bytes] (host memory). */
  void read_records(const int64_t* ids, size_t n, void* dst) const;
  /** The counters since the reader was opened. */
  [[nodiscard]] auto stats() const noexcept -> statistics;

 private:
  class impl;
  std::unique_ptr<impl> impl_;
};

/**
 * @brief Sequential file reader supporting mixed stream and direct-to-device reads.
 *
 * Small metadata can be consumed through stream(), while read_device() transfers the next bytes
 * through KvikIO into device memory. Both operations advance one logical file position. KvikIO
 * uses GPUDirect Storage when available and falls back to its compatible I/O path otherwise.
 * Non-copyable, non-movable.
 */
class kvikio_file_reader {
 public:
  explicit kvikio_file_reader(const std::string& path);
  ~kvikio_file_reader();

  kvikio_file_reader(const kvikio_file_reader&)            = delete;
  kvikio_file_reader& operator=(const kvikio_file_reader&) = delete;
  kvikio_file_reader(kvikio_file_reader&&)                 = delete;
  kvikio_file_reader& operator=(kvikio_file_reader&&)      = delete;

  /** @brief Stream used to consume metadata at the current logical file position. */
  [[nodiscard]] std::istream& stream();

  /** @brief Read the next @p size bytes directly into @p data and advance the file position. */
  void read_device(void* data, size_t size);

 private:
  class impl;
  std::unique_ptr<impl> impl_;
};

/**
 * @brief Create a numpy file with pre-allocated space and write the header.
 *
 * Opens a file, writes a numpy header for the given shape/dtype, and pre-allocates space for the
 * data. The numpy header is space-padded so that the data body begins on a ::kNumpyDataAlignment
 * boundary, which keeps the file numpy-compatible (readers use the stored HEADER_LEN) while letting
 * kvikio transfer the aligned interior via O_DIRECT / GPUDirect Storage. The data region is rounded
 * up to a block boundary so that an O_DIRECT write of the trailing block stays within the
 * allocated file. The returned descriptor owns the file lifetime; bulk data is written separately
 * through kvikio (::write_large_file).
 *
 * @tparam T Data type for the numpy array
 * @param path File path to create
 * @param shape Shape of the numpy array (e.g., {rows, cols} for 2D)
 * @param exclusive Fail when the file already exists instead of truncating it.
 *                  If creation succeeds but pre-allocation or header writing
 *                  fails, remove the newly created file.
 * @return Pair of (file_descriptor, header_size) where header_size is the data offset in bytes
 */
template <typename T>
std::pair<file_descriptor, size_t> create_numpy_file(const std::string& path,
                                                     const std::vector<size_t>& shape,
                                                     bool exclusive = false)
{
  // Open the file for the header write + preallocation. Bulk data is written via kvikio (which
  // opens its own descriptor, including an O_DIRECT one when supported).
  const int flags = O_CREAT | O_RDWR | (exclusive ? O_EXCL : O_TRUNC);
  file_descriptor fd(path, flags, 0644);

  try {
    std::string header_str = detail::make_numpy_header_string<T>(shape);

    RAFT_EXPECTS((kNumpyDataAlignment & (kNumpyDataAlignment - 1)) == 0,
                 "kNumpyDataAlignment must be a power of two");

    // Re-pad the numpy v1.0 header so the data body starts on a block boundary.
    // Layout: [6 bytes magic][2 bytes version][2 bytes HEADER_LEN][dict padded to HEADER_LEN].
    RAFT_EXPECTS(header_str.size() >= 10 && static_cast<unsigned char>(header_str[6]) == 0x01,
                 "Expected a numpy v1.0 header to align the data body");
    std::string dict = header_str.substr(10);
    while (!dict.empty() && (dict.back() == '\n' || dict.back() == ' ')) {
      dict.pop_back();
    }
    const size_t min_total     = 10 + dict.size() + 1;  // +1 for the terminating newline
    const size_t aligned_total = numpy_align_up(min_total);
    const size_t header_len    = aligned_total - 10;
    RAFT_EXPECTS(header_len <= 0xFFFF, "Aligned numpy v1.0 header is too large");

    std::string padded_dict = dict;
    padded_dict.append(header_len - dict.size() - 1, ' ');
    padded_dict.push_back('\n');

    std::string aligned_header = header_str.substr(0, 8);  // magic + version
    aligned_header.push_back(static_cast<char>(header_len & 0xFF));
    aligned_header.push_back(static_cast<char>((header_len >> 8) & 0xFF));
    aligned_header.append(padded_dict);
    header_str = std::move(aligned_header);

    const size_t header_size = header_str.size();

    // Calculate data size from shape
    auto checked_mul = [](size_t lhs, size_t rhs) {
      RAFT_EXPECTS(rhs == 0 || lhs <= std::numeric_limits<size_t>::max() / rhs,
                   "Numpy file size calculation overflowed");
      return lhs * rhs;
    };
    size_t data_bytes = sizeof(T);
    for (auto dim : shape) {
      data_bytes = checked_mul(data_bytes, dim);
    }

    // The trailing block must stay within the allocation for O_DIRECT read-modify-write.
    const size_t padded_data_bytes = numpy_align_up(data_bytes);
    RAFT_EXPECTS(header_size <= std::numeric_limits<size_t>::max() - padded_data_bytes,
                 "Numpy file size calculation overflowed");
    const size_t alloc_bytes   = header_size + padded_data_bytes;
    const int fallocate_status = posix_fallocate(fd.get(), 0, alloc_bytes);
    if (fallocate_status != 0) {
      RAFT_FAIL(
        "Failed to pre-allocate space for file %s: %s", path.c_str(), strerror(fallocate_status));
    }

    // Write the small numpy header with retry and short-write handling.
    const char* hp      = header_str.data();
    size_t hremaining   = header_size;
    off_t header_offset = 0;
    while (hremaining > 0) {
      const size_t chunk    = std::min(hremaining, static_cast<size_t>(SSIZE_MAX));
      const ssize_t written = ::pwrite(fd.get(), hp, chunk, header_offset);
      if (written < 0 && errno == EINTR) { continue; }
      RAFT_EXPECTS(
        written > 0, "Failed to write numpy header to %s: %s", path.c_str(), strerror(errno));
      hp += written;
      header_offset += written;
      hremaining -= static_cast<size_t>(written);
    }

    return {std::move(fd), header_size};
  } catch (...) {
    fd.close();
    if (exclusive) { (void)::unlink(path.c_str()); }
    throw;
  }
}

/**
 * @brief Read a region of a file into @p dest_ptr.
 *
 * Path-backed descriptors are routed through kvikio::FileHandle, so they use GPUDirect Storage
 * (cuFile) when @p dest_ptr is device memory on a GDS-capable system, and KvikIO's compatible I/O
 * backend otherwise. Descriptors constructed from a raw file descriptor without a path retain the
 * POSIX pread fallback and require host memory.
 *
 * @param fd          File descriptor identifying the file and, when available, its path.
 * @param dest_ptr    Destination buffer (host or device).
 * @param total_bytes Total bytes to read.
 * @param file_offset Starting offset in file.
 */
void read_large_file(const file_descriptor& fd,
                     void* dest_ptr,
                     const size_t total_bytes,
                     const uint64_t file_offset);

/**
 * @brief Write @p data_ptr to a region of a pre-created file.
 *
 * Counterpart of ::read_large_file. The file must already exist (e.g. created by
 * ::create_numpy_file); the handle is opened in read+write mode so the existing header and
 * preallocation are preserved. Path-backed descriptors use KvikIO and may transfer host or device
 * memory. Descriptors without a path retain the POSIX pwrite fallback and require host memory.
 *
 * @param fd          File descriptor identifying the file and, when available, its path.
 * @param data_ptr    Source data buffer (host or device).
 * @param total_bytes Total bytes to write.
 * @param file_offset Starting offset in file.
 */
void write_large_file(const file_descriptor& fd,
                      const void* data_ptr,
                      const size_t total_bytes,
                      const uint64_t file_offset);

/**
 * @brief Sequential std::ostream backed by kvikio.
 *
 * Ordinary stream output is staged into a large host buffer and written to disk through kvikio,
 * which bypasses the page cache via O_DIRECT when supported (and falls back to buffered POSIX
 * writes otherwise). Device buffers passed to write_device() use GPUDirect Storage when available.
 * This can be passed to APIs accepting a std::ostream& for sequential output (e.g. the hnswlib
 * serializer). It supports querying the current output position, but not random-access seeking.
 * std::fstream-specific APIs such as is_open() are not part of its interface. Non-copyable,
 * non-movable.
 */
class kvikio_ofstream : public std::ostream {
 public:
  /**
   * @brief Open @p path for writing (created/truncated).
   *
   * @param path        Output file path.
   * @param buffer_size Staging-buffer capacity in bytes; full buffers are written at aligned
   *                    offsets.
   */
  explicit kvikio_ofstream(const std::string& path, size_t buffer_size = (size_t(32) << 20));

  ~kvikio_ofstream() override;

  kvikio_ofstream(const kvikio_ofstream&)            = delete;
  kvikio_ofstream& operator=(const kvikio_ofstream&) = delete;
  kvikio_ofstream(kvikio_ofstream&&)                 = delete;
  kvikio_ofstream& operator=(kvikio_ofstream&&)      = delete;

  /** @brief Flush any remaining staged bytes and close the file. */
  void close();

  /**
   * @brief Write a device-memory region at the current stream position.
   *
   * Pending host output is flushed first, then @p data is written through a compatibility-off
   * KvikIO handle so GPUDirect Storage is used when available. The operation is synchronous and
   * advances the same logical position used by ordinary std::ostream writes.
   *
   * @param data Device pointer to the source data.
   * @param size Number of bytes to write.
   * @return This stream.
   */
  kvikio_ofstream& write_device(const void* data, size_t size);

  /** @brief Total number of logical bytes written so far. */
  [[nodiscard]] size_t bytes_written() const noexcept;

 private:
  class sbuf;
  std::unique_ptr<sbuf> buf_;
};

/**
 * @brief Buffered output stream wrapper
 *
 * Wraps an std::ostream with a buffer to improve write performance by reducing the number of
 * system calls. Automatically flushes on destruction. Used by the hnswlib serializer. Non-copyable,
 * non-movable.
 */
class buffered_ofstream {
 public:
  buffered_ofstream(std::ostream* os, size_t buffer_size) : buffer_(buffer_size), os_(os), pos_(0)
  {
  }

  ~buffered_ofstream() noexcept
  {
    try {
      flush();
    } catch (...) {
    }
  }

  buffered_ofstream(const buffered_ofstream& res)                      = delete;
  auto operator=(const buffered_ofstream& other) -> buffered_ofstream& = delete;
  buffered_ofstream(buffered_ofstream&& other)                         = delete;
  auto operator=(buffered_ofstream&& other) -> buffered_ofstream&      = delete;

  void flush()
  {
    if (pos_ > 0) {
      os_->write(reinterpret_cast<char*>(&buffer_.front()), pos_);
      if (!os_->good()) { RAFT_FAIL("Error writing HNSW file!"); }
      pos_ = 0;
    }
  }

  void write(const char* input, size_t size)
  {
    if (size >= buffer_.size()) {
      flush();
      os_->write(input, static_cast<std::streamsize>(size));
      if (!os_->good()) { RAFT_FAIL("Error writing HNSW file!"); }
      return;
    } else {
      if (size > buffer_.size() - pos_) { flush(); }
      std::memcpy(buffer_.data() + pos_, input, size);
      pos_ += size;
    }
  }

 private:
  std::vector<char> buffer_;
  std::ostream* os_;
  size_t pos_;
};

}  // namespace util
}  // namespace CUVS_EXPORT cuvs
