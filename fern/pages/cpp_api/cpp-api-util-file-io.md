---
slug: api-reference/cpp-api-util-file-io
---

# File Io

_Source header: `cuvs/util/file_io.hpp`_

## Types

<a id="util-fd-streambuf"></a>
### util::fd_streambuf

Streambuf that reads from a POSIX file descriptor

```cpp
class fd_streambuf;
```

<a id="util-fd-istream"></a>
### util::fd_istream

Istream that reads from a POSIX file descriptor

```cpp
class fd_istream;
```

<a id="util-file-descriptor"></a>
### util::file_descriptor

RAII wrapper for POSIX file descriptors

Manages file descriptor lifecycle with automatic cleanup. Used to own the lifetime of disk-backed ACE artifacts and to parse their numpy headers; the bulk data transfers go through kvikio (see :read_large_file / ::write_large_file). Non-copyable, move-only.

```cpp
class file_descriptor;
```

<a id="util-bin-file-header"></a>
### util::bin_file_header

Shape and data offset of a cuvs-bench binary vector file (see read_bin_file_header).

```cpp
struct bin_file_header {
  uint64_t n_rows;
  uint64_t n_cols;
  uint64_t data_offset;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `n_rows` | `uint64_t` |  |
| `n_cols` | `uint64_t` |  |
| `data_offset` | `uint64_t` |  |

<a id="util-file-record-reader"></a>
### util::file_record_reader

Positional gather of fixed-size records from one file, for many small reads.

The file holds `n_records` records of `record_bytes` bytes, contiguous from byte `offset` on (a region of the file: it may hold other data before and after). The reader opens the file once, read-only (`O_CLOEXEC`), checks that it is long enough (at least `offset + n_records * record_bytes` bytes) and keeps the descriptor for its lifetime; with `direct_io` it also opens an `O_DIRECT` descriptor of the same file (checked to be the same inode) so that reads bypass the page cache, and falls back to buffered reads where the file system does not support it. Buffered reads go through descriptors of their own, one per thread of the reader's team (`io_threads` of them, opened together on the first buffered read, with `O_NOATIME` where the file's owner or `CAP_FOWNER` allows it): threads that read through one shared open file contend on its reference count and access time. Each is a new open file on the reader's inode (through `/proc/self/fd`, so a reader keeps reading the file it opened when its path is replaced or unlinked; by path, checked to be the same inode, where `/proc` is not mounted). A team of one opens none, and a reader opens fewer when the process is near its limit of open descriptors (`RLIMIT_NOFILE`): it leaves max(256, a quarter of the limit) free, and the threads past that share its descriptor. Buffered reads go without readahead (`POSIX_FADV_RANDOM` on every descriptor): a read reads only its pages.

A gather is planned on the host (`make_plan`: the sorted, unique record ids coalesced into 4 KiB-aligned extents) and executed into a host staging buffer (`read`), typically pinned memory that is then copied to the device. Extents (split into reads of at most 1 MiB) are read in parallel with positional reads by the reader's team: the calling thread and `io_threads - 1` threads of the reader's own, started on its first gather of several reads and kept until it is destroyed (a gather starts no thread; a warning is logged once if the system starts fewer). The caller reads its own gather's extents too, and blocks until its last read is done. Concurrent gathers (several host threads, or a call from inside an OpenMP region at any level) share the reader's threads: each caller reads its own extents, and the reader's threads spread over the gathers in progress, so that a small gather does not wait behind a large one. `EINTR` is retried, a short read at the end of the file (an aligned extent may extend past it) is accepted, the rest of any other short read is read again (through the page cache with `O_DIRECT`, whose positions must stay aligned), and an error or an unexpected end of file fails. All reads of a call finish before an error is rethrown, with the path, offset and length of the failed read.

Reads are positional, so one reader may serve several host threads at once. Non-copyable, non-movable.

```cpp
class file_record_reader;
```

<a id="util-file-record-reader-extent"></a>
### util::file_record_reader::extent

A contiguous, aligned range of the file, and where it lands in the staging buffer.

```cpp
struct extent {
  uint64_t file_offset;
  uint64_t bytes;
  uint64_t staging_offset;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `file_offset` | `uint64_t` |  |
| `bytes` | `uint64_t` |  |
| `staging_offset` | `uint64_t` |  |

<a id="util-file-record-reader-plan"></a>
### util::file_record_reader::plan

The extents of a gather, and the staging offset of every requested record.

```cpp
struct plan {
  std::vector<extent> extents;
  std::vector<uint64_t> record_offsets;
  uint64_t staging_bytes;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `extents` | [`std::vector<extent>`](/api-reference/cpp-api-util-file-io#util-file-record-reader-extent) |  |
| `record_offsets` | `std::vector<uint64_t>` |  |
| `staging_bytes` | `uint64_t` |  |

<a id="util-file-record-reader-statistics"></a>
### util::file_record_reader::statistics

Cumulative counters (for benchmarks).

```cpp
struct statistics {
  uint64_t gathers;
  uint64_t records;
  uint64_t extents;
  uint64_t bytes;
  uint64_t max_threads;
  uint64_t max_in_flight;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `gathers` | `uint64_t` |  |
| `records` | `uint64_t` |  |
| `extents` | `uint64_t` |  |
| `bytes` | `uint64_t` |  |
| `max_threads` | `uint64_t` |  |
| `max_in_flight` | `uint64_t` |  |

<a id="util-kvikio-file-reader"></a>
### util::kvikio_file_reader

Sequential file reader supporting mixed stream and direct-to-device reads.

Small metadata can be consumed through stream(), while read_device() transfers the next bytes through KvikIO into device memory. Both operations advance one logical file position. KvikIO uses GPUDirect Storage when available and falls back to its compatible I/O path otherwise. Non-copyable, non-movable.

```cpp
class kvikio_file_reader;
```

<a id="util-kvikio-ofstream"></a>
### util::kvikio_ofstream

Sequential std::ostream backed by kvikio.

Ordinary stream output is staged into a large host buffer and written to disk through kvikio, which bypasses the page cache via O_DIRECT when supported (and falls back to buffered POSIX writes otherwise). Device buffers passed to write_device() use GPUDirect Storage when available. This can be passed to APIs accepting a std::ostream& for sequential output (e.g. the hnswlib serializer). It supports querying the current output position, but not random-access seeking. std::fstream-specific APIs such as is_open() are not part of its interface. Non-copyable, non-movable.

```cpp
class kvikio_ofstream;
```

<a id="util-buffered-ofstream"></a>
### util::buffered_ofstream

Buffered output stream wrapper

Wraps an std::ostream with a buffer to improve write performance by reducing the number of system calls. Automatically flushes on destruction. Used by the hnswlib serializer. Non-copyable, non-movable.

```cpp
class buffered_ofstream;
```
