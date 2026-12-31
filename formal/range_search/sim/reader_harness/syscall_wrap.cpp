/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Link-time wrappers (-Wl,--wrap=...) of the calls file_record_reader makes on its descriptors.
// They track every descriptor of the data file (open / close / fadvise / pread), check each pread
// (open descriptor; buffered ones advised POSIX_FADV_RANDOM), and inject open failures.
#include "syscall_wrap.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <cstdarg>
#include <map>
#include <mutex>
#include <set>

extern "C" {
int __real_open(const char* path, int flags, ...);
int __real_openat(int dirfd, const char* path, int flags, ...);
int __real_close(int fd);
ssize_t __real_pread(int fd, void* buf, size_t n, off_t off);
int __real_posix_fadvise(int fd, off_t off, off_t len, int advice);
int __real_dup(int fd);
}

namespace wrap {
namespace {
struct fd_state {
  int flags        = 0;
  bool fadv_random = false;
  int in_flight    = 0;
};
std::mutex mu;
std::map<int, fd_state> open_fds;  // tracked descriptors now open
std::set<int> ever;                // fd numbers ever tracked
}  // namespace
std::string tracked_path;
std::atomic<int> fail_open_at{-1};  // fail every tracked open from the n-th (0-based) on with EMFILE
std::atomic<bool> eperm_noatime{false};
std::atomic<bool> no_proc{false};
std::atomic<bool> proc_eperm{false};
counters c;

static void on_open(int fd, int flags)
{
  std::lock_guard<std::mutex> l(mu);
  open_fds[fd] = fd_state{flags, false, 0};
  ever.insert(fd);
  c.opens++;
  if (flags & O_NOATIME) { c.noatime_opens++; }
  if (flags & O_DIRECT) { c.direct_opens++; }
  const uint64_t now = open_fds.size();
  if (now > c.max_open) { c.max_open = now; }
}

static int tracked_open(const char* path, int flags, mode_t mode, int dirfd, bool at)
{
  bool track = !tracked_path.empty() && tracked_path == path;
  bool proc  = false;
  if (!track && std::strncmp(path, "/proc/self/fd/", 14) == 0) {
    // a reopen of a tracked descriptor through its /proc magic link
    const int n = std::atoi(path + 14);
    std::lock_guard<std::mutex> l(mu);
    proc = track = open_fds.count(n) > 0;
  }
  if (track) {
    if (proc && no_proc.load()) {  // as without /proc mounted
      c.noproc_injected++;
      errno = ENOENT;
      return -1;
    }
    if (proc && proc_eperm.load()) {  // as a security module refusing /proc reopens
      c.noproc_injected++;
      errno = EPERM;
      return -1;
    }
    const int k = static_cast<int>(c.open_calls.fetch_add(1));
    if (eperm_noatime.load() && (flags & O_NOATIME)) {
      c.eperm_injected++;
      errno = EPERM;
      return -1;
    }
    if (fail_open_at.load() >= 0 && k >= fail_open_at.load()) {  // every open from the k-th on
      c.fail_injected++;
      errno = EMFILE;
      return -1;
    }
  }
  const int fd = at ? __real_openat(dirfd, path, flags, mode) : __real_open(path, flags, mode);
  if (track && fd >= 0) {
    on_open(fd, flags);
    if (proc) { c.proc_opens++; }
  }
  return fd;
}

void reset()
{
  std::lock_guard<std::mutex> l(mu);
  open_fds.clear();
  ever.clear();
  c.reset();
}
uint64_t open_now()
{
  std::lock_guard<std::mutex> l(mu);
  return open_fds.size();
}
}  // namespace wrap

extern "C" {
int __wrap_open(const char* path, int flags, ...)
{
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list ap;
    va_start(ap, flags);
    mode = static_cast<mode_t>(va_arg(ap, int));
    va_end(ap);
  }
  return wrap::tracked_open(path, flags, mode, AT_FDCWD, false);
}
int __wrap_openat(int dirfd, const char* path, int flags, ...)
{
  mode_t mode = 0;
  if (flags & O_CREAT) {
    va_list ap;
    va_start(ap, flags);
    mode = static_cast<mode_t>(va_arg(ap, int));
    va_end(ap);
  }
  return wrap::tracked_open(path, flags, mode, dirfd, true);
}
int __wrap_dup(int fd)
{
  const int d = __real_dup(fd);
  std::lock_guard<std::mutex> l(wrap::mu);
  auto it = wrap::open_fds.find(fd);
  if (d >= 0 && it != wrap::open_fds.end()) {
    wrap::c.dups++;  // a dup shares the open file description (no contention relief)
    wrap::open_fds[d] = it->second;
    wrap::ever.insert(d);
  }
  return d;
}
int __wrap_close(int fd)
{
  {
    std::lock_guard<std::mutex> l(wrap::mu);
    auto it = wrap::open_fds.find(fd);
    if (it != wrap::open_fds.end()) {
      if (it->second.in_flight > 0) { wrap::c.close_while_reading++; }
      wrap::open_fds.erase(it);
      wrap::c.closes++;
    } else if (wrap::ever.count(fd)) {
      wrap::c.double_close++;
    }
  }
  return __real_close(fd);
}
int __wrap_posix_fadvise(int fd, off_t off, off_t len, int advice)
{
  {
    std::lock_guard<std::mutex> l(wrap::mu);
    auto it = wrap::open_fds.find(fd);
    if (it != wrap::open_fds.end() && advice == POSIX_FADV_RANDOM && off == 0 && len == 0) {
      it->second.fadv_random = true;
      wrap::c.fadv_random++;
    }
  }
  return __real_posix_fadvise(fd, off, len, advice);
}
ssize_t __wrap_pread(int fd, void* buf, size_t n, off_t off)
{
  bool tracked = false;
  {
    std::lock_guard<std::mutex> l(wrap::mu);
    auto it = wrap::open_fds.find(fd);
    if (it != wrap::open_fds.end()) {
      tracked = true;
      wrap::c.preads++;
      if (it->second.flags & O_DIRECT) {
        wrap::c.direct_preads++;
      } else {
        wrap::c.buffered_preads++;
        if (!it->second.fadv_random) { wrap::c.buffered_without_fadv++; }
      }
      if (it->second.in_flight > 0) { wrap::c.concurrent_same_fd++; }
      it->second.in_flight++;
    } else if (wrap::ever.count(fd)) {
      wrap::c.pread_after_close++;
    }
  }
  const ssize_t r = __real_pread(fd, buf, n, off);
  if (tracked) {
    std::lock_guard<std::mutex> l(wrap::mu);
    auto it = wrap::open_fds.find(fd);
    if (it != wrap::open_fds.end()) { it->second.in_flight--; }
  }
  return r;
}
}
