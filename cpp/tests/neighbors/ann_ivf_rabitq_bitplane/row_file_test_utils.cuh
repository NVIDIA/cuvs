/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/error.hpp>

#include <sys/fsuid.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq::test {

/**
 * A file in the temporary directory (`TMPDIR`), removed when it goes out of scope. Tests of the
 * O_DIRECT path need a file system that supports it (tmpfs does not: the reader then falls back to
 * buffered reads).
 */
struct temp_file {
  std::string path;
  explicit temp_file(const std::string& name)
  {
    static std::atomic<int> counter{0};
    path = (std::filesystem::temp_directory_path() /
            (name + "-" + std::to_string(::getpid()) + "-" + std::to_string(counter++)))
             .string();
  }
  temp_file(const temp_file&)                    = delete;
  auto operator=(const temp_file&) -> temp_file& = delete;
  ~temp_file() { std::remove(path.c_str()); }
};

/** Write raw bytes, optionally after a cuvs-bench header of 8 (uint32) or 16 (uint64) bytes. */
inline void write_bin_file(const std::string& path,
                           const void* data,
                           uint64_t n_rows,
                           uint64_t n_cols,
                           size_t element_size,
                           int header_bytes)
{
  std::ofstream f(path, std::ios::binary | std::ios::trunc);
  RAFT_EXPECTS(f.good(), "cannot create %s", path.c_str());
  if (header_bytes == 8) {
    const uint32_t h[2] = {static_cast<uint32_t>(n_rows), static_cast<uint32_t>(n_cols)};
    f.write(reinterpret_cast<const char*>(h), sizeof(h));
  } else if (header_bytes == 16) {
    const uint64_t h[2] = {n_rows, n_cols};
    f.write(reinterpret_cast<const char*>(h), sizeof(h));
  }
  f.write(static_cast<const char*>(data), n_rows * n_cols * element_size);
  RAFT_EXPECTS(f.good(), "cannot write %s", path.c_str());
}

/** The number of open descriptors of this process (the entries of `/proc/self/fd`). */
inline auto open_descriptors() -> int64_t
{
  int64_t n = 0;
  for ([[maybe_unused]] const auto& e : std::filesystem::directory_iterator("/proc/self/fd")) {
    n++;
  }
  return n - 1;  // not the iterator's own descriptor
}

/**
 * The open flags (`/proc/self/fdinfo`) of every descriptor of this process open on `path` (also on
 * the file it named before it was replaced or unlinked: "<path> (deleted)").
 */
inline auto descriptor_flags(const std::string& path) -> std::vector<long>
{
  std::vector<long> flags;
  const auto want = std::filesystem::weakly_canonical(path).string();
  for (const auto& e : std::filesystem::directory_iterator("/proc/self/fd")) {
    std::error_code ec;
    const auto target = std::filesystem::read_symlink(e.path(), ec).string();
    if (ec || (target != want && target != want + " (deleted)")) { continue; }
    std::ifstream info("/proc/self/fdinfo/" + e.path().filename().string());
    std::string line;
    while (std::getline(info, line)) {
      if (line.rfind("flags:", 0) == 0) {
        flags.push_back(std::stol(line.substr(6), nullptr, 8));
        break;
      }
    }
  }
  return flags;
}

/** Lowers the soft limit of open descriptors (RLIMIT_NOFILE) for its lifetime. */
struct descriptor_limit {
  struct rlimit saved{};
  bool set = false;
  explicit descriptor_limit(rlim_t soft)
  {
    if (::getrlimit(RLIMIT_NOFILE, &saved) != 0) { return; }
    struct rlimit lowered = saved;
    lowered.rlim_cur      = std::min(soft, saved.rlim_cur);
    set                   = ::setrlimit(RLIMIT_NOFILE, &lowered) == 0;
  }
  descriptor_limit(const descriptor_limit&)                    = delete;
  auto operator=(const descriptor_limit&) -> descriptor_limit& = delete;
  ~descriptor_limit()
  {
    if (set) { ::setrlimit(RLIMIT_NOFILE, &saved); }
  }
};

/**
 * Run `f` on a new thread whose file system user id is `uid` (Linux: the id that file permission
 * checks use, per thread; changing it from 0 also drops the thread's CAP_FOWNER). Only root can set
 * another id: elsewhere `f` does not run and the result is false.
 */
template <typename F>
auto run_with_fsuid(uid_t uid, F&& f) -> bool
{
  bool ran = false;
  std::thread t([&] {
    const auto before = static_cast<uid_t>(::setfsuid(uid));
    if (static_cast<uid_t>(::setfsuid(uid)) != uid) { return; }  // returns the id it replaces
    f();
    ran = true;
    ::setfsuid(before);
  });
  t.join();
  return ran;
}

}  // namespace cuvs::neighbors::ivf_rabitq::test
