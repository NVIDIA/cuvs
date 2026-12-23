/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Process descriptor budget with per-thread buffered descriptors: one reader's first buffered read
// under a soft RLIMIT_NOFILE, then whether the process can still open files (another reader, any
// open). Build: clang++ -std=c++20 -I. -I<dir of reader_tu.cpp> -DREADER_TU='"reader_tu.cpp"'.
#include READER_TU

#include <dirent.h>
#include <sys/resource.h>

#include <algorithm>
#include <cstdio>
#include <optional>
#include <vector>

using cuvs::util::file_record_reader;

static int count_fds()
{
  int n  = 0;
  DIR* d = opendir("/proc/self/fd");
  if (d == nullptr) { return -1; }  // no descriptor left to list them
  while (auto* e = readdir(d)) {
    if (e->d_name[0] != '.') { n++; }
  }
  closedir(d);
  return n - 1;
}

int main(int argc, char** argv)
{
  const std::string path = std::string(argv[1]) + "/budget.bin";
  const unsigned T       = argc > 2 ? std::atoi(argv[2]) : 64;
  const int headroom     = argc > 3 ? std::atoi(argv[3]) : 32;
  const uint64_t rb = 4096, n = 4096;
  {
    FILE* f = std::fopen(path.c_str(), "wb");
    std::vector<uint8_t> rec(rb);
    for (uint64_t i = 0; i < n; i++) {
      for (uint64_t j = 0; j < rb; j++) { rec[j] = static_cast<uint8_t>(i * 31 + j); }
      std::fwrite(rec.data(), 1, rb, f);
    }
    std::fclose(f);
  }
  const int base = count_fds();
  rlimit lim{};
  getrlimit(RLIMIT_NOFILE, &lim);
  rlimit low = lim;
  low.rlim_cur = static_cast<rlim_t>(base + headroom);  // the process may hold `headroom` more
  setrlimit(RLIMIT_NOFILE, &low);
  std::vector<int64_t> ids;
  for (int64_t i = 0; i < static_cast<int64_t>(n); i += 2) { ids.push_back(i); }
  std::vector<uint8_t> out(ids.size() * rb);
  bool ok_read = true;
  std::optional<file_record_reader> a;
  a.emplace(path, 0, rb, n, false, T);
  a->read_records(ids.data(), ids.size(), out.data());
  for (size_t i = 0; i < ids.size() && ok_read; i++) {
    for (uint64_t j = 0; j < rb; j++) {
      if (out[i * rb + j] != static_cast<uint8_t>(ids[i] * 31 + j)) { ok_read = false; break; }
    }
  }
  int after_read = count_fds();
  if (after_read < 0) { after_read = base + headroom; }  // all of them
  std::string second = "ok";
  try {
    file_record_reader b(path, 0, rb, n, false, 1);
  } catch (const std::exception& e) {
    second = std::string("FAILED: ") + e.what();
  }
  const int fd = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
  const std::string any = fd >= 0 ? "ok" : std::string("FAILED: ") + std::strerror(errno);
  if (fd >= 0) { ::close(fd); }
  a.reset();
  const int after_all = count_fds();
  // the cap the code computes (FD-1): min(io_threads, soft - open - reserve), reserve = max(256,
  // soft / 4), none for one thread; `open` is the count when A's team opens (base + A's fd_)
  const int64_t soft    = base + headroom;
  const int64_t reserve = std::max<int64_t>(256, soft / 4);
  const int64_t cap     = T <= 1 ? 0 : std::clamp<int64_t>(soft - (base + 1) - reserve, 0, T);
  const int held        = after_read - base;
  const bool pass = ok_read && second == "ok" && any == "ok" && held <= 1 + cap && after_all == base;
  std::printf("io_threads=%u soft_limit=%lld (base %d + %d) reserve=%lld cap=%lld | reader A read %s, "
              "holds %d descriptors (fd_ + %d) | second reader: %s | open(/dev/null): %s | after A: %d "
              "(base %d) | %s\n",
              T, (long long)soft, base, headroom, (long long)reserve, (long long)cap,
              ok_read ? "correct" : "WRONG", held, held - 1, second.c_str(), any.c_str(), after_all,
              base, pass ? "PASS" : "FAIL");
  setrlimit(RLIMIT_NOFILE, &lim);
  return pass ? 0 : 1;
}
