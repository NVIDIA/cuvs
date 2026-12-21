/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Descriptor budget under concurrent first reads: R readers (shards of one index, say) whose first
// buffered reads start together (a fanned-out search). Each reader computes its budget from the
// process's open count; if the counts and the opens of different readers interleave, the readers
// together may take the reserve. Pass: after the first reads, at least the reserve of the soft
// limit is still free, and a new reader and open("/dev/null") succeed.
// Build: clang++ -std=c++20 -I. -I<dir of reader_tu.cpp> -DREADER_TU='"reader_tu.cpp"' -pthread
#include READER_TU

#include <dirent.h>
#include <sys/resource.h>

#include <algorithm>
#include <barrier>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

using cuvs::util::file_record_reader;

static int count_fds()
{
  int n  = 0;
  DIR* d = opendir("/proc/self/fd");
  if (d == nullptr) { return -1; }
  while (auto* e = readdir(d)) {
    if (e->d_name[0] != '.') { n++; }
  }
  closedir(d);
  return n - 1;
}

int main(int argc, char** argv)
{
  const std::string path = std::string(argv[1]) + "/race.bin";
  const int R            = argc > 2 ? std::atoi(argv[2]) : 16;
  const unsigned T       = argc > 3 ? std::atoi(argv[3]) : 64;
  const int slack        = argc > 4 ? std::atoi(argv[4]) : 400;  // soft limit = base + R + slack
  const int trials       = argc > 5 ? std::atoi(argv[5]) : 5;
  const uint64_t rb = 4096, n = 1024;
  {
    FILE* f = std::fopen(path.c_str(), "wb");
    std::vector<uint8_t> rec(rb);
    for (uint64_t i = 0; i < n; i++) {
      for (uint64_t j = 0; j < rb; j++) { rec[j] = static_cast<uint8_t>(i * 7 + j); }
      std::fwrite(rec.data(), 1, rb, f);
    }
    std::fclose(f);
  }
  rlimit lim{};
  getrlimit(RLIMIT_NOFILE, &lim);
  int failed = 0;
  for (int trial = 0; trial < trials; trial++) {
    const int base = count_fds();
    rlimit low     = lim;
    low.rlim_cur   = static_cast<rlim_t>(base + R + slack);
    setrlimit(RLIMIT_NOFILE, &low);
    const int64_t soft    = base + R + slack;
    const int64_t reserve = std::max<int64_t>(256, soft / 4);
    std::vector<int64_t> ids;
    for (int64_t i = 0; i < static_cast<int64_t>(n); i += 2) { ids.push_back(i); }
    std::vector<std::unique_ptr<file_record_reader>> readers;
    for (int r = 0; r < R; r++) {
      readers.push_back(std::make_unique<file_record_reader>(path, 0, rb, n, false, T));
    }
    std::barrier sync(R);
    std::atomic<int> bad{0};
    std::vector<std::thread> ts;
    for (int r = 0; r < R; r++) {
      ts.emplace_back([&, r] {
        std::vector<uint8_t> out(ids.size() * rb);
        sync.arrive_and_wait();
        try {
          readers[r]->read_records(ids.data(), ids.size(), out.data());
          for (size_t i = 0; i < ids.size(); i++) {
            if (out[i * rb] != static_cast<uint8_t>(ids[i] * 7)) { bad++; break; }
          }
        } catch (...) {
          bad++;
        }
      });
    }
    for (auto& t : ts) { t.join(); }
    int now = count_fds();
    const bool listed = now >= 0;
    if (!listed) { now = static_cast<int>(soft); }
    std::string second = "ok";
    try {
      file_record_reader b(path, 0, rb, n, false, 1);
    } catch (const std::exception& e) {
      second = "FAILED";
    }
    const int fd = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    const bool any = fd >= 0;
    if (fd >= 0) { ::close(fd); }
    const int64_t free_fds = soft - now;
    const bool pass = bad == 0 && second == "ok" && any && free_fds >= reserve - 2;
    readers.clear();
    std::printf("trial %d: R=%d io_threads=%u soft=%lld reserve=%lld | team descriptors %d (sequential cap "
                "%lld) | free %lld%s | reads %s | new reader %s | open(/dev/null) %s | %s\n",
                trial, R, T, (long long)soft, (long long)reserve, now - base - R,
                (long long)std::max<int64_t>(0, soft - base - R - reserve), (long long)free_fds,
                listed ? "" : " (could not list)", bad ? "WRONG" : "correct", second.c_str(),
                any ? "ok" : "FAILED", pass ? "PASS" : "FAIL");
    if (!pass) { failed++; }
    setrlimit(RLIMIT_NOFILE, &lim);
  }
  return failed ? 1 : 0;
}
